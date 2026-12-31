"""
Latent diffusion with a Spectre transformer.

    stage1 ids -> embedding -> encoder blocks -> SpectrePooledAttention -> y (B, N, H)
             -> VAEBlock, row-wise: y -> z (B, N, C) -> mu(z) = y_hat
             -> LatentExpand -> decoder blocks -> logits

    stage2 x_n = standardize(x)
            x_t = noisy(x_n, t, eps)
            PatchTokenizer -> SpectreDenoiser -> inverse -> prediction

    sample eps -> sampler loop -> x_n -> unstandardize -> VAEBlock.decode -> LatentExpand -> decoder -> logits

The diffusion latent is the VAE's z. During stage 1 a Scheduler moves the VAE's kl_weight and noise_scale along their
own curves, so the latent is kept near-deterministic first and regularized toward N(0, I) as training goes.

The denoiser follows DiT (Peebles & Xie 2023) with causal Spectre attention, trained as a rectified flow: the first
half of its output is the velocity noise - latents, the second half sets the reverse-step variance and is trained on
the variational bound of the Gaussian chain that shares the flow's marginals (Nichol & Dhariwal 2021).
"""

import copy
from typing import Optional

import numpy as np
from numpy.typing import NDArray

import polyergalio.models.activations as activations
from polyergalio.models.constants import ANY_SHAPE, EPSILON
from polyergalio.models.layers.attention.spectre_layers import SpectreDecoderAttention
from polyergalio.models.layers.autoencoder_layers import VAEBlock
from polyergalio.models.layers.basic_layers import (
    RNG,
    AdaptiveLayerNorm,
    FullyConnectedLayer,
    Layer,
)
from polyergalio.models.layers.embedding.positional import (
    SinusoidEmbedding,
    TimestepEmbedding,
)
from polyergalio.models.layers.operator_layers import PatchTokenizer
from polyergalio.models.model_loss import SparseCrossEntropyLoss
from polyergalio.models.training.schedulers import Scheduler
from polyergalio.models.utilities import blend_weights
from polyergalio.models.validation import check_divides, check_even


class ConditionEmbedding(Layer):
    """
    Per-position condition, such as the one-hot action taken at each step: (B, N, D) to (B, N, hidden_dimension).
    The caller supplies it already causal, so row p holds only what is known at step p. A learned null vector
    replaces it for dropped samples, and for every sample when there is no condition.
    """

    parameter_names = ("projection", "null")
    cache_names = ("dropped",)

    def __init__(self, condition_dimension: int, hidden_dimension: int):
        super().__init__()
        self.condition_dimension = condition_dimension
        self.hidden_dimension = hidden_dimension
        self.projection = FullyConnectedLayer(
            condition_dimension, hidden_dimension, "linear"
        )
        self.null = np.zeros(hidden_dimension)
        self.declare_shapes(
            inputs=((condition_dimension,),), outputs=((hidden_dimension,),)
        )
        self.zero_gradients()

    def forward(
        self, condition: Optional[NDArray], drop: Optional[NDArray] = None
    ) -> NDArray:
        """
        Parameters
        ----------
        condition : (B, N, D), or None for the null condition
        drop : (B,) bools, True replaces that sample's condition with the null vector

        Returns
        -------
        (B, N, hidden_dimension), or the null vector as (1, 1, hidden_dimension) when there is no condition
        """
        if condition is None:
            dropped = None
            output = self.null[None, None]
        else:
            dropped = (
                np.zeros(len(condition), dtype=bool)
                if drop is None
                else np.asarray(drop, dtype=bool)
            )
            output = np.where(
                dropped[:, None, None], self.null, self.projection(condition)
            )
        if self.training:
            self.dropped = dropped
        return output

    def backward(self, incoming_gradient: NDArray) -> None:
        """The condition is data, so there is no input gradient."""
        if self.dropped is None:
            self.accumulate_gradient(
                "null", incoming_gradient.reshape(-1, self.hidden_dimension).sum(axis=0)
            )
            return
        dropped = self.dropped[:, None, None]
        self.projection.backward(np.where(dropped, 0.0, incoming_gradient))
        self.accumulate_gradient(
            "null",
            np.where(dropped, incoming_gradient, 0.0)
            .reshape(-1, self.hidden_dimension)
            .sum(axis=0),
        )

    def __str__(self):
        return f"ConditionEmbedding of {self.condition_dimension} to {self.hidden_dimension}"

    def __repr__(self):
        return self.__str__()


class SpectreDiTBlock(Layer):
    """
    adaLN-Zero block around SpectreDecoderAttention (causal):
        x = x + gate_a(c) * attention(adaLN_a(x, c))
        x = x + gate_f(c) * fc(adaLN_f(x, c))
    The gates are a zero-initialized projection of swish(c), so the block starts as the identity.

    Position p reads only positions <= p. Attention is the only layer that mixes positions; the norms, feed-forward
    and gates act on each position alone. The condition c is (B, H), shared by the sequence, or (B, N, H), one per
    position; a per-position c must itself depend only on positions <= p.
    """

    preserves_shape = True
    parameter_names = (
        "attention_norm",
        "attention",
        "fc_norm",
        "fc_up",
        "fc_down",
        "gate_projection",
    )
    cache_names = (
        "condition",
        "attention_gate",
        "fc_gate",
        "attention_output",
        "fc_output",
    )

    def __init__(
        self,
        latent_length: int,
        hidden_dimension: int,
        num_heads: int,
        fc_dimension: Optional[int] = None,
        memory_tokens: int = 0,
        chunk_size: int = 1,
    ):
        """
        Parameters
        ----------
        latent_length : tokens in the sequence, the attention window
        hidden_dimension : width of x and of the condition
        fc_dimension : feed-forward width, 2 * hidden_dimension if None
        num_heads, memory_tokens, chunk_size : see SpectreDecoderAttention
        """
        super().__init__()
        self.latent_length = latent_length
        self.hidden_dimension = hidden_dimension
        self.num_heads = num_heads
        self.fc_dimension = fc_dimension or 2 * hidden_dimension
        self.memory_tokens = memory_tokens
        self.chunk_size = chunk_size

        self.attention_norm = AdaptiveLayerNorm(hidden_dimension, hidden_dimension)
        self.attention = SpectreDecoderAttention(
            latent_length,
            hidden_dimension,
            num_heads,
            memory_tokens=memory_tokens,
            chunk_size=chunk_size,
        )
        self.fc_norm = AdaptiveLayerNorm(hidden_dimension, hidden_dimension)
        self.fc_up = FullyConnectedLayer(hidden_dimension, self.fc_dimension, "tanh")
        self.fc_down = FullyConnectedLayer(
            self.fc_dimension, hidden_dimension, "linear"
        )
        self.gate_projection = FullyConnectedLayer(
            hidden_dimension,
            2 * hidden_dimension,
            "linear",
            initialization_override="zeros",
        )
        self.declare_shapes(
            inputs=((hidden_dimension,), (hidden_dimension,)),
            outputs=((hidden_dimension,),),
        )
        self.zero_gradients()

    def forward(
        self, x: NDArray, condition: NDArray, mask: Optional[NDArray] = None
    ) -> NDArray:
        """
        Parameters
        ----------
        x : (B, N, H)
        condition : (B, H), or (B, N, H) with N possibly 1
        mask : (B, N), 1 for a real token and 0 for padding
        """
        gates = self.gate_projection(activations.swish(condition))
        if condition.ndim < x.ndim:
            gates = gates[:, None]
        attention_gate, fc_gate = np.split(gates, 2, axis=-1)

        attention_output = self.attention(self.attention_norm(x, condition), mask=mask)
        x = x + attention_gate * attention_output

        fc_output = self.fc_down(self.fc_up(self.fc_norm(x, condition)))
        if self.training:
            self.condition = condition
            self.attention_gate, self.fc_gate = attention_gate, fc_gate
            self.attention_output, self.fc_output = attention_output, fc_output
        return x + fc_gate * fc_output

    def backward(self, incoming_gradient: NDArray) -> tuple[NDArray, NDArray]:
        """
        Returns
        -------
        gradient with respect to x and to the condition, each in its own input shape
        """
        fc_gate_gradient = self.fc_norm.reduce_to_condition(
            incoming_gradient * self.fc_output
        )
        branch_gradient, fc_condition = self.fc_norm.backward(
            self.fc_up.backward(self.fc_down.backward(incoming_gradient * self.fc_gate))
        )
        gradient = incoming_gradient + branch_gradient

        attention_gate_gradient = self.attention_norm.reduce_to_condition(
            gradient * self.attention_output
        )
        branch_gradient, attention_condition = self.attention_norm.backward(
            self.attention.backward(gradient * self.attention_gate)
        )

        activated_gradient = self.gate_projection.backward(
            np.concatenate([attention_gate_gradient, fc_gate_gradient], axis=-1)
        )
        condition_gradient = (
            attention_condition
            + fc_condition
            + activations.swish_derivative(None, self.condition, activated_gradient)
        )
        return gradient + branch_gradient, condition_gradient

    def __str__(self):
        return (
            f"SpectreDiTBlock, window {self.latent_length}, hidden {self.hidden_dimension}, "
            f"fc {self.fc_dimension}, {self.num_heads} heads, {self.memory_tokens} memory, chunk {self.chunk_size}"
        )

    def __repr__(self):
        return self.__str__()


class SpectreDenoiser(Layer):
    """
    Denoiser over latent tokens: x_t (B, N, C) and integer timesteps (B,) to (B, N, 2C), as in DiT: the first C
    channels are the velocity prediction and the last C logits that interpolate the reverse-step variance between its
    two bounds.

    The latent steps are grouped into N / patch_size patch tokens, the attention runs over those, and the output is
    split back into steps. Causality is then per patch: a patch is denoised as a whole from earlier patches, and the
    steps inside it are generated jointly.

    The FFT mixing is circular and translation-equivariant, so the position embedding is what tells tokens apart.
    """

    def __init__(
        self,
        latent_length: int,
        latent_dimension: int,
        hidden_dimension: int,
        depth: int,
        num_heads: int,
        patch_size: int = 1,
        condition_dimension: int = 0,
        memory_tokens: int = 0,
    ):
        """
        Parameters
        ----------
        latent_length : N, latent steps per sample, a multiple of patch_size
        latent_dimension : C, channels per latent step
        hidden_dimension : width of the transformer, even
        depth : number of SpectreDiTBlocks
        num_heads, memory_tokens : see SpectreDecoderAttention
        patch_size : latent steps per token
        condition_dimension : channels of the per-step condition, 0 for none
        """
        super().__init__()
        check_divides("patch_size", patch_size, "latent_length", latent_length)
        self.latent_length = latent_length
        self.latent_dimension = latent_dimension
        self.hidden_dimension = hidden_dimension
        self.depth = depth
        self.num_heads = num_heads
        self.patch_size = patch_size
        self.condition_dimension = condition_dimension
        self.memory_tokens = memory_tokens

        tokens = latent_length // patch_size
        self.patch_tokenizer = PatchTokenizer(patch_size)
        self.inv_patch_tokenizer = PatchTokenizer(patch_size, inverse=True)
        self.input_projection = FullyConnectedLayer(
            patch_size * latent_dimension, hidden_dimension, "linear"
        )
        self.position = SinusoidEmbedding(tokens, hidden_dimension)
        self.time_embedding = TimestepEmbedding(hidden_dimension)
        self.condition_embedding = (
            ConditionEmbedding(patch_size * condition_dimension, hidden_dimension)
            if condition_dimension
            else None
        )
        for index in range(depth):
            setattr(
                self,
                f"block_{index}",
                SpectreDiTBlock(
                    tokens, hidden_dimension, num_heads, memory_tokens=memory_tokens
                ),
            )
        self.final_norm = AdaptiveLayerNorm(hidden_dimension, hidden_dimension)
        self.output_projection = FullyConnectedLayer(
            hidden_dimension,
            patch_size * 2 * latent_dimension,
            "linear",
            initialization_override="zeros",
        )

        self.parameter_names = (
            ("input_projection", "time_embedding")
            + (("condition_embedding",) if condition_dimension else ())
            + tuple(f"block_{index}" for index in range(depth))
            + ("final_norm", "output_projection")
        )
        self.declare_shapes(
            inputs=((latent_length, latent_dimension),),
            outputs=((latent_length, 2 * latent_dimension),),
        )
        self.zero_gradients()

    @property
    def blocks(self) -> list[SpectreDiTBlock]:
        return [getattr(self, f"block_{index}") for index in range(self.depth)]

    def forward(
        self,
        noisy_latents: NDArray,
        timesteps: NDArray,
        condition: Optional[NDArray] = None,
        drop: Optional[NDArray] = None,
    ) -> NDArray:
        """
        Parameters
        ----------
        noisy_latents : (B, N, C)
        timesteps : (B,) integer noise levels
        condition : (B, N, condition_dimension), causal per step; None uses the null condition
        drop : (B,) bools, True replaces that sample's condition with the null condition

        Returns
        -------
        (B, N, 2C), velocity then variance logits
        """
        c = self.time_embedding(timesteps)[:, None]
        if self.condition_embedding is not None:
            patches = None if condition is None else self.patch_tokenizer(condition)
            c = c + self.condition_embedding(patches, drop)
        x = self.position(self.input_projection(self.patch_tokenizer(noisy_latents)))
        for block in self.blocks:
            x = block(x, c)
        return self.inv_patch_tokenizer(self.output_projection(self.final_norm(x, c)))

    def backward(self, incoming_gradient: NDArray) -> NDArray:
        """
        Returns
        -------
        gradient with respect to noisy_latents
        """
        gradient, condition_gradient = self.final_norm.backward(
            self.output_projection.backward(
                self.inv_patch_tokenizer.backward(incoming_gradient)
            )
        )
        for block in reversed(self.blocks):
            gradient, block_condition = block.backward(gradient)
            condition_gradient = condition_gradient + block_condition
        self.time_embedding.backward(condition_gradient.sum(axis=1))
        if self.condition_embedding is not None:
            self.condition_embedding.backward(condition_gradient)
        return self.patch_tokenizer.backward(
            self.input_projection.backward(self.position.backward(gradient))
        )

    def __str__(self):
        return (
            f"SpectreDenoiser, {self.latent_length} steps of {self.latent_dimension} in patches of "
            f"{self.patch_size}, hidden {self.hidden_dimension}, depth {self.depth}, {self.num_heads} heads"
        )

    def __repr__(self):
        return self.__str__()


class SpectreLatentDiffusion:
    """
    Both stages around one VAEBlock. Stage 1 trains the autoencoder with a Scheduler moving the VAE's kl_weight and
    noise_scale, stage 2 freezes it and trains the denoiser on its latents. VAEBlock works on rows, so (B, N, H) is
    flattened to (B * N, H) inside it.

    The steps run forward and backward and return the loss; the caller steps its optimizers on the components, then
    calls update_average() for the denoiser.
    """

    def __init__(
        self,
        encoder,
        expand,
        decoder,
        vae: VAEBlock,
        denoiser: SpectreDenoiser,
        scheduler: Scheduler,
        vae_scheduler: Scheduler,
    ):
        """
        Parameters
        ----------
        encoder : (ids, mask) to y (B, N, H): embedding, Spectre blocks, SpectrePooledAttention
        expand : LatentExpand, N tokens back to T positions
        decoder : (hidden, mask) to logits: Spectre blocks and a head
        vae : VAEBlock(input_dimension=H, latent_dimension=C)
        denoiser : SpectreDenoiser over (B, N, C)
        scheduler : its total_steps is the number of noise levels
        vae_scheduler : moves "kl_weight" and "noise_scale" over the stage 1 steps
        """
        self.encoder, self.expand, self.decoder = encoder, expand, decoder
        self.vae, self.denoiser, self.scheduler, self.vae_scheduler = (
            vae,
            denoiser,
            scheduler,
            vae_scheduler,
        )
        self.reconstruction_loss = SparseCrossEntropyLoss()
        self.latent_mean = None
        self.latent_deviation = None
        self.average_weights = None

    def freeze_autoencoder(self) -> None:
        """Switch the encoder, VAE, expansion and decoder to inference, where optimizers skip them."""
        for component in (self.encoder, self.vae, self.expand, self.decoder):
            component.eval()

    def autoencoder_step(
        self, ids: NDArray, mask: NDArray, step: int, reconstruction_weight: float = 0.1
    ) -> float:
        """
        Parameters
        ----------
        ids : (B, T) token ids
        mask : (B, T), 1 for a real token and 0 for padding
        step : stage 1 step, read by vae_scheduler
        reconstruction_weight : weight of the squared error between y_hat and y

        Returns
        -------
        cross entropy + reconstruction_weight * latent reconstruction + kl_weight * KL
        """
        self.vae_scheduler.step(min(step, self.vae_scheduler.total_steps - 1))
        self.vae.kl_weight = self.vae_scheduler.current["kl_weight"]
        self.vae.noise_scale = self.vae_scheduler.current["noise_scale"]

        y = self.encoder.forward(ids, mask=mask)
        y_hat = self.vae.forward(y)
        logits = self.decoder.forward(self.expand.forward(y_hat, mask=mask), mask=mask)
        loss = self.reconstruction_loss.forward(logits, ids, mask)

        rows = y.shape[0] * y.shape[1]
        difference = y_hat - y
        gradient = self.expand.backward(
            self.decoder.backward(self.reconstruction_loss.backward())
        )
        gradient = gradient + reconstruction_weight * difference / rows
        self.encoder.backward(self.vae.backward(gradient))
        return float(
            loss
            + reconstruction_weight * 0.5 * np.sum(difference**2) / rows
            + self.vae.kl_weight * self.vae.kl_divergence
        )

    def fit_latent_statistics(self, batches) -> None:
        """
        Per-channel mean and deviation of the posterior means, used to standardize the diffusion latents.

        Parameters
        ----------
        batches : iterable of (ids, mask)
        """
        self.freeze_autoencoder()
        means = np.concatenate(
            [
                self.vae.encode(
                    self.encoder.forward(ids, mask=mask).reshape(
                        -1, self.vae.input_dimension
                    )
                )[0]
                for ids, mask in batches
            ]
        )
        self.latent_mean = means.mean(axis=0)
        self.latent_deviation = means.std(axis=0) + EPSILON

    def encode_latents(self, ids: NDArray, mask: NDArray) -> NDArray:
        """Standardized posterior means, (B, N, C)."""
        self.freeze_autoencoder()
        y = self.encoder.forward(ids, mask=mask)
        means = self.vae.encode(y.reshape(-1, self.vae.input_dimension))[0]
        return ((means - self.latent_mean) / self.latent_deviation).reshape(
            *y.shape[:2], -1
        )

    def decode_latents(self, latents: NDArray) -> NDArray:
        """Standardized latents (B, N, C) to logits."""
        self.freeze_autoencoder()
        y_hat = self.vae.decode(latents * self.latent_deviation + self.latent_mean)
        return self.decoder.forward(self.expand.forward(y_hat))

    def step_times(self, steps: NDArray) -> NDArray:
        """Flow time in [0, 1] of integer steps, shaped (B, 1, 1): 0 is clean, 1 pure noise."""
        return self.scheduler.linear_transition(0.0, 1.0, steps).reshape(-1, 1, 1)

    def denoiser_step(
        self,
        latents: NDArray,
        condition: Optional[NDArray] = None,
        drop_probability: float = 0.1,
        covariance_weight: float = 0.001,
    ) -> float:
        """
        Parameters
        ----------
        latents : (B, N, C), standardized
        condition : (B, N, condition_dimension), causal per step
        drop_probability : share of samples trained on the null condition, for classifier-free guidance
        covariance_weight : weight of the variational bound, which trains only the variance logits

        Returns
        -------
        velocity mean squared error + covariance_weight * total_steps * mean reverse-step KL
        """
        batch = len(latents)
        total_steps = self.scheduler.total_steps
        steps = RNG.integers(1, total_steps, size=batch)
        noise = RNG.standard_normal(latents.shape)
        time = self.step_times(steps)
        noisy = latents + (noise - latents) * time
        drop = None if condition is None else RNG.uniform(size=batch) < drop_probability

        prediction, logits = np.split(
            self.denoiser.forward(noisy, steps, condition, drop), 2, axis=-1
        )
        error = prediction - (noise - latents)
        simple = np.mean(error**2)

        bounded = (steps >= 2).reshape(-1, 1, 1)
        earlier = np.where(bounded, self.step_times(steps - 1), 0.5 * time)
        retained = (1.0 - time) / (1.0 - earlier)
        step_variance = time**2 - retained**2 * earlier**2
        posterior_variance = step_variance * earlier**2 / time**2
        noisy_weight = retained * earlier**2 / time**2
        clean_weight = (1.0 - earlier) * step_variance / time**2
        posterior_mean = noisy_weight * noisy + clean_weight * latents
        model_mean = noisy_weight * noisy + clean_weight * (noisy - time * prediction)

        fraction = activations.sigmoid(logits)
        bound_spread = np.log(step_variance) - np.log(posterior_variance)
        model_log_variance = np.log(posterior_variance) + fraction * bound_spread
        spread = (posterior_variance + (posterior_mean - model_mean) ** 2) / np.exp(
            model_log_variance
        )
        divergence = (
            bounded
            * 0.5
            * (model_log_variance - np.log(posterior_variance) + spread - 1.0)
        )
        bound_weight = covariance_weight * total_steps

        logits_gradient = (
            bound_weight
            * bounded
            * 0.5
            * (1.0 - spread)
            * bound_spread
            * fraction
            * (1.0 - fraction)
            / divergence.size
        )
        self.denoiser.backward(
            np.concatenate([2.0 * error / error.size, logits_gradient], axis=-1)
        )
        return float(simple + bound_weight * np.mean(divergence))

    def update_average(self, decay: float = 0.9999) -> None:
        """Exponential moving average of the denoiser's weights; call after each optimizer step."""
        weights = self.denoiser.get_weights()
        if self.average_weights is None:
            self.average_weights = copy.deepcopy(weights)
        else:
            blend_weights(self.average_weights, weights, decay)

    def sample_latents(
        self,
        num_samples: int,
        condition: Optional[NDArray] = None,
        guidance: float = 1.0,
        sampler_steps: int = 50,
    ) -> NDArray:
        """
        Euler integration of the velocity from pure noise to standardized latents, with the averaged weights when
        update_average() has been called.

        Parameters
        ----------
        condition : (num_samples, N, condition_dimension)
        guidance : classifier-free guidance scale; 1 uses the conditioned prediction alone
        sampler_steps : Euler steps

        Returns
        -------
        (num_samples, N, C)
        """
        channels = self.denoiser.latent_dimension
        trained_weights = None
        if self.average_weights is not None:
            trained_weights = copy.deepcopy(self.denoiser.get_weights())
            self.denoiser.set_weights(self.average_weights)
        self.denoiser.eval()

        x = RNG.standard_normal((num_samples, self.denoiser.latent_length, channels))
        steps = np.linspace(
            self.scheduler.total_steps - 1, 0, sampler_steps + 1
        ).astype(int)
        times = self.scheduler.linear_transition(0.0, 1.0, steps)
        guided = condition is not None and guidance != 1.0
        keep = np.zeros(num_samples, dtype=bool)
        for step, time, next_time in zip(steps[:-1], times[:-1], times[1:]):
            level = np.full(num_samples, step)
            prediction = self.denoiser.forward(x, level, condition, keep)[
                ..., :channels
            ]
            if guided:
                null = self.denoiser.forward(x, level, condition, ~keep)[..., :channels]
                prediction = null + guidance * (prediction - null)
            x = x + (next_time - time) * prediction

        self.denoiser.train()
        if trained_weights is not None:
            self.denoiser.set_weights(trained_weights)
        return x

    def generate(
        self,
        num_samples: int,
        condition: Optional[NDArray] = None,
        guidance: float = 1.0,
        sampler_steps: int = 50,
    ) -> NDArray:
        """Logits decoded from sampled latents, see sample_latents."""
        return self.decode_latents(
            self.sample_latents(num_samples, condition, guidance, sampler_steps)
        )

    def generate_from_prior(self, num_samples: int) -> NDArray:
        """Baseline with no diffusion: logits decoded from z ~ N(0, I) drawn independently per latent step."""
        self.freeze_autoencoder()
        tokens = self.denoiser.latent_length
        y_hat = self.vae.generate(num_samples * tokens).reshape(num_samples, tokens, -1)
        return self.decoder.forward(self.expand.forward(y_hat))
