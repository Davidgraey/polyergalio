"""
Noise layers for injection, adaptive diffusion and sampling, or AutoEncoder noising

SpatiallyAdaptiveNoiseSampler: noise sampling for the latent diffusion sampler, Spatially Adaptive Noise Injection
(Lavda et al. 2026) on a rectified flow, with the per-element uncertainty from a residual head trained on the squared
error of the clean estimate.

GaussianNoiseLayer: standard additive or multiplicative noise injection with a learned scale per feature.

VariationalNoiseLayer: reparameterized Gaussian latent with a learned Gaussian or mixture prior and a KL term, the
sampling half of a (GM)VAE as a layer that sits between two others in a Network.
"""

import math
from typing import Optional

import numpy as np
from numpy.typing import NDArray

from polyergalio.models.activations import softmax
from polyergalio.models.constants import LOG_SCALE_BOUND, LOG_VARIANCE_BOUND
from polyergalio.models.layers.autoencoder_layers import (
    gaussian_kl,
)
from polyergalio.models.layers.basic_layers import RNG, FullyConnectedLayer, Layer
from polyergalio.models.validation import check_mask_shape, check_range
from polyergalio.utilities import (
    gaussian_log_density,
    log_sum_exp,
    soft_bound,
    soft_bound_derivative,
)

complementary_error = np.vectorize(math.erfc, otypes=[float])


class SpatiallyAdaptiveNoiseSampler(Layer):
    """
    Spatially Adaptive Noise Injection, SANI (Lavda et al. 2026), as one reverse step of a rectified flow, x_t to x_s
    with s < t, injecting noise where the latent is uncertain.

        clean = x_t - t * velocity
        noise = x_t + (1 - t) * velocity
        log v = variance_head(features)
        gate = erfc(sqrt(tolerance / (2 v)))
        injected = clean_weight ** 2 * v + gate * posterior_variance        at most s ** 2
        x_s = (1 - s) * clean + sqrt(s ** 2 - injected) * noise + sqrt(injected) * z,    z ~ N(0, I)

    v is the residual head's estimate of the variance of the clean latent given x_t
    With nothing injected the step is the Euler step
    a step that ends at s = 0 is deterministic.

    Calibration is learned from features - the residual head on weak features can’t tell positions apart.
        We could use features from a conditioned denoiser on x_t and t.
        The residual head is a linear layer from the denoiser's features to log(v), bounded by soft_bound.
        Given
    clean_target in training, forward caches calibration_loss: the Gaussian negative log-likelihood of the squared
    residual (clean_target - clean) ** 2 under v, averaged over valid elements. The residual is detached from the
    velocity. backward adds calibration_weight times its gradient to the head and the features.

    Inputs: noisy latents (B, N, C),
    denoiser output (B, N, C + F), the velocity then F features.
    timesteps, next_timesteps, clean_target and mask are keywords, so in a Network
        `net(x, timesteps=steps, clean_target=x0)`

    Output shape: (B, N, C)
    """

    preserves_shape = True
    parameter_names = ("variance_head",)
    cache_names = (
        "time",
        "earlier",
        "kept",
        "injected",
        "draw",
        "noise_estimate",
        "live",
        "floored",
        "clean_weight",
        "posterior_variance",
        "log_variance",
        "reach",
        "uncertainty",
        "calibration_gradient",
    )

    def __init__(
        self,
        total_steps: int,
        latent_dimension: int,
        feature_dimension: Optional[int] = None,
        tolerance: float | NDArray = 0.01,
        floor: float = 1e-8,
        calibration_weight: float = 1.0,
    ):
        """
        Parameters
        ----------
        total_steps : noise levels of the diffusion scheduler. Step k is flow time k / (total_steps - 1)
        latent_dimension : width C of the latents and of the velocity
        feature_dimension : width F of the features the head reads; latent_dimension if None
        tolerance : uncertainty scale of the gate, one value or one per latent channel (C,), such as per frequency
            bin. Larger values inject less noise
        floor : lower bound on the uncertainty
        calibration_weight : weight of the calibration loss; 0 turns it off
        """
        super().__init__()
        self.total_steps = total_steps
        self.latent_dimension = latent_dimension
        self.feature_dimension = (
            latent_dimension if feature_dimension is None else feature_dimension
        )

        tolerance = np.asarray(tolerance, dtype=float)
        assert tolerance.ndim == 0 or tolerance.shape == (latent_dimension,), (
            f"tolerance must be a scalar or shape ({latent_dimension},), got {tolerance.shape}"
        )
        self.tolerance = float(tolerance) if tolerance.ndim == 0 else tolerance

        self.floor = floor
        self.calibration_weight = calibration_weight
        self.calibration_loss = 0.0
        self.variance_head = FullyConnectedLayer(
            self.feature_dimension,
            latent_dimension,
            "linear",
            initialization_override="zeros",
        )
        self.declare_shapes(
            inputs=((latent_dimension,), (latent_dimension + self.feature_dimension,)),
            outputs=((latent_dimension,),),
        )
        self.zero_gradients()

    def step_times(self, steps: NDArray) -> NDArray:
        """Flow time in [0, 1] of integer steps, shaped (B, 1, 1)."""
        return (np.asarray(steps, dtype=float) / (self.total_steps - 1)).reshape(
            -1, 1, 1
        )

    def forward(
        self,
        noisy_latents: NDArray,
        prediction: NDArray,
        timesteps: Optional[NDArray] = None,
        next_timesteps: Optional[NDArray] = None,
        clean_target: Optional[NDArray] = None,
        mask: Optional[NDArray] = None,
    ) -> NDArray:
        """
        Parameters
        ----------
        noisy_latents : (B, N, C) at timesteps
        prediction : (B, N, C + F) denoiser output, velocity then features
        timesteps : (B,) integer steps, at least 1
        next_timesteps : (B,) integer steps to move to, below timesteps; timesteps - 1 if None
        clean_target : (B, N, C) clean latents; in training, caches calibration_loss
        mask : (B, N), 1 for a real position and 0 for padding; weights the calibration loss only

        Returns
        -------
        (B, N, C) latents at next_timesteps
        """
        assert timesteps is not None, "timesteps are required"
        steps = np.asarray(timesteps)
        earlier_steps = (
            steps - 1 if next_timesteps is None else np.asarray(next_timesteps)
        )
        assert (
            np.all(steps >= 1)
            and np.all(earlier_steps < steps)
            and np.all(earlier_steps >= 0)
        ), "timesteps must be at least 1 and next_timesteps must fall in [0, timesteps)"

        time, earlier = self.step_times(steps), self.step_times(earlier_steps)
        final = earlier == 0.0
        positive = np.where(final, 0.5 * time, earlier)

        retained = (1.0 - time) / (1.0 - positive)
        step_variance = (time**2) - (retained**2) * (positive**2)
        posterior_variance = step_variance * (positive**2) / (time**2)
        clean_weight = (1.0 - positive) * step_variance / (time**2)

        velocity = prediction[..., : self.latent_dimension]
        features = prediction[..., self.latent_dimension :]
        log_variance = soft_bound(self.variance_head(features), LOG_VARIANCE_BOUND)

        raw = np.exp(log_variance)
        floored = raw <= self.floor
        uncertainty = np.maximum(raw, self.floor)
        reach = np.sqrt(self.tolerance / (2.0 * uncertainty))

        limit = earlier**2
        injected = (clean_weight**2) * uncertainty + (
            complementary_error(reach) * posterior_variance
        )
        live = ~final & (injected < limit)
        injected = np.where(final, 0.0, np.minimum(injected, limit))
        kept = np.sqrt(limit - injected)

        clean = noisy_latents - time * velocity
        noise_estimate = noisy_latents + (1.0 - time) * velocity
        draw = RNG.standard_normal(noisy_latents.shape)

        if self.training:
            self.time, self.earlier, self.kept, self.injected = (
                time,
                earlier,
                kept,
                injected,
            )
            self.draw, self.noise_estimate, self.live, self.floored = (
                draw,
                noise_estimate,
                live,
                floored,
            )
            self.clean_weight, self.posterior_variance = (
                clean_weight,
                posterior_variance,
            )
            self.log_variance, self.reach, self.uncertainty = (
                log_variance,
                reach,
                uncertainty,
            )
            self.calibration_loss, self.calibration_gradient = 0.0, None
            if clean_target is not None:
                valid = (
                    np.ones(noisy_latents.shape[:-1])
                    if mask is None
                    else np.asarray(mask, dtype=float)
                )
                rows = (valid / max(valid.sum(), 1.0))[..., None]
                scaled_residual = (clean_target - clean) ** 2 * np.exp(-log_variance)
                width = self.latent_dimension
                self.calibration_loss = float(
                    (rows * 0.5 * (log_variance + scaled_residual)).sum() / width
                )
                self.calibration_gradient = rows * 0.5 * (1.0 - scaled_residual) / width

        return (
            (1.0 - earlier) * clean + kept * noise_estimate + np.sqrt(injected) * draw
        )

    def backward(self, incoming_gradient: NDArray) -> tuple[NDArray, NDArray]:
        """
        Returns
        -------
        gradient with respect to the noisy latents and to the denoiser output, velocity then features
        """
        clean_scale = 1.0 - self.earlier
        noisy_gradient = incoming_gradient * (clean_scale + self.kept)
        velocity_gradient = incoming_gradient * (
            self.kept * (1.0 - self.time) - clean_scale * self.time
        )

        deviation = np.where(self.live, np.sqrt(self.injected), 1.0)
        kept = np.where(self.live, self.kept, 1.0)
        injected_gradient = (
            self.live
            * incoming_gradient
            * 0.5
            * (self.draw / deviation - self.noise_estimate / kept)
        )

        gate_slope = (
            np.exp(-(self.reach**2)) * self.reach / (np.sqrt(np.pi) * self.uncertainty)
        )
        uncertainty_gradient = (
            ~self.floored
            * injected_gradient
            * (self.clean_weight**2 + self.posterior_variance * gate_slope)
        )
        log_variance_gradient = uncertainty_gradient * self.uncertainty
        if self.calibration_gradient is not None:
            log_variance_gradient = (
                log_variance_gradient
                + self.calibration_weight * self.calibration_gradient
            )

        features_gradient = self.variance_head.backward(
            log_variance_gradient
            * soft_bound_derivative(self.log_variance, LOG_VARIANCE_BOUND)
        )
        return noisy_gradient, np.concatenate(
            [velocity_gradient, features_gradient], axis=-1
        )

    def __str__(self):
        return (
            f"SpatiallyAdaptiveNoiseSampler over {self.total_steps} steps, {self.latent_dimension} latent and "
            f"{self.feature_dimension} feature channels, tolerance {np.array2string(np.asarray(self.tolerance), precision=3)}"
        )

    def __repr__(self):
        return self.__str__()


class GaussianNoiseLayer(Layer):
    """
    Gaussian noise injection with a learned scale per feature, active only in training.

        additive:        y = x + noise_scale * exp(log_scale) * eps
        multiplicative:  y = x * (1 + noise_scale * exp(log_scale) * eps)

    log_scale is smoothly bounded to (-LOG_SCALE_BOUND, LOG_SCALE_BOUND). The task loss alone drives the scale toward
    zero, so entropy_weight adds -entropy_weight * sum(log_scale) to the loss, a reward for keeping noise. noise_scale
    is a plain attribute meant to be set from a Scheduler. Eval is the identity.

    Accepts any shape (..., dimension). entropy caches the sum of the bounded log scales from the last training forward.
    """

    preserves_shape = True
    parameter_names = ("log_scale",)
    cache_names = ("input", "noise", "applied_noise_scale")

    def __init__(
        self,
        dimension: int,
        initial_scale: float = 0.1,
        multiplicative: bool = False,
        entropy_weight: float = 0.001,
        noise_scale: float = 1.0,
    ):
        """
        Parameters
        ----------
        dimension : width of the features that receive noise
        initial_scale : starting standard deviation of the noise, between exp(-LOG_SCALE_BOUND) and exp(LOG_SCALE_BOUND)
        multiplicative : scale the noise by the input, as in Gaussian dropout
        entropy_weight : weight of the log-scale reward in the loss; 0 lets the scale shrink freely. 0.001
        noise_scale : multiplier on the sampled noise; 0 turns the noise off
        """
        super().__init__()
        log_initial = np.log(initial_scale)
        assert abs(log_initial) < LOG_SCALE_BOUND, (
            "initial_scale is outside the bounded range"
        )
        self.dimension = dimension
        self.initial_scale = initial_scale
        self.multiplicative = multiplicative
        self.entropy_weight = entropy_weight
        self.noise_scale = noise_scale
        self.entropy = 0.0
        self.log_scale = np.full(
            (1, dimension), LOG_SCALE_BOUND * np.arctanh(log_initial / LOG_SCALE_BOUND)
        )
        self.declare_shapes(inputs=((dimension,),), outputs=((dimension,),))
        self.zero_gradients()

    @property
    def scale(self) -> NDArray:
        """Learned standard deviation per feature, (1, dimension), before noise_scale."""
        return np.exp(soft_bound(self.log_scale, LOG_SCALE_BOUND))

    def forward(self, incoming_x: NDArray, mask: Optional[NDArray] = None) -> NDArray:
        """
        Parameters
        ----------
        incoming_x : (..., dimension)
        mask : unused; noise is applied per element regardless of padding, accepted for pass-through compatibility

        Returns
        -------
        incoming_x with noise in training, unchanged in eval
        """
        if not self.training:
            return incoming_x
        bounded = soft_bound(self.log_scale, LOG_SCALE_BOUND)
        noise = RNG.standard_normal(incoming_x.shape, dtype=incoming_x.dtype)
        amplitude = self.noise_scale * np.exp(bounded) * noise
        self.entropy = float(bounded.sum())
        self.input, self.noise, self.applied_noise_scale = (
            incoming_x,
            noise,
            self.noise_scale,
        )
        return (
            incoming_x * (1.0 + amplitude)
            if self.multiplicative
            else incoming_x + amplitude
        )

    def backward(self, incoming_grad: NDArray) -> NDArray:
        """
        Parameters
        ----------
        incoming_grad : gradient of the loss with respect to the output

        Returns
        -------
        gradient with respect to the input; gradient_log_scale includes the entropy reward
        """
        if self.noise is None:
            return incoming_grad
        bounded = soft_bound(self.log_scale, LOG_SCALE_BOUND)
        scale = self.applied_noise_scale * np.exp(bounded)
        features = incoming_grad.reshape(-1, self.dimension)
        sensitivity = self.noise.reshape(-1, self.dimension)
        gradient = incoming_grad
        if self.multiplicative:
            sensitivity = sensitivity * self.input.reshape(-1, self.dimension)
            gradient = incoming_grad * (1.0 + scale * self.noise)
        scale_gradient = (features * sensitivity).sum(
            axis=0, keepdims=True
        ) * scale - self.entropy_weight
        self.accumulate_gradient("log_scale", scale_gradient * soft_bound_derivative(bounded, LOG_SCALE_BOUND))
        return gradient

    def __str__(self):
        kind = "multiplicative" if self.multiplicative else "additive"
        return f"GaussianNoiseLayer, {kind} noise over {self.dimension} features, initial scale {self.initial_scale}"

    def __repr__(self):
        return self.__str__()


class VariationalNoiseLayer(Layer):
    """
    Reparameterized Gaussian latent with a learned prior, the sampling half of a (GM)VAE.

    The input is the posterior's parameters, mean then log variance, so a FullyConnectedLayer of width 2 * latent_dimension
    in front makes the encoder and the layers behind make the decoder. The output is the latent
    z = mean + noise_scale * std * eps in training and the mean in eval.

    The prior is a mixture of num_components diagonal Gaussians with learned means, log variances and mixture logits;
    one component is a single learned Gaussian starting at N(0, I). With one component the KL is analytic; with more it
    is the single-sample estimate log q(z) - log p(z), z drawn from q. Log variances are bounded by soft_bound.

    forward caches kl_divergence, KL(q || p) averaged over valid rows. backward adds kl_weight times its gradient, for the
    input and the prior, to the incoming gradient. The KL is that of q itself; noise_scale only scales the draw.
    kl_weight and noise_scale are plain attributes meant to be set from a Scheduler.

    Accepts (..., 2 * latent_dimension) and returns (..., latent_dimension).
    """

    parameter_names = ("prior_means", "prior_log_variances", "prior_logits")
    cache_names = (
        "in_shape",
        "valid",
        "mean",
        "log_variance",
        "noise",
        "sample",
        "responsibilities",
        "applied_noise_scale",
    )

    def __init__(
        self,
        latent_dimension: int,
        num_components: int = 1,
        learn_prior: bool = True,
        kl_weight: float = 1.0,
        noise_scale: float = 1.0,
    ):
        """
        Parameters
        ----------
        latent_dimension : width of the latent z
        num_components : mixture components of the prior
        learn_prior : update the prior's parameters; False keeps them at their initial values
        kl_weight : weight of the KL term in the loss; 0 turns the prior off
        noise_scale : multiplier on the sampled noise; 0 makes the latent deterministic
        """
        super().__init__()
        check_range("num_components", num_components, 1)
        self.latent_dimension = latent_dimension
        self.num_components = num_components
        self.learn_prior = learn_prior
        self.kl_weight = kl_weight
        self.noise_scale = noise_scale
        self.kl_divergence = 0.0

        shape = (num_components, latent_dimension)
        self.prior_means = (
            RNG.standard_normal(shape) if num_components > 1 else np.zeros(shape)
        )
        self.prior_log_variances = np.zeros(shape)
        self.prior_logits = np.zeros(num_components)

        self.declare_shapes(
            inputs=((2 * latent_dimension,),), outputs=((latent_dimension,),)
        )
        self.zero_gradients()

    @property
    def mixture_weights(self) -> NDArray:
        """Prior mixture weights, (num_components,)."""
        return softmax(self.prior_logits)

    def sample_prior(self, num_samples: int) -> NDArray:
        """num_samples latents drawn from the prior, (num_samples, latent_dimension)."""
        components = RNG.choice(
            self.num_components, size=num_samples, p=self.mixture_weights
        )
        deviations = np.exp(
            0.5 * soft_bound(self.prior_log_variances, LOG_VARIANCE_BOUND)
        )[components]
        return self.prior_means[components] + deviations * RNG.standard_normal(
            (num_samples, self.latent_dimension)
        )

    def forward(self, incoming_x: NDArray, mask: Optional[NDArray] = None) -> NDArray:
        """
        Parameters
        ----------
        incoming_x : (..., 2 * latent_dimension), posterior mean then log variance
        mask : matching incoming_x's leading axes, 1 for a real row and 0 for padding

        Returns
        -------
        (..., latent_dimension) latent; the posterior mean in eval
        """
        width = self.latent_dimension
        assert incoming_x.shape[-1] == 2 * width, (
            f"expected a last axis of {2 * width}, got {incoming_x.shape[-1]}"
        )
        in_shape = incoming_x.shape
        parameters = incoming_x.reshape(-1, 2 * width)
        mean = parameters[:, :width]
        if not self.training:
            return mean.reshape(in_shape[:-1] + (width,))
        check_mask_shape(mask, in_shape[:-1])
        valid = (
            np.ones(len(parameters), dtype=parameters.dtype)
            if mask is None
            else mask.reshape(-1).astype(parameters.dtype)
        )
        rows = valid / max(valid.sum(), 1.0)

        log_variance = soft_bound(parameters[:, width:], LOG_VARIANCE_BOUND)
        deviation = np.exp(0.5 * log_variance)
        noise = RNG.standard_normal(mean.shape, dtype=parameters.dtype)
        sample = mean + deviation * noise
        prior_log_variances = soft_bound(self.prior_log_variances, LOG_VARIANCE_BOUND)

        responsibilities = None
        if self.num_components == 1:
            divergence = gaussian_kl(
                mean, log_variance, self.prior_means, prior_log_variances
            )
        else:
            log_weights = np.log(self.mixture_weights)
            component = log_weights + gaussian_log_density(
                sample[:, None, :], self.prior_means[None], prior_log_variances[None]
            )
            evidence = log_sum_exp(component)
            responsibilities = np.exp(component - evidence[:, None])
            divergence = gaussian_log_density(sample, mean, log_variance) - evidence

        self.kl_divergence = float((rows * divergence).sum())
        self.in_shape, self.valid = in_shape, valid
        self.mean, self.log_variance, self.noise = mean, log_variance, noise
        self.sample, self.responsibilities = sample, responsibilities
        self.applied_noise_scale = self.noise_scale
        latent = mean + self.noise_scale * deviation * noise
        return latent.reshape(in_shape[:-1] + (width,))

    def backward(self, incoming_grad: NDArray) -> NDArray:
        """
        Parameters
        ----------
        incoming_grad : (..., latent_dimension) gradient of the reconstruction loss, averaged over rows, with respect to z

        Returns
        -------
        (..., 2 * latent_dimension) gradient of the negative ELBO with respect to the posterior mean and log variance
        """
        width = self.latent_dimension
        delta = incoming_grad.reshape(-1, width)
        weights = (self.valid / max(self.valid.sum(), 1.0)) * self.kl_weight
        deviation = np.exp(0.5 * self.log_variance)
        prior_log_variances = soft_bound(self.prior_log_variances, LOG_VARIANCE_BOUND)
        precision = np.exp(-prior_log_variances)
        learned = float(self.learn_prior)

        if self.num_components == 1:
            offset = self.mean - self.prior_means
            mean_divergence = offset * precision
            log_variance_divergence = 0.5 * (
                np.exp(self.log_variance) * precision - 1.0
            )
            prior_mean_gradient = -(weights[:, None] * mean_divergence).sum(
                axis=0, keepdims=True
            )
            prior_log_variance_gradient = (
                weights[:, None]
                * 0.5
                * (1.0 - (np.exp(self.log_variance) + offset**2) * precision)
            ).sum(axis=0, keepdims=True)
            prior_logit_gradient = np.zeros(1)
        else:
            offset = self.sample[:, None, :] - self.prior_means[None]
            pull = self.responsibilities[:, :, None] * offset * precision[None]
            mean_divergence = pull.sum(axis=1)
            log_variance_divergence = (
                -0.5 + 0.5 * deviation * self.noise * mean_divergence
            )
            prior_mean_gradient = -(weights[:, None, None] * pull).sum(axis=0)
            prior_log_variance_gradient = 0.5 * (
                weights[:, None, None]
                * self.responsibilities[:, :, None]
                * (1.0 - offset**2 * precision[None])
            ).sum(axis=0)
            prior_logit_gradient = -(
                weights[:, None] * (self.responsibilities - self.mixture_weights)
            ).sum(axis=0)

        self.accumulate_gradient("prior_means", learned * prior_mean_gradient)
        self.accumulate_gradient(
            "prior_log_variances",
            learned * prior_log_variance_gradient * soft_bound_derivative(prior_log_variances, LOG_VARIANCE_BOUND),
        )
        self.accumulate_gradient("prior_logits", learned * prior_logit_gradient)

        mean_gradient = delta + weights[:, None] * mean_divergence
        log_variance_gradient = (
            delta * 0.5 * self.applied_noise_scale * deviation * self.noise
            + weights[:, None] * log_variance_divergence
        ) * soft_bound_derivative(self.log_variance, LOG_VARIANCE_BOUND)
        return np.concatenate([mean_gradient, log_variance_gradient], axis=-1).reshape(
            self.in_shape
        )

    def __str__(self):
        return (
            f"VariationalNoiseLayer, {self.latent_dimension}-d latent, prior of {self.num_components} "
            f"component{'s' if self.num_components > 1 else ''}, kl weight {self.kl_weight}"
        )

    def __repr__(self):
        return self.__str__()
