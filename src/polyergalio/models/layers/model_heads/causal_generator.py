"""
CausalGeneratorBlock: a stack of causal decoder blocks with an output head
trained on whole sequences and run one step at a time to generate, with optional multi-token prediction depths that can
    also draft tokens for speculative generation/decoding.
"""
from contextlib import contextmanager
from typing import Callable, Optional

import numpy as np
from numpy.typing import NDArray

from polyergalio.models.layers.attention.attention_configs import CausalBlockConfig, MultiTokenPredictionConfig
from polyergalio.models.layers.attention.causal_layers import CausalBlock, MultiTokenPrediction
from polyergalio.models.layers.basic_layers import FullyConnectedLayer, Layer
from polyergalio.models.layers.layer_configs import FullyConnectedConfig
from polyergalio.models.layers.layer_utils import build_layer
from polyergalio.models.layers.model_heads.model_head_configs import (
    GeneratorHeadConfig,
    LowRankBottleNeckConfig,
    MixtureDensityHeadConfig,
)
from polyergalio.models.layers.model_heads.prediction_heads import LowRankBottleNeck, MixtureDensityHead

GENERATOR_HEADS = {
    FullyConnectedConfig: FullyConnectedLayer,
    LowRankBottleNeckConfig: LowRankBottleNeck,
    MixtureDensityHeadConfig: MixtureDensityHead,
}


def shift_left(values: NDArray, steps: int) -> NDArray:
    """values[:, t + steps] at position t, zero filled at the end"""
    shifted = np.zeros_like(values)
    if steps < values.shape[1]:
        shifted[:, : values.shape[1] - steps] = values[:, steps:]
    return shifted


def shift_right(values: NDArray, steps: int) -> NDArray:
    """values[:, t - steps] at position t, zero filled at the start"""
    shifted = np.zeros_like(values)
    if steps < values.shape[1]:
        shifted[:, steps:] = values[:, : values.shape[1] - steps]
    return shifted


def drafts_agree(draft: NDArray, target: NDArray, tolerance: Optional[float] = None) -> NDArray:
    """
    (batch,) True where a draft matches the main model's own draw
    if tolerance is None, exac matches are checked. Otherwise, within tolerance on generated "draft" steps
    """
    batch = draft.shape[0]
    if tolerance is None:
        return (draft == target).reshape(batch, -1).all(axis=1)
    return (np.abs(draft - target) <= tolerance).reshape(batch, -1).all(axis=1)


def check_widths(layers: list[Layer], head: Layer) -> None:
    """Raise ValueError unless every block and depth has one hidden width and the head reads it."""
    widths = {layer.hidden_dimension for layer in layers} | {head.shapes["input"][0][-1]}
    if len(widths) > 1:
        raise ValueError(f"the blocks, depths and head must share one hidden width, got {sorted(widths)}")


class CausalGeneratorBlock(Layer):
    """
    A stack of causal decoder blocks with an output head, trained on whole sequences and run one step at a time to
    generate.

    Structure
    ---------
    Every part is built from its config; the generator checks that the widths agree.

        input --> block_1 --> ... --> block_L --> head              prediction of step t + 1
                                          |
                                          +--> depth_2 --> head     prediction of step t + 2
                                                  |
                                                  +--> depth_3 --> head    prediction of step t + 3  ...

    blocks : CausalBlocks, the main model, around any causal decoders: SpectreDecoderAttention,
        SpectreLatentDecoderAttention, FDADecoder, FDMADecoder, LatentDecoderAttention,
        WindowedLatentDecoderAttention, MultiScaleWindowDecoderAttention or LinearDecoderAttention. Fixed-window
        decoders (Spectre, FDA, FDMA) must share one sequence_length.
    head : one of GENERATOR_HEADS, reading the hidden width, e.g. a MixtureDensityHead for continuous latents or a linear
        FullyConnectedLayer for token logits.
    depths : MultiTokenPrediction layers for multi-token prediction, DeepSeek-V3 style. Each wraps its own
        CausalBlock, whose decoder can differ from the main blocks'.

    Multi-token prediction
    ----------------------
    With M - 1 depths the generator predicts M steps ahead. Depth m reads depth m - 1's hidden state together with
    the true input m - 1 steps later (peek_data, the input itself by default), so position t at depth m predicts step
    t + m. The depths give the main blocks a training signal about steps further ahead; generate uses the main blocks
    and head alone, and generate_speculative uses the depths to draft.

    Pair it with MultiStepLossWrapper, which scores entry m - 1 against the target m steps ahead.

    Speculative generation
    ----------------------
    generate_speculative drafts up to M - 1 steps with the depths, then runs the main blocks once over all of them
    and keeps the drafts the main model agrees with, plus its own next draw. Drafts the main model rejects are
    rewound. With tolerance=None a draft is kept only when it equals the main model's own draw, so with a
    deterministic sample (temperature 0) the result is the same as generate, up to the padding draws after a sequence
    stops; a tolerance keeps close drafts too.

    It is faster than generate only when a main step costs well more than drafting: several main blocks against
    one-block depths, high agreement, and decoders with a multi-token path (latent, windowed, multi-scale window,
    linear). Spectre, FDA and FDMA decode one token at a time, so they give the same output with no speed-up.

    Shapes
    ------
    Input: (batch, sequence, hidden_dimension)
    Output: the head's output per position, (batch, sequence, ...), or (batch, sequence, M, ...) with depths
    Fixed-window decoders expect sequence == their sequence_length in training.

    Usage
    -----
        attention = LatentDecoderAttentionConfig(hidden_dimension=hidden, num_heads=4, kv_rank=16)
        block = CausalBlockConfig(attention_config=attention)
        head = FullyConnectedConfig(input_dimension=hidden, output_dimension=vocabulary, activation_type="linear")

        generator = CausalGeneratorBlock(
            block_configs=[block] * 6,
            head_config=head,
            depth_configs=[MultiTokenPredictionConfig(block_config=block)] * 2,
        )
        network = Network([TextEmbedding(vocabulary, hidden), generator])
        loss = MultiStepLossWrapper(SparseCrossEntropyLoss, num_future_steps=3)

        prediction = network.forward(tokens, mask=mask)          # (batch, sequence, 3, vocabulary)
        loss.forward(prediction, tokens, mask)
        network.backward(loss.backward())

        greedy = lambda logits, temperature, rng: np.argmax(logits, axis=-1)
        embed = lambda token, step: embedding.forward(token)
        result = generator.generate_speculative(embedding.forward(prompt), 40, sample=greedy, feedback=embed)

    Decoding
    --------
    eval() first, or use `with generator.inference():`.
        reset_state(batch_size)            empty decoding state, main blocks and depths
        prefill(prompt, mask)              cache a prompt, return the head's output at its last position
        decode_step(input_t, valid)        add one input, return the head's output for it
        decode_steps(inputs, valid)        add several inputs at once, return the head's output for each
        rewind(num_steps)                  forget the last num_steps inputs of the latest decode_steps
        get_decode_state / set_decode_state    save and restore every block's and depth's decoding state
        generate(...)                      prefill, then sample and feed each draw back
        generate_speculative(...)          the same draws, drafted by the depths and checked by the main blocks
        decode_error(inputs)               largest gap between decoding and the training forward, a self-check
    """
    cache_names = ("has_peek",)

    def __init__(
        self,
        block_configs: list[CausalBlockConfig],
        head_config: GeneratorHeadConfig,
        depth_configs: Optional[list[MultiTokenPredictionConfig]] = None,
    ):
        """
        Parameters
        ----------
        block_configs : settings of the main causal blocks, first to last; repeat a config for identical blocks
        head_config : settings of the output head that the main blocks and the depths share
        depth_configs : settings of the prediction depths for steps 2, 3, ... ahead, in order; None or empty for
            next-step only
        """
        super().__init__()
        if not block_configs:
            raise ValueError("CausalGeneratorBlock needs at least one block")
        self.block_configs = list(block_configs)
        self.head_config = head_config
        self.depth_configs = list(depth_configs or [])

        blocks = [CausalBlock(**vars(config)) for config in self.block_configs]
        head = build_layer(head_config, GENERATOR_HEADS)
        depths = [MultiTokenPrediction(**vars(config)) for config in self.depth_configs]
        self.hidden_dimension = blocks[0].hidden_dimension
        check_widths(blocks + depths, head)
        self.num_blocks = len(blocks)
        self.num_future_steps = 1 + len(depths)

        block_names = tuple(f"block_{n}" for n in range(1, self.num_blocks + 1))
        depth_names = tuple(f"depth_{m}" for m in range(2, self.num_future_steps + 1))
        for name, layer in zip(block_names + depth_names, blocks + depths):
            setattr(self, name, layer)
        self.head = head
        self.parameter_names = block_names + ("head",) + depth_names

        windows = {layer.sequence_length for layer in blocks + depths} - {None}
        if len(windows) > 1:
            raise ValueError(f"fixed-window decoders must share one sequence_length, got {sorted(windows)}")
        self.sequence_length = windows.pop() if windows else None

        output_shape = head.shapes["output"][0]
        if depths:
            output_shape = (self.num_future_steps, *output_shape)
        self.declare_shapes(inputs=((None, self.hidden_dimension),), outputs=(output_shape,))
        self.zero_gradients()

    @property
    def blocks(self) -> list[Layer]:
        return [getattr(self, f"block_{n}") for n in range(1, self.num_blocks + 1)]

    @property
    def depths(self) -> list[Layer]:
        return [self.get_depth(m) for m in range(2, self.num_future_steps + 1)]

    def get_depth(self, steps_ahead: int) -> Layer:
        """The depth that predicts steps_ahead steps ahead, for 2 to num_future_steps."""
        return getattr(self, f"depth_{steps_ahead}")

    # ------------- training
    def trunk_forward(self, input_data: NDArray, mask: Optional[NDArray] = None) -> NDArray:
        """The last main block's hidden state, (batch, sequence, hidden_dimension)."""
        hidden = input_data
        for block in self.blocks:
            hidden = block(hidden, mask=mask)
        return hidden

    def forward(self, input_data: NDArray, mask: Optional[NDArray] = None, peek_data: Optional[NDArray] = None) -> NDArray:
        """
        Parameters
        ----------
        input_data : (batch, sequence, hidden_dimension)
        mask : (batch, sequence), 1 for a real token and 0 for padding
        peek_data : (batch, sequence, hidden_dimension) the inputs the depths read for later steps; input_data when
            None. Unused without depths

        Returns
        -------
        the head's output at every position, each reading only itself and earlier positions;
        with depths (batch, sequence, num_future_steps, ...), where entry m - 1 at position t describes step t + m
        """
        if self.num_future_steps == 1:
            return self.head(self.trunk_forward(input_data, mask))

        self.has_peek = peek_data is not None
        peek = input_data if peek_data is None else peek_data
        mask = np.ones(input_data.shape[:2], dtype=input_data.dtype) if mask is None else mask

        hidden = self.trunk_forward(input_data, mask)
        hiddens = [hidden]
        for m, depth in enumerate(self.depths, start=2):
            reach = m - 1
            hidden = depth(hidden, shift_left(peek, reach), mask=mask * shift_left(mask, reach))
            hiddens.append(hidden)
        return self.head(np.stack(hiddens, axis=2))

    def backward(self, incoming_gradient: NDArray) -> NDArray | tuple[NDArray, NDArray]:
        """
        Returns
        -------
        the gradient with respect to input_data, paired with the gradient with respect to peek_data when forward was
        given one
        """
        head_gradient = self.head.backward(incoming_gradient)
        peek_gradient = None
        if self.num_future_steps == 1:
            gradient = head_gradient
        else:
            carried = np.zeros_like(head_gradient[:, :, 0])
            peek_gradient = np.zeros_like(carried)
            for m in range(self.num_future_steps, 1, -1):
                carried, from_peek = self.get_depth(m).backward(head_gradient[:, :, m - 1] + carried)
                peek_gradient += shift_right(from_peek, m - 1)
            gradient = head_gradient[:, :, 0] + carried

        for block in reversed(self.blocks):
            gradient = block.backward(gradient)
        if peek_gradient is None:
            return gradient
        if self.has_peek:
            return gradient, peek_gradient
        return gradient + peek_gradient

    # ------------- decoding -------------
    @contextmanager
    def inference(self):
        """Run in inference mode, then restore the previous mode; nothing changes when already in inference mode."""
        if not self.training:
            yield self
            return
        self.eval()
        try:
            yield self
        finally:
            self.train()

    def reset_state(self, batch_size: int) -> None:
        """Start an empty decoding state for batch_size sequences, in every block and depth."""
        for layer in self.blocks + self.depths:
            layer.reset_state(batch_size)

    def trunk_step(self, input_t: NDArray, valid=True) -> NDArray:
        """The last main block's hidden state for one new input, (batch, hidden_dimension)."""
        hidden = input_t
        for block in self.blocks:
            hidden = block.decode_step(hidden, valid=valid)
        return hidden

    def trunk_steps(self, input_data: NDArray, valid=True) -> NDArray:
        """The last main block's hidden state for several new inputs, (batch, steps, hidden_dimension)."""
        hidden = input_data
        for block in self.blocks:
            hidden = block.decode_steps(hidden, valid=valid)
        return hidden

    def trunk_prefill(self, input_data: NDArray, mask: Optional[NDArray] = None) -> NDArray:
        """Cache a prompt in the main blocks, returning the last block's hidden state at every position."""
        valid = True if mask is None else mask > 0
        for block in self.blocks:
            block.reset_state(input_data.shape[0])
        return self.trunk_steps(input_data, valid)

    def prefill(self, input_data: NDArray, mask: Optional[NDArray] = None) -> NDArray:
        """
        Parameters
        ----------
        input_data : (batch, length, hidden_dimension) prompt
        mask : (batch, length), 1 for a real token and 0 for padding

        Returns
        -------
        (batch, ...) the head's output at the last prompt position
        """
        hidden = input_data
        for block in self.blocks[:-1]:
            block.reset_state(input_data.shape[0])
            hidden = block.decode_steps(hidden, valid=True if mask is None else mask > 0)
        return self.head(self.blocks[-1].prefill(hidden, mask=mask))

    def decode_step(self, input_t: NDArray, valid=True) -> NDArray:
        """
        Parameters
        ----------
        input_t : (batch, hidden_dimension) new input
        valid : bool or (batch,) bools; False for sequences that already finished

        Returns
        -------
        (batch, ...) the head's output for this position
        """
        return self.head(self.trunk_step(input_t, valid=valid))

    def decode_steps(self, input_data: NDArray, valid=True) -> NDArray:
        """
        Parameters
        ----------
        input_data : (batch, steps, hidden_dimension) new inputs, oldest first
        valid : bool, (batch,) or (batch, steps) bools; False for sequences that already finished

        Returns
        -------
        (batch, steps, ...) the head's output for each new position
        """
        return self.head(self.trunk_steps(input_data, valid=valid))

    def rewind(self, num_steps: int) -> None:
        """Forget the last num_steps inputs of the latest decode_steps in the main blocks."""
        for block in self.blocks:
            block.rewind(num_steps)

    def get_decode_state(self) -> dict:
        return {name: getattr(self, name).get_decode_state() for name in self.parameter_names if name != "head"}

    def set_decode_state(self, state: dict) -> None:
        for name, layer_state in state.items():
            getattr(self, name).set_decode_state(layer_state)

    def forward_difference(self, inputs: NDArray, outputs: NDArray, live: Optional[NDArray] = None) -> float:
        """
        Largest difference between decoded outputs and the training forward over the same inputs.

        With a fixed window (sequence_length), only positions inside the first window are compared, since the forward
        cannot see past it.

        Parameters
        ----------
        inputs : (batch, sequence, hidden_dimension) everything that was fed
        outputs : (batch, n, ...) the decoded head outputs of the last n positions of inputs
        live : (batch, sequence) bool, False where a sequence had finished; those positions are not compared

        Returns
        -------
        maximum absolute difference over the compared positions, 0.0 if there are none
        """
        batch, length, width = inputs.shape
        first = length - outputs.shape[1]
        live = np.ones((batch, length), dtype=bool) if live is None else np.asarray(live, dtype=bool)
        window = self.sequence_length
        compared_length = length if window is None else min(length, window)
        if compared_length <= first:
            return 0.0

        fed_length = compared_length if window is None else window
        fed = np.zeros((batch, fed_length, width), dtype=inputs.dtype)
        fed[:, :compared_length] = inputs[:, :compared_length]
        mask = np.zeros((batch, fed_length), dtype=inputs.dtype)
        mask[:, :compared_length] = live[:, :compared_length]
        with self.inference():
            full = self.head(self.trunk_forward(fed, mask))

        compared = live[:, first:compared_length]
        if not compared.any():
            return 0.0
        difference = np.abs(outputs[:, : compared_length - first] - full[:, first:compared_length])
        return float(difference[compared].max())

    def decode_error(self, input_data: NDArray, mask: Optional[NDArray] = None) -> float:
        """
        Decode input_data one step at a time from an empty state and compare against the training forward.
        The decoding state is left at the end of input_data.

        Parameters
        ----------
        input_data : (batch, sequence, hidden_dimension)
        mask : (batch, sequence), 1 for a real token and 0 for padding; padded positions are not compared

        Returns
        -------
        maximum absolute difference, see forward_difference
        """
        batch, length, _ = input_data.shape
        live = np.ones((batch, length), dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
        with self.inference():
            self.reset_state(batch)
            outputs = np.stack([self.decode_step(input_data[:, t], valid=live[:, t]) for t in range(length)], axis=1)
        return self.forward_difference(input_data, outputs, live)

    def generate(
        self,
        prompt: NDArray,
        num_future_steps: int,
        sample: Callable,
        feedback: Callable,
        stop: Optional[Callable] = None,
        temperature: float = 0.0,
        rng: Optional[np.random.Generator] = None,
        check_cache: bool = True,
    ) -> dict:
        """
        Prefill a prompt, then repeatedly draw from the head's output and feed the draw back as the next input.

        Parameters
        ----------
        prompt : (batch, length, hidden_dimension) real inputs, length at least 1, and at most sequence_length for a
            decoder with a fixed window
        num_future_steps : number of draws
        sample : sample(output, temperature, rng) -> (batch, ...) draw from the head's output
        feedback : feedback(draw, step) -> (batch, hidden_dimension) the next input
        stop : stop(draw, step) -> (batch,) bool, True for sequences that end with this draw
        temperature : passed to sample; 0 for deterministic
        rng : passed to sample
        check_cache : compare the decoded outputs against a training forward, see cache_difference; costs one
            forward pass

        Returns
        -------
        dict with
            samples : (batch, n, ...) the draws, n <= num_future_steps, fewer only if every sequence stopped
            lengths : (batch,) draws made by each sequence, num_future_steps if it never stopped
            outputs : (batch, n, ...) the head's output behind each draw
            inputs : (batch, length + n - 1, hidden_dimension) everything fed to the blocks
            cache_difference : largest difference between the decoded outputs and the training forward over the
                same inputs, within the first window for a decoder with a fixed window; None without check_cache.
                Draws past a sequence's length are padding and are not compared
        """
        batch, length, _ = prompt.shape
        finished = np.zeros(batch, dtype=bool)
        lengths = np.full(batch, num_future_steps)

        with self.inference():
            outputs = [self.prefill(prompt)]
            fed = list(np.moveaxis(prompt, 1, 0))
            alive = [np.ones(batch, dtype=bool)] * length
            samples = []
            for step in range(num_future_steps):
                draw = sample(outputs[-1], temperature, rng)
                samples.append(draw)
                if stop is not None:
                    ended = np.asarray(stop(draw, step), dtype=bool) & ~finished
                    lengths[ended] = step + 1
                    finished |= ended
                if step == num_future_steps - 1 or finished.all():
                    break
                fed.append(feedback(draw, step))
                alive.append(~finished)
                outputs.append(self.decode_step(fed[-1], valid=~finished))

        inputs = np.stack(fed, axis=1)
        decoded = np.stack(outputs, axis=1)
        return {
            "samples": np.stack(samples, axis=1),
            "lengths": lengths,
            "outputs": decoded,
            "inputs": inputs,
            "cache_difference": (
                self.forward_difference(inputs, decoded, np.stack(alive, axis=1)) if check_cache else None
            ),
        }

    def generate_speculative(
        self,
        prompt: NDArray,
        num_future_steps: int,
        sample: Callable,
        feedback: Callable,
        stop: Optional[Callable] = None,
        temperature: float = 0.0,
        rng: Optional[np.random.Generator] = None,
        tolerance: Optional[float] = None,
        check_cache: bool = True,
    ) -> dict:
        """
        generate, with the depths drafting up to num_future_steps - 1 draws ahead and the main blocks checking them
        all in one decode_steps.

        Each round: the main model's next draw is certain; the depths draft the steps after it; the main blocks read
        the certain input and the drafts together; drafts are kept, in order, while every unfinished sequence's draft
        agrees with the main model's draw at that step; the rest are rewound, and the main model's draw at the first
        disagreement starts the next round. The depths' caches only ever hold kept inputs.

        Parameters
        ----------
        prompt, num_future_steps, sample, feedback, stop, temperature, rng, check_cache : see generate. feedback is
            also called on drafts that are later discarded, so it must not have side effects. The prompt needs at least
            num_future_steps - 1 positions (the depths' count)
        tolerance : None keeps a draft only when it equals the main model's draw; a number keeps it when every element
            is within tolerance, and then the draft itself is what was fed and is returned

        Returns
        -------
        dict with the keys of generate, plus
            drafted : drafts made
            accepted : drafts kept
            rounds : main-block passes after the prompt
        """
        depths = self.depths
        if not depths:
            raise ValueError("generate_speculative needs prediction depths to draft with")
        batch, length, _ = prompt.shape
        if length < len(depths):
            raise ValueError(f"the prompt needs at least {len(depths)} positions, one per depth; got {length}")

        finished = np.zeros(batch, dtype=bool)
        lengths = np.full(batch, num_future_steps)
        samples, outputs, draw_inputs, alive = [], [], [], []
        drafted = accepted_total = rounds = 0

        def emit(draw: NDArray, output: NDArray, fed_input: NDArray) -> bool:
            """Record a draw; True when generation is over."""
            step = len(samples)
            samples.append(draw)
            outputs.append(output)
            draw_inputs.append(fed_input)
            if stop is not None:
                ended = np.asarray(stop(draw, step), dtype=bool) & ~finished
                lengths[ended] = step + 1
                finished[ended] = True
            alive.append(~finished)
            return len(samples) == num_future_steps or finished.all()

        with self.inference():
            hidden = self.trunk_prefill(prompt)
            output = self.head(hidden[:, -1])
            pending = sample(output, temperature, rng)
            pending_input = feedback(pending, 0)

            peeks = np.concatenate([prompt[:, 1:], pending_input[:, None]], axis=1)
            sequence, frontier = hidden, {}
            for m, depth in enumerate(depths, start=2):
                count = length + 2 - m
                depth.reset_state(batch)
                sequence = depth.decode_steps(sequence[:, :count], peeks[:, m - 2 : m - 2 + count])
                frontier[m] = sequence[:, -1]

            while not emit(pending, output, pending_input):
                remaining = num_future_steps - len(samples)
                saved = {m: depth.get_decode_state() for m, depth in enumerate(depths, start=2) if m > 2}
                drafts, inputs, chain = [], [pending_input], []
                for m, depth in enumerate(depths, start=2):
                    if len(drafts) >= remaining:
                        break
                    links = [frontier[m]]
                    for j in range(1, m - 1):
                        links.append(depth.decode_step(chain[j - 1], inputs[j], valid=~finished))
                    chain = links
                    draft = sample(self.head(chain[-1]), temperature, rng)
                    drafts.append(draft)
                    inputs.append(feedback(draft, len(samples) - 1 + len(drafts)))
                for m, state in saved.items():
                    self.get_depth(m).set_decode_state(state)

                hidden_steps = self.trunk_steps(np.stack(inputs, axis=1), valid=~finished)
                step_outputs = self.head(hidden_steps)
                rounds += 1
                drafted += len(drafts)
                accepted, target = 0, None
                for j, draft in enumerate(drafts):
                    target = sample(step_outputs[:, j], temperature, rng)
                    if not (drafts_agree(draft, target, tolerance) | finished).all():
                        break
                    accepted += 1
                    target = None
                accepted_total += accepted
                self.rewind(len(drafts) - accepted)

                over = False
                for j in range(accepted):
                    over = emit(drafts[j], step_outputs[:, j], inputs[j + 1])
                    if over:
                        break
                if over:
                    break

                output = step_outputs[:, accepted]
                pending = sample(output, temperature, rng) if target is None else target
                pending_input = feedback(pending, len(samples))

                peeks = np.stack(inputs[1 : 1 + accepted] + [pending_input], axis=1)
                sequence = hidden_steps[:, : accepted + 1]
                for m, depth in enumerate(depths, start=2):
                    caught_up = depth.decode_steps(sequence, peeks, valid=~finished)
                    sequence = np.concatenate([frontier[m][:, None], caught_up], axis=1)[:, : accepted + 1]
                    frontier[m] = caught_up[:, -1]

        count = len(samples)
        fed_inputs = np.concatenate([prompt, np.stack(draw_inputs[: count - 1], axis=1)], axis=1) if count > 1 else prompt
        live = np.concatenate([np.ones((batch, length), dtype=bool)] + [flag[:, None] for flag in alive[: count - 1]], axis=1)
        decoded = np.stack(outputs, axis=1)
        return {
            "samples": np.stack(samples, axis=1),
            "lengths": lengths,
            "outputs": decoded,
            "inputs": fed_inputs,
            "cache_difference": self.forward_difference(fed_inputs, decoded, live) if check_cache else None,
            "drafted": drafted,
            "accepted": accepted_total,
            "rounds": rounds,
        }

    def __str__(self):
        steps = f", {self.num_future_steps} future steps" if self.num_future_steps > 1 else ""
        return (
            f"CausalGeneratorBlock, {self.num_blocks} blocks of hidden {self.hidden_dimension}{steps}, "
            f"first block: {self.blocks[0]}, head: {self.head}"
        )

    def __repr__(self):
        return self.__str__()


if __name__ == "__main__":
    # toy dataset for validation ---- # TODO: move this to examples
    # Data: each sequence is a sum of two sines with its own frequencies, phases and amplitudes, plus a little noise. Fresh batches are generated every step.
    # Model: a linear embedding from 1 value to 16, then generator (window 32, 2 heads, a 3-component mixture head over 1 value), wired as a Network and trained with MixtureNLLLoss and Adam.
    # Rollout: after training, generate gets 24 real steps, then feeds back its own predictions for 40 steps.
    # Checks: the cached steps matched the training forward pass to within 1e-14.
    import time

    import matplotlib.pyplot as plt

    from polyergalio.models.layers.attention.attention_configs import SpectreDecoderAttentionConfig
    from polyergalio.models.model_loss import MixtureNLLLoss
    from polyergalio.models.network import Network
    from polyergalio.models.optimizers import Adam

    SEQUENCE_LENGTH = 32
    HIDDEN = 16
    BATCH = 32
    STEPS = 3000
    WARMUP = 8
    ORDER = 4
    PROMPT = 24
    HORIZON = 40
    NOISE = 0.02
    COMPONENTS = 3

    rng = np.random.default_rng(0)

    def sine_waves(count: int, length: int) -> NDArray:
        """(count, length) sums of two sines, each sequence with its own frequencies, phases and amplitudes."""
        t = np.arange(length)
        frequency = rng.uniform(0.03, 0.15, size=(count, 2, 1))
        phase = rng.uniform(0, 2 * np.pi, size=(count, 2, 1))
        amplitude = rng.uniform(0.3, 0.7, size=(count, 2, 1))
        waves = (amplitude * np.sin(2 * np.pi * frequency * t + phase)).sum(axis=1)
        return waves + NOISE * rng.normal(size=waves.shape)

    def lagged(waves: NDArray) -> NDArray:
        """(count, length - ORDER, ORDER) the ORDER values before each position from ORDER on."""
        return np.stack([waves[:, i:waves.shape[1] - ORDER + i] for i in range(ORDER)], axis=-1)

    embed = FullyConnectedLayer(1, HIDDEN, "linear")
    attention = SpectreDecoderAttentionConfig(
        sequence_length=SEQUENCE_LENGTH, hidden_dimension=HIDDEN, num_heads=2
    )
    generator = CausalGeneratorBlock(
        block_configs=[CausalBlockConfig(attention_config=attention, upscale_dimension=4 * HIDDEN)],
        head_config=MixtureDensityHeadConfig(input_dim=HIDDEN, latent_dim=1, components=COMPONENTS),
    )
    network = Network([embed, generator], name="sine_generator")
    loss = MixtureNLLLoss(COMPONENTS, 1)
    optimizer = Adam(learning_rate=3e-3)

    print(generator)
    print(f"{network.num_parameters} parameters, predicting the next value of noisy two-sine waves\n")

    history = []
    start = time.time()
    for step in range(1, STEPS + 1):
        waves = sine_waves(BATCH, SEQUENCE_LENGTH + 1)
        prediction = network.forward(waves[:, :-1, None])
        history.append(loss.forward(*generator.head.unpack(prediction), waves[:, 1:, None]))
        network.backward(loss.backward())
        optimizer.step(network)
        if step % 500 == 0:
            print(f"step {step:5d}  train nll {np.mean(history[-500:]):.5f}  ({time.time() - start:.0f}s)")

    network.eval()
    test = sine_waves(512, SEQUENCE_LENGTH + 1)
    targets = test[:, 1:]
    predicted = generator.head.sample(network.forward(test[:, :-1, None]))[..., 0]
    position_mse = np.mean((predicted - targets) ** 2, axis=0)

    train = sine_waves(4096, SEQUENCE_LENGTH + 1)
    coefficients, *_ = np.linalg.lstsq(lagged(train).reshape(-1, ORDER), train[:, ORDER:].reshape(-1), rcond=None)
    global_ar_mse = np.mean((lagged(test) @ coefficients - test[:, ORDER:]) ** 2, axis=0)
    persistence_mse = np.mean((test[:, :-1] - targets) ** 2, axis=0)

    scored = slice(WARMUP, None)
    print(f"\nnext-step mse on held-out waves, positions with at least {WARMUP} steps of context")
    print(f"  generator             {position_mse[scored].mean():.5f}")
    print(f"  repeat last value     {persistence_mse[scored].mean():.5f}")
    print(f"  global linear AR({ORDER})  {global_ar_mse[WARMUP + 1 - ORDER:].mean():.5f}  (one set of coefficients for all waves)")
    print(f"  target noise          {NOISE ** 2:.5f}")

    rollout = sine_waves(64, PROMPT + HORIZON)
    result = generator.generate(
        embed.forward(rollout[:, :PROMPT, None]),
        num_future_steps=HORIZON,
        sample=lambda output, temperature, generator_rng: generator.head.sample(output, temperature, generator_rng),
        feedback=lambda draw, step: embed.forward(draw[:, None, :])[:, 0],
    )
    dreamed = result["samples"][..., 0]
    truth = rollout[:, PROMPT:]

    features, values = lagged(rollout[:, :PROMPT]), rollout[:, ORDER:PROMPT]
    gram = np.einsum("bnk,bnl->bkl", features, features) + 1e-6 * np.eye(ORDER)
    fitted = np.linalg.solve(gram, np.einsum("bnk,bn->bk", features, values)[..., None])[..., 0]
    extended = rollout[:, :PROMPT].copy()
    for _ in range(HORIZON):
        extended = np.concatenate([extended, np.einsum("bk,bk->b", extended[:, -ORDER:], fitted)[:, None]], axis=1)
    in_context_ar = extended[:, PROMPT:]

    generator_horizon = np.mean((dreamed - truth) ** 2, axis=0)
    ar_horizon = np.mean((in_context_ar - truth) ** 2, axis=0)

    print(f"\nopen-loop rollout: {PROMPT} real steps, then {HORIZON} steps fed its own predictions")
    print(f"  {'steps':10s} {'generator':>10s} {f'AR({ORDER}) fit per wave on the prompt':>36s}")
    for upto in (1, 5, 10, 20, HORIZON):
        print(f"  1-{upto:<8d} {generator_horizon[:upto].mean():10.5f} {ar_horizon[:upto].mean():36.5f}")
    print(f"  signal power {np.mean(truth ** 2):.5f}; an mse near it means no skill")
    print(f"  largest difference between cached steps and the training forward: {result['cache_difference']:.1e}")
    network.train()

    figure, (curve, context, examples) = plt.subplots(1, 3, figsize=(16, 4))
    curve.plot(history, linewidth=0.6)
    curve.set(xlabel="step", ylabel="train nll", title="training")

    context.plot(np.arange(1, SEQUENCE_LENGTH + 1), position_mse, marker=".", label="generator")
    context.plot(np.arange(ORDER, SEQUENCE_LENGTH + 1), global_ar_mse, color="gray", linestyle=":", label=f"global AR({ORDER})")
    context.axhline(NOISE ** 2, color="gray", linewidth=0.6, label="target noise")
    context.set(yscale="log", xlabel="steps of context", ylabel="next-step mse", title="held-out error by context length")
    context.legend()

    time_axis = np.arange(PROMPT + HORIZON)
    for row in range(3):
        offset = 2.0 * row
        color = f"C{row}"
        examples.plot(time_axis, rollout[row] + offset, color=color, alpha=0.3, linewidth=2.5)
        examples.plot(time_axis[PROMPT:], dreamed[row] + offset, color=color, linestyle="--")
        examples.plot(time_axis[PROMPT:], in_context_ar[row] + offset, color=color, linestyle=":", linewidth=0.8)
    examples.axvline(PROMPT - 0.5, color="black", linewidth=0.8)
    examples.set(xlabel="step", title="truth (faint), generator (dashed), AR fit on prompt (dotted)")
    examples.set_yticks([])
    figure.tight_layout()
    plt.show()