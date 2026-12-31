"""
Causal decoder blocks and multi-token prediction depths, built around a causal attention layer.

CausalBlock wraps one causal decoder (a layer with causal = True) in a pre-norm residual block with a feed-forward.
MultiTokenPrediction is one extra prediction depth in the style of DeepSeek-V3: it merges the previous depth's hidden
state with the true input of a later step, then runs its own CausalBlock.

Both build what they wrap from its config, and read their widths from it. CAUSAL_DECODERS lists the decoders a
CausalBlock can build; add an entry to use another.
"""

from typing import Optional

import numpy as np
from numpy.typing import NDArray

from polyergalio.models.layers.attention.attention_configs import (
    CausalBlockConfig,
    CausalDecoderConfig,
    FDADecoderConfig,
    FDMADecoderConfig,
    LatentDecoderAttentionConfig,
    LinearDecoderAttentionConfig,
    MultiScaleWindowDecoderAttentionConfig,
    SpectreDecoderAttentionConfig,
    SpectreLatentDecoderAttentionConfig,
    WindowedLatentDecoderAttentionConfig,
)
from polyergalio.models.layers.attention.frequency_domain_attention import FDADecoder, FDMADecoder
from polyergalio.models.layers.attention.latent_attention import LatentDecoderAttention
from polyergalio.models.layers.attention.linear_attention import LinearDecoderAttention
from polyergalio.models.layers.attention.multiscale_window_attention import MultiScaleWindowDecoderAttention
from polyergalio.models.layers.attention.spectre_latent_layers import SpectreLatentDecoderAttention
from polyergalio.models.layers.attention.spectre_layers import SpectreDecoderAttention
from polyergalio.models.layers.attention.windowed_attention import WindowedLatentDecoderAttention
from polyergalio.models.layers.basic_layers import (
    DropoutLayer,
    FullyConnectedLayer,
    Layer,
    RMSNormLayer,
)
from polyergalio.models.layers.layer_utils import build_layer

CAUSAL_DECODERS = {
    FDADecoderConfig: FDADecoder,
    FDMADecoderConfig: FDMADecoder,
    LatentDecoderAttentionConfig: LatentDecoderAttention,
    LinearDecoderAttentionConfig: LinearDecoderAttention,
    MultiScaleWindowDecoderAttentionConfig: MultiScaleWindowDecoderAttention,
    SpectreDecoderAttentionConfig: SpectreDecoderAttention,
    SpectreLatentDecoderAttentionConfig: SpectreLatentDecoderAttention,
    WindowedLatentDecoderAttentionConfig: WindowedLatentDecoderAttention,
}


class CausalBlock(Layer):
    """
    A causal decoder as a pre-norm residual block:

        out = x + dropout(postnorm(out_fc(scale_up_fc(attention(prenorm(x))))))

    attention is one of CAUSAL_DECODERS, built from its config: position t reads only itself and earlier positions, in
    training and in decoding alike.

    Input shape: (batch, sequence, hidden_dimension)
    Output shape: (batch, sequence, hidden_dimension)
    """

    preserves_shape = True
    causal = True
    parameter_names = ("prenorm", "attention", "scale_up_fc", "out_fc", "postnorm")

    def __init__(
        self,
        attention_config: CausalDecoderConfig,
        upscale_dimension: Optional[int] = None,
        dropout_prob: float = 0.0,
    ):
        """
        Parameters
        ----------
        attention_config : settings of the causal decoder
        upscale_dimension : feed-forward width, 4 * hidden_dimension if None
        dropout_prob : 0 for no dropout
        """
        super().__init__()
        self.attention_config = attention_config
        self.hidden_dimension = attention_config.hidden_dimension
        self.upscale_dimension = upscale_dimension or 4 * self.hidden_dimension
        self.dropout_prob = dropout_prob

        self.attention = build_layer(attention_config, CAUSAL_DECODERS)
        self.prenorm = RMSNormLayer(self.hidden_dimension)
        self.scale_up_fc = FullyConnectedLayer(
            self.hidden_dimension, self.upscale_dimension, "linear"
        )
        self.out_fc = FullyConnectedLayer(
            self.upscale_dimension, self.hidden_dimension, "swish"
        )
        self.postnorm = RMSNormLayer(self.hidden_dimension)
        self.dropout = DropoutLayer(dropout_prob) if dropout_prob > 0 else None
        self.declare_shapes(
            inputs=((None, self.hidden_dimension),),
            outputs=((None, self.hidden_dimension),),
        )
        self.zero_gradients()

    @property
    def sequence_length(self) -> Optional[int]:
        """The attention's fixed window, which forward expects as its length; None when any length works."""
        return getattr(self.attention, "sequence_length", None)

    def feed_forward(self, mixed: NDArray) -> NDArray:
        """The block's update to its input, from the attention's output."""
        hidden = self.postnorm(self.out_fc(self.scale_up_fc(mixed)))
        return hidden if self.dropout is None else self.dropout(hidden)

    def forward(self, input_data: NDArray, mask: Optional[NDArray] = None) -> NDArray:
        """
        Parameters
        ----------
        input_data : (batch, sequence, hidden_dimension)
        mask : (batch, sequence), 1 for a real token and 0 for padding

        Returns
        -------
        (batch, sequence, hidden_dimension), each position reading only itself and earlier positions
        """
        return (
            self.feed_forward(self.attention(self.prenorm(input_data), mask=mask))
            + input_data
        )

    def backward(self, incoming_gradient: NDArray) -> NDArray:
        gradient = incoming_gradient
        if self.dropout is not None:
            gradient = self.dropout.backward(gradient)
        gradient = self.scale_up_fc.backward(
            self.out_fc.backward(self.postnorm.backward(gradient))
        )
        return (
            self.prenorm.backward(self.attention.backward(gradient)) + incoming_gradient
        )

    def reset_state(self, batch_size: int) -> None:
        """Start the attention's decoding state for batch_size sequences."""
        self.attention.reset_state(batch_size)

    def prefill(self, input_data: NDArray, mask: Optional[NDArray] = None) -> NDArray:
        """
        Parameters
        ----------
        input_data : (batch, length, hidden_dimension) prompt
        mask : (batch, length), 1 for a real token and 0 for padding

        Returns
        -------
        (batch, hidden_dimension) output of the last prompt position
        """
        mixed = self.attention.prefill(self.prenorm(input_data), mask=mask)
        return self.feed_forward(mixed) + input_data[:, -1]

    def decode_step(self, input_t: NDArray, valid=True) -> NDArray:
        """
        Parameters
        ----------
        input_t : (batch, hidden_dimension) new token
        valid : bool or (batch,) bools; False marks a padding step that later tokens cannot read

        Returns
        -------
        (batch, hidden_dimension)
        """
        mixed = self.attention.decode_step(self.prenorm(input_t), valid=valid)
        return self.feed_forward(mixed) + input_t

    def decode_steps(self, input_data: NDArray, valid=True) -> NDArray:
        """
        Parameters
        ----------
        input_data : (batch, steps, hidden_dimension) new tokens, oldest first
        valid : bool, (batch,) or (batch, steps) bools; False marks a padding step

        Returns
        -------
        (batch, steps, hidden_dimension)
        """
        mixed = self.attention.decode_steps(self.prenorm(input_data), valid=valid)
        return self.feed_forward(mixed) + input_data

    def rewind(self, num_steps: int) -> None:
        """Forget the last num_steps tokens of the latest decode_steps."""
        self.attention.rewind(num_steps)

    def get_decode_state(self) -> dict:
        return self.attention.get_decode_state()

    def set_decode_state(self, state: dict) -> None:
        self.attention.set_decode_state(state)

    def __str__(self):
        return f"CausalBlock, fc {self.upscale_dimension}, dropout {self.dropout_prob}, around {self.attention}"

    def __repr__(self):
        return self.__str__()


class MultiTokenPrediction(Layer):
    """
    One extra prediction depth (DeepSeek-V3 multi-token prediction).

        merged = projection([norm_hidden(hidden_state), norm_peek(peek_state)])
        out = block(merged)

    At depth m, position t pairs depth m - 1's hidden state with the true input at t + m - 1, so it predicts step
    t + m. The caller (CausalGeneratorBlock) shifts the peek input into place; this layer takes both already aligned.

    Inputs: hidden_state, peek_state, each (batch, sequence, hidden_dimension)
    Output shape: (batch, sequence, hidden_dimension)
    """

    causal = True
    parameter_names = ("norm_hidden", "norm_peek", "projection", "block")

    def __init__(self, block_config: CausalBlockConfig):
        """
        Parameters
        ----------
        block_config : settings of the depth's own CausalBlock
        """
        super().__init__()
        self.block_config = block_config
        self.block = CausalBlock(**vars(block_config))
        self.hidden_dimension = self.block.hidden_dimension
        self.norm_hidden = RMSNormLayer(self.hidden_dimension)
        self.norm_peek = RMSNormLayer(self.hidden_dimension)
        self.projection = FullyConnectedLayer(
            2 * self.hidden_dimension, self.hidden_dimension, "linear"
        )
        width = (None, self.hidden_dimension)
        self.declare_shapes(inputs=(width, width), outputs=(width,))
        self.zero_gradients()

    @property
    def sequence_length(self) -> Optional[int]:
        """The block's fixed window, None when any length works."""
        return getattr(self.block, "sequence_length", None)

    def merge(self, hidden_state: NDArray, peek_state: NDArray) -> NDArray:
        """The block's input: both inputs normalised, concatenated and projected back to the hidden width."""
        return self.projection(
            np.concatenate(
                [self.norm_hidden(hidden_state), self.norm_peek(peek_state)], axis=-1
            )
        )

    def forward(
        self, hidden_state: NDArray, peek_state: NDArray, mask: Optional[NDArray] = None
    ) -> NDArray:
        """
        Parameters
        ----------
        hidden_state : (batch, sequence, hidden_dimension) the previous depth's hidden state
        peek_state : (batch, sequence, hidden_dimension) the later step's input, already shifted into place
        mask : (batch, sequence), 1 where both are real

        Returns
        -------
        (batch, sequence, hidden_dimension)
        """
        return self.block(self.merge(hidden_state, peek_state), mask=mask)

    def backward(self, incoming_gradient: NDArray) -> tuple[NDArray, NDArray]:
        """
        Returns
        -------
        gradient with respect to hidden_state and to peek_state
        """
        gradient = self.projection.backward(self.block.backward(incoming_gradient))
        return (
            self.norm_hidden.backward(gradient[..., : self.hidden_dimension]),
            self.norm_peek.backward(gradient[..., self.hidden_dimension :]),
        )

    def reset_state(self, batch_size: int) -> None:
        """Start the block's decoding state for batch_size sequences."""
        self.block.reset_state(batch_size)

    def decode_step(self, hidden_t: NDArray, peek_t: NDArray, valid=True) -> NDArray:
        """
        Parameters
        ----------
        hidden_t : (batch, hidden_dimension) the previous depth's hidden state at the new position
        peek_t : (batch, hidden_dimension) the later step's input
        valid : bool or (batch,) bools; False marks a padding step

        Returns
        -------
        (batch, hidden_dimension)
        """
        return self.block.decode_step(self.merge(hidden_t, peek_t), valid=valid)

    def decode_steps(self, hidden_state: NDArray, peek_state: NDArray, valid=True) -> NDArray:
        """
        Parameters
        ----------
        hidden_state, peek_state : (batch, steps, hidden_dimension), oldest first
        valid : bool, (batch,) or (batch, steps) bools

        Returns
        -------
        (batch, steps, hidden_dimension)
        """
        return self.block.decode_steps(self.merge(hidden_state, peek_state), valid=valid)

    def rewind(self, num_steps: int) -> None:
        """Forget the last num_steps positions of the latest decode_steps."""
        self.block.rewind(num_steps)

    def get_decode_state(self) -> dict:
        return self.block.get_decode_state()

    def set_decode_state(self, state: dict) -> None:
        self.block.set_decode_state(state)

    def __str__(self):
        return (
            f"MultiTokenPrediction, hidden {self.hidden_dimension}, around {self.block}"
        )

    def __repr__(self):
        return self.__str__()
