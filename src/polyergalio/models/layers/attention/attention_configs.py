"""
Settings of the attention layers, one dataclass per layer.

Each holds the arguments of its layer under the same names and defaults, so Layer(**vars(config)) builds it.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Union

from polyergalio.models.constants import MODRELU_BIAS
from polyergalio.models.layers.attention.attention_constants import LOWEST_FREQUENCY, BandSpacing


# ------------- heads -------------
@dataclass(kw_only=True)
class DenseHeadConfig:
    """Settings of a DenseHead."""
    num_heads: int
    input_dimension: int
    output_dimension: int
    activation_type: str = "linear"
    initialization: Optional[str] = None
    initialization_kwargs: Optional[dict] = None


@dataclass(kw_only=True)
class HeadProjectionConfig:
    """Settings of a HeadProjection."""
    num_heads: int
    head_dimension: int
    initialization: str = "lecun"
    initialization_kwargs: Optional[dict] = None


@dataclass(kw_only=True)
class HeadGateConfig:
    """Settings of a HeadGate."""
    num_heads: int
    head_dimension: int
    num_frequencies: int
    gate_dimension: int
    modrelu_bias: float = MODRELU_BIAS
    band_radius: int = 0
    weight_scale: float = 0.1
    hidden_initialization: str = "relu"
    output_initialization: str = "lecun"


@dataclass(kw_only=True)
class LatentHeadConfig:
    """Settings of a LatentHead."""
    num_heads: int
    head_dimension: int
    latent_dimension: int
    hidden_dimension: Optional[int] = None
    initialization: str = "lecun"
    initialization_kwargs: Optional[dict] = None


# ------------- latent -------------
@dataclass(kw_only=True)
class LatentAttentionConfig:
    """Settings of a LatentAttention."""
    hidden_dimension: int
    num_heads: int
    kv_rank: int
    query_rank: Optional[int] = None
    head_dimension: Optional[int] = None
    memory_tokens: int = 0
    block_size: Optional[int] = None
    softmax_one: bool = True


@dataclass(kw_only=True)
class LatentDecoderAttentionConfig(LatentAttentionConfig):
    """Settings of a LatentDecoderAttention."""


@dataclass(kw_only=True)
class WindowedLatentAttentionConfig:
    """Settings of a WindowedLatentAttention."""
    hidden_dimension: int
    num_heads: int
    kv_rank: int
    window_size: int
    query_rank: Optional[int] = None
    head_dimension: Optional[int] = None
    memory_tokens: int = 0
    softmax_one: bool = True


@dataclass(kw_only=True)
class WindowedLatentDecoderAttentionConfig(WindowedLatentAttentionConfig):
    """Settings of a WindowedLatentDecoderAttention."""


# ------------- linear, cross and multi-scale window -------------
@dataclass(kw_only=True)
class LinearAttentionConfig:
    """Settings of a LinearAttention."""
    hidden_dimension: int
    num_heads: int
    head_dimension: Optional[int] = None


@dataclass(kw_only=True)
class LinearDecoderAttentionConfig(LinearAttentionConfig):
    """Settings of a LinearDecoderAttention."""


@dataclass(kw_only=True)
class CrossAttentionConfig:
    """Settings of a CrossAttention."""
    hidden_dimension: int
    num_heads: int
    context_dimension: Optional[int] = None
    head_dimension: Optional[int] = None


@dataclass(kw_only=True)
class CrossDecoderAttentionConfig(CrossAttentionConfig):
    """Settings of a CrossDecoderAttention."""


@dataclass(kw_only=True)
class MultiScaleWindowAttentionConfig:
    """Settings of a MultiScaleWindowAttention."""
    hidden_dimension: int
    num_heads: int
    window_size: int
    num_groups: int = 4
    head_windows: Optional[Sequence[int]] = None
    head_dimension: Optional[int] = None
    memory_tokens: int = 0
    softmax_one: bool = True


@dataclass(kw_only=True)
class MultiScaleWindowDecoderAttentionConfig(MultiScaleWindowAttentionConfig):
    """Settings of a MultiScaleWindowDecoderAttention."""


# ------------- spectre -------------
@dataclass(kw_only=True)
class SpectreAttentionConfig:
    """Settings of a SpectreAttention."""
    sequence_length: int
    hidden_dimension: int
    num_heads: int = 1
    band_radius: int = 0
    memory_tokens: int = 0
    modrelu_bias: float = MODRELU_BIAS
    use_wrm: bool = True
    use_positional_phase: bool = True
    gate_dimension: Optional[int] = None


@dataclass(kw_only=True)
class SpectreDecoderAttentionConfig(SpectreAttentionConfig):
    """Settings of a SpectreDecoderAttention."""
    use_wrm: bool = False
    chunk_size: int = 1


@dataclass(kw_only=True)
class SpectrePooledAttentionConfig:
    """Settings of a SpectrePooledAttention."""
    sequence_length: int
    hidden_dimension: int
    num_heads: int = 1
    band_radius: int = 0
    memory_tokens: int = 0
    modrelu_bias: float = MODRELU_BIAS
    gate_dimension: Optional[int] = None
    num_latent_projections: int = 1


@dataclass(kw_only=True)
class LatentCompressionConfig:
    """Settings of a LatentCompression."""
    hidden_dimension: int
    latent_dimension: int


@dataclass(kw_only=True)
class LatentGateConfig:
    """Settings of a LatentGate."""
    latent_dimension: int
    num_heads: int
    num_frequencies: int
    modrelu_bias: float = MODRELU_BIAS
    weight_scale: float = 0.1


@dataclass(kw_only=True)
class SpectreLatentAttentionConfig:
    """Settings of a SpectreLatentAttention."""
    sequence_length: int
    hidden_dimension: int
    num_heads: int = 1
    query_rank: Optional[int] = None
    value_rank: Optional[int] = None
    memory_tokens: int = 0
    modrelu_bias: float = MODRELU_BIAS
    use_wrm: bool = True
    weight_scale: float = 0.1


@dataclass(kw_only=True)
class SpectreLatentDecoderAttentionConfig:
    """Settings of a SpectreLatentDecoderAttention."""
    sequence_length: int
    hidden_dimension: int
    num_heads: int = 1
    query_rank: Optional[int] = None
    value_rank: Optional[int] = None
    memory_tokens: int = 0
    modrelu_bias: float = MODRELU_BIAS
    weight_scale: float = 0.1
    chunk_size: int = 1


@dataclass(kw_only=True)
class SpectreBottleneckBlockConfig:
    """Settings of a SpectreBottleneckBlock."""
    sequence_length: int
    hidden_dimension: int
    patch_size: int
    rank: int
    num_heads: int = 1
    head_dimension: Optional[int] = None
    memory_tokens: int = 0
    expand: bool = True
    modrelu_bias: float = MODRELU_BIAS
    weight_scale: float = 0.1


# ------------- frequency domain -------------
@dataclass(kw_only=True)
class FDAEncoderConfig:
    """Settings of a FDAEncoder."""
    sequence_length: int
    hidden_dimension: int
    num_heads: int = 1
    num_bands: int = 32
    band_spacing: BandSpacing | str = BandSpacing.LINEAR
    lowest_frequency: float = LOWEST_FREQUENCY
    spacing: int = 1
    memory_tokens: int = 0
    modrelu_bias: float = MODRELU_BIAS
    use_wrm: bool = True
    wavelet_levels: int = 4
    wavelet_taps: int = 3
    gate_dimension: Optional[int] = None

    def __post_init__(self):
        self.band_spacing = BandSpacing(self.band_spacing)


@dataclass(kw_only=True)
class FDADecoderConfig(FDAEncoderConfig):
    """Settings of a FDADecoder."""
    chunk_size: int = 1


@dataclass(kw_only=True)
class FDMAEncoderConfig:
    """Settings of a FDMAEncoder."""
    sequence_length: int
    hidden_dimension: int
    num_heads: int = 4
    subdivisions: Union[int, Sequence[int]] = (1, 2, 4, 8)
    num_bands: int = 32
    band_spacing: BandSpacing | str = BandSpacing.LINEAR
    lowest_frequency: float = LOWEST_FREQUENCY
    spacing: int = 1
    memory_tokens: int = 0
    modrelu_bias: float = MODRELU_BIAS
    gate_dimension: Optional[int] = None

    def __post_init__(self):
        self.band_spacing = BandSpacing(self.band_spacing)


@dataclass(kw_only=True)
class FDMADecoderConfig(FDMAEncoderConfig):
    """Settings of a FDMADecoder."""
    chunk_size: int = 1


# ------------- wavelet refinement -------------
@dataclass(kw_only=True)
class WaveletRefinementModuleConfig:
    """Settings of a WaveletRefinementModule."""
    input_dimension: int
    sequence_length: int
    on_rate: float = 0.1


@dataclass(kw_only=True)
class MultiscaleWaveletRefinementConfig:
    """Settings of a MultiscaleWaveletRefinement."""
    input_dimension: int
    num_heads: int = 1
    num_levels: int = 4
    num_taps: int = 3
    causal: bool = True
    spacing: int = 1
    weight_scale: float = 0.1


# ------------- causal blocks, which build what they wrap from its config -------------
CausalDecoderConfig = Union[
    FDADecoderConfig,
    FDMADecoderConfig,
    LatentDecoderAttentionConfig,
    LinearDecoderAttentionConfig,
    MultiScaleWindowDecoderAttentionConfig,
    SpectreDecoderAttentionConfig,
    SpectreLatentDecoderAttentionConfig,
    WindowedLatentDecoderAttentionConfig,
]


@dataclass(kw_only=True)
class CausalBlockConfig:
    """Settings of a CausalBlock."""
    attention_config: CausalDecoderConfig
    upscale_dimension: Optional[int] = None
    dropout_prob: float = 0.0


@dataclass(kw_only=True)
class MultiTokenPredictionConfig:
    """Settings of a MultiTokenPrediction."""
    block_config: CausalBlockConfig
