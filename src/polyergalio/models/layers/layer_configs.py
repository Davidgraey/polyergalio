"""
Settings of the layers without a folder of their own, one dataclass per layer.

Each holds the arguments of its layer under the same names and defaults, so Layer(**vars(config)) builds it.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from polyergalio.models.layers.layer_constants import DecompositionForm, PrototypeOutput, SplitAxis


# ------------- basic -------------
@dataclass(kw_only=True)
class FullyConnectedConfig:
    """Settings of a FullyConnectedLayer."""
    input_dimension: int
    output_dimension: int
    activation_type: str
    is_output: bool = False
    initialization_override: Optional[str] = None
    initialization_kwargs: Optional[dict] = None


@dataclass(kw_only=True)
class DropoutConfig:
    """Settings of a DropoutLayer."""
    dropout_prob: float = 0.5
    use_rescale: bool = False


@dataclass(kw_only=True)
class NormalizeConfig:
    """Settings of a NormalizeLayer."""
    input_dimension: int
    shift_scale: bool = True
    eps: float = 1e-06


@dataclass(kw_only=True)
class AdaptiveLayerNormConfig:
    """Settings of an AdaptiveLayerNorm."""
    input_dimension: int
    condition_dimension: int
    eps: float = 1e-06


@dataclass(kw_only=True)
class RMSNormConfig:
    """Settings of a RMSNormLayer."""
    input_dimension: int
    padding_epsilon: float = 1e-10


@dataclass(kw_only=True)
class StandardizeConfig:
    """Settings of a StandardizeLayer."""
    input_dimension: int


@dataclass(kw_only=True)
class PersistentMemoryConfig:
    """Settings of a PersistentMemory."""
    memory_tokens: int
    hidden_dimension: int
    initialization: str = "truncated_normal"
    initialization_kwargs: Optional[dict] = None


# ------------- operators -------------
@dataclass(kw_only=True)
class BroadcastOperatorConfig:
    """Settings of a BroadcastOperator."""
    broadcast_axis: Optional[int] = None


@dataclass(kw_only=True)
class LatentSumConfig(BroadcastOperatorConfig):
    """Settings of a LatentSum."""


@dataclass(kw_only=True)
class LatentProductConfig(BroadcastOperatorConfig):
    """Settings of a LatentProduct."""


@dataclass(kw_only=True)
class LatentDifferenceConfig(BroadcastOperatorConfig):
    """Settings of a LatentDifference."""


@dataclass(kw_only=True)
class LatentStackConfig:
    """Settings of a LatentStack."""


@dataclass(kw_only=True)
class LatentExpandConfig:
    """Settings of a LatentExpand."""
    sequence_length: int
    hidden_dimension: int
    base_freq: int = 10000
    num_latent_projections: int = 1


@dataclass(kw_only=True)
class PatchTokenizerConfig:
    """Settings of a PatchTokenizer."""
    patch_size: int
    inverse: bool = False


@dataclass(kw_only=True)
class SplitConfig:
    """Settings of a SplitLayer."""
    target_axis: SplitAxis | str
    slice_size: int
    hidden_dimension: int

    def __post_init__(self):
        self.target_axis = SplitAxis(self.target_axis)


@dataclass(kw_only=True)
class ShiftRightConfig:
    """Settings of a ShiftRight."""
    hidden_dim: int


@dataclass(kw_only=True)
class FlattenConfig:
    """Settings of a FlattenLayer."""


@dataclass(kw_only=True)
class MaskGatherConfig:
    """Settings of a MaskGather."""


# ------------- fourier -------------
@dataclass(kw_only=True)
class HartleyConfig:
    """Settings of a HartleyLayer."""
    use_2d: bool = True


@dataclass(kw_only=True)
class FourierConfig(HartleyConfig):
    """Settings of a FourierLayer."""


@dataclass(kw_only=True)
class InverseFourierConfig(HartleyConfig):
    """Settings of an InverseFourierLayer."""


@dataclass(kw_only=True)
class FrequencyFFTConfig:
    """Settings of a FrequencyFFT."""
    max_sequence_length: int
    window_size: int


@dataclass(kw_only=True)
class FourierAttentionConfig:
    """Settings of a FourierAttention."""
    ni: int
    no: int
    use_2d: bool = True


# ------------- decomposition -------------
@dataclass(kw_only=True)
class IncrementalSVDConfig:
    """Settings of an IncrementalSVDLayer."""
    input_dimension: int
    num_components: Optional[int] = None
    output_dimension: Optional[int] = None
    output_form: DecompositionForm | str = DecompositionForm.ORTHO
    standardize: bool = True
    decay_rate: float = 0.99
    rank_tolerance: float = 1e-10

    def __post_init__(self):
        self.output_form = DecompositionForm(self.output_form)


# ------------- clustering -------------
@dataclass(kw_only=True)
class PrototypeConfig:
    """Settings shared by every clustering layer. PrototypeLayer itself is abstract."""
    input_dimension: int
    temperature: float = 1.0
    energy_weight: float = 1.0
    output_type: PrototypeOutput | str = PrototypeOutput.ASSIGNMENT
    learning_rate: float = 1.0

    def __post_init__(self):
        self.output_type = PrototypeOutput(self.output_type)


@dataclass(kw_only=True)
class CentroidConfig(PrototypeConfig):
    """Settings of a CentroidLayer."""
    num_centroids: int


@dataclass(kw_only=True)
class SOMConfig(PrototypeConfig):
    """Settings shared by the self-organizing layers. SOMLayer itself is abstract."""
    theta_min: float = 1.0
    theta_max: Optional[float] = None
    r_decay: float = 0.99
    theta_decay: float = 0.9
    hit_decay: float = 0.9


@dataclass(kw_only=True)
class PLSOMConfig(SOMConfig):
    """Settings of a PLSOMLayer."""
    width: int
    height: int


@dataclass(kw_only=True)
class GPLSOMConfig(PLSOMConfig):
    """Settings of a GPLSOMLayer."""
    spread_factor: float = 0.5
    growth_anneal: float = 1.0
    prune_ratio: float = 0.25
    min_shape: tuple[int, int] = (2, 2)
    max_neurons: Optional[int] = None
    settle_epochs: int = 3


@dataclass(kw_only=True)
class FreePLSOMConfig(SOMConfig):
    """Settings of a FreePLSOMLayer."""
    n_neurons: int
    merge_radius: Optional[float] = None
    spread_factor: float = 0.5
    growth_anneal: float = 1.0
    prune_ratio: float = 0.25
    min_neurons: int = 2
    max_neurons: Optional[int] = None
    settle_epochs: int = 3


# ------------- autoencoders -------------
@dataclass(kw_only=True)
class VAEBlockConfig:
    """Settings of a VAEBlock."""
    input_dimension: int
    latent_dimension: int
    hidden_dimension: int = 120
    kl_weight: float = 1.0
    noise_scale: float = 1.0
    output_activation: str = "linear"


@dataclass(kw_only=True)
class GMVAEBlockConfig:
    """Settings of a GMVAEBlock."""
    input_dimension: int
    latent_dimension: int
    w_dimension: int
    num_components: int
    hidden_dimension: int = 120
    prior_hidden_dimension: int = 120
    num_samples: int = 5
    information_constraint: float = 0.0
    output_activation: str = "linear"


@dataclass(kw_only=True)
class AffineCouplingBlockConfig:
    """Settings of an AffineCouplingBlock."""
    input_dimension: int
    hidden_dimension: int = 64
    first_half: bool = False
    activation_type: str = "tanh"


@dataclass(kw_only=True)
class NVPVAEBlockConfig:
    """Settings of a NVPVAEBlock."""
    input_dimension: int
    latent_dimension: int
    label_dimension: int = 0
    hidden_dimension: int = 128
    flow_hidden_dimension: int = 64
    num_couplings: int = 4
    activation_type: str = "relu"
    flow_activation_type: str = "tanh"
