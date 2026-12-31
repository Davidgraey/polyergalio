"""
Settings of the model heads, one dataclass per layer.

Each holds the arguments of its layer under the same names and defaults, so Layer(**vars(config)) builds it.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Union

from polyergalio.models.constants import DECISION_TYPES
from polyergalio.models.layers.attention.attention_configs import CausalBlockConfig, MultiTokenPredictionConfig
from polyergalio.models.layers.layer_configs import FullyConnectedConfig


# ------------- heads -------------
@dataclass(kw_only=True)
class LowRankBottleNeckConfig:
    """Settings of a LowRankBottleNeck."""
    input_dim: int
    low_rank_dim: int
    output_dim: int
    activation_type: str = "linear"
    initialization_override: Optional[str] = None
    initialization_kwargs: Optional[dict] = None


@dataclass(kw_only=True)
class DecisionBlockConfig:
    """Settings of a DecisionBlock."""
    input_dimension: int
    hidden_dimension: int
    num_types: int = len(DECISION_TYPES)
    activation_type: str = "swish"
    act_weight: float = 1.0
    type_initialization: str = "truncated_normal"
    type_initialization_kwargs: Optional[dict] = None
    moe_shared_experts: int = 2
    moe_routed_experts: int = 4
    moe_top_k: int = 2
    moe_routed_scaling: float = 1.0
    moe_num_groups: Optional[int] = None
    moe_top_groups: Optional[int] = None


@dataclass(kw_only=True)
class MixtureDensityHeadConfig:
    """Settings of a MixtureDensityHead."""
    input_dim: int
    latent_dim: int
    components: int = 5
    logit_limit: float = 4.0
    mu_limit: float = 5.0
    sigma_min: float = 0.05
    sigma_max: float = 2.0
    initial_sigma: float = 0.5
    init_std: float = 0.01


@dataclass(kw_only=True)
class ConditionalRandomFieldConfig:
    """Settings of a ConditionalRandomField."""
    num_labels: int


# ------------- generator, which builds its parts from their configs -------------
GeneratorHeadConfig = Union[FullyConnectedConfig, LowRankBottleNeckConfig, MixtureDensityHeadConfig]


@dataclass(kw_only=True)
class CausalGeneratorBlockConfig:
    """Settings of a CausalGeneratorBlock."""
    block_configs: list[CausalBlockConfig]
    head_config: GeneratorHeadConfig
    depth_configs: Optional[list[MultiTokenPredictionConfig]] = None
