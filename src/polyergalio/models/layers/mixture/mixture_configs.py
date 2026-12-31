"""
Settings of the mixture layers, one dataclass per layer. ExpertConfig and VotingConfig leave out the widths and the
number of experts, which the MOEBlock that builds them supplies.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from polyergalio.models.layers.mixture.mixture_constants import RoutingUnit, VotingActivation, VotingMode


@dataclass
class ExpertConfig:
    """
    Parameters
    ----------
    upscale_dim : width of each expert's gated projection
    activation_type : nonlinear activation on the gate projection
    """
    upscale_dim: int
    activation_type: str = "swish"


@dataclass
class VotingConfig:
    """ See VotingLayer for what each setting does"""
    mode: VotingMode | str = VotingMode.WEIGHT
    activation: VotingActivation | str = VotingActivation.SOFTMAX
    top_k: Optional[int] = None
    normalize: bool = True
    hidden_dim: Optional[int] = None
    num_groups: Optional[int] = None
    top_groups: Optional[int] = None
    load_balancing: float = 0.1

    def __post_init__(self):
        self.mode = VotingMode(self.mode)
        self.activation = VotingActivation(self.activation)


@dataclass(kw_only=True)
class MOEBlockConfig:
    """Settings of a MOEBlock."""
    input_dim: int
    output_dim: int
    num_experts: int
    expert_config: ExpertConfig
    voting_config: Optional[VotingConfig] = None
    num_shared_experts: int = 0
    routed_scaling: float = 2.5
    route_by: RoutingUnit | str = RoutingUnit.TOKEN

    def __post_init__(self):
        self.route_by = RoutingUnit(self.route_by)


@dataclass(kw_only=True)
class PoolingConfig:
    """Settings of a PoolingLayer."""
