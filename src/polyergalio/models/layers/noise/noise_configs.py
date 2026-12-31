"""
Settings of the noise layers, one dataclass per layer.

Each holds the arguments of its layer under the same names and defaults, so Layer(**vars(config)) builds it.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from numpy.typing import NDArray


@dataclass(kw_only=True)
class GaussianNoiseConfig:
    """Settings of a GaussianNoiseLayer."""
    dimension: int
    initial_scale: float = 0.1
    multiplicative: bool = False
    entropy_weight: float = 0.001
    noise_scale: float = 1.0


@dataclass(kw_only=True)
class VariationalNoiseConfig:
    """Settings of a VariationalNoiseLayer."""
    latent_dimension: int
    num_components: int = 1
    learn_prior: bool = True
    kl_weight: float = 1.0
    noise_scale: float = 1.0


@dataclass(kw_only=True)
class SpatiallyAdaptiveNoiseSamplerConfig:
    """Settings of a SpatiallyAdaptiveNoiseSampler."""
    total_steps: int
    latent_dimension: int
    feature_dimension: Optional[int] = None
    tolerance: float | NDArray = 0.01
    floor: float = 1e-08
    calibration_weight: float = 1.0
