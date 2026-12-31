"""
Settings of the embedding layers, one dataclass per layer.

Each holds the arguments of its layer under the same names and defaults, so Layer(**vars(config)) builds it.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional



# ------------- tokens -------------
@dataclass(kw_only=True)
class TextEmbeddingConfig:
    """Settings of a TextEmbedding."""
    num_embeddings: int
    embedding_dim: int
    padding_idx: Optional[int] = None
    special_tokens: Optional[dict] = None
    initialization: str = "truncated_normal"
    initialization_kwargs: Optional[dict] = None


# ------------- positions -------------
@dataclass(kw_only=True)
class PositionalConfig:
    """Settings of a PositionalLayer."""
    sequence_length: int
    embedding_dimension: int
    base_freq: int = 10000


@dataclass(kw_only=True)
class RopeEmbeddingConfig(PositionalConfig):
    """Settings of a RopeEmbedding."""


@dataclass(kw_only=True)
class SinusoidEmbeddingConfig(PositionalConfig):
    """Settings of a SinusoidEmbedding."""


@dataclass(kw_only=True)
class TimestepEmbeddingConfig:
    """Settings of a TimestepEmbedding."""
    hidden_dimension: int
    frequency_dimension: int = 256
