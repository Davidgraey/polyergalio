from typing import Optional

import numpy as np
from numpy.typing import NDArray


class TaskGenerator:
    """
    Shared draws for the task generators.

    Parameters
    ----------
    rng : source of randomness, shared by every generator of one RandomDatasetGenerator
    """
    def __init__(self, rng: np.random.Generator):
        self.rng = rng

    def shuffle(self, *arrays: NDArray) -> tuple[NDArray, ...]:
        """The arrays in one common random row order."""
        order = self.rng.permutation(len(arrays[0]))
        return tuple(array[order] for array in arrays)

    def split_counts(self, total: int, groups: int, imbalance: float = 0.0) -> list[int]:
        """
        Split `total` into `groups` integer counts summing to total.

        imbalance=0 gives an even split. A higher value draws group
        proportions from a Dirichlet distribution instead (concentration
        1/imbalance, so larger imbalance means more skewed group sizes,
        including possibly empty groups).
        """
        if imbalance <= 0:
            base, extra = divmod(total, groups)
            return [base + (i < extra) for i in range(groups)]
        concentration = max(1.0 / imbalance, 0.05)
        proportions = self.rng.dirichlet(np.full(groups, concentration))
        return list(self.rng.multinomial(total, proportions))

    def normal_features(self, count: int, num_features: int, correlation: float = 0.0) -> NDArray:
        """(count, num_features) standard normals; features i and j correlate by correlation ** |i - j|."""
        X = self.rng.normal(0.0, 1.0, size=(count, num_features))
        if correlation:
            for j in range(1, num_features):
                X[:, j] = correlation * X[:, j - 1] + np.sqrt(1.0 - correlation ** 2) * X[:, j]
        return X

    def keep_informative(self, weights: NDArray, num_informative: Optional[int]) -> NDArray:
        """The weights with all but num_informative random features (rows) set to zero."""
        if num_informative is None:
            return weights
        silent = self.rng.permutation(len(weights))[num_informative:]
        weights[silent] = 0.0
        return weights

    def draw_lengths(self, count: int, shortest: int, longest: int) -> NDArray:
        """(count,) lengths drawn uniformly from [shortest, longest]."""
        if shortest < 1 or longest < shortest:
            raise ValueError(f"require 1 <= shortest <= longest, got {shortest}, {longest}")
        return self.rng.integers(shortest, longest + 1, size=count)
