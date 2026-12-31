import numpy as np
from numpy.typing import NDArray
from scipy.special import ndtr

from polyergalio.generators.base_generator import TaskGenerator
from polyergalio.generators.generator_configs import RegressionConfig
from polyergalio.generators.generator_constants import RegressionTask, ResponseShape


def response(shape: ResponseShape, x: NDArray) -> NDArray:
    """The shape's value at x in [0, 1], between -1 and 1."""
    if shape == ResponseShape.SINE:
        return np.sin(2.0 * np.pi * x)
    if shape == ResponseShape.STEP:
        return np.where(x > 0.6, 1.0, -1.0)
    if shape == ResponseShape.VALLEY:
        return 8.0 * (x - 0.5) ** 2 - 1.0
    return 2.0 * x - 1.0


class RegressionGenerator(TaskGenerator):
    """
    Targets from features in [0, 1], with gaussian noise.

        linear : y = X w + b; meta holds the weights and bias
        additive : y sums one ResponseShape per informative feature and an interaction of the first two; meta holds
            every row's effects, so a model's shape functions can be compared with the true ones
    """

    def generate(self, config: RegressionConfig):
        additive = config.regression_task == RegressionTask.ADDITIVE
        X, signal, planted, meta = self.additive(config) if additive else self.linear(config)
        y = signal + self.rng.normal(0, config.noise_scale, size=config.num_samples)
        X, y, *planted_values = self.shuffle(X, y, *planted.values())
        meta.update(zip(planted, planted_values))
        meta.update(y_min=y.min(), y_max=y.max(), y_mean=y.mean())
        if config.verbose:
            print(f"Regression: X{X.shape}, y range=({y.min():.2f},{y.max():.2f})")
        return X, y, meta

    def uniform_features(self, config: RegressionConfig) -> NDArray:
        if config.correlation:
            return ndtr(self.normal_features(config.num_samples, config.num_features, config.correlation))
        return self.rng.uniform(0.0, 1.0, size=(config.num_samples, config.num_features))

    def linear(self, config: RegressionConfig):
        X = self.uniform_features(config)
        weights = self.keep_informative(self.rng.normal(0, 1, size=config.num_features), config.num_informative)
        bias = self.rng.normal()
        return X, X @ weights + bias, {}, dict(weights=weights, bias=bias)

    def additive(self, config: RegressionConfig):
        X = self.uniform_features(config)
        shapes = tuple(ResponseShape)[: config.num_informative][: config.num_features]
        scales = self.rng.uniform(0.7, 1.5, size=len(shapes))
        effects = np.zeros_like(X)
        for j, (shape, scale) in enumerate(zip(shapes, scales)):
            effects[:, j] = scale * response(shape, X[:, j])
        interaction = np.zeros(len(X))
        if config.interaction_scale and config.num_features > 1:
            interaction = config.interaction_scale * response(ResponseShape.RAMP, X[:, 0]) * response(ResponseShape.RAMP, X[:, 1])
        silent = ("none",) * (config.num_features - len(shapes))
        meta = dict(
            shapes=tuple(shape.value for shape in shapes) + silent,
            scales=np.append(scales, np.zeros(len(silent))),
            interaction_pair=(0, 1),
            interaction_scale=config.interaction_scale,
        )
        return X, effects.sum(axis=1) + interaction, dict(effects=effects, interaction=interaction), meta
