import numpy as np

from polyergalio.generators.base_generator import TaskGenerator
from polyergalio.generators.generator_configs import FactorConfig
from polyergalio.generators.generator_constants import FactorTask


class FactorGenerator(TaskGenerator):
    """
    Unlabeled rows made by mixing independent normal factors.

        correlated : a full-rank mixture with an offset per feature
        drift : the mixing matrix changes halfway; y marks the half
        low_rank : rows near a num_factors-dimensional plane; y holds the factors
    """

    def generate(self, config: FactorConfig):
        task = config.factor_task
        if task == FactorTask.CORRELATED:
            X, y, meta = self.correlated(config)
        elif task == FactorTask.DRIFT:
            X, y, meta = self.drift(config)
        else:
            X, y, meta = self.low_rank(config)
        if config.verbose:
            print(f"Factor[{task.value}]: X{X.shape}")
        return X, y, meta

    def correlated(self, config: FactorConfig):
        width = config.num_features
        mixing = self.rng.normal(size=(width, width)) if config.mixing is None else config.mixing
        rows = self.rng.normal(size=(config.num_samples, width)) @ mixing
        offset = config.offset_scale * self.rng.normal(size=width)
        return rows + offset, None, dict(mixing=mixing, offset=offset)

    def drift(self, config: FactorConfig):
        width = config.num_features
        counts = self.split_counts(config.num_samples, 2)
        halves, mixings = [], []
        for count in counts:
            factors = self.rng.normal(size=(count, width))
            mixings.append(self.rng.normal(size=(width, width)))
            halves.append(factors @ mixings[-1])
        return np.vstack(halves), np.repeat([0, 1], counts), dict(mixing=np.stack(mixings))

    def low_rank(self, config: FactorConfig):
        mixing = config.mixing
        if mixing is None:
            mixing = self.rng.normal(size=(config.num_factors, config.num_features))
        factors = self.rng.normal(size=(config.num_samples, len(mixing)))
        noise = config.noise_scale * self.rng.normal(size=(config.num_samples, mixing.shape[1]))
        return factors @ mixing + noise, factors, dict(mixing=mixing)
