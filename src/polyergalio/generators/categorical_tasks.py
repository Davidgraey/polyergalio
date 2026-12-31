import numpy as np
from numpy.typing import NDArray

from polyergalio.generators.base_generator import TaskGenerator
from polyergalio.generators.generator_configs import CategoricalConfig
from polyergalio.generators.generator_utilities import to_onehot
from polyergalio.models.activations import softmax


class CategoricalGenerator(TaskGenerator):
    """Classes planted by a linear model; meta holds its true weights and bias."""

    def sigmoid(self, scores: NDArray) -> NDArray:
        return 1.0 / (1.0 + np.exp(-scores))

    def binary(self, config: CategoricalConfig):
        X = self.normal_features(config.num_samples, config.num_features, config.correlation)
        weights = self.keep_informative(self.rng.normal(0, 1, size=config.num_features), config.num_informative)
        bias = self.rng.normal()
        scores = X @ weights + bias + self.rng.normal(0, config.noise_scale, config.num_samples)
        probabilities = self.sigmoid(scores)
        classes = (probabilities >= 0.5).astype(int)
        X, y = self.shuffle(X, to_onehot(classes, 2) if config.onehot else classes)
        meta = dict(
            weights=weights,
            bias=bias,
            mean_prob=probabilities.mean(),
            class_counts=np.bincount(classes, minlength=2),
        )
        if config.verbose:
            print(f"Binary: X{X.shape}, counts={meta['class_counts']}")
        return X, y, meta

    def multiclass(self, config: CategoricalConfig):
        k, n = config.num_classes, config.num_samples
        counts = self.split_counts(n, k)
        favoured = np.concatenate([np.full(count, label, dtype=int) for label, count in enumerate(counts)])
        self.rng.shuffle(favoured)

        X = self.normal_features(n, config.num_features, config.correlation)
        weights = self.keep_informative(self.rng.normal(0, 1, size=(config.num_features, k)), config.num_informative)
        bias = self.rng.normal(0, 1, size=k)
        scores = X @ weights + bias

        # evens out the class counts
        margin = 0.5
        scores[np.arange(n), favoured] += margin

        probabilities = softmax(scores)
        classes = probabilities.argmax(-1)
        class_counts = np.bincount(classes, minlength=k)
        X, y = self.shuffle(X, to_onehot(classes, k) if config.onehot else classes)

        meta = dict(
            weights=weights,
            bias=bias,
            class_counts=class_counts,
            probs_mean=probabilities.mean(axis=0),
            margin=margin,
        )
        if config.verbose:
            print(f"Multiclass: X{X.shape}, counts={class_counts}")
        return X, y, meta

    def multilabel(self, config: CategoricalConfig):
        k = config.num_classes
        X = self.normal_features(config.num_samples, config.num_features, config.correlation)
        weights = self.keep_informative(self.rng.normal(0, 1, size=(config.num_features, k)), config.num_informative)
        bias = self.rng.normal(0, 1, size=k)
        scores = X @ weights + bias + self.rng.normal(0, config.noise_scale, size=(config.num_samples, k))
        probabilities = self.sigmoid(scores)

        y = (probabilities >= 0.5).astype(int)
        if config.ensure_label:
            empty = y.sum(axis=1) == 0
            y[empty, np.argmax(probabilities[empty], axis=1)] = 1
        X, y = self.shuffle(X, y)

        meta = dict(weights=weights, bias=bias, label_frequencies=y.sum(axis=0))
        if config.verbose:
            print(f"Multilabel: X{X.shape}, per-label counts={meta['label_frequencies']}")
        return X, y, meta
