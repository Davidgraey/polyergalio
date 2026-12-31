import numpy as np
from numpy.typing import NDArray

from polyergalio.generators.base_generator import TaskGenerator
from polyergalio.generators.generator_configs import ClusterConfig
from polyergalio.generators.generator_constants import OUTLIER_LABEL, ClusterLayout, ClusterShape, ImageShape
from polyergalio.generators.generator_utilities import rotate_2d, shape_mask


class ClusterGenerator(TaskGenerator):

    def generate(self, config: ClusterConfig):
        if config.cluster_layout == ClusterLayout.PINWHEEL:
            return self.pinwheel(config)
        return self.clusters(config)

    def pinwheel(self, config: ClusterConfig):
        """2-D points on the curled arms of a pinwheel (Johnson et al. 2016), the GMVAE paper's synthetic data."""
        arms = config.num_clusters
        y = self.rng.integers(0, arms, config.num_samples)
        spread = np.array([config.radial_spread, config.tangential_spread])
        arm = self.rng.normal(size=(config.num_samples, 2)) * spread + np.array([1.0, 0.0])
        angles = 2.0 * np.pi * y / arms + config.curl_rate * np.exp(arm[:, 0])
        X = np.stack(rotate_2d(arm[:, 0], arm[:, 1], angles), axis=1)
        if config.verbose:
            print(f"Pinwheel: X{X.shape}, {arms} arms")
        return X, y, dict(cluster_sizes=np.bincount(y, minlength=arms))

    def cluster_scale(self, base_scale: float, dims: int, variance_jitter: float) -> NDArray:
        """
        Per-dimension noise scale for one cluster: `base_scale` perturbed by
        an overall per-cluster factor and an independent per-dimension
        factor, both drawn from [1 - variance_jitter, 1 + variance_jitter].
        """
        if variance_jitter <= 0:
            return np.full(dims, base_scale)
        low = max(1.0 - variance_jitter, 0.05)
        high = 1.0 + variance_jitter
        cluster_factor = self.rng.uniform(low, high)
        return base_scale * cluster_factor * self.rng.uniform(low, high, size=dims)

    def place_centroids(self, k: int, dims: int, min_separation: float) -> NDArray:
        """
        Draw k centroids uniformly in a [-3, 3]^dims box. When
        min_separation > 0, a candidate closer than that to any
        already-placed centroid is redrawn, up to 200 tries, after which the
        last candidate is kept rather than looping forever on an infeasible
        request (too many clusters/too large a separation for the box).
        """
        box = 3.0
        centroids = np.empty((k, dims))
        for i in range(k):
            candidate = self.rng.uniform(-box, box, size=dims)
            if min_separation > 0:
                for _ in range(200):
                    if i == 0 or np.min(np.linalg.norm(centroids[:i] - candidate, axis=1)) >= min_separation:
                        break
                    candidate = self.rng.uniform(-box, box, size=dims)
            centroids[i] = candidate
        return centroids

    def shape_points(self, shape: ClusterShape, count: int, extent: float = 1.0, angle: float = 0.0) -> NDArray:
        """
        `count` 2-D points inside the shape by rejection sampling against
        `shape_mask`, rotated by `angle`. MOON is the upper half of a RING.
        """
        moon = shape == ClusterShape.MOON
        mask_shape = ImageShape.RING if moon else ImageShape(shape.value)
        box = extent * 1.2
        points = np.empty((count, 2))
        filled = 0
        while filled < count:
            batch = max((count - filled) * 3, 32)
            candidates = self.rng.uniform(-box, box, size=(batch, 2))
            keep = shape_mask(mask_shape, candidates[:, 0], candidates[:, 1], extent)
            if moon:
                keep = keep & (candidates[:, 1] >= 0)
            kept = candidates[keep]
            take = min(len(kept), count - filled)
            points[filled:filled + take] = kept[:take]
            filled += take
        if angle:
            points[:, 0], points[:, 1] = rotate_2d(points[:, 0], points[:, 1], angle)
        return points

    def cluster_offsets(self, shape: ClusterShape, count: int, scale: NDArray) -> NDArray:
        """(count, dims) points of one cluster relative to its centroid."""
        dims = len(scale)
        if shape == ClusterShape.GAUSSIAN:
            return self.rng.normal(0, scale, size=(count, dims))

        if shape == ClusterShape.ELONGATED:
            axis_scale = scale.copy()
            axis_scale[0] *= 3.0
            axis_scale[1:] *= 0.4
            offsets = self.rng.normal(0, axis_scale, size=(count, dims))
            if dims >= 2:
                angle = self.rng.uniform(0, np.pi)
                offsets[:, 0], offsets[:, 1] = rotate_2d(offsets[:, 0], offsets[:, 1], angle)
            return offsets

        if dims < 2:
            raise ValueError(f"cluster shape '{shape.value}' needs num_features >= 2")
        angle = self.rng.uniform(0, np.pi)
        offsets = np.empty((count, dims))
        offsets[:, :2] = self.shape_points(shape, count, angle=angle) * scale[:2]
        if dims > 2:
            offsets[:, 2:] = self.rng.normal(0, scale[2:], size=(count, dims - 2))
        return offsets

    def outliers(self, count: int, X: NDArray, centroids: NDArray, noise_scale: float) -> NDArray:
        """(count, dims) uniform points over the data's bounding box, or the centroids' when there is no data."""
        if len(X):
            margin = 0.25 * (X.max(axis=0) - X.min(axis=0))
            low, high = X.min(axis=0) - margin, X.max(axis=0) + margin
        else:
            margin = np.full(centroids.shape[1], max(noise_scale, 1e-6) * 3)
            low, high = centroids.min(axis=0) - margin, centroids.max(axis=0) + margin
        return self.rng.uniform(low, high, size=(count, centroids.shape[1]))

    def clusters(self, config: ClusterConfig):
        """
        Point clusters around centroids, plus optional uniform outliers.

        GAUSSIAN is an isotropic ball, ELONGATED an anisotropic, randomly rotated gaussian; the other shapes are
        filled uniformly in the first two dimensions, with gaussian noise in the rest.
        """
        k, dims = config.num_clusters, config.num_features
        num_outliers = max(0, min(round(config.num_samples * config.outlier_fraction), config.num_samples))
        counts = self.split_counts(config.num_samples - num_outliers, k, imbalance=config.imbalance)
        centroids = config.centroids
        if centroids is None:
            centroids = self.place_centroids(k, dims, config.separation * config.noise_scale)

        clusters = []
        for centroid, count, shape in zip(centroids, counts, config.cluster_shape):
            scale = self.cluster_scale(config.noise_scale, dims, config.variance_jitter)
            clusters.append(centroid + self.cluster_offsets(shape, count, scale))
        X = np.vstack(clusters)
        y = np.repeat(np.arange(k), counts)

        if num_outliers:
            X = np.vstack([X, self.outliers(num_outliers, X, centroids, config.noise_scale)])
            y = np.concatenate([y, np.full(num_outliers, OUTLIER_LABEL, dtype=int)])

        X, y = self.shuffle(X, y)
        shapes = [shape.value for shape in config.cluster_shape]
        meta = dict(
            centroids=centroids,
            cluster_sizes=counts,
            cluster_shapes=shapes,
            outlier_count=num_outliers,
            outlier_label=OUTLIER_LABEL,
        )
        if config.verbose:
            print(f"Clustering: X{X.shape}, sizes={counts}, shapes={shapes}, outliers={num_outliers}")
        return X, y, meta
