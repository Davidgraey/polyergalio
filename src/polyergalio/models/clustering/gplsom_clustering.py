import time
from typing import Optional

import numpy as np
from numpy.typing import NDArray

from polyergalio.models.clustering.plsom_clustering import PLSOM
from polyergalio.visuals.cluster_visuals import (
    plot_clusters,
    plot_convergence,
    plot_hit_map,
    plot_som_2d,
    plot_structure_growth,
)
from polyergalio.models.prototype_structure import GrowthLimits, ready_to_restructure, restructure_lattice
from polyergalio.models.validation import check_range


class GPLSOM(PLSOM):
    """
    Growing and Shrinking Parameterless SOM -- based on the Growing Self Organized Map (GSOM Alahakoon & Halgamuge 2000)
    Incorporating Parameterless Self Organizing Map (PLSOM - Berglund & Sitte 2018)

    Growth and pruning add or drop a whole row or column, so everything inherited from PLSOM keeps working with the
        same relations - manhattan distance with a defined grid

    Growth follows GSOM, comparing an accumulated quantisation error per neuron against a threshold
        set by a spread factor:

        growth_threshold = -input_dim * ln(spread_factor)

    When the worst neuron's accumulated error passes `growth_threshold` the map grows near that neuron.
        A neuron on the boundary grows outward, and the new line is extrapolated from the two lines behind it.
        An interior neuron splits between its neighbours (interpolated)

    Pruning is the opposite action: a row or column whose share of recent activity falls well below the average is
        dropped, subject to a floor on map size.

    Both signals read the decayed hit_map and neuron_error from PLSOM, so they describe recent behavior rather than the
        whole fitting history.
    """

    state_names = (
        "network_shape", "height", "width", "n_neurons",
        "growth_threshold", "last_structural_epoch", "structure_trace", "start_shape",
    )

    def __init__(
        self,
        width: int,
        height: int,
        input_dim: int,
        theta_min=None,
        theta_max=None,
        lock_seed: int = 42,
        distance="euclidean",
        verbose: bool = False,
        hit_decay: float = 0.9,
        r_decay: float = 0.99,
        validation_fraction: float = 0.0,
        patience: int = 10,
        min_delta: float = 1e-4,
        restore_best: bool = True,
        freeze_fraction: float = 0.15,
        filter_dead_neurons: bool = True,
        spread_factor: float = 0.5,
        growth_anneal: float = 1.0,
        prune_ratio: float = 0.25,
        min_shape: tuple[int, int] = (2, 2),
        max_neurons: Optional[int] = None,
        settle_epochs: int = 3,
        decay_rate: float = 1.0,
    ):
        """
        Parameters
        ----------
        width, height, input_dim, theta_min, theta_max, lock_seed, distance, verbose, hit_decay, r_decay,
        validation_fraction, patience, min_delta, restore_best, freeze_fraction, filter_dead_neurons, decay_rate : PLSOM parameters
            from the parent class

        spread_factor : GSOM spread factor in (0, 1). Increasing this LOWERS the threshold for growth and yields a
            smaller final neuron count / structure
        growth_anneal : per-epoch decay on growth_threshold, so growth can be made progressively harder to trigger as
            training proceeds. 1.0 (default) leaves the threshold fixed across epochs
        prune_ratio : whole row or column of neurons becomes a pruning candidate when its share of recent hits drops
            below this fraction wrt the average group of neurons
        min_shape : (rows, cols) floor, so pruning cannot collapse the map below the minimum
        max_neurons : ceiling on total neurons. Defaults to four times the starting count
        settle_epochs : epochs to wait between structural changes, so the map can converge before it is measured again
        """
        check_range("spread_factor", spread_factor, 0.0, 1.0, include_low=False, include_high=False)
        self.spread_factor = spread_factor
        self.growth_anneal = growth_anneal
        self.prune_ratio = prune_ratio
        self.min_shape = min_shape
        self.max_neurons = max_neurons if max_neurons else 4 * width * height
        self.settle_epochs = settle_epochs

        super().__init__(
            width=width,
            height=height,
            input_dim=input_dim,
            theta_min=theta_min,
            theta_max=theta_max,
            lock_seed=lock_seed,
            distance=distance,
            verbose=verbose,
            hit_decay=hit_decay,
            r_decay=r_decay,
            validation_fraction=validation_fraction,
            patience=patience,
            min_delta=min_delta,
            restore_best=restore_best,
            freeze_fraction=freeze_fraction,
            filter_dead_neurons=filter_dead_neurons,
            decay_rate=decay_rate,
        )

    def reset_neurons(self) -> None:
        """As PLSOM, with the starting growth threshold and no structural changes on record."""
        super().reset_neurons()
        self.growth_threshold = -self.input_dim * np.log(self.spread_factor)
        self.last_structural_epoch = -self.settle_epochs
        self.structure_trace: list[tuple[int, str, int, int]] = []

    # -------------    structural changes    ---------------------------
    # ------------------------------------------------------------------
    def set_state(self, state: dict) -> None:
        """Restore the saved map, then rebuild the lattice distances for its shape."""
        super().set_state(state)
        self.adopt_shape(self.network_shape)

    def after_epoch(self, step: int) -> None:
        """
        At most one structural change per epoch, see restructure_lattice

        Structural changes are disabled entirely once structure_frozen is set (see PLSOM.fit)
        """
        if self.weights is None or not ready_to_restructure(
            step, self.last_structural_epoch, self.settle_epochs, self.structure_frozen
        ):
            return

        limits = GrowthLimits(self.growth_threshold, self.prune_ratio, self.max_neurons, self.THETAMIN)
        change = restructure_lattice(self.records(), self.network_shape, limits, self.min_shape, self.RNG)
        if change is None:
            return

        self.adopt(change.records)
        self.adopt_shape(change.shape)
        self.structure_trace.append((step, change.event.value, *self.network_shape))
        self.last_structural_epoch = step

    def decay_structure_thresholds(self) -> None:
        """make growth progressively harder to trigger as training proceeds"""
        self.growth_threshold *= self.growth_anneal

    def predict(self, x: NDArray, n_clusters: int, verbose: bool = False) -> NDArray:
        """
        The lattice can shrink since construction, so the downstream clusterer runs on the neurons directly rather than
        the  samples, so asking for more clusters than the map can support fails deep inside it with an out of bounds
        partition. Clamp instead.
        """
        affordable = max(2, self.n_neurons // 2)
        if n_clusters > affordable:
            print(
                f"n_clusters {n_clusters} exceeds what a {self.network_shape} "
                f"lattice supports, clamping to {affordable}"
            )
            n_clusters = affordable

        return super().predict(x=x, n_clusters=n_clusters, verbose=verbose)

    def fit_predict(
        self,
        x_data: NDArray,
        grid_dim: int,
        num_iterations: int,
        max_clusters: int,
        verbose: Optional[bool] = None,
    ):
        """fit then predict, reporting where the lattice ended up"""
        start = time.time()
        self.fit(x_data, num_iterations)

        prediction = self.predict(x=x_data, n_clusters=max_clusters, verbose=verbose)

        print(f"gplsom_fit_predict took {time.time() - start:.2f}s")
        print(
            f"lattice finished at {self.network_shape} after "
            f"{len(self.structure_trace)} structural changes"
        )

        if self.verbose or verbose:
            plot_som_2d(self.weights, self.network_shape)
            plot_clusters(x_data, prediction)

        return prediction

    def __str__(self):
        return (
            f"GPLSOM lattice {self.network_shape[0]}x{self.network_shape[1]}, "
            f"growth threshold {self.growth_threshold:.3f}, "
            f"{len(self.structure_trace)} structural changes"
        )


if __name__ == "__main__":
    from polyergalio.generators import RandomDatasetGenerator
    from polyergalio.models.clustering.cluster_metrics import (
        calinski_harabasz_index,
        davies_bouldin_index,
        homogeneity,
        silhouette_score,
    )

    feature_dim = 2
    gen = RandomDatasetGenerator(random_seed=123)
    x_clust, y_clust, meta = gen.generate(
        task="clustering",
        num_samples=1500,
        num_features=feature_dim,
        num_clusters=6,
        noise_scale=0.4,
    )

    # ground truth, before the map sees any of it
    plot_clusters(x_clust, y_clust, meta["centroids"])

    # start deliberately undersized so growth has something to do
    som = GPLSOM(
        width=3,
        height=3,
        input_dim=feature_dim,
        theta_min=0.01,
        theta_max=2.99,
        spread_factor=0.95,
        max_neurons=120,
        verbose=False,
    )

    start_neurons = som.n_neurons
    som.fit(x_clust, num_iterations=60)
    print(som)
    for step, action, rows, cols in som.structure_trace:
        print(f"  epoch {step:3d}  {action:5s} -> {rows}x{cols}")
    print(
        f"quantisation error {som.q_error_trace[0]:.4f} -> {som.q_error_trace[-1]:.4f}"
    )

    # the grown lattice, with the coldest unit marked. The weights live in
    # standardized space, so the samples have to be standardized to match
    plot_som_2d(
        som.weights,
        som.network_shape,
        samples=som.standardize(x_clust),
        highlight_idx=int(np.argmin(som.hit_map)),
    )
    # where the decayed hits landed across the final lattice
    plot_hit_map(som.hit_map, som.network_shape)

    predictions = som.predict(x=x_clust, n_clusters=6)
    print(f"silhouette (1 is best): {silhouette_score(x_clust, predictions):.4f}")
    print(f"CH index (high):        {calinski_harabasz_index(x_clust, predictions):.4f}")
    print(f"DB index (low):         {davies_bouldin_index(x_clust, predictions):.4f}")
    print(f"homogeneity:            {homogeneity(y_clust, predictions):.4f}")

    # the clustering the SOM's prototypes imply for the original samples
    plot_clusters(x_clust, predictions)

    plot_convergence(som.q_error_trace, som.epsilon_trace, "GPLSOM convergence")

    # lattice size over training, which the fixed-size PLSOM has no analogue for
    epochs = [0] + [step for step, *_ in som.structure_trace]
    neurons = [start_neurons] + [
        rows * cols for _, _, rows, cols in som.structure_trace
    ]
    plot_structure_growth(epochs, neurons, "GPLSOM lattice growth")
