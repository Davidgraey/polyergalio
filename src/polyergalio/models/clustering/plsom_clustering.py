import copy
import time
from typing import Callable, Optional

import polyergalio.distances as distances
import numpy as np
from polyergalio.models.clustering.centroid_network import CentroidNeuralNetwork
from polyergalio.fitted_model import FittedModel
from polyergalio.visuals.cluster_visuals import plot_clusters, plot_convergence, plot_hit_map, plot_som_2d
from polyergalio.models.prototype_structure import PrototypeRecords, lattice_distances, mean_error
from polyergalio.models.validation import check_range
from polyergalio.utilities import update_running_standardize
from numpy.typing import NDArray

DISTANCE_DICT = {
    "euclidean": distances.euclidian_distance,
    "manhattan": distances.manhattan_distance,
    "hamming": distances.hamming_distance,
    "cosine": distances.cosine_distance,
}


class PLSOM(FittedModel):
    """
    Parameterless Self Organizing Map (PLSOM - Berglund & Sitte 2018)

    Unlike a traditional SOM, the PLSOM has minimal configurable hyperparameters that control the gravity of each update
        via neighborhood effects


    This accomplishes two goals: reduction in dimensionality (fewer samples) and pseudo-clustering (each neuron is a prototype for a set of samples).
    The PLSOM's neurons can be easily clustered using a more traditional algorithm; leaving us with a
    sample:pseudo-clustering:cluster membership chain.
    """

    parameter_names = ("weights",)
    state_names = ("hit_map", "neuron_error", "THETAMAX", "error_scale", "q_error_trace", "epsilon_trace", "epoch")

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
        decay_rate: float = 1.0,
    ):
        """
        Create the Self Organizing Map  - rectangular / square grids

        Parameters
        ----------
        width : for simplicity's sake, we make map of width x height neurons.
        height : should be the same as width, number of neurons in h
        input_dim : dimensionality of our input data (should be shape[-1]) -- this is the original number of features
            that we'll be reprojecting through the SOM's dimensions
        theta_min : smallest neighborhood value - set at 0
        theta_max : Maximum neighborhood value - set at or close to width
        lock_seed :int, give an int to lock numpy seed
        distance :distance measure to use, can be 'euclidean', 'manhattan', 'cosine', 'hamming'
        hit_decay : per-epoch multiplier on hit_map and neuron_error, so both describe recent activity rather than the
            whole training history. At 0.9 a neuron's record is largely forgotten over about ten epochs.
        r_decay : per-epoch multiplier carried into the next epoch's starting error_scale (see calc_epsilon), so the
            error scale can relax over training instead of being pinned wherever an early epoch's first sample to set it.
        validation_fraction : fraction of x held out from fitting to score each epoch. 0 (default) disables validation
            entirely
        patience : consecutive epochs without a validation improvement of at least min_delta before training stops early
            Only used when validation_fraction > 0.
        min_delta : minimum drop in validation error that counts as an improvement
        restore_best : if True and validation is enabled, the map is rolled back to its best-validation-epoch state at
            the end of fit(), rather than left at whatever the final epoch produced.
        freeze_fraction : fraction of num_iterations, at the end of training, during which structural changes
            (grow/prune/reinit) are disabled so a late-inserted neuron still gets real training time before the run
            ends. Has no effect on a fixed-lattice PLSOM, only on growing subclasses.
        filter_dead_neurons : cluster only the neurons that win at least one of the samples passed to predict
        decay_rate : weight the running mean and standard deviation keep at each incremental_fit: 1.0 counts every
            sample equally, below 1 older batches fade. It does not protect the neurons, which follow recent data
        """
        super().__init__(seed=lock_seed, input_dimension=input_dim, output_dimension=width * height)

        self.start_shape = (height, width)
        self.N_DIMS = input_dim
        self.VERBOSE = True
        self.verbose = verbose

        # "grid" judges neighborhood by lattice position (see calc_neighborhood); a subclass with no lattice (e.g. a
        # distance-only grower) sets this to "dist" to judge it by distance between neurons' weight vectors instead
        self.neighborhood_method = "grid"

        self.theta_min = theta_min
        self.theta_max = theta_max
        self.THETAMIN = theta_min if theta_min else 1

        # TODO: add feedback messaging if invalid selection. Convert to Enum distances
        self.distance = distance
        self.distance_function = DISTANCE_DICT[distance]

        check_range("validation_fraction", validation_fraction, 0.0, 1.0, include_high=False)
        check_range("freeze_fraction", freeze_fraction, 0.0, 1.0)
        check_range("decay_rate", decay_rate, 0.0, 1.0, include_low=False)
        self.hit_decay = hit_decay
        self.r_decay = r_decay
        self.decay_rate = decay_rate
        self.validation_fraction = validation_fraction
        self.patience = patience
        self.min_delta = min_delta
        self.restore_best = restore_best
        self.freeze_fraction = freeze_fraction
        self.filter_dead_neurons = filter_dead_neurons

        self.reset()

    # -------------    starting state    -------------------------------
    # ------------------------------------------------------------------
    def reset(self) -> None:
        """Return to the state of a new model: nothing learned, no data seen, the generator back at its seed."""
        self.RNG = np.random.default_rng(self.seed)
        self.fitted = False
        self.x_means = None
        self.x_stds = None
        self.num_seen_samples = 0

        self.epoch = 0
        self.weights = None
        self.error_scale = 0
        self.q_error_trace = []
        self.epsilon_trace = []

        self.val_error_trace: list[float] = []
        self.best_val_error: float = float("inf")
        self.best_epoch: Optional[int] = None
        self.structure_frozen: bool = False
        self._best_state: Optional[dict] = None

        self.reset_neurons()

    def reset_neurons(self) -> None:
        """Return to the starting neuron count, neighborhood reach and empty records."""
        self.adopt_shape(self.start_shape)
        self.THETAMAX = self.theta_max if self.theta_max else self.width
        self.hit_map = np.zeros(shape=self.n_neurons)
        self.neuron_error = np.zeros(shape=self.n_neurons)

    def adopt_shape(self, shape: tuple[int, int]) -> None:
        """Take on a (rows, cols) lattice and rebuild its distances."""
        self.network_shape = list(shape)
        self.height, self.width = shape
        self.n_neurons = self.height * self.width
        self.grid_distances = lattice_distances(shape)

    def initialize_weights(self, x: NDArray, method="kaiming") -> NDArray:
        """
        We will use a nnet-style of initialization for weights
        Parameters
        ----------
        x : array of x dataponts
        method :  string - use 'kaiming', "he" or "sample_space"

        Returns
        -------
        returns the init weights -> to assing to self.weights
        """
        if method in ["kaiming", "he"]:
            # may need to scale down bound further!
            bound = np.sqrt(2 / self.N_DIMS)
            # all our values will be between 0 and 1 for categorical data
            return self.RNG.uniform(
                low=0, high=bound, size=(self.n_neurons, self.N_DIMS)
            )

        elif method == "sample_space":
            weights = np.zeros(shape=(self.n_neurons, self.N_DIMS))
            for dim in range(self.N_DIMS):
                low = np.min(x, axis=0)[dim]
                high = np.max(x, axis=0)[dim]
                weights[:, dim] = self.RNG.uniform(
                    low=low, high=high, size=(self.n_neurons)
                )
            return weights

        else:
            return self.RNG.uniform(
                low=-0.1, high=0.1, size=(self.n_neurons, self.N_DIMS)
            )

    def initalize_params(self, x_data: NDArray) -> NDArray:
        """
        Initalize the starting parameters for weights and standardization
        Parameters
        ----------
        x_data :

        Returns
        -------

        """
        _x = copy.deepcopy(x_data)
        self.init_standardize(_x)
        _x = self.standardize(_x)
        self.weights = self.initialize_weights(_x, method="sample_space")
        return _x

    def fit(self,
            x: NDArray,
            num_iterations: int,
            verbose: Optional[bool] = None,
            on_epoch: Optional[Callable[["PLSOM", int], None]] = None,
            ) -> None:
        """
        Learn from x alone: anything learned before is discarded, see incremental_fit to keep it.

        Parameters
        ----------
        on_epoch : optional callback run at the end of every epoch, after after_epoch's own growth/prune decision, as
            (self, step). A way to reach in and get a specific epoch (like for animation) without altering training
            itself
        """
        x = np.asarray(x)
        self.reset()

        if self.validation_fraction > 0:
            n_val = max(1, int(len(x) * self.validation_fraction))
            perm = self.RNG.permutation(len(x))
            val_idx, train_idx = perm[:n_val], perm[n_val:]
            x_train, x_val_raw = x[train_idx], x[val_idx]
        else:
            x_train, x_val_raw = x, None

        # initalize our paramters, weights and standardization trackers the validation split is held out
        _x = self.initalize_params(x_train)
        _x_val = self.standardize(x_val_raw) if x_val_raw is not None else None

        epochs_without_improvement = 0

        for step in range(num_iterations):
            # structural changes freeze for the last freeze_fraction of training
            self.structure_frozen = step >= num_iterations * (1 - self.freeze_fraction)
            self.train_epoch(_x)
            if on_epoch is not None:
                on_epoch(self, step)

            if _x_val is not None:
                _, val_dist = self.forward(_x_val)
                val_error = float(np.mean(np.min(val_dist, axis=-1)))
                self.val_error_trace.append(val_error)

                if val_error < self.best_val_error - self.min_delta:
                    self.best_val_error = val_error
                    self.best_epoch = step
                    self._best_state = copy.deepcopy(self.get_state())
                    epochs_without_improvement = 0
                else:
                    epochs_without_improvement += 1

                if epochs_without_improvement >= self.patience:
                    if self.verbose or verbose:
                        print(
                            f"early stop at epoch {step}, best val error "
                            f"{self.best_val_error:.4f} at epoch {self.best_epoch}"
                        )
                    break

        if _x_val is not None and self.restore_best and self._best_state is not None:
            self.set_state(copy.deepcopy(self._best_state))

        self.fitted = True

        if self.verbose or verbose:
            plot_som_2d(self.weights, self.network_shape, highlight_idx=int(np.argmin(self.hit_map)))
            plot_convergence(self.q_error_trace, self.epsilon_trace)

    def incremental_fit(self, x: NDArray) -> None:
        """
        One pass over a new batch, keeping what was learned before. The first call on a new model starts it.

        The running mean and standard deviation take in the batch first (see decay_rate). Growing maps may change
        structure once per call, judged on the batch and the decayed records.

        Parameters
        ----------
        x : (n, input_dim) new samples, at least 2
        """
        x = np.asarray(x)
        if len(x) < 2:
            raise ValueError(f"incremental_fit needs at least 2 samples, got {len(x)}")

        self.structure_frozen = False
        if self.weights is None:
            _x = self.initalize_params(x)
        else:
            self.update_scaling(x)
            _x = self.standardize(x)
        self.train_epoch(_x)
        self.fitted = True

    def update_scaling(self, x: NDArray) -> None:
        """
        Take a batch into the running mean and standard deviation, and restate the neurons and their records in the
        new units, so the map stays where it was in the data's own units.
        """
        neurons = self.unstandardize(self.weights)
        spread = self.neuron_distances(self.weights).mean()

        self.num_seen_samples = max(self.num_seen_samples * self.decay_rate, 1.0)
        update_running_standardize(self, np.mean(x, axis=0), np.std(x, axis=0, ddof=1), len(x))

        self.weights = self.standardize(neurons)
        if spread > 0:
            self.rescale_distances(self.neuron_distances(self.weights).mean() / spread)

    def rescale_distances(self, factor: float) -> None:
        """Restate recorded distances after a change of units."""
        self.error_scale *= factor
        self.neuron_error *= factor

    def neuron_distances(self, weights: NDArray) -> NDArray:
        """(K, K) distances between neurons under the map's own distance function"""
        return np.stack([self.distance_function(neuron, weights) for neuron in weights])

    def train_epoch(self, _x: NDArray) -> None:
        """One pass over standardized samples, shuffled in place, then any structural change that is due."""
        self.RNG.shuffle(_x)
        # Decay our maximum value of THETA slightly - To  keep the full grid from being pulled back and forth by outliers.
        self.THETAMAX = max(self.THETAMAX * 0.98, self.THETAMIN)

        # fade the per-neuron records so they track recent activity. Without this a neuron that was dead early
        # still reads as dead once busy.
        self.hit_map *= self.hit_decay
        self.neuron_error *= self.hit_decay

        bmu_i, bmu_dist = self.calc_bmu(_x[0])
        # carry the error scale forward across epochs (decayed by r_decay) instead of resetting it to a single
        # noisy point estimate every epoch
        self.error_scale = max(
            self.error_scale * self.r_decay, bmu_dist[bmu_i]
        )

        error_trace = []
        epsilon_trace = []

        for sample_i in range(1, _x.shape[0]):
            _xs = _x[sample_i : sample_i + 1, :]

            bmu_i, sample_distances = self.calc_bmu(_xs)
            bmu_distance = sample_distances[bmu_i]
            epsilon = self.calc_epsilon(bmu_distance)
            theta = self.calc_theta(epsilon)
            neighborhood = self.calc_neighborhood(theta, bmu_i)

            # neighborhood is shape (n_samples, n_neurons, dimensions)
            weight_update = epsilon * (
                neighborhood.reshape(self.n_neurons, -1) * (_xs - self.weights)
            )

            self.weights += weight_update
            self.hit_map[bmu_i] += 1
            self.neuron_error[bmu_i] += bmu_distance

            error_trace.append(bmu_distance)
            epsilon_trace.append(epsilon)

        self.q_error_trace.append(np.mean(error_trace))
        self.epsilon_trace.append(np.mean(epsilon_trace))
        self.after_epoch(self.epoch)
        self.decay_structure_thresholds()
        self.epoch += 1

    def after_epoch(self, step: int) -> None:
        """
        entry point for subclasses that restructure the map between epochs
        """
        pass

    def decay_structure_thresholds(self) -> None:
        """
        entry point for growing subclasses to make structural change progressively
        harder to trigger as training proceeds
        """
        pass

    def mean_neuron_error(self) -> NDArray:
        """
        Average quantization error per sample assigned to each neuron
        """
        return mean_error(self.hit_map, self.neuron_error)

    def records(self) -> PrototypeRecords:
        """The neurons with their hit and error records, as the structure functions take them"""
        return PrototypeRecords(self.weights, self.hit_map, self.neuron_error)

    def adopt(self, records: PrototypeRecords) -> None:
        """
        Take on restructured neurons. BMU distances change scale with the neurons, so the running maximum driving
        epsilon re-establishes itself
        """
        self.weights, self.hit_map, self.neuron_error = records.weights, records.hits, records.errors
        self.n_neurons = len(self.weights)
        self.error_scale = 0

    def calc_bmu(self, x: NDArray) -> tuple[NDArray | int, NDArray]:
        """
        find the best matching unit to the input x

        Parameters
        ----------
        x : input data

        Returns
        -------
        BMU for each sample (shape batch_size, 1), distances to each neuron (shape batch_size, n_neurons)
        """
        dist = self.distance_function(x, self.weights)
        bmu_i = np.argmin(dist, axis=-1)
        return bmu_i, dist

    def calc_epsilon(self, bmu_distance: NDArray) -> NDArray:
        """
        calculate epsilon -- value for the magnitude of the update - it's a value driven by the goodness-of-fit (how
        close / far is this sample from its best matching untit?)

        Parameters
        ----------
        bmu_distance : the distance array between the sample and its best matching unit

        Returns
        -------
        the single-point value epsilon
        """
        self.error_scale = np.max((bmu_distance, self.error_scale), axis=0)
        return bmu_distance / self.error_scale

    def calc_theta(self, epsilon: float | NDArray) -> float | NDArray:
        """
        sets bounds on the reach of the neighborhood function
        uses constants self.THETAMAX and self.THETAMIN - these are usually  set at 0, 1 or 2
        Parameters
        ----------
        epsilon : the calculated epsilon value

        Returns
        -------
        single-value theta for use in neighborhood
        """
        # Using the PLSOM epsilon scale
        theta = max(self.THETAMAX * epsilon, self.THETAMIN)

        return theta

    def get_lateral_distance(self, bmu_i: int, method: str = "dist") -> NDArray:
        """
        applies the distance function to find distance between the bmu and all other neurons
        Parameters
        ----------
        bmu_i : index of the best matching unit under consideration
        method : 'grid' or 'dist' - use the precomputed grid distances (manhattan), or calculate distance between the
            neurons' embedding dimensions

        Returns
        -------
        distance array between bmu and all other neurons
        """
        # return distance between this unit and all others - return should be n_neurons, n_dims
        if method == "dist":
            bmw = self.weights[bmu_i, :]
            return self.distance_function(bmw, self.weights) ** 2

        elif method == "grid":
            return self.grid_distances[bmu_i, :] ** 2

    def calc_neighborhood(self, theta: float | NDArray, bmu_i: int) -> NDArray:
        """
        This is the parameterless mechanism - PLSOM defines the neighborhood function as an area of influence around a
        neuron that's being updated.
        The neighborhood is defined as a Gaussian function (exp(-x**2) of the distance between `active` and the `other`

        Parameters
        ----------
        theta : the derived bounds (see calc_theta)
        bmu_i : the index of the best matching unit

        Returns
        -------
        adjusted gaussian kernel applied to distances
        """

        return np.exp(
            -self.get_lateral_distance(bmu_i, method=self.neighborhood_method)
            / theta**2
        )

    def forward(self, x_data: NDArray) -> tuple[NDArray, NDArray]:
        idxs, dist = self.calc_bmu(x_data[:, np.newaxis, :])
        return idxs, dist

    def calculate_loss(self, **kwargs):
        pass

    def predict(self, x: NDArray, n_clusters: int, verbose: bool = False) -> NDArray:
        """
        Using a dedicated clustering method to predict classes of samples based on the SOM's re-projected
            representation
        We use the clustering method on the SOM's weights, rather than on the dataset directly
        """
        # determine which protoype (SOM neuron) is closest to each sample
        _x = self.standardize(x)

        idxs, dist = self.forward(_x)
        if self.filter_dead_neurons:
            alive_idx, idxs = np.unique(idxs, return_inverse=True)
        else:
            alive_idx = np.arange(self.n_neurons)
        prototypes = self.weights[alive_idx]
        if len(prototypes) < 2:
            return np.zeros(len(_x), dtype=int)

        if verbose or self.verbose:
            print(f"Weights: {self.weights.shape}")
            plot_hit_map(self.hit_map, self.network_shape)

        self.clust_model = CentroidNeuralNetwork(
            max_clusters=min(n_clusters, len(prototypes)), seed=42, initial_clusters=None, epsilon=1e-4
        )

        _, _ = self.clust_model.fit_predict(
            org_x_data=prototypes,
            num_iterations=500,
            fast_forward=False,
            verbose=False,
            skip_standardize=True,
        )

        best_scoring, centroids, labels = self.clust_model.get_optimal()
        print(f"Optimal Clusters at {best_scoring}")

        # assign each sample to its closest SOM neuron / prototype (idxs), then assign that neuron to its cluster (
        # labels)
        x_labels = np.take_along_axis(labels, idxs, axis=0)

        if verbose or self.verbose:
            plot_clusters(prototypes, labels, centroids)
            plot_clusters(x, x_labels)

        return x_labels

    def fit_predict(
        self,
        x_data: NDArray,
        grid_dim: int,
        num_iterations: int,
        max_clusters: int,
        verbose: Optional[bool] = None,
    ):
        """

        Parameters
        ----------

        Returns
        -------

        """
        start = time.time()
        self.fit(x_data, num_iterations)

        prediction = self.predict(x=x_data, n_clusters=max_clusters, verbose=True)

        print("plsom_fit_predict took", time.time() - start)

        if self.verbose or verbose:
            plot_som_2d(self.weights, self.network_shape)
            plot_clusters(x_data, prediction)

        return prediction

    @property
    def input_dim(self) -> int:
        return self.input_dimension

    @property
    def lock_seed(self) -> int:
        return self.seed


if __name__ == "__main__":
    # Example usage
    from polyergalio.generators import RandomDatasetGenerator
    from polyergalio.models.clustering.cluster_metrics import *

    feature_dim = 2
    gen = RandomDatasetGenerator(random_seed=123)
    x_clust, y_clust, meta = gen.generate(
        task="clustering",
        num_samples=1500,
        num_features=feature_dim,
        num_clusters=6,
        noise_scale=0.4,
    )
    plot_clusters(x_clust, y_clust, meta["centroids"])

    max_clusters = 10

    for dim in [10]:
        num_steps = dim * 5
        st = time.time()

        som = PLSOM(
            width=dim,
            height=dim,
            input_dim=feature_dim,
            theta_min=0 + 0.01,
            theta_max=dim - 0.01,
            lock_seed=42,
            distance="euclidean",
            verbose=True,
        )

        predictions = som.fit_predict(
            x_data=x_clust,
            grid_dim=dim,
            num_iterations=num_steps,
            max_clusters=max_clusters,
            verbose=True,
        )

        print("one_cluster predict took: ", time.time() - st)

        print("Predictions:", predictions[:20])
        print("Truth:", y_clust[:20])
        print(homogeneity(predictions, y_clust))

        print(f"silhouette score (1 is best): {silhouette_score(x_clust, predictions)}")
        print(f"CH index (high): {calinski_harabasz_index(x_clust, predictions)}")
        print(f"DB index score (low): {davies_bouldin_index(x_clust, predictions)}")

        print(f"homogenity: {homogeneity(y_clust, predictions)}")
        print(f"Mutual Information: {mutual_information_score(y_clust, predictions)}")
