"""
Differentiable prototype layers:
    CentroidLayer (soft k-means)
    PLSOMLayer (soft parameterless SOM)
    GPLSOMLayer (growing lattice)
    FreePLSOMLayer(growing, lattice-free neural gas).

Each layer holds K prototypes, scores every sample against them by squared distance, and replaces the
hard argmin with a temperature softmax. Each also carries its own clustering energy:
    E = (energy_weight / 2N) * sum_n w_n * F_n

where F_n is a free energy over the (optionally neighborhood-smoothed) distances e for the centroid
and lattice layers,
    F_n = -T log sum_k exp(-e_nk / T)
    (T = 0: F_n = min_k e_nk)

And the neural gas energy F_n = sum_k exp(-rank_nk / theta) * d_nk for FreePLSOMLayer.

At T = 0 the classic rules are gradient steps on E:
    k-means (Lloyd): one full-batch step with per-centroid step size N / n_k
    PLSOM family: one single-sample SGD step with learning rate 1,
    w_n = epsilon, theta_decay = 0
"""

from __future__ import annotations

from abc import abstractmethod
from typing import Optional

import numpy as np
from numpy.typing import NDArray

from polyergalio.models.constants import EPSILON
from polyergalio.models.layers.basic_layers import RNG, Layer
from polyergalio.models.layers.layer_constants import PrototypeOutput
from polyergalio.models.prototype_structure import (
    GrowthLimits,
    LatticeChange,
    PoolChange,
    PrototypeRecords,
    lattice_distances,
    lattice_positions,
    mean_error,
    merge_duplicates,
    ready_to_restructure,
    restructure_lattice,
    restructure_pool,
)
from polyergalio.models.validation import check_range


def soft_assign(scores: NDArray, temperature: float) -> tuple[NDArray, NDArray]:
    """
    Assignment and free energy over rows of scores, lowest score wins.

    Returns
    -------
    (N, K) assignment probabilities, (N,) free energy per row
    """
    if temperature <= 0:
        winners = np.argmin(scores, axis=-1)
        assignment = np.zeros_like(scores)
        assignment[np.arange(len(scores)), winners] = 1.0
        return assignment, scores[np.arange(len(scores)), winners]

    logits = -scores / temperature
    peak = logits.max(axis=-1, keepdims=True)
    exponent = np.exp(logits - peak)
    total = exponent.sum(axis=-1, keepdims=True)
    free_energy = -temperature * (peak + np.log(total))[:, 0]
    return exponent / total, free_energy


class PrototypeLayer(Layer):
    """
    Shared forward / backward for layers built on K prototype vectors.

    Input shape: (..., input_dim)
    Output shape: (..., K) for assignment and distance, (..., input_dim) for
    quantized, (..., 2) for coordinates. K is declared as a wildcard on
    layers that grow.

    Not adaptive: SGD steps the prototypes at its own rate, and adaptive
    optimizers (Adam) apply a plain gradient step at learning_rate instead of
    their rescaling, so the epsilon and Lloyd step sizes are kept and no
    optimizer state has to follow structural changes.
    """

    positions: Optional[NDArray] = None
    adaptive: bool = False
    parameter_names = ("weights",)
    state_names = ("initialized",)
    cache_names = (
        "input",
        "kernel",
        "sample_weights",
        "assignment",
        "lead_shape",
        "energy_gradient",
    )

    def __init__(
        self,
        num_prototypes: int,
        input_dimension: int,
        temperature: float = 1.0,
        energy_weight: float = 1.0,
        output_type: PrototypeOutput | str = PrototypeOutput.ASSIGNMENT,
        learning_rate: float = 1.0,
    ):
        """
        Parameters
        ----------
        num_prototypes : prototype vectors held, K
        input_dimension : width of the input and of each prototype
        temperature : softness of the assignment over prototypes; 0 assigns each sample to its nearest prototype alone
        energy_weight : scale on the layer's own clustering energy, which backward adds to the downstream gradient
        output_type : a PrototypeOutput: "assignment" probabilities, squared "distance" to each prototype, the
            "quantized" input, or lattice "coordinates" where the layer has a lattice
        learning_rate : prototype step size under adaptive optimizers (Adam) and in incremental_fit; SGD uses its own
            rate
        """
        super().__init__()
        output_type = PrototypeOutput(output_type)
        if output_type is PrototypeOutput.COORDINATES and self.positions is None:
            raise ValueError(
                f"{self.__class__.__name__} has no prototype positions to emit"
            )

        self.input_dimension = input_dimension
        self.temperature = temperature
        self.energy_weight = energy_weight
        self.output_type = output_type
        self.learning_rate = learning_rate

        self.weights = RNG.normal(0.0, 0.1, size=(num_prototypes, input_dimension))
        self.initialized = False
        self.energy = 0.0

        count = None if self.grows else num_prototypes
        width = {
            PrototypeOutput.ASSIGNMENT: count,
            PrototypeOutput.DISTANCE: count,
            PrototypeOutput.QUANTIZED: input_dimension,
            PrototypeOutput.COORDINATES: 2,
        }[output_type]
        self.declare_shapes(inputs=((input_dimension,),), outputs=((width,),))
        self.zero_gradients()

    @abstractmethod
    def neighborhood(
        self, distances: NDArray, training_now: bool
    ) -> tuple[Optional[NDArray], NDArray]:
        """
        Returns
        -------
        (K, K) symmetric kernel smoothing distances across prototypes, or None
        for no smoothing; (N,) per-sample energy weights. Both are held
        constant in backward.
        """

    def energy_terms(
        self,
        distances: NDArray,
        kernel: Optional[NDArray],
        assignment: NDArray,
        free_energy: NDArray,
    ) -> tuple[NDArray, NDArray]:
        """
        Returns
        -------
        (N,) energy per sample, (N, K) its gradient with respect to distances
        """
        gradient = assignment if kernel is None else assignment @ kernel
        return free_energy, gradient

    def initialize(self, x_data: NDArray) -> None:
        """Place prototypes on randomly drawn samples, jittered so duplicates can separate."""
        rows = RNG.choice(
            len(x_data),
            size=self.num_prototypes,
            replace=len(x_data) < self.num_prototypes,
        )
        jitter = 1e-3 * (np.std(x_data, axis=0) + EPSILON)
        self.weights = (
            x_data[rows]
            + RNG.normal(size=(self.num_prototypes, self.input_dimension)) * jitter
        )
        self.initialized = True

    def distances(self, x_data: NDArray) -> NDArray:
        """Squared euclidean distance of each row to each prototype, (N, K)."""
        squared = (
            np.sum(x_data**2, axis=-1, keepdims=True)
            - 2.0 * x_data @ self.weights.T
            + np.sum(self.weights**2, axis=-1)
        )
        return np.maximum(squared, 0.0)

    def labels(self, x_data: NDArray) -> NDArray:
        """Hard nearest-prototype index per sample."""
        flat = np.asarray(x_data).reshape(-1, self.input_dimension)
        return np.argmin(self.distances(flat), axis=-1).reshape(np.shape(x_data)[:-1])

    def decay(self, factor: float) -> None:
        """Scale the temperature down, sharpening assignments towards hard clustering."""
        self.temperature *= factor

    def forward(self, x_data: NDArray, training_now: Optional[bool] = None) -> NDArray:
        """
        Parameters
        ----------
        x_data : (..., input_dim)
        training_now : whether running statistics update; None follows train() / eval()

        Returns
        -------
        the output selected at construction, leading axes kept
        """
        training_now = self.training if training_now is None else training_now
        x_data = np.asarray(x_data)
        lead_shape = x_data.shape[:-1]
        flat = x_data.reshape(-1, self.input_dimension)
        if not self.initialized:
            self.initialize(flat)

        distances = self.distances(flat)
        kernel, sample_weights = self.neighborhood(distances, training_now)
        scores = distances if kernel is None else distances @ kernel
        assignment, free_energy = soft_assign(scores, self.temperature)
        energy_per_sample, energy_gradient = self.energy_terms(
            distances, kernel, assignment, free_energy
        )

        if self.training:
            self.input, self.kernel, self.sample_weights = flat, kernel, sample_weights
            self.assignment, self.energy_gradient, self.lead_shape = (
                assignment,
                energy_gradient,
                lead_shape,
            )
        self.energy = float(
            self.energy_weight * np.mean(sample_weights * energy_per_sample) / 2.0
        )

        if self.output_type is PrototypeOutput.ASSIGNMENT:
            result = assignment
        elif self.output_type is PrototypeOutput.DISTANCE:
            result = distances
        elif self.output_type is PrototypeOutput.QUANTIZED:
            result = assignment @ self.weights
        else:
            result = assignment @ self.positions
        return result.reshape(*lead_shape, -1)

    def backward(self, incoming_grad: Optional[NDArray] = None) -> NDArray:
        """
        Gradient of (downstream loss + self.energy). Pass None to learn from
        the energy alone.

        Returns
        -------
        (..., input_dim) gradient with respect to the input
        """
        count = len(self.input)
        grad_distances = (
            self.energy_weight
            * self.sample_weights[:, None]
            * self.energy_gradient
            / (2.0 * count)
        )
        grad_scores = np.zeros_like(self.assignment)
        grad_weights = np.zeros_like(self.weights)

        if incoming_grad is not None:
            grad_output = np.asarray(incoming_grad).reshape(count, -1)
            if self.output_type is PrototypeOutput.DISTANCE:
                grad_distances += grad_output
            else:
                if self.output_type is PrototypeOutput.QUANTIZED:
                    grad_weights += self.assignment.T @ grad_output
                if self.temperature > 0:
                    if self.output_type is PrototypeOutput.QUANTIZED:
                        grad_assignment = grad_output @ self.weights.T
                    elif self.output_type is PrototypeOutput.COORDINATES:
                        grad_assignment = grad_output @ self.positions.T
                    else:
                        grad_assignment = grad_output
                    centered = grad_assignment - np.sum(
                        grad_assignment * self.assignment, axis=-1, keepdims=True
                    )
                    grad_scores -= self.assignment * centered / self.temperature

        grad_distances += (
            grad_scores if self.kernel is None else grad_scores @ self.kernel
        )

        grad_weights += 2.0 * (
            grad_distances.sum(axis=0)[:, None] * self.weights
            - grad_distances.T @ self.input
        )
        self.accumulate_gradient("weights", grad_weights)

        grad_input = 2.0 * (
            grad_distances.sum(axis=1, keepdims=True) * self.input
            - grad_distances @ self.weights
        )
        return grad_input.reshape(*self.lead_shape, self.input_dimension)

    def incremental_fit(self, x_data: NDArray, batch_size: Optional[int] = None) -> None:
        """
        One pass over new data, learning from the clustering energy alone and keeping what was learned before; ends
        the epoch, so growing layers may change structure. Inside a network, forward / backward and an optimizer
        train the prototypes on the downstream loss as well.

        Parameters
        ----------
        x_data : (..., input_dim), scaled as the layer's other inputs are; rows are taken in the order given
        batch_size : rows per gradient step at learning_rate, None for a single step
        """
        rows = np.asarray(x_data).reshape(-1, self.input_dimension)
        num_batches = 1 if batch_size is None else max(1, len(rows) // batch_size)
        previous_mode = self.training
        self.train()
        for batch in np.array_split(rows, num_batches):
            self.zero_gradients()
            self.forward(batch)
            self.backward()
            self.update_weights(gradient_weights=self.learning_rate * self.gradient_weights)
        self.end_epoch()
        self.train(previous_mode)

    def end_epoch(self) -> Optional[str]:
        """Call once per pass over the data; a fixed set of prototypes has nothing to do."""
        return None

    def set_weights(self, weights: dict) -> None:
        super().set_weights(weights)
        self.initialized = True
        self.zero_gradients()

    @property
    def num_prototypes(self) -> int:
        return len(self.weights)


class CentroidLayer(PrototypeLayer):
    """
    Soft k-means over num_centroids prototypes; temperature 0 recovers hard
    k-means inertia.
    """

    def __init__(
        self,
        num_centroids: int,
        input_dimension: int,
        temperature: float = 1.0,
        energy_weight: float = 1.0,
        output_type: PrototypeOutput | str = PrototypeOutput.ASSIGNMENT,
        learning_rate: float = 1.0,
    ):
        """
        Parameters
        ----------
        num_centroids : centroids held, K
        input_dimension : width of the input and of each prototype
        temperature : softness of the assignment over prototypes; 0 assigns each sample to its nearest prototype alone
        energy_weight : scale on the layer's own clustering energy, which backward adds to the downstream gradient
        output_type : a PrototypeOutput: "assignment" probabilities, squared "distance" to each prototype, the
            "quantized" input, or lattice "coordinates" where the layer has a lattice
        learning_rate : prototype step size under adaptive optimizers (Adam) and in incremental_fit; SGD uses its own
            rate
        """
        super().__init__(
            num_centroids,
            input_dimension,
            temperature,
            energy_weight,
            output_type,
            learning_rate,
        )

    @property
    def num_centroids(self) -> int:
        return self.num_prototypes

    def neighborhood(
        self, distances: NDArray, training_now: bool
    ) -> tuple[None, NDArray]:
        return None, np.ones(len(distances))


class SOMLayer(PrototypeLayer):
    """
    PLSOM machinery shared by the SOM layers.

    epsilon_n = ||x_n - w_bmu|| / r weights each sample's energy, r being a
    decaying running maximum of winner distance. One neighborhood serves the
    batch: theta = max(theta_max * running_epsilon, theta_min), where
    running_epsilon is a decayed average of batch epsilon. Per-prototype hit
    and error records accumulate in training and decay once per epoch
    (end_epoch), which is also where growing layers restructure.
    """

    state_names = (
        "scale",
        "running_epsilon",
        "hit_map",
        "node_error",
        "epoch",
        "frozen",
    )

    def __init__(
        self,
        num_prototypes: int,
        input_dimension: int,
        theta_min: float,
        theta_max: Optional[float],
        r_decay: float,
        theta_decay: float,
        hit_decay: float,
        temperature: float,
        energy_weight: float,
        output_type: PrototypeOutput | str,
        learning_rate: float,
    ):
        """
        Parameters
        ----------
        num_prototypes : prototype vectors held, K
        input_dimension : width of the input and of each prototype
        theta_min : smallest neighborhood size
        theta_max : neighborhood size when every sample is as far from its winner as r
        r_decay : per-batch decay on r, the running maximum of winner distance that epsilon is measured against
        theta_decay : weight on the previous running_epsilon when it is updated with a batch's mean epsilon; 0 uses the
            current batch alone
        hit_decay : per-epoch decay on the hit and error records
        temperature : softness of the assignment over prototypes; 0 assigns each sample to its nearest prototype alone
        energy_weight : scale on the layer's own clustering energy, which backward adds to the downstream gradient
        output_type : a PrototypeOutput: "assignment" probabilities, squared "distance" to each prototype, the
            "quantized" input, or lattice "coordinates" where the layer has a lattice
        learning_rate : prototype step size under adaptive optimizers (Adam) and in incremental_fit; SGD uses its own
            rate. 1.0 is the classic PLSOM step
        """
        self.theta_min = theta_min
        self.theta_max = theta_max
        self.r_decay = r_decay
        self.theta_decay = theta_decay
        self.hit_decay = hit_decay
        self.scale = 0.0
        self.running_epsilon = 1.0
        self.epoch = 0
        self.frozen = False
        self.structure_trace: list[tuple[int, str, int]] = []
        super().__init__(
            num_prototypes,
            input_dimension,
            temperature,
            energy_weight,
            output_type,
            learning_rate,
        )
        self.hit_map = np.zeros(num_prototypes)
        self.node_error = np.zeros(num_prototypes)

    @abstractmethod
    def neighborhood_kernel(self) -> Optional[NDArray]:
        """(K, K) kernel at the current theta, or None."""

    @property
    def theta(self) -> float:
        return max(self.theta_max * self.running_epsilon, self.theta_min)

    def mean_node_error(self) -> NDArray:
        """Decayed winner distance per decayed hit, in units of a single distance."""
        return mean_error(self.hit_map, self.node_error)

    def neighborhood(
        self, distances: NDArray, training_now: bool
    ) -> tuple[Optional[NDArray], NDArray]:
        winners = np.argmin(distances, axis=-1)
        winner_distance = np.sqrt(distances[np.arange(len(distances)), winners])
        if training_now:
            self.scale = max(self.scale * self.r_decay, float(winner_distance.max()))
            np.add.at(self.hit_map, winners, 1.0)
            np.add.at(self.node_error, winners, winner_distance)

        epsilon = np.clip(winner_distance / max(self.scale, EPSILON), 0.0, 1.0)
        if training_now:
            self.running_epsilon = self.theta_decay * self.running_epsilon + (
                1.0 - self.theta_decay
            ) * float(epsilon.mean())
        return self.neighborhood_kernel(), epsilon

    def restructure(self) -> Optional[str]:
        """At most one structural change; returns its name, or None. Static maps never change."""
        return None

    def end_epoch(self) -> Optional[str]:
        """
        Call once per pass over the data: restructure, then decay the hit and
        error records.

        Returns
        -------
        the structural change made, or None
        """
        event = self.restructure()
        if event is not None:
            self.structure_trace.append((self.epoch, event, self.num_prototypes))
            self.last_structural_epoch = self.epoch
        self.hit_map *= self.hit_decay
        self.node_error *= self.hit_decay
        self.epoch += 1
        return event

    def records(self) -> PrototypeRecords:
        """The prototypes with their hit and error records, as the structure functions take them."""
        return PrototypeRecords(self.weights, self.hit_map, self.node_error)

    def adopt(self, records: PrototypeRecords) -> None:
        """Take on restructured prototypes: r re-establishes itself, gradients and caches are cleared."""
        self.weights, self.hit_map, self.node_error = records.weights, records.hits, records.errors
        self.scale = 0.0
        self.zero_gradients()
        self.purge()

    def decay(self, factor: float) -> None:
        """Scale temperature and theta_max down; theta_max is floored at theta_min."""
        super().decay(factor)
        self.theta_max = max(self.theta_max * factor, self.theta_min)


class PLSOMLayer(SOMLayer):
    """
    Soft parameterless SOM on a width x height lattice.

    Distances are smoothed by the lattice gaussian before assignment (soft
    topographic vector quantization). Memory is K x K for the neighborhood,
    independent of batch size.
    """

    def __init__(
        self,
        width: int,
        height: int,
        input_dimension: int,
        theta_min: float = 1.0,
        theta_max: Optional[float] = None,
        r_decay: float = 0.99,
        theta_decay: float = 0.9,
        hit_decay: float = 0.9,
        temperature: float = 1.0,
        energy_weight: float = 1.0,
        output_type: PrototypeOutput | str = PrototypeOutput.ASSIGNMENT,
        learning_rate: float = 1.0,
    ):
        """
        Parameters
        ----------
        width : lattice columns
        height : lattice rows
        input_dimension : width of the input and of each prototype
        theta_min : smallest neighborhood size, in lattice steps
        theta_max : largest neighborhood size, in lattice steps; the longer side of the lattice if None
        r_decay : per-batch decay on r, the running maximum of winner distance that epsilon is measured against
        theta_decay : weight on the previous running_epsilon when it is updated with a batch's mean epsilon; 0 uses the
            current batch alone
        hit_decay : per-epoch decay on the hit and error records
        temperature : softness of the assignment over prototypes; 0 assigns each sample to its nearest prototype alone
        energy_weight : scale on the layer's own clustering energy, which backward adds to the downstream gradient
        output_type : a PrototypeOutput: "assignment" probabilities, squared "distance" to each prototype, the
            "quantized" input, or lattice "coordinates" where the layer has a lattice
        learning_rate : prototype step size under adaptive optimizers (Adam) and in incremental_fit; SGD uses its own
            rate. 1.0 is the classic PLSOM step
        """
        self.adopt_shape((height, width))
        super().__init__(
            width * height,
            input_dimension,
            theta_min,
            theta_max if theta_max else float(max(width, height)),
            r_decay,
            theta_decay,
            hit_decay,
            temperature,
            energy_weight,
            output_type,
            learning_rate,
        )

    def adopt_shape(self, shape: tuple[int, int]) -> None:
        """Take on a (rows, cols) lattice: prototype positions (K, 2) and distances between them (K, K)."""
        self.height, self.width = shape
        self.positions = lattice_positions(shape)
        self.lattice = lattice_distances(shape)

    def neighborhood_kernel(self) -> NDArray:
        """Lattice gaussian at the current theta, (K, K)."""
        return np.exp(-(self.lattice**2) / self.theta**2)


class GPLSOMLayer(PLSOMLayer):
    """
    Growing and shrinking PLSOM layer; the lattice stays a full rectangle.

    At end_epoch, when the worst node's mean error passes
    GT = -input_dim * ln(spread_factor), a row or column is added near it:
    extrapolated outward at a boundary, interpolated between neighbours in
    the interior. Otherwise the coldest row or column is dropped when its
    share of hits falls below prune_ratio of the average line, or
    reinitialized when min_shape blocks the drop. The assignment and distance
    widths change with the map, so connect downstream of quantized or
    coordinates output, or freeze the structure before connecting.
    """

    grows = True
    state_names = ("growth_threshold", "last_structural_epoch")

    def __init__(
        self,
        width: int,
        height: int,
        input_dimension: int,
        theta_min: float = 1.0,
        theta_max: Optional[float] = None,
        r_decay: float = 0.99,
        theta_decay: float = 0.9,
        hit_decay: float = 0.9,
        spread_factor: float = 0.5,
        growth_anneal: float = 1.0,
        prune_ratio: float = 0.25,
        min_shape: tuple[int, int] = (2, 2),
        max_neurons: Optional[int] = None,
        settle_epochs: int = 3,
        temperature: float = 1.0,
        energy_weight: float = 1.0,
        output_type: PrototypeOutput | str = PrototypeOutput.ASSIGNMENT,
        learning_rate: float = 1.0,
    ):
        """
        Parameters
        ----------
        width : starting lattice columns
        height : starting lattice rows
        input_dimension : width of the input and of each prototype
        theta_min : smallest neighborhood size, in lattice steps
        theta_max : largest neighborhood size, in lattice steps; the longer side of the starting lattice if None
        r_decay : per-batch decay on r, the running maximum of winner distance that epsilon is measured against
        theta_decay : weight on the previous running_epsilon when it is updated with a batch's mean epsilon; 0 uses the
            current batch alone
        hit_decay : per-epoch decay on the hit and error records
        spread_factor : GSOM spread factor in (0, 1); lower grows a smaller map
        growth_anneal : per-epoch multiplier on the growth threshold
        prune_ratio : share of the average line's hits below which a line is cold
        min_shape : (rows, cols) floor
        max_neurons : ceiling on prototype count, default four times the start
        settle_epochs : epochs between structural changes
        temperature : softness of the assignment over prototypes; 0 assigns each sample to its nearest prototype alone
        energy_weight : scale on the layer's own clustering energy, which backward adds to the downstream gradient
        output_type : a PrototypeOutput: "assignment" probabilities, squared "distance" to each prototype, the
            "quantized" input, or lattice "coordinates" where the layer has a lattice
        learning_rate : prototype step size under adaptive optimizers (Adam) and in incremental_fit; SGD uses its own
            rate. 1.0 is the classic PLSOM step
        """
        check_range("spread_factor", spread_factor, 0.0, 1.0, include_low=False, include_high=False)
        self.spread_factor = spread_factor
        self.growth_threshold = -input_dimension * np.log(spread_factor)
        self.growth_anneal = growth_anneal
        self.prune_ratio = prune_ratio
        self.min_shape = tuple(min_shape)
        self.max_neurons = max_neurons if max_neurons else 4 * width * height
        self.settle_epochs = settle_epochs
        self.last_structural_epoch = -settle_epochs
        super().__init__(
            width,
            height,
            input_dimension,
            theta_min,
            theta_max,
            r_decay,
            theta_decay,
            hit_decay,
            temperature,
            energy_weight,
            output_type,
            learning_rate,
        )

    def pick_change(self) -> Optional[LatticeChange]:
        """The structural change due this epoch, or None."""
        if not ready_to_restructure(self.epoch, self.last_structural_epoch, self.settle_epochs, self.frozen):
            return None
        limits = GrowthLimits(self.growth_threshold, self.prune_ratio, self.max_neurons, self.theta_min)
        return restructure_lattice(self.records(), (self.height, self.width), limits, self.min_shape, RNG)

    def restructure(self) -> Optional[str]:
        change = self.pick_change()
        self.growth_threshold *= self.growth_anneal
        if change is None:
            return None
        self.adopt(change.records)
        self.adopt_shape(change.shape)
        return change.event.value


class FreePLSOMLayer(SOMLayer):
    """
    Growing and shrinking PLSOM layer with no lattice (neural gas).

    The energy weights each prototype by exp(-rank / theta), rank being its
    distance order to the sample, held constant in backward. At end_epoch,
    near-duplicate prototypes (closer than merge_radius) are merged; then,
    paced by settle_epochs, the worst prototype is split with its nearest
    neighbour when its mean error passes GT = -input_dim * ln(spread_factor),
    or the coldest is pruned below prune_ratio of average hits, or
    reinitialized when min_neurons blocks the prune. The assignment and
    distance widths change with the map.
    """

    grows = True
    state_names = ("growth_threshold", "last_structural_epoch")

    def __init__(
        self,
        n_neurons: int,
        input_dimension: int,
        theta_min: float = 1.0,
        theta_max: Optional[float] = None,
        merge_radius: Optional[float] = None,
        r_decay: float = 0.99,
        theta_decay: float = 0.9,
        hit_decay: float = 0.9,
        spread_factor: float = 0.5,
        growth_anneal: float = 1.0,
        prune_ratio: float = 0.25,
        min_neurons: int = 2,
        max_neurons: Optional[int] = None,
        settle_epochs: int = 3,
        temperature: float = 1.0,
        energy_weight: float = 1.0,
        output_type: PrototypeOutput | str = PrototypeOutput.ASSIGNMENT,
        learning_rate: float = 1.0,
    ):
        """
        Parameters
        ----------
        n_neurons : starting prototype count
        input_dimension : width of the input and of each prototype
        theta_min : smallest neighborhood size, in units of rank
        theta_max : largest neighborhood size, in units of rank; half the starting count if None
        merge_radius : weight-space distance below which two prototypes merge; defaults to 1e-3 of the initial
            prototypes' spread
        r_decay : per-batch decay on r, the running maximum of winner distance that epsilon is measured against
        theta_decay : weight on the previous running_epsilon when it is updated with a batch's mean epsilon; 0 uses the
            current batch alone
        hit_decay : per-epoch decay on the hit and error records
        spread_factor : GSOM spread factor in (0, 1); lower grows a smaller map
        growth_anneal : per-epoch multiplier on the growth threshold
        prune_ratio : share of the average prototype's hits below which a prototype is cold
        min_neurons : floor on prototype count
        max_neurons : ceiling on prototype count, default four times the start
        settle_epochs : epochs between structural changes
        temperature : softness of the assignment over prototypes; 0 assigns each sample to its nearest prototype alone
        energy_weight : scale on the layer's own clustering energy, which backward adds to the downstream gradient
        output_type : a PrototypeOutput: "assignment" probabilities, squared "distance" to each prototype, or the
            "quantized" input. "coordinates" needs a lattice, so it is rejected
        learning_rate : prototype step size under adaptive optimizers (Adam) and in incremental_fit; SGD uses its own
            rate. 1.0 is the classic PLSOM step
        """
        check_range("spread_factor", spread_factor, 0.0, 1.0, include_low=False, include_high=False)
        self.merge_radius = merge_radius
        self.spread_factor = spread_factor
        self.growth_threshold = -input_dimension * np.log(spread_factor)
        self.growth_anneal = growth_anneal
        self.prune_ratio = prune_ratio
        self.min_neurons = min_neurons
        self.max_neurons = max_neurons if max_neurons else 4 * n_neurons
        self.settle_epochs = settle_epochs
        self.last_structural_epoch = -settle_epochs
        super().__init__(
            n_neurons,
            input_dimension,
            theta_min,
            theta_max if theta_max else max(1.0, n_neurons / 2),
            r_decay,
            theta_decay,
            hit_decay,
            temperature,
            energy_weight,
            output_type,
            learning_rate,
        )

    @property
    def n_neurons(self) -> int:
        return self.num_prototypes

    def initialize(self, x_data: NDArray) -> None:
        super().initialize(x_data)
        if self.merge_radius is None:
            spread = np.linalg.norm(
                self.weights - self.weights.mean(axis=0), axis=-1
            ).mean()
            self.merge_radius = float(1e-3 * spread)

    def neighborhood_kernel(self) -> None:
        return None

    def energy_terms(
        self,
        distances: NDArray,
        kernel: None,
        assignment: NDArray,
        free_energy: NDArray,
    ) -> tuple[NDArray, NDArray]:
        ranks = np.argsort(np.argsort(distances, axis=-1), axis=-1)
        rank_weights = np.exp(-ranks / self.theta)
        return np.sum(rank_weights * distances, axis=-1), rank_weights

    def prototype_distances(self, weights: NDArray) -> NDArray:
        """(K, K) euclidean distances between prototypes."""
        return np.linalg.norm(weights[:, None] - weights[None], axis=-1)

    def pick_change(self) -> Optional[PoolChange]:
        """The structural change due this epoch, or None. Merging runs even while the structure is frozen."""
        merged = merge_duplicates(self.records(), self.min_neurons, self.merge_radius, self.prototype_distances)
        if merged is not None:
            return merged
        if not ready_to_restructure(self.epoch, self.last_structural_epoch, self.settle_epochs, self.frozen):
            return None
        limits = GrowthLimits(self.growth_threshold, self.prune_ratio, self.max_neurons, self.theta_min)
        return restructure_pool(self.records(), limits, self.min_neurons, self.prototype_distances, RNG)

    def restructure(self) -> Optional[str]:
        change = self.pick_change()
        self.growth_threshold *= self.growth_anneal
        if change is None:
            return None
        self.adopt(change.records)
        return change.event.value
