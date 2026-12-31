"""
Clustering example.

Runs every clustering mechanism in this package -- PLSOM, GPLSOM, FreePLSOM,
SelfOrganizingLatentSpace (SOLS) and CentroidNeuralNetwork -- against several RandomDatasetGenerator
"clustering" scenarios, each picked to show off one of the generator's
clustering controls (plain blobs, non-convex shapes, imbalance/separation,
noise/outliers, higher dimensionality).

For each scenario this prints a metrics report per mechanism (including the
Cubic Clustering Criterion) and shows:

    predictions : the true clusters and every mechanism's, side by side
    matching : how each found cluster lines up with the true ones
    profiles : what makes a cluster, its mean on every feature in deviations from the overall mean
    margins : how sure each assignment is, from the distances to the nearest and second nearest cluster mean

and writes two GIFs, one subplot per mechanism: how its prototypes or centroids evolve over training
(animate_growth), and how each point's cluster evolves over the same steps (animate_membership). Saving uses
matplotlib's own Pillow-backed writer, so no external encoder is required.

SCENARIOS_TO_RUN, STRIDE (keep every Nth step in the animations) and ANIMATE set what a run does.

All of it goes into the figures folder.

Run: python clustering_example.py
"""

import time

import matplotlib.pyplot as plt
import numpy as np

from example_utilities import FIGURE_FOLDER, show_figures
from polyergalio.generators import RandomDatasetGenerator
from polyergalio.models.clustering.centroid_network import CentroidNeuralNetwork
from polyergalio.models.clustering.cluster_metrics import (
    calinski_harabasz_index,
    cubic_clustering_criterion,
    davies_bouldin_index,
    homogeneity,
    silhouette_score,
)
from polyergalio.models.clustering.freeplsom_clustering import FreePLSOM
from polyergalio.models.clustering.gplsom_clustering import GPLSOM
from polyergalio.models.clustering.plsom_clustering import PLSOM
from polyergalio.models.clustering.plsom_latent import SelfOrganizingLatentSpace
from polyergalio.visuals.animation_utils import thin_indices
from polyergalio.visuals.cluster_visuals import (
    animate_growth,
    animate_membership,
    plot_final_predictions,
)
from polyergalio.visuals.figure_utils import colour_scale, panel_grid
from polyergalio.visuals.visuals_constants import FULL_WIDTH

# --------------- Scenarios ---------------
# Each scenario is a RandomDatasetGenerator(task="clustering") config,
# chosen to demonstrate one of the generator's clustering controls.
SCENARIOS = {
    "blobs": dict(
        num_samples=1500,
        num_features=2,
        num_clusters=6,
        noise_scale=0.6,
    ),
    "shapes": dict(
        num_samples=1500,
        num_features=2,
        num_clusters=4,
        noise_scale=0.5,
        cluster_shape=["ring", "moon", "elongated", "disc"],
    ),
    "imbalanced": dict(
        num_samples=1500,
        num_features=2,
        num_clusters=5,
        noise_scale=0.5,
        imbalance=2.5,
        separation=2.0,
    ),
    "noisy": dict(
        num_samples=1500,
        num_features=2,
        num_clusters=5,
        noise_scale=0.5,
        variance_jitter=0.7,
        outlier_fraction=0.08,
    ),
    "high_dim": dict(
        num_samples=1500,
        num_features=8,
        num_clusters=5,
        noise_scale=0.4,
    ),
    "high_dim, noisy": dict(
        num_samples=1500,
        num_features=20,
        num_clusters=9,
        noise_scale=0.77,
    ),
}

SCENARIOS_TO_RUN = ("blobs", "shapes", "noisy", "high_dim")
ANIMATE = True
STRIDE = 3

MECHANISM_NAMES = ("PLSOM", "GPLSOM", "FreePLSOM", "SOLS", "CentroidNN")
GRID_DIM = 6  # PLSOM's fixed width/height
GROW_EPOCHS = 256  # GPLSOM / FreePLSOM
SOLS_ITERATIONS = 256
CNN_MAX_CLUSTERS = 20
CNN_ITERATIONS = 256


# --------------- Metrics report ---------------


def report(name, x_data, truth, prediction, elapsed):
    print(f"  {name:<11s} {elapsed:6.2f}s  clusters found={len(np.unique(prediction))}")
    print(f"      silhouette (1 best):  {silhouette_score(x_data, prediction):.4f}")
    print(
        f"      CH index (high best): {calinski_harabasz_index(x_data, prediction):.4f}"
    )
    print(f"      DB index (low best):  {davies_bouldin_index(x_data, prediction):.4f}")
    print(
        f"      CCC (>2/3 is good):   {cubic_clustering_criterion(x_data, prediction):.4f}"
    )
    print(f"      homogeneity:          {homogeneity(truth, prediction):.4f}")


# --------------- Per-mechanism runners ---------------
# Each returns (prediction, elapsed, history). history is a list of
# per-step snapshots -- one per training epoch for the PLSOM family, one per
# cluster count grown for CentroidNeuralNetwork -- used by animate_growth and
# animate_membership. Snapshots kept by `stride` also carry a cluster
# membership ('prediction' for the PLSOM family, 'labels' for CentroidNN).


def _predict_from_weights(standardize_fn, x_data, weights, k):
    """
    Cluster membership for x_data from one weight snapshot, mirroring
    PLSOM.predict() (nearest prototype, then cluster the prototypes) without
    mutating the live model -- so it can be reused on a past training step.
    """
    _x = standardize_fn(x_data)
    dists = np.linalg.norm(_x[:, np.newaxis, :] - weights[np.newaxis, :, :], axis=2)
    nearest = np.argmin(dists, axis=1)
    clust_model = CentroidNeuralNetwork(
        max_clusters=k, seed=42, initial_clusters=None, epsilon=1e-4
    )
    clust_model.fit_predict(
        org_x_data=weights,
        num_iterations=100,
        fast_forward=False,
        verbose=False,
        skip_standardize=True,
    )
    _, _, neuron_labels = clust_model.get_optimal()
    return neuron_labels[nearest]


def run_plsom(x_data, k, stride=1):
    som = PLSOM(
        width=GRID_DIM,
        height=GRID_DIM,
        input_dim=x_data.shape[1],
        theta_min=0.01,
        theta_max=GRID_DIM - 0.01,
        lock_seed=42,
        distance="euclidean",
        verbose=False,
    )
    history = []

    def on_epoch(model, step):
        history.append(
            dict(
                shape=tuple(model.network_shape),
                weights=model.weights.copy(),
                background=model.standardize(x_data),
            )
        )

    start = time.time()
    som.fit(x_data, num_iterations=GRID_DIM * 5, on_epoch=on_epoch)
    prediction = som.predict(x=x_data, n_clusters=k)
    for idx in thin_indices(len(history), stride):
        history[idx]["prediction"] = _predict_from_weights(
            som.standardize, x_data, history[idx]["weights"], k
        )
    return prediction, time.time() - start, history


def run_gplsom(x_data, k, stride=1):
    som = GPLSOM(
        width=3,
        height=3,
        input_dim=x_data.shape[1],
        theta_min=0.01,
        theta_max=2.99,
        spread_factor=0.95,
        max_neurons=120,
        verbose=False,
    )
    history = []

    def on_epoch(model, step):
        history.append(
            dict(
                shape=tuple(model.network_shape),
                weights=model.weights.copy(),
                background=model.standardize(x_data),
            )
        )

    start = time.time()
    som.fit(x_data, num_iterations=GROW_EPOCHS, on_epoch=on_epoch)
    prediction = som.predict(x=x_data, n_clusters=k)
    print(
        f"      grew to {som.n_neurons} neurons across {len(som.structure_trace)} structural changes"
    )
    for idx in thin_indices(len(history), stride):
        history[idx]["prediction"] = _predict_from_weights(
            som.standardize, x_data, history[idx]["weights"], k
        )
    return prediction, time.time() - start, history


def run_freeplsom(x_data, k, stride=1):
    som = FreePLSOM(
        n_neurons=9,
        input_dim=x_data.shape[1],
        spread_factor=0.95,
        max_neurons=120,
        verbose=False,
        lock_seed=42,
    )
    history = []

    def on_epoch(model, step):
        history.append(
            dict(
                weights=model.weights.copy(),
                background=model.standardize(x_data),
            )
        )

    start = time.time()
    som.fit(x_data, num_iterations=GROW_EPOCHS, on_epoch=on_epoch)
    prediction = som.predict(x=x_data, n_clusters=k)
    print(
        f"      grew to {som.n_neurons} neurons across {len(som.structure_trace)} structural changes"
    )
    for idx in thin_indices(len(history), stride):
        history[idx]["prediction"] = _predict_from_weights(
            som.standardize, x_data, history[idx]["weights"], k
        )
    return prediction, time.time() - start, history


def run_sols(x_data, k, stride=1):
    sols = SelfOrganizingLatentSpace(
        width=GRID_DIM,
        height=GRID_DIM,
        input_dim=x_data.shape[1],
        lock_seed=42,
    )
    history = []

    def on_epoch(model, step):
        history.append(
            dict(
                shape=tuple(model.network_shape),
                weights=model.weights.copy(),
                background=model.standardize(x_data),
            )
        )

    start = time.time()
    sols.fit(x_data, num_iterations=SOLS_ITERATIONS, on_epoch=on_epoch)
    prediction = sols.predict(x_data, n_clusters=k)
    print(f"      settled after {len(history)} cycles")
    for idx in thin_indices(len(history), stride):
        history[idx]["prediction"] = _predict_from_weights(
            sols.standardize, x_data, history[idx]["weights"], k
        )
    return prediction, time.time() - start, history


def run_centroid_nn(x_data, k, stride=1):
    cnn = CentroidNeuralNetwork(max_clusters=max(k + 3, CNN_MAX_CLUSTERS), epsilon=0.2)
    start = time.time()
    cnn.fit_predict(
        x_data,
        num_iterations=CNN_ITERATIONS,
        mini_batch=False,
        verbose=False,
        fast_forward=False,
    )
    _, _, prediction = cnn.get_optimal()
    history = cnn.growth_history()
    for snap in history:
        snap["background"] = x_data
    return prediction, time.time() - start, history


RUNNERS = dict(
    PLSOM=run_plsom,
    GPLSOM=run_gplsom,
    FreePLSOM=run_freeplsom,
    SOLS=run_sols,
    CentroidNN=run_centroid_nn,
)


# --------------- Scenario driver ---------------


def cluster_means(x_data, prediction):
    """Cluster labels in order, and the mean of the rows of each; outliers (label below 0) are left out."""
    labels = np.unique(prediction[prediction >= 0])
    return labels, np.stack([x_data[prediction == label].mean(axis=0) for label in labels])


def plot_matching(truth, predictions):
    """Share of every true cluster (rows, outliers last) that landed in each found cluster, one panel per mechanism."""
    true_labels = sorted(np.unique(truth), key=lambda label: (label < 0, label))
    figure, axes = panel_grid(len(predictions), columns=3)
    for axis, (name, prediction) in zip(axes, predictions.items()):
        found = np.unique(prediction)
        table = np.array([[np.mean(prediction[truth == t] == f) for f in found] for t in true_labels])
        image = axis.imshow(table[:, np.argsort(table.argmax(axis=0), kind="stable")], cmap="Greens", vmin=0, vmax=1, aspect="auto")
        axis.set(title=name, xlabel="found cluster")
        axis.set_xticks([])
        axis.set_yticks(range(len(true_labels)), ["outliers" if t < 0 else f"true {t}" for t in true_labels])
    figure.suptitle("Where each true cluster went; one dark cell per row and column is a perfect match")
    colour_scale(figure, image, axes, "share of the true cluster")
    return figure


def plot_profiles(x_data, prediction, name):
    """Mean of every feature within each found cluster, in standard deviations from the overall mean."""
    labels, means = cluster_means((x_data - x_data.mean(axis=0)) / x_data.std(axis=0), prediction)
    limit = np.abs(means).max()
    figure, axis = plt.subplots(figsize=(min(5 + 0.7 * x_data.shape[1], FULL_WIDTH), 1.6 + 0.5 * len(labels)))
    image = axis.imshow(means, cmap="PRGn", vmin=-limit, vmax=limit, aspect="auto")
    axis.set_xticks(range(x_data.shape[1]), [f"F{i}" for i in range(x_data.shape[1])])
    axis.set_yticks(range(len(labels)), [f"{label} ({np.sum(prediction == label)} rows)" for label in labels])
    axis.set_title(f"{name}: what sets each cluster apart")
    colour_scale(figure, image, axis, "deviations from the mean")
    return figure


def assignment_margin(x_data, prediction):
    """(n,) 0 for a point halfway between two cluster means, 1 for one on its own."""
    _, means = cluster_means(x_data, prediction)
    if len(means) < 2:
        return np.ones(len(x_data))
    distances = np.sort(np.linalg.norm(x_data[:, None] - means[None], axis=-1), axis=1)
    return 1.0 - distances[:, 0] / np.maximum(distances[:, 1], 1e-12)


def plot_margins(x_data, predictions):
    """The first two features, each point coloured by how clear its assignment is."""
    figure, axes = panel_grid(len(predictions), columns=3)
    for axis, (name, prediction) in zip(axes, predictions.items()):
        points = axis.scatter(x_data[:, 0], x_data[:, 1], c=assignment_margin(x_data, prediction), cmap="viridis", s=10, vmin=0, vmax=1)
        axis.set_title(name)
        axis.set_xticks([])
        axis.set_yticks([])
    colour_scale(figure, points, axes, "margin")
    figure.suptitle("How clear each assignment is; dark points sit on a border")
    return figure


def run_scenario(name, config, seed=123, animate=False, stride=1):
    """
    Cluster one scenario with every mechanism, print the reports and show the figures.

    Parameters
    ----------
    name, config : label and generator arguments
    animate : also write and open the two GIFs, into the figures folder
    stride : keep every Nth step in the animations
    """
    print(f"\n=== scenario: {name} ===")
    gen = RandomDatasetGenerator(random_seed=seed)
    x_data, truth, meta = gen.generate(task="clustering", verbose=True, **config)
    k = config["num_clusters"]
    if x_data.shape[1] > 2:
        print(f"      ({x_data.shape[1]} features -- scatter plots show the first two dimensions only)")

    predictions, histories, scores = {}, {}, {}
    for mechanism in MECHANISM_NAMES:
        prediction, elapsed, history = RUNNERS[mechanism](x_data, k, stride=stride)
        report(mechanism, x_data, truth, prediction, elapsed)
        predictions[mechanism], histories[mechanism] = prediction, history
        scores[mechanism] = homogeneity(truth, prediction)

    best = max(scores, key=scores.get)
    label = name.replace(", ", "_")
    figures = {
        f"{label}_predictions": plot_final_predictions(name, x_data, {"true clusters": truth, **predictions}),
        f"{label}_matching": plot_matching(truth, predictions),
        f"{label}_margins": plot_margins(x_data, predictions),
        f"{label}_profiles": plot_profiles(x_data, predictions[best], best),
    }
    if animate:
        FIGURE_FOLDER.mkdir(exist_ok=True)
        animate_growth(name, histories, save_path=str(FIGURE_FOLDER / f"clustering_{label}_growth.gif"), stride=stride)
        animate_membership(name, x_data, histories, save_path=str(FIGURE_FOLDER / f"clustering_{label}_membership.gif"),
                           stride=stride)
    show_figures("clustering", figures)


def main():
    for name in SCENARIOS_TO_RUN:
        run_scenario(name, SCENARIOS[name], animate=ANIMATE, stride=STRIDE)


if __name__ == "__main__":
    main()
