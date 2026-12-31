"""
Clustering layers example.

Trains the differentiable prototype layers -- CentroidLayer, PLSOMLayer,
GPLSOMLayer and FreePLSOMLayer -- in two ways.

Unsupervised: incremental_fit() makes one pass per epoch. The layer learns
from its own clustering energy alone, and the growing layers may grow, prune
and merge at the end of each pass; decay() sharpens the assignments.

Supervised: FullyConnectedLayer encoder -> clustering layer -> FullyConnectedLayer
classifier, trained with cross entropy. The downstream loss reaches both the
encoder and the prototypes through the soft assignment. Adam trains the
encoder and classifier; the clustering layer is not adaptive, so Adam gives
its prototypes a plain gradient step at the layer's own learning_rate.

Figures
    layouts : the prototypes each layer settles on, over the true clusters
    training : quantization error, prototype count and how decided the soft assignments are, per epoch
    classifier : the loss through the layer, and prototypes grown or pruned on the way
    prototypes : which prototype carries which class. Everything the classifier sees passes through the layer, so
        this table reads as the network's reasoning

Run: python NNet_clustering_layers_example.py
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from example_utilities import seed_layers, show_figures
from polyergalio.generators import RandomDatasetGenerator
from polyergalio.generators.generator_utilities import to_onehot
from polyergalio.models.activations import softmax
from polyergalio.models.clustering.cluster_metrics import homogeneity
from polyergalio.models.constants import ClassificationTask
from polyergalio.models.layers import (
    CentroidLayer,
    FreePLSOMLayer,
    FullyConnectedLayer,
    GPLSOMLayer,
    PLSOMLayer,
)
from polyergalio.models.model_loss import CrossEntropyLoss
from polyergalio.models.network import Network
from polyergalio.models.optimizers import Adam
from polyergalio.visuals.cluster_visuals import plot_prototype_layouts
from polyergalio.visuals.figure_utils import colour_scale, panel_grid, shared_legend

LAYER_NAMES = ("CentroidLayer", "PLSOMLayer", "GPLSOMLayer", "FreePLSOMLayer")

NUM_SAMPLES = 900
NUM_CLUSTERS = 5
UNSUPERVISED_FEATURES = 2
SUPERVISED_FEATURES = 8

GRID_DIM = 5
START_GRID_DIM = 3
START_NEURONS = 9
SPREAD_FACTOR = 0.95
TEMPERATURE = 0.3
ANNEAL = 0.97
FREEZE_FRACTION = 0.15

UNSUPERVISED_EPOCHS = 60
UNSUPERVISED_BATCH = 100
UNSUPERVISED_RATES = {"CentroidLayer": 3.0, "PLSOMLayer": 1.0, "GPLSOMLayer": 1.0, "FreePLSOMLayer": 1.0}

HIDDEN_DIM = 8
PROTOTYPE_RATE = 0.05
ENERGY_WEIGHT = 0.1
SUPERVISED_EPOCHS = 60
SUPERVISED_BATCH = 100
LEARNING_RATE = 0.02


def make_data(num_features: int, seed: int = 0):
    """
    Standardized "clustering" data and its true labels.

    Returns
    -------
    features (standardized), integer labels
    """
    x, labels, meta = RandomDatasetGenerator(random_seed=seed).generate(
        task="clustering",
        num_samples=NUM_SAMPLES,
        num_features=num_features,
        num_clusters=NUM_CLUSTERS,
        noise_scale=0.6,
        verbose=False,
    )
    return (x - x.mean(axis=0)) / x.std(axis=0), labels.astype(int)


def build_layer(name: str, input_dim: int, num_clusters: int = NUM_CLUSTERS, output_type: str = "assignment", **options):
    """
    One of LAYER_NAMES with this example's settings; options override them.

    Parameters
    ----------
    name : entry of LAYER_NAMES
    input_dim : width of the vectors being clustered
    num_clusters : centroid count for CentroidLayer
    output_type : assignment, distance, quantized or coordinates (coordinates
        only on the lattice layers)
    """
    common = dict(temperature=TEMPERATURE, output_type=output_type)
    if name == "CentroidLayer":
        return CentroidLayer(num_clusters, input_dim, **{**common, **options})
    if name == "PLSOMLayer":
        return PLSOMLayer(GRID_DIM, GRID_DIM, input_dim, **{**common, **options})
    if name == "GPLSOMLayer":
        return GPLSOMLayer(
            START_GRID_DIM, START_GRID_DIM, input_dim, spread_factor=SPREAD_FACTOR, **{**common, **options}
        )
    if name == "FreePLSOMLayer":
        return FreePLSOMLayer(
            START_NEURONS, input_dim, spread_factor=SPREAD_FACTOR, **{**common, **options}
        )
    raise ValueError(f"name must be one of {LAYER_NAMES}, got {name!r}")


def quantization_error(layer, x: np.ndarray) -> float:
    """Mean distance from each sample to its nearest prototype."""
    return float(np.sqrt(layer.distances(x).min(axis=-1)).mean())


def assignment_certainty(layer, x: np.ndarray) -> float:
    """Mean over rows of the largest soft assignment, 1 when every row belongs to one prototype."""
    return float(softmax(-layer.distances(x) / layer.temperature).max(axis=-1).mean())


def freeze_late(layer, epoch: int, epochs: int) -> None:
    """Stop structural changes for the last FREEZE_FRACTION of training."""
    layer.frozen = epoch >= (1.0 - FREEZE_FRACTION) * epochs


def train_unsupervised(layer, x: np.ndarray, epochs: int = UNSUPERVISED_EPOCHS, batch_size: int = UNSUPERVISED_BATCH,
                       anneal: float = ANNEAL, seed: int = 0) -> list:
    """
    Train a layer on its clustering energy alone.

    Parameters
    ----------
    layer : a prototype layer
    x : standardized data

    Returns
    -------
    per-epoch snapshots: dict(epoch, error, num_prototypes, certainty, weights)
    """
    rng = np.random.default_rng(seed)
    history = []

    for epoch in range(epochs):
        freeze_late(layer, epoch, epochs)
        layer.incremental_fit(x[rng.permutation(len(x))], batch_size)
        layer.decay(anneal)
        history.append(
            dict(epoch=epoch, error=quantization_error(layer, x), num_prototypes=layer.num_prototypes,
                 certainty=assignment_certainty(layer, x), weights=layer.weights.copy())
        )
    return history


def cluster_unsupervised(name: str, x: np.ndarray, labels: np.ndarray, num_clusters: int = NUM_CLUSTERS,
                         epochs: int = UNSUPERVISED_EPOCHS, batch_size: int = UNSUPERVISED_BATCH,
                         anneal: float = ANNEAL, **options) -> dict:
    """
    Build and train one layer, then print how it did.

    Returns
    -------
    dict(layer, history, homogeneity)
    """
    layer = build_layer(name, x.shape[1], num_clusters, **{"learning_rate": UNSUPERVISED_RATES[name], **options})
    history = train_unsupervised(layer, x, epochs, batch_size, anneal)
    score = homogeneity(labels, layer.labels(x))
    events = [event for _, event, _ in getattr(layer, "structure_trace", [])]
    print(
        f"  {name:<15s} prototypes={layer.num_prototypes:3d}  "
        f"quantization error {history[0]['error']:.3f} -> {history[-1]['error']:.3f}  "
        f"homogeneity {score:.3f}  "
        f"grow/prune/merge/reinit {events.count('grow')}/{events.count('prune')}/{events.count('merge')}/{events.count('reinit')}"
    )
    return dict(layer=layer, history=history, homogeneity=score)


def build_classifier(name: str, num_features: int, num_classes: int, hidden_dim: int = HIDDEN_DIM,
                     energy_weight: float = ENERGY_WEIGHT, prototype_rate: float = PROTOTYPE_RATE, **options) -> Network:
    """
    Encoder -> clustering layer -> classifier.

    Growing layers emit quantized output, whose width does not change with
    the map, so the classifier can be wired before any growth happens.

    Parameters
    ----------
    energy_weight : weight of the layer's own clustering energy next to the classification loss
    prototype_rate : the layer's learning_rate, its prototype step under Adam
    options : other layer settings, such as temperature
    """
    output_type = "quantized" if name in ("GPLSOMLayer", "FreePLSOMLayer") else "assignment"
    clustering = build_layer(
        name, hidden_dim, num_classes, output_type, energy_weight=energy_weight, learning_rate=prototype_rate, **options
    )
    width = clustering.shapes["output"][0][0] or hidden_dim

    net = Network(name=f"classifier_{name}", input_shape=(num_features,))
    encoded = net.connect(FullyConnectedLayer(num_features, hidden_dim, activation_type="tanh"), net.input, name="encoder")
    clustered = net.connect(clustering, encoded, name="clusters")
    net.output = net.connect(
        FullyConnectedLayer(width, num_classes, activation_type="linear", is_output=True), clustered, name="classifier"
    )
    return net


def accuracy(logits: np.ndarray, labels: np.ndarray) -> float:
    """Fraction of rows whose argmax logit matches the label."""
    return float(np.mean(np.argmax(logits, axis=-1) == labels))


def train_classifier(net: Network, x: np.ndarray, labels: np.ndarray, epochs: int = SUPERVISED_EPOCHS,
                     batch_size: int = SUPERVISED_BATCH, learning_rate: float = LEARNING_RATE,
                     anneal: float = ANNEAL, seed: int = 0) -> dict:
    """
    Train the classifier with cross entropy and Adam, restructuring the
    clustering layer after each epoch.

    Returns
    -------
    dict of accuracy before and after, per-epoch losses and prototype counts, and the mean prototype shift (None when the map grew or shrank)
    """
    layer = net.node("clusters").layer
    targets = to_onehot(labels, int(labels.max()) + 1)
    loss_fn = CrossEntropyLoss(ClassificationTask.MULTINOMIAL)
    optimizer = Adam(learning_rate)
    rng = np.random.default_rng(seed)

    net.eval()
    before = accuracy(net.forward(x), labels)
    start = layer.weights.copy()
    losses, counts = [], []

    for epoch in range(epochs):
        net.train()
        for batch in np.array_split(rng.permutation(len(x)), max(1, len(x) // batch_size)):
            net.zero_gradients()
            loss = loss_fn(net.forward(x[batch]), targets[batch])
            net.backward(loss_fn.backward())
            optimizer.step(net)
        freeze_late(layer, epoch, epochs)
        layer.end_epoch()
        layer.decay(anneal)
        losses.append(float(loss))
        counts.append(layer.num_prototypes)

    net.eval()
    after = accuracy(net.forward(x), labels)
    moved = float(np.abs(layer.weights - start).mean()) if layer.weights.shape == start.shape else None
    return dict(before=before, after=after, losses=losses, counts=counts, moved=moved)


def classify_supervised(name: str, x: np.ndarray, labels: np.ndarray, epochs: int = SUPERVISED_EPOCHS,
                        batch_size: int = SUPERVISED_BATCH, learning_rate: float = LEARNING_RATE,
                        hidden_dim: int = HIDDEN_DIM, energy_weight: float = ENERGY_WEIGHT,
                        prototype_rate: float = PROTOTYPE_RATE, anneal: float = ANNEAL, **options) -> dict:
    """
    Build and train one classifier, then print how it did.

    Returns
    -------
    dict(net, plus the train_classifier results)
    """
    net = build_classifier(name, x.shape[1], int(labels.max()) + 1, hidden_dim, energy_weight, prototype_rate, **options)
    result = train_classifier(net, x, labels, epochs, batch_size, learning_rate, anneal)
    print(
        f"  {name:<15s} accuracy {result['before']:.3f} -> {result['after']:.3f}  "
        f"final loss {result['losses'][-1]:.3f}  prototypes {result['counts'][-1]}  "
        + (f"mean prototype shift {result['moved']:.3f}" if result["moved"] is not None else "map restructured")
    )
    return dict(net=net, **result)


def draw_layouts(title: str, x: np.ndarray, labels: np.ndarray, results: dict) -> Figure:
    """Each unsupervised layer's prototypes over the data, joined into a mesh where the layer has a lattice."""
    return plot_prototype_layouts(title, x, labels, {
        name: (result["layer"].weights,
               (result["layer"].height, result["layer"].width) if hasattr(result["layer"], "height") else None)
        for name, result in results.items()
    })


def plot_training(results: dict) -> Figure:
    """Quantization error, prototype count and how decided the assignments are, per epoch."""
    figure, axes = plt.subplots(1, 3, figsize=(12, 4.8))
    panels = (("error", "Quantization error"), ("num_prototypes", "Prototypes"), ("certainty", "Mean largest assignment"))
    for axis, (key, title) in zip(axes, panels):
        for name, result in results.items():
            axis.plot([snapshot[key] for snapshot in result["history"]], label=name)
        axis.set(title=title, xlabel="epoch")
    shared_legend(figure)
    return figure


def plot_classifier_training(results: dict) -> Figure:
    figure, (losses, counts) = plt.subplots(1, 2, figsize=(12, 4.8))
    for name, result in results.items():
        losses.plot(result["losses"], label=name)
        counts.plot(result["counts"], label=name)
    losses.set(title="Classifier loss", xlabel="epoch")
    counts.set(title="Prototypes", xlabel="epoch")
    shared_legend(figure)
    return figure


def prototype_classes(net: Network, x: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """(prototypes, classes) share of each class's rows whose nearest prototype it is."""
    net.eval()
    layer = net.node("clusters").layer
    nearest = layer.distances(net.node("encoder").layer.forward(x)).argmin(axis=-1)
    table = np.zeros((layer.num_prototypes, labels.max() + 1))
    np.add.at(table, (nearest, labels), 1.0)
    return table / table.sum(axis=0, keepdims=True)


def plot_prototype_classes(results: dict, x: np.ndarray, labels: np.ndarray) -> Figure:
    """One panel per classifier: the used prototypes, sorted by the class they carry."""
    figure, axes = panel_grid(len(results), columns=3, height=5)
    for axis, (name, result) in zip(axes, results.items()):
        table = prototype_classes(result["net"], x, labels)
        used = table[table.sum(axis=1) > 0]
        image = axis.imshow(used[np.argsort(used.argmax(axis=1), kind="stable")], cmap="Greens", vmin=0, vmax=1, aspect="auto")
        axis.set(title=f"{name}\n{len(used)} of {len(table)} used", xlabel="class")
        axis.set_xticks(range(table.shape[1]))
        axis.set_yticks([])
    axes[0].set_ylabel("prototype")
    colour_scale(figure, image, axes, "share of the class")
    return figure


def main():
    seed_layers(0)
    x, labels = make_data(UNSUPERVISED_FEATURES)
    print(f"unsupervised: {len(x)} samples, {UNSUPERVISED_FEATURES} features, {NUM_CLUSTERS} true clusters")
    alone = {name: cluster_unsupervised(name, x, labels) for name in LAYER_NAMES}
    figures = {"layouts": draw_layouts("Unsupervised", x, labels, alone), "training": plot_training(alone)}

    x, labels = make_data(SUPERVISED_FEATURES)
    print(f"\nsupervised: encoder -> clustering layer -> classifier, {SUPERVISED_FEATURES} features")
    trained = {name: classify_supervised(name, x, labels) for name in LAYER_NAMES}
    figures["classifier"] = plot_classifier_training(trained)
    figures["prototypes"] = plot_prototype_classes(trained, x, labels)
    show_figures("clustering_layers", figures)


if __name__ == "__main__":
    main()
