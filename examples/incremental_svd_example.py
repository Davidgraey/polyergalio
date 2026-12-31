"""
Incremental SVD layer example.

IncrementalSVDLayer merges batches of rows into a running SVD, so the eigenvectors of X'X / n and the orthogonalized,
standardized rows

    p, s, q = svd(x); z_std = zscore(p @ q)

are available while data streams in. The layer expects rows that are already normalized: it does not center or scale
them. Parts 1 and 2 use data normalized up front, part 3 puts a StandardizeLayer ahead of it.

1. Batch sizes: the factors match the one-shot decomposition of the full matrix whatever the batch size; the output
   differs slightly because its mean and std are moving statistics.
2. decay_rate: on data whose covariance changes halfway, decay_rate below 1 follows the recent covariance.
3. In a network: StandardizeLayer -> IncrementalSVDLayer -> linear head against StandardizeLayer -> head, with the
   SVD layer at full width and at a reduced output_dimension, which keeps the shape fixed for the connection (the
   target depends on every feature, so the narrow output costs accuracy). Then a serialize / deserialize round trip.
4. Output forms and freezing: the orthogonalized, whitened and projection outputs; eigenvector_change shrinking as
   batches arrive; freeze() so extra epochs over the same rows leave the factors and counts alone.
5. Shapes: the shape of every array a merge and a forward pass handle, for a full-width layer and a reduced one.

Figures
    convergence : how far each batch turns the eigenvectors, and their match with the one-shot decomposition
    components : which features each component mixes, and the variance it explains
    decay : what decay_rate remembers and forgets when the covariance changes
    forms : the first two columns of each output form
    shapes : the arrays of a merge and a forward pass, drawn to scale

Run: python incremental_svd_example.py
"""

from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from example_utilities import seed_layers, show_figures
from polyergalio.composite_model import Composite
from polyergalio.generators import RandomDatasetGenerator
from polyergalio.models.layers import FullyConnectedLayer, StandardizeLayer
from polyergalio.models.model_loss import MSELoss
from polyergalio.models.network import Network
from polyergalio.models.optimizers import SGD
from polyergalio.models.layers.decomposition_layer import IncrementalSVDLayer
from polyergalio.utilities import standardize_data
from polyergalio.visuals.figure_utils import panel_grid, shared_legend

NUM_SAMPLES = 3000
NUM_FEATURES = 8
REDUCED_DIMENSION = 4
BATCH_PLANS = ((100, 100), (100, 7), (7, 7), (1, 1))
DECAY_RATES = (1.0, 0.8)
DRIFT_BATCH = 100
EPOCHS = 10
BATCH_SIZE = 100
LEARNING_RATE = 0.05
CHANGE_TOLERANCE = 0.02
EXTRA_EPOCHS = 3
NOISE = 0.1
FORMS = ("orthogonalized", "whitened", "projection")
BLOCK_COLORS = {"data": "#9ecae1", "factor": "#a1d99b", "core": "#fdd0a2", "empty": "#e0e0e0", "out": "#bcbddc"}
BLOCK_MEANINGS = {"data": "incoming data", "factor": "held factor", "core": "residual core", "empty": "zeros", "out": "output"}


def one_shot(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns
    -------
    eigenvalues and eigenvectors of x'x / n, largest first, and zscore(p @ q) from the full SVD
    """
    values, vectors = np.linalg.eigh(x.T @ x / len(x))
    p, _, q = np.linalg.svd(x, full_matrices=False)
    return values[::-1], vectors[:, ::-1], standardize_data(p @ q)


def stream(layer: IncrementalSVDLayer, x: np.ndarray, first: int, size: int) -> IncrementalSVDLayer:
    """Feed x through the layer in training mode: one batch of `first` rows, then batches of `size`."""
    layer.forward(x[:first])
    for start in range(first, len(x), size):
        layer.forward(x[start:start + size])
    return layer


def compare_batch_sizes(x: np.ndarray) -> None:
    values, vectors, z_std = one_shot(x)
    print("batch sizes against the one-shot decomposition")
    print(f"{'first':>6} {'batch':>6} {'eigenvalue err':>15} {'min |cos|':>10} {'output diff':>12}")
    for first, size in BATCH_PLANS:
        layer = stream(IncrementalSVDLayer(NUM_FEATURES), x, first, size).eval()
        eigenvalue_error = np.max(np.abs(layer.eigenvalues / values - 1))
        alignment = np.min(np.abs(np.sum(layer.eigenvectors * vectors, axis=0)))
        output_diff = np.mean(np.abs(layer.forward(x) - z_std))
        print(f"{first:>6} {size:>6} {eigenvalue_error:>15.1e} {alignment:>10.6f} {output_diff:>12.4f}")
    print(f"explained variance ratio: {np.round(layer.explained_variance_ratio, 3)}\n")


def compare_decay(x: np.ndarray, half: np.ndarray) -> None:
    """Streams rows whose covariance changes where `half` turns from 0 to 1."""
    recent = x[half == 1]
    recent_top = np.linalg.eigh(recent.T @ recent)[1][:, -1]
    print("covariance changes halfway; |cos| of the top eigenvector with the recent half's")
    for rate in DECAY_RATES:
        layer = stream(IncrementalSVDLayer(NUM_FEATURES, decay_rate=rate), x, DRIFT_BATCH, DRIFT_BATCH)
        alignment = abs(layer.eigenvectors[:, 0] @ recent_top)
        print(f"  decay_rate {rate}: {alignment:.4f}, effective rows {layer.num_seen_samples:.0f} of {len(x)}")
    print()


def build_network(output_dimension: Optional[int]) -> Network:
    """StandardizeLayer, then an IncrementalSVDLayer of that output width unless None, then a linear head."""
    net = Network(name="standardized" if output_dimension is None else f"svd_{output_dimension}", input_shape=(NUM_FEATURES,))
    node = net.connect(StandardizeLayer(NUM_FEATURES), net.input, name="normalize")
    width = NUM_FEATURES
    if output_dimension is not None:
        form = "orthogonalized" if output_dimension == NUM_FEATURES else "whitened"
        layer = IncrementalSVDLayer(NUM_FEATURES, output_dimension=output_dimension, output_form=form)
        node = net.connect(layer, node, name="svd")
        width = output_dimension
    net.output = net.connect(
        FullyConnectedLayer(width, 1, activation_type="linear", is_output=True), node, name="head"
    )
    return net


def train_head(net: Network, x: np.ndarray, y: np.ndarray, seed: int = 0) -> list[float]:
    """SGD on mean squared error; returns the full-data error after each epoch."""
    loss_fn = MSELoss()
    optimizer = SGD(LEARNING_RATE)
    rng = np.random.default_rng(seed)
    errors = []
    for _ in range(EPOCHS):
        net.train()
        for batch in np.array_split(rng.permutation(len(x)), len(x) // BATCH_SIZE):
            net.zero_gradients()
            loss_fn(net.forward(x[batch]), y[batch])
            net.backward(loss_fn.backward())
            optimizer.step(net)
        net.eval()
        errors.append(float(MSELoss()(net.forward(x), y)))
    return errors


def compare_networks(x: np.ndarray, rng: np.random.Generator) -> None:
    y = standardize_data(x) @ rng.normal(size=(NUM_FEATURES, 1)) + NOISE * rng.normal(size=(len(x), 1))
    print(f"linear head, SGD at {LEARNING_RATE}: full-data mean squared error by epoch")
    nets = {}
    for output_dimension in (None, NUM_FEATURES, REDUCED_DIMENSION):
        net = build_network(output_dimension)
        errors = train_head(net, x, y)
        nets[output_dimension] = net
        shape = "" if output_dimension is None else f"  output shape {net.node('svd').layer.shapes['output'][0]}"
        print(f"  {net.name:>12}: {errors[0]:.3f} -> {errors[-1]:.3f}{shape}")

    net = nets[NUM_FEATURES]
    restored = Composite.deserialize(net.serialize()).eval()
    print(f"restored network output matches: {np.allclose(restored.forward(x), net.forward(x))}")


def compare_forms(x: np.ndarray) -> None:
    values = one_shot(x)[0]
    print("output forms, unstandardized: variance of each output column")
    for form in FORMS:
        layer = stream(IncrementalSVDLayer(NUM_FEATURES, output_form=form, standardize=False), x, 100, 100).eval()
        print(f"  {form:>14}: {np.round(layer.forward(x).var(axis=0), 3)}")
    print(f"  eigenvalues:    {np.round(values, 3)}\n")


def freeze_when_settled(x: np.ndarray) -> None:
    layer = IncrementalSVDLayer(NUM_FEATURES).train()
    print("eigenvector_change (radians) after each batch of 100 rows")
    for index, start in enumerate(range(0, len(x), BATCH_SIZE)):
        layer.forward(x[start:start + BATCH_SIZE])
        if index in (0, 1, 2, 4, 9, 19) or layer.eigenvector_change < CHANGE_TOLERANCE:
            print(f"  batch {index + 1:>2}: {layer.eigenvector_change:.4f}")
        if layer.eigenvector_change < CHANGE_TOLERANCE:
            break
    layer.freeze()
    seen, values = layer.num_seen_samples, layer.singular_values.copy()
    for _ in range(EXTRA_EPOCHS):
        for start in range(0, len(x), BATCH_SIZE):
            layer.forward(x[start:start + BATCH_SIZE])
    print(f"frozen after {seen:.0f} rows; {EXTRA_EPOCHS} more epochs in training mode")
    print(f"  rows counted unchanged: {layer.num_seen_samples == seen}")
    print(f"  singular values unchanged: {np.array_equal(layer.singular_values, values)}\n")


def layer_shapes(layer: IncrementalSVDLayer, batch_rows: int) -> list[tuple[str, tuple, str]]:
    """
    Shapes of the arrays a merge and a forward pass handle, from the layer's current factors.

    Returns
    -------
    (name, shape, meaning) for the batch, factors, merge core, transform, output and statistics
    """
    features, rank = layer.input_dimension, layer.singular_values.size
    return [
        ("batch x", (batch_rows, features), "rows in"),
        ("eigenvectors V", tuple(layer.eigenvectors.shape), "right singular vectors held"),
        ("singular values S", tuple(layer.singular_values.shape), "one per component held"),
        ("merge core", (rank + min(features, batch_rows), rank + batch_rows), "diag(S), V'x over 0, R: SVD'd to merge a batch"),
        ("transform", (features, layer.output_dimension), "map from rows to the output form"),
        ("output z", (batch_rows, layer.output_dimension), "transformed rows, standardized"),
        ("means, stds", tuple(layer.x_means.shape), "moving statistics of each output column"),
    ]


def print_shapes(layer: IncrementalSVDLayer, batch_rows: int) -> None:
    print(f"{layer}")
    for name, shape, meaning in layer_shapes(layer, batch_rows):
        print(f"  {name:>18} {str(shape):>12}  {meaning}")


def show_shapes(x: np.ndarray) -> None:
    print("shapes after streaming 100-row batches")
    full = stream(IncrementalSVDLayer(NUM_FEATURES), x, BATCH_SIZE, BATCH_SIZE)
    print_shapes(full, BATCH_SIZE)
    reduced = stream(
        IncrementalSVDLayer(NUM_FEATURES, num_components=REDUCED_DIMENSION, output_dimension=REDUCED_DIMENSION, output_form="whitened"),
        x, BATCH_SIZE, BATCH_SIZE,
    )
    print_shapes(reduced, BATCH_SIZE)
    print()


def block(ax, x: float, y: float, rows: int, cols: int, text: str, kind: str) -> tuple[float, float]:
    """A rectangle with its top left corner at (x, y), sides scaled by the square root of the dimensions."""
    width, height = np.sqrt(max(cols, 3)), np.sqrt(max(rows, 3))
    ax.add_patch(plt.Rectangle((x, y - height), width, height, facecolor=BLOCK_COLORS[kind], edgecolor="black", linewidth=0.8))
    ax.text(x + width / 2, y - height / 2, f"{text}\n{rows} x {cols}", ha="center", va="center")
    return width, height


def frame_axes(ax, title: str, width: float, height: float) -> None:
    ax.set_xlim(-1, width + 1)
    ax.set_ylim(-height - 1, 1.5)
    ax.set_aspect("equal")
    ax.set_title(title)
    ax.axis("off")


def plot_shapes(layer: IncrementalSVDLayer, batch_rows: int) -> Figure:
    """Block diagrams, sides scaled by the square root of each dimension: the merge core, the forward pass, the factors held."""
    features, outputs = layer.input_dimension, layer.output_dimension
    rank = layer.singular_values.size
    width = min(features, batch_rows)
    fig, axes = panel_grid(3, height=4)

    left, top = block(axes[0], 0, 0, rank, rank, "diag(decay S)", "factor")
    right = block(axes[0], left, 0, rank, batch_rows, "V'x", "data")[0]
    bottom = block(axes[0], 0, -top, width, rank, "0", "empty")[1]
    block(axes[0], left, -top, width, batch_rows, "R (QR of residual)", "core")
    frame_axes(axes[0], "Merge core: SVD of this matrix folds in a batch", left + right, top + bottom)

    x_width, x_height = block(axes[1], 0, 0, batch_rows, features, "x", "data")
    axes[1].text(x_width + 0.6, -x_height / 2, "@", fontsize=16, ha="center", va="center")
    t_width, t_height = block(axes[1], x_width + 1.2, 0, features, outputs, "transform", "factor")
    axes[1].text(x_width + t_width + 1.8, -x_height / 2, "=", fontsize=16, ha="center", va="center")
    z_width = block(axes[1], x_width + t_width + 2.4, 0, batch_rows, outputs, "z", "out")[0]
    frame_axes(axes[1], "Forward pass", x_width + t_width + z_width + 2.4, max(x_height, t_height))

    v_width, v_height = block(axes[2], 0, 0, features, rank, "V", "factor")
    s_width = block(axes[2], v_width + 0.8, 0, rank, 1, "S", "factor")[0]
    m_width = block(axes[2], v_width + s_width + 1.6, 0, outputs, 1, "means", "out")[0]
    block(axes[2], v_width + s_width + m_width + 2.4, 0, outputs, 1, "stds", "out")
    frame_axes(axes[2], "Held between batches", v_width + s_width + 2 * m_width + 3.2, v_height)

    shared_legend(fig, [Patch(facecolor=color, edgecolor="black", label=BLOCK_MEANINGS[kind]) for kind, color in BLOCK_COLORS.items()])
    return fig


def stream_history(layer: IncrementalSVDLayer, x: np.ndarray, first: int, size: int, vectors: np.ndarray) -> pd.DataFrame:
    """Feed x in training mode and record, after each batch, the eigenvector change, rank and alignment with the one-shot vectors."""
    features = layer.input_dimension
    history = []
    for index, start in enumerate([0] + list(range(first, len(x), size))):
        stop = first if index == 0 else min(start + size, len(x))
        layer.forward(x[start:stop])
        held = layer.eigenvectors.shape[1]
        alignment = np.full(features, np.nan)
        alignment[:held] = np.abs(np.sum(layer.eigenvectors * vectors[:, :held], axis=0))
        history.append(
            {"batch": index + 1, "rows": stop, "change": layer.eigenvector_change, "rank": held, **{f"cos{i}": a for i, a in enumerate(alignment)}}
        )
    return pd.DataFrame(history)


def plot_convergence(history: pd.DataFrame, held: int) -> Figure:
    """Per batch: how far the held eigenvectors turned, and how closely each matches the one-shot decomposition's."""
    figure, (change, alignment) = plt.subplots(1, 2, figsize=(12, 5))
    change.semilogy(history["rows"], history["change"].clip(lower=1e-6), marker=".", label="turn at each batch")
    change.legend()
    change.set(xlabel="rows fed", ylabel="radians", title="Turn of the eigenvectors at each batch")
    for component in range(min(held, 6)):
        alignment.plot(history["rows"], history[f"cos{component}"], label=f"component {component}")
    alignment.set(xlabel="rows fed", ylabel="|cos|", ylim=(0, 1.03), title="Match with the one-shot eigenvectors")
    alignment.legend()
    figure.tight_layout()
    return figure


def plot_components(layer: IncrementalSVDLayer) -> Figure:
    """What each component is made of: its loading on every feature, with the variance it explains."""
    held = layer.singular_values.size
    explained = layer.explained_variance_ratio
    figure, (loadings, variance) = plt.subplots(1, 2, figsize=(12, 5), gridspec_kw={"width_ratios": [1.5, 1]})
    limit = np.abs(layer.eigenvectors).max()
    image = loadings.imshow(layer.eigenvectors.T, cmap="PRGn", vmin=-limit, vmax=limit, aspect="auto")
    loadings.set_xticks(range(layer.input_dimension), [f"F{i}" for i in range(layer.input_dimension)])
    loadings.set_yticks(range(held), [f"component {i}" for i in range(held)])
    loadings.set_title("Which features each component mixes")
    figure.colorbar(image, ax=loadings, label="loading")
    variance.bar(range(held), explained, color="#118ab2", label="this component")
    variance.plot(range(held), np.cumsum(explained), "k.-", label="running total")
    variance.set(xlabel="component", ylabel="share of variance", ylim=(0, 1.05), title="Variance each component explains")
    variance.legend()
    figure.tight_layout()
    return figure


def plot_decay(x: np.ndarray, half: np.ndarray, rates: tuple = DECAY_RATES, batch: int = DRIFT_BATCH) -> Figure:
    """|cos| of the held top eigenvector with each half's own, while the covariance changes halfway."""
    tops = [np.linalg.eigh(x[half == side].T @ x[half == side])[1][:, -1] for side in (0, 1)]
    figure, axes = panel_grid(len(rates), sharey=True)
    for axis, rate in zip(axes, rates):
        layer, rows, match = IncrementalSVDLayer(x.shape[1], decay_rate=rate).train(), [], []
        for start in range(0, len(x), batch):
            layer.forward(x[start:start + batch])
            rows.append(min(start + batch, len(x)))
            match.append([abs(layer.eigenvectors[:, 0] @ top) for top in tops])
        for side, label in enumerate(("first half", "second half")):
            axis.plot(rows, np.array(match)[:, side], label=f"match with the {label}")
        axis.axvline(np.sum(half == 0), color="gray", linestyle="--", label="the covariance changes")
        axis.set(title=f"decay_rate {rate:g}", xlabel="rows fed", ylim=(0, 1.03))
    axes[0].set_ylabel("|cos| of the top eigenvector")
    shared_legend(figure)
    return figure


def plot_forms(x: np.ndarray) -> Figure:
    """The first two output columns of each form, without the final standardization."""
    figure, axes = panel_grid(len(FORMS), columns=3, height=4.8)
    for axis, form in zip(axes, FORMS):
        layer = stream(IncrementalSVDLayer(x.shape[1], output_form=form, standardize=False), x, BATCH_SIZE, BATCH_SIZE).eval()
        z = layer.forward(x)
        axis.scatter(z[:, 0], z[:, 1], s=10, alpha=0.4, label="one row of data")
        axis.set(title=f"{form}\ncorrelation {np.corrcoef(z[:, 0], z[:, 1])[0, 1]:+.2f}", xlabel="output 0", ylabel="output 1")
    shared_legend(figure)
    return figure


def main():
    seed_layers(0)
    data = RandomDatasetGenerator(random_seed=0)
    settings = dict(num_samples=NUM_SAMPLES, num_features=NUM_FEATURES, verbose=False)
    x, _, _ = data.generate("factor", factor_task="correlated", **settings)
    drifting, half, _ = data.generate("factor", factor_task="drift", **settings)
    normalized = standardize_data(x)
    compare_batch_sizes(normalized)
    compare_decay(drifting, half)
    compare_networks(x, data.rng)
    compare_forms(normalized)
    freeze_when_settled(normalized)
    show_shapes(normalized)

    layer = IncrementalSVDLayer(NUM_FEATURES).train()
    history = stream_history(layer, normalized, BATCH_SIZE, BATCH_SIZE, one_shot(normalized)[1])
    show_figures("incremental_svd", {
        "convergence": plot_convergence(history, NUM_FEATURES),
        "components": plot_components(layer),
        "decay": plot_decay(drifting, half),
        "forms": plot_forms(normalized),
        "shapes": plot_shapes(layer, BATCH_SIZE),
    })


if __name__ == "__main__":
    main()
