from typing import Optional

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from numpy.typing import NDArray

from polyergalio.distances import pairwise_euclidian_distance
from polyergalio.visuals.animation_utils import save_and_show, thin_history
from polyergalio.visuals.figure_utils import panel_grid, shared_legend

COLORS = plt.get_cmap("tab20", 20)
OUTLIER_COLOR = "#9aa5b1"


def plot_clusters(
    x_data: NDArray, labels: NDArray, centroids: Optional[NDArray] = None
) -> None:
    """
    plot the clusters
    Parameters
    ----------
    x_data : - the data points to plot
    centroids : our extracted centroids from the centnn process
    labels : labels for each point in x_data- giving it's cluster membership as an integer

    Returns
    -------
    None
    """
    # ax = plt.figure(figsize=(8, 6)).add_subplot(projection='3d')
    ax = plt.figure(figsize=(8, 6)).add_subplot()
    plt.title("Centroid Neural Network Clustering")

    unique_labels = np.unique(labels)
    color_for = {label: idx for idx, label in enumerate(unique_labels)}

    for label in unique_labels:
        cluster_points = x_data[labels == label]
        name = "Outliers" if label < 0 else f"Cluster {label + 1}"
        ax.scatter(
            x=cluster_points[:, 0],
            y=cluster_points[:, 1],
            color=COLORS(color_for[label]),
            label=name,
            alpha=0.8,
        )
    if centroids is None:
        pass
    else:
        for label in unique_labels:
            if label < 0 or label >= len(centroids):
                continue
            ax.scatter(
                x=centroids[label, 0],
                y=centroids[label, 1],
                color=COLORS(color_for[label]),
                marker="X",
                edgecolor="black",
                linewidth=2,
                s=200,
                alpha=0.66,
            )

    plt.xlabel("X1")
    plt.ylabel("X2")
    plt.legend()
    plt.show()


def cluster_name(label: int) -> str:
    """Legend entry of a cluster label; negative labels are outliers."""
    return "Outliers" if label < 0 else f"Cluster {label + 1}"


def cluster_color(label: int) -> object:
    """One colour per cluster label in every panel, gray for outliers."""
    return OUTLIER_COLOR if label < 0 else COLORS(label % COLORS.N)


def plot_final_predictions(
    scenario_name: str, x_data: NDArray, predictions: dict
) -> Figure:
    """
    One grid figure, one subplot per mechanism, colored by its own final prediction.

    Parameters
    ----------
    scenario_name : title label
    x_data : the data points that were clustered
    predictions : mechanism name -> its predicted cluster labels for x_data
    """
    fig, axes = panel_grid(len(predictions), height=5)
    fig.suptitle(f"{scenario_name}: final predicted clusters")
    for ax, (name, prediction) in zip(axes, predictions.items()):
        for label in np.unique(prediction):
            points = x_data[prediction == label]
            ax.scatter(
                points[:, 0],
                points[:, 1],
                color=cluster_color(label),
                s=14,
                alpha=0.7,
                label=cluster_name(label),
            )
        ax.set_title(f"{name} ({len(np.unique(prediction[prediction >= 0]))} clusters)")
        ax.set_xticks([])
        ax.set_yticks([])
    shared_legend(fig)
    return fig


def plot_prototype_layouts(
    scenario_name: str, x_data: NDArray, truth: NDArray, layouts: dict
) -> Figure:
    """
    One subplot per layer: the data colored by its true cluster, with the
    layer's prototypes on top, joined into a mesh where the layer has a lattice.

    Parameters
    ----------
    scenario_name : title label
    x_data : the data points the layers were trained on
    truth : true cluster label per point
    layouts : layer name -> (prototype weights, (rows, cols) lattice shape or None)
    """
    fig, axes = panel_grid(len(layouts), height=5)
    fig.suptitle(f"{scenario_name}: prototype layout")
    for ax, (name, (weights, shape)) in zip(axes, layouts.items()):
        for label in np.unique(truth):
            points = x_data[truth == label]
            ax.scatter(points[:, 0], points[:, 1], color=cluster_color(label), s=12, alpha=0.4, label=cluster_name(label))
        if shape is None:
            ax.scatter(weights[:, 0], weights[:, 1], color="crimson", marker="X", edgecolor="black", s=80, label="Prototypes")
        else:
            _draw_grid_mesh(ax, weights, shape)
        ax.set_title(f"{name} ({len(weights)} prototypes)")
        ax.set_xticks([])
        ax.set_yticks([])
    shared_legend(fig)
    return fig


def _draw_grid_mesh(ax, weights: NDArray, shape: tuple) -> None:
    """The row/column mesh a PLSOM-family grid draws, on shared axes."""
    rows, cols = shape
    ws = weights.reshape(rows, cols, -1)
    for row in range(rows):
        ax.plot(
            ws[row, :, 0],
            ws[row, :, 1],
            "o-",
            color="crimson",
            markersize=5,
            linewidth=1,
            label="Prototype lattice",
        )
    for col in range(cols):
        ax.plot(
            ws[:, col, 0],
            ws[:, col, 1],
            "o-",
            color="crimson",
            markersize=5,
            linewidth=1,
            label="Prototype lattice",
        )


def build_edges(weights: NDArray, shape: Optional[tuple] = None) -> NDArray:
    """
    Neuron pairs a SOM is drawn along.

    Parameters
    ----------
    weights : (n_neurons, input_dim) prototypes
    shape : (rows, cols) of a rectangular lattice, or None for a map without one

    Returns
    -------
    (n_edges, 2) neuron indices: lattice neighbors, or each neuron with its nearest neighbor when shape is None
    """
    count = len(weights)
    if shape is None:
        gaps = pairwise_euclidian_distance(weights, weights)
        np.fill_diagonal(gaps, np.inf)
        return np.stack([np.arange(count), np.argmin(gaps, axis=1)], axis=1)

    rows, cols = shape
    if rows * cols != count:
        raise ValueError(f"shape {tuple(shape)} does not hold {count} neurons")
    index = np.arange(count).reshape(rows, cols)
    across = np.stack([index[:, :-1].ravel(), index[:, 1:].ravel()], axis=1)
    down = np.stack([index[:-1, :].ravel(), index[1:, :].ravel()], axis=1)
    return np.concatenate([across, down])


def draw_som(
    ax,
    weights: NDArray,
    shape: Optional[tuple] = None,
    samples: Optional[NDArray] = None,
    labels: Optional[NDArray] = None,
    node_values: Optional[NDArray] = None,
    node_label: str = "node value",
    highlight_idx: Optional[int] = None,
    dims: tuple = (0, 1),
    title: Optional[str] = None,
) -> None:
    """
    Draw a SOM in data space on existing axes: 2D for two dims, 3D for three dims on a 3d axes.

    Parameters
    ----------
    ax : axes to draw on
    weights : (n_neurons, input_dim) prototypes
    shape : (rows, cols) of the lattice; None joins each neuron to its nearest neighbor instead
    samples : optional (N, input_dim) data drawn behind the map, in the same space as weights
    labels : optional (N,) labels that color the samples
    node_values : optional (n_neurons,) values, such as hit_map, that color the prototypes
    node_label : colorbar label for node_values
    highlight_idx : neuron to mark
    dims : the data dimensions to draw
    title : defaults to the lattice size
    """
    if len(dims) not in (2, 3):
        raise ValueError("dims must name two or three data dimensions")
    three_d = len(dims) == 3
    if three_d and not hasattr(ax, "zaxis"):
        raise ValueError("three dims need a 3d axes")

    dims = list(dims)
    nodes = np.asarray(weights)[:, dims]

    if samples is not None:
        points = np.asarray(samples)[:, dims]
        if labels is None:
            ax.scatter(*points.T, color="gray", s=6, alpha=0.3)
        else:
            for color_idx, label in enumerate(np.unique(labels)):
                ax.scatter(*points[labels == label].T, color=COLORS(color_idx), s=6, alpha=0.4)

    segments = nodes[build_edges(weights, shape)]
    collection = Line3DCollection if three_d else LineCollection
    ax.add_collection(collection(segments, colors="tab:blue", linewidths=1, alpha=0.6))

    if node_values is None:
        ax.scatter(*nodes.T, color="crimson", s=30, edgecolor="black", linewidth=0.5)
    else:
        mappable = ax.scatter(*nodes.T, c=node_values, cmap="viridis", s=40, edgecolor="black", linewidth=0.5)
        ax.figure.colorbar(mappable, ax=ax, label=node_label, shrink=0.7, pad=0.12)

    if highlight_idx is not None:
        ax.scatter(*nodes[highlight_idx : highlight_idx + 1].T, s=200, color="red", alpha=0.7)

    ax.set_xlabel(f"x{dims[0]}")
    ax.set_ylabel(f"x{dims[1]}")
    if three_d:
        ax.set_zlabel(f"x{dims[2]}")
    ax.set_title(title or (f"SOM {shape[0]}x{shape[1]}" if shape is not None else f"SOM, {len(weights)} neurons"))
    ax.autoscale_view()


def plot_som_2d(
    weights: NDArray,
    shape: Optional[tuple] = None,
    samples: Optional[NDArray] = None,
    labels: Optional[NDArray] = None,
    node_values: Optional[NDArray] = None,
    node_label: str = "node value",
    highlight_idx: Optional[int] = None,
    dims: tuple = (0, 1),
    title: Optional[str] = None,
    ax=None,
):
    """
    Plot a SOM in data space over two dimensions; see draw_som for the arguments.

    Parameters
    ----------
    ax : axes to draw on; when None a new figure is made and shown

    Returns
    -------
    the axes
    """
    show = ax is None
    if show:
        ax = plt.figure(figsize=(10, 8)).add_subplot()
    draw_som(ax, weights, shape, samples, labels, node_values, node_label, highlight_idx, dims, title)
    if show:
        plt.show()
    return ax


def plot_som_3d(
    weights: NDArray,
    shape: Optional[tuple] = None,
    samples: Optional[NDArray] = None,
    labels: Optional[NDArray] = None,
    node_values: Optional[NDArray] = None,
    node_label: str = "node value",
    highlight_idx: Optional[int] = None,
    dims: tuple = (0, 1, 2),
    title: Optional[str] = None,
    ax=None,
):
    """
    Plot a SOM in data space over three dimensions; see draw_som for the arguments.

    Parameters
    ----------
    ax : a 3d axes to draw on; when None a new figure is made and shown

    Returns
    -------
    the axes
    """
    show = ax is None
    if show:
        ax = plt.figure(figsize=(10, 8)).add_subplot(projection="3d")
    draw_som(ax, weights, shape, samples, labels, node_values, node_label, highlight_idx, dims, title)
    if show:
        plt.show()
    return ax


def plot_hit_map(hit_map: NDArray, shape: Optional[tuple] = None, title: str = "SOM hit map") -> None:
    """
    Hits per neuron: a heat map over the lattice, or a bar chart when there is none.

    Parameters
    ----------
    hit_map : (n_neurons,) hit counts
    shape : (rows, cols) of the lattice, or None
    """
    if shape is None:
        plt.figure(figsize=(10, 5))
        plt.bar(range(len(hit_map)), hit_map)
        plt.xlabel("neuron")
        plt.ylabel("decayed hit count")
    else:
        plt.figure(figsize=(10, 10))
        plt.imshow(np.asarray(hit_map).reshape(shape), cmap="hot", interpolation="nearest")
    plt.title(title)
    plt.show()


def plot_neighborhood(neighborhood: NDArray, shape: tuple) -> None:
    """
    The sphere of influence around a best matching unit.

    Parameters
    ----------
    neighborhood : (n_neurons,) neighborhood weights
    shape : (rows, cols) of the lattice
    """
    ns = np.asarray(neighborhood).reshape(shape)
    plt.figure(figsize=(10, 10))
    plt.title("SOM neighborhood")
    for row in range(shape[0]):
        for col in range(shape[1]):
            plt.scatter(row, col, s=ns[row, col] * 1000)
    plt.show()


def plot_latent_space(
    latent_positions: NDArray, lattice: NDArray, labels: Optional[NDArray] = None, title: str = "SOM latent space"
) -> None:
    """
    Sample latent positions over the lattice nodes.

    Parameters
    ----------
    latent_positions : (N, 2) positions as (row, column)
    lattice : (n_neurons, 2) node coordinates as (row, column)
    labels : optional (N,) values that color the samples
    """
    plt.figure(figsize=(10, 10))
    plt.title(title)
    plt.scatter(lattice[:, 1], lattice[:, 0], s=8, c="lightgray")
    plt.scatter(latent_positions[:, 1], latent_positions[:, 0], s=10, c=labels, alpha=0.6)
    plt.show()


def plot_convergence(q_error_trace: list, epsilon_trace: Optional[list] = None, title: str = "SOM convergence") -> None:
    """Quantization error per epoch, with the PLSOM epsilon alongside when given."""
    plt.figure()
    plt.plot(q_error_trace, label="q_error")
    if epsilon_trace is not None:
        plt.plot(epsilon_trace, label="epsilon")
    plt.legend()
    plt.title(title)
    plt.show()


def plot_structure_growth(epochs: list, neurons: list, title: str = "SOM growth") -> None:
    """Neuron count over training for a growing map."""
    plt.figure()
    plt.step(epochs, neurons, where="post")
    plt.xlabel("epoch")
    plt.ylabel("neurons")
    plt.title(title)
    plt.show()


def scale_colormap(col: NDArray) -> NDArray:
    absmax = np.abs(col).max()
    norm = plt.Normalize(-absmax, absmax)
    cmap = plt.get_cmap("RdYlGn")
    colors = cmap(norm(col))
    return colors


def plot_variable_importance(variable_coef, feature_names):
    length = len(variable_coef)
    n_feats = len(feature_names)
    fig = plt.figure(figsize=(12, n_feats * length // 3))
    for i in range(length):
        plt.subplot(length + 1, 1, i + 1)
        # datset = datset.sort_values(by='p_score1', ascending=False)
        plt.bar(x=variable_coef[i], y=feature_names, palette=scale_colormap(variable_coef[i]))
        plt.ylabel('Feature', fontsize=10)
        plt.xlabel('Score', fontsize=18)

    return fig


def animate_growth(
    scenario_name: str,
    histories: dict,
    interval_ms: int = 120,
    save_path: Optional[str] = None,
    show: bool = True,
    stride: int = 1,
) -> FuncAnimation:
    """
    One grid animated figure showing how each mechanism's prototypes or
    centroids evolve -- one subplot per mechanism, stepping through that
    mechanism's own training epochs / growth steps. A mechanism with fewer
    steps than the others just holds its last frame once it runs out.

    Every panel is drawn the same way -- a static, unchanging data scatter
    with that mechanism's evolving prototypes/centroids on top -- so the
    mechanisms are a fair side by side comparison of *process*, not result
    (plot_final_predictions already covers the final result).

    A snapshot is read by which keys it carries: 'centroids'+'num_centroids'
    (e.g. CentroidNeuralNetwork.growth_history()), 'weights'+'shape' (a fixed
    grid, e.g. PLSOM/GPLSOM), or plain 'weights' (a free neuron set, e.g.
    FreePLSOM). Every snapshot also carries 'background', the data scatter.

    Parameters
    ----------
    scenario_name : title label
    histories : mechanism name -> list of per-step snapshots
    save_path : if given, the animation is written there as a GIF (via
        matplotlib's built-in Pillow writer -- no external encoder needed)
        before it is shown
    show : whether to also open the interactive window. False is useful
        for a headless/batch run that only wants the file on disk
    stride : keep only every `stride`-th snapshot per mechanism (the final
        snapshot is always kept). Fewer frames means less drawing and a
        smaller, faster GIF; 1 keeps every step

    Returns
    -------
    the FuncAnimation
    """
    histories = {
        name: thin_history(history, stride) for name, history in histories.items()
    }

    fig, axes = panel_grid(len(histories), height=5)
    axes = dict(zip(histories.keys(), axes))
    fig.suptitle(f"{scenario_name}: growth over time")

    num_frames = max((len(h) for h in histories.values()), default=1)

    def update(frame):
        for name, ax in axes.items():
            history = histories[name]
            if not history:
                continue
            snap = history[min(frame, len(history) - 1)]
            ax.clear()
            ax.set_xticks([])
            ax.set_yticks([])
            ax.scatter(
                snap["background"][:, 0],
                snap["background"][:, 1],
                color="lightgray",
                s=12,
                alpha=0.5,
                label="Data",
            )

            if "centroids" in snap:
                ax.scatter(
                    snap["centroids"][:, 0],
                    snap["centroids"][:, 1],
                    color="crimson",
                    marker="X",
                    s=80,
                    edgecolor="black",
                    linewidth=0.5,
                    label="Centroids",
                )
                ax.set_title(f"{name} ({snap['num_centroids']} centroids)")
            elif "shape" in snap:
                _draw_grid_mesh(ax, snap["weights"], snap["shape"])
                ax.set_title(f"{name} {snap['shape'][0]}x{snap['shape'][1]}")
            else:
                ax.scatter(
                    snap["weights"][:, 0],
                    snap["weights"][:, 1],
                    color="crimson",
                    s=40,
                    edgecolor="black",
                    linewidth=0.5,
                    label="Neurons",
                )
                ax.set_title(f"{name} ({len(snap['weights'])} neurons)")
        return []

    update(0)
    shared_legend(fig)
    anim = FuncAnimation(
        fig, update, frames=num_frames, interval=interval_ms, repeat=True
    )
    save_and_show(anim, save_path, interval_ms, show)
    return anim


def animate_membership(
    scenario_name: str,
    x_data: NDArray,
    histories: dict,
    interval_ms: int = 120,
    save_path: Optional[str] = None,
    show: bool = True,
    stride: int = 1,
) -> FuncAnimation:
    """
    The membership counterpart to animate_growth: one grid animated figure
    showing how each mechanism's *predicted cluster assignment* for every
    point evolves over training/growth -- the per-epoch version of
    plot_final_predictions, instead of the per-epoch prototypes/centroids
    animate_growth shows.

    Each history snapshot needs a per-point cluster label already attached
    -- 'prediction' (grid-based mechanisms, computed only for the steps
    `stride` keeps) or 'labels' (e.g. CentroidNeuralNetwork.growth_history()).
    A snapshot with neither is skipped.

    Parameters
    ----------
    scenario_name : title label
    x_data : the data points that were clustered
    histories : mechanism name -> list of per-step snapshots
    save_path : if given, the animation is written there as a GIF (via
        matplotlib's built-in Pillow writer -- no external encoder needed)
        before it is shown
    show : whether to also open the interactive window
    stride : keep only every `stride`-th snapshot per mechanism (the final
        snapshot is always kept). Should match the stride used to produce
        the 'prediction' entries, otherwise some kept frames have none

    Returns
    -------
    the FuncAnimation
    """
    histories = {
        name: thin_history(history, stride) for name, history in histories.items()
    }

    fig, axes = panel_grid(len(histories), height=5)
    axes = dict(zip(histories.keys(), axes))
    fig.suptitle(f"{scenario_name}: predicted membership over time")

    num_frames = max((len(h) for h in histories.values()), default=1)

    def update(frame):
        for name, ax in axes.items():
            history = histories[name]
            if not history:
                continue
            snap = history[min(frame, len(history) - 1)]
            labels = snap.get("prediction", snap.get("labels"))
            ax.clear()
            ax.set_xticks([])
            ax.set_yticks([])
            if labels is None:
                ax.set_title(f"{name} (no membership yet)")
                continue
            for label in np.unique(labels):
                points = x_data[labels == label]
                ax.scatter(points[:, 0], points[:, 1], color=cluster_color(label), s=14, alpha=0.7)
            title = (
                f"{name} ({snap['num_centroids']} centroids)"
                if "num_centroids" in snap
                else f"{name} ({len(np.unique(labels))} clusters)"
            )
            ax.set_title(title)
        return []

    found = [
        np.unique(snap.get("prediction", snap.get("labels", [])))
        for history in histories.values()
        for snap in history
    ]
    present = np.unique(np.concatenate(found)).astype(int) if found else []
    shared_legend(fig, [
        Line2D([], [], linestyle="none", marker="o", color=cluster_color(label), label=cluster_name(label))
        for label in present
    ])
    anim = FuncAnimation(
        fig, update, frames=num_frames, interval=interval_ms, repeat=True
    )
    save_and_show(anim, save_path, interval_ms, show)
    return anim
