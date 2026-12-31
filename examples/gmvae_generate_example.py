"""
Gaussian mixture variational autoencoder (GMVAEBlock): a generator that also sorts its data.

The layer learns, without labels, a latent space made of several Gaussian components and a decoder back to the data.
The data are the generators' pinwheel, five curled arms, so a good model gives each arm its own component and can be
asked for more points from any one of them.

Figures
    clusters : the component each point is assigned, against the true arms
    latent : the components as densities, with the encoded data on top
    generate : draws from the whole mixture, then from one component at a time, over the data
    walk : straight lines between component centres in latent space and what they decode to
    training : the terms of the objective

Run: python gmvae_generate_example.py
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from example_utilities import seed_layers, show_figures, smooth
from polyergalio.generators import RandomDatasetGenerator
from polyergalio.models.layers import GMVAEBlock
from polyergalio.models.optimizers import Adam
from polyergalio.visuals.figure_utils import panel_grid, scatter_groups, shared_legend

SEED = 0
ARMS = 5
LATENT = 2
STYLE = 2
COMPONENTS = 5
NUM_TRAIN = 5000
NUM_HELD_OUT = 1000
STEPS = 4000
BATCH_SIZE = 128
LEARNING_RATE = 1e-3
OBSERVATION_VARIANCE = 0.02
INFORMATION_CONSTRAINT = 1.0
READOUT_EVERY = 500
TERMS = ("conditional_prior", "w_prior", "z_prior")
COLORS = plt.get_cmap("tab10")


def draw_arms(data: RandomDatasetGenerator, count: int, arms: int = ARMS) -> tuple[np.ndarray, np.ndarray]:
    """Pinwheel points and the arm of each."""
    x, labels, _ = data.generate("clustering", cluster_layout="pinwheel", num_clusters=arms, num_samples=count, verbose=False)
    return x, labels


def build_layer(num_features: int = 2, components: int = COMPONENTS, constraint: float = INFORMATION_CONSTRAINT) -> GMVAEBlock:
    return GMVAEBlock(num_features, LATENT, STYLE, components, information_constraint=constraint)


def train(layer: GMVAEBlock, x: np.ndarray, steps: int = STEPS) -> dict[str, list]:
    """
    Reconstruction under a Gaussian of variance OBSERVATION_VARIANCE plus the layer's own KL terms.

    Returns
    -------
    each term of the objective at every step
    """
    optimizer = Adam(LEARNING_RATE)
    order = np.random.default_rng(SEED)
    history = {name: [] for name in ("reconstruction", *TERMS)}
    layer.train()
    for step in range(steps):
        batch = x[order.integers(0, len(x), BATCH_SIZE)]
        layer.zero_gradients()
        error = layer(batch) - batch
        layer.backward(error / (len(batch) * OBSERVATION_VARIANCE))
        optimizer.step(layer)
        history["reconstruction"].append(0.5 * (error ** 2).sum(axis=1).mean() / OBSERVATION_VARIANCE)
        for name in TERMS:
            history[name].append(getattr(layer, name))
        if step % READOUT_EVERY == 0 or step == steps - 1:
            print(f"step {step:5d}  " + "  ".join(f"{name} {values[-1]:6.3f}" for name, values in history.items()))
    layer.eval()
    return history


def purity(components: np.ndarray, arms: np.ndarray) -> float:
    """Share of points whose component's most common arm is their own."""
    return sum(np.bincount(arms[components == k]).max() for k in np.unique(components)) / len(arms)


def plot_clusters(x: np.ndarray, arms: np.ndarray, components: np.ndarray) -> Figure:
    figure, axes = plt.subplots(1, 2, figsize=(12, 6.4), sharex=True, sharey=True)
    for axis, labels, name, title in ((axes[0], arms, "arm", "true arms, never shown to the model"),
                                      (axes[1], components, "component", f"component assigned, purity {purity(components, arms):.2f}")):
        scatter_groups(axis, x, labels, name)
        axis.set(title=title, aspect="equal")
    shared_legend(figure)
    return figure


def plot_generated(layer: GMVAEBlock, x: np.ndarray, count: int = 400) -> Figure:
    """Draws from the whole model, then from each component, over the data in gray."""
    draws = [("whole mixture", layer.generate(2 * count), "black")]
    draws += [(f"component {k}", layer.generate(count, components=k), COLORS(k)) for k in range(layer.num_components)]
    figure, axes = panel_grid(len(draws), columns=3, height=4.2, sharex=True, sharey=True)
    for axis, (title, points, color) in zip(axes, draws):
        axis.scatter(x[:, 0], x[:, 1], color="lightgray", s=5, label="data")
        axis.scatter(points[:, 0], points[:, 1], color=color, s=6, alpha=0.6, label=title)
        axis.set(title=title, aspect="equal")
    shared_legend(figure)
    return figure


def plot_walk(layer: GMVAEBlock, x: np.ndarray) -> Figure:
    """Lines from each component centre to the next in latent space, and the same lines decoded."""
    centres = layer.component_parameters(np.zeros((1, layer.w_dimension)))[0][0]
    figure, (latent_axis, data_axis) = plt.subplots(1, 2, figsize=(12, 6.4))
    encoded = layer.recognize(x)[0]
    latent_axis.scatter(encoded[:, 0], encoded[:, 1], color="lightgray", s=5, label="data")
    data_axis.scatter(x[:, 0], x[:, 1], color="lightgray", s=5, label="data")
    steps = np.linspace(0, 1, 40)[:, None]
    for k, centre in enumerate(centres):
        line = (1 - steps) * centre + steps * centres[(k + 1) % len(centres)]
        for axis, path in ((latent_axis, line), (data_axis, layer.decode(line))):
            axis.plot(path[:, 0], path[:, 1], color=COLORS(k), marker=".", markersize=5,
                      label=f"component {k} to {(k + 1) % len(centres)}")
            axis.annotate(str(k), path[0], fontsize=12, fontweight="bold")
    latent_axis.set_title("straight lines between component centres")
    data_axis.set(title="the same lines decoded", aspect="equal")
    shared_legend(figure)
    return figure


def plot_history(history: dict[str, list], constraint: float = INFORMATION_CONSTRAINT) -> Figure:
    figure, axes = panel_grid(len(history), height=3.8)
    for axis, (name, values) in zip(axes, history.items()):
        axis.plot(smooth(values, 50), color="#118ab2", label="50-step average")
        axis.set(title=name, xlabel="step")
    axes[-1].axhline(constraint, color="gray", linestyle="--", label="information_constraint")
    for axis in axes:
        axis.legend()
    figure.tight_layout()
    return figure


def main():
    seed_layers(SEED)
    data = RandomDatasetGenerator(random_seed=SEED)
    x, _ = draw_arms(data, NUM_TRAIN)
    held_out, arms = draw_arms(data, NUM_HELD_OUT)
    layer = build_layer(x.shape[1])
    history = train(layer, x)

    components = layer.cluster(held_out).argmax(axis=1)
    explained = 1 - ((layer(held_out) - held_out) ** 2).sum() / ((held_out - held_out.mean(axis=0)) ** 2).sum()
    print(f"\nheld out: variance explained by reconstruction {explained:.1%}, purity against the true arms {purity(components, arms):.2f}")
    print("points per component: " + " ".join(str(count) for count in np.bincount(components, minlength=COMPONENTS)))
    show_figures("gmvae", {
        "clusters": plot_clusters(held_out, arms, components),
        "latent": layer.plot_latent(held_out, components),
        "generate": plot_generated(layer, held_out),
        "walk": plot_walk(layer, held_out),
        "training": plot_history(history),
    })


if __name__ == "__main__":
    main()
