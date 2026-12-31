"""
What stops a Spectre layer from looking exactly one step back: convergence over seeds, and the filter it finds.

The task is the generators' "shift": noise in, the same noise one position later out. The exact answer is a filter with
weight 1 at lag 1, which a gate over frequencies can express. But the FFT wraps around, so that filter also hands the
last token to position 0, whose answer is 0. The bare layer finds the filter and then has to compromise; persistent
memory tokens put a gap between the two ends, and its error keeps falling.

Figures
    convergence : held-out error of every seed as training runs, bare, with memory, and with wavelet refinement as well
    filter_plain, filter_memory : the learned gate by frequency and by lag, beside the exact answer

Run: python spectre_layer_convergence.py
"""
import numpy as np
from matplotlib.figure import Figure

from example_utilities import seed_layers, show_figures
from polyergalio.generators import RandomDatasetGenerator
from polyergalio.models.layers.attention.spectre_layers import SpectreAttention
from polyergalio.models.optimizers import Adam
from polyergalio.visuals.explanation_visuals import plot_spectral_gate
from polyergalio.visuals.figure_utils import panel_grid, shared_legend

SEQUENCE_LENGTH = 16
FEATURES = 16
HEADS = 2
MEMORY_TOKENS = 4
STEPS = 600
READOUT_EVERY = 20
BATCH_SIZE = 32
LEARNING_RATE = 1e-2
SEEDS = 8
SOLVED_THRESHOLD = 1e-3

CONFIGURATIONS = {
    "plain": {"memory_tokens": 0, "use_wrm": False},
    "memory": {"memory_tokens": MEMORY_TOKENS, "use_wrm": False},
    "memory+wrm": {"memory_tokens": MEMORY_TOKENS, "use_wrm": True},
}


def draw_shifted(data: RandomDatasetGenerator, count: int) -> tuple[np.ndarray, np.ndarray]:
    """Noise, and the same noise delayed by one position."""
    x, y, _ = data.generate(
        "sequence", sequence_task="shift", num_samples=count, num_features=FEATURES,
        min_seq_length=SEQUENCE_LENGTH, max_seq_length=SEQUENCE_LENGTH, verbose=False,
    )
    return x, y


def train(seed: int, **settings) -> tuple[SpectreAttention, list[float]]:
    """
    Fit one layer on fresh batches.

    Returns
    -------
    the layer, and its held-out error every READOUT_EVERY steps; position 0, whose answer is 0, is left out
    """
    seed_layers(seed)
    data = RandomDatasetGenerator(random_seed=100 + seed)
    x_test, y_test = draw_shifted(data, 128)
    layer = SpectreAttention(SEQUENCE_LENGTH, FEATURES, num_heads=HEADS, **settings)
    optimizer = Adam(LEARNING_RATE)
    errors = []
    for step in range(STEPS + 1):
        if step % READOUT_EVERY == 0:
            layer.eval()
            errors.append(float(((layer.forward(x_test) - y_test)[:, 1:] ** 2).mean()))
        x, y = draw_shifted(data, BATCH_SIZE)
        layer.train()
        layer.zero_gradients()
        difference = layer.forward(x) - y
        layer.backward(2 * difference / difference.size)
        optimizer.step(layer)
    return layer, errors


def plot_convergence(curves: dict[str, list[list[float]]]) -> Figure:
    figure, axes = panel_grid(len(curves), columns=3, height=5, sharey=True)
    for axis, (name, runs) in zip(axes, curves.items()):
        for errors in runs:
            solved = errors[-1] <= SOLVED_THRESHOLD
            axis.semilogy(np.arange(len(errors)) * READOUT_EVERY, errors, color="#118ab2" if solved else "#ef476f", alpha=0.8,
                          label="seed that solves it" if solved else "seed that does not")
        axis.axhline(SOLVED_THRESHOLD, color="gray", linestyle="--", linewidth=1.2, label="solved below this")
        axis.set(title=f"{name}:\n{sum(errors[-1] <= SOLVED_THRESHOLD for errors in runs)} of {len(runs)} below the line", xlabel="step")
    axes[0].set_ylabel("held-out mean squared error")
    shared_legend(figure)
    return figure


def draw_filter(layer: SpectreAttention, title: str) -> Figure:
    """The layer's gate on fresh sequences, beside the filter that solves the task."""
    x, _ = draw_shifted(RandomDatasetGenerator(random_seed=0), 64)
    layer.train()
    layer.forward(x)
    lags = np.arange(layer.fft_length) - layer.fft_length // 2
    return plot_spectral_gate(layer.gate, layer.fft_length, title, ideal=(lags == 1).astype(float))


def main():
    print(f"{SEEDS} seeds, {STEPS} steps, Adam {LEARNING_RATE}")
    print(f"{'configuration':14s} {'median':>9s} {'worst':>9s} {'solved':>7s}")
    layers, curves = {}, {}
    for name, settings in CONFIGURATIONS.items():
        layers[name], curves[name] = zip(*(train(seed, **settings) for seed in range(SEEDS)))
        final = np.array([errors[-1] for errors in curves[name]])
        print(f"{name:14s} {np.median(final):9.5f} {final.max():9.4f} {np.sum(final <= SOLVED_THRESHOLD):>4d}/{SEEDS}")

    show_figures("spectre_convergence", {
        "convergence": plot_convergence(curves),
        "filter_plain": draw_filter(layers["plain"][0], "bare layer"),
        "filter_memory": draw_filter(layers["memory"][0], f"with {MEMORY_TOKENS} memory tokens"),
    })


if __name__ == "__main__":
    main()
