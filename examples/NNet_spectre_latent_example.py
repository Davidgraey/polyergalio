"""
What a mixing layer learns to read: Spectre, latent Spectre and latent softmax attention on four copying tasks.

Each task has a known answer to "which input positions should this output position read?", so what a layer learned can
be laid beside what it should have learned.

    shift : the token one position earlier
    smooth : a three-token window
    mean : every token equally
    similar : tokens weighted by how similar they are, wherever they stand

SpectreAttention filters the sequence: a gate over frequencies, which is the same thing as weights over distances. A
Toeplitz band adds a few exact taps to the gate. SpectreLatentAttention builds the gate and the values from low-rank
latents. LatentAttention is softmax attention without positions, so it can weigh tokens by content and cannot tell
which one came before.

Figures
    influence_<task> : how much each output position moves when each input position does, true and learned
    cost : test error against parameter count, with the error of always answering the average

Run: python NNet_spectre_latent_example.py
"""

import numpy as np
from matplotlib.figure import Figure

from example_utilities import seed_layers, show_figures
from polyergalio.generators import RandomDatasetGenerator
from polyergalio.generators.generator_configs import SequenceConfig
from polyergalio.generators.sequence_tasks import SequenceGenerator
from polyergalio.models.layers.attention.latent_attention import LatentAttention
from polyergalio.models.layers.attention.spectre_latent_layers import SpectreLatentAttention
from polyergalio.models.layers.attention.spectre_layers import SpectreAttention
from polyergalio.models.optimizers import Adam
from polyergalio.visuals.explanation_visuals import plot_influence, position_influence
from polyergalio.visuals.figure_utils import panel_grid, shared_legend

SEQUENCE_LENGTH = 32
HIDDEN_DIM = 16
NUM_HEADS = 2
TRAIN_SAMPLES = 128
TEST_SAMPLES = 128
STEPS = 300
LEARNING_RATE = 3e-3
LATENT_RANKS = (4, 8, 16)
TASKS = ("shift", "smooth", "mean", "similar")
SHOWN = ("Spectre band=0", "Spectre band=1", "LatentSpectre r=8", "LatentAttention r=8")
INFLUENCE_SAMPLES = 32


def draw_set(task: str, samples: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Random sequences and their targets, one of the generators' feature sequence tasks."""
    x, y, _ = RandomDatasetGenerator(random_seed=seed).generate(
        "sequence",
        sequence_task=task,
        num_samples=samples,
        min_seq_length=SEQUENCE_LENGTH,
        max_seq_length=SEQUENCE_LENGTH,
        num_features=HIDDEN_DIM,
        verbose=False,
    )
    return x, y


def band_radii(sequence_length: int) -> tuple:
    """Band radii halving from half the sequence length down to 1, then 0."""
    radii, radius = [], sequence_length // 2
    while radius >= 1:
        radii.append(radius)
        radius //= 2
    return tuple(radii) + (0,)


def build_models(
    sequence_length: int, hidden: int, heads: int, ranks=LATENT_RANKS, radii=None, use_wrm: bool = False
) -> dict:
    """Spectre per band radius, LatentSpectre per rank, and LatentAttention per rank."""
    radii = band_radii(sequence_length) if radii is None else radii
    models = {
        f"Spectre band={radius}": SpectreAttention(sequence_length, hidden, num_heads=heads, band_radius=radius, use_wrm=use_wrm)
        for radius in radii
    }
    for rank in ranks:
        models[f"LatentSpectre r={rank}"] = SpectreLatentAttention(
            sequence_length, hidden, num_heads=heads, query_rank=rank, value_rank=hidden, use_wrm=use_wrm
        )
    for rank in ranks:
        models[f"LatentAttention r={rank}"] = LatentAttention(hidden, heads, kv_rank=rank)
    return models


def parameter_counts(models: dict) -> dict:
    """Parameter count per model."""
    return {name: int(layer.num_parameters) for name, layer in models.items()}


def mse(layer, x, y) -> float:
    """Mean squared error of the layer's forward pass."""
    return float(((layer.forward(x) - y) ** 2).mean())


def train(layer, train_set, steps: int = STEPS, learning_rate: float = LEARNING_RATE) -> list:
    """Adam on mean squared error; returns the loss per step."""
    x, y = train_set
    optimizer = Adam(learning_rate)
    losses = []
    layer.train()
    for _ in range(steps):
        layer.zero_gradients()
        difference = layer.forward(x) - y
        losses.append(float((difference**2).mean()))
        layer.backward(2 * difference / difference.size)
        optimizer.step(layer)
    layer.eval()
    return losses


def compare(models: dict, train_set, test_set, steps: int = STEPS, learning_rate: float = LEARNING_RATE):
    """Train every model on the same data; returns (results table rows, losses, outputs on the test set)."""
    counts = parameter_counts(models)
    rows, curves, outputs = [], {}, {}
    for name, layer in models.items():
        curves[name] = train(layer, train_set, steps, learning_rate)
        outputs[name] = layer.forward(test_set[0])
        rows.append(
            {
                "model": name,
                "parameters": counts[name],
                "train mse": curves[name][-1],
                "test mse": mse(layer, *test_set),
            }
        )
    return rows, curves, outputs


def true_mixing(task: str):
    """The function a task asks for, (batch, length, hidden) -> the same shape."""
    rule = getattr(SequenceGenerator(np.random.default_rng(0)), task)

    def mix(x: np.ndarray) -> np.ndarray:
        lengths = np.full(len(x), x.shape[1])
        return rule(x, lengths, np.ones(x.shape[:2], dtype=bool), SequenceConfig(sequence_task=task))

    return mix


def draw_influence(task: str, models: dict, x: np.ndarray, shown=SHOWN) -> Figure:
    """The task's own influence matrix, then that of each shown model."""
    panels = {"true": position_influence(true_mixing(task), x)}
    panels.update({name: position_influence(models[name].forward, x) for name in shown if name in models})
    return plot_influence(panels, f"{task}: which input position moves which output position")


def plot_cost(results: dict[str, list[dict]], baselines: dict[str, float]) -> Figure:
    """Test error against parameters, one panel per task and one colour per kind of layer."""
    figure, axes = panel_grid(len(results))
    kinds = list(dict.fromkeys(row["model"].split()[0] for rows in results.values() for row in rows))
    for axis, (task, rows) in zip(axes, results.items()):
        for index, kind in enumerate(kinds):
            members = [row for row in rows if row["model"].split()[0] == kind]
            axis.scatter([row["parameters"] for row in members], [row["test mse"] for row in members], color=f"C{index}", label=kind)
        axis.axhline(baselines[task], color="gray", linestyle=":", label="answering the average")
        axis.set(title=task, xlabel="parameters", yscale="log")
    axes[0].set_ylabel("test mean squared error")
    shared_legend(figure)
    return figure


def main() -> None:
    seed_layers(0)
    print(f"sequence {SEQUENCE_LENGTH}, hidden {HIDDEN_DIM}, heads {NUM_HEADS}, {STEPS} steps")
    results, baselines, figures = {}, {}, {}
    for task in TASKS:
        train_set = draw_set(task, TRAIN_SAMPLES, seed=0)
        test_set = draw_set(task, TEST_SAMPLES, seed=1)
        models = build_models(SEQUENCE_LENGTH, HIDDEN_DIM, NUM_HEADS)
        results[task], _, _ = compare(models, train_set, test_set)
        baselines[task] = float(test_set[1].var())
        print(f"\n--- {task}: answering the average gives {baselines[task]:.4f} ---")
        for row in results[task]:
            print(f"{row['model']:22s} {row['parameters']:6d} parameters  train {row['train mse']:.4f}  test {row['test mse']:.4f}")
        figures[f"influence_{task}"] = draw_influence(task, models, test_set[0][:INFLUENCE_SAMPLES])
    figures["cost"] = plot_cost(results, baselines)
    show_figures("spectre_latent", figures)


if __name__ == "__main__":
    main()
