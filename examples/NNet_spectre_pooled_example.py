"""
Spectre pooled-attention example: classify a sequence from one summary vector, and profile the cost.

SpectrePooledAttention returns (batch, K, hidden) from (batch, sequence, hidden): a spectral gate followed by K
learned positional readouts (num_latent_projections). The head flattens the K summaries into one vector per sample. It is compared with SpectreAttention
followed by mean pooling, and for the text task also with reading the [CLS] position as BERT does.

Tasks
    next sentence       Generated stories (a subject carrying out one of 42 eight-step routines). TextProcessor builds
                        [CLS] A [SEP] B [SEP]; B is A's successor or a random corpus sentence. Needs which tokens
                        belong to A and B and the routine's order. Held-out stories use unseen subjects.
    marker position     Random tokens, one marker; the label is whether it lies in the first half of the real tokens.
    marker, fixed       The same without padding. Mean pooling of a Spectre output keeps only the gate's zero
                        frequency there, so SpectreAttention + mean pool stays at chance.

Profile
    forward and backward time and memory of the mixers alone, on random input, with the Profiler.

Figures
    accuracy_<task> : training loss and held-out accuracy of every model, mean and range over seeds
    marker : what each fixed-length model answers as the marker slides along the sequence, and the pooled model's readout
        weights, which are what lets it tell positions apart
    evidence : for sentence pairs, how much each word piece holds up "B follows A"
    profile : time and memory of the two mixers

Run: python NNet_spectre_pooled_example.py
"""

import gc
import time
from dataclasses import dataclass
from typing import Callable, Optional

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from example_utilities import seed_layers, show_figures, smooth
from polyergalio.generators import RandomDatasetGenerator
from polyergalio.encoders.text_encoders import TextProcessor
from polyergalio.generators.text_tasks import build_text_processor
from polyergalio.models.activations import softmax
from polyergalio.models.layers.embedding.embedding import TextEmbedding
from polyergalio.models.layers.basic_layers import FullyConnectedLayer, RMSNormLayer
from polyergalio.models.layers.mixture.mixture_layers import PoolingLayer
from polyergalio.models.layers.operator_layers import FlattenLayer, MaskGather
from polyergalio.models.layers.attention.spectre_layers import SpectreAttention
from polyergalio.models.layers import SpectrePooledAttention
from polyergalio.models.model_loss import SparseCrossEntropyLoss
from polyergalio.models.network import Network
from polyergalio.models.optimizers import Adam
from polyergalio.profiling.profiling import Profiler
from polyergalio.visuals.explanation_visuals import plot_token_scores
from polyergalio.visuals.figure_utils import shared_legend

NUM_TRAIN_STORIES = 2000
NUM_HELD_OUT_STORIES = 500
TARGET_VOCAB_SIZE = 2000
SEQUENCE_LENGTH = 40
HIDDEN_DIM = 32
FFN_HIDDEN = 64
NUM_HEADS = 4
NUM_LATENTS = 1
BATCH_SIZE = 32
STEPS = 1600
LEARNING_RATE = 3e-3
EVAL_PAIRS = 1024
SEEDS = (0, 1, 2)

PROFILE_LENGTH = 500
PROFILE_HIDDEN = 960
PROFILE_HEADS = 12
PROFILE_BATCH = 4

TASKS = ("next sentence", "marker position", "marker position, fixed length")
MODELS = {
    "spectre_mean": "Spectre + mean pool",
    "spectre_cls": "Spectre + CLS",
    "pooled": "SpectrePooled",
}


def models_for(name: str) -> dict:
    """The models that apply to a task; the [CLS] read needs a [CLS] token, which only the text task has."""
    if name == "next sentence":
        return dict(MODELS)
    return {kind: label for kind, label in MODELS.items() if kind != "spectre_cls"}


@dataclass
class Task:
    """What a comparison needs: the models that apply, how to build one, where batches come from, and a text task's tokenizer."""

    kinds: dict
    build: Callable
    draw: Callable
    eval_batch: dict
    processor: Optional[TextProcessor] = None


# -------------    data    ----------------------------------------------------
def sentence_batch(data: RandomDatasetGenerator, processor: TextProcessor, stories: list[str], count: int) -> dict:
    """[CLS] A [SEP] B [SEP] pairs from count random stories, with masks and is-next labels."""
    inputs, labels, batch = data.generate(
        "text", text_task="next_sentence", texts=stories, processor=processor, num_samples=count, verbose=False
    )
    return {
        "inputs": inputs,
        "mask": batch["attention_mask"],
        "target_mask": batch["target_mask"],
        "labels": labels[:, 0],
    }


def marker_batch(data: RandomDatasetGenerator, count: int, length: int, hidden: int, fixed_length: bool) -> dict:
    """
    Random tokens with one marker; the label is 1 if the marker is in the first half of the real tokens.

    Parameters
    ----------
    count : sequences in the batch
    length, hidden : sequence length and feature width
    fixed_length : no padding if True, otherwise lengths between 5/8 of length and length
    """
    shortest = length if fixed_length else max(2, int(length * 5 / 8))
    inputs, labels, meta = data.generate(
        "sequence",
        sequence_task="marker",
        num_samples=count,
        min_seq_length=shortest,
        max_seq_length=length,
        num_features=hidden,
        verbose=False,
    )
    return {"inputs": inputs, "mask": meta["padding_mask"].astype(float), "target_mask": None, "labels": labels}


# -------------    networks    ------------------------------------------------
def build_mixer(
    net: Network, kind: str, source, length: int, hidden: int, heads: int, latents: int = NUM_LATENTS
):
    """Connect the mixer for kind to source and return the node holding one summary vector."""
    if kind in ("spectre_mean", "spectre_cls"):
        mixed = net.connect(
            SpectreAttention(length, hidden, num_heads=heads, use_wrm=False), source, name="mixer"
        )
        summary_layer = PoolingLayer() if kind == "spectre_mean" else MaskGather()
        return net.connect(summary_layer, mixed, name="summary")
    return net.connect(
        SpectrePooledAttention(length, hidden, num_heads=heads, num_latent_projections=latents),
        source,
        name="mixer",
    )


def build_head(net: Network, summary, hidden: int, latents: int = 1):
    """
    Two-layer is-next / is-first-half classifier on the summary vectors.

    Parameters
    ----------
    summary : node holding (batch, latents, hidden)
    latents : summaries per sample; they are flattened into one (batch, latents * hidden) vector
    """
    flat = net.connect(FlattenLayer(), summary, name="flatten")
    ffn = net.connect(FullyConnectedLayer(latents * hidden, FFN_HIDDEN, "swish"), flat, name="hidden")
    net.output = net.connect(FullyConnectedLayer(FFN_HIDDEN, 2, "linear", is_output=True), ffn, name="classifier")
    return net


def build_text_model(
    kind: str, vocab_size: int, padding_idx: int, length: int = SEQUENCE_LENGTH, hidden: int = HIDDEN_DIM,
    heads: int = NUM_HEADS, latents: int = NUM_LATENTS,
) -> Network:
    """
    TextEmbedding -> RMSNorm -> mixer -> summary vector -> classifier.

    Parameters
    ----------
    kind : a key of MODELS
    vocab_size : the tokenizer's fitted vocabulary size
    padding_idx : id whose embedding row is fixed at zero
    latents : summaries per sample for the SpectrePooled model; the other models always give one

    Returns
    -------
    Network mapping token ids (batch, length) to is-next logits
    """
    net = Network(name=kind, input_shape=(length,))
    embedding = net.connect(TextEmbedding(vocab_size, hidden, padding_idx=padding_idx), net.input, name="embedding")
    normed = net.connect(RMSNormLayer(hidden), embedding, name="prenorm")
    latents = latents if kind == "pooled" else 1
    return build_head(net, build_mixer(net, kind, normed, length, hidden, heads, latents), hidden, latents)


def build_marker_model(kind: str, length: int, hidden: int, heads: int, latents: int = NUM_LATENTS) -> Network:
    """mixer -> summary vectors -> classifier, on continuous token features."""
    net = Network(name=kind, input_shape=(length, hidden))
    latents = latents if kind == "pooled" else 1
    return build_head(net, build_mixer(net, kind, net.input, length, hidden, heads, latents), hidden, latents)


# -------------    training    ------------------------------------------------
def run_batch(net: Network, batch: dict) -> tuple[np.ndarray, np.ndarray]:
    """Logits and labels for a batch, shaped alike."""
    extra = {} if batch["target_mask"] is None else {"target_mask": batch["target_mask"]}
    logits = net.forward(batch["inputs"], mask=batch["mask"], **extra)
    return logits, batch["labels"].reshape(logits.shape[:-1])


def accuracy(net: Network, batch: dict) -> float:
    net.eval()
    logits, labels = run_batch(net, batch)
    net.train()
    return float((np.argmax(logits, axis=-1) == labels).mean())


def train(
    net: Network, task: Task, data: RandomDatasetGenerator, steps: int, learning_rate: float, checkpoints: tuple
) -> tuple[dict, list]:
    """
    Train on fresh batches every step.

    Returns
    -------
    held-out accuracy at each checkpoint, and the loss at every step
    """
    loss_fn = SparseCrossEntropyLoss()
    optimizer = Adam(learning_rate)
    curve, losses = {}, []
    net.train()
    for step in range(1, steps + 1):
        net.zero_gradients()
        logits, labels = run_batch(net, task.draw(data))
        losses.append(float(loss_fn.forward(logits, labels)))
        net.backward(loss_fn.backward())
        optimizer.step(net)
        if step in checkpoints:
            curve[step] = accuracy(net, task.eval_batch)
    return curve, losses


def checkpoints_for(steps: int) -> tuple:
    """Five checkpoints, the last at steps."""
    return tuple(sorted({max(1, int(round(steps * fraction))) for fraction in (1 / 16, 1 / 8, 1 / 4, 1 / 2, 1)}))


def prepare_task(
    name: str, hidden: int = HIDDEN_DIM, heads: int = NUM_HEADS, length: int = SEQUENCE_LENGTH,
    batch_size: int = BATCH_SIZE, seed: int = 0, latents: int = NUM_LATENTS,
) -> Task:
    """
    Data, models and a fixed held-out batch for one task.

    Parameters
    ----------
    name : one of TASKS
    hidden, heads, length : model and sequence size
    batch_size : training batch size
    seed : data seed
    latents : summaries per sample in the SpectrePooled model
    """
    kinds = models_for(name)
    if latents > 1:
        kinds["pooled"] += f", K={latents}"
    if name == "next sentence":
        data = RandomDatasetGenerator(random_seed=seed)
        stories, _, corpus = data.generate(
            "text", corpus="stories", num_samples=NUM_TRAIN_STORIES, num_held_out=NUM_HELD_OUT_STORIES, verbose=False
        )
        held_out = corpus["held_out"]
        processor = build_text_processor(
            stories, TARGET_VOCAB_SIZE, length, tasks=("next_sentence",), random_seed=seed
        )
        vocab_size, padding_idx = processor.vocab_size, processor.special.PAD
        held_out_processor = build_text_processor(
            held_out, max_seq_length=length, tokenizer=processor.tokenizer, tasks=("next_sentence",), random_seed=seed + 1
        )

        return Task(
            kinds=kinds,
            build=lambda kind: build_text_model(kind, vocab_size, padding_idx, length, hidden, heads, latents),
            draw=lambda source: sentence_batch(source, processor, stories, batch_size),
            eval_batch=sentence_batch(data, held_out_processor, held_out, EVAL_PAIRS),
            processor=processor,
        )

    fixed_length = name == "marker position, fixed length"
    return Task(
        kinds=kinds,
        build=lambda kind: build_marker_model(kind, length, hidden, heads, latents),
        draw=lambda source: marker_batch(source, batch_size, length, hidden, fixed_length),
        eval_batch=marker_batch(RandomDatasetGenerator(random_seed=seed + 1), EVAL_PAIRS, length, hidden, fixed_length),
    )


def compare_models(
    task: Task, kinds: list, steps: int, learning_rate: float, seeds: tuple, checkpoints: tuple
) -> tuple[dict, dict, dict, dict]:
    """
    Train each kind on the task for every seed.

    Returns
    -------
    parameter counts, accuracy at each checkpoint (kind -> list over seeds of step -> accuracy), loss curves
    (kind -> list over seeds), and the last seed's trained network of each kind
    """
    parameters, accuracies, losses, networks = {}, {}, {}, {}
    for kind in kinds:
        accuracies[kind], losses[kind] = [], []
        for seed in seeds:
            net = task.build(kind)
            curve, loss_curve = train(net, task, RandomDatasetGenerator(random_seed=100 + seed), steps, learning_rate, checkpoints)
            accuracies[kind].append(curve)
            losses[kind].append(loss_curve)
        parameters[kind], networks[kind] = net.num_parameters, net
    return parameters, accuracies, losses, networks


def accuracy_table(task: Task, parameters: dict, accuracies: dict, checkpoints: tuple) -> list[dict]:
    """One row per model: parameters and mean held-out accuracy at each checkpoint."""
    rows = []
    for kind, curves in accuracies.items():
        row = {"model": task.kinds[kind], "parameters": parameters[kind]}
        row.update({f"step {step}": float(np.mean([curve[step] for curve in curves])) for step in checkpoints})
        rows.append(row)
    return rows


# -------------    profile    -------------------------------------------------
def profile_mixers(
    length: int = PROFILE_LENGTH, hidden: int = PROFILE_HIDDEN, heads: int = PROFILE_HEADS,
    batch: int = PROFILE_BATCH, memory_tokens: int = 0, latents: int = NUM_LATENTS, repeats: int = 3,
) -> list[dict]:
    """
    Time and memory of SpectreAttention (with its mean pool's gradient) and SpectrePooledAttention, float32.

    Time is the median of repeats untraced runs; memory comes from the Profiler: peak above the starting level
    during forward, memory the forward pass keeps, and peak during backward.

    Returns
    -------
    one row per layer
    """
    makers = {
        "Spectre": lambda: SpectreAttention(length, hidden, num_heads=heads, memory_tokens=memory_tokens, use_wrm=False),
        "SpectrePooled": lambda: SpectrePooledAttention(
            length, hidden, num_heads=heads, memory_tokens=memory_tokens, num_latent_projections=latents
        ),
    }
    rng = np.random.default_rng(0)
    x = rng.normal(size=(batch, length, hidden)).astype(np.float32)
    mask = np.ones((batch, length), dtype=np.float32)
    counts = mask.sum(axis=1, keepdims=True)[..., None]
    rows = []
    for name, make in makers.items():
        layer = make().recast(np.float32, np.complex64)
        layer.train()
        pooled = name != "Spectre"

        def gradient_for(output: np.ndarray) -> np.ndarray:
            if pooled:
                return np.ones_like(output)
            return (np.broadcast_to(np.ones((batch, 1, hidden), np.float32) / counts, output.shape) * mask[..., None]).astype(np.float32)

        def run() -> tuple[float, float]:
            layer.zero_gradients()
            start = time.perf_counter()
            output = layer.forward(x, mask=mask)
            middle = time.perf_counter()
            layer.backward(gradient_for(output))
            return middle - start, time.perf_counter() - middle

        run()
        timings = [run() for _ in range(repeats)]
        layer.purge()
        gc.collect()
        profiler = Profiler()
        with profiler:
            layer.zero_gradients()
            with profiler.measure("forward"):
                output = layer.forward(x, mask=mask)
            with profiler.measure("backward"):
                layer.backward(gradient_for(output))
        forward, backward = profiler.measurements["forward"], profiler.measurements["backward"]
        rows.append(
            {
                "layer": name,
                "parameters": layer.num_parameters,
                "forward ms": float(np.median([t[0] for t in timings]) * 1e3),
                "backward ms": float(np.median([t[1] for t in timings]) * 1e3),
                "forward peak MB": forward.max_peak / 1e6,
                "kept MB": forward.net_bytes / 1e6,
                "backward peak MB": backward.max_peak / 1e6,
            }
        )
        layer.purge()
        del layer, output
        gc.collect()
    return rows


# -------------    figures    -------------------------------------------------
def plot_classification(task: Task, accuracies: dict, losses: dict, checkpoints: tuple, title: str) -> Figure:
    """Training loss averaged over seeds, and held-out accuracy with its range over seeds."""
    figure, (loss_axis, accuracy_axis) = plt.subplots(1, 2, figsize=(12, 5.2))
    for kind, curves in accuracies.items():
        loss_axis.semilogy(smooth(np.mean(losses[kind], axis=0)), label=task.kinds[kind], linewidth=1.2)
        values = np.array([[curve[step] for step in checkpoints] for curve in curves])
        accuracy_axis.plot(checkpoints, values.mean(axis=0), marker="o", label=task.kinds[kind])
        accuracy_axis.fill_between(checkpoints, values.min(axis=0), values.max(axis=0), alpha=0.15)
    accuracy_axis.axhline(0.5, color="gray", linestyle=":", linewidth=1, label="chance")
    loss_axis.set(title=f"{title}: training loss", xlabel="step")
    accuracy_axis.set(title="held-out accuracy", xlabel="step", ylim=(0.4, 1.02))
    shared_legend(figure, columns=4)
    return figure


def marker_sweep(net: Network, length: int, hidden: int, samples: int = 64) -> np.ndarray:
    """(length,) mean probability of "first half" with the marker at each position of the same background sequences."""
    generator = RandomDatasetGenerator(random_seed=0)
    background, _, meta = generator.generate(
        "sequence", sequence_task="marker", num_samples=samples, min_seq_length=length, max_seq_length=length,
        num_features=hidden, verbose=False,
    )
    rows = np.arange(samples)
    marker = background[rows, meta["marker_positions"], 0].copy()
    background[rows, meta["marker_positions"], 0] = 0.0
    net.eval()
    answers = []
    for position in range(length):
        inputs = background.copy()
        inputs[:, position, 0] = marker
        answers.append(softmax(net.forward(inputs, mask=np.ones((samples, length)))).reshape(samples, 2)[:, 1].mean())
    return np.array(answers)


def plot_marker(task: Task, networks: dict, length: int, hidden: int) -> Figure:
    """Every model's answer against the marker's position, and the pooled model's readout weight per position."""
    figure, (answer_axis, readout_axis) = plt.subplots(1, 2, figsize=(12, 5.2))
    answer_axis.step(range(length), np.arange(length) < length / 2, where="mid", color="gray", linestyle="--", label="right answer")
    for kind, net in networks.items():
        answer_axis.plot(marker_sweep(net, length, hidden), marker=".", label=task.kinds[kind])
    answer_axis.set(title="the answer as the marker slides along", xlabel="marker position", ylabel='P("first half")', ylim=(-0.03, 1.03))
    answer_axis.legend()
    if "pooled" in networks:
        readout = networks["pooled"].node("mixer").layer.readout
        for summary, head in np.ndindex(readout.shape[:2]):
            readout_axis.plot(readout[summary, head], label=f"summary {summary}, head {head}")
        readout_axis.axhline(1.0, color="gray", linestyle="--", label="mean pooling")
        readout_axis.set(title="SpectrePooled: weight of each position in the summary", xlabel="position")
        readout_axis.legend()
    figure.tight_layout()
    return figure


def pair_evidence(net: Network, batch: dict, row: int, padding_idx: int) -> np.ndarray:
    """(real tokens,) fall in the log-odds of "B follows A" when each token of one pair is hidden."""
    length = int(batch["mask"][row].sum())
    inputs, mask, target_mask = (np.repeat(batch[name][row][None], length + 1, axis=0) for name in ("inputs", "mask", "target_mask"))
    positions = np.arange(length)
    inputs[positions, positions], mask[positions, positions] = padding_idx, 0
    net.eval()
    logits = net.forward(inputs, mask=mask, target_mask=target_mask).reshape(length + 1, 2)
    margin = logits[:, 1] - logits[:, 0]
    return margin[-1] - margin[:-1]


def plot_pairs(net: Network, task: Task, count: int = 3) -> Figure:
    """Pairs that follow and pairs that do not, each token shaded by how much it supports "follows"."""
    batch, tokenizer = task.eval_batch, task.processor.tokenizer
    labels = np.asarray(batch["labels"]).reshape(-1)
    rows = np.concatenate([np.flatnonzero(labels == 1)[:count], np.flatnonzero(labels == 0)[:count]])
    net.eval()
    follows = softmax(run_batch(net, batch)[0]).reshape(len(labels), 2)[:, 1]
    tokens = [[tokenizer.id_to_piece(int(token)) for token in batch["inputs"][row][: int(batch["mask"][row].sum())]] for row in rows]
    return plot_token_scores(
        tokens, [pair_evidence(net, batch, row, task.processor.special.PAD) for row in rows],
        [f"{'B follows A' if labels[row] else 'B is a random sentence'}; the model gives {follows[row]:.2f} to follows" for row in rows],
        "Green speaks for \"B follows A\", red against it, in log-odds",
        score_label="log-odds",
    )


def plot_profile(rows: list[dict]) -> Figure:
    """Time and memory per call for each layer."""
    figure, axes = plt.subplots(1, 2, figsize=(12, 5))
    positions = np.arange(len(rows))
    panels = (("forward ms", "backward ms"), ("forward peak MB", "kept MB", "backward peak MB"))
    for axis, keys, title in zip(axes, panels, ("milliseconds per call", "megabytes per call")):
        width = 0.8 / len(keys)
        for index, key in enumerate(keys):
            axis.bar(positions + (index - (len(keys) - 1) / 2) * width, [row[key] for row in rows], width, label=key)
        axis.set_xticks(positions, [row["layer"] for row in rows])
        axis.set_title(title)
        axis.legend()
    figure.tight_layout()
    return figure


# -------------    script    --------------------------------------------------
def print_accuracy(title: str, rows: list[dict]) -> None:
    columns = [key for key in rows[0] if key.startswith("step")]
    print(f"\n{title}: held-out accuracy, mean over {len(SEEDS)} seeds")
    print(f"{'model':26s} {'params':>7s}  " + "  ".join(f"{column:>9s}" for column in columns))
    for row in rows:
        print(f"{row['model']:26s} {row['parameters']:7d}  " + "  ".join(f"{row[column]:9.3f}" for column in columns))


def main():
    seed_layers(0)
    checkpoints = checkpoints_for(STEPS)
    figures = {}
    for name in TASKS:
        task = prepare_task(name)
        parameters, accuracies, losses, networks = compare_models(task, list(task.kinds), STEPS, LEARNING_RATE, SEEDS, checkpoints)
        print_accuracy(name, accuracy_table(task, parameters, accuracies, checkpoints))
        label = name.replace(",", "").replace(" ", "_")
        figures[f"accuracy_{label}"] = plot_classification(task, accuracies, losses, checkpoints, name)
        if task.processor is not None:
            figures["evidence"] = plot_pairs(networks["pooled"], task)
        elif "fixed" in name:
            figures["marker"] = plot_marker(task, networks, SEQUENCE_LENGTH, HIDDEN_DIM)

    print(f"\nprofile: length {PROFILE_LENGTH}, hidden {PROFILE_HIDDEN}, {PROFILE_HEADS} heads, batch {PROFILE_BATCH}")
    print(f"{'layer':26s} {'params':>9s} {'fwd ms':>8s} {'bwd ms':>8s} {'fwd MB':>8s} {'kept MB':>8s} {'bwd MB':>8s}")
    profile = profile_mixers()
    for row in profile:
        print(
            f"{row['layer']:26s} {row['parameters']:9d} {row['forward ms']:8.1f} {row['backward ms']:8.1f} "
            f"{row['forward peak MB']:8.1f} {row['kept MB']:8.1f} {row['backward peak MB']:8.1f}"
        )
    figures["profile"] = plot_profile(profile)
    show_figures("spectre_pooled", figures)


if __name__ == "__main__":
    main()
