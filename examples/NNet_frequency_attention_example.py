"""
Frequency Domain Attention transformers: FDA against FDMA, as an encoder and as a decoder.

Both mix positions by gated linear convolution on one frequency grid (see frequency_domain_attention.py). FDA gives
every head the whole sequence; FDMA splits the heads into groups that each mix spans of sequence_length / s positions.

Task: the generators' "keyed_cipher" and "keyed_chain" sequences. Each sequence carries one key token, naming one of
NUM_KEYS permutations of the symbols, and a symbol's answer is the key's cipher of the symbol before it. The answer
needs the neighbouring symbol (local) and the key, which can be anywhere (global). A head restricted to short spans
only sees the key when it falls in its span.

    encoder : TextEmbedding -> pre-norm residual blocks around FDAEncoder / FDMAEncoder -> linear head
              key at a random position, random symbols; each symbol labelled with the cipher of the one before it
    decoder : CausalGeneratorBlock(CausalBlock(FDADecoder / FDMADecoder) blocks, linear head), next-token prediction
              key first, then symbols that follow the cipher, each replaced at random with probability NOISE

Models: "FDA"; "FDMA (1, 2, 4, 8)", one head per scale; "FDMA (8)", every head over spans of 4 positions.

Each gate is pooled from its span's queries, so the key reaches a head through its gate (a filter that depends on
which key is present) even when the filter itself stays short; a span without the key cannot tell which cipher applies.

USE_WRM switches FDA's multiscale wavelet refinement (local structure at several scales). FDMA has none: its short
spans are its local mixing. In the decoder, a span's recent transitions already reveal which cipher applies, so spans
of 4 cost FDMA (8) less there than in the encoder.

Reported: held-out accuracy against the cipher rule as training runs, a summary per model (parameters, training
step time, and for decoders greedy generations and decode time per token), accuracy by distance from the key, and the
first block's learned gates: magnitude by frequency and impulse response by lag, per head.

Figures, per task
    training : loss, and held-out accuracy by distance from the key
    key_swap : the same sequences with their key exchanged for each other one, and which cipher the answers then follow
    gates : encoder only, the first block's gates by frequency and by lag

Run: python NNet_frequency_attention_example.py
"""

import time
from typing import NamedTuple, Optional

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

from example_utilities import seed_layers, show_figures
from polyergalio.generators import RandomDatasetGenerator
from polyergalio.models.configs import (
    CausalBlockConfig,
    FDADecoderConfig,
    FDAEncoderConfig,
    FDMADecoderConfig,
    FDMAEncoderConfig,
    FullyConnectedConfig,
)
from polyergalio.models.layers.embedding.embedding import TextEmbedding
from polyergalio.models.layers.attention.frequency_domain_attention import FDAEncoder, FDMAEncoder
from polyergalio.models.layers.basic_layers import FullyConnectedLayer, Layer, RMSNormLayer
from polyergalio.models.layers.layer_utils import build_layer
from polyergalio.models.layers.model_heads.causal_generator import CausalGeneratorBlock
from polyergalio.models.layers.operator_layers import LatentSum
from polyergalio.models.model_loss import SparseCrossEntropyLoss
from polyergalio.models.network import Network
from polyergalio.models.optimizers import Adam
from polyergalio.visuals.figure_utils import colour_scale, panel_grid, shared_legend

NUM_SYMBOLS = 8
NUM_KEYS = 4
VOCAB_SIZE = NUM_SYMBOLS + NUM_KEYS
SEQUENCE_LENGTH = 32
NOISE = 0.2
NUM_HELD_OUT = 256

HIDDEN_DIMENSION = 32
NUM_HEADS = 4
NUM_BLOCKS = 2
NUM_BANDS = 16
BAND_SPACING = "linear"
USE_WRM = True
CHUNK_SIZE = 4
MODELS = {"FDA": None, "FDMA (1, 2, 4, 8)": (1, 2, 4, 8), "FDMA (8)": (8,)}
TASKS = ("encoder", "decoder")
ENCODERS = {FDAEncoderConfig: FDAEncoder, FDMAEncoderConfig: FDMAEncoder}
TASK_SETTINGS = {
    "encoder": dict(sequence_task="keyed_cipher", random_key_position=True),
    "decoder": dict(sequence_task="keyed_chain"),
}

LEARNING_RATE = 3e-3
BATCH_SIZE = 32
TRAIN_STEPS = 500
EVALUATE_EVERY = 100

PROMPT_LENGTH = 4
NUM_GENERATED = 28
NUM_SHOWN = 4
SEED = 0

LETTERS = "abcdefghijklmnopqrstuvwxyz"


class Batch(NamedTuple):
    """
    tokens : (count, SEQUENCE_LENGTH) ids, symbols below NUM_SYMBOLS, keys from NUM_SYMBOLS up
    targets : (count, SEQUENCE_LENGTH) the cipher rule's answer at each position
    scored : (count, SEQUENCE_LENGTH) True where the answer counts
    """
    tokens: NDArray
    targets: NDArray
    scored: NDArray


def draw_batch(data: RandomDatasetGenerator, task: str, count: int,
               ciphers: Optional[NDArray] = None) -> tuple[NDArray, Batch]:
    """
    Encoder: random symbols with one key at a random position, each symbol labelled with the cipher of the one before.
    Decoder: the key, then symbols that follow its cipher up to the noise, labelled with what the next one is meant to be.

    Returns
    -------
    (NUM_KEYS, NUM_SYMBOLS) one permutation of the symbols per key, drawn when ciphers is None, and the batch
    """
    settings = dict(TASK_SETTINGS[task])
    if task == "decoder":
        settings["noise_probability"] = NOISE
    tokens, targets, meta = data.generate(
        "sequence",
        num_samples=count,
        min_seq_length=SEQUENCE_LENGTH,
        max_seq_length=SEQUENCE_LENGTH,
        vocab_size=NUM_SYMBOLS,
        num_keys=NUM_KEYS,
        token_offset=0,
        rule=ciphers,
        verbose=False,
        **settings,
    )
    return meta["rule"], Batch(tokens, targets, meta["scored"])


def attention_config(
    subdivisions: Optional[tuple], causal: bool
) -> FDAEncoderConfig | FDADecoderConfig | FDMAEncoderConfig | FDMADecoderConfig:
    """FDA (with the refinement when USE_WRM) when subdivisions is None, else FDMA with one count per head group."""
    settings = dict(
        sequence_length=SEQUENCE_LENGTH,
        hidden_dimension=HIDDEN_DIMENSION,
        num_heads=NUM_HEADS,
        num_bands=NUM_BANDS,
        band_spacing=BAND_SPACING,
    )
    if causal:
        settings["chunk_size"] = CHUNK_SIZE
    if subdivisions is None:
        config_class = FDADecoderConfig if causal else FDAEncoderConfig
        return config_class(**settings, use_wrm=USE_WRM)
    config_class = FDMADecoderConfig if causal else FDMAEncoderConfig
    return config_class(**settings, subdivisions=subdivisions)


def encoder_block(net: Network, source, attention: Layer, name: str):
    """Pre-norm residual block, as CausalBlock: source + postnorm(out_fc(scale_up_fc(attention(prenorm(source)))))."""
    normed = net.connect(RMSNormLayer(HIDDEN_DIMENSION), source, name=f"{name}_prenorm")
    mixed = net.connect(attention, normed, name=f"{name}_attention")
    wide = net.connect(FullyConnectedLayer(HIDDEN_DIMENSION, 4 * HIDDEN_DIMENSION, "linear"), mixed,
                       name=f"{name}_scale_up_fc")
    narrow = net.connect(FullyConnectedLayer(4 * HIDDEN_DIMENSION, HIDDEN_DIMENSION, "swish"), wide,
                         name=f"{name}_out_fc")
    normed_out = net.connect(RMSNormLayer(HIDDEN_DIMENSION), narrow, name=f"{name}_postnorm")
    return net.connect(LatentSum(), normed_out, source, name=f"{name}_residual")


def build_model(task: str, subdivisions: Optional[tuple]) -> dict:
    """
    Returns
    -------
    "network" mapping token ids to (count, SEQUENCE_LENGTH, NUM_SYMBOLS) logits, the "attention" layers in block
    order, and for the decoder its "embedding" and "generator"
    """
    if task == "encoder":
        net = Network(name="fda_encoder", input_shape=(SEQUENCE_LENGTH,))
        hidden = net.connect(TextEmbedding(VOCAB_SIZE, HIDDEN_DIMENSION), net.input, name="embedding")
        attention = [build_layer(attention_config(subdivisions, causal=False), ENCODERS) for _ in range(NUM_BLOCKS)]
        for index, layer in enumerate(attention, start=1):
            hidden = encoder_block(net, hidden, layer, f"block_{index}")
        net.output = net.connect(
            FullyConnectedLayer(HIDDEN_DIMENSION, NUM_SYMBOLS, "linear", is_output=True), hidden, name="head"
        )
        return {"network": net, "attention": attention}

    block = CausalBlockConfig(attention_config=attention_config(subdivisions, causal=True))
    embedding = TextEmbedding(VOCAB_SIZE, HIDDEN_DIMENSION)
    generator = CausalGeneratorBlock(
        block_configs=[block] * NUM_BLOCKS,
        head_config=FullyConnectedConfig(
            input_dimension=HIDDEN_DIMENSION, output_dimension=NUM_SYMBOLS, activation_type="linear", is_output=True
        ),
    )
    net = Network([embedding, generator], name="fda_decoder")
    attention = [block.attention for block in generator.blocks]
    return {"network": net, "attention": attention, "embedding": embedding, "generator": generator}


def train_step(net: Network, loss_fn: SparseCrossEntropyLoss, optimizer: Adam, batch: Batch, causal: bool) -> float:
    """One step: the encoder learns the cipher labels, the decoder the next token (noise included)."""
    net.zero_gradients()
    logits = net.forward(batch.tokens)
    if causal:
        loss = loss_fn(logits[:, :-1], batch.tokens[:, 1:], mask=batch.scored[:, :-1])
        gradient = loss_fn.backward()
        gradient = np.concatenate([gradient, np.zeros_like(gradient[:, :1])], axis=1)
    else:
        loss = loss_fn(logits, batch.targets, mask=batch.scored)
        gradient = loss_fn.backward()
    net.backward(gradient)
    optimizer.step(net)
    return float(loss)


def correct(net: Network, batch: Batch) -> NDArray:
    """(count, SEQUENCE_LENGTH) True where the prediction matches the cipher rule."""
    net.eval()
    predicted = np.argmax(net.forward(batch.tokens), axis=-1)
    net.train()
    return predicted == batch.targets


def rule_accuracy(net: Network, batch: Batch) -> float:
    return float(correct(net, batch)[batch.scored].mean())


def compare(task: str, ciphers: NDArray, held_out: Batch, data: RandomDatasetGenerator, models: dict = MODELS) -> dict:
    """
    Train one model per entry of models on the same batches, printing held-out rule accuracy as they go.

    Returns
    -------
    name -> the build_model dict with "loss" (per step), "accuracy" ((step, accuracy) checkpoints) and "step_ms"
    """
    causal = task == "decoder"
    trained = {}
    for name, subdivisions in models.items():
        model = build_model(task, subdivisions)
        model.update(loss=[], accuracy=[], step_ms=0.0, loss_fn=SparseCrossEntropyLoss(), optimizer=Adam(LEARNING_RATE))
        trained[name] = model
        model["network"].train()

    print(f"{task}: held-out accuracy against the cipher rule")
    print(f"{'step':>6s}  " + "  ".join(f"{name:>18s}" for name in trained))
    for step in range(1, TRAIN_STEPS + 1):
        _, batch = draw_batch(data, task, BATCH_SIZE, ciphers)
        for model in trained.values():
            start = time.perf_counter()
            model["loss"].append(train_step(model["network"], model["loss_fn"], model["optimizer"], batch, causal))
            model["step_ms"] += 1000.0 * (time.perf_counter() - start) / TRAIN_STEPS
        if step % EVALUATE_EVERY == 0 or step == TRAIN_STEPS:
            for model in trained.values():
                model["accuracy"].append((step, rule_accuracy(model["network"], held_out)))
            print(f"{step:6d}  " + "  ".join(f"{model['accuracy'][-1][1]:18.3f}" for model in trained.values()))
    for model in trained.values():
        model["network"].eval()
        del model["loss_fn"], model["optimizer"]
    print()
    return trained


def generate(model: dict, ciphers: NDArray, prompts: Batch) -> dict:
    """
    Greedy generation from the first PROMPT_LENGTH tokens of each prompt.

    Returns
    -------
    "sequence" : (count, PROMPT_LENGTH + NUM_GENERATED) prompt and generated tokens
    "follows" : (count, NUM_GENERATED) True where a generated token is the cipher of the token before it
    "ms_per_token", "cache_difference" : decode time, and the generator's check against a training forward
    """
    embedding, generator = model["embedding"], model["generator"]
    model["network"].eval()

    def greedy(logits, temperature, sample_rng):
        return np.argmax(logits, axis=-1)

    def feedback(tokens, step):
        return embedding.forward(tokens)

    start = time.perf_counter()
    result = generator.generate(embedding.forward(prompts.tokens[:, :PROMPT_LENGTH]), NUM_GENERATED, greedy, feedback)
    elapsed = time.perf_counter() - start
    sequence = np.concatenate([prompts.tokens[:, :PROMPT_LENGTH], result["samples"]], axis=1)
    keys = sequence[:, 0] - NUM_SYMBOLS
    follows = sequence[:, PROMPT_LENGTH:] == ciphers[keys[:, None], sequence[:, PROMPT_LENGTH - 1:-1]]
    return {
        "sequence": sequence,
        "follows": follows,
        "ms_per_token": 1000.0 * elapsed / NUM_GENERATED,
        "cache_difference": result["cache_difference"],
    }


def token_text(token: int, follows: bool = True) -> str:
    """Keys as K0, K1, ...; symbols as letters, capitalised where generation broke the cipher."""
    if token >= NUM_SYMBOLS:
        return f"K{token - NUM_SYMBOLS}"
    return LETTERS[token] if follows else LETTERS[token].upper()


def summarize(task: str, trained: dict, ciphers: NDArray, held_out: Batch) -> dict:
    """Print and return one row per model; decoders also generate from held-out prompts."""
    rows = {}
    for name, model in trained.items():
        row = {
            "parameters": model["network"].num_parameters,
            "held-out accuracy": model["accuracy"][-1][1],
            "train step ms": model["step_ms"],
        }
        if task == "decoder":
            generation = generate(model, ciphers, held_out)
            model["generation"] = generation
            row["generated follow cipher"] = float(generation["follows"].mean())
            row["decode ms per token"] = generation["ms_per_token"]
            row["cache difference"] = generation["cache_difference"]
        rows[name] = row

    print(f"{task} summary")
    columns = list(next(iter(rows.values())))
    print(f"{'':20s}" + "".join(f"{column:>26s}" for column in columns))
    for name, row in rows.items():
        cells = "".join(f"{value:26d}" if isinstance(value, (int, np.integer)) else f"{value:26.3g}" for value in row.values())
        print(f"{name:20s}{cells}")

    if task == "decoder":
        print("\ngreedy generations; '|' ends the prompt, capitals break the cipher")
        for name, model in trained.items():
            generation = model["generation"]
            print(f"  {name}")
            for row in range(NUM_SHOWN):
                prompt = " ".join(token_text(token) for token in generation["sequence"][row, :PROMPT_LENGTH])
                drawn = " ".join(
                    token_text(token, follows)
                    for token, follows in zip(generation["sequence"][row, PROMPT_LENGTH:], generation["follows"][row])
                )
                print(f"    {prompt} | {drawn}")
    print()
    return rows


def key_distance(batch: Batch) -> NDArray:
    """(count, SEQUENCE_LENGTH) positions from each sequence's key."""
    key_position = np.argmax(batch.tokens >= NUM_SYMBOLS, axis=1)
    return np.abs(np.arange(SEQUENCE_LENGTH)[None] - key_position[:, None])


def accuracy_by_distance(net: Network, batch: Batch) -> tuple[NDArray, NDArray]:
    """Distances from the key that have scored positions, and the rule accuracy at each."""
    hits, distance = correct(net, batch), key_distance(batch)
    distances = np.unique(distance[batch.scored])
    accuracy = np.array([hits[batch.scored & (distance == d)].mean() for d in distances])
    return distances, accuracy


def plot_training(task: str, trained: dict, held_out: Batch) -> plt.Figure:
    """Smoothed training loss, and held-out accuracy by distance from the key."""
    figure, (loss_axis, distance_axis) = plt.subplots(1, 2, figsize=(12, 5))
    window = max(1, TRAIN_STEPS // 25)
    for name, model in trained.items():
        loss_axis.plot(np.convolve(model["loss"], np.ones(window) / window, mode="valid"), label=name)
        distance_axis.plot(*accuracy_by_distance(model["network"], held_out), marker=".", label=name)
    loss_axis.set(xlabel="step", ylabel="loss", title=f"{task}: training loss ({window}-step mean)")
    distance_axis.set(xlabel="positions from the key", ylabel="accuracy", ylim=(0, 1.05),
                      title=f"{task}: held-out accuracy by distance from the key")
    shared_legend(figure)
    return figure


def head_responses(attention: Layer) -> list[dict]:
    """
    After a training-mode forward of an encoder layer: per head, its gate magnitude over its layer's bins and its
    impulse response magnitude by lag, both averaged over the batch.
    """
    if isinstance(attention, FDMAEncoder):
        groups = [(attention.group(index), count) for index, count in enumerate(attention.subdivisions)]
    else:
        groups = [(attention, 1)]
    responses = []
    for layer, count in groups:
        reach = layer.combined_length - 1
        impulse = np.fft.irfft(layer.gate, n=layer.fft_length, axis=-1)
        by_lag = np.concatenate([impulse[..., layer.fft_length - reach:], impulse[..., : reach + 1]], axis=-1)
        span = "whole sequence" if count == 1 else f"{count} spans of {SEQUENCE_LENGTH // count}"
        for head in range(layer.num_heads):
            responses.append({
                "label": f"{span}, head {head}",
                "frequencies": layer.frequencies,
                "magnitude": np.abs(layer.gate[:, head]).mean(axis=0),
                "lags": np.arange(-reach, reach + 1),
                "impulse": np.abs(by_lag[:, head]).mean(axis=0),
            })
    return responses


def plot_gate_responses(trained: dict, batch: Batch) -> plt.Figure:
    """For each encoder, its first block's gates: magnitude by frequency and impulse response by lag, per head."""
    figure, axes = plt.subplots(len(trained), 2, figsize=(12, 4.4 * len(trained)), squeeze=False)
    for (name, model), (frequency_axis, lag_axis) in zip(trained.items(), axes):
        model["network"].train()
        model["network"].forward(batch.tokens)
        for response in head_responses(model["attention"][0]):
            frequency_axis.plot(response["frequencies"], response["magnitude"], label=response["label"])
            lag_axis.plot(response["lags"], response["impulse"], label=response["label"])
        model["network"].eval()
        frequency_axis.set(xlabel="cycles per position", ylabel="|gate|", title=f"{name}: first block gate by frequency")
        lag_axis.set(xlabel="lag (positions back; negative reads ahead)", ylabel="|impulse response|", title=f"{name}: first block reach by lag")
        lag_axis.legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
    figure.tight_layout()
    return figure


def key_swap(net: Network, task: str, batch: Batch, ciphers: NDArray) -> NDArray:
    """
    (NUM_KEYS, NUM_KEYS) share of answers that follow cipher j when every sequence's key is replaced by key i.

    An encoder answers for the symbol before each position, a decoder for the symbol at it. Positions without such a
    symbol are left out.
    """
    is_key = batch.tokens >= NUM_SYMBOLS
    source = np.roll(batch.tokens, 1, axis=1) if task == "encoder" else batch.tokens
    counted = batch.scored & (source < NUM_SYMBOLS) & ~is_key
    counted[:, 0] = False
    net.eval()
    table = np.empty((NUM_KEYS, NUM_KEYS))
    for given in range(NUM_KEYS):
        answers = np.argmax(net.forward(np.where(is_key, NUM_SYMBOLS + given, batch.tokens)), axis=-1)
        for followed in range(NUM_KEYS):
            expected = ciphers[followed][np.where(counted, source, 0)]
            table[given, followed] = np.mean((answers == expected)[counted])
    return table


def plot_key_swap(task: str, trained: dict, batch: Batch, ciphers: NDArray) -> plt.Figure:
    figure, axes = panel_grid(len(trained), columns=3, height=4.6)
    for axis, (name, model) in zip(axes, trained.items()):
        table = key_swap(model["network"], task, batch, ciphers)
        image = axis.imshow(table, cmap="Greens", vmin=0, vmax=1)
        for given, followed in np.ndindex(table.shape):
            axis.text(followed, given, f"{table[given, followed]:.2f}", ha="center", va="center",
                      color="white" if table[given, followed] > 0.6 else "black")
        axis.set_xticks(range(NUM_KEYS), [f"K{key}" for key in range(NUM_KEYS)])
        axis.set_yticks(range(NUM_KEYS), [f"K{key}" for key in range(NUM_KEYS)])
        axis.set(title=name, xlabel="cipher the answers follow")
    axes[0].set_ylabel("key put in the sequence")
    figure.suptitle(f"{task}: same sequences, different key")
    colour_scale(figure, image, axes, "share of answers")
    return figure


def print_ciphers(ciphers: NDArray) -> None:
    symbols = "".join(LETTERS[s] for s in range(NUM_SYMBOLS))
    print("ciphers: " + "  ".join(
        f"K{key}: {symbols}->{''.join(LETTERS[s] for s in cipher)}" for key, cipher in enumerate(ciphers)
    ) + "\n")


def run(tasks=TASKS, models: dict = MODELS) -> dict:
    """Every task with every model; returns task -> dict of trained models, summary rows, held-out batch, ciphers and figures."""
    seed_layers(SEED)
    data = RandomDatasetGenerator(random_seed=SEED)
    ciphers = None
    results = {}
    for task in tasks:
        ciphers, held_out = draw_batch(data, task, NUM_HELD_OUT, ciphers)
        if task == tasks[0]:
            print_ciphers(ciphers)
        trained = compare(task, ciphers, held_out, data, models)
        rows = summarize(task, trained, ciphers, held_out)
        figures = {"training": plot_training(task, trained, held_out), "key_swap": plot_key_swap(task, trained, held_out, ciphers)}
        if task == "encoder":
            figures["gates"] = plot_gate_responses(trained, held_out)
        results[task] = dict(trained=trained, rows=rows, held_out=held_out, ciphers=ciphers, figures=figures)
    return results


def main():
    assert PROMPT_LENGTH + NUM_GENERATED - 1 <= SEQUENCE_LENGTH, "generation would run past the decoders' window"
    results = run()
    show_figures("frequency_attention", {
        f"{task}_{name}": figure for task, result in results.items() for name, figure in result["figures"].items()
    })


if __name__ == "__main__":
    main()
