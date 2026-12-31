"""
Speculative generation with multi-token prediction depths.

    TextEmbedding -> CausalGeneratorBlock(main blocks, linear head, prediction depths)

Task: the generators' "chain" sequences, x_t+1 = order[x_t] for a fixed permutation, with a few random tokens mixed in. The
main blocks learn the next token and the depths the ones after it, trained together with MultiStepLossWrapper.

Generation: greedy decoding from short prompts, once with generate and once with generate_speculative, where the
depths draft the next steps and the main blocks check them all in one pass. With greedy decoding both give the same
tokens; the example checks that and reports how many drafts were kept and the time each took.

Speculation pays when the main model costs much more per step than a draft: several main blocks, one-block depths,
and a decoder with a multi-token path. Change DECODER to compare decoders.

Figures
    training : as the depths learn, more of their drafts are kept and fewer main passes are needed
    blocks : time with and without speculation as the main model deepens

Run: python NNet_speculative_generation_example.py
"""
import time
from typing import Callable, Optional

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from example_utilities import seed_layers, show_figures
from polyergalio.generators import RandomDatasetGenerator
from polyergalio.models.configs import (
    CausalBlockConfig,
    FullyConnectedConfig,
    LatentDecoderAttentionConfig,
    LinearDecoderAttentionConfig,
    MultiScaleWindowDecoderAttentionConfig,
    MultiTokenPredictionConfig,
    SpectreDecoderAttentionConfig,
    WindowedLatentDecoderAttentionConfig,
)
from polyergalio.models.layers.embedding.embedding import TextEmbedding
from polyergalio.models.layers.model_heads.causal_generator import CausalGeneratorBlock
from polyergalio.models.model_loss import MultiStepLossWrapper, SparseCrossEntropyLoss
from polyergalio.models.network import Network
from polyergalio.models.optimizers import Adam

VOCABULARY = 16
SEQUENCE_LENGTH = 32
NOISE = 0.05

HIDDEN_DIMENSION = 32
NUM_HEADS = 4
COMPARED_BLOCKS = (1, 3, 6)
NUM_FUTURE_STEPS = 3
DECODER = "latent"

LEARNING_RATE = 3e-3
BATCH_SIZE = 32
TRAIN_STEPS = 400
READOUT_EVERY = 50

PROMPT_LENGTH = 4
NUM_GENERATED = 24
GENERATION_BATCH = 8
TIMING_REPEATS = 3
SEED = 0

SHARED = dict(hidden_dimension=HIDDEN_DIMENSION, num_heads=NUM_HEADS)
DECODERS = {
    "latent": LatentDecoderAttentionConfig(**SHARED, kv_rank=HIDDEN_DIMENSION // 2),
    "windowed": WindowedLatentDecoderAttentionConfig(**SHARED, kv_rank=HIDDEN_DIMENSION // 2, window_size=8),
    "multiscale": MultiScaleWindowDecoderAttentionConfig(**SHARED, window_size=8),
    "linear": LinearDecoderAttentionConfig(**SHARED),
    "spectre": SpectreDecoderAttentionConfig(**SHARED, sequence_length=SEQUENCE_LENGTH),
}


def draw_sequences(data: RandomDatasetGenerator, count: int, length: int,
                   order: Optional[np.ndarray] = None) -> tuple[np.ndarray, np.ndarray]:
    """The permutation, drawn when order is None, and (count, length) token ids that follow it up to the noise."""
    tokens, _, meta = data.generate(
        "sequence",
        sequence_task="chain",
        num_samples=count,
        min_seq_length=length,
        max_seq_length=length,
        vocab_size=VOCABULARY,
        token_offset=0,
        noise_probability=NOISE,
        rule=order,
        verbose=False,
    )
    return meta["rule"], tokens


def build_network(decoder: str, num_blocks: int) -> tuple[Network, TextEmbedding, CausalGeneratorBlock]:
    """TextEmbedding into a CausalGeneratorBlock of num_blocks main blocks and NUM_FUTURE_STEPS - 1 depths."""
    block = CausalBlockConfig(attention_config=DECODERS[decoder])
    embedding = TextEmbedding(VOCABULARY, HIDDEN_DIMENSION)
    generator = CausalGeneratorBlock(
        block_configs=[block] * num_blocks,
        head_config=FullyConnectedConfig(
            input_dimension=HIDDEN_DIMENSION, output_dimension=VOCABULARY, activation_type="linear", is_output=True
        ),
        depth_configs=[MultiTokenPredictionConfig(block_config=block)] * (NUM_FUTURE_STEPS - 1),
    )
    network = Network([embedding, generator], name=f"speculative_{decoder}")
    return network, embedding, generator


def train(network: Network, order: np.ndarray, data: RandomDatasetGenerator, readout: Optional[Callable] = None) -> list[dict]:
    """Returns what readout() gives before training and every READOUT_EVERY steps, with the step added."""
    loss = MultiStepLossWrapper(SparseCrossEntropyLoss, NUM_FUTURE_STEPS)
    optimizer = Adam(LEARNING_RATE)
    history = []
    for step in range(TRAIN_STEPS + 1):
        if readout is not None and step % READOUT_EVERY == 0:
            network.eval()
            history.append({"step": step, **readout()})
        if step == TRAIN_STEPS:
            break
        network.train()
        _, tokens = draw_sequences(data, BATCH_SIZE, SEQUENCE_LENGTH, order)
        network.zero_gradients()
        loss.forward(network.forward(tokens), tokens)
        network.backward(loss.backward())
        optimizer.step(network)
    return history


def time_generation(method, prompt: np.ndarray, sample, feedback) -> tuple[dict, float]:
    """The result of method and its best time over TIMING_REPEATS runs, in milliseconds."""
    best = np.inf
    for _ in range(TIMING_REPEATS):
        start = time.perf_counter()
        result = method(prompt, NUM_GENERATED, sample, feedback, check_cache=False)
        best = min(best, time.perf_counter() - start)
    return result, 1e3 * best


def compare(generator: CausalGeneratorBlock, embedding: TextEmbedding, order: np.ndarray, prompt_tokens: np.ndarray) -> dict:
    """Greedy generation with and without speculation from the same prompts."""
    prompt = embedding.forward(prompt_tokens)

    def greedy(logits, temperature, sample_rng):
        return np.argmax(logits, axis=-1)

    def feedback(tokens, step):
        return embedding.forward(tokens)

    plain, plain_ms = time_generation(generator.generate, prompt, greedy, feedback)
    speculative, speculative_ms = time_generation(generator.generate_speculative, prompt, greedy, feedback)
    expected = np.stack([order[prompt_tokens[:, -1]]], axis=1)
    for _ in range(NUM_GENERATED - 1):
        expected = np.concatenate([expected, order[expected[:, -1:]]], axis=1)
    return {
        "same": np.array_equal(plain["samples"], speculative["samples"]),
        "follows order": float(np.mean(plain["samples"] == expected)),
        "kept": speculative["accepted"] / max(speculative["drafted"], 1),
        "passes": speculative["rounds"],
        "plain ms": plain_ms,
        "speculative ms": speculative_ms,
    }


def report(label: str, result: dict) -> None:
    print(
        f"  {label}: same tokens {result['same']}, tokens following the order {result['follows order']:.2f}, "
        f"drafts kept {result['kept']:.2f}, main passes {result['passes']} for {NUM_GENERATED} tokens\n"
        f"    generate {result['plain ms']:.1f} ms, generate_speculative {result['speculative ms']:.1f} ms, "
        f"speed-up {result['plain ms'] / result['speculative ms']:.2f}x"
    )


def plot_history(history: list[dict]) -> Figure:
    steps = [record["step"] for record in history]
    figure, (kept, passes) = plt.subplots(1, 2, figsize=(12, 5))
    kept.plot(steps, [record["follows order"] for record in history], "k--", label="generated tokens that follow the rule")
    kept.plot(steps, [record["kept"] for record in history], marker=".", color="#118ab2", label="drafts kept")
    kept.set(xlabel="step", ylabel="share", ylim=(-0.03, 1.03))
    kept.legend()
    passes.axhline(NUM_GENERATED, color="gray", linestyle="--", label="without speculation")
    passes.plot(steps, [record["passes"] for record in history], marker=".", color="#118ab2", label="with speculation")
    passes.set(xlabel="step", ylabel=f"main passes for {NUM_GENERATED} tokens", ylim=(0, None))
    passes.legend()
    figure.tight_layout()
    return figure


def plot_blocks(results: dict[int, dict]) -> Figure:
    """Generation time by depth of the main model, labelled with the speed-up."""
    figure, axis = plt.subplots(figsize=(10, 5))
    positions = np.arange(len(results))
    for offset, key, color in ((-0.2, "plain ms", "#9aa5b1"), (0.2, "speculative ms", "#118ab2")):
        axis.bar(positions + offset, [result[key] for result in results.values()], 0.4, color=color, label=key.replace(" ms", ""))
    for position, result in zip(positions, results.values()):
        axis.text(position + 0.2, result["speculative ms"], f"{result['plain ms'] / result['speculative ms']:.1f}x", ha="center", va="bottom")
    axis.set_xticks(positions, [f"{blocks} block{'s' if blocks > 1 else ''}" for blocks in results])
    axis.set(ylabel=f"ms for {NUM_GENERATED} tokens", title="Speculation pays once the main model is deep enough")
    axis.legend()
    figure.tight_layout()
    return figure


def main():
    results, histories = {}, {}
    for num_blocks in COMPARED_BLOCKS:
        seed_layers(SEED)
        data = RandomDatasetGenerator(random_seed=SEED)
        order, prompt_tokens = draw_sequences(data, GENERATION_BATCH, PROMPT_LENGTH)
        network, embedding, generator = build_network(DECODER, num_blocks)
        print(f"\n{generator}, {network.num_parameters} parameters")
        histories[num_blocks] = train(network, order, data, lambda: compare(generator, embedding, order, prompt_tokens))
        results[num_blocks] = histories[num_blocks][-1]
        report("untrained", histories[num_blocks][0])
        report("trained", results[num_blocks])
    show_figures("speculative_generation", {
        "training": plot_history(histories[COMPARED_BLOCKS[-1]]),
        "blocks": plot_blocks(results),
    })


if __name__ == "__main__":
    main()
