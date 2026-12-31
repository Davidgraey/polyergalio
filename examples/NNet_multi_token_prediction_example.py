"""
Multi-token prediction (MTP) with CausalGeneratorBlock, DeepSeek-V3 style.

    TextEmbedding -> SinusoidEmbedding -> CausalGeneratorBlock(main blocks, linear head, prediction depths)

Task: the generators' "words" sequences, a small dictionary of fixed runs of 4 to 6 tokens over a 6-letter alphabet,
joined in random order. Words share letters, but no two start with the same pair, so once a word's first two letters
are seen the rest of it is determined; which word comes next is random. A position t can therefore predict t + m
exactly when it is at least the second letter of its word and t + m lies in the same word. The model has to work out
where words begin from the sequence so far, so it needs positions: latent attention is position-free, hence the
sinusoid embedding.

Two generators with the same main blocks are trained on the same batches:
    baseline : next-token prediction only
    MTP      : NUM_FUTURE_STEPS - 1 extra depths; depth m reads depth m - 1's hidden state and the true token m - 1
               steps later, and predicts the token m steps ahead. MultiStepLossWrapper weights step m by
               LOSS_DECAY ** (m - 1).

Reported on held-out sequences, over the positions that are predictable:
    next-token accuracy of both models during training
    the MTP model's accuracy at each step ahead
Then the MTP model generates greedily, once with generate and once with generate_speculative, where its depths
draft the next steps for the main blocks to check. Greedy decoding always picks the likeliest word at a word start, so
the generated words repeat; what matters is that they are real words. Drafts are kept only when every sequence in the
batch agrees with the main model, and nothing can predict which word starts next, so acceptance stays partial here.

Figures
    training : held-out accuracy of both models, and of each step ahead
    by_letter : accuracy and certainty by the letter the model stands on. A depth also reads the true letters between
        there and its target, so it is exact when those settle the word and unsure when the target opens a new one
    sequence : one held-out sequence, with the probability each head gave the true token
    drafts : the next token and the depths' drafts after one prompt

Run: python NNet_multi_token_prediction_example.py
"""
from typing import NamedTuple, Optional

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from example_utilities import seed_layers, show_figures
from polyergalio.generators import RandomDatasetGenerator
from polyergalio.models.activations import softmax
from polyergalio.models.configs import (
    CausalBlockConfig,
    FullyConnectedConfig,
    LatentDecoderAttentionConfig,
    MultiTokenPredictionConfig,
)
from polyergalio.models.layers.embedding.embedding import TextEmbedding
from polyergalio.models.layers.embedding.positional import SinusoidEmbedding
from polyergalio.models.layers.model_heads.causal_generator import CausalGeneratorBlock
from polyergalio.models.model_loss import MultiStepLossWrapper, SparseCrossEntropyLoss
from polyergalio.models.network import Network
from polyergalio.models.optimizers import Adam
from polyergalio.visuals.figure_utils import colour_scale
from polyergalio.visuals.visuals_constants import FULL_WIDTH

ALPHABET = 6
NUM_WORDS = 8
SHORTEST_WORD = 4
LONGEST_WORD = 6
SEQUENCE_LENGTH = 24
NUM_HELD_OUT = 256

HIDDEN_DIMENSION = 32
NUM_HEADS = 4
KV_RANK = 16
NUM_BLOCKS = 2
NUM_FUTURE_STEPS = 3
LOSS_DECAY = 0.5

LEARNING_RATE = 3e-3
BATCH_SIZE = 32
TRAIN_STEPS = 1000
EVALUATE_EVERY = 100

PROMPT_LENGTH = 6
NUM_GENERATED = 18
NUM_PROMPTS = 6
SEED = 0
LETTERS = "abcdefghijklmnopqrstuvwxyz"


class WordSequences(NamedTuple):
    """
    tokens : (count, SEQUENCE_LENGTH) dictionary words joined in random order, cut to length
    occurrence : (count, SEQUENCE_LENGTH) which word occurrence each token belongs to, counted per sequence
    letter : (count, SEQUENCE_LENGTH) each token's position within its word
    """
    tokens: np.ndarray
    occurrence: np.ndarray
    letter: np.ndarray


def draw_sequences(data: RandomDatasetGenerator, count: int,
                   words: Optional[list[np.ndarray]] = None) -> tuple[list[np.ndarray], WordSequences]:
    """The dictionary, drawn when words is None, and count sequences of its words."""
    tokens, _, meta = data.generate(
        "sequence",
        sequence_task="words",
        num_samples=count,
        min_seq_length=SEQUENCE_LENGTH,
        max_seq_length=SEQUENCE_LENGTH,
        vocab_size=ALPHABET,
        token_offset=0,
        num_words=NUM_WORDS,
        min_word_length=SHORTEST_WORD,
        max_word_length=LONGEST_WORD,
        rule=words,
        verbose=False,
    )
    return meta["rule"], WordSequences(tokens, meta["occurrence"], meta["letter"])


def to_text(tokens) -> str:
    return "".join(LETTERS[int(token)] for token in tokens)


def predictable(occurrence: np.ndarray, letter: np.ndarray, steps_ahead: int) -> np.ndarray:
    """(count, SEQUENCE_LENGTH - steps_ahead) True where position t determines the token steps_ahead later."""
    same_word = occurrence[:, :-steps_ahead] == occurrence[:, steps_ahead:]
    return same_word & (letter[:, :-steps_ahead] >= 1)


def parses(tokens: np.ndarray, words: list[np.ndarray]) -> bool:
    """True when tokens, read from a word start, are dictionary words, the last one possibly cut short."""
    start = 0
    while start < tokens.size:
        rest = tokens[start:]
        matches = [word for word in words if np.array_equal(word[: min(2, rest.size)], rest[:2])]
        if not matches or not np.array_equal(matches[0][: rest.size], rest[: matches[0].size]):
            return False
        start += matches[0].size
    return True


def build_network(num_future_steps: int, num_blocks: int = NUM_BLOCKS) -> tuple[Network, TextEmbedding, SinusoidEmbedding, CausalGeneratorBlock]:
    """Token and position embeddings into a CausalGeneratorBlock with num_blocks main blocks and num_future_steps - 1 depths."""
    attention = LatentDecoderAttentionConfig(hidden_dimension=HIDDEN_DIMENSION, num_heads=NUM_HEADS, kv_rank=KV_RANK)
    block = CausalBlockConfig(attention_config=attention)

    embedding = TextEmbedding(ALPHABET, HIDDEN_DIMENSION)
    positions = SinusoidEmbedding(SEQUENCE_LENGTH, HIDDEN_DIMENSION)
    generator = CausalGeneratorBlock(
        block_configs=[block] * num_blocks,
        head_config=FullyConnectedConfig(
            input_dimension=HIDDEN_DIMENSION, output_dimension=ALPHABET, activation_type="linear", is_output=True
        ),
        depth_configs=[MultiTokenPredictionConfig(block_config=block)] * (num_future_steps - 1),
    )
    network = Network([embedding, positions, generator], name=f"mtp_{num_future_steps}")
    return network, embedding, positions, generator


def by_step(output: np.ndarray, num_future_steps: int) -> np.ndarray:
    """Head output as (batch, sequence, steps, alphabet), adding the steps axis a next-token model lacks."""
    return output if num_future_steps > 1 else output[:, :, None]


def train_step(network: Network, loss: MultiStepLossWrapper, optimizer: Adam, tokens: np.ndarray,
               num_future_steps: int) -> float:
    network.zero_gradients()
    value = loss.forward(by_step(network.forward(tokens), num_future_steps), tokens)
    gradient = loss.backward()
    network.backward(gradient if num_future_steps > 1 else gradient[:, :, 0])
    optimizer.step(network)
    return value


def step_accuracy(network: Network, held_out: WordSequences, num_future_steps: int) -> list[float]:
    """Accuracy at predicting the token m steps ahead, m = 1 .. num_future_steps, over the predictable positions."""
    tokens, occurrence, letter = held_out
    network.eval()
    predicted = np.argmax(by_step(network.forward(tokens), num_future_steps), axis=-1)
    network.train()
    accuracies = []
    for m in range(1, num_future_steps + 1):
        correct = predicted[:, :-m, m - 1] == tokens[:, m:]
        accuracies.append(float(correct[predictable(occurrence, letter, m)].mean()))
    return accuracies


def train_both(words: list[np.ndarray], held_out: WordSequences, data: RandomDatasetGenerator) -> tuple[dict, dict]:
    """
    Train the baseline and the MTP model on the same batches, printing held-out accuracy as they go.

    Returns
    -------
    the models, and their accuracy per step ahead at each of history["step"]
    """
    models, history = {}, dict(step=[], baseline=[], MTP=[])
    for label, steps in (("baseline", 1), ("MTP", NUM_FUTURE_STEPS)):
        network, embedding, positions, generator = build_network(steps)
        loss = MultiStepLossWrapper(SparseCrossEntropyLoss, steps, decay=LOSS_DECAY)
        models[label] = (network, embedding, positions, generator, loss, Adam(LEARNING_RATE), steps)
        print(f"{label}: {network.num_parameters} parameters, {generator.num_blocks} main blocks, {steps - 1} depths")

    header = "  ".join(f"t+{m} MTP" for m in range(2, NUM_FUTURE_STEPS + 1))
    print(f"\n{'step':>6s}  {'next token, baseline':>20s}  {'next token, MTP':>15s}  {header}")
    for step in range(1, TRAIN_STEPS + 1):
        tokens = draw_sequences(data, BATCH_SIZE, words)[1].tokens
        for network, _, _, _, loss, optimizer, steps in models.values():
            train_step(network, loss, optimizer, tokens, steps)
        if step % EVALUATE_EVERY == 0:
            baseline = step_accuracy(models["baseline"][0], held_out, 1)
            mtp = step_accuracy(models["MTP"][0], held_out, NUM_FUTURE_STEPS)
            ahead = "  ".join(f"{value:7.3f}" for value in mtp[1:])
            print(f"{step:6d}  {baseline[0]:20.3f}  {mtp[0]:15.3f}  {ahead}")
            for name, value in (("step", step), ("baseline", baseline), ("MTP", mtp)):
                history[name].append(value)
    return models, history


def show_generation(model: tuple, words: list[np.ndarray], data: RandomDatasetGenerator) -> None:
    """Greedy generation from word-aligned prompts, plain and speculative."""
    network, embedding, positions, generator, *_ = model
    network.eval()
    prompt_tokens = draw_sequences(data, NUM_PROMPTS, words)[1].tokens[:, :PROMPT_LENGTH]
    prompt = positions.forward(embedding.forward(prompt_tokens))

    def greedy(logits, temperature, sample_rng):
        return np.argmax(logits, axis=-1)

    def feedback(tokens, step):
        return embedding.forward(tokens) + positions.pos_table[PROMPT_LENGTH + step]

    plain = generator.generate(prompt, NUM_GENERATED, greedy, feedback)
    speculative = generator.generate_speculative(prompt, NUM_GENERATED, greedy, feedback)

    print("\ngreedy generation from the MTP model; '|' ends the prompt")
    for row in range(NUM_PROMPTS):
        given = to_text(prompt_tokens[row])
        drawn = to_text(plain["samples"][row])
        whole = np.concatenate([prompt_tokens[row], plain["samples"][row]])
        print(f"  {given} | {drawn}    {'dictionary words' if parses(whole, words) else 'not dictionary words'}")
    print(
        f"generate_speculative gives the same tokens: {np.array_equal(plain['samples'], speculative['samples'])}; "
        f"drafts kept {speculative['accepted']}/{speculative['drafted']}, "
        f"{speculative['rounds'] + 1} main-block passes instead of {NUM_GENERATED}"
    )
    print(f"largest difference between cached decoding and the training forward: {plain['cache_difference']:.1e}")


def predict(network: Network, context: list, steps: int) -> tuple[np.ndarray, list]:
    """
    The next token and the depths' drafts after context.

    Depth m reads the token drafted at step m - 1 as its peek input, so the drafts form a chain: each is appended and
    the network runs again. The last pass, over the context and every draft, holds all steps' logits at the last
    context position; earlier passes are causal prefixes of it.

    Returns
    -------
    (steps, alphabet) probabilities from that last pass, and the greedy token of each step
    """
    sequence = list(context)
    for m in range(1, steps):
        output = by_step(network.forward(np.array([sequence])), steps)[0, len(context) - 1, m - 1]
        sequence.append(int(np.argmax(output)))
    probabilities = softmax(by_step(network.forward(np.array([sequence])), steps)[0, len(context) - 1])
    return probabilities, [int(token) for token in np.argmax(probabilities, axis=-1)]


def plot_drafts(probabilities: np.ndarray, context: list) -> Figure:
    """Each step's distribution over the alphabet, its likeliest letter outlined."""
    steps = len(probabilities)
    figure, axis = plt.subplots(figsize=(min(3 + 1.1 * ALPHABET, FULL_WIDTH), 1.4 + 0.7 * steps))
    image = axis.imshow(probabilities, cmap="Greens", vmin=0.0, vmax=1.0, aspect="auto")
    for m, letter in np.ndindex(probabilities.shape):
        value = probabilities[m, letter]
        axis.text(letter, m, f"{value:.2f}", ha="center", va="center", color="white" if value > 0.6 else "black")
    for m, best in enumerate(probabilities.argmax(axis=1)):
        axis.add_patch(plt.Rectangle((best - 0.5, m - 0.5), 1, 1, fill=False, edgecolor="black", linewidth=1.5))
    axis.set_xticks(range(ALPHABET), list(LETTERS[:ALPHABET]))
    axis.set_yticks(range(steps), ["next, main head"] + [f"{m} ahead, depth {m - 1}" for m in range(2, steps + 1)])
    axis.set_title(f"after \"{to_text(context)}\"; outlined: the likeliest letter")
    colour_scale(figure, image, axis, "probability")
    return figure


def plot_training(history: dict) -> Figure:
    figure, axis = plt.subplots(figsize=(10, 5))
    axis.plot(history["step"], [scores[0] for scores in history["baseline"]], "k--", label="next token, baseline")
    for m, scores in enumerate(zip(*history["MTP"]), start=1):
        axis.plot(history["step"], scores, marker=".", label="next token, MTP" if m == 1 else f"{m} ahead, MTP")
    axis.set(xlabel="step", ylabel="held-out accuracy", ylim=(0, 1.03), title="Positions whose future is determined")
    axis.legend()
    figure.tight_layout()
    return figure


def true_token_probability(network: Network, tokens: np.ndarray, num_future_steps: int) -> np.ndarray:
    """(count, sequence, steps) probability each step gave the token that came; nan past the end."""
    network.eval()
    probabilities = softmax(by_step(network.forward(tokens), num_future_steps))
    given = np.full(probabilities.shape[:3], np.nan)
    for m in range(1, num_future_steps + 1):
        given[:, :-m, m - 1] = np.take_along_axis(probabilities[:, :-m, m - 1], tokens[:, m:, None], axis=-1)[..., 0]
    return given


def plot_by_letter(network: Network, held_out: WordSequences, num_future_steps: int) -> Figure:
    """Accuracy, and the mean largest probability, by position within the word and steps ahead."""
    tokens, _, letter = held_out
    network.eval()
    probabilities = softmax(by_step(network.forward(tokens), num_future_steps))
    letters = np.arange(LONGEST_WORD)
    accuracy, certainty = (np.full((LONGEST_WORD, num_future_steps), np.nan) for _ in range(2))
    for m in range(1, num_future_steps + 1):
        correct = probabilities[:, :-m, m - 1].argmax(axis=-1) == tokens[:, m:]
        largest = probabilities[:, :-m, m - 1].max(axis=-1)
        for row in letters:
            members = letter[:, :-m] == row
            accuracy[row, m - 1], certainty[row, m - 1] = correct[members].mean(), largest[members].mean()
    figure, axes = plt.subplots(1, 2, figsize=(12, 5))
    for axis, table, title in zip(axes, (accuracy, certainty), ("accuracy", "largest probability")):
        image = axis.imshow(table, cmap="Greens", vmin=0, vmax=1, aspect="auto")
        for row, column in np.ndindex(table.shape):
            axis.text(column, row, f"{table[row, column]:.2f}", ha="center", va="center",
                      color="white" if table[row, column] > 0.6 else "black")
        axis.set_xticks(range(num_future_steps), [f"{m} ahead" for m in range(1, num_future_steps + 1)])
        axis.set_yticks(letters, [f"on letter {row + 1}" for row in letters])
        axis.set_title(title)
    figure.suptitle("Standing on each letter of a word; words have 4 to 6 letters")
    colour_scale(figure, image, axes, "accuracy or probability")
    return figure


def plot_sequence(network: Network, held_out: WordSequences, num_future_steps: int, row: int = 0) -> Figure:
    """One sequence: under each letter, the probability every head gave it from where that head stood."""
    given = true_token_probability(network, held_out.tokens[row:row + 1], num_future_steps)[0]
    arrived = np.full((num_future_steps, SEQUENCE_LENGTH), np.nan)
    for m in range(1, num_future_steps + 1):
        arrived[m - 1, m:] = given[:-m, m - 1]
    figure, axis = plt.subplots(figsize=(FULL_WIDTH, 0.7 * num_future_steps + 1.4))
    image = axis.imshow(arrived, cmap="Greens", vmin=0, vmax=1, aspect="auto")
    for start in np.flatnonzero(held_out.letter[row] == 0):
        axis.axvline(start - 0.5, color="black", linewidth=1.2)
    axis.set_xticks(range(SEQUENCE_LENGTH), [LETTERS[token] for token in held_out.tokens[row]], family="monospace")
    axis.set_yticks(range(num_future_steps), [f"{m} letter{'s' if m > 1 else ''} before" for m in range(1, num_future_steps + 1)])
    axis.set_title("probability given to each letter, from 1 to 3 letters before it; lines mark where words start")
    colour_scale(figure, image, axis, "probability")
    return figure


def main():
    assert PROMPT_LENGTH + NUM_GENERATED - 1 <= SEQUENCE_LENGTH, "generation would run past the position table"
    seed_layers(SEED)
    data = RandomDatasetGenerator(random_seed=SEED)
    words, held_out = draw_sequences(data, NUM_HELD_OUT)
    print("dictionary: " + " ".join(to_text(word) for word in words))
    for m in range(1, NUM_FUTURE_STEPS + 1):
        print(f"positions whose token {m} ahead is predictable: {predictable(held_out.occurrence, held_out.letter, m).mean():.2f}")
    print()

    models, history = train_both(words, held_out, data)
    show_generation(models["MTP"], words, data)

    network = models["MTP"][0]
    context = [int(token) for token in held_out.tokens[0, :PROMPT_LENGTH]]
    show_figures("multi_token_prediction", {
        "training": plot_training(history),
        "by_letter": plot_by_letter(network, held_out, NUM_FUTURE_STEPS),
        "sequence": plot_sequence(network, held_out, NUM_FUTURE_STEPS),
        "drafts": plot_drafts(predict(network, context, NUM_FUTURE_STEPS)[0], context),
    })


if __name__ == "__main__":
    main()
