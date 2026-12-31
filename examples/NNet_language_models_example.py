"""
The same small language model built from every causal layer: what changes when only the way of looking back does?

    TextEmbedding -> SinusoidEmbedding -> CausalGeneratorBlock(NUM_BLOCKS CausalBlocks around a mechanism, linear head)

Task: predict the next token of stories written from the generators' lexicon. One subject carries out the steps of a
routine, a sentence each: "this clever goat finds a seed by the stable at noon. this clever goat digs a hole ...". The
stories' rules are known, so every word is known to be one of
    subject, first time : anyone's guess
    subject, again : settled by the sentence before; held-out subjects never occur in training, so it must be copied
    next step : settled by the last step, a sentence back
    rest of the step : settled by the words just before
    place and time : a draw among a few phrases
and the best possible score on each, a perfect reader's, can be worked out.

Mechanisms, each in a stack of the same width, heads and blocks
    multi-head : every earlier token, by likeness. MultiScaleWindowDecoderAttention whose windows all span the text
    multi-scale window : by likeness, each group of heads within a window twice as long as the last
    latent : every earlier token, by likeness, keys and values squeezed through one small latent
    windowed latent : the same, but only within fixed blocks of WINDOW tokens
    linear : running averages of the past, one per kernel feature, of fixed size however long the text
    spectre : a filter over all earlier positions, chosen by an average of what was read
    spectre latent : spectre whose filter and values both come from small latents
    fda : a filter again, made of a few smooth frequency bands
    fdma : fda whose heads work on whole, halves, quarters and eighths of the text

Figures
    learning : held-out loss and accuracy during training; the dotted line is the perfect reader
    roles : accuracy by what it takes to know the word
    reach : how much a prediction moves when one earlier token is hidden, by how far back that token is
    map : the same for one story, every token against every prediction
    evidence : which earlier tokens one prediction rests on
    writing : each model's continuation of one opening; green is what the story's rules ask for, red breaks them
    judged : how often the continuations keep the subject and the routine

Run: python NNet_language_models_example.py
"""
import time
from dataclasses import dataclass
from math import gcd
from typing import Callable, NamedTuple, Optional

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from numpy.typing import NDArray

from example_utilities import seed_layers, show_figures
from polyergalio.encoders.text_encoders import TextProcessor
from polyergalio.generators import RandomDatasetGenerator
from polyergalio.generators.lexicon import LEXICON, Lexicon
from polyergalio.generators.text_tasks import build_text_processor
from polyergalio.models.activations import softmax
from polyergalio.models.configs import (
    CausalBlockConfig,
    FDADecoderConfig,
    FDMADecoderConfig,
    FullyConnectedConfig,
    LatentDecoderAttentionConfig,
    LinearDecoderAttentionConfig,
    MultiScaleWindowDecoderAttentionConfig,
    SpectreDecoderAttentionConfig,
    SpectreLatentDecoderAttentionConfig,
    WindowedLatentDecoderAttentionConfig,
)
from polyergalio.models.layers.attention.attention_configs import CausalDecoderConfig
from polyergalio.models.layers.embedding.embedding import TextEmbedding
from polyergalio.models.layers.embedding.positional import SinusoidEmbedding
from polyergalio.models.layers.basic_layers import Layer
from polyergalio.models.layers.model_heads.causal_generator import CausalGeneratorBlock
from polyergalio.models.model_loss import SparseCrossEntropyLoss
from polyergalio.models.network import Network
from polyergalio.models.optimizers import Adam
from polyergalio.visuals.explanation_visuals import plot_token_scores
from polyergalio.visuals.figure_utils import colour_scale, shared_legend

SEED = 0

NUM_THEMES = 4
WORDS_PER_CLASS = 8
NUM_STORIES = 4000
NUM_HELD_OUT = 200
VOCABULARY = 1000
SEQUENCE_LENGTH = 64

HIDDEN_DIMENSION = 64
NUM_HEADS = 4
NUM_BLOCKS = 2

KV_RANK = 32
WINDOW = 16
NUM_BANDS = 16
CHUNK_SIZE = 8

TRAIN_STEPS = 500
BATCH_SIZE = 32
LEARNING_RATE = 3e-3
READOUTS = 10

TEMPERATURE = 0.7
REACH_STORIES = 6
JUDGED_STORIES = 48

MECHANISMS = ("multi-head", "multi-scale window", "latent", "windowed latent", "linear", "spectre", "spectre latent", "fda",
              "fdma")
FIRST, AGAIN, NEXT, REST, CHANCE = "subject, first time", "subject, again", "next step", "rest of the step", "place and time"
ROLES = (FIRST, AGAIN, NEXT, REST, CHANCE)


# -------------    model    ---------------------------------------------------
def attention_config(mechanism: str) -> CausalDecoderConfig:
    """
    Settings of one causal layer, reading HIDDEN_DIMENSION features with NUM_HEADS heads.

    Parameters
    ----------
    mechanism : one of MECHANISMS
    """
    shared = dict(hidden_dimension=HIDDEN_DIMENSION, num_heads=NUM_HEADS)
    windowed = dict(**shared, sequence_length=SEQUENCE_LENGTH, chunk_size=CHUNK_SIZE)
    groups = gcd(NUM_HEADS, 4)
    configs = {
        "multi-head": MultiScaleWindowDecoderAttentionConfig(
            **shared, window_size=SEQUENCE_LENGTH, head_windows=[SEQUENCE_LENGTH] * NUM_HEADS
        ),
        "multi-scale window": MultiScaleWindowDecoderAttentionConfig(**shared, window_size=WINDOW, num_groups=groups),
        "latent": LatentDecoderAttentionConfig(**shared, kv_rank=KV_RANK),
        "windowed latent": WindowedLatentDecoderAttentionConfig(**shared, kv_rank=KV_RANK, window_size=WINDOW),
        "linear": LinearDecoderAttentionConfig(**shared),
        "spectre": SpectreDecoderAttentionConfig(**windowed),
        "spectre latent": SpectreLatentDecoderAttentionConfig(**windowed, query_rank=KV_RANK),
        "fda": FDADecoderConfig(**windowed, num_bands=NUM_BANDS),
        "fdma": FDMADecoderConfig(**windowed, subdivisions=(1, 2, 4, 8)[:groups], num_bands=NUM_BANDS),
    }
    return configs[mechanism]


def build_network(mechanism: str, vocabulary: int = VOCABULARY) -> Network:
    """Token and position embeddings, then NUM_BLOCKS blocks around the mechanism and a linear head over the vocabulary."""
    generator = CausalGeneratorBlock(
        block_configs=[CausalBlockConfig(attention_config=attention_config(mechanism))] * NUM_BLOCKS,
        head_config=FullyConnectedConfig(
            input_dimension=HIDDEN_DIMENSION, output_dimension=vocabulary, activation_type="linear", is_output=True
        ),
    )
    network = Network(name=mechanism, input_shape=(SEQUENCE_LENGTH,))
    tokens = network.connect(TextEmbedding(vocabulary, HIDDEN_DIMENSION), network.input, name="embedding")
    placed = network.connect(SinusoidEmbedding(SEQUENCE_LENGTH, HIDDEN_DIMENSION), tokens, name="positions")
    network.output = network.connect(generator, placed, name="generator")
    return network.recast(np.float32, np.complex64)


# -------------    stories    -------------------------------------------------
class Word(NamedTuple):
    """
    text : a word, or the full stop
    role : one of ROLES, or "" for the first step's first word and the punctuation
    chance : probability of this word under the story's rules, given everything before it
    best : probability of the likeliest word there
    """
    text: str
    role: str = ""
    chance: float = 1.0
    best: float = 1.0


def draw_phrase(options: tuple, chosen: str, role: str) -> list[Word]:
    """The chosen phrase word by word, when any of the options was equally likely."""
    alive, words = [option.split() for option in options], []
    for index, word in enumerate(chosen.split()):
        following = [option[index] if index < len(option) else "" for option in alive]
        words.append(Word(word, role, following.count(word) / len(following),
                          max(map(following.count, following)) / len(following)))
        alive = [option for option, name in zip(alive, following) if name == word]
    return words


def starting(options: tuple, text: str) -> str:
    """The longest option that text starts with, "" when none does."""
    return max((option for option in options if f"{text} ".startswith(f"{option} ")), key=len, default="")


def read_story(text: str, lexicon: Lexicon) -> list[Word]:
    """
    A story's words, read by its own rules.

    Raises
    ------
    ValueError when the text does not follow them
    """
    words, subject, steps = [], "", ()
    themes = tuple(lexicon.themes.values())
    agents = {agent: theme for theme in themes for agent in theme.agents}
    for number, sentence in enumerate(filter(None, text.split(". "))):
        sentence = sentence.rstrip(".")
        if number == 0:
            determiner, adjective, rest = sentence.split(" ", 2)
            agent = starting(tuple(agents), rest)
            subject, theme = f"{determiner} {adjective} {agent}", agents[agent]
            words += draw_phrase(lexicon.determiners, determiner, FIRST) + draw_phrase(lexicon.adjectives, adjective, FIRST)
            words += draw_phrase(tuple(agents), agent, FIRST)
        elif not sentence.startswith(subject):
            raise ValueError(f"the subject changed: {sentence}")
        else:
            words += [Word(word, AGAIN) for word in subject.split()]
        rest = sentence[len(subject) + 1:]
        if number == 0:
            openings = tuple(routine[0] for routine in theme.routines)
            step = starting(openings, rest)
            steps = theme.routines[openings.index(step)]
            opening, *others = draw_phrase(openings, step, REST)
            words += [opening._replace(role=""), *others]
        else:
            step = steps[number]
            opening, *others = step.split()
            words += [Word(opening, NEXT), *(Word(word, REST) for word in others)]
        place = starting(theme.places, rest[len(step) + 1:])
        adverb = rest[len(step) + len(place) + 2:]
        words += draw_phrase(theme.places, place, CHANCE) + draw_phrase(lexicon.adverbs, adverb, CHANCE) + [Word(".")]
    return words


def align(pieces: list[str], words: list[Word]) -> list[Word]:
    """The word behind each token; only the first token of a split word carries its chance."""
    aligned, index, built = [], 0, ""
    for piece in pieces:
        word, start = words[index], not built
        aligned.append(word if start else Word(word.text, word.role))
        built += piece.replace("\u2581", "")
        if built == word.text:
            index, built = index + 1, ""
    return aligned


@dataclass
class TokenStories:
    """
    tokens, targets, mask : (count, SEQUENCE_LENGTH) token ids, the token after each, and where there is one
    words : the word each target belongs to, None for training stories
    """
    tokens: NDArray
    targets: NDArray
    mask: NDArray
    words: Optional[list[list[Word]]] = None


@dataclass
class Corpus:
    """Everything the models share: the lexicon, the texts, their tokenizer and the tokenized stories."""
    lexicon: Lexicon
    texts: list[str]
    held_out_texts: list[str]
    processor: TextProcessor
    train: TokenStories
    held_out: TokenStories

    @property
    def vocabulary(self) -> int:
        return self.processor.vocab_size

    def pieces(self, tokens) -> list[str]:
        return [self.processor.tokenizer.id_to_piece(int(token)) for token in tokens]


def draw_corpus(data: RandomDatasetGenerator) -> Corpus:
    """NUM_STORIES stories to train on, and NUM_HELD_OUT whose subjects are in none of them."""
    texts, _, meta = data.generate(
        "text", corpus="stories", num_samples=NUM_STORIES, num_held_out=NUM_HELD_OUT, max_parts=1, num_themes=NUM_THEMES,
        words_per_class=WORDS_PER_CLASS, verbose=False,
    )
    processor = build_text_processor(texts, VOCABULARY, SEQUENCE_LENGTH)
    lexicon = LEXICON.limit(NUM_THEMES, WORDS_PER_CLASS)

    def encode(stories: list[str]) -> TokenStories:
        tokens, targets, batch = data.generate("text", text_task="next_token", texts=stories, processor=processor, verbose=False)
        return TokenStories(tokens, targets, batch["target_mask"])

    corpus = Corpus(lexicon, texts, meta["held_out"], processor, encode(texts), encode(meta["held_out"]))
    special = {processor.special.SEP, processor.special.PAD}
    corpus.held_out.words = []
    for row, text in zip(corpus.held_out.targets, corpus.held_out_texts):
        real = [token for token in row if int(token) not in special]
        found = align(corpus.pieces(real), read_story(text, lexicon))
        corpus.held_out.words.append(found + [Word("")] * (SEQUENCE_LENGTH - len(found)))
    return corpus


def role_table(words: list[list[Word]]) -> NDArray:
    return np.array([[word.role for word in row] for row in words])


def word_mask(stories: TokenStories) -> NDArray:
    """Where the next token is a word or a full stop, and not the end marker or padding."""
    return np.array([[bool(word.text) for word in row] for row in stories.words])


def perfect_reader(stories: TokenStories) -> dict:
    """The loss, the accuracy and the accuracy per role of a reader who knows the rules of the stories."""
    chance, best = (np.array([[getattr(word, name) for word in row] for row in stories.words]) for name in ("chance", "best"))
    roles = role_table(stories.words)
    return {
        "loss": float(-np.log(chance[stories.mask]).mean()),
        "accuracy": float(best[stories.mask].mean()),
        "roles": {role: float(best[roles == role].mean()) for role in ROLES},
    }


# -------------    training    ------------------------------------------------
@dataclass
class LanguageModel:
    """
    A trained network, its held-out "loss" and "accuracy" at each "step" of history, and its milliseconds per training
    step.
    """
    network: Network
    history: dict
    step_time: float

    def layer(self, name: str) -> Layer:
        return next(node.layer for node in self.network.nodes if node.name == name)

    def probabilities(self, tokens: NDArray, mask: Optional[NDArray] = None) -> NDArray:
        """(rows, length, vocabulary) next-token probabilities; tokens where mask is False are not read by later ones."""
        self.network.eval()
        return softmax(self.network.forward(tokens, mask=np.ones(tokens.shape) if mask is None else mask))


def evaluate(network: Network, stories: TokenStories) -> tuple[float, float]:
    """Held-out loss and accuracy."""
    network.eval()
    logits = network.forward(stories.tokens)
    loss = SparseCrossEntropyLoss().forward(logits, stories.targets, stories.mask)
    network.train()
    return float(loss), float((logits.argmax(axis=-1) == stories.targets)[stories.mask].mean())


def train(mechanism: str, corpus: Corpus, seed: int = SEED, readout: Optional[Callable] = None) -> LanguageModel:
    """
    Fit one model; every mechanism sees the same batches.

    Parameters
    ----------
    readout : called with the step after each of the READOUTS evaluations
    """
    seed_layers(seed)
    order = np.random.default_rng(seed)
    network = build_network(mechanism, corpus.vocabulary)
    loss, optimizer = SparseCrossEntropyLoss(), Adam(LEARNING_RATE)
    history, spent = {"step": [], "loss": [], "accuracy": []}, 0.0
    for step in range(1, TRAIN_STEPS + 1):
        rows = order.integers(len(corpus.train.tokens), size=BATCH_SIZE)
        started = time.perf_counter()
        network.zero_gradients()
        loss.forward(network.forward(corpus.train.tokens[rows]), corpus.train.targets[rows], corpus.train.mask[rows])
        network.backward(loss.backward())
        optimizer.step(network)
        spent += time.perf_counter() - started
        if step % max(1, TRAIN_STEPS // READOUTS) == 0 or step == TRAIN_STEPS:
            for name, value in zip(history, (step, *evaluate(network, corpus.held_out))):
                history[name].append(value)
            if readout:
                readout(step)
    network.eval()
    return LanguageModel(network, history, 1e3 * spent / TRAIN_STEPS)


def accuracy_by_role(model: LanguageModel, stories: TokenStories) -> dict[str, float]:
    correct = model.probabilities(stories.tokens).argmax(axis=-1) == stories.targets
    roles = role_table(stories.words)
    return {role: float(correct[roles == role].mean()) for role in ROLES}


# -------------    looking inside    ------------------------------------------
def hidden_token_effect(model: LanguageModel, tokens: NDArray, scored: NDArray) -> NDArray:
    """
    How much each prediction moves when each earlier token is hidden from it.

    Parameters
    ----------
    tokens : (length,) one story
    scored : (length,) the predictions to measure, see word_mask; the others are left at 0

    Returns
    -------
    (length, length) predictions by hidden tokens: the share of probability that changes hands, 0 to 1. The token a
    prediction stands on is not hidden from it, so the diagonal is 0
    """
    length = len(tokens)
    visible = np.ones((length + 1, length))
    visible[np.arange(length), np.arange(length)] = 0.0
    probabilities = model.probabilities(np.repeat(tokens[None], length + 1, axis=0), visible)
    moved = 0.5 * np.abs(probabilities[:-1] - probabilities[-1]).sum(axis=-1).T
    return np.tril(moved, k=-1) * scored[:, None]


def reach(model: LanguageModel, stories: TokenStories, count: int = REACH_STORIES) -> NDArray:
    """(SEQUENCE_LENGTH - 1,) mean effect of hiding a token, by how many tokens back it is, starting with 1."""
    scored = word_mask(stories)[:count]
    effects = sum(hidden_token_effect(model, tokens, mask) for tokens, mask in zip(stories.tokens[:count], scored))
    distances = range(1, SEQUENCE_LENGTH)
    return np.array([np.diagonal(effects, -distance).sum() / max(scored[:, distance:].sum(), 1) for distance in distances])


def token_evidence(model: LanguageModel, tokens: NDArray, position: int) -> tuple[NDArray, NDArray]:
    """
    What the prediction made at position rests on.

    Returns
    -------
    (position,) fall in the true next token's probability when each earlier token is hidden, and the (vocabulary,)
    probabilities with everything in view
    """
    context = np.repeat(tokens[None], position + 1, axis=0)
    visible = np.ones(context.shape)
    visible[np.arange(position), np.arange(position)] = 0.0
    probabilities = model.probabilities(context, visible)[:, position]
    truth = tokens[position + 1]
    return probabilities[-1, truth] - probabilities[:-1, truth], probabilities[-1]


# -------------    writing    -------------------------------------------------
def write(model: LanguageModel, corpus: Corpus, prompt: NDArray, temperature: float = TEMPERATURE, seed: int = SEED) -> dict:
    """
    Continue prompts of one length to the end of the story, or to the last token but one of the window, where the
    training stories were cut.

    Parameters
    ----------
    prompt : (count, length) token ids
    temperature : 0 always takes the likeliest token

    Returns
    -------
    CausalGeneratorBlock.generate's result, with the whole stories in "tokens" and the milliseconds per token in "token_time"
    """
    embedding, positions, generator = (model.layer(name) for name in ("embedding", "positions", "generator"))
    length = prompt.shape[1]
    end = corpus.processor.special.SEP
    barred = [token for token in range(corpus.processor.tokenizer.special_tokens.TOKEN_OFFSET) if token != end]

    def sample(logits: NDArray, warmth: float, rng: np.random.Generator) -> NDArray:
        logits = logits.astype(float)
        logits[:, barred] = -np.inf
        if warmth > 0:
            logits = logits / warmth + rng.gumbel(size=logits.shape)
        return logits.argmax(axis=-1)

    def feedback(tokens: NDArray, step: int) -> NDArray:
        return (embedding.forward(tokens) + positions.pos_table[length + step]).astype(np.float32)

    model.network.eval()
    opening = positions.forward(embedding.forward(prompt)).astype(np.float32)
    started = time.perf_counter()
    result = generator.generate(opening, SEQUENCE_LENGTH - 1 - length, sample, feedback,
                                stop=lambda tokens, step: tokens == end, temperature=temperature,
                                rng=np.random.default_rng(seed), check_cache=False)
    result["token_time"] = 1e3 * (time.perf_counter() - started) / result["samples"].shape[1]
    finished = np.arange(result["samples"].shape[1]) >= result["lengths"][:, None]
    result["tokens"] = np.concatenate([prompt, np.where(finished, end, result["samples"])], axis=1)
    return result


def opening_length(corpus: Corpus, tokens: NDArray) -> int:
    """Tokens up to the end of the first sentence."""
    return corpus.pieces(tokens).index(".") + 1


def judge(text: str, lexicon: Lexicon) -> list[tuple[str, Optional[bool], str]]:
    """
    Every word of a written story against the rules its first sentence set.

    Returns
    -------
    (word, whether it is right or None where the rules leave it open, "subject", "step", "place" or "")
    """
    themes = tuple(lexicon.themes.values())
    sentences = [sentence.rstrip(".") for sentence in filter(None, text.split(". "))]
    first = sentences[0].split()
    agents = {agent: theme for theme in themes for agent in theme.agents}
    agent = starting(tuple(agents), " ".join(first[2:]))
    theme, subject = agents[agent], [*first[:2], *agent.split()]
    opening = " ".join(first[len(subject):])
    steps = next(routine for routine in theme.routines if opening.startswith(routine[0]))
    judged = [(word, None, "") for word in first]
    for number, sentence in enumerate(sentences[1:], start=1):
        words = sentence.split()
        judged.append((".", None, ""))
        judged += [(word, word == wanted, "subject") for word, wanted in zip(words, subject)]
        step = steps[number].split() if number < len(steps) else []
        rest = words[len(subject):]
        judged += [(word, word == wanted, "step") for word, wanted in zip(rest, step)]
        tail = rest[len(step):]
        known = any(place.startswith(" ".join(tail[:len(place.split())])) for place in theme.places) if tail else True
        judged += [(word, known, "place") for word in tail]
    return judged


def decode(corpus: Corpus, tokens: NDArray) -> str:
    return corpus.processor.tokenizer.decode([int(token) for token in tokens])


def writing_scores(model: LanguageModel, corpus: Corpus, count: int = JUDGED_STORIES) -> dict[str, float]:
    """Share of written words that keep to the subject, the routine and the theme's places, over held-out openings."""
    lengths: dict[int, list] = {}
    for tokens in corpus.held_out.tokens[:count]:
        size = opening_length(corpus, tokens)
        lengths.setdefault(size, []).append(tokens[:size])
    verdicts = {"subject": [], "step": [], "place": []}
    for prompts in lengths.values():
        for tokens in write(model, corpus, np.array(prompts))["tokens"]:
            for _, right, part in judge(decode(corpus, tokens), corpus.lexicon):
                if part:
                    verdicts[part].append(right)
    return {part: float(np.mean(values)) if values else 0.0 for part, values in verdicts.items()}


def numbers_held(state) -> int:
    """How many numbers a decoding state holds, padding of preallocated buffers included."""
    if isinstance(state, np.ndarray):
        return state.size
    if isinstance(state, dict):
        return sum(numbers_held(value) for value in state.values())
    if isinstance(state, (list, tuple)):
        return sum(numbers_held(value) for value in state)
    return numbers_held(vars(state)) if hasattr(state, "__dict__") else 0


def cost(model: LanguageModel, corpus: Corpus) -> dict[str, float]:
    """Size, time and memory of one model; writing is measured on a single story."""
    prompt = corpus.held_out.tokens[:1, :opening_length(corpus, corpus.held_out.tokens[0])]
    token_time = min(write(model, corpus, prompt)["token_time"] for _ in range(3))
    generator = model.layer("generator")
    return {
        "parameters": model.network.num_parameters,
        "in the mechanism": sum(block.attention.num_parameters for block in generator.blocks),
        "ms per training step": model.step_time,
        "ms per written token": token_time,
        "numbers kept while writing": numbers_held([block.get_decode_state() for block in generator.blocks]),
    }


# -------------    figures    -------------------------------------------------
def colors(names) -> dict[str, tuple]:
    """A colour per mechanism that stays the same whichever are shown."""
    return {name: plt.get_cmap("tab10")(MECHANISMS.index(name)) for name in names}


def plot_learning(models: dict[str, LanguageModel], perfect: dict) -> Figure:
    figure, axes = plt.subplots(1, 2, figsize=(12, 5.6))
    for axis, measure in zip(axes, ("loss", "accuracy")):
        for name, color in colors(models).items():
            axis.plot(models[name].history["step"], models[name].history[measure], marker=".", label=name, color=color)
        axis.axhline(perfect[measure], color="black", linestyle=":", label="perfect reader")
        axis.set(xlabel="training step", title=f"held-out {measure}")
    axes[0].set_yscale("log")
    shared_legend(figure, columns=4)
    return figure


def plot_roles(table: dict[str, dict[str, float]], best: dict[str, float]) -> Figure:
    """Accuracy per mechanism and role, the perfect reader's in the last row."""
    rows = {**table, "perfect reader": best}
    values = np.array([[row[role] for role in ROLES] for row in rows.values()])
    figure, axis = plt.subplots(figsize=(12, 0.5 * len(rows) + 1.2))
    image = axis.imshow(values, cmap="Greens", vmin=0, vmax=1, aspect="auto")
    for row, column in np.ndindex(values.shape):
        axis.text(column, row, f"{values[row, column]:.2f}", ha="center", va="center",
                  color="white" if values[row, column] > 0.6 else "black")
    axis.axhline(len(table) - 0.5, color="black", linewidth=1)
    axis.set_xticks(range(len(ROLES)), ROLES)
    axis.set_yticks(range(len(rows)), list(rows))
    axis.xaxis.tick_top()
    axis.tick_params(length=0)
    colour_scale(figure, image, axis, "accuracy")
    return figure


def plot_reach(curves: dict[str, NDArray]) -> Figure:
    figure, axis = plt.subplots(figsize=(12, 6))
    for name, color in colors(curves).items():
        axis.plot(range(1, len(curves[name]) + 1), curves[name], label=name, color=color, linewidth=1.3)
    axis.set_yscale("symlog", linthresh=1e-3)
    axis.set(xlabel="tokens back", ylabel="share of the prediction that moves", xlim=(1, SEQUENCE_LENGTH - 3), ylim=(0, None))
    axis.legend(ncols=2)
    figure.tight_layout()
    return figure


def plot_maps(effects: dict[str, NDArray], sentence_ends: NDArray) -> Figure:
    """Every prediction (down) against every hidden token (across), one panel per mechanism."""
    columns = min(3, len(effects))
    rows = -(-len(effects) // columns)
    figure, axes = plt.subplots(rows, columns, figsize=(12, 12.4 / max(columns, 3) * rows + 0.3), squeeze=False)
    for axis in axes.flat[len(effects):]:
        axis.axis("off")
    for axis, (name, effect) in zip(axes.flat, effects.items()):
        image = axis.imshow(np.sqrt(effect), cmap="Greens", vmin=0, vmax=1)
        for end in sentence_ends:
            axis.axhline(end + 0.5, color="gray", linewidth=0.4)
            axis.axvline(end + 0.5, color="gray", linewidth=0.4)
        axis.set_title(name, fontsize=12)
        axis.set_xticks([])
        axis.set_yticks([])
    for axis in axes[-1]:
        axis.set_xlabel("hidden token")
    for axis in axes[:, 0]:
        axis.set_ylabel("prediction made at")
    bar = figure.colorbar(image, ax=axes.ravel().tolist(), fraction=0.015, pad=0.02, label="movement when the token is hidden")
    bar.set_ticks(np.sqrt([0, 0.1, 0.25, 0.5, 1]), labels=["0", "0.1", "0.25", "0.5", "1"])
    return figure


def tokenize(corpus: Corpus, text: str) -> NDArray:
    """(length,) token ids of the start of a story, ready to be continued."""
    encoded = corpus.processor.encode([text])
    real = encoded[corpus.processor.target][0][encoded[f"{corpus.processor.target}_attention_mask"][0].astype(bool)]
    return real[:-1]


def plot_evidence(models: dict[str, LanguageModel], corpus: Corpus, tokens: NDArray, position: int) -> Figure:
    """The words before one prediction, shaded per model by how much the right answer needs them."""
    shown, answer = corpus.pieces(tokens[1:position + 1]), corpus.pieces([tokens[position + 1]])[0].strip("\u2581")
    rows, titles = [], []
    for name, model in models.items():
        evidence, probabilities = token_evidence(model, tokens, position)
        guess = corpus.pieces([probabilities.argmax()])[0].strip("\u2581")
        rows.append([*evidence[1:], 0.0])
        titles.append(f"{name}: gives \"{answer}\" {probabilities[tokens[position + 1]]:.0%}" + ("" if guess == answer else f", prefers \"{guess}\""))
    return plot_token_scores([shown] * len(rows), rows, titles, limit=1.0, line_width=115, score_label="need for this word")


def plot_writing(stories: dict[str, str], lexicon: Lexicon) -> Figure:
    """Written stories with right words green, wrong ones red and free ones plain."""
    rows, scores = [], []
    for text in stories.values():
        judged = judge(text, lexicon)
        rows.append([word for word, _, _ in judged])
        scores.append([0.0 if right is None or (right and part == "place") else 1.0 if right else -1.0 for _, right, part in judged])
    return plot_token_scores(rows, scores, list(stories), limit=1.6, line_width=115)


def plot_scores(table: dict[str, dict[str, float]], title: str = "") -> Figure:
    """Grouped bars, one group per mechanism."""
    parts = list(next(iter(table.values())))
    figure, axis = plt.subplots(figsize=(12, 4.8))
    width = 0.8 / len(parts)
    for index, part in enumerate(parts):
        axis.bar(np.arange(len(table)) + (index - (len(parts) - 1) / 2) * width, [row[part] for row in table.values()], width,
                 label=part, color=("#118ab2", "#06d6a0", "#ffd166")[index % 3])
    axis.set_xticks(range(len(table)), list(table))
    axis.set(ylim=(0, 1.05), ylabel="words that fit", title=title)
    axis.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=len(parts), frameon=False)
    figure.tight_layout()
    return figure


def main():
    corpus = draw_corpus(RandomDatasetGenerator(random_seed=SEED))
    print(f"{len(corpus.texts)} stories, {corpus.vocabulary} tokens\n  {corpus.held_out_texts[0]}\n")
    perfect = perfect_reader(corpus.held_out)

    models, roles, costs, judged = {}, {}, {}, {}
    for name in MECHANISMS:
        models[name] = train(name, corpus)
        roles[name] = accuracy_by_role(models[name], corpus.held_out)
        costs[name] = cost(models[name], corpus)
        judged[name] = writing_scores(models[name], corpus)
        print(f"{name:20s} loss {models[name].history['loss'][-1]:.3f}  accuracy {models[name].history['accuracy'][-1]:.3f}  "
              + "  ".join(f"{part} {value:.2f}" for part, value in judged[name].items())
              + f"  {costs[name]['parameters']} parameters, {costs[name]['ms per training step']:.0f} ms per step, "
                f"{costs[name]['ms per written token']:.1f} ms per written token, {costs[name]['numbers kept while writing']} numbers kept",
              flush=True)
    print(f"{'perfect reader':20s} loss {perfect['loss']:.3f}  accuracy {perfect['accuracy']:.3f}")

    story = corpus.held_out.tokens[0]
    step = next(index for index, word in enumerate(corpus.held_out.words[0]) if word.role == NEXT)
    opening = story[None, :opening_length(corpus, story)]
    show_figures("language_models", {
        "learning": plot_learning(models, perfect),
        "roles": plot_roles(roles, perfect["roles"]),
        "reach": plot_reach({name: reach(model, corpus.held_out) for name, model in models.items()}),
        "map": plot_maps({name: hidden_token_effect(model, story, word_mask(corpus.held_out)[0]) for name, model in models.items()},
                         np.flatnonzero(np.array(corpus.pieces(story)) == ".")),
        "evidence": plot_evidence(models, corpus, story, step),
        "writing": plot_writing({name: decode(corpus, write(model, corpus, opening)["tokens"][0]) for name, model in models.items()},
                                corpus.lexicon),
        "judged": plot_scores(judged),
    })


if __name__ == "__main__":
    main()
