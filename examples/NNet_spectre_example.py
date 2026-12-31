"""
Spectre encoder-decoder example on a synthetic text corpus, in three stages.

  1. Encoder, masked language modelling. TextProcessor (polyergalio.encoders)
     tokenizes and applies BERT-style cloze masking; a Spectre encoder block
     learns to fill the masks. The block also pools to a sentence vector.
  2. Decoder training. The encoder's layers are reused in a second network
     that adds a causal SpectreDecoderAttention block. The pooled sentence
     vector conditions the decoder, which is taught to reproduce the sentence
     one token ahead of itself (teacher forcing through ShiftRight).
  3. Generation. A sentence is encoded once, then tokens are sampled one at a
     time through the decoder's Prefix-FFT cache (prefill, then decode_step),
     checked against a full causal forward over the tokens it produced.

Sentences come from the generators' "text" task: a themed grammar over a few
hundred words. Held-out sentences are combinations of words never seen together
in training, so reconstructing them shows the sentence vector carries content
rather than memorised strings.

Figures
    training : loss and held-out accuracy of both stages
    themes : sentence vectors in two dimensions, coloured by the theme the generator drew each from. The model is
        never told the themes
    words : how often each kind of word survives the trip through the vector
    trace : generated sentences, each token shaded by the probability the decoder gave it
    blend : walking from one sentence's vector to another's, and what the decoder says on the way
    encoder_gate : which frequencies, and so which distances, the encoder's attention passes

Run: python NNet_spectre_example.py
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from example_utilities import seed_layers, show_figures, smooth
from polyergalio.encoders.text_encoders import TextProcessor
from polyergalio.generators import RandomDatasetGenerator
from polyergalio.generators.generator_utilities import token_accuracy
from polyergalio.generators.lexicon import LEXICON, Lexicon
from polyergalio.generators.text_tasks import build_text_processor
from polyergalio.models.activations import softmax
from polyergalio.models.constants import ClassificationTask
from polyergalio.models.layers.embedding.embedding import TextEmbedding
from polyergalio.models.layers.basic_layers import (
    DropoutLayer,
    FullyConnectedLayer,
    RMSNormLayer,
)
from polyergalio.models.layers.mixture.mixture_layers import PoolingLayer
from polyergalio.models.layers.operator_layers import LatentSum, MaskGather, ShiftRight
from polyergalio.models.layers.attention.spectre_layers import (
    SpectreAttention,
    SpectreDecoderAttention,
)
from polyergalio.models.model_loss import CrossEntropyLoss
from polyergalio.models.network import Network
from polyergalio.models.optimizers import Adam
from polyergalio.visuals.explanation_visuals import plot_spectral_gate, plot_token_scores
from polyergalio.visuals.figure_utils import colour_scale

CORPUS_SETTINGS = dict(corpus="sentences", max_parts=1, words_per_class=8)
NUM_TRAIN_TEXTS = 4000
NUM_HELD_OUT_TEXTS = 400
TARGET_VOCAB_SIZE = 1000
SEQUENCE_LENGTH = 32
HIDDEN_DIM = 64
FFN_HIDDEN = 128
NUM_HEADS = 4
MEMORY_TOKENS = 4
DROPOUT_PROB = 0.1
MASK_PROB = 0.25
BATCH_SIZE = 32
MLM_STEPS = 300
DECODER_STEPS = 2000
MLM_LEARNING_RATE = 3e-3
DECODER_LEARNING_RATE = 3e-3
NUM_SHOWN = 6
READOUTS = 10
BLEND_STEPS = 6

def draw_batch(data: RandomDatasetGenerator, processor: TextProcessor, texts: list[str], text_task: str) -> tuple:
    """(input ids, labels, masks) of BATCH_SIZE random texts under one of the generators' text tasks."""
    return data.generate("text", text_task=text_task, texts=texts, processor=processor, num_samples=BATCH_SIZE, verbose=False)


# -------------    networks    ------------------------------------------------
def build_encoder(vocab_size: int, padding_idx: int) -> Network:
    """
    TextEmbedding -> RoPE -> Spectre block -> [pooled, MLM head].

    Parameters
    ----------
    vocab_size : the tokenizer's fitted vocabulary size
    padding_idx : id whose embedding row is fixed at zero

    Returns
    -------
    Network whose output is the MLM head, (masked positions, vocab_size)
    """
    net = Network(name="spectre_encoder", input_shape=(SEQUENCE_LENGTH,))
    embedding = net.connect(
        TextEmbedding(vocab_size, HIDDEN_DIM, padding_idx=padding_idx),
        net.input,
        name="embedding",
    )
    prenorm = net.connect(RMSNormLayer(HIDDEN_DIM), embedding, name="prenorm")
    attention = net.connect(
        SpectreAttention(
            SEQUENCE_LENGTH,
            HIDDEN_DIM,
            num_heads=NUM_HEADS,
            memory_tokens=MEMORY_TOKENS,
            use_wrm=True,
        ),
        prenorm,
        name="attention",
    )
    ffn_1 = net.connect(
        FullyConnectedLayer(HIDDEN_DIM, FFN_HIDDEN, "swish"), attention, name="ffn_1"
    )
    ffn_2 = net.connect(
        FullyConnectedLayer(FFN_HIDDEN, HIDDEN_DIM, "swish"), ffn_1, name="ffn_2"
    )
    postnorm = net.connect(RMSNormLayer(HIDDEN_DIM), ffn_2, name="postnorm")
    dropped = net.connect(DropoutLayer(DROPOUT_PROB), postnorm, name="dropout")
    block_out = net.connect(LatentSum(), dropped, embedding, name="residual")

    net.connect(PoolingLayer(), block_out, name="pooled")
    gathered = net.connect(MaskGather(), block_out, name="mask_gather")
    net.output = net.connect(
        FullyConnectedLayer(
            HIDDEN_DIM, vocab_size, "linear", is_output=True, initialization_override="truncated_normal", initialization_kwargs={"std": 0.01}
        ),
        gathered,
        name="mlm_head",
    )
    return net


ENCODER_CHAIN = ("prenorm", "attention", "ffn_1", "ffn_2", "postnorm", "dropout")


def build_seq2seq(encoder: Network, vocab_size: int) -> Network:
    """
    The trained encoder's layers plus a causal decoder, in one graph.

    The encoder reads the sentence, and its pooled vector is projected and
    added to every decoder input. The decoder reads the same sentence shifted
    one position right, so position t sees only tokens before t plus the
    sentence vector, and predicts token t.

    Parameters
    ----------
    encoder : network from build_encoder; its layers are shared, not copied
    vocab_size : the tokenizer's fitted vocabulary size

    Returns
    -------
    Network whose output is (batch, sequence, vocab_size) logits
    """
    net = Network(name="spectre_seq2seq", input_shape=(SEQUENCE_LENGTH,))
    embedding = net.connect(encoder.node("embedding").layer, net.input, name="embedding")

    stream = embedding
    for name in ENCODER_CHAIN:
        stream = net.connect(encoder.node(name).layer, stream, name=name)
    block_out = net.connect(
        encoder.node("residual").layer, stream, embedding, name="residual"
    )
    pooled = net.connect(encoder.node("pooled").layer, block_out, name="pooled")

    shifted = net.connect(ShiftRight(HIDDEN_DIM), embedding, name="shift_right")
    latent = net.connect(
        FullyConnectedLayer(HIDDEN_DIM, HIDDEN_DIM, "linear"), pooled, name="latent_projection"
    )
    conditioned = net.connect(LatentSum(), shifted, latent, name="conditioned")

    prenorm = net.connect(RMSNormLayer(HIDDEN_DIM), conditioned, name="decoder_prenorm")
    attention = net.connect(
        SpectreDecoderAttention(
            SEQUENCE_LENGTH, HIDDEN_DIM, num_heads=NUM_HEADS, memory_tokens=MEMORY_TOKENS
        ),
        prenorm,
        name="decoder_attention",
    )
    ffn_1 = net.connect(
        FullyConnectedLayer(HIDDEN_DIM, FFN_HIDDEN, "swish"), attention, name="decoder_ffn_1"
    )
    ffn_2 = net.connect(
        FullyConnectedLayer(FFN_HIDDEN, HIDDEN_DIM, "swish"), ffn_1, name="decoder_ffn_2"
    )
    postnorm = net.connect(RMSNormLayer(HIDDEN_DIM), ffn_2, name="decoder_postnorm")
    dropped = net.connect(DropoutLayer(DROPOUT_PROB), postnorm, name="decoder_dropout")
    hidden = net.connect(LatentSum(), dropped, conditioned, name="decoder_residual")
    net.output = net.connect(
        FullyConnectedLayer(
            HIDDEN_DIM, vocab_size, "linear", is_output=True, initialization_override="truncated_normal", initialization_kwargs={"std": 0.01}
        ),
        hidden,
        name="lm_head",
    )
    return net


# -------------    stage 1: encoder MLM    ------------------------------------
def mlm_accuracy(net: Network, batch: dict) -> float:
    """Accuracy at masked positions of a cloze batch, with the network in eval mode."""
    net.eval()
    logits = net.forward(batch["input_ids"], mask=batch["attention_mask"], target_mask=batch["target_mask"])
    return token_accuracy(np.argmax(logits, axis=-1), batch["labels"][batch["target_mask"]])


def train_mlm(net: Network, processor: TextProcessor, texts: list[str], held_out: list[str], data: RandomDatasetGenerator) -> dict:
    """
    Masked language modelling with a fresh cloze distortion every step.

    Returns
    -------
    dict of the loss per step, and the held-out accuracy at each of `steps`
    """
    words = np.eye(processor.vocab_size)
    loss_fn = CrossEntropyLoss(task=ClassificationTask.MULTINOMIAL)
    optimizer = Adam(MLM_LEARNING_RATE)
    held_out_batch = processor.distort_batch(held_out, "cloze")
    history = dict(loss=[], steps=[], accuracy=[])
    every = max(1, MLM_STEPS // READOUTS)
    for step in range(MLM_STEPS + 1):
        if step % every == 0:
            history["steps"].append(step)
            history["accuracy"].append(mlm_accuracy(net, held_out_batch))
            print(f"step {step:4d}  masked tokens filled, held out: {history['accuracy'][-1]:.3f}")
        if step == MLM_STEPS:
            break
        net.train()
        ids, labels, batch = draw_batch(data, processor, texts, "cloze")
        net.zero_gradients()
        logits = net.forward(ids, mask=batch["attention_mask"], target_mask=batch["target_mask"])
        history["loss"].append(loss_fn(logits, words[labels[batch["target_mask"]]]))
        net.backward(loss_fn.backward())
        optimizer.step(net)
    return history


# -------------    stage 2: decoder training    -------------------------------
def encode_batch(processor: TextProcessor, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """[CLS] text [SEP] ids and their attention mask, padded to SEQUENCE_LENGTH."""
    encoded = processor.encode(texts)
    return encoded[processor.target], encoded[f"{processor.target}_attention_mask"]


def decoder_accuracy(net: Network, processor: TextProcessor, texts: list[str]) -> float:
    """Teacher-forced next-token accuracy over real positions, in eval mode."""
    ids, attention_mask = encode_batch(processor, texts)
    net.eval()
    logits = net.forward(ids, mask=attention_mask)
    return token_accuracy(np.argmax(logits, axis=-1), ids, attention_mask.astype(bool))


def train_decoder(net: Network, processor: TextProcessor, texts: list[str], held_out: list[str], data: RandomDatasetGenerator) -> dict:
    """
    Next-token training of the decoder through the sentence vector. The whole graph trains, so the encoder is
    fine-tuned by the decoder's gradient.

    Returns
    -------
    dict of the loss per step, and the held-out accuracy at each of `steps`
    """
    words = np.eye(processor.vocab_size)
    loss_fn = CrossEntropyLoss(task=ClassificationTask.MULTINOMIAL)
    optimizer = Adam(DECODER_LEARNING_RATE)
    history = dict(loss=[], steps=[], accuracy=[])
    every = max(1, DECODER_STEPS // READOUTS)
    for step in range(DECODER_STEPS + 1):
        if step % every == 0:
            history["steps"].append(step)
            history["accuracy"].append(decoder_accuracy(net, processor, held_out))
            print(f"step {step:4d}  next tokens right, held out: {history['accuracy'][-1]:.3f}")
        if step == DECODER_STEPS:
            break
        net.train()
        ids, targets, batch = draw_batch(data, processor, texts, "reconstruction")
        net.zero_gradients()
        logits = net.forward(ids, mask=batch["attention_mask"])
        history["loss"].append(loss_fn(logits, words[targets], batch["attention_mask"]))
        net.backward(loss_fn.backward())
        optimizer.step(net)
    return history


# -------------    stage 3: generation    -------------------------------------
def decoder_layers(net: Network) -> dict:
    """The layers generation drives by hand, by node name."""
    names = (
        "embedding", "shift_right", "latent_projection", "decoder_prenorm",
        "decoder_attention", "decoder_ffn_1", "decoder_ffn_2", "decoder_postnorm", "lm_head",
    )
    return {name: net.node(name).layer for name in names}


def decoder_step(layers: dict, step_input: np.ndarray, position: int, valid: np.ndarray) -> np.ndarray:
    """
    One token through the decoder block, the attention reading and extending
    its Prefix-FFT cache.

    Parameters
    ----------
    layers : from decoder_layers
    step_input : (batch, hidden) previous token's embedding plus the sentence vector
    position : 0 fills the cache with the first token, later positions append to it
    valid : (batch,) False for rows that already finished

    Returns
    -------
    (batch, vocab_size) logits for this position
    """
    normed = layers["decoder_prenorm"].forward(step_input)
    attention = layers["decoder_attention"]
    if position == 0:
        mixed = attention.prefill(normed[:, None, :])
    else:
        mixed = attention.decode_step(normed, valid=valid)
    hidden = layers["decoder_ffn_2"].forward(layers["decoder_ffn_1"].forward(mixed))
    hidden = layers["decoder_postnorm"].forward(hidden) + step_input
    return layers["lm_head"].forward(hidden)


def teacher_forced_logits(layers: dict, latent: np.ndarray, tokens: np.ndarray) -> np.ndarray:
    """The training-time decoder forward over a whole token sequence, for checking the cache."""
    shifted = layers["shift_right"].forward(layers["embedding"].forward(tokens))
    conditioned = shifted + latent
    mask = (tokens != 0).astype(float)
    mixed = layers["decoder_attention"].forward(
        layers["decoder_prenorm"].forward(conditioned), mask=mask
    )
    hidden = layers["decoder_ffn_2"].forward(layers["decoder_ffn_1"].forward(mixed))
    hidden = layers["decoder_postnorm"].forward(hidden) + conditioned
    return layers["lm_head"].forward(hidden)


def sample_tokens(logits: np.ndarray, temperature: float, rng: np.random.Generator) -> np.ndarray:
    """Greedy at temperature 0, otherwise a draw from softmax(logits / temperature)."""
    if temperature <= 0:
        return np.argmax(logits, axis=-1)
    probabilities = softmax(logits, temperature=temperature)
    return np.array([rng.choice(row.size, p=row) for row in probabilities])


def sentence_vectors(encoder: Network, processor: TextProcessor, texts: list[str]) -> np.ndarray:
    """(texts, hidden) pooled encoder output, everything the decoder gets to know about a sentence."""
    ids, attention_mask = encode_batch(processor, texts)
    encoder.eval()
    encoder.forward(ids, mask=attention_mask, target_mask=attention_mask)
    return encoder.node("pooled").layer.output.reshape(len(texts), -1)


def decode_vectors(
    seq2seq: Network, processor: TextProcessor, vectors: np.ndarray, temperature: float = 0.0, rng: np.random.Generator = None
) -> dict:
    """
    Generate tokens one at a time from each sentence vector until [SEP] or SEQUENCE_LENGTH.

    Parameters
    ----------
    seq2seq : network from build_seq2seq
    processor : TextProcessor for the tokenizer's special ids
    vectors : (batch, hidden) from sentence_vectors, or any mixture of them
    temperature : 0 for greedy decoding
    rng : source of randomness when temperature > 0

    Returns
    -------
    dict with tokens (batch, SEQUENCE_LENGTH), lengths (batch,), the per-position logits and the maximum difference
    between them and a full causal forward over the generated tokens
    """
    layers = decoder_layers(seq2seq)
    special = processor.special
    batch = len(vectors)
    seq2seq.eval()
    latent = layers["latent_projection"].forward(vectors[:, None])

    start = layers["shift_right"].start_token[0, 0]
    step_input = np.broadcast_to(start, (batch, HIDDEN_DIM)) + latent[:, 0]
    tokens = np.full((batch, SEQUENCE_LENGTH), special.PAD)
    finished = np.zeros(batch, dtype=bool)
    lengths = np.full(batch, SEQUENCE_LENGTH)
    logits_seen = []

    for position in range(SEQUENCE_LENGTH):
        logits = decoder_step(layers, step_input, position, ~finished)
        logits_seen.append(logits)
        chosen = sample_tokens(logits, temperature, rng)
        chosen[finished] = special.PAD
        tokens[:, position] = chosen
        just_finished = ~finished & (chosen == special.SEP)
        lengths[just_finished] = position + 1
        finished |= just_finished
        if finished.all():
            break
        step_input = layers["embedding"].forward(chosen) + latent[:, 0]

    cached = np.stack(logits_seen, axis=1)
    full = teacher_forced_logits(layers, latent, tokens)[:, : cached.shape[1]]
    live = np.arange(cached.shape[1])[None, :] < lengths[:, None]
    return {
        "tokens": tokens,
        "lengths": lengths,
        "logits": cached,
        "cache_difference": np.abs(cached - full)[live].max(),
    }


def generated_texts(processor: TextProcessor, result: dict) -> list[str]:
    return [processor.tokenizer.decode(row[:length].tolist()) for row, length in zip(result["tokens"], result["lengths"])]


def show_generation(texts: list[str], produced: list[str]) -> None:
    """Prints each sentence with what was generated from its vector."""
    for text, sentence in zip(texts, produced):
        print(f"  {'ok ' if sentence == text else 'off'} in:  {text}\n      out: {sentence}")


# -------------    explanation    ---------------------------------------------
WORD_KINDS = ("adjectives", "agents", "verbs", "objects", "places", "adverbs")


def word_recall(texts: list[str], produced: list[str], lexicon: Lexicon) -> dict[str, float]:
    """For each kind of word, how often the one in the sentence is also in the sentence generated from its vector."""
    themes = lexicon.themes.values()
    recall = {}
    for kind in WORD_KINDS:
        words = getattr(lexicon, kind) if hasattr(lexicon, kind) else {word for theme in themes for word in getattr(theme, kind)}
        kept = [f" {word} " in f" {sentence.rstrip('.')} " for text, sentence in zip(texts, produced)
                for word in words if f" {word} " in f" {text.rstrip('.')} "]
        recall[kind] = float(np.mean(kept))
    return recall


def plot_words(recall: dict[str, float]) -> Figure:
    figure, axis = plt.subplots(figsize=(10, 4.6))
    axis.barh(list(recall), list(recall.values()), color="#118ab2", label="share of these words kept")
    for row, value in enumerate(recall.values()):
        axis.text(value + 0.01, row, f"{value:.2f}", va="center")
    axis.invert_yaxis()
    axis.set(xlim=(0, 1.1), xlabel="share kept", title="Which words survive the sentence vector, held-out sentences")
    axis.legend(loc="lower right")
    figure.tight_layout()
    return figure


def neighbour_agreement(vectors: np.ndarray, labels: np.ndarray) -> float:
    """Share of sentences whose nearest other sentence, by cosine, has the same label."""
    unit = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    similarity = unit @ unit.T
    np.fill_diagonal(similarity, -np.inf)
    return float(np.mean(labels[similarity.argmax(axis=1)] == labels))


def plot_themes(vectors: np.ndarray, labels: np.ndarray, names: list[str]) -> Figure:
    """The vectors on their two leading principal components, and the cosine between theme averages."""
    centred = vectors - vectors.mean(axis=0)
    _, _, directions = np.linalg.svd(centred, full_matrices=False)
    points = centred @ directions[:2].T
    present = np.unique(labels)
    figure, (axis, similarity_axis) = plt.subplots(2, 1, figsize=(12, 15), height_ratios=[1, 1.3])
    for index, label in enumerate(present):
        members = points[labels == label]
        axis.scatter(members[:, 0], members[:, 1], s=16, alpha=0.6, color=plt.get_cmap("tab20")(index % 20), label=names[label])
        axis.annotate(names[label], members.mean(axis=0), ha="center", fontweight="bold")
    axis.set(xlabel="first component", ylabel="second component",
             title=f"sentence vectors; nearest neighbour shares the theme {neighbour_agreement(vectors, labels):.0%} of the time")
    axis.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), markerscale=2)
    centres = np.stack([centred[labels == label].mean(axis=0) for label in present])
    centres /= np.linalg.norm(centres, axis=1, keepdims=True)
    image = similarity_axis.imshow(centres @ centres.T, cmap="PRGn", vmin=-1, vmax=1)
    ticks = [names[label] for label in present]
    similarity_axis.set_xticks(range(len(ticks)), ticks, rotation=90)
    similarity_axis.set_yticks(range(len(ticks)), ticks)
    similarity_axis.set_title("similarity of the themes' average vectors")
    colour_scale(figure, image, similarity_axis, "cosine similarity")
    return figure


def plot_history(histories: dict[str, dict]) -> Figure:
    """Loss and held-out accuracy, one row per stage."""
    figure, axes = plt.subplots(len(histories), 2, figsize=(12, 4.2 * len(histories)), squeeze=False)
    for (loss_axis, accuracy_axis), (name, history) in zip(axes, histories.items()):
        loss_axis.plot(smooth(history["loss"], 20), color="black", label="20-step average")
        loss_axis.set(title=f"{name}: loss", xlabel="step")
        loss_axis.legend()
        accuracy_axis.plot(history["steps"], history["accuracy"], marker=".", color="#118ab2", label="held-out accuracy")
        accuracy_axis.set(title=f"{name}: held-out accuracy", xlabel="step", ylim=(0, 1.03))
        accuracy_axis.legend(loc="lower right")
    figure.tight_layout()
    return figure


def plot_generations(processor: TextProcessor, headings: list[str], result: dict, title: str) -> Figure:
    """Each generated sentence under its heading, tokens shaded by the probability they were given."""
    probabilities = softmax(result["logits"])
    rows, scores = [], []
    for row, length in enumerate(result["lengths"]):
        tokens = result["tokens"][row, :length]
        rows.append([processor.tokenizer.id_to_piece(int(token)) for token in tokens])
        scores.append(probabilities[row, np.arange(length), tokens])
    return plot_token_scores(rows, scores, headings, title, limit=1.0, score_label="probability")


def blend(encoder: Network, seq2seq: Network, processor: TextProcessor, first: str, second: str, steps: int = BLEND_STEPS) -> tuple:
    """
    Returns
    -------
    shares of the second sentence, and the greedy generation from each mixture of the two vectors
    """
    start, end = sentence_vectors(encoder, processor, [first, second])
    shares = np.linspace(0, 1, steps)
    return shares, decode_vectors(seq2seq, processor, np.stack([(1 - share) * start + share * end for share in shares]))


def draw_encoder_gate(encoder: Network, processor: TextProcessor, texts: list[str]) -> Figure:
    ids, attention_mask = encode_batch(processor, texts)
    encoder.train()
    encoder.forward(ids, mask=attention_mask, target_mask=attention_mask)
    layer = encoder.node("attention").layer
    figure = plot_spectral_gate(layer.gate, layer.fft_length, "The encoder's attention, averaged over held-out sentences", max_lag=12)
    encoder.eval()
    return figure


def main():
    seed_layers(0)
    data = RandomDatasetGenerator(random_seed=0)
    train_texts, _, corpus = data.generate(
        "text", num_samples=NUM_TRAIN_TEXTS, num_held_out=NUM_HELD_OUT_TEXTS, **CORPUS_SETTINGS
    )
    held_out, themes = corpus["held_out"], np.asarray(corpus["held_out_labels"])

    processor = build_text_processor(
        train_texts, TARGET_VOCAB_SIZE, SEQUENCE_LENGTH, tasks=("cloze",), mask_prob=MASK_PROB, random_seed=0
    )
    print(f"{processor.vocab_size} tokens in the vocabulary")
    encoder = build_encoder(processor.vocab_size, padding_idx=processor.special.PAD)
    print(encoder.summary())

    print("\n--- stage 1: encoder, masked language modelling ---")
    histories = {"filling masked tokens": train_mlm(encoder, processor, train_texts, held_out, data)}

    seq2seq = build_seq2seq(encoder, processor.vocab_size)
    print("\n--- stage 2: decoder training ---")
    print(seq2seq.summary())
    histories["next token from the vector"] = train_decoder(seq2seq, processor, train_texts, held_out, data)

    print("\n--- stage 3: generation from held-out sentences ---")
    vectors = sentence_vectors(encoder, processor, held_out)
    result = decode_vectors(seq2seq, processor, vectors)
    produced = generated_texts(processor, result)
    show_generation(held_out[:NUM_SHOWN], produced[:NUM_SHOWN])
    print(f"exact reconstructions: {np.mean([a == b for a, b in zip(held_out, produced)]):.1%} of {len(held_out)}")
    print(f"cached decoding vs full causal forward, max logit difference: {result['cache_difference']:.2e}")
    recall = word_recall(held_out, produced, LEXICON)
    print("words kept: " + "  ".join(f"{kind} {value:.2f}" for kind, value in recall.items()))

    print("\nsampled at temperature 0.8 from the first sentence's vector:")
    sampled = decode_vectors(seq2seq, processor, np.repeat(vectors[:1], 4, axis=0), temperature=0.8, rng=data.rng)
    for sentence in generated_texts(processor, sampled):
        print(f"  {sentence}")

    other = int(np.flatnonzero(themes != themes[0])[0])
    shares, blended = blend(encoder, seq2seq, processor, held_out[0], held_out[other])
    show_figures("spectre", {
        "training": plot_history(histories),
        "themes": plot_themes(vectors, themes, list(corpus["theme_names"])),
        "words": plot_words(recall),
        "trace": plot_generations(processor, [f"from the vector of: {text}" for text in held_out[:NUM_SHOWN]],
                                  decode_vectors(seq2seq, processor, vectors[:NUM_SHOWN]), "What the decoder says; the darker, the surer"),
        "blend": plot_generations(processor, [f"{1 - share:.0%} first sentence, {share:.0%} second" for share in shares],
                                  blended, "Between two sentence vectors; the darker, the surer"),
        "encoder_gate": draw_encoder_gate(encoder, processor, held_out),
    })


if __name__ == "__main__":
    main()
