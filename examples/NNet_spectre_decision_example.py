"""
Decisions about English text: a Spectre encoder pretrained on masked words, then a DecisionBlock.

The generators' text-format "decision" task asks questions such as "how many times does lantern appear in the list?"
about short passages, tokenized by a SentencePiece tokenizer fitted on the same corpus. The network is the block of
NNet_system_one_decision_example with a longer row.

Stages
    1. the encoder fills masked tokens in passages, so it learns the words before it sees a question
    2. a DecisionBlock replaces the word head, sharing the encoder's layers, and trains on fresh questions, next to the
       same network trained from scratch. Pretraining usually shortens the plateau near chance: after 2500 steps, seeds
       1 to 4 gave 0.84 to 0.92 pretrained and 0.54 to 0.89 from scratch. A single run can go the other way
    3. temperatures are fit on other questions, and held-out ones are answered, scored and escalated

Figures
    pretraining : masked-token loss and held-out accuracy
    learning : held-out accuracy per question type, pretrained against from scratch
    evidence : how much each word piece holds the answer up
    answers, confidence, escalation : as in NNet_system_one_decision_example

Run: python NNet_spectre_decision_example.py
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from example_utilities import seed_layers, show_figures, smooth
from NNet_system_one_decision_example import (
    connect_block,
    evaluate,
    fit_calibration,
    head_kwargs,
    plot_answers,
    plot_escalation,
    plot_evidence,
    plot_learning,
    print_evaluation,
    rows_per_type,
    train,
)
from polyergalio.encoders.text_encoders import TextProcessor
from polyergalio.encoders.tokenizer import SentencePieceTokenizer
from polyergalio.generators import RandomDatasetGenerator
from polyergalio.generators.decision_tasks import instruction_texts
from polyergalio.generators.generator_utilities import token_accuracy
from polyergalio.generators.lexicon import LEXICON
from polyergalio.generators.text_tasks import build_text_processor
from polyergalio.models.constants import ClassificationTask
from polyergalio.models.layers.embedding.embedding import TextEmbedding
from polyergalio.models.layers.basic_layers import FullyConnectedLayer
from polyergalio.models.layers.model_heads import DecisionBlock
from polyergalio.models.layers.operator_layers import MaskGather
from polyergalio.models.model_loss import CrossEntropyLoss
from polyergalio.models.network import Network
from polyergalio.models.optimizers import Adam
from polyergalio.visuals.explanation_visuals import plot_reliability

SEED = 4
TARGET_VOCAB_SIZE = 400
SEQUENCE_LENGTH = 56
NUM_ITEMS = 16
LIST_LENGTH = (4, 8)
NUM_LEVELS = 4
HIDDEN_DIM = 64
NUM_HEADS = 8
MASK_PROB = 0.25
NUM_TRAIN_TEXTS = 800
NUM_HELD_OUT_TEXTS = 100
BATCH_SIZE = 64
PRETRAINING_STEPS = 400
PRETRAINING_RATE = 3e-3
DECISION_STEPS = 2500
DECISION_RATE = 1e-3
CALIBRATION_SAMPLES = 600
TEST_SAMPLES = 600
READOUTS = 20


def draw_questions(data: RandomDatasetGenerator, tokenizer: SentencePieceTokenizer, count: int) -> tuple:
    """
    Returns
    -------
    (count, SEQUENCE_LENGTH) token ids, (count,) answer option indices, the network's forward kwargs, and the meta
    """
    x, y, meta = data.generate(
        "decision", decision_format="text", num_samples=count, num_items=NUM_ITEMS, num_levels=NUM_LEVELS,
        min_seq_length=LIST_LENGTH[0], max_seq_length=LIST_LENGTH[1], row_length=SEQUENCE_LENGTH, tokenizer=tokenizer,
        verbose=False,
    )
    return x, y, head_kwargs(meta), meta


# -------------    networks    ------------------------------------------------
def build_encoder(vocab_size: int, padding_idx: int) -> Network:
    """TextEmbedding and a Spectre block, read out by a word head at the masked positions, (masked positions, vocab_size)."""
    net = Network(name="spectre_encoder", input_shape=(SEQUENCE_LENGTH,))
    embedded = net.connect(TextEmbedding(vocab_size, HIDDEN_DIM, padding_idx=padding_idx), net.input, name="embedding")
    mixed = connect_block(net, embedded, SEQUENCE_LENGTH, HIDDEN_DIM, NUM_HEADS)
    gathered = net.connect(MaskGather(), mixed, name="mask_gather")
    word_head = FullyConnectedLayer(
        HIDDEN_DIM, vocab_size, "linear", is_output=True, initialization_override="truncated_normal",
        initialization_kwargs={"std": 0.01},
    )
    net.output = net.connect(word_head, gathered, name="word_head")
    return net


def build_decision_network(encoder: Network) -> Network:
    """
    The encoder with a DecisionBlock in place of its word head.

    Parameters
    ----------
    encoder : network from build_encoder; its layers are shared with the new graph, not copied

    Returns
    -------
    Network mapping token ids (batch, SEQUENCE_LENGTH) to option logits
    """
    net = Network(name="spectre_decision", input_shape=(SEQUENCE_LENGTH,))
    layer = lambda name: encoder.node(name).layer
    embedded = net.connect(layer("embedding"), net.input, name="embedding")
    attended = net.connect(layer("attention"), net.connect(layer("attention_norm"), embedded, name="attention_norm"), name="attention")
    mixed = net.connect(layer("attention_residual"), attended, embedded, name="attention_residual")
    stream = mixed
    for name in ("feed_forward_norm", "expand", "reduce"):
        stream = net.connect(layer(name), stream, name=name)
    encoded = net.connect(layer("feed_forward_residual"), stream, mixed, name="feed_forward_residual")
    net.output = net.connect(DecisionBlock(HIDDEN_DIM, HIDDEN_DIM), encoded, name="decision_head")
    return net


# -------------    pretraining    ---------------------------------------------
def masked_accuracy(net: Network, batch: dict) -> float:
    net.eval()
    logits = net.forward(batch["input_ids"], mask=batch["attention_mask"], target_mask=batch["target_mask"])
    return token_accuracy(np.argmax(logits, axis=-1), batch["labels"][batch["target_mask"]])


def pretrain(net: Network, processor: TextProcessor, texts: list[str], held_out: list[str], data: RandomDatasetGenerator,
             steps: int = PRETRAINING_STEPS) -> dict:
    """
    Fill masked tokens, with new masks every step.

    Returns
    -------
    dict of the loss per step, and the held-out accuracy at each of `steps`
    """
    loss_fn, optimizer = CrossEntropyLoss(task=ClassificationTask.MULTINOMIAL), Adam(PRETRAINING_RATE)
    held_out_batch = processor.distort_batch(held_out, "cloze")
    words = np.eye(processor.vocab_size)
    history = dict(loss=[], steps=[], accuracy=[])
    every = max(1, steps // 10)
    for step in range(steps + 1):
        if step % every == 0:
            history["steps"].append(step)
            history["accuracy"].append(masked_accuracy(net, held_out_batch))
            print(f"step {step:4d}  masked-token accuracy on held-out passages {history['accuracy'][-1]:.3f}")
        if step == steps:
            break
        net.train()
        ids, labels, batch = data.generate(
            "text", text_task="cloze", texts=texts, processor=processor, num_samples=BATCH_SIZE, verbose=False
        )
        net.zero_gradients()
        logits = net.forward(ids, mask=batch["attention_mask"], target_mask=batch["target_mask"])
        history["loss"].append(loss_fn(logits, words[labels[batch["target_mask"]]]))
        net.backward(loss_fn.backward())
        optimizer.step(net)
    return history


def plot_pretraining(history: dict) -> Figure:
    figure, (loss_axis, accuracy_axis) = plt.subplots(1, 2, figsize=(9, 3.2))
    loss_axis.plot(smooth(history["loss"], 20), color="black")
    loss_axis.set(title="masked-token loss", xlabel="step")
    accuracy_axis.plot(history["steps"], history["accuracy"], marker=".", color="#118ab2")
    accuracy_axis.set(title="masked tokens filled, held-out passages", xlabel="step", ylim=(0, 1.03))
    figure.tight_layout()
    return figure


def main():
    seed_layers(SEED)
    data = RandomDatasetGenerator(random_seed=SEED)
    items = LEXICON.items()[:NUM_ITEMS]
    passages, _, corpus = data.generate(
        "text", corpus="passages", num_samples=NUM_TRAIN_TEXTS, num_held_out=NUM_HELD_OUT_TEXTS,
        num_items=NUM_ITEMS, min_parts=LIST_LENGTH[0], max_parts=LIST_LENGTH[1], verbose=False,
    )
    texts = passages + instruction_texts(items, NUM_LEVELS)
    processor = build_text_processor(
        texts, TARGET_VOCAB_SIZE, SEQUENCE_LENGTH, tasks=("cloze",), mask_prob=MASK_PROB, random_seed=SEED
    )
    tokenizer, padding_idx = processor.tokenizer, processor.tokenizer.special_tokens.PAD

    print(f"--- stage 1: fill masked words, {processor.vocab_size} token vocabulary ---")
    encoder = build_encoder(processor.vocab_size, padding_idx)
    pretraining = pretrain(encoder, processor, texts, corpus["held_out"], data)

    calibration = draw_questions(data, tokenizer, CALIBRATION_SAMPLES)
    test = draw_questions(data, tokenizer, TEST_SAMPLES)
    x, y, kwargs, meta = test
    print("\n--- stage 2: questions ---")
    for question in meta["questions"][:3]:
        print(f"  {question['type']}: {question['instructions']}  {question['options'] or ''}  | {question['state']}  -> option {question['answer']}")
    networks = {"pretrained": build_decision_network(encoder),
                "from scratch": build_decision_network(build_encoder(processor.vocab_size, padding_idx))}
    histories = {}
    for name, net in networks.items():
        print(f"\n{name}")
        histories[name] = train(net, lambda: draw_questions(data, tokenizer, BATCH_SIZE), test, DECISION_STEPS, DECISION_RATE, READOUTS)

    net = networks["pretrained"]
    temperatures = fit_calibration(net, *calibration[:3])
    results = evaluate(net, x, y, kwargs, temperatures)
    print_evaluation("held-out questions, pretrained", results)
    name_tokens = lambda ids: [tokenizer.id_to_piece(int(token)) for token in ids]
    show_figures("spectre_decision", {
        "pretraining": plot_pretraining(pretraining),
        "learning": plot_learning(histories),
        "evidence": plot_evidence(net, x, kwargs, results, rows_per_type(results), name_tokens, padding_idx),
        "answers": plot_answers(results),
        "confidence": plot_reliability({"raw": results["top_raw"], "with temperatures": results["top_calibrated"]}, results["correct"]),
        "escalation": plot_escalation({"held-out questions": results}),
    })


if __name__ == "__main__":
    main()
