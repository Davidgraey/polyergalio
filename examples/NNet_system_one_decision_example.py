"""
System-one decisions: one forward pass answers a question, says how sure it is, and says when to ask for help.

    TextEmbedding -> Spectre block -> DecisionBlock

The generators' "decision" task asks three kinds of question about a list of items: is this item in the list (BINARY),
which of these four items is in it (CHOICE), how many times does it appear (SCORE). There is no decoding loop: one
Spectre pass mixes the question, the options and the list, and one scorer reads each option at its [MARK].

Every training step draws new questions. On a fixed set of questions the network memorizes them and stays at chance on
others. Expect a plateau near chance before accuracy climbs; how long it lasts depends on the seed.

Stages
    1. train on fresh questions: the decision loss, plus the act branch, which learns to predict whether the answer
       will be right
    2. fit one temperature per question type on other questions, so that confidence means accuracy
    3. answer held-out questions, and harder ones with lists longer than any seen in training, escalating those the act
       branch doubts. On the longer lists the model is wrong far more often and hardly less sure: both signals are
       learned from familiar questions and do not warn about unfamiliar ones

Figures
    learning : held-out accuracy of each question type against chance
    evidence : how much each token holds the answer up, found by hiding one token at a time
    answers : given answers against true ones, per question type
    confidence : confidence against accuracy, before and after the temperatures
    escalation : accuracy on the questions kept, as the doubtful ones are handed over

Run: python NNet_system_one_decision_example.py
"""
from typing import Callable, Optional

import numpy as np
from matplotlib.figure import Figure

from example_utilities import seed_layers, show_figures, smooth
from polyergalio.generators import RandomDatasetGenerator
from polyergalio.models.activations import softmax
from polyergalio.models.constants import CLS_ID, DECISION_TYPES, EPSILON, MARK_ID, PAD_ID, SEP_ID
from polyergalio.models.layers.embedding.embedding import TextEmbedding
from polyergalio.models.layers.attention.spectre_layers import SpectreAttention
from polyergalio.models.layers.basic_layers import FullyConnectedLayer, RMSNormLayer
from polyergalio.models.layers.model_heads import (
    DecisionBlock,
    calibrated_probabilities,
    decision_confidence,
    decision_correct,
    decision_type_ids,
    decode_decisions,
    fit_temperatures,
)
from polyergalio.models.layers.operator_layers import LatentSum
from polyergalio.models.model_loss import DecisionLoss
from polyergalio.models.network import Network
from polyergalio.models.optimizers import Adam
from polyergalio.visuals.explanation_visuals import plot_reliability, plot_token_scores
from polyergalio.visuals.figure_utils import colour_scale, panel_grid

SEED = 0
HIDDEN_DIM = 64
NUM_HEADS = 8
SEQUENCE_LENGTH = 32
NUM_CHOICES = 4
NUM_LEVELS = 4
LIST_LENGTH = (4, 10)
HARDER_LIST_LENGTH = (12, 15)
STEPS = 3000
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
ORDINAL_WEIGHT = 0.25
CALIBRATION_SAMPLES = 1000
TEST_SAMPLES = 1000
READOUTS = 20
ESCALATION_THRESHOLD = 0.9
CHANCE = {DECISION_TYPES.BINARY: 0.5, DECISION_TYPES.CHOICE: 1 / NUM_CHOICES, DECISION_TYPES.SCORE: 1 / NUM_LEVELS}
TYPE_COLORS = {DECISION_TYPES.BINARY: "#118ab2", DECISION_TYPES.CHOICE: "#f4a261", DECISION_TYPES.SCORE: "#8338ec"}


# -------------    questions    -----------------------------------------------
def head_kwargs(meta: dict) -> dict:
    """The network's forward kwargs from a generated decision set's meta."""
    names = ("marker_pos", "marker_end", "token_mask", "decisiontypes")
    return {"mask": meta["attention_mask"], **{name: meta[name] for name in names}}


def draw_questions(data: RandomDatasetGenerator, count: int, list_length: tuple = LIST_LENGTH, **options) -> tuple:
    """
    Returns
    -------
    (count, SEQUENCE_LENGTH) token ids, (count,) answer option indices, the network's forward kwargs, and the meta
    """
    x, y, meta = data.generate(
        "decision", num_samples=count, num_choices=NUM_CHOICES, num_levels=NUM_LEVELS, min_seq_length=list_length[0],
        max_seq_length=list_length[1], row_length=SEQUENCE_LENGTH, verbose=False, **options
    )
    return x, y, head_kwargs(meta), meta


def token_names(ids: np.ndarray, meta: dict) -> list[str]:
    """Readable names of a token question's ids; items become letters."""
    names = {PAD_ID: "[PAD]", CLS_ID: "[CLS]", SEP_ID: "[SEP]", MARK_ID: "[MARK]"}
    names.update({token: word for word, token in meta["words"].items()})
    return [names.get(int(token)) or chr(ord("A") + int(token) - meta["item_offset"]) for token in ids]


# -------------    network    -------------------------------------------------
def connect_block(net: Network, source, sequence_length: int, hidden_dim: int, num_heads: int, suffix: str = ""):
    """Spectre attention and a feed-forward, each behind a norm and added back to the stream."""
    normed = net.connect(RMSNormLayer(hidden_dim), source, name=f"attention_norm{suffix}")
    attended = net.connect(SpectreAttention(sequence_length, hidden_dim, num_heads=num_heads), normed, name=f"attention{suffix}")
    mixed = net.connect(LatentSum(), attended, source, name=f"attention_residual{suffix}")
    normed = net.connect(RMSNormLayer(hidden_dim), mixed, name=f"feed_forward_norm{suffix}")
    expanded = net.connect(FullyConnectedLayer(hidden_dim, 2 * hidden_dim, "swish"), normed, name=f"expand{suffix}")
    reduced = net.connect(FullyConnectedLayer(2 * hidden_dim, hidden_dim, "linear"), expanded, name=f"reduce{suffix}")
    return net.connect(LatentSum(), reduced, mixed, name=f"feed_forward_residual{suffix}")


def build_network(vocab_size: int, sequence_length: int, padding_idx: int, hidden_dim: int = HIDDEN_DIM,
                  num_heads: int = NUM_HEADS) -> Network:
    """
    Parameters
    ----------
    vocab_size : token ids run in [0, vocab_size)
    sequence_length : fixed row width; SpectreAttention pins its FFT to it
    padding_idx : id whose embedding row is fixed at zero

    Returns
    -------
    Network mapping token ids (batch, sequence_length) to option logits
    """
    net = Network(name="system_one", input_shape=(sequence_length,))
    embedded = net.connect(TextEmbedding(vocab_size, hidden_dim, padding_idx=padding_idx), net.input, name="embedding")
    mixed = connect_block(net, embedded, sequence_length, hidden_dim, num_heads)
    net.output = net.connect(DecisionBlock(hidden_dim, hidden_dim), mixed, name="decision_head")
    return net


# -------------    training    ------------------------------------------------
def row_correctness(logits: np.ndarray, y: np.ndarray, kwargs: dict) -> np.ndarray:
    """(batch,) 1.0 where the decoded answer matches the generator's answer."""
    probabilities = softmax(logits, mask=kwargs["token_mask"])
    decisions = decode_decisions(probabilities, kwargs["decisiontypes"])
    return decision_correct(decisions, y, kwargs["decisiontypes"])


def accuracy_by_type(correct: np.ndarray, decisiontypes: np.ndarray) -> dict:
    """Share of correct answers for each DECISION_TYPES member present."""
    return {kind: float(correct[rows].mean()) for kind in DECISION_TYPES if (rows := decisiontypes == kind.value).any()}


def train(net: Network, draw: Callable, held_out: tuple, steps: int = STEPS, learning_rate: float = LEARNING_RATE,
          readouts: int = READOUTS, report: Optional[Callable] = None) -> dict:
    """
    Adam on the decision loss and the act branch, with new questions every step.

    Parameters
    ----------
    draw : returns (x, y, forward kwargs, ...) of one fresh batch
    held_out : (x, y, forward kwargs, ...) scored `readouts` times along the way
    report : called with (step, history) at each readout; prints a line when None

    Returns
    -------
    dict of loss and act_loss per step, and at each of `steps` the held-out accuracy per type under by_type
    """
    x_held_out, y_held_out, held_out_kwargs = held_out[:3]
    loss_fn, optimizer = DecisionLoss(ordinal_weight=ORDINAL_WEIGHT), Adam(learning_rate)
    head = net.node("decision_head").layer
    history = dict(loss=[], act_loss=[], steps=[], by_type=[])
    every = max(1, steps // readouts)
    for step in range(steps + 1):
        if step % every == 0:
            net.eval()
            correct = row_correctness(net.forward(x_held_out, **held_out_kwargs), y_held_out, held_out_kwargs)
            history["steps"].append(step)
            history["by_type"].append(accuracy_by_type(correct, held_out_kwargs["decisiontypes"]))
            if report is not None:
                report(step, history)
            else:
                scores = "  ".join(f"{kind.name} {value:.2f}" for kind, value in history["by_type"][-1].items())
                print(f"step {step:5d}  held-out accuracy  {scores}")
        if step == steps:
            break
        net.train()
        x, y, kwargs = draw()[:3]
        net.zero_gradients()
        logits = net.forward(x, **kwargs)
        history["loss"].append(loss_fn(logits, y, kwargs["token_mask"], kwargs["decisiontypes"]))
        history["act_loss"].append(head.score_act(row_correctness(logits, y, kwargs)))
        net.backward(loss_fn.backward())
        optimizer.step(net)
    net.eval()
    return history


# -------------    answering    -----------------------------------------------
def predicted_options(decisions: np.ndarray, decisiontypes: np.ndarray) -> np.ndarray:
    """(batch,) option index each decoded decision resolves to: P(true) past 0.5 for binary, the rounded level otherwise."""
    binary = decision_type_ids(decisiontypes) == DECISION_TYPES.BINARY.value
    return np.where(binary, (decisions >= 0.5).astype(int), np.rint(decisions).astype(int))


def fit_calibration(net: Network, x: np.ndarray, y: np.ndarray, kwargs: dict) -> dict[str, float]:
    """Temperature per (type, option count) bucket, fit on rows the model did not train on."""
    net.eval()
    head = net.node("decision_head").layer
    logits = net.forward(x, **kwargs)
    return fit_temperatures(logits, y, kwargs["token_mask"], kwargs["decisiontypes"], head.TEMPERATURE_GRID)


def answer_nll(probabilities: np.ndarray, y: np.ndarray) -> float:
    picked = np.take_along_axis(probabilities, y[:, None], axis=-1)[:, 0]
    return float(-np.mean(np.log(np.maximum(picked, EPSILON))))


def rate(values: np.ndarray, rows: np.ndarray) -> float:
    return float(values[rows].mean()) if rows.any() else float("nan")


def evaluate(net: Network, x: np.ndarray, y: np.ndarray, kwargs: dict, temperatures: dict,
             threshold: float = ESCALATION_THRESHOLD) -> dict:
    """
    Decode, score and escalate every row with the head's three outputs.

    Returns
    -------
    per-row arrays (answers, types, probabilities, decisions, predicted, correct, top_raw, top_calibrated, confidence,
    act, escalated) and the answer NLL before and after calibration
    """
    net.eval()
    head = net.node("decision_head").layer
    token_mask, decisiontypes = kwargs["token_mask"], kwargs["decisiontypes"]
    logits = net.forward(x, **kwargs)
    raw = softmax(logits, mask=token_mask)
    probabilities = calibrated_probabilities(logits, token_mask, decisiontypes, temperatures)
    decisions = decode_decisions(probabilities, decisiontypes)
    return dict(
        answers=y,
        types=decisiontypes,
        probabilities=probabilities,
        decisions=decisions,
        predicted=predicted_options(decisions, decisiontypes),
        correct=decision_correct(decisions, y, decisiontypes).astype(bool),
        top_raw=raw.max(axis=-1),
        top_calibrated=probabilities.max(axis=-1),
        confidence=decision_confidence(probabilities, token_mask),
        act=head.act_probabilities,
        escalated=head.escalate(threshold),
        nll_raw=answer_nll(raw, y),
        nll_calibrated=answer_nll(probabilities, y),
    )


def print_evaluation(title: str, results: dict) -> None:
    correct, escalated = results["correct"], results["escalated"]
    scores = "  ".join(f"{kind.name} {value:.2f}" for kind, value in accuracy_by_type(correct, results["types"]).items())
    print(f"\n{title}: accuracy {correct.mean():.3f}  ({scores})")
    print(f"  NLL {results['nll_raw']:.3f}, {results['nll_calibrated']:.3f} with the temperatures")
    print(f"  mean confidence {results['confidence'].mean():.3f}, mean P(act) {results['act'].mean():.3f}")
    print(f"  escalated {escalated.mean():.1%}; accuracy kept {rate(correct, ~escalated):.3f}, escalated {rate(correct, escalated):.3f}")


# -------------    explanation    ---------------------------------------------
def token_evidence(net: Network, x: np.ndarray, kwargs: dict, row: int, padding_idx: int = PAD_ID) -> np.ndarray:
    """
    How far the chosen option's probability falls when each token of one question is hidden.

    Returns
    -------
    (real tokens,) positive where the token supports the answer, negative where it argues against it
    """
    net.eval()
    length = int(kwargs["mask"][row].sum())
    hidden = np.repeat(x[row][None], length + 1, axis=0)
    repeated = {name: np.repeat(value[row][None], length + 1, axis=0) for name, value in kwargs.items()}
    positions = np.arange(length)
    hidden[positions, positions] = padding_idx
    repeated["mask"][positions, positions] = False
    probabilities = softmax(net.forward(hidden, **repeated), mask=repeated["token_mask"])
    chosen = probabilities[-1].argmax()
    return probabilities[-1, chosen] - probabilities[:-1, chosen]


def rows_per_type(results: dict, per_type: int = 2) -> list[int]:
    """The first correctly answered rows of each type."""
    return [int(row) for kind in DECISION_TYPES
            for row in np.flatnonzero(results["correct"] & (results["types"] == kind.value))[:per_type]]


def plot_evidence(net: Network, x: np.ndarray, kwargs: dict, results: dict, rows: list[int], name_tokens: Callable,
                  padding_idx: int = PAD_ID, line_width: int = 110) -> Figure:
    """Each question's tokens, shaded by how much hiding them lowers the chosen answer's probability."""
    names, scores, titles = [], [], []
    for row in rows:
        length = int(kwargs["mask"][row].sum())
        names.append(name_tokens(x[row][:length]))
        scores.append(token_evidence(net, x, kwargs, row, padding_idx))
        kind = DECISION_TYPES(int(results["types"][row])).name
        titles.append(f"{kind}: option {results['predicted'][row]} chosen, {results['answers'][row]} is right, "
                      f"confidence {results['confidence'][row]:.2f}")
    return plot_token_scores(names, scores, titles, "Green tokens hold the answer up; hiding a red one makes it surer",
                             limit=1.0, line_width=line_width, score_label="support")


def plot_learning(histories: dict[str, dict], chance: dict = CHANCE) -> Figure:
    """The decision loss, then one panel per question type; one line style per training run."""
    kinds = list(next(iter(histories.values()))["by_type"][0])
    figure, axes = panel_grid(len(kinds) + 1)
    for style, (label, history) in zip(("-", "--", ":"), histories.items()):
        axes[0].plot(smooth(history["loss"], 50), style, color="black", label=label)
        for axis, kind in zip(axes[1:], kinds):
            axis.plot(history["steps"], [scores[kind] for scores in history["by_type"]], style, color=TYPE_COLORS[kind],
                      label=label)
    axes[0].set(title="decision loss", xlabel="step")
    axes[0].legend()
    for axis, kind in zip(axes[1:], kinds):
        axis.axhline(chance[kind], color="gray", linestyle=":", label="chance")
        axis.set(title=f"{kind.name} held-out accuracy", xlabel="step", ylim=(0, 1.03))
        axis.legend()
    figure.tight_layout()
    return figure


def plot_answers(results: dict) -> Figure:
    """Share of each true answer given each option, per question type."""
    kinds = [kind for kind in DECISION_TYPES if np.any(results["types"] == kind.value)]
    figure, axes = panel_grid(len(kinds), columns=3, height=4.6)
    for axis, kind in zip(axes, kinds):
        rows = results["types"] == kind.value
        size = 2 if kind == DECISION_TYPES.BINARY else int(results["answers"][rows].max()) + 1
        table = np.zeros((size, size))
        np.add.at(table, (results["answers"][rows], np.clip(results["predicted"][rows], 0, size - 1)), 1.0)
        table /= np.maximum(table.sum(axis=1, keepdims=True), 1.0)
        image = axis.imshow(table, cmap="Greens", vmin=0, vmax=1)
        for true, given in np.ndindex(size, size):
            axis.text(given, true, f"{table[true, given]:.2f}", ha="center", va="center",
                      color="white" if table[true, given] > 0.6 else "black")
        labels = ["false", "true"] if kind == DECISION_TYPES.BINARY else range(size)
        axis.set_xticks(range(size), labels)
        axis.set_yticks(range(size), labels)
        axis.set(title=kind.name, xlabel="given", ylabel="true")
    colour_scale(figure, image, axes, "share of the true answer")
    return figure


def plot_escalation(groups: dict[str, dict], threshold: float = ESCALATION_THRESHOLD) -> Figure:
    """P(act) of right and wrong answers, and accuracy on the share of questions kept, for each set of questions."""
    figure, axes = panel_grid(len(groups) + 1)
    bins = np.linspace(0, 1, 21)
    for axis, (name, results) in zip(axes[1:], groups.items()):
        axis.hist([results["act"][results["correct"]], results["act"][~results["correct"]]], bins=bins, stacked=True,
                  color=["#06a77d", "#ef476f"], label=["right", "wrong"])
        axis.axvline(threshold, color="black", linestyle="--", label="escalated below")
        axis.set(title=f"{name}: P(act)", xlabel="P(act)", ylabel="questions")
        axis.legend()
        order = np.argsort(-results["act"], kind="stable")
        kept = np.arange(1, len(order) + 1)
        axes[0].plot(kept / len(order), np.cumsum(results["correct"][order]) / kept, label=name)
    axes[0].set(title="answering only the surest", xlabel="share of questions answered", ylabel="accuracy on them", ylim=(0, 1.03))
    axes[0].legend()
    figure.tight_layout()
    return figure


def main():
    seed_layers(SEED)
    data = RandomDatasetGenerator(random_seed=SEED)
    calibration = draw_questions(data, CALIBRATION_SAMPLES)
    test = draw_questions(data, TEST_SAMPLES)
    harder = draw_questions(data, TEST_SAMPLES, HARDER_LIST_LENGTH)
    x, y, kwargs, meta = test

    net = build_network(meta["vocab_size"], SEQUENCE_LENGTH, meta["pad_id"])
    print(net.summary())
    history = train(net, lambda: draw_questions(data, BATCH_SIZE), test)

    temperatures = fit_calibration(net, *calibration[:3])
    print("\ntemperatures: " + ", ".join(f"{bucket} {value:.2f}" for bucket, value in temperatures.items()))
    longer = f"lists of {HARDER_LIST_LENGTH[0]} to {HARDER_LIST_LENGTH[1]}"
    results = {f"lists of {LIST_LENGTH[0]} to {LIST_LENGTH[1]}": evaluate(net, x, y, kwargs, temperatures),
               longer: evaluate(net, *harder[:3], temperatures)}
    for name, result in results.items():
        print_evaluation(name, result)

    answered, hard = results.values()
    show_figures("system_one_decision", {
        "learning": plot_learning({"trained": history}),
        "evidence": plot_evidence(net, x, kwargs, answered, rows_per_type(answered), lambda ids: token_names(ids, meta)),
        "answers": plot_answers(answered),
        "confidence": plot_reliability({"raw": hard["top_raw"], "with temperatures": hard["top_calibrated"]}, hard["correct"],
                                       f"Confidence on {longer}"),
        "escalation": plot_escalation(results),
    })


if __name__ == "__main__":
    main()
