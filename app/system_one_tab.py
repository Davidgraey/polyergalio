"""System-one decision page: one forward pass answers, says how sure it is, and says when to ask for help."""

import NNet_system_one_decision_example as decisions
import numpy as np
import pandas as pd
import streamlit as st
from common import emit_figure, emit_metrics, emit_table, intro, page_sections, run_panel, setting_row, show_figure
from page_runs import keep, report
from model_view import ModelView, model_sections
from example_utilities import seed_layers
from polyergalio.generators import RandomDatasetGenerator
from polyergalio.models.constants import DECISION_TYPES
from polyergalio.visuals.explanation_visuals import plot_reliability

MODEL_KEY = "s1_model"
FAMILIAR, LONGER = "familiar lists", "longer lists"


def question_text(names: list[str]) -> str:
    return " ".join(names)


def train(hidden: int, heads: int, steps: int, learning_rate: float, threshold: float, seed: int) -> None:
    """Train on fresh questions, calibrate, then answer familiar questions and ones with longer lists than any seen."""
    seed_layers(seed)
    data = RandomDatasetGenerator(random_seed=seed)
    calibration = decisions.draw_questions(data, decisions.CALIBRATION_SAMPLES)
    test = decisions.draw_questions(data, decisions.TEST_SAMPLES)
    harder = decisions.draw_questions(data, decisions.TEST_SAMPLES, decisions.HARDER_LIST_LENGTH)
    net = decisions.build_network(test[3]["vocab_size"], decisions.SEQUENCE_LENGTH, test[3]["pad_id"], hidden, heads)

    def show_progress(step: int, history: dict) -> None:
        average = np.mean(list(history["by_type"][-1].values()))
        report(step / steps, f"Step {step} of {steps}, held-out accuracy {average:.2f}")

    history = decisions.train(net, lambda: decisions.draw_questions(data, decisions.BATCH_SIZE), test, steps, learning_rate, report=show_progress)
    temperatures = decisions.fit_calibration(net, *calibration[:3])
    results = {name: decisions.evaluate(net, *questions[:3], temperatures, threshold)
               for name, questions in ((FAMILIAR, test), (LONGER, harder))}
    keep({MODEL_KEY: dict(net=net, questions={FAMILIAR: test, LONGER: harder}, results=results)})
    for name, result in results.items():
        decisions.print_evaluation(name, result)

    familiar, longer = results.values()
    emit_metrics(accuracy=float(familiar["correct"].mean()), confidence=float(familiar["confidence"].mean()),
                 accuracy_on_longer_lists=float(longer["correct"].mean()), confidence_on_longer_lists=float(longer["confidence"].mean()))
    emit_figure("Learning", decisions.plot_learning({"trained": history}),
                "Expect a plateau near chance before the climb: the network first learns the easy statistics of the answers, "
                "then how to look things up. How long the plateau lasts depends on the seed.")
    emit_figure("Right and wrong answers", decisions.plot_answers(familiar),
                "Rows are true answers. In SCORE, errors should sit next to the diagonal: off by one, not by three.")
    emit_figure("Does it know when it does not know?", decisions.plot_escalation(results, threshold),
                "P(act) is the network's own bet that its answer is right; questions below the line are handed on. It works "
                "for questions like those in training. On longer lists it stays sure while being wrong, because it was "
                "never shown what unfamiliar looks like.")
    emit_figure("Can its confidence be taken at its word?", plot_reliability(
        {"raw": longer["top_raw"], "with temperatures": longer["top_calibrated"]}, longer["correct"], "On longer lists"),
        "On the dashed line, 80% sure means right 80% of the time. Points below it are overconfident.")
    kinds = {}
    for name, result in results.items():
        for kind, value in decisions.accuracy_by_type(result["correct"], result["types"]).items():
            kinds.setdefault(kind.name, {})[name] = value
        for kind in DECISION_TYPES:
            rows = result["types"] == kind.value
            kinds[kind.name][f"escalated, {name}"] = float(result["escalated"][rows].mean())
    emit_table("By kind of question", pd.DataFrame(kinds).T.round(3))
    emit_table("Temperatures", pd.DataFrame({"temperature": temperatures}).round(2),
               "Above 1 softens a kind of question the network was too sure about; below 1 sharpens one it was too shy about.")


def explain_answer() -> None:
    """Which tokens hold one answer up."""
    stored = st.session_state[MODEL_KEY]
    st.markdown("##### Why that answer?")
    st.caption("Every token is hidden in turn. Green ones hold the answer up: without them its probability falls. For a "
               "sound answer they are the item asked about and its places in the list.")
    columns = st.columns(3)
    group = columns[0].selectbox("Questions", list(stored["questions"]), key="s1_group")
    kind = columns[1].selectbox("Kind", [member.name for member in DECISION_TYPES], key="s1_kind")
    outcome = columns[2].selectbox("Answered", ["right", "wrong"], key="s1_outcome")
    x, _, kwargs, meta = stored["questions"][group]
    result = stored["results"][group]
    rows = np.flatnonzero((result["types"] == DECISION_TYPES[kind].value) & (result["correct"] == (outcome == "right")))
    if not len(rows):
        st.info("There is no such answer.")
        return
    start = int(st.number_input("Which one", 0, len(rows) - 1, 0, key=f"s1_row_{group}_{kind}_{outcome}"))
    shown = [int(row) for row in rows[start:start + 3]]
    show_figure(decisions.plot_evidence(stored["net"], x, kwargs, result, shown, lambda ids: decisions.token_names(ids, meta)))


def render() -> None:
    intro(
        "Can one glance be enough, and does it know when it is not?",
        "A system-one network answers in a single pass, with no reasoning step by step. It reads a list and answers one of "
        "three kinds of question: is an item there, which of four is there, how often does it occur. A second output bets "
        "on whether the answer is right, so doubtful questions can be handed to something slower.",
        ["The tokens behind an answer, at the bottom of the page. Look at a wrong answer too.",
         "Confidence and accuracy on longer lists than it was trained on.",
         "Every step trains on new questions. On a fixed set it memorizes the answers and stays at chance on others."],
    )
    settings, inside, results = page_sections()
    with settings:
        row = setting_row(st)
        steps = int(row.number_input("Training steps", 100, 8000, decisions.STEPS, step=100, key="s1_steps"))
        st.caption("The default takes a minute or more. Below 2000 steps it is often still on the plateau.")
        threshold = row.slider("Escalate below P(act)", 0.0, 1.0, decisions.ESCALATION_THRESHOLD, 0.05, key="s1_threshold")
        with setting_row(st.expander("Model settings")):
            hidden = int(st.number_input("Hidden dim", 8, 256, decisions.HIDDEN_DIM, step=8, key="s1_hidden"))
            heads = int(st.number_input("Heads", 1, 16, decisions.NUM_HEADS, key="s1_heads"))
            learning_rate = float(st.number_input("Learning rate", 0.0001, 0.05, decisions.LEARNING_RATE, step=0.0005, format="%.4f", key="s1_lr"))
            seed = int(st.number_input("Seed", 0, 9999, decisions.SEED, key="s1_seed"))
    if hidden % heads:
        results.warning("Hidden dim must be divisible by the head count.")
        return
    with settings:
        x, y, kwargs, meta = decisions.draw_questions(RandomDatasetGenerator(random_seed=seed), 60)
        with st.expander("What a question looks like"):
            names = {member.value: member.name for member in DECISION_TYPES}
            st.dataframe(pd.DataFrame({
                "kind": [names[int(kind)] for kind in kwargs["decisiontypes"]],
                "tokens": [question_text(decisions.token_names(row[mask], meta)) for row, mask in zip(x, kwargs["mask"].astype(bool))],
                "right option": y,
            }), hide_index=True)
            st.caption("Letters are items. The options stand between the first two [SEP], each behind a [MARK]; the list comes last.")
    with inside:
        model_sections(
            "s1",
            {"The decision network": ModelView(
                lambda: decisions.build_network(meta["vocab_size"], x.shape[1], meta["pad_id"], hidden, heads)
            )},
            {"One block": decisions.connect_block, "The network": decisions.build_network},
        )
    with results:
        run_panel("s1", train, hidden, heads, steps, learning_rate, threshold, seed, label="Train and ask")
        if MODEL_KEY in st.session_state:
            explain_answer()
