"""Multi-token prediction page: the next token from the main head, and drafts further ahead from the depths."""

import html

import NNet_multi_token_prediction_example as mtp
import numpy as np
import pandas as pd
import streamlit as st
from common import intro, page_sections, run_panel, setting_row, show_figure
from page_runs import keep, report
from model_view import ModelView, model_sections
from example_utilities import seed_layers
from polyergalio.generators import RandomDatasetGenerator
from polyergalio.models.model_loss import MultiStepLossWrapper, SparseCrossEntropyLoss
from polyergalio.models.optimizers import Adam

LETTERS = mtp.LETTERS[: mtp.ALPHABET]
SEQUENCE_LENGTH = mtp.SEQUENCE_LENGTH
MODEL_KEY = "mtp_model"
CONTEXT_KEY = "mtp_context"
HISTORY_KEY = "mtp_history"
NEXT_COLOUR = "#2e9e44"
DRAFT_COLOUR = "#9a9a9a"


def train(num_future_steps: int, num_blocks: int, steps: int, seed: int) -> None:
    """Train a multi-token generator on the example's word task and keep everything the page shows."""
    seed_layers(seed)
    data = RandomDatasetGenerator(random_seed=seed)
    words, held_out = mtp.draw_sequences(data, mtp.NUM_HELD_OUT)
    network, _, _, _ = mtp.build_network(num_future_steps, num_blocks)
    loss = MultiStepLossWrapper(SparseCrossEntropyLoss, num_future_steps, decay=mtp.LOSS_DECAY)
    optimizer = Adam(mtp.LEARNING_RATE)
    checkpoints = {}
    for step in range(1, steps + 1):
        mtp.train_step(network, loss, optimizer, mtp.draw_sequences(data, mtp.BATCH_SIZE, words)[1].tokens, num_future_steps)
        if step % max(1, steps // 10) == 0 or step == steps:
            checkpoints[step] = mtp.step_accuracy(network, held_out, num_future_steps)
            report(step / steps, f"Step {step} of {steps}")
    network.eval()
    columns = ["next"] + [f"{m} ahead" for m in range(2, num_future_steps + 1)]
    accuracy = pd.DataFrame.from_dict(checkpoints, orient="index", columns=columns).rename_axis("step")
    model = dict(network=network, words=words, steps=num_future_steps, accuracy=accuracy, data=data, held_out=held_out)
    keep({MODEL_KEY: model, CONTEXT_KEY: draw_prompt(model), HISTORY_KEY: []})


def token_html(letter: str, colour: str, caption: str, bold: bool = False) -> str:
    weight = "700" if bold else "400"
    return (
        f'<span style="display:inline-block;text-align:center;margin:0 2px;">'
        f'<span style="font-family:monospace;font-size:1.6rem;font-weight:{weight};color:{colour};">'
        f"{html.escape(letter)}</span><br><span style=\"font-size:0.7rem;color:#888;\">{html.escape(caption)}</span></span>"
    )


def show_sequence(context: list, predicted: list, probabilities: np.ndarray) -> None:
    """Context in the text colour, the next token in green, the speculative drafts in grey."""
    parts = [token_html(LETTERS[token], "inherit", str(position)) for position, token in enumerate(context)]
    parts.append('<span style="display:inline-block;width:14px;"></span>')
    for m, token in enumerate(predicted, start=1):
        colour, label = (NEXT_COLOUR, "next") if m == 1 else (DRAFT_COLOUR, f"t+{m}")
        parts.append(token_html(LETTERS[token], colour, f"{label} {probabilities[m - 1, token]:.2f}", bold=m == 1))
    st.markdown("".join(parts), unsafe_allow_html=True)


def draft_table(history: list, context: list, steps: int) -> pd.DataFrame:
    """For each generated position, the token kept and what earlier steps had drafted for it."""
    rows = []
    for record in history:
        position = record["position"]
        row = {"position": position, "kept (next)": LETTERS[context[position]]}
        for back in range(1, steps):
            earlier = [old for old in history if old["position"] == position - back]
            if earlier:
                draft = earlier[0]["predicted"][back]
                mark = "✓" if draft == context[position] else "✗"
                row[f"drafted {back} step{'s' if back > 1 else ''} earlier"] = f"{LETTERS[draft]} {mark}"
        rows.append(row)
    return pd.DataFrame(rows).set_index("position") if rows else pd.DataFrame()


def draw_prompt(model: dict) -> list[int]:
    """The first letters of a fresh sequence."""
    tokens = mtp.draw_sequences(model["data"], 1, model["words"])[1].tokens[0, : mtp.PROMPT_LENGTH]
    return [int(token) for token in tokens]


def play(model: dict) -> None:
    """Generate one token at a time, with the depths drafting ahead."""
    steps = model["steps"]
    st.markdown("##### Generate, one token at a time")
    st.caption("Green is the main head's next token. Grey are drafts, each built on the draft before it. Keep pressing Step: "
               "inside a word everything is certain, and across a word's end nobody can know.")
    typed = st.text_input(f"Context (letters {LETTERS[0]}-{LETTERS[-1]})", key="mtp_typed", placeholder="leave empty to keep the current context")
    buttons = st.container(horizontal=True)
    if buttons.button("Use typed context", key="mtp_typed_button"):
        if typed and set(typed) <= set(LETTERS) and len(typed) + steps - 1 <= SEQUENCE_LENGTH:
            st.session_state[CONTEXT_KEY] = [LETTERS.index(letter) for letter in typed]
            st.session_state[HISTORY_KEY] = []
        else:
            st.warning(f"Type 1 to {SEQUENCE_LENGTH - steps + 1} letters from {LETTERS}.")
    if buttons.button("New prompt", key="mtp_prompt_button"):
        st.session_state[CONTEXT_KEY] = draw_prompt(model)
        st.session_state[HISTORY_KEY] = []
    context = st.session_state[CONTEXT_KEY]
    room = len(context) + steps <= SEQUENCE_LENGTH
    if buttons.button("Step", key="mtp_step_button", disabled=not room, type="primary"):
        _, predicted = mtp.predict(model["network"], context, steps)
        st.session_state[HISTORY_KEY].append({"position": len(context), "predicted": predicted})
        context.append(predicted[0])
    if len(context) + steps > SEQUENCE_LENGTH + 1:
        st.caption("The sequence is full; start a new prompt.")
        return
    probabilities, predicted = mtp.predict(model["network"], context, steps)
    show_sequence(context, predicted, probabilities)
    show_figure(mtp.plot_drafts(probabilities, context))
    history = st.session_state[HISTORY_KEY]
    if history and steps > 1:
        st.markdown("##### Were the drafts right?")
        st.caption("Speculative decoding keeps a draft when the main model later agrees. Each tick is a main pass saved.")
        st.dataframe(draft_table(history, context, steps))


def render() -> None:
    intro(
        "How far ahead can a model see?",
        "Words of four to six letters are joined at random. Two letters into a word the rest of it is settled; which word "
        "comes next is not. The main head predicts the next letter, and each extra depth one letter further, reading the "
        "letters in between.",
        ["In the sequence figure, probability should collapse at every line, where a new word starts, and nowhere else.",
         "The drafts further ahead are unsure at the same places.",
         "Speculative generation, on the next page, turns these drafts into speed."],
    )
    settings, inside, results = page_sections()
    row = setting_row(settings)
    depths = int(row.number_input("Letters ahead, beyond the next", 1, 4, 2, key="mtp_depths"))
    steps = int(row.number_input("Training steps", 50, 3000, 800, step=50, key="mtp_steps"))
    blocks = int(row.number_input("Main blocks", 1, 4, 2, key="mtp_blocks"))
    seed = int(row.number_input("Seed", 0, 1000, 0, key="mtp_seed"))
    with inside:
        model_sections(
            "mtp",
            {"The generator": ModelView(lambda: mtp.build_network(depths + 1, blocks)[0])},
            {"The network": mtp.build_network},
        )
    with results:
        run_panel("mtp", train, depths + 1, blocks, steps, seed, label="Train")
    model = st.session_state.get(MODEL_KEY)
    if model is None:
        return
    with results:
        st.caption("Dictionary: " + "  ".join(mtp.to_text(word) for word in model["words"]))
        st.markdown("##### One sequence, letter by letter")
        row = int(st.number_input("Held-out sequence", 0, mtp.NUM_HELD_OUT - 1, 0, key="mtp_row"))
        show_figure(mtp.plot_sequence(model["network"], model["held_out"], model["steps"], row))
        st.markdown("##### Where in a word is it sure?")
        st.caption("Rows are the letter the model stands on. A depth also reads the true letters up to its target, so it is "
                   "exact when those settle the word and unsure when its target opens a new one.")
        show_figure(mtp.plot_by_letter(model["network"], model["held_out"], model["steps"]))
        play(model)
        with st.expander("Accuracy during training, where the future is determined"):
            st.dataframe(model["accuracy"].round(3))
