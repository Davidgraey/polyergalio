"""Frequency domain attention tab: FDA and FDMA transformers, as encoder and decoder, on the keyed cipher task."""

import pandas as pd
import streamlit as st
import NNet_frequency_attention_example as fda_example
from common import emit_figure, emit_metrics, emit_table, intro, page_sections, run_panel, setting_row
from page_runs import page_job
from model_view import ModelView, model_sections

PROMPT_LENGTH = 4


def parse_subdivisions(text: str) -> tuple:
    """Comma separated counts, such as '2, 8', as a tuple of ints; empty for blank text."""
    return tuple(int(part) for part in text.replace(" ", "").split(",") if part)


def configure(settings: dict) -> None:
    """Point the example module's constants at the chosen settings."""
    for name, value in settings.items():
        setattr(fda_example, name, value)
    fda_example.VOCAB_SIZE = fda_example.NUM_SYMBOLS + fda_example.NUM_KEYS
    fda_example.EVALUATE_EVERY = max(1, fda_example.TRAIN_STEPS // 5)
    fda_example.PROMPT_LENGTH = PROMPT_LENGTH
    fda_example.NUM_GENERATED = fda_example.SEQUENCE_LENGTH - PROMPT_LENGTH + 1


def problems_with(settings: dict, models: dict, tasks: list) -> list:
    """Settings the layers would reject, as messages."""
    problems = []
    if not tasks or not models:
        problems.append("Choose at least one task and one model.")
    heads, length = settings["NUM_HEADS"], settings["SEQUENCE_LENGTH"]
    if settings["HIDDEN_DIMENSION"] % heads:
        problems.append(f"Heads ({heads}) must divide the hidden dimension ({settings['HIDDEN_DIMENSION']}).")
    for name, subdivisions in models.items():
        if subdivisions is None:
            continue
        if not subdivisions or heads % len(subdivisions):
            problems.append(f"{name}: its {len(subdivisions)} head groups must divide the {heads} heads.")
        if any(count < 1 or length % count for count in subdivisions):
            problems.append(f"{name}: every subdivision count must divide the sequence length ({length}).")
    if "decoder" in tasks and settings["CHUNK_SIZE"] > length:
        problems.append("The decoder chunk size cannot exceed the sequence length.")
    return problems


READINGS = {
    "training": ("Learning, and reach", "The right panel is the test: accuracy should not depend on how far the key is. A model of short spans "
                 "only knows the key where it stands."),
    "key_swap": ("Is it the key that decides?", "The same sequences, with their key exchanged. A bright diagonal means the answers switch "
                 "cipher with the key, so the key causes them. Rows that look alike mean the key is not being read."),
    "gates": ("How far each head looks", "Left, what each head's filter passes; right, the same filter as weights over distances. The spike "
              "one step back reads the symbol to be enciphered; anything broad carries the key."),
}


def run(settings: dict, tasks: list, models: dict) -> None:
    """Train every chosen model on every chosen task and show how each uses the key."""
    configure(settings)
    results = fda_example.run(tasks=tuple(tasks), models=models)
    for task, result in results.items():
        emit_metrics(**{f"{task}: {name}": float(row["held-out accuracy"]) for name, row in result["rows"].items()})
        for name, figure in result["figures"].items():
            title, reading = READINGS[name]
            emit_figure(f"{task.capitalize()}. {title}", figure, reading)
        emit_table(f"{task.capitalize()} summary", pd.DataFrame.from_dict(result["rows"], orient="index"))


def render() -> None:
    intro(
        "Can a layer look near and far at the same time?",
        "Each sequence carries a key somewhere that names a cipher, and every answer is that cipher applied to the symbol "
        "just before. So a layer needs its neighbour, and also a key that may be anywhere. FDA lets every head filter the "
        "whole sequence; FDMA gives groups of heads shorter and shorter spans, down to a few positions.",
        ["Accuracy by distance from the key: flat is good.",
         "Swap the key and see whether the answers follow.",
         "'FDMA (8)' only has short spans. It is there to fail, and to show where."],
    )
    settings_column, inside, results = page_sections()
    with settings_column:
        tasks = st.multiselect("Tasks", list(fda_example.TASKS), ["encoder"], key="fda_tasks")
        st.caption("**encoder**: key anywhere, every symbol labelled at once. **decoder**: key first, next-token prediction, then greedy generation.")
        chosen = st.multiselect("Models", list(fda_example.MODELS), list(fda_example.MODELS), key="fda_models")
        row = setting_row(st)
        train_steps = int(row.number_input("Training steps", 10, 3000, 500, step=50, key="fda_steps"))
        extra = row.text_input("Extra FDMA subdivisions, one count per head group", "", key="fda_extra", placeholder="e.g. 2, 8")
        models = {name: fda_example.MODELS[name] for name in chosen}
        try:
            subdivisions = parse_subdivisions(extra)
        except ValueError:
            subdivisions = None
            st.warning("Subdivisions must be whole numbers separated by commas.")
        if subdivisions:
            models[f"FDMA {subdivisions}"] = subdivisions
        settings = {"TRAIN_STEPS": train_steps}
        model_options = st.expander("Model settings")
        model_options.caption("The refinement adds local structure at several scales to FDA; FDMA has none, its short spans are "
                              "its local mixing. Chunk size: positions sharing one decoder gate; 1 is exact and slowest.")
        with setting_row(model_options):
            settings.update({
                "HIDDEN_DIMENSION": int(st.number_input("Hidden dim", 8, 128, 32, step=8, key="fda_hidden")),
                "NUM_HEADS": int(st.number_input("Heads", 1, 16, 4, key="fda_heads")),
                "NUM_BLOCKS": int(st.number_input("Blocks", 1, 4, 2, key="fda_blocks")),
                "NUM_BANDS": int(st.number_input("Gate bands", 2, 64, 16, key="fda_bands")),
                "BAND_SPACING": st.selectbox("Band spacing", ["linear", "log"], key="fda_spacing"),
                "USE_WRM": st.checkbox("FDA wavelet refinement", True, key="fda_wrm"),
                "CHUNK_SIZE": int(st.number_input("Decoder chunk size", 1, 64, 4, key="fda_chunk")),
            })
        with setting_row(st.expander("Training and data")):
            settings.update({
                "LEARNING_RATE": float(st.number_input("Learning rate", 1e-4, 0.1, 3e-3, step=1e-3, format="%.4f", key="fda_lr")),
                "BATCH_SIZE": int(st.number_input("Batch size", 4, 256, 32, step=4, key="fda_batch")),
                "SEED": int(st.number_input("Seed", 0, 1000, 0, key="fda_seed")),
                "SEQUENCE_LENGTH": int(st.selectbox("Sequence length", [16, 32, 64], index=1, key="fda_length")),
                "NUM_SYMBOLS": int(st.number_input("Symbols", 2, 26, 8, key="fda_symbols")),
                "NUM_KEYS": int(st.number_input("Keys (ciphers)", 1, 16, 4, key="fda_keys")),
                "NOISE": float(st.number_input("Decoder noise", 0.0, 0.9, 0.2, step=0.05, key="fda_noise")),
            })

    problems = problems_with(settings, models, tasks)
    with results:
        for problem in problems:
            st.warning(problem)
        if problems:
            return
        with inside:
            if page_job() is None:
                configure(settings)
            model_sections(
                "fda",
                {f"{name}, {task}": ModelView(lambda task=task, name=name: fda_example.build_model(task, models[name])["network"])
                 for task in tasks for name in models},
                {"The attention": fda_example.attention_config, "An encoder block": fda_example.encoder_block,
                 "The model": fda_example.build_model},
            )
        run_panel("fda", run, settings, tasks, models, label=f"Train {len(models) * len(tasks)} networks")
