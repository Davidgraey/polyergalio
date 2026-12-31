"""Pooled attention page: classify from one summary vector, and what mean pooling cannot see."""

import pandas as pd
import streamlit as st
from common import emit_figure, emit_metrics, emit_table, intro, page_sections, run_panel, setting_row
from polyergalio.models.layers import SpectrePooledAttention
from polyergalio.models.layers.attention.spectre_layers import SpectreAttention
from model_view import ModelView, model_sections
from example_utilities import seed_layers
from NNet_spectre_pooled_example import (
    TASKS,
    TARGET_VOCAB_SIZE,
    accuracy_table,
    build_head,
    build_marker_model,
    build_mixer,
    build_text_model,
    checkpoints_for,
    compare_models,
    models_for,
    plot_classification,
    plot_marker,
    plot_pairs,
    plot_profile,
    prepare_task,
    profile_mixers,
)

QUESTIONS = {
    "next sentence": "does sentence B follow sentence A?",
    "marker position": "is the marker in the first half? (padded)",
    "marker position, fixed length": "is the marker in the first half? (no padding)",
}


def run_classification(
    task_name: str, kinds: list, length: int, hidden: int, heads: int, latents: int, steps: int,
    learning_rate: float, batch_size: int, seeds: int, seed: int,
) -> None:
    """Train each chosen model on the task, compare held-out accuracy, and show what each answer rests on."""
    seed_layers(seed)
    task = prepare_task(
        task_name, hidden=hidden, heads=heads, length=length, batch_size=batch_size, seed=seed, latents=latents
    )
    checkpoints = checkpoints_for(steps)
    parameters, accuracies, losses, networks = compare_models(
        task, kinds, steps, learning_rate, tuple(range(seeds)), checkpoints
    )
    rows = accuracy_table(task, parameters, accuracies, checkpoints)
    emit_metrics(**{row["model"]: row[f"step {checkpoints[-1]}"] for row in rows})
    emit_figure("Learning", plot_classification(task, accuracies, losses, checkpoints, task_name),
                "Lines are means over seeds and bands their range. Chance is one half.")
    if task_name == "marker position, fixed length":
        emit_figure("Can it tell positions apart?", plot_marker(task, networks, length, hidden),
                    "One marker slides along the same sequences. The right answer flips in the middle. Mean pooling gives one "
                    "flat answer, because averaging a filtered sequence keeps only its overall level. The pooled layer "
                    "weights positions, and the weights on the right are where it learned to cut.")
    if task.processor is not None and "pooled" in networks:
        emit_figure("Which words decide", plot_pairs(networks["pooled"], task),
                    "Each token is hidden in turn. Green ones made \"B follows A\" more likely, red ones less. Subjects that "
                    "match across the two sentences and verbs from one routine should stand out.")
    emit_table("Held-out accuracy by training step", pd.DataFrame(rows).set_index("model").round(3))


def run_profile(length: int, hidden: int, heads: int, batch: int, memory_tokens: int, latents: int) -> None:
    """Time and memory of the mixers on random input."""
    rows = profile_mixers(length, hidden, heads, batch, memory_tokens, latents)
    frame = pd.DataFrame(rows).set_index("layer")
    base, pooled = frame.iloc[0], frame.iloc[1]
    emit_metrics(forward_time_against_Spectre=float(pooled["forward ms"] / base["forward ms"]),
                 backward_time_against_Spectre=float(pooled["backward ms"] / base["backward ms"]),
                 peak_memory_against_Spectre=float(pooled["backward peak MB"] / base["backward peak MB"]))
    emit_figure("Time and memory", plot_profile(rows),
                "The pooled layer never builds the mixed sequence, only its summary, so it keeps less for the backward pass. "
                "Time is the median of three runs, in float32.")
    emit_table("Measurements", frame.round(2))


def render() -> None:
    intro(
        "How should a sequence become one vector?",
        "To classify a sequence it has to be summed up. Averaging is the usual way, but after a spectral filter it throws "
        "away position altogether when nothing is padded. SpectrePooledAttention folds a learned weight per position "
        "into the filter itself and returns the summary directly.",
        ["Start with the fixed-length marker task: one model stays at chance however long it trains.",
         "On sentence pairs, look at which words carry the decision.",
         "Reading the [CLS] position, as BERT does, is a strong rival when there is a [CLS] to read."],
    )
    settings, inside, results = page_sections()
    mode = settings.radio("Look at", ["What it can tell apart", "What it costs"], horizontal=True, key="spp_mode")
    if mode == "What it costs":
        row = setting_row(settings)
        length = int(row.number_input("Sequence length", 16, 2048, 256, step=16, key="spp_plength"))
        hidden = int(row.number_input("Hidden dim", 8, 1024, 256, step=8, key="spp_phidden"))
        heads = int(row.number_input("Heads", 1, 32, 8, key="spp_pheads"))
        latents = int(row.number_input("Summaries", 1, 16, 1, key="spp_platents"))
        batch = int(row.number_input("Batch size", 1, 32, 2, key="spp_pbatch"))
        memory_tokens = int(row.number_input("Memory tokens", 0, 256, 0, step=16, key="spp_pmemory"))
        if hidden % heads:
            results.warning("Hidden dim must be divisible by the head count.")
            return
        with inside:
            model_sections(
                "spp_profile",
                {
                    "Spectre": ModelView(lambda: SpectreAttention(length, hidden, num_heads=heads, memory_tokens=memory_tokens, use_wrm=False)),
                    "SpectrePooled": ModelView(lambda: SpectrePooledAttention(
                        length, hidden, num_heads=heads, memory_tokens=memory_tokens, num_latent_projections=latents
                    )),
                },
                classes=(SpectreAttention, SpectrePooledAttention),
            )
        with results:
            run_panel("spp_profile", run_profile, length, hidden, heads, batch, memory_tokens, latents, label="Measure")
        return

    task_name = settings.selectbox("Task", TASKS, index=2, format_func=QUESTIONS.get, key="spp_task")
    options = models_for(task_name)
    kinds = settings.multiselect("Models", list(options), default=list(options), format_func=options.get, key=f"spp_kinds_{task_name}")
    row = setting_row(settings)
    steps = int(row.number_input("Training steps", 50, 3000, 400, step=50, key="spp_steps"))
    seeds = int(row.number_input("Seeds per model", 1, 8, 2, key="spp_seeds"))
    with setting_row(settings.expander("Model and training")):
        length = int(st.number_input("Sequence length", 16, 128, 40, step=8, key="spp_length"))
        hidden = int(st.number_input("Hidden dim", 4, 128, 32, step=4, key="spp_hidden"))
        heads = int(st.number_input("Heads", 1, 16, 4, key="spp_heads"))
        latents = int(st.number_input("Summaries", 1, 16, 1, key="spp_latents"))
        learning_rate = float(st.number_input("Learning rate", 0.0001, 0.1, 0.003, step=0.001, format="%.4f", key="spp_lr"))
        batch_size = int(st.number_input("Batch size", 8, 128, 32, step=8, key="spp_batch"))
        seed = int(st.number_input("Data seed", 0, 9999, 0, key="spp_seed"))
    if not kinds or hidden % heads:
        results.warning("Choose at least one model, and a hidden dim divisible by the head count.")
        return
    text_task = task_name == "next sentence"
    with inside:
        model_sections(
            "spp",
            {
                options[kind]: ModelView(lambda kind=kind: build_text_model(kind, TARGET_VOCAB_SIZE, 0, length, hidden, heads, latents)
                                         if text_task else build_marker_model(kind, length, hidden, heads, latents))
                for kind in kinds
            },
            {"The mixer": build_mixer, "The classifier on top": build_head,
             "Both together": build_text_model if text_task else build_marker_model},
        )
    with results:
        run_panel("spp_classify", run_classification, task_name, kinds, length, hidden, heads, latents, steps,
                  learning_rate, batch_size, seeds, seed, label="Train and compare")
