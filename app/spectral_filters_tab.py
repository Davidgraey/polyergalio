"""Spectral filters page: which positions a Spectre, latent Spectre or latent attention layer learns to read."""

import NNet_spectre_latent_example as example
import numpy as np
import pandas as pd
import spectre_layer_convergence as convergence
import streamlit as st
from common import emit_figure, emit_metrics, emit_table, intro, page_sections, run_panel, setting_row
from model_view import ModelView, model_sections
from example_utilities import seed_layers
from polyergalio.models.layers.attention.spectre_layers import SpectreAttention
from polyergalio.visuals.explanation_visuals import plot_spectral_gate

QUESTIONS = {
    "shift": "copy the token one position back",
    "smooth": "average a three-token window",
    "mean": "average every token",
    "similar": "average the tokens that look alike, wherever they are",
}


def compare(task: str, chosen: list, steps: int, seed: int) -> None:
    """Train the chosen layers on one task and lay what each reads beside what it should read."""
    seed_layers(seed)
    train_set = example.draw_set(task, example.TRAIN_SAMPLES, seed)
    test_set = example.draw_set(task, example.TEST_SAMPLES, seed + 1)
    models = {name: layer for name, layer in example.build_models(example.SEQUENCE_LENGTH, example.HIDDEN_DIM, example.NUM_HEADS).items()
              if name in chosen}
    rows, _, _ = example.compare(models, train_set, test_set, steps)
    baseline = float(test_set[1].var())
    best = min(rows, key=lambda row: row["test mse"])
    emit_metrics(closest=best["model"], its_test_error=best["test mse"], answering_the_average=baseline)
    emit_figure("Which input moves which output", example.draw_influence(task, models, test_set[0][:example.INFLUENCE_SAMPLES], chosen),
                "Row by row: the inputs an output position listens to. A diagonal one step off the centre is \"look one back\"; "
                "a full square is \"look everywhere\". A lone dot in a corner is the Fourier transform wrapping the end of "
                "the sequence round to its start.")
    for name, layer in models.items():
        if name == "Spectre band=0":
            layer.train()
            layer.forward(test_set[0])
            ideal = {"shift": [1], "smooth": [-1, 0, 1], "mean": range(-layer.fft_length // 2, layer.fft_length // 2)}.get(task)
            lags = np.arange(layer.fft_length) - layer.fft_length // 2
            wanted = None if ideal is None else np.isin(lags, list(ideal)) / len(list(ideal))
            emit_figure("The same thing as a filter", plot_spectral_gate(layer.gate, layer.fft_length, name, wanted),
                        "Spectre never compares tokens. It multiplies the sequence's spectrum by a gate, which equals sliding "
                        "one set of weights along the sequence. Heads can differ in sign and size because a projection "
                        "follows; the shape is what counts. The band is the spread over sequences.")
            layer.eval()
    emit_table("Cost and error", pd.DataFrame(rows).set_index("model").round(4))


def converge(seeds: int, steps: int) -> None:
    """The shift task over several seeds, with and without memory tokens."""
    convergence.STEPS = steps
    layers, curves = {}, {}
    for name, settings in convergence.CONFIGURATIONS.items():
        layers[name], curves[name] = zip(*(convergence.train(seed, **settings) for seed in range(seeds)))
    emit_metrics(**{f"{name} median error": float(np.median([errors[-1] for errors in runs])) for name, runs in curves.items()})
    emit_figure("Every seed, three set-ups", convergence.plot_convergence(curves),
                "The bare layer stops improving early on every seed, so this is not bad luck in training.")
    emit_figure("The bare layer's filter", convergence.draw_filter(layers["plain"][0], "bare layer"),
                "It is the right filter: weight 1, one step back. What is left is the wrap-around. The same filter hands the "
                "last token to the first position, whose answer is 0.")
    emit_figure("With memory tokens", convergence.draw_filter(layers["memory"][0], f"with {convergence.MEMORY_TOKENS} memory tokens"),
                "A few learned tokens in front of the sequence put a gap between its two ends, and the conflict is gone.")


def render() -> None:
    intro(
        "What does a sequence layer read, and does it read the right thing?",
        "Four copying tasks have a known answer to \"which positions should this output look at?\", so what a layer "
        "learned can be laid beside what it should have learned. Spectre layers filter the sequence through its spectrum; "
        "latent attention compares tokens and knows nothing about positions.",
        ["On 'shift', latent attention stays blank: without positions there is no \"one step back\".",
         "On 'similar', the tables turn: the answer depends on content, which a filter cannot see.",
         "The gate and the influence map are two views of one thing."],
    )
    settings, inside, results = page_sections()
    mode = settings.radio("Look at", ["What each layer reads", "Why the bare layer plateaus"], horizontal=True, key="filters_mode")
    if mode == "What each layer reads":
        task = settings.selectbox("Task", example.TASKS, format_func=lambda name: f"{name}: {QUESTIONS[name]}", key="filters_task")
        names = list(example.build_models(example.SEQUENCE_LENGTH, example.HIDDEN_DIM, example.NUM_HEADS))
        chosen = settings.multiselect("Layers", names, default=list(example.SHOWN), key="filters_models")
        row = setting_row(settings)
        steps = int(row.number_input("Training steps", 50, 2000, example.STEPS, step=50, key="filters_steps"))
        seed = int(row.number_input("Seed", 0, 9999, 0, key="filters_seed"))
        with inside:
            model_sections(
                "filters",
                {name: ModelView(lambda name=name: example.build_models(example.SEQUENCE_LENGTH, example.HIDDEN_DIM, example.NUM_HEADS)[name])
                 for name in chosen or names},
                {"The layers": example.build_models},
            )
        with results:
            if chosen:
                run_panel("filters", compare, task, chosen, steps, seed, label="Train and look")
            else:
                st.warning("Choose at least one layer.")
    else:
        row = setting_row(settings)
        seeds = int(row.number_input("Seeds", 1, 8, 3, key="filters_seeds"))
        steps = int(row.number_input("Training steps", 100, 2000, convergence.STEPS, step=100, key="filters_converge_steps"))
        with inside:
            model_sections(
                "filters_converge",
                {name: ModelView(lambda options=options: SpectreAttention(
                    convergence.SEQUENCE_LENGTH, convergence.FEATURES, num_heads=convergence.HEADS, **options
                )) for name, options in convergence.CONFIGURATIONS.items()},
                classes=(SpectreAttention,),
            )
        with results:
            run_panel("filters_converge", converge, seeds, steps, label="Train every seed")
