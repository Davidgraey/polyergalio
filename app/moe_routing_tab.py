"""Mixture-of-experts routing page: who gets sent where, and what each expert turns out to know."""

import matplotlib.pyplot as plt
import NNet_moe_routing_example as moe_example
import pandas as pd
import streamlit as st
from common import emit_figure, emit_metrics, emit_table, intro, page_sections, run_panel, setting_row
from page_runs import page_job
from model_view import ModelView, model_sections
from example_utilities import seed_layers, smooth
from polyergalio.models.constants import TOKEN_OFFSET
from polyergalio.models.layers.mixture.mixture_constants import RoutingUnit, VotingMode

TASKS = {"token": moe_example.token_task, "sample": moe_example.sample_task}
DESCRIPTIONS = {
    "token": "**token**: one substitution cipher; every position votes for its own experts.",
    "sample": "**sample**: several ciphers, named by a key token at the front; one vote on the pooled sequence "
              "sends all its tokens through the same experts.",
    "weight": "**weight**: each chosen expert is scaled by its vote.",
    "gate": "**gate**: chosen experts are switched fully on, the rest off.",
}


def configure(settings: dict) -> None:
    """Point the example module's constants at the chosen settings."""
    for name, value in settings.items():
        setattr(moe_example, name, value)
    moe_example.NUM_TOKENS = TOKEN_OFFSET + moe_example.VOCAB_SIZE + moe_example.NUM_CIPHERS
    moe_example.NUM_TRAIN = int(0.8 * moe_example.NUM_SAMPLES)
    moe_example.PRINT_EVERY = max(1, moe_example.TRAIN_STEPS // 4)


def run(settings: dict, routing_units: list, voting_modes: list) -> None:
    """Train one network per routing unit and voting mode, and take each apart expert by expert."""
    configure(settings)
    seed_layers(settings["SEED"])
    results = {}
    for route_by in routing_units:
        data = TASKS[route_by]()
        for mode in voting_modes:
            results[route_by, mode] = moe_example.run_example(route_by, mode, data)
    emit_metrics(**{f"{route_by}, {mode}": result["accuracy"] for (route_by, mode), result in results.items()})
    for (route_by, mode), result in results.items():
        emit_figure(f"Routed by {route_by}, votes as {mode}s: who goes where", result["routing_figure"],
                    "Left, how busy each expert is. Middle, which labels it serves: rows that differ mean the voter has "
                    "learned to tell labels apart. Right, the bias the voter adds to keep the load even.")
        emit_figure(f"Routed by {route_by}, votes as {mode}s: what each expert knows", result["ablation_figure"],
                    "Each column silences one expert and asks again. A pale cell is knowledge only that expert has. A solid "
                    "column means nobody would miss it: routing can look specialized without being needed.")
    figure, axis = plt.subplots(figsize=(10, 4.6))
    for (route_by, mode), result in results.items():
        axis.plot(smooth(result["history"]["loss"]), label=f"{route_by}, {mode}")
    axis.set(xlabel="step", ylabel="loss")
    axis.legend()
    figure.tight_layout()
    emit_figure("Training loss", figure)
    if len(results) > 1:
        emit_table("Held-out accuracy", pd.DataFrame(
            {mode: [results[route_by, mode]["accuracy"] for route_by in routing_units] for mode in voting_modes},
            index=pd.Index(routing_units, name="routed by"),
        ).round(3))


def render() -> None:
    intro(
        "Who does what in a mixture of experts?",
        "A voter sends each input to a few of several small networks. When every token votes for itself, it can only use "
        "its own content. When the whole sequence votes once, a key token at the front can pick the experts for all the "
        "others, and here that vote is the only way the key can reach them.",
        ["Compare routing with silencing: being sent somewhere is not the same as needing it.",
         "Routed by sample, each cipher should end up with an expert it cannot do without.",
         "Set load balancing to 0 and see whether one expert takes all the work."],
    )
    settings_column, inside, results = page_sections()
    with settings_column:
        row = setting_row(st)
        routing_units = row.multiselect("Who votes", [unit.value for unit in RoutingUnit], [RoutingUnit.SAMPLE.value], key="moe_units")
        voting_modes = row.multiselect("How votes count", [mode.value for mode in VotingMode], [VotingMode.WEIGHT.value], key="moe_modes")
        for name in routing_units + voting_modes:
            st.caption(DESCRIPTIONS[name])
        row = setting_row(st)
        settings = {
            "NUM_EXPERTS": int(row.number_input("Routed experts", 2, 16, moe_example.NUM_EXPERTS, key="moe_routed")),
            "TOP_K": int(row.number_input("Experts per input", 1, 16, 2, key="moe_topk")),
            "NUM_SHARED_EXPERTS": int(row.number_input("Shared experts", 0, 8, 1, key="moe_shared")),
            "LOAD_BALANCING": float(row.number_input("Load balancing", 0.0, 1.0, 0.1, step=0.05, key="moe_balance")),
            "TRAIN_STEPS": int(row.number_input("Training steps", 10, 3000, 600, step=50, key="moe_steps")),
        }
        with setting_row(st.expander("Model and training")):
            settings.update({
                "HIDDEN_DIM": int(st.number_input("Hidden dim", 4, 128, 24, step=4, key="moe_hidden")),
                "LEARNING_RATE": float(st.number_input("Learning rate", 1e-4, 0.1, 5e-3, step=1e-3, format="%.4f", key="moe_lr")),
                "BATCH_SIZE": int(st.number_input("Batch size", 8, 512, 128, step=8, key="moe_batch")),
                "SEED": int(st.number_input("Seed", 0, 1000, 0, key="moe_seed")),
            })
        with setting_row(st.expander("Data")):
            settings.update({
                "NUM_SAMPLES": int(st.number_input("Sequences (80% train)", 200, 10000, 2000, step=100, key="moe_samples")),
                "VOCAB_SIZE": int(st.number_input("Vocabulary", 2, 32, 8, key="moe_vocab")),
                "NUM_CIPHERS": int(st.number_input("Ciphers (sample task)", 2, 16, 4, key="moe_ciphers")),
                "MIN_LENGTH": int(st.number_input("Shortest sequence", 1, 32, 4, key="moe_min_length")),
                "MAX_LENGTH": int(st.number_input("Longest sequence", 1, 64, 8, key="moe_max_length")),
            })
    with results:
        problems = []
        if not routing_units or not voting_modes:
            problems.append("Choose who votes and how votes count.")
        if settings["TOP_K"] > settings["NUM_EXPERTS"]:
            problems.append("An input cannot go to more experts than there are.")
        if settings["MIN_LENGTH"] > settings["MAX_LENGTH"]:
            problems.append("The shortest sequence cannot be longer than the longest.")
        for problem in problems:
            st.warning(problem)
        if problems:
            return
        with inside:
            if page_job() is None:
                configure(settings)
            model_sections(
                "moe",
                {f"{unit} votes, {mode}": ModelView(lambda unit=unit, mode=mode: moe_example.build_network(unit, mode))
                 for unit in routing_units for mode in voting_modes},
                {"The network": moe_example.build_network},
            )
        run_panel("moe", run, settings, routing_units, voting_modes, label="Train")
