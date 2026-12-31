"""Incremental SVD page: streaming components, forgetting, output forms, and the shape of every array involved."""

import numpy as np
import pandas as pd
import streamlit as st
from common import edit_table, emit_figure, emit_metrics, emit_table, intro, page_sections, run_panel, setting_row
from model_view import ModelView, model_sections
from incremental_svd_example import (
    FORMS,
    layer_shapes,
    one_shot,
    plot_components,
    plot_convergence,
    plot_decay,
    plot_forms,
    plot_shapes,
    print_shapes,
    stream_history,
)
from polyergalio.generators import RandomDatasetGenerator
from polyergalio.models.layers import FullyConnectedLayer, StandardizeLayer
from polyergalio.models.layers.decomposition_layer import IncrementalSVDLayer
from polyergalio.models.network import Network
from polyergalio.utilities import standardize_data

SCENARIOS = {"stationary": "correlated", "covariance shift halfway": "drift"}


def build_network(features: int, output_dimension: int, form: str, num_components: int, decay_rate: float) -> Network:
    """StandardizeLayer, IncrementalSVDLayer, then a linear head, as the example wires them."""
    net = Network(name="incremental_svd", input_shape=(features,))
    node = net.connect(StandardizeLayer(features), net.input, name="normalize")
    layer = IncrementalSVDLayer(
        features, num_components=num_components, output_dimension=output_dimension, output_form=form, decay_rate=decay_rate
    )
    node = net.connect(layer, node, name="svd")
    net.output = net.connect(
        FullyConnectedLayer(output_dimension, 1, activation_type="linear", is_output=True), node, name="head"
    )
    return net


def generate_frame(samples: int, features: int, scenario: str, seed: int):
    """Correlated features, stationary or with a covariance change halfway, as (table, meta)."""
    x, _, _ = RandomDatasetGenerator(random_seed=seed).generate(
        "factor", factor_task=SCENARIOS[scenario], num_samples=samples, num_features=features, verbose=False
    )
    return pd.DataFrame(x, columns=[f"F{i}" for i in range(features)]), {"scenario": scenario}


def run(x, shifted: bool, first: int, size: int, num_components: int, output_dimension: int, form: str, standardize: bool,
        decay_rate: float) -> None:
    """Stream the rows through the layer, then show what the components are and how they got there."""
    features = x.shape[1]
    values, vectors, _ = one_shot(x)
    layer = IncrementalSVDLayer(
        features, num_components=num_components, output_dimension=output_dimension, output_form=form,
        standardize=standardize, decay_rate=decay_rate,
    ).train()
    history = stream_history(layer, x, first, size, vectors)
    held = layer.singular_values.size
    print_shapes(layer, size)
    match = history.iloc[-1][[f"cos{i}" for i in range(held)]].to_numpy(dtype=float)
    needed = int(np.searchsorted(np.cumsum(layer.explained_variance_ratio), 0.9) + 1)
    emit_metrics(batches=len(history), components_for_90_percent=min(needed, held),
                 last_turn_in_radians=float(layer.eigenvector_change), worst_match_with_one_shot=float(match.min()))
    emit_figure("What the components are", plot_components(layer),
                "Each row on the left is a recipe: features of the same colour rise together in that component. The right "
                "panel says how many components are worth keeping.")
    emit_figure("How they settled", plot_convergence(history, held),
                "The turn shrinks as rows arrive; once it is small the layer can be frozen. The match is against a "
                "decomposition that sees every row at once.")
    if shifted:
        half = (np.arange(len(x)) >= len(x) // 2).astype(int)
        rates = tuple(dict.fromkeys((1.0, decay_rate if decay_rate < 1 else 0.8)))
        emit_figure("Remembering and forgetting", plot_decay(x, half, rates, size),
                    "The features' correlations change at the dashed line. Without decay the layer averages the old world "
                    "with the new; with decay it follows.")
    if features >= 2:
        emit_figure("The three output forms", plot_forms(x),
                    "Same rows, first two outputs. All three are uncorrelated. Whitened components have equal spread, "
                    "projections keep each component's variance, and the orthogonalized form stays closest to the original features.")
    emit_figure("The arrays, drawn to scale", plot_shapes(layer, size))
    emit_table("Components against the one-shot SVD", pd.DataFrame({
        "component": np.arange(held), "eigenvalue": layer.eigenvalues, "one-shot eigenvalue": values[:held],
        "explained variance": layer.explained_variance_ratio, "|cos| with one-shot": match,
    }).round(4))
    emit_table("Shapes", pd.DataFrame(
        [{"array": name, "shape": str(shape), "meaning": meaning} for name, shape, meaning in layer_shapes(layer, size)]
    ))


def render() -> None:
    intro(
        "Which directions does the data really vary in, and can they be learned from a stream?",
        "Correlated features carry fewer independent facts than there are columns. The singular value decomposition finds "
        "those directions; this layer keeps them up to date batch by batch, without storing the rows, so a network can use "
        "decorrelated inputs from the first batches on.",
        ["Read a component as a recipe over features, then see how much variance it is worth.",
         "Choose 'covariance shift halfway' and compare decay rates: how fast should it forget?",
         "Shrink the batch to one row; the answer should not change."],
    )
    settings, inside, results = page_sections()
    row = setting_row(settings, "Data")
    samples = int(row.number_input("Rows", 200, 5000, 3000, step=200, key="svd_samples"))
    features = int(row.number_input("Features", 2, 24, 8, key="svd_features"))
    scenario = row.selectbox("Scenario", SCENARIOS, key="svd_scenario")
    seed = int(row.number_input("Seed", 0, 9999, 0, key="svd_seed"))
    row = setting_row(settings, "Layer")
    decay_rate = float(row.number_input("Decay rate", 0.5, 1.0, 0.99, step=0.01, format="%.2f", key="svd_decay"))
    num_components = int(row.number_input("Components kept", 1, features, features, key=f"svd_components_{features}"))
    form = row.selectbox("Output form", FORMS, key="svd_form")
    output_dimension = features
    if form != "orthogonalized":
        output_dimension = int(row.number_input("Output dimension", 1, num_components, min(num_components, 4), key=f"svd_output_{num_components}"))
    standardize = row.checkbox("Standardize outputs", value=True, key="svd_standardize")
    size = int(row.number_input("Batch size", 1, 1000, 100, key="svd_batch"))
    first = int(row.number_input("First batch", 1, 1000, 100, key="svd_first"))
    with settings:
        frame, meta, _ = edit_table(
            "svd", (samples, features, scenario, seed), lambda: generate_frame(samples, features, scenario, seed)
        )
    with results:
        raw = frame.select_dtypes("number").dropna().to_numpy(dtype=float)
        if raw.shape[1] != features:
            st.warning(f"The table has {raw.shape[1]} numeric columns; set Features to match.")
            return
        with inside:
            model_sections(
                "svd",
                {"In a network": ModelView(lambda: build_network(features, output_dimension, form, num_components, decay_rate))},
                {"The network": build_network},
            )
        shifted = meta is not None and SCENARIOS[meta["scenario"]] == "drift"
        run_panel("svd", run, standardize_data(raw), shifted, first, size, num_components, output_dimension, form, standardize,
                  decay_rate, label="Stream the rows")
