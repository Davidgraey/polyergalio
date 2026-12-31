"""Clustering layers page: prototype layers trained alone and inside an encoder -> layer -> classifier network."""

import numpy as np
import pandas as pd
import streamlit as st
from clustering_tab import scenario_controls, select_clusters
from common import emit_figure, emit_metrics, emit_table, intro, page_sections, run_panel, setting_row
from model_view import ModelView, model_sections
from NNet_clustering_layers_example import (
    ANNEAL,
    ENERGY_WEIGHT,
    HIDDEN_DIM,
    LAYER_NAMES,
    LEARNING_RATE,
    PROTOTYPE_RATE,
    SUPERVISED_BATCH,
    SUPERVISED_EPOCHS,
    TEMPERATURE,
    UNSUPERVISED_BATCH,
    UNSUPERVISED_EPOCHS,
    build_classifier,
    build_layer,
    classify_supervised,
    cluster_unsupervised,
    draw_layouts,
    plot_classifier_training,
    plot_prototype_classes,
    plot_training,
)


def standardize(x: np.ndarray) -> np.ndarray:
    """Zero mean and unit spread per feature; constant features are only centered."""
    spread = x.std(axis=0)
    return (x - x.mean(axis=0)) / np.where(spread > 0, spread, 1.0)


def train(x, truth, scenario, layers, num_clusters, unsupervised, supervised) -> None:
    """Train each chosen layer alone, then optionally inside a classifier."""
    x = standardize(x)
    alone = {
        name: cluster_unsupervised(
            name, x, truth, num_clusters, unsupervised["epochs"], unsupervised["batch"], unsupervised["anneal"],
            temperature=unsupervised["temperature"],
        )
        for name in layers
    }
    table = {name: {"homogeneity alone": result["homogeneity"], "prototypes alone": result["layer"].num_prototypes,
                    "quantization error": result["history"][-1]["error"]} for name, result in alone.items()}
    note = "" if x.shape[1] == 2 else " Only the first two features are drawn."
    emit_figure("Trained alone: where the prototypes settle", draw_layouts(scenario, x, truth, alone),
                "Red marks are prototypes, joined where the layer has a lattice. A line stretched across empty space ties "
                "together prototypes that serve different clusters." + note)
    emit_figure("Trained alone: over the epochs", plot_training(alone),
                "Error falls as prototypes move in and as growing layers add more. The right panel is how decided the soft "
                "assignments are: annealing the temperature turns a blend of prototypes into a choice.")
    if supervised is not None:
        keep = truth >= 0
        _, classes = np.unique(truth[keep], return_inverse=True)
        trained = {
            name: classify_supervised(
                name, x[keep], classes, supervised["epochs"], supervised["batch"], supervised["learning_rate"],
                supervised["hidden"], supervised["energy_weight"], supervised["prototype_rate"],
                anneal=unsupervised["anneal"], temperature=unsupervised["temperature"],
            )
            for name in layers
        }
        for name, result in trained.items():
            table[name]["accuracy in a classifier"] = result["after"]
        best = max(trained, key=lambda name: trained[name]["after"])
        emit_metrics(best_classifier=best, its_accuracy=trained[best]["after"], rows_left_out=int(np.sum(~keep)))
        emit_figure("Inside a classifier: what each prototype stands for", plot_prototype_classes(trained, x[keep], classes),
                    "Everything the classifier sees passes through the layer, so this table is the network's reasoning: a "
                    "row that is dark in one column is a prototype that means one class. A class spread over rows has "
                    "several typical forms.")
        emit_figure("Inside a classifier: training", plot_classifier_training(trained))
    emit_table("Every layer", pd.DataFrame(table).T.rename_axis("layer").round(3))


def render() -> None:
    intro(
        "Can a cluster be a layer?",
        "These layers hold prototypes and pass on how close each input is to them, softly enough for gradients to flow. "
        "Alone, they cluster by their own energy. Between an encoder and a classifier, the classification loss moves the "
        "prototypes too, and the network has to route its decision through a few readable points.",
        ["In the prototype table, does each prototype stand for one class?",
         "How many prototypes the growing layers ask for, and how many they end up using.",
         "Whether assignments become decided as the temperature is annealed."],
    )
    settings, inside, results = page_sections()
    layers = settings.multiselect("Layers", LAYER_NAMES, default=list(LAYER_NAMES), key="layers_layers")
    row = setting_row(settings)
    epochs = int(row.number_input("Epochs", 1, 500, UNSUPERVISED_EPOCHS, step=10, key="layers_epochs"))
    temperature = float(row.number_input("Assignment temperature", 0.01, 5.0, TEMPERATURE, step=0.05, key="layers_temperature"))
    anneal = float(row.number_input("Anneal per epoch", 0.5, 1.0, ANNEAL, step=0.01, key="layers_anneal"))
    batch = int(row.number_input("Batch size", 10, 2000, UNSUPERVISED_BATCH, step=10, key="layers_batch"))
    supervised_on = row.checkbox("Also train inside a classifier", value=True, key="layers_supervised")
    scenario, config, seed = scenario_controls("layers", settings, 900)
    with settings:
        x, truth = select_clusters("layers", scenario, config, seed)
    with setting_row(settings.expander("Classifier")):
        supervised = dict(
            hidden=int(st.number_input("Hidden dim", 2, 64, HIDDEN_DIM, key="layers_hidden")),
            epochs=int(st.number_input("Classifier epochs", 1, 300, SUPERVISED_EPOCHS, step=10, key="layers_sup_epochs")),
            batch=int(st.number_input("Classifier batch size", 10, 2000, SUPERVISED_BATCH, step=10, key="layers_sup_batch")),
            learning_rate=float(st.number_input("Adam learning rate", 0.0005, 0.5, LEARNING_RATE, step=0.005, format="%.4f", key="layers_lr")),
            energy_weight=float(st.number_input("Weight of the clustering energy", 0.0, 2.0, ENERGY_WEIGHT, step=0.05, key="layers_energy")),
            prototype_rate=float(st.number_input("Prototype learning rate", 0.001, 1.0, PROTOTYPE_RATE, step=0.01, format="%.3f", key="layers_prototype_rate")),
        )
    classes = max(2, int(truth.max()) + 1)
    with inside:
        model_sections(
            "layers",
            {
                f"{name} in a classifier": ModelView(lambda name=name: build_classifier(
                    name, x.shape[1], classes, supervised["hidden"], supervised["energy_weight"], supervised["prototype_rate"]
                ))
                for name in layers or LAYER_NAMES
            },
            {"The clustering layer": build_layer, "The classifier around it": build_classifier},
        )
    with results:
        if not layers:
            st.warning("Choose at least one layer.")
        elif supervised_on and not np.any(truth >= 0):
            st.warning("The classifier needs at least one labelled row.")
        else:
            unsupervised = dict(epochs=epochs, batch=batch, temperature=temperature, anneal=anneal)
            run_panel("layers", train, x, truth, scenario, layers, config["num_clusters"], unsupervised,
                      supervised if supervised_on else None, label="Train")
