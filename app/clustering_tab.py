"""Self-organizing maps page: PLSOM, GPLSOM, FreePLSOM, SOLS and CentroidNeuralNetwork."""

import numpy as np
import pandas as pd
import streamlit as st
from clustering_example import (
    MECHANISM_NAMES,
    RUNNERS,
    SCENARIOS,
    assignment_margin,
    plot_margins,
    plot_matching,
    plot_profiles,
    report,
)
from common import (
    edit_table,
    emit_figure,
    emit_image,
    emit_metrics,
    emit_table,
    intro,
    page_sections,
    run_panel,
    setting_row,
    scratch_path,
)
from model_view import ModelView, model_sections, used_classes
from polyergalio.generators import RandomDatasetGenerator
from polyergalio.models.clustering.cluster_metrics import (
    calinski_harabasz_index,
    cubic_clustering_criterion,
    davies_bouldin_index,
    homogeneity,
    silhouette_score,
)
from polyergalio.visuals.cluster_visuals import animate_growth, animate_membership, plot_final_predictions

MEASURES = {
    "homogeneity": homogeneity,
    "silhouette": silhouette_score,
    "Davies-Bouldin": davies_bouldin_index,
    "Calinski-Harabasz": calinski_harabasz_index,
    "cubic criterion": cubic_clustering_criterion,
}

DIAGRAMS = {
    "PLSOM": [
        ("Data", "Standardize"),
        ("Standardize", "Best matching unit on a fixed grid"),
        ("Best matching unit on a fixed grid", "Adaptive neighborhood: epsilon and theta"),
        ("Adaptive neighborhood: epsilon and theta", "Move prototypes toward the sample"),
        ("Move prototypes toward the sample", "Cluster the prototypes"),
        ("Cluster the prototypes", "Label points by nearest prototype"),
    ],
    "GPLSOM": [
        ("Data", "Standardize"),
        ("Standardize", "Best matching unit on a rectangular grid"),
        ("Best matching unit on a rectangular grid", "Adaptive neighborhood: epsilon and theta"),
        ("Adaptive neighborhood: epsilon and theta", "Move prototypes toward the sample"),
        ("Move prototypes toward the sample", "Grow or prune a whole row or column"),
        ("Grow or prune a whole row or column", "Cluster the prototypes"),
        ("Cluster the prototypes", "Label points by nearest prototype"),
    ],
    "FreePLSOM": [
        ("Data", "Standardize"),
        ("Standardize", "Best matching unit among free neurons"),
        ("Best matching unit among free neurons", "Rank neighborhood, as in neural gas"),
        ("Rank neighborhood, as in neural gas", "Move neurons toward the sample"),
        ("Move neurons toward the sample", "Grow, prune or merge single neurons"),
        ("Grow, prune or merge single neurons", "Cluster the neurons"),
        ("Cluster the neurons", "Label points by nearest neuron"),
    ],
    "SOLS": [
        ("Data", "Standardize"),
        ("Standardize", "Soft assignment: softmax over distance and lattice terms"),
        ("Soft assignment: softmax over distance and lattice terms", "Update latent positions and prototypes"),
        ("Update latent positions and prototypes", "Per-sample neighborhood: epsilon, theta and gamma"),
        ("Per-sample neighborhood: epsilon, theta and gamma", "Repeat until the objective settles"),
        ("Repeat until the objective settles", "Cluster the live prototypes"),
        ("Cluster the live prototypes", "Label points by nearest prototype"),
    ],
    "CentroidNN": [
        ("Data", "Standardize"),
        ("Standardize", "Start with two centroids"),
        ("Start with two centroids", "Assign points and update centroids"),
        ("Assign points and update centroids", "Split a cluster to grow k"),
        ("Split a cluster to grow k", "Score every k with cluster metrics"),
        ("Score every k with cluster metrics", "Select the optimal k"),
    ],
}


def generate_frame(config: dict, seed: int):
    """Generator output as (table with F columns and a label column, meta)."""
    x, truth, meta = RandomDatasetGenerator(random_seed=seed).generate(task="clustering", verbose=False, **config)
    frame = pd.DataFrame(x, columns=[f"F{i}" for i in range(x.shape[1])])
    frame["label"] = truth
    return frame, meta


def cluster(x, truth, k: int, mechanisms: list, stride: int, animate: bool, title: str) -> None:
    """Run each chosen mechanism, compare what it found with the true clusters, and say what sets its clusters apart."""
    predictions, histories, rows = {}, {}, {}
    for name in mechanisms:
        prediction, elapsed, history = RUNNERS[name](x, k, stride=stride)
        report(name, x, truth, prediction, elapsed)
        predictions[name], histories[name] = prediction, history
        rows[name] = {"clusters": len(np.unique(prediction)), "seconds": elapsed, "clear assignments": float(np.mean(assignment_margin(x, prediction) > 0.5))}
        for measure, function in MEASURES.items():
            rows[name][measure] = float(function(truth, prediction) if measure == "homogeneity" else function(x, prediction))
    best = max(rows, key=lambda name: rows[name]["homogeneity"])
    emit_metrics(best_match_with_the_truth=best, its_homogeneity=rows[best]["homogeneity"], its_clusters=rows[best]["clusters"])
    note = "" if x.shape[1] == 2 else f" Only the first two of {x.shape[1]} features are drawn."
    emit_figure("What each mechanism found", plot_final_predictions(title, x, {"true clusters": truth, **predictions}),
                "Colours are assigned per panel, so compare shapes and not colours." + note)
    emit_figure("Where each true cluster went", plot_matching(truth, predictions),
                "Each row is a true cluster. One dark cell means it was kept whole; two rows dark in the same column were "
                "merged; a row spread over columns was split.")
    emit_figure("How clear each assignment is", plot_margins(x, predictions),
                "Dark points lie about as close to a second cluster's mean as to their own. They are the ones another run could move.")
    emit_figure(f"What sets {best}'s clusters apart", plot_profiles(x, predictions[best], best),
                "Each row describes a cluster in words you can use: high (green) or low (purple) on a feature, against the average row.")
    emit_table("Measures", pd.DataFrame(rows).T.rename_axis("mechanism").round(3),
               "Homogeneity needs the true labels. The others judge shape alone: silhouette and Calinski-Harabasz are better "
               "high, Davies-Bouldin low, and a cubic criterion above 2 or 3 speaks for real clusters.")
    if animate:
        growth, membership = scratch_path("growth.gif"), scratch_path("membership.gif")
        animate_growth(title, histories, save_path=growth, show=False, stride=stride)
        animate_membership(title, x, histories, save_path=membership, show=False, stride=stride)
        emit_image(growth, "Prototypes over training", "The maps unfold over the data; the growing ones add rows, columns or single neurons.")
        emit_image(membership, "Cluster membership over the same steps")


def scenario_controls(key: str, settings, samples: int) -> tuple[str, dict, int]:
    """
    Generator controls shared with the clustering layers page.

    Returns
    -------
    scenario name, generator arguments, and seed
    """
    row = setting_row(settings, "Data")
    scenario = row.selectbox("Scenario", list(SCENARIOS), key=f"{key}_scenario")
    preset = SCENARIOS[scenario]
    config = dict(
        preset,
        num_samples=int(row.number_input("Rows", 100, 5000, samples, step=100, key=f"{key}_samples")),
        num_features=int(row.number_input("Features", 2, 30, preset["num_features"], key=f"{key}_features_{scenario}")),
        num_clusters=int(row.number_input("True clusters", 2, 20, preset["num_clusters"], key=f"{key}_count_{scenario}")),
    )
    return scenario, config, int(row.number_input("Seed", 0, 9999, 123, key=f"{key}_seed"))


def select_clusters(key: str, scenario: str, config: dict, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Features and true labels from an editable table; rows with missing features are dropped, missing labels are -1."""
    frame, _, _ = edit_table(f"{key}_{scenario}", (scenario, seed, str(sorted(config.items()))), lambda: generate_frame(config, seed))
    st.caption("F0, F1, ... are features; label is the true cluster, -1 for outliers, and is only used to judge.")
    frame = frame.dropna(subset=[c for c in frame.columns if c != "label"])
    x = frame[[c for c in frame.columns if c != "label"]].to_numpy(dtype=float)
    truth = frame["label"].fillna(-1).to_numpy(dtype=int) if "label" in frame else np.zeros(len(x), dtype=int)
    return x, truth


def render() -> None:
    intro(
        "What groups are in here, and what makes each one a group?",
        "Self-organizing maps lay a sheet of prototypes over the data and let neighbours move together. PLSOM keeps the "
        "sheet's size, GPLSOM adds rows and columns, FreePLSOM adds single neurons, SOLS learns the sheet as a latent "
        "space, and the centroid network splits clusters until a criterion says stop.",
        ["Whether true clusters are kept whole, merged or split.",
         "The profile of a cluster: a group is only useful once you can say how it differs.",
         "Try 'shapes' for clusters that are not round, and 'noisy' for outliers that belong nowhere."],
    )
    settings, inside, results = page_sections()
    mechanisms = settings.multiselect("Mechanisms", MECHANISM_NAMES, default=list(MECHANISM_NAMES), key="cluster_mechanisms")
    row = setting_row(settings)
    scenario, config, seed = scenario_controls("cluster", settings, 600)
    k = int(row.number_input("Clusters to find", 2, 20, config["num_clusters"], key=f"cluster_k_{scenario}"))
    animate = row.checkbox("Render animations", key="cluster_animate")
    stride = int(row.number_input("Animation stride", 1, 10, 3, key="cluster_stride", disabled=not animate))
    with settings:
        x, truth = select_clusters("cluster", scenario, config, seed)
    with inside:
        chosen = mechanisms or MECHANISM_NAMES
        model_sections(
            "cluster",
            {name: ModelView(steps=DIAGRAMS[name]) for name in chosen},
            classes=tuple(used_classes(*(RUNNERS[name] for name in chosen))),
        )
    with results:
        if not mechanisms:
            st.warning("Choose at least one mechanism.")
            return
        run_panel("cluster", cluster, x, truth, k, mechanisms, stride, animate, scenario, label="Cluster")
