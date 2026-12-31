"""Explainable Boosted Tree Model page."""

import numpy as np
import streamlit as st
import tree_models_example as example
from common import emit_figure, emit_metrics, intro, page_sections, run_panel, setting_row, show_figure
from page_runs import keep
from model_view import ModelView, model_sections
from polyergalio.models.supervised.trees.tree_models import ExplainableBoostedTreeModel
from polyergalio.visuals.explanation_visuals import plot_importance_bars
from supervised_data import select_data

TASKS = ("regression", "binary", "multiclass")
MODEL_KEY = "ebm_model"

DIAGRAM = [
    ("Features X", "Quantile binning"),
    ("Quantile binning", "Main effects: one shape function per feature"),
    ("Quantile binning", "Pairwise interactions"),
    ("Main effects: one shape function per feature", "Additive score"),
    ("Pairwise interactions", "Additive score"),
    ("Intercept", "Additive score"),
    ("Additive score", "Task activation"),
    ("Task activation", "Prediction"),
]


def fit_model(data, num_bins: int, learning_rate: float, num_rounds: int, pairs: int) -> None:
    """Fit on three quarters of the rows, score the rest, and draw every curve the model is made of."""
    cut = int(0.75 * len(data.x))
    model, losses = example.fit(data.task, data.x[:cut], data.y[:cut], num_bins, learning_rate, num_rounds, pairs)
    terms = example.term_contributions(model, data.x[cut:])
    keep({MODEL_KEY: dict(model=model, terms=terms, x=data.x[cut:], y=data.y[cut:], task=data.task)})
    measure = "R2" if data.task == "regression" else "accuracy"
    emit_metrics(**{f"training_{measure}": example.score(data.task, model, data.x[:cut], data.y[:cut]),
                    f"held-out_{measure}": example.score(data.task, model, data.x[cut:], data.y[cut:])},
                 pairs_kept=len(model.interactions))

    meta = data.meta if data.task == "regression" else None
    emit_figure("The model, curve by curve", example.plot_shapes(model, data.x[:cut], meta),
                "Each panel is part of the model itself: find a row's value on the horizontal axis and read off what the "
                "feature adds to its prediction. Ticks along the bottom are the training rows; trust a curve less where they thin out."
                + (" Orange is the curve that made the data." if meta else ""))
    importance = example.term_importance(terms)
    names = list(importance)
    columns = {"learned": list(importance.values())}
    if meta is not None:
        effects = meta["effects"]
        true = {f"F{j}": float(np.mean(np.abs(effects[:, j] - effects[:, j].mean()))) for j in range(effects.shape[1])}
        j, k = meta["interaction_pair"]
        true[f"F{j} x F{k}"] = float(np.mean(np.abs(meta["interaction"])))
        columns = {"true": [true.get(name, 0.0) for name in names], **columns}
    emit_figure("How far each term moves a typical prediction", plot_importance_bars(names, columns, "", "mean |effect|"))
    for pair in list(model.interactions)[:2]:
        if data.task != "multiclass":
            emit_figure(f"What F{pair[0]} and F{pair[1]} do only together", example.plot_interaction(model, pair, meta),
                        "Colour is what the pair adds beyond the two curves above. A flat panel means the pair was not needed.")
    emit_figure("Boosting rounds", example.plot_rounds(losses, num_rounds),
                "Single features are fitted first, so a pair only gets what no single feature could explain.")


def explain_prediction() -> None:
    """One held-out row's prediction, term by term."""
    stored = st.session_state[MODEL_KEY]
    model, terms, x, y, task = (stored[name] for name in ("model", "terms", "x", "y", "task"))
    st.markdown("##### Why did it predict that?")
    st.caption("Start at the intercept, add what each curve and pair says about this row, and arrive at the prediction.")
    columns = st.columns(2)
    row = int(columns[0].number_input("Held-out row", 0, len(x) - 1, 0, key=f"ebm_row_{len(x)}"))
    prediction = model.predict(x[row:row + 1])[0]
    output = 0
    if task == "multiclass":
        output = int(columns[1].selectbox("Score of class", range(int(y.max()) + 1), index=int(prediction), key=f"ebm_output_{row}"))
    label = {"regression": "prediction", "binary": "log-odds of class 1", "multiclass": f"score of class {output}"}[task]
    show_figure(example.plot_row(model, terms, row, label, output))
    st.caption(f"Predicted {np.round(prediction, 3)}, true {np.round(y[row], 3)}. Feature values: "
               + ", ".join(f"F{j} {value:.2f}" for j, value in enumerate(x[row])))


def render() -> None:
    intro(
        "Can a model bend and still be read?",
        "An explainable boosted tree model predicts with a sum: an intercept, one learned curve per feature and a few "
        "pairwise surfaces. The curves are the model, not a story told about it afterwards. The regression data are made "
        "from known curves, a sine, a step, a valley and a ramp, and a planted interaction, so the answer can be checked.",
        ["Do the learned curves follow the orange ones, and stay flat for features that do nothing?",
         "Is the planted pair, F0 and F1, among the interactions found?",
         "Fewer bins make coarser curves; more rounds follow noise."],
    )
    settings, inside, results = page_sections()
    row = setting_row(settings)
    task = row.selectbox("Task", TASKS, key="ebm_task")
    num_bins = int(row.number_input("Bins", 4, 64, example.NUM_BINS, key="ebm_bins"))
    learning_rate = float(row.number_input("Learning rate", 0.001, 1.0, example.LEARNING_RATE, step=0.01, format="%.3f", key="ebm_lr"))
    num_rounds = int(row.number_input("Rounds", 5, 300, example.NUM_ROUNDS, key="ebm_rounds"))
    pairs = int(row.number_input("Interaction pairs", 0, 20, example.INTERACTION_PAIRS, key="ebm_pairs"))
    options = dict(regression_task="additive", interaction_scale=example.INTERACTION) if task == "regression" else dict(informative=3)
    data = select_data("ebm", task, samples=example.NUM_SAMPLES, features=example.NUM_FEATURES, settings=settings, **options)
    with inside:
        model_sections(
            "ebm",
            {"The fitted model": ModelView(lambda: st.session_state.get(MODEL_KEY, {}).get("model"), DIAGRAM)},
            classes=(ExplainableBoostedTreeModel,),
        )
    with results:
        run_panel("ebm", fit_model, data, num_bins, learning_rate, num_rounds, pairs, label="Fit")
        if MODEL_KEY in st.session_state:
            explain_prediction()
