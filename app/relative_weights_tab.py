"""Relative Weight Analysis page."""

import numpy as np
import pandas as pd
import relative_weights_example as example
from common import emit_figure, emit_metrics, emit_table, intro, page_sections, run_panel, setting_row
from polyergalio.models.supervised.relative_weights import relative_weights
from model_view import ModelView, model_sections
from polyergalio.visuals.explanation_visuals import plot_importance_bars
from supervised_data import TASKS, select_data

DIAGRAM = [
    ("Predictors X", "z-score"),
    ("z-score", "SVD: orthogonal predictors Z"),
    ("SVD: orthogonal predictors Z", "Regress y on Z: beta"),
    ("Target y", "Regress y on Z: beta"),
    ("SVD: orthogonal predictors Z", "Regress X on Z: lambda"),
    ("z-score", "Regress X on Z: lambda"),
    ("Regress y on Z: beta", "Raw weight: lambda^2 . beta^2"),
    ("Regress X on Z: lambda", "Raw weight: lambda^2 . beta^2"),
    ("Raw weight: lambda^2 . beta^2", "Share of the fit"),
]


def explain_regression(data, relative: np.ndarray, planted, bootstraps: int, seed: int) -> None:
    correlation = np.array([np.corrcoef(column, data.y)[0, 1] for column in data.x.T])
    columns = {} if planted is None else {"planted effect": planted}
    columns.update({
        "relative weight": relative,
        "squared regression weight": example.shares(example.regression_weights(data.x, data.y) ** 2),
        "squared correlation": example.shares(correlation ** 2),
    })
    emit_figure("Who gets the credit", plot_importance_bars([f"F{i}" for i in range(len(relative))], columns,
                "Share of the fit credited to each predictor", "share"),
                "Relative weights sit between the two usual measures: correlation credits a predictor for its neighbours' "
                "work, a regression weight can hand everything to one of two near-twins.")
    emit_figure("Where a share comes from", example.plot_rotation(data.x, data.y),
                "The predictors are rotated into orthogonal ones, Z. Each Z explains its own part of the fit, and hands it "
                "back to the predictors it is made of. A bar with several colours belongs to a predictor that shares its "
                "information with others.")
    if bootstraps:
        resampled = example.bootstrap("regression", data.x, data.y, np.random.default_rng(seed), bootstraps)
        spread = [float(values.std(axis=0).mean()) for values in resampled]
        emit_metrics(spread_of_relative_weights=spread[0], spread_of_regression_weights=spread[1])
        emit_figure("Would another sample say the same?", example.plot_stability(*resampled),
                    f"The same shares on {bootstraps} resamples of {example.BOOTSTRAP_ROWS} rows. A tall box means the answer "
                    "depends on which rows were drawn.")


def explain(data, bootstraps: int, seed: int) -> None:
    """Shares of the fit, with what they are built from and how stable they are."""
    relative = example.analyse(data.task, data.x, data.y)
    names = [f"F{i}" for i in range(data.x.shape[1])]
    typical = relative if relative.ndim == 1 else relative.mean(axis=1)
    emit_metrics(strongest_predictor=names[int(typical.argmax())], its_share=float(typical.max()),
                 predictors_for_80_percent=int(np.searchsorted(np.cumsum(np.sort(typical)[::-1]), 0.8) + 1))
    planted = None
    if data.meta is not None:
        weights = data.meta["weights"]
        if data.task == "multiclass":
            weights = weights - weights.mean(axis=1, keepdims=True)
        planted = example.shares((weights * data.x.std(axis=0).reshape(-1, *[1] * (weights.ndim - 1))) ** 2)
    if data.task == "regression":
        explain_regression(data, relative, planted, bootstraps, seed)
    elif relative.ndim == 1 or planted is None:
        columns = {} if planted is None else {"planted effect": planted}
        emit_figure("Who gets the credit", plot_importance_bars(names, {**columns, "relative weight": typical},
                    "Share of the fit credited to each predictor", "share"))
    else:
        weights = data.meta["weights"]
        emit_figure("Each class has its own reasons", example.plot_class_shares(weights, relative),
                    "Read down a column: the shares of one class sum to 1. The planted panel uses the squared true weights, "
                    "which give no credit for correlation.")
    frame = pd.DataFrame({"predictor": names, "share": typical})
    if planted is not None:
        frame["planted"] = planted if planted.ndim == 1 else planted.mean(axis=1)
    emit_table("Shares", frame.round(3))


def render() -> None:
    intro(
        "How much of the fit belongs to each predictor?",
        "When predictors overlap, regression weights trade off against each other and stop meaning anything one by one. "
        "Relative weight analysis rotates the predictors into orthogonal ones, sees what each explains, and splits that "
        "back over the predictors it was made of. The shares sum to one.",
        ["A predictor with no weight of its own still earns a share when it correlates with one that has: shares say what "
         "a predictor can explain, not what caused the target.",
         "Raise the correlation and compare how far the shares and the regression weights drift from the planted effect.",
         "The resampling figure shows which measure you could trust on a small sample."],
    )
    settings, inside, results = page_sections()
    row = setting_row(settings)
    task = row.selectbox("Task", TASKS, key="rwa_task")
    bootstraps = int(row.number_input("Resamples (regression)", 0, 200, 40, step=10, key="rwa_bootstraps"))
    data = select_data("rwa", task, samples=1000, features=8, settings=settings, informative=4, correlation=0.8, seed=128)
    with inside:
        model_sections(
            "rwa",
            {"Relative weight analysis": ModelView(steps=DIAGRAM)},
            classes=(relative_weights,),
        )
    with results:
        run_panel("rwa", explain, data, bootstraps, 0, label="Explain")
