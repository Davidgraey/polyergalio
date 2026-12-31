"""Scaled Conjugate Gradient regression page."""

import numpy as np
import scg_regression_example as example
import streamlit as st
from common import emit_figure, emit_metrics, intro, page_sections, run_panel, setting_row, show_figure
from page_runs import keep
from model_view import ModelView, model_sections
from polyergalio.models.supervised.scg_regression import GradientDescent
from polyergalio.visuals.explanation_visuals import plot_contributions, plot_importance_bars
from supervised_data import TASKS, select_data

MODEL_KEY = "scg_model"
DIAGRAM = [
    ("Inputs X", "Standardize"),
    ("Standardize", "Linear map: X . W"),
    ("Weights W (Kaiming init)", "Linear map: X . W"),
    ("Linear map: X . W", "Activation: linear, sigmoid or softmax"),
    ("Activation: linear, sigmoid or softmax", "Loss: MSE or cross-entropy, optional elastic net"),
    ("Loss: MSE or cross-entropy, optional elastic net", "SCG step, alternating with gradient descent"),
    ("SCG step, alternating with gradient descent", "Updated weights W"),
]


def fit_model(data, elastic: bool, early: bool, steps: int, reg_lambda: float, reg_alpha: float) -> None:
    """Fit on three quarters of the rows, score the rest, and show what the weights lean on."""
    (x_train, x_test), (y_train, y_test) = example.split_rows(data.x, data.y)
    model, losses = example.fit(data.task, x_train, y_train, elastic, steps, reg_lambda, reg_alpha, early)
    keep({MODEL_KEY: dict(model=model, x=x_test, y=y_test, task=data.task)})
    measure = "R2" if data.task == "regression" else "accuracy"
    emit_metrics(**{f"training_{measure}": example.score(data.task, model, x_train, y_train),
                    f"held-out_{measure}": example.score(data.task, model, x_test, y_test)},
                 iterations=len(losses))
    weights = model.weights[1:]
    if data.task == "regression":
        exact = example.least_squares(x_train, y_train)
        columns = {} if data.meta is None else {"planted": example.standardized_weights(data.meta["weights"], x_train, y_train)}
        emit_figure("Which features the target depends on",
                    plot_importance_bars(example.feature_names(len(exact)), {**columns, "least squares": exact, "learned": weights[:, 0]},
                                         "", "standardized weight"),
                    "Each weight is the change in the target, in standard deviations, for one standard deviation of the "
                    "feature with the others held still. Least squares is the exact answer the iterations head for; "
                    "elastic net trades some of it for weights nearer to zero.")
    elif data.meta is not None:
        planted = data.meta["weights"]
        if data.task == "binary":
            planted = np.stack([-planted, planted], axis=1)
        if data.task == "multiclass":
            planted, weights = (values - values.mean(axis=1, keepdims=True) for values in (planted, weights))
        emit_figure("Which features speak for which class", example.plot_class_weights(weights, planted, ""),
                    "Green raises a class's score, purple lowers it. The scales differ; the pattern is what should match.")
    else:
        emit_figure("Which features speak for which class", example.plot_class_weights(weights, weights, ""))
    emit_figure("Getting there", example.plot_losses({"loss": losses}),
                "Scaled conjugate gradient picks its own step size, so there is no learning rate to set.")


def explain_prediction() -> None:
    """One held-out row's prediction as a sum over features."""
    stored = st.session_state[MODEL_KEY]
    model, x, y, task = (stored[name] for name in ("model", "x", "y", "task"))
    st.markdown("##### Why did it predict that?")
    st.caption("A linear model is a sum, so one prediction can be read off exactly: weight times standardized feature, "
               "largest first, from the intercept to the score.")
    columns = st.columns(2)
    row = int(columns[0].number_input("Held-out row", 0, len(x) - 1, 0, key=f"scg_row_{len(x)}"))
    prediction = model.predict(x[row:row + 1])[0]
    output = 0
    if task != "regression":
        output = int(columns[1].selectbox("Score of class", range(model.weights.shape[1]), index=int(np.argmax(prediction)),
                                          key=f"scg_output_{task}_{row}"))
    contributions, intercept = example.explain_row(model, x[row], output)
    show_figure(plot_contributions(example.feature_names(x.shape[1]), contributions, intercept, "",
                                   "standardized prediction" if task == "regression" else f"score of class {output}"))
    st.caption(f"Predicted {np.round(prediction, 3)}, true {np.round(y[row], 3)}.")


def render() -> None:
    intro(
        "What does a linear model lean on, and why did it say that?",
        "A linear or logistic model fitted by scaled conjugate gradient, which chooses its own step sizes. Only some "
        "features carry weight here and neighbours are correlated, so a good fit has to find the right ones. Elastic net "
        "adds a price for large weights: lasso pushes useless ones to zero, ridge shares weight between near-twins.",
        ["Do the silent features get weights near zero? Turn on elastic net and watch them go.",
         "The waterfall at the bottom takes one prediction apart exactly; nothing is approximated.",
         "Compare training and held-out scores as you lower the number of rows."],
    )
    settings, inside, results = page_sections()
    row = setting_row(settings)
    task = row.selectbox("Task", TASKS, key="scg_task")
    steps = int(row.number_input("Iterations", 1, 500, 25, key="scg_steps"))
    early = row.checkbox("Early termination", value=True, key="scg_early")
    elastic = row.checkbox("Elastic net", key="scg_elastic")
    reg_lambda = float(row.number_input("Penalty strength", 0.0, 10.0, 0.1, step=0.05, key="scg_lambda", disabled=not elastic))
    reg_alpha = row.slider("Elastic net mix (0 ridge, 1 lasso)", 0.0, 1.0, 0.5, key="scg_alpha", disabled=not elastic)
    data = select_data("scg", task, samples=1000, features=10, settings=settings, informative=4, correlation=0.6)
    with inside:
        model_sections(
            "scg",
            {"The fitted model": ModelView(lambda: st.session_state.get(MODEL_KEY, {}).get("model"), DIAGRAM)},
            classes=(GradientDescent,),
        )
    with results:
        run_panel("scg", fit_model, data, elastic, early, steps, reg_lambda, reg_alpha, label="Fit")
        if MODEL_KEY in st.session_state:
            explain_prediction()
