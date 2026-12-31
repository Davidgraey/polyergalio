"""
Scaled Conjugate Gradient regression example.

GradientDescent fits linear and logistic models with Scaled Conjugate Gradient steps, which need no learning rate. The
tasks have more features than matter: neighbouring features are correlated and only a few carry weight, so the figures
show whether the fit finds the right ones and what elastic net regularization changes.

    regression : plain and elastic net fits against the planted weights and the least squares solution
    binary, multiclass, multilabel : held-out accuracy and which features each class leans on

A linear model explains itself: a prediction is the sum of weight times standardized feature, drawn as a waterfall for
one held-out row.

Run: python scg_regression_example.py
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from example_utilities import show_figures
from polyergalio.generators import RandomDatasetGenerator
from polyergalio.generators.generator_utilities import to_onehot
from polyergalio.models.constants import ClassificationTask
from polyergalio.models.supervised.scg_regression import GradientDescent
from polyergalio.utilities import standardize_data
from polyergalio.visuals.explanation_visuals import plot_contributions, plot_importance_bars

NUM_SAMPLES = 2000
NUM_FEATURES = 12
NUM_INFORMATIVE = 4
CORRELATION = 0.6
NOISE = 0.33
NUM_STEPS = 25
REG_LAMBDA = 0.1
REG_ALPHA = 0.5
HELD_OUT_FRACTION = 0.25
CLASSIFICATION = {
    "binary": ClassificationTask.BINARY,
    "multiclass": ClassificationTask.MULTINOMIAL,
    "multilabel": ClassificationTask.MULTILABEL,
}
NUM_CLASSES = {"binary": 2, "multiclass": 4, "multilabel": 4}


def feature_names(count: int) -> list[str]:
    return [f"F{i}" for i in range(count)]


def split_rows(*arrays: np.ndarray, held_out: float = HELD_OUT_FRACTION) -> list[tuple]:
    """(training, held-out) parts of each array; rows are already in random order."""
    cut = int(len(arrays[0]) * (1 - held_out))
    return [(array[:cut], array[cut:]) for array in arrays]


def fit(task: str, x: np.ndarray, y: np.ndarray, elastic: bool = False, steps: int = NUM_STEPS,
        reg_lambda: float = REG_LAMBDA, reg_alpha: float = REG_ALPHA, early: bool = True) -> tuple[GradientDescent, list]:
    """The fitted model and its loss per iteration; y holds values, class indices or label columns."""
    model = GradientDescent(task=CLASSIFICATION.get(task, "regression"), use_elastic_reg=elastic, reg_lambda=reg_lambda,
                            reg_alpha=reg_alpha, early_termination=early)
    target = y.reshape(-1, 1) if task == "regression" else y if task == "multilabel" else to_onehot(y)
    return model, model.fit(x_data=x, y_data=target, iterations=steps)


def score(task: str, model: GradientDescent, x: np.ndarray, y: np.ndarray) -> float:
    """R-squared for regression, accuracy otherwise (per label for multilabel)."""
    prediction = model.predict(x)
    if task == "regression":
        return float(1 - np.sum((y - prediction[:, 0]) ** 2) / np.sum((y - y.mean()) ** 2))
    if task == "multilabel":
        return float(np.mean((prediction > 0.5) == y))
    return float(np.mean(np.argmax(prediction, axis=-1) == y))


def least_squares(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """(features,) exact standardized regression weights, the reference for the iterative fit."""
    return np.linalg.lstsq(standardize_data(x), standardize_data(y), rcond=None)[0]


def standardized_weights(weights: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Planted weights on the scale the model learns: target deviations per feature deviation."""
    return weights * x.std(axis=0) / y.std()


def explain_row(model: GradientDescent, row: np.ndarray, output: int = 0) -> tuple[np.ndarray, float]:
    """Each feature's additive part of one row's score, and the intercept."""
    standardized = (row - model.x_means) / model.x_stds
    return standardized * model.weights[1:, output], float(model.weights[0, output])


def plot_class_weights(weights: np.ndarray, planted: np.ndarray, title: str) -> Figure:
    """
    Planted against learned weights as heat maps, features by classes; softmax ignores a constant added to every class,
    so both are centred over the classes.
    """
    figure, axes = plt.subplots(1, 2, figsize=(12, 0.45 * len(weights) + 2), sharey=True)
    for axis, values, label in zip(axes, (planted, weights), ("planted", "learned")):
        limit = np.abs(values).max()
        image = axis.imshow(values, cmap="PRGn", vmin=-limit, vmax=limit, aspect="auto")
        axis.set(title=label, xlabel="class")
        axis.set_xticks(range(values.shape[1]))
        figure.colorbar(image, ax=axis, label="weight")
    axes[0].set_yticks(range(len(weights)), feature_names(len(weights)))
    figure.suptitle(title)
    figure.tight_layout()
    return figure


def plot_losses(losses: dict[str, list]) -> Figure:
    figure, axis = plt.subplots(figsize=(10, 4.8))
    for label, values in losses.items():
        axis.plot(values, marker=".", label=label)
    axis.set(xlabel="iteration", ylabel="loss", title="Loss per iteration; SCG and gradient steps alternate")
    axis.legend()
    figure.tight_layout()
    return figure


def run_regression(data: RandomDatasetGenerator) -> dict[str, Figure]:
    x, y, meta = data.generate(
        "regression", num_samples=NUM_SAMPLES, num_features=NUM_FEATURES, num_informative=NUM_INFORMATIVE,
        correlation=CORRELATION, noise_scale=NOISE,
    )
    (x_train, x_test), (y_train, y_test) = split_rows(x, y)
    exact = least_squares(x_train, y_train)
    planted = standardized_weights(meta["weights"], x_train, y_train)
    best = 1 - np.var(standardize_data(y_train) - standardize_data(x_train) @ exact)
    models, losses = {}, {}
    for label, elastic in (("SCG", False), ("SCG, elastic net", True)):
        models[label], losses[label] = fit("regression", x_train, y_train, elastic)
        silent = np.abs(models[label].weights[1:, 0])[meta["weights"] == 0].mean()
        print(f"{label:17s} held-out R2 {score('regression', models[label], x_test, y_test):.3f}  "
              f"mean |weight| on silent features {silent:.3f}")
    print(f"least squares     training R2 {best:.3f}")

    names = feature_names(NUM_FEATURES)
    contributions, intercept = explain_row(models["SCG"], x_test[0])
    return {
        "loss": plot_losses(losses),
        "weights": plot_importance_bars(
            names, {"planted": planted, "least squares": exact, **{k: m.weights[1:, 0] for k, m in models.items()}},
            "Which features the target depends on", "standardized weight",
        ),
        "one_row": plot_contributions(names, contributions, intercept, "One held-out row: what moved its prediction",
                                      "standardized prediction"),
    }


def run_classification(data: RandomDatasetGenerator, task: str) -> Figure:
    x, y, meta = data.generate(
        task, num_samples=NUM_SAMPLES, num_features=NUM_FEATURES, num_informative=NUM_INFORMATIVE,
        correlation=CORRELATION, num_classes=NUM_CLASSES[task], noise_scale=NOISE,
    )
    (x_train, x_test), (y_train, y_test) = split_rows(x, y)
    model, _ = fit(task, x_train, y_train)
    print(f"{task:17s} held-out accuracy {score(task, model, x_test, y_test):.3f}")
    planted, learned = meta["weights"], model.weights[1:]
    if task == "binary":
        planted = np.stack([-planted, planted], axis=1)
    if task == "multiclass":
        planted, learned = (values - values.mean(axis=1, keepdims=True) for values in (planted, learned))
    return plot_class_weights(learned, planted, f"{task}: weight of each feature on each class")


def main():
    data = RandomDatasetGenerator(random_seed=44)
    figures = run_regression(data)
    for task in CLASSIFICATION:
        figures[task] = run_classification(data, task)
    show_figures("scg_regression", figures)


if __name__ == "__main__":
    main()
