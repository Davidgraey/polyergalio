"""
Explainable Boosted Tree Model (EBM) example.

An EBM predicts with a sum: an intercept, one learned curve per feature, and a few pairwise surfaces. The curves are the
model, not an approximation of it, so they can be read directly.

The regression task is the generators' additive one, whose true curves are known: a sine, a step, a valley, a ramp and an
interaction between the first two features, plus features that do nothing.

    shapes : each learned curve over the true one
    interaction : the learned surface over the first two features beside the true one
    importance : which features and pairs move predictions, and by how much
    one_row : one held-out prediction taken apart, term by term
    rounds : how the fit improves, main effects first and then pairs

A classification task follows, where the curves add up to the log-odds.

Run: python tree_models_example.py
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from example_utilities import show_figures
from polyergalio.generators import RandomDatasetGenerator
from polyergalio.generators.generator_constants import ResponseShape
from polyergalio.generators.generator_utilities import to_onehot
from polyergalio.generators.regression_tasks import response
from polyergalio.models.constants import ClassificationTask
from polyergalio.models.supervised.trees.tree_models import ExplainableBoostedTreeModel
from polyergalio.visuals.explanation_visuals import MODEL_COLOR, TRUTH_COLOR, plot_contributions, plot_importance_bars
from polyergalio.visuals.figure_utils import panel_grid, shared_legend

NUM_SAMPLES = 2000
NUM_FEATURES = 6
NOISE = 0.3
INTERACTION = 1.5
HELD_OUT_FRACTION = 0.25
NUM_BINS = 24
LEARNING_RATE = 0.1
NUM_ROUNDS = 80
INTERACTION_PAIRS = 2


def fit(task: str, x: np.ndarray, y: np.ndarray, num_bins: int = NUM_BINS, learning_rate: float = LEARNING_RATE,
        num_rounds: int = NUM_ROUNDS, pairs: int = INTERACTION_PAIRS) -> tuple[ExplainableBoostedTreeModel, list]:
    """The fitted model and its loss per round for "regression", "binary" or "multiclass"."""
    kinds = {"regression": None, "binary": ClassificationTask.BINARY, "multiclass": ClassificationTask.MULTINOMIAL}
    target = to_onehot(y) if task == "multiclass" else y
    model = ExplainableBoostedTreeModel(
        input_dimension=x.shape[1], output_dimension=target.shape[1] if task == "multiclass" else 1, task=kinds[task],
        num_bins=num_bins, learning_rate=learning_rate, num_rounds=num_rounds, max_interaction_pairs=pairs,
    )
    return model, model.fit(x, target)


def score(task: str, model: ExplainableBoostedTreeModel, x: np.ndarray, y: np.ndarray) -> float:
    """R-squared for regression, accuracy otherwise."""
    prediction = model.predict(x)
    if task == "regression":
        return float(1 - np.sum((y - prediction) ** 2) / np.sum((y - y.mean()) ** 2))
    return float(np.mean(prediction == y))


def term_contributions(model: ExplainableBoostedTreeModel, x: np.ndarray) -> dict[str, np.ndarray]:
    """Every term's additive part of each row's score: "F0" for a feature, "F0 x F1" for a pair."""
    terms = {}
    for j, effect in model.main_effects.items():
        terms[f"F{j}"] = effect["contributions"][np.digitize(x[:, j], effect["edges"])]
    for (j, k), pair in model.interactions.items():
        terms[f"F{j} x F{k}"] = pair["contributions"][np.digitize(x[:, j], pair["edges_j"]), np.digitize(x[:, k], pair["edges_k"])]
    return terms


def term_importance(terms: dict[str, np.ndarray]) -> dict[str, float]:
    """How far each term moves the score of a typical row, largest first."""
    size = {name: float(np.mean(np.abs(values - values.mean(axis=0)))) for name, values in terms.items()}
    return dict(sorted(size.items(), key=lambda item: -item[1]))


def plot_shapes(model: ExplainableBoostedTreeModel, x: np.ndarray, meta: dict = None) -> Figure:
    """Learned curve per feature, one per class for a multiclass model, over the generator's true curve when meta is given; all are centred."""
    columns = 3
    rows = -(-x.shape[1] // columns)
    figure, axes = plt.subplots(rows, columns, figsize=(12, 3.8 * rows + 0.5), sharey=True, squeeze=False)
    for j, axis in enumerate(axes.flat):
        if j >= x.shape[1]:
            axis.axis("off")
            continue
        effect = model.main_effects[j]
        edges = np.concatenate([[x[:, j].min()], effect["edges"], [x[:, j].max()]])
        weights = np.bincount(np.digitize(x[:, j], effect["edges"]), minlength=len(edges) - 1)
        curves = effect["contributions"].reshape(len(weights), -1)
        curves = curves - np.average(curves, weights=weights, axis=0)
        label = f"F{j}"
        if meta is not None:
            shape = meta["shapes"][j]
            grid = np.linspace(0, 1, 200)
            true = np.zeros(200) if shape == "none" else meta["scales"][j] * response(ResponseShape(shape), grid)
            axis.plot(grid, true - true.mean(), color=TRUTH_COLOR, linewidth=3, label="true")
            label += f", {shape}"
        for output, curve in enumerate(curves.T):
            single = curves.shape[1] == 1
            axis.stairs(curve, edges, color=MODEL_COLOR if single else f"C{output}", linewidth=1.6, baseline=None,
                        label="learned" if single else f"class {output}")
        axis.plot(x[:300, j], np.full(min(300, len(x)), 0.03), "|", color="gray", alpha=0.3, markersize=5,
                  transform=axis.get_xaxis_transform(), label="where the data lies")
        axis.set(title=label, xlabel="feature value")
    for axis in axes[:, 0]:
        axis.set_ylabel("effect on prediction")
    shared_legend(figure)
    return figure


def plot_interaction(model: ExplainableBoostedTreeModel, pair: tuple[int, int], meta: dict = None) -> Figure:
    """The learned surface over a pair of features, beside the generator's true one when meta is given."""
    surface = model.interactions[pair]
    panels = [("learned", surface["contributions"])]
    if meta is not None and tuple(meta["interaction_pair"]) == pair:
        centers = [np.linspace(0, 1, size) for size in surface["contributions"].shape]
        ramps = [response(ResponseShape.RAMP, values) for values in centers]
        panels.insert(0, ("true", meta["interaction_scale"] * np.outer(*ramps)))
    limit = max(np.abs(values).max() for _, values in panels)
    figure, axes = panel_grid(len(panels), height=5.2)
    for axis, (label, values) in zip(axes, panels):
        image = axis.imshow(values.T, origin="lower", extent=(0, 1, 0, 1), cmap="PRGn", vmin=-limit, vmax=limit, aspect="auto")
        axis.set(title=label, xlabel=f"F{pair[0]}, low to high", ylabel=f"F{pair[1]}, low to high")
        figure.colorbar(image, ax=axis, label="effect on prediction")
    figure.suptitle(f"Interaction F{pair[0]} x F{pair[1]}: the part neither feature explains alone")
    figure.tight_layout()
    return figure


def plot_rounds(losses: list, num_rounds: int) -> Figure:
    figure, axis = plt.subplots(figsize=(10, 4.6))
    axis.plot(losses, label="training loss")
    if len(losses) > num_rounds:
        axis.axvline(num_rounds, color="gray", linestyle="--", label="pairs start")
    axis.set(xlabel="boosting round", ylabel="training loss", title="Main effects are boosted first, then the pairs")
    axis.legend()
    figure.tight_layout()
    return figure


def plot_row(model: ExplainableBoostedTreeModel, terms: dict[str, np.ndarray], row: int, axis_label: str, output: int = 0) -> Figure:
    """One row's prediction, or its score for class `output`, as the intercept plus every term."""
    parts = np.array([np.atleast_1d(values[row])[output] for values in terms.values()])
    return plot_contributions(list(terms), parts, float(np.ravel(model.intercept)[output]),
                              f"Row {row}: how the terms add up to its prediction", axis_label)


def run_regression(data: RandomDatasetGenerator) -> dict[str, Figure]:
    x, y, meta = data.generate("regression", regression_task="additive", num_samples=NUM_SAMPLES,
                               num_features=NUM_FEATURES, noise_scale=NOISE, interaction_scale=INTERACTION)
    cut = int(NUM_SAMPLES * (1 - HELD_OUT_FRACTION))
    model, losses = fit("regression", x[:cut], y[:cut])
    ceiling = 1 - NOISE ** 2 / y.var()
    print(f"regression: held-out R2 {score('regression', model, x[cut:], y[cut:]):.3f} (noise allows {ceiling:.3f})")
    print(f"pairs found: {', '.join(f'F{j} x F{k}' for j, k in model.interactions)}; planted F0 x F1")

    terms = term_contributions(model, x[cut:])
    importance = term_importance(terms)
    true = {f"F{j}": float(np.mean(np.abs(meta["effects"][:, j] - meta["effects"][:, j].mean()))) for j in range(NUM_FEATURES)}
    true["F0 x F1"] = float(np.mean(np.abs(meta["interaction"])))
    names = list(importance)
    return {
        "shapes": plot_shapes(model, x[:cut], meta),
        "interaction": plot_interaction(model, next(iter(model.interactions)), meta),
        "importance": plot_importance_bars(names, {"true": [true.get(name, 0.0) for name in names], "learned": list(importance.values())},
                                           "How far each term moves a typical prediction", "mean |effect|"),
        "one_row": plot_row(model, terms, 0, "prediction"),
        "rounds": plot_rounds(losses, NUM_ROUNDS),
    }


def run_classification(data: RandomDatasetGenerator) -> dict[str, Figure]:
    x, y, _ = data.generate("binary", num_samples=NUM_SAMPLES, num_features=NUM_FEATURES, num_informative=3, noise_scale=NOISE)
    cut = int(NUM_SAMPLES * (1 - HELD_OUT_FRACTION))
    model, _ = fit("binary", x[:cut], y[:cut])
    print(f"binary: held-out accuracy {score('binary', model, x[cut:], y[cut:]):.3f}")
    return {
        "binary_shapes": plot_shapes(model, x[:cut]),
        "binary_one_row": plot_row(model, term_contributions(model, x[cut:]), 0, "log-odds of class 1"),
    }


def main():
    figures = run_regression(RandomDatasetGenerator(random_seed=42))
    figures.update(run_classification(RandomDatasetGenerator(random_seed=5)))
    show_figures("tree_models", figures)


if __name__ == "__main__":
    main()
