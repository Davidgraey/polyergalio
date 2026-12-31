"""
Relative Weight Analysis (RWA) example.

How much of a model's fit belongs to each predictor? With correlated predictors the regression weights cannot say:
they trade off against each other and flip from sample to sample. relative_weights() rotates the predictors into
orthogonal ones Z, regresses the target on Z, and shares each Z's part of the fit back to the predictors that make it up.

    rotation : lambda^2 (how much of each Z a predictor holds) times beta^2 (how much of the fit each Z explains)
    shares : RWA shares against the planted effect, the squared correlation and the squared regression weight
    stability : the same shares over bootstrap samples; RWA barely moves where regression weights swing
    classes : one share per class for a multiclass target

A predictor with no weight of its own still earns a share when it correlates with one that has: RWA apportions what a
predictor can explain, not what caused the target.

Run: python relative_weights_example.py
"""
import contextlib
import io

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from example_utilities import show_figures
from polyergalio.generators import RandomDatasetGenerator
from polyergalio.generators.generator_utilities import to_onehot
from polyergalio.models.supervised.relative_weights import relative_weights
from polyergalio.utilities import standardize_data
from polyergalio.visuals.figure_utils import colour_scale, shared_legend
from polyergalio.visuals.explanation_visuals import MODEL_COLOR, NEUTRAL_COLOR, plot_importance_bars

NUM_SAMPLES = 1500
NUM_FEATURES = 8
NUM_INFORMATIVE = 4
CORRELATION = 0.8
NOISE = 0.33
NUM_CLASSES = 4
NUM_BOOTSTRAPS = 40
BOOTSTRAP_ROWS = 150


def shares(values: np.ndarray) -> np.ndarray:
    """Magnitudes scaled to sum to 1 over the predictors."""
    values = np.abs(np.asarray(values, dtype=float))
    return values / values.sum(axis=0, keepdims=True)


def analyse(task: str, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """(features,) RWA shares, or (features, classes) for a classification target, without the solver's printout."""
    target = y if task in ("regression", "multilabel") else to_onehot(y)
    with contextlib.redirect_stdout(io.StringIO()):
        result = relative_weights(x, target, logistic=task != "regression")
    importance = shares(result["rwa"])
    return importance[:, 0] if task in ("regression", "binary") else importance


def regression_weights(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.linalg.lstsq(standardize_data(x), standardize_data(y), rcond=None)[0]


def rotation_parts(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns
    -------
    lambda^2, (predictors, Z), and beta^2, (Z,), whose product sums over Z to each predictor's raw relative weight
    """
    standardized = standardize_data(x)
    left, _, right = np.linalg.svd(standardized, full_matrices=False)
    rotated = standardize_data(left @ right)
    loadings = rotated.T @ standardized / len(x)
    beta = rotated.T @ standardize_data(y) / len(x)
    return loadings.T ** 2, beta ** 2


def plot_rotation(x: np.ndarray, y: np.ndarray) -> Figure:
    """The predictors' correlations, and how each predictor's relative weight adds up over the orthogonal Z."""
    loadings, fit = rotation_parts(x, y)
    names = [f"F{i}" for i in range(x.shape[1])]
    figure, (correlation_axis, parts_axis) = plt.subplots(1, 2, figsize=(12, 5.6))
    image = correlation_axis.imshow(np.corrcoef(x.T), cmap="PRGn", vmin=-1, vmax=1)
    correlation_axis.set_xticks(range(len(names)), names)
    correlation_axis.set_yticks(range(len(names)), names)
    correlation_axis.set_title("correlation between predictors")
    colour_scale(figure, image, correlation_axis, "correlation")
    left = np.zeros(len(names))
    colors = plt.get_cmap("tab10")
    for z in range(len(names)):
        part = loadings[:, z] * fit[z]
        parts_axis.barh(range(len(names)), part, left=left, color=colors(z), label=f"from Z{z}")
        left += part
    parts_axis.set_yticks(range(len(names)), names)
    parts_axis.invert_yaxis()
    parts_axis.set(title=f"lambda$^2$ x beta$^2$: each predictor's part of R$^2$ = {fit.sum():.2f}", xlabel="part of R$^2$")
    shared_legend(figure, columns=8)
    return figure


def bootstrap(task: str, x: np.ndarray, y: np.ndarray, rng: np.random.Generator, count: int = NUM_BOOTSTRAPS,
              rows: int = BOOTSTRAP_ROWS) -> tuple[np.ndarray, np.ndarray]:
    """(count, features) RWA shares and squared regression weight shares over resampled rows."""
    relative, regression = [], []
    for _ in range(count):
        picked = rng.integers(len(x), size=rows)
        relative.append(analyse(task, x[picked], y[picked]))
        regression.append(shares(regression_weights(x[picked], y[picked]) ** 2))
    return np.array(relative), np.array(regression)


def plot_stability(relative: np.ndarray, regression: np.ndarray) -> Figure:
    """Spread of each predictor's share over the bootstrap samples, by both measures."""
    figure, axis = plt.subplots(figsize=(10, 5))
    positions = np.arange(relative.shape[1])
    for offset, values, color, label in ((-0.18, regression, NEUTRAL_COLOR, "squared regression weight"),
                                         (0.18, relative, MODEL_COLOR, "relative weight")):
        boxes = axis.boxplot(values, positions=positions + offset, widths=0.3, patch_artist=True, showfliers=False)
        for box in boxes["boxes"]:
            box.set_facecolor(color)
        axis.plot([], [], color=color, linewidth=6, label=label)
    axis.set_xticks(positions, [f"F{i}" for i in positions])
    axis.set(ylabel="share", title=f"Shares over {len(relative)} bootstrap samples of {BOOTSTRAP_ROWS} rows")
    axis.legend()
    figure.tight_layout()
    return figure


def plot_class_shares(planted: np.ndarray, relative: np.ndarray) -> Figure:
    """Planted squared weights against RWA shares, predictors by classes."""
    figure, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for axis, values, title in zip(axes, (shares(planted ** 2), relative), ("planted", "relative weights")):
        image = axis.imshow(values, cmap="viridis", vmin=0, aspect="auto")
        axis.set(title=title, xlabel="class")
        axis.set_xticks(range(values.shape[1]))
        figure.colorbar(image, ax=axis, label="share of the class's fit")
    axes[0].set_yticks(range(len(relative)), [f"F{i}" for i in range(len(relative))])
    figure.suptitle("Share of each class's fit, by predictor")
    figure.tight_layout()
    return figure


def main():
    data = RandomDatasetGenerator(random_seed=128)
    settings = dict(num_samples=NUM_SAMPLES, num_features=NUM_FEATURES, num_informative=NUM_INFORMATIVE,
                    correlation=CORRELATION, noise_scale=NOISE)
    x, y, meta = data.generate("regression", **settings)
    relative = analyse("regression", x, y)
    planted = shares((meta["weights"] * x.std(axis=0)) ** 2)
    names = [f"F{i}" for i in range(NUM_FEATURES)]
    print("predictor  planted  relative weight")
    for name, true, share in zip(names, planted, relative):
        print(f"{name:>9s}  {true:7.3f}  {share:15.3f}")

    correlation = np.array([np.corrcoef(column, y)[0, 1] for column in x.T])
    resampled = bootstrap("regression", x, y, data.rng)
    spread = [values.std(axis=0).mean() for values in resampled]
    print(f"\nmean spread of a share over bootstrap samples: relative weight {spread[0]:.3f}, regression weight {spread[1]:.3f}")
    figures = {
        "rotation": plot_rotation(x, y),
        "shares": plot_importance_bars(
            names, {"planted effect": planted, "relative weight": relative, "squared regression weight": shares(regression_weights(x, y) ** 2),
                    "squared correlation": shares(correlation ** 2)},
            "Share of the fit credited to each predictor", "share",
        ),
        "stability": plot_stability(*resampled),
    }

    x, y, meta = data.generate("multiclass", num_classes=NUM_CLASSES, **settings)
    centred = meta["weights"] - meta["weights"].mean(axis=1, keepdims=True)
    figures["classes"] = plot_class_shares(centred, analyse("multiclass", x, y))
    show_figures("relative_weights", figures)


if __name__ == "__main__":
    main()
