"""Figures that explain what a model did: which tokens or features mattered, and what a spectral gate passes."""
from typing import Callable, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from numpy.typing import NDArray

from polyergalio.visuals.figure_utils import colour_scale, panel_grid, shared_legend
from polyergalio.visuals.visuals_constants import FULL_WIDTH

TRUTH_COLOR = "#f4a261"
MODEL_COLOR = "#118ab2"
RAISES_COLOR = "#06a77d"
LOWERS_COLOR = "#ef476f"
NEUTRAL_COLOR = "#9aa5b1"


def plot_importance_bars(names: Sequence[str], columns: dict, title: str, xlabel: str = "") -> Figure:
    """
    Grouped horizontal bars, one group per name and one bar per column.

    Parameters
    ----------
    names : feature names, drawn top to bottom
    columns : legend label -> (names,) values; the first is drawn in the truth colour
    """
    palette = [TRUTH_COLOR, MODEL_COLOR, "#8338ec", NEUTRAL_COLOR]
    height = 0.8 / len(columns)
    positions = np.arange(len(names))
    figure, axis = plt.subplots(figsize=(10, (0.16 + 0.18 * len(columns)) * len(names) + 1.8))
    for index, (label, values) in enumerate(columns.items()):
        axis.barh(positions + (index - (len(columns) - 1) / 2) * height, values, height, label=label,
                  color=palette[index % len(palette)])
    axis.set_yticks(positions, names)
    axis.invert_yaxis()
    axis.axvline(0, color="black", linewidth=0.6)
    axis.set(title=title, xlabel=xlabel)
    axis.legend()
    figure.tight_layout()
    return figure


def plot_contributions(names: Sequence[str], contributions: NDArray, baseline: float, title: str,
                       axis_label: str = "model output", max_names: int = 10) -> Figure:
    """
    Waterfall from the baseline to one prediction, the largest contributions first.

    Parameters
    ----------
    names : one label per contribution
    contributions : (names,) additive parts of the prediction
    baseline : the output before any contribution, such as an intercept
    max_names : the rest are summed into one bar
    """
    contributions = np.asarray(contributions, dtype=float)
    order = np.argsort(-np.abs(contributions))
    labels = [names[i] for i in order[:max_names]]
    values = list(contributions[order[:max_names]])
    if len(order) > max_names:
        labels.append(f"{len(order) - max_names} others")
        values.append(contributions[order[max_names:]].sum())
    ends = baseline + np.cumsum(values)
    starts = np.concatenate([[baseline], ends[:-1]])
    figure, axis = plt.subplots(figsize=(10, 0.48 * len(values) + 2))
    axis.barh(range(len(values)), values, left=starts, color=[RAISES_COLOR if v >= 0 else LOWERS_COLOR for v in values])
    span = max(ends.max(), baseline) - min(ends.min(), baseline)
    for row, (start, value) in enumerate(zip(starts, values)):
        axis.text(max(start, start + value) + 0.01 * span, row, f"{value:+.2f}", va="center")
    axis.axvline(baseline, color="gray", linestyle=":", label=f"baseline {baseline:.2f}")
    axis.axvline(ends[-1], color="black", linewidth=1, label=f"prediction {ends[-1]:.2f}")
    axis.set_yticks(range(len(values)), labels)
    axis.invert_yaxis()
    axis.use_sticky_edges = False
    axis.margins(x=0.12)
    axis.set(title=title, xlabel=axis_label)
    directions = [Patch(color=RAISES_COLOR, label="raises it"), Patch(color=LOWERS_COLOR, label="lowers it")]
    axis.legend(handles=[*axis.get_legend_handles_labels()[0], *directions])
    figure.tight_layout()
    return figure


def plot_token_scores(rows: Sequence[Sequence[str]], scores: Sequence[Sequence[float]], titles: Optional[Sequence[str]] = None,
                      title: str = "", limit: Optional[float] = None, line_width: int = 100,
                      score_label: str = "score") -> Figure:
    """
    Text with each token shaded by a score: green for positive, red for negative, plain at zero.

    Parameters
    ----------
    rows : tokens of each text
    scores : one score per token
    titles : a heading per text
    limit : score at full colour, the largest magnitude when None
    line_width : characters before a text wraps
    score_label : what the shading measures, for the legend
    """
    limit = limit or max((abs(value) for row in scores for value in row), default=1.0) or 1.0
    placed, line = [], 0
    for index, (tokens, values) in enumerate(zip(rows, scores)):
        if titles is not None:
            placed.append((0, line, titles[index], None))
            line += 1
        column = 0
        for token, value in zip(tokens, values):
            text = str(token).replace("\u2581", " ").strip() or "\u00b7"
            if column + len(text) > line_width:
                column, line = 0, line + 1
            placed.append((column, line, text, value))
            column += len(text) + 2
        line += 1.6
    figure, axis = plt.subplots(figsize=(FULL_WIDTH, 0.42 * line + (1.1 if title else 0.7)))
    axis.set(xlim=(-1, line_width + 1), ylim=(line, -1))
    axis.axis("off")
    for column, row, text, value in placed:
        if value is None:
            axis.text(column, row, text, fontweight="bold", va="center")
            continue
        strength = min(abs(value) / limit, 1.0)
        color = RAISES_COLOR if value > 0 else LOWERS_COLOR
        axis.text(column, row, text, family="monospace", va="center", parse_math=False,
                  bbox=dict(boxstyle="round,pad=0.15", facecolor=color, alpha=0.75 * strength, edgecolor="none"))
    if title:
        axis.set_title(title, loc="left")
    signs = {np.sign(value) for row in scores for value in row}
    shades = ((1.0, RAISES_COLOR), (-1.0, LOWERS_COLOR))
    shared_legend(figure, [Patch(color=color, alpha=0.75, label=f"{score_label} {sign * limit:+.2g}") for sign, color in shades if sign in signs])
    return figure


def impulse_response(gate: NDArray, length: int) -> tuple[NDArray, NDArray]:
    """
    A spectral gate as a filter over positions.

    Parameters
    ----------
    gate : (batch, heads, frequencies) complex gate over a circular sequence of `length`
    length : positions the gate's transform ran over

    Returns
    -------
    lags from -length // 2, positive ones reading earlier positions, and the (batch, heads, length) filter by lag
    """
    kernel = np.fft.irfft(gate, n=length, axis=-1)
    shift = length // 2
    return np.arange(length) - shift, np.roll(kernel, shift, axis=-1)


def plot_spectral_gate(gate: NDArray, length: int, title: str = "", ideal: Optional[NDArray] = None,
                       max_lag: Optional[int] = None) -> Figure:
    """
    What a spectral attention layer passes, per head: its gate by frequency and the same gate as a filter over lags.

    Parameters
    ----------
    gate : (batch, heads, frequencies) complex gate; the line is the batch mean, the band its spread
    length : positions the gate's transform ran over
    ideal : (length,) filter by lag that would solve the task exactly, from lag -length // 2
    max_lag : widest lag drawn, all when None
    """
    figure, (frequency_axis, lag_axis) = plt.subplots(1, 2, figsize=(FULL_WIDTH, 5))
    frequencies = np.arange(gate.shape[-1]) / length
    lags, kernel = impulse_response(gate, length)
    keep = np.abs(lags) <= (max_lag or length)
    if ideal is not None:
        lag_axis.bar(lags[keep], np.asarray(ideal)[keep], color=TRUTH_COLOR, alpha=0.6, label="ideal filter")
    for head in range(gate.shape[1]):
        magnitude = np.abs(gate[:, head])
        line = frequency_axis.plot(frequencies, magnitude.mean(axis=0), label=f"head {head}")[0]
        spread = magnitude.std(axis=0)
        frequency_axis.fill_between(frequencies, magnitude.mean(axis=0) - spread, magnitude.mean(axis=0) + spread,
                                    color=line.get_color(), alpha=0.15)
        lag_axis.plot(lags[keep], kernel[:, head].mean(axis=0)[keep], marker=".", color=line.get_color(), label=f"head {head}")
    frequency_axis.set(xlabel="cycles per position", ylabel="|gate|", title="what passes, by frequency")
    lag_axis.set(xlabel="lag (positive reads earlier positions)", ylabel="weight", title="the same gate as a filter over positions")
    figure.suptitle(title)
    shared_legend(figure)
    return figure


def position_influence(mixer: Callable, x: NDArray, step: float = 1e-3, seed: int = 0) -> NDArray:
    """
    How much each output position moves when each input position does, for any function of a sequence.

    Every input position is nudged along random directions, and the outputs' motion along the same direction is
    averaged. A layer that copies position s to position t gives 1 at [t, s].

    Parameters
    ----------
    mixer : (batch, length, hidden) -> the same shape
    x : (samples, length, hidden) sequences to nudge

    Returns
    -------
    (length, length) influence, output positions by input positions
    """
    samples, length, hidden = x.shape
    directions = np.random.default_rng(seed).choice([-1.0, 1.0], size=(samples, hidden))
    influence = np.empty((length, length))
    for source in range(length):
        nudged, opposite = x.copy(), x.copy()
        nudged[:, source] += step * directions
        opposite[:, source] -= step * directions
        change = (mixer(nudged) - mixer(opposite)) / (2 * step)
        influence[:, source] = np.einsum("sth,sh->t", change, directions) / (samples * hidden)
    return influence


def plot_influence(panels: dict, title: str = "") -> Figure:
    """
    Influence matrices side by side on one colour scale.

    Parameters
    ----------
    panels : title -> (length, length) from position_influence; the first sets the scale
    """
    limit = np.abs(next(iter(panels.values()))).max()
    figure, axes = panel_grid(len(panels), height=5)
    for axis, (name, influence) in zip(axes, panels.items()):
        image = axis.imshow(influence, cmap="PRGn", vmin=-limit, vmax=limit)
        axis.set(title=name, xlabel="input position", ylabel="output position")
    colour_scale(figure, image, axes, "influence")
    figure.suptitle(title)
    return figure


def plot_reliability(confidence: NDArray, correct: NDArray, title: str = "Confidence against accuracy", bins: int = 8) -> Figure:
    """
    Accuracy within each confidence bin against the bin's mean confidence; a calibrated model follows the diagonal.

    Parameters
    ----------
    confidence : (n,) probability given to the predicted answer, or a dict of label -> such an array
    correct : (n,) whether the prediction was right
    """
    groups = confidence if isinstance(confidence, dict) else {"model": confidence}
    correct = np.asarray(correct, dtype=float)
    figure, (axis, count_axis) = plt.subplots(1, 2, figsize=(FULL_WIDTH, 5))
    axis.plot([0, 1], [0, 1], "k--", linewidth=0.8, label="calibrated")
    edges = np.linspace(0, 1, bins + 1)
    for label, values in groups.items():
        members = np.clip(np.digitize(values, edges) - 1, 0, bins - 1)
        filled = [b for b in range(bins) if np.any(members == b)]
        axis.plot([values[members == b].mean() for b in filled], [correct[members == b].mean() for b in filled],
                  marker="o", label=label)
        count_axis.hist(values, bins=edges, alpha=0.5, label=label)
    axis.set(xlabel="confidence", ylabel="accuracy", xlim=(0, 1.02), ylim=(0, 1.05), title=title)
    count_axis.set(xlabel="confidence", ylabel="answers", title="how often each confidence is used")
    axis.legend()
    count_axis.legend()
    figure.tight_layout()
    return figure
