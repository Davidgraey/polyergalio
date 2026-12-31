"""Box-and-arrow diagrams for models that are not Network graphs."""

import textwrap

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, Rectangle

from polyergalio.visuals.figure_utils import shared_legend

SOURCE_COLOR = "#ffd166"
STEP_COLOR = "#118ab2"
SINK_COLOR = "#06d6a0"
SKIP_COLOR = "#ef476f"
GRAPH_SCALE = 0.66


def plot_graph(
    edges: list,
    x_spacing: float = 2.7,
    y_spacing: float = 1.6,
    box_width: float = 2.1,
    box_height: float = 1.2,
) -> Figure:
    """
    Layered left-to-right diagram of labelled boxes joined by arrows.

    Parameters
    ----------
    edges : (source, target) label pairs forming an acyclic graph
    x_spacing, y_spacing : distance between layers and between boxes of one layer
    box_width, box_height : box size

    Returns
    -------
    Figure
    """
    nodes = list(dict.fromkeys(name for edge in edges for name in edge))
    parents = {node: [s for s, t in edges if t == node] for node in nodes}
    children = {node: [t for s, t in edges if s == node] for node in nodes}
    depth = {}

    def level(node):
        if node not in depth:
            depth[node] = 1 + max((level(p) for p in parents[node]), default=-1)
        return depth[node]

    for node in nodes:
        level(node)
    for node in nodes:
        if not parents[node]:
            depth[node] = min(depth[child] for child in children[node]) - 1

    layers = {}
    for node in nodes:
        layers.setdefault(depth[node], []).append(node)

    positions = {}
    for layer, members in layers.items():
        for index, node in enumerate(members):
            positions[node] = (layer * x_spacing, ((len(members) - 1) / 2 - index) * y_spacing)

    rows = max(len(members) for members in layers.values())
    skipped = any(depth[target] - depth[source] > 1 for source, target in edges)
    half_height = ((rows - 1) * y_spacing + box_height) / 2 + (0.9 if skipped else 0.2)
    width = max((len(layers) - 1) * x_spacing + box_width + 0.4, 18)
    fig, ax = plt.subplots(figsize=(width * GRAPH_SCALE, 2 * half_height * GRAPH_SCALE + 0.5))

    for node, (x, y) in positions.items():
        color = SOURCE_COLOR if not parents[node] else SINK_COLOR if not children[node] else STEP_COLOR
        ax.add_patch(
            FancyBboxPatch(
                (x - box_width / 2, y - box_height / 2),
                box_width,
                box_height,
                boxstyle="round,pad=0.02",
                facecolor=color,
                edgecolor="black",
                zorder=2,
            )
        )
        ax.text(x, y, textwrap.fill(node, width=17), ha="center", va="center", fontsize=10, zorder=3,
                color="white" if color == STEP_COLOR else "black")

    for source, target in edges:
        (x_from, y_from), (x_to, y_to) = positions[source], positions[target]
        skips = depth[target] - depth[source] > 1
        side = -1 if y_from < 0 else 1
        start = (x_from, y_from + side * box_height / 2) if skips else (x_from + box_width / 2, y_from)
        end = (x_to, y_to + side * box_height / 2) if skips else (x_to - box_width / 2, y_to)
        ax.add_patch(
            FancyArrowPatch(
                start,
                end,
                arrowstyle="-|>",
                mutation_scale=12,
                connectionstyle=f"arc3,rad={-0.15 * side}" if skips else "arc3,rad=0",
                linestyle="--" if skips else "-",
                color=SKIP_COLOR if skips else "gray",
                zorder=1,
            )
        )

    ax.set_xlim(-box_width / 2 - 0.2, width - box_width / 2 - 0.2)
    ax.set_ylim(-half_height, half_height)
    ax.set_aspect("equal")
    ax.axis("off")
    kinds = (("goes in", SOURCE_COLOR), ("step", STEP_COLOR), ("comes out", SINK_COLOR))
    handles = [Patch(facecolor=color, edgecolor="black", label=label) for label, color in kinds]
    if skipped:
        handles.append(Line2D([], [], color=SKIP_COLOR, linestyle="--", label="skips ahead"))
    shared_legend(fig, handles)
    return fig


def plot_parts(parts: list[tuple[str, int]], width: float = 11, max_depth: int = 4, thinnest: float = 0.012) -> Figure:
    """
    Boxes inside boxes, laid out from left to right: every part beside the parts it holds, as tall as its parameter count.

    Parameters
    ----------
    parts : (path, parameters) with parents before children, as named_estimators lists them; the path's depth is the nesting
    width : figure width in inches
    max_depth : levels below the model to draw
    thinnest : least height of a part, as a share of the model's

    Returns
    -------
    Figure
    """
    shown = [(label.count("/"), label.rsplit("/", 1)[-1], count) for label, count in parts if label.count("/") <= max_depth]
    children, trail = {index: [] for index in range(len(shown))}, []
    for index, (depth, _, _) in enumerate(shown):
        trail = trail[:depth] + [index]
        if depth:
            children[trail[depth - 1]].append(index)
    floor = max(shown[0][2] * thinnest, 1)
    heights = {}
    for index in reversed(range(len(shown))):
        heights[index] = max(shown[index][2], floor, sum(heights[child] for child in children[index]))

    leaves = sum(not held for held in children.values())
    levels = max(depth for depth, _, _ in shown) + 1
    figure_height = float(np.clip(0.36 * leaves, 3, 10))
    figure, axis = plt.subplots(figsize=(width, figure_height))
    palette = plt.get_cmap("tab10")
    column = width / levels

    def place(index: int, top: float, color) -> None:
        depth, name, count = shown[index]
        share = heights[index] / heights[0]
        axis.add_patch(Rectangle((depth, top - share), 1, share, facecolor=color, alpha=max(0.6 - 0.12 * depth, 0.15), edgecolor="none"))
        axis.add_patch(Rectangle((depth, top - share), 1, share, fill=False, edgecolor="white", linewidth=1.2))
        if share * figure_height > 0.18:
            room = int(column * 11)
            labels = (f"{name}  {count:,}", name, name[:room - 1] + "…")
            label = next((label for label in labels if len(label) <= room), labels[-1])
            axis.text(depth + 0.02, top - share / 2, label, va="center", fontsize=10)
        for order, child in enumerate(children[index]):
            place(child, top, palette(order % 10) if depth == 0 else color)
            top -= heights[child] / heights[0]

    place(0, 1.0, "lightgray")
    axis.set(xlim=(0, levels), ylim=(0, 1))
    axis.axis("off")
    figure.tight_layout(pad=0)
    return figure


PHASE_COLORS = {
    "discover": "#f4a261",
    "connect": "#ffd166",
    "initialize": "#118ab2",
    "step": "#06d6a0",
    "aggregate": "#8338ec",
    "apply": "#ef476f",
    "collect": "#90be6d",
}
STATUS_COLORS = {
    "listening": "#e0e0e0",
    "connected": "#ffd166",
    "rejected": "#ef476f",
    "discovered": "#fbe3c8",
    "skipped": "#f1f1f1",
    "dropped": "#ef9a9a",
    "restarted": "#ffcc80",
    "reconnected": "#b2dfdb",
    "initialized": "#a8dadc",
    "stepped": "#b7efc5",
    "updated": "#cdb4db",
    "collected": "#c7e9b4",
}
PHASE_MESSAGES = {
    "discover": ("who is there? (UDP)", "node id + port"),
    "connect": ("challenge reply (HMAC)", "accepted + node id"),
    "initialize": ("model + hyperparameters", "completed"),
    "step": ("data shard", "gradients + loss"),
    "aggregate": (None, None),
    "apply": ("pooled gradients", "completed"),
    "collect": ("export model", "serialized weights"),
}


def plot_cluster(nodes: list, phases: tuple, phase, round_index: int, pooled_norm) -> Figure:
    """
    Orchestrator, nodes and the messages of the current phase, under a strip of the phases.

    Parameters
    ----------
    nodes : dicts with id, status and, once known, rows, loss, gradient_norm, sent_kb, received_kb
    phases : phase names in order, drawn as the strip along the top
    phase : phase that just ran, or None
    round_index : completed rounds
    pooled_norm : norm of the last pooled gradients, or None

    Returns
    -------
    Figure
    """
    slot = 1.7
    bottom = -1.2 - slot * (len(nodes) - 1) - 0.9
    fig, ax = plt.subplots(figsize=(12, (1.2 - bottom) * 0.72))
    ax.set_xlim(0, 10)
    ax.set_ylim(bottom, 1.2)
    ax.axis("off")
    current = phases.index(phase) if phase in phases else -1
    step = 9.4 / len(phases)

    for index, name in enumerate(phases):
        active = index == current
        ax.add_patch(
            FancyBboxPatch(
                (0.3 + index * step, 0.15),
                step - 0.15,
                0.6,
                boxstyle="round,pad=0.02",
                facecolor=PHASE_COLORS[name] if index <= current else "#f1f1f1",
                edgecolor="black",
                linewidth=2.5 if active else 0.8,
            )
        )
        ax.text(0.3 + index * step + (step - 0.15) / 2, 0.45, name, ha="center", va="center", fontsize=11, fontweight="bold" if active else "normal")

    middle = -1.2 - slot * (len(nodes) - 1) / 2
    ax.add_patch(
        FancyBboxPatch(
            (0.3, middle - 0.8),
            2.6,
            1.6,
            boxstyle="round,pad=0.03",
            facecolor=SOURCE_COLOR,
            edgecolor="black",
            linewidth=2.5 if phase == "aggregate" else 1.0,
        )
    )
    orchestrator_text = f"Orchestrator\nround {round_index}"
    if pooled_norm is not None:
        orchestrator_text += f"\npooled |g| {pooled_norm:.3f}"
    if phase == "aggregate":
        orchestrator_text += "\naveraging gradients"
    ax.text(1.6, middle, orchestrator_text, ha="center", va="center", fontsize=12)

    outbound, inbound = PHASE_MESSAGES.get(phase, (None, None))
    for index, node in enumerate(nodes):
        y = -1.2 - index * slot
        rejected = node["status"] == "rejected"
        ax.add_patch(
            FancyBboxPatch(
                (6.3, y - 0.65),
                3.4,
                1.3,
                boxstyle="round,pad=0.03",
                facecolor=STATUS_COLORS.get(node["status"], "#e0e0e0"),
                edgecolor="black",
            )
        )
        lines = [node["id"], node["status"]]
        if "rows" in node:
            lines.append(f"{node['rows']} rows  loss {node['loss']:.3f}  |g| {node['gradient_norm']:.3f}")
        ax.text(8.0, y, "\n".join(lines), ha="center", va="center", fontsize=11)

        offline = node["status"] in ("listening", "dropped", "skipped", "restarted") or (
            node["status"] == "discovered" and phase != "discover"
        )
        active = phase in PHASE_COLORS and phase != "aggregate" and not offline
        color = "#ef476f" if rejected else PHASE_COLORS[phase] if active else "#cccccc"
        style = "--" if rejected or not active else "-"
        for offset, message, direction, size in ((0.22, outbound, 1, node.get("sent_kb")), (-0.22, inbound, -1, node.get("received_kb"))):
            start, end = (2.95, 6.25) if direction == 1 else (6.25, 2.95)
            ax.add_patch(
                FancyArrowPatch(
                    (start, y + offset),
                    (end, y + offset),
                    arrowstyle="-|>",
                    mutation_scale=12,
                    color=color,
                    linestyle=style,
                    linewidth=1.8 if active else 1.0,
                )
            )
            if active and message and not (rejected and direction == -1):
                label = "rejected" if rejected else message + (f" ({size:.1f} KB)" if size else "")
                ax.text(4.6, y + offset + 0.12, label, ha="center", va="bottom", fontsize=10, color="black")
    return fig
