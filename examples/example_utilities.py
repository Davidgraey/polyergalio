"""Helpers the examples share."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from polyergalio.models.layers.basic_layers import RNG

FIGURE_FOLDER = Path(__file__).with_name("figures")


def seed_layers(seed: int) -> None:
    """Make the weights of every layer built from here on reproducible."""
    RNG.bit_generator.state = np.random.default_rng(seed).bit_generator.state


def smooth(values, window: int = 20) -> np.ndarray:
    """Moving average, no longer than the values themselves."""
    window = max(1, min(window, len(values)))
    return np.convolve(values, np.ones(window) / window, mode="valid")


def show_figures(example: str, figures: dict[str, Figure]) -> None:
    """Save each figure as figures/<example>_<name>.png beside the examples, then open them."""
    FIGURE_FOLDER.mkdir(exist_ok=True)
    print()
    for name, figure in figures.items():
        path = FIGURE_FOLDER / f"{example}_{name}.png"
        figure.savefig(path, dpi=130, bbox_inches="tight")
        print(f"saved {path.parent.name}/{path.name}")
    plt.show()
