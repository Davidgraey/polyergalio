"""Dataset selection and editing shared by the supervised pages."""

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
import streamlit as st
from common import edit_table, setting_row
from polyergalio.generators import RandomDatasetGenerator

TASKS = ("regression", "binary", "multiclass", "multilabel")


@dataclass
class SupervisedData:
    """x, y and, while the table still is what the generator made, the generator's meta."""

    task: str
    x: np.ndarray
    y: np.ndarray
    meta: Optional[dict]
    num_classes: int


def to_frame(x: np.ndarray, y: np.ndarray) -> pd.DataFrame:
    """Feature columns F0.. followed by target columns y, or y0.. for several targets."""
    features = pd.DataFrame(x, columns=[f"F{i}" for i in range(x.shape[1])])
    if y.ndim == 1:
        targets = pd.DataFrame({"y": y})
    else:
        targets = pd.DataFrame(y, columns=[f"y{j}" for j in range(y.shape[1])])
    return pd.concat([features, targets], axis=1)


def from_frame(frame: pd.DataFrame, task: str) -> tuple[np.ndarray, np.ndarray]:
    """Split a table back into x and y, target columns being those starting with y."""
    frame = frame.dropna()
    targets = [name for name in frame.columns if str(name).startswith("y")]
    features = [name for name in frame.columns if name not in targets]
    x = frame[features].to_numpy(dtype=float)
    y = frame[targets].to_numpy(dtype=float)
    if task == "regression":
        return x, y[:, 0]
    if task == "multilabel":
        return x, y.astype(int)
    return x, y[:, 0].astype(int)


def select_data(key: str, task: str, samples: int = 300, features: int = 8, classes: int = 4, settings=st,
                informative: Optional[int] = None, correlation: Optional[float] = None, seed: int = 42,
                **options) -> SupervisedData:
    """
    Generator controls and an editable table for one task.

    Parameters
    ----------
    key : unique widget and state prefix
    task : one of TASKS
    samples, features, classes, seed : starting generator settings
    settings : container that receives the generator controls and the table
    informative : starting count of features that carry weight; no control when None
    correlation : starting correlation between neighbouring features; no control when None
    options : other generator arguments, fixed

    Returns
    -------
    SupervisedData; meta is None once the table differs from what was generated
    """
    row = setting_row(settings, "Data")
    options["num_samples"] = int(row.number_input("Rows", 20, 5000, samples, step=20, key=f"{key}_samples"))
    count = options["num_features"] = int(row.number_input("Features", 2, 30, features, key=f"{key}_features"))
    if informative is not None:
        chosen = int(row.number_input("Features that matter", 1, 30, informative, key=f"{key}_informative"))
        options["num_informative"] = min(chosen, count)
    if correlation is not None:
        options["correlation"] = float(row.slider("Correlation between neighbours", 0.0, 0.95, correlation, 0.05, key=f"{key}_correlation"))
    options["noise_scale"] = float(row.number_input("Noise", 0.0, 5.0, 0.33, step=0.05, key=f"{key}_noise"))
    num_classes = 2
    if task in ("multiclass", "multilabel"):
        num_classes = int(row.number_input("Classes", 3, 12, classes, key=f"{key}_classes"))
    if task != "regression":
        options["num_classes"] = num_classes
    seed = int(row.number_input("Seed", 0, 9999, seed, key=f"{key}_seed"))

    def generate():
        x, y, meta = RandomDatasetGenerator(random_seed=seed).generate(task, verbose=False, **options)
        return to_frame(x, y), meta

    with settings:
        frame, meta, unchanged = edit_table(f"{key}_{task}", (task, seed, *sorted(options.items())), generate)
    meta = meta if unchanged else None
    if meta is None:
        settings.caption("The table is no longer what the generator made, so comparisons with the true effects are hidden.")
    x, y = from_frame(frame, task)
    if task == "multiclass":
        num_classes = int(y.max()) + 1
    elif task == "multilabel":
        num_classes = y.shape[1]
    return SupervisedData(task, x, y, meta, num_classes)
