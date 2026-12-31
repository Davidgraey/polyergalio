"""Which samples to show, and in what order."""

import numpy as np
import pandas as pd

from models.uncertainty import LOW_CONFIDENCE, MODEL_STRATEGIES, label_score, model_score
from session.workspace import Workspace, stable_order

HIGHEST, AVERAGE = "Highest task score", "Average across tasks"


def score_table(work: Workspace, strategy: str, scope: str = "All") -> pd.DataFrame:
    """
    Uncertainty per sample (rows) and active task (columns).

    Blank where a score does not apply: a task without a trained model, or a label strategy without a label.
    """
    table = {}
    for task in work.active:
        if strategy != LOW_CONFIDENCE and work.project.models.live(task) is None:
            table[task.id] = pd.Series(dtype=float)
            continue
        probabilities, labels = work.probabilities(task), work.labeled(task)
        scores = {}
        for sample in work.dataset.samples:
            label = labels.get(sample.id)
            if scope != "All" and (label is not None) != (scope == "Labeled"):
                continue
            answer = probabilities[sample.id]
            scores[sample.id] = (model_score(task, answer, strategy) if strategy in MODEL_STRATEGIES
                                 else label_score(task, sample, answer, label, strategy))
        table[task.id] = pd.Series(scores, dtype=float)
    return pd.DataFrame(table).reindex([sample.id for sample in work.dataset.samples])


def initial_order(work: Workspace, shuffled: bool, hide_complete: bool) -> list[str]:
    """Every sample in dataset or shuffled order."""
    samples = work.dataset.samples
    order = stable_order(len(samples), work.dataset.sha256) if shuffled else range(len(samples))
    hidden = work.complete() if hide_complete else set()
    return [samples[index].id for index in order if samples[index].id not in hidden]


def ranked_order(
    work: Workspace, strategy: str, rank_by: str, scope: str, size: int, hide_reviewed: bool,
) -> dict[str, tuple[float, str]]:
    """The samples most in need of review first, each with its score and the id of the task behind it."""
    table = score_table(work, strategy, scope)
    if hide_reviewed:
        for task in work.active:
            table.loc[table.index.isin(work.reviewed(task)), task.id] = np.nan
    if rank_by in table:
        table = table[[rank_by]]
    table = table.dropna(how="all")
    scores = table.mean(axis=1) if rank_by == AVERAGE else table.max(axis=1)
    scores = scores.sort_values(ascending=False, kind="stable").head(size)
    return {name: (score, table.loc[name].idxmax()) for name, score in scores.items()}
