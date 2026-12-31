"""
Text as arrays: one row of features for each thing a task labels.

    classification    one row per sample
    token, span       one row per token
    contrastive       one row per candidate

Each named feature (a word, its neighbour, its shape) has a fixed random sign vector, and a row is the normalized sum of
its features. Nothing is fitted, so training and prediction always agree.
"""

import re
import zlib
from functools import lru_cache

import numpy as np
from numpy.typing import NDArray

from tasks.definitions import Task, TaskType
from tasks.text import tokenize
from tasks.values import labels_of

FEATURE_WIDTH = 128


@lru_cache(maxsize=100_000)
def feature_vector(name: str) -> NDArray:
    """Fixed vector of signs for one feature name."""
    return np.random.default_rng(zlib.crc32(name.encode("utf-8"))).choice(np.array([-1, 1], np.int8), FEATURE_WIDTH)


def encode_rows(rows: list[list[str]]) -> NDArray:
    """(rows, FEATURE_WIDTH) from the feature names of each row."""
    encoded = np.zeros((len(rows), FEATURE_WIDTH))
    for index, names in enumerate(rows):
        for name in names:
            encoded[index] += feature_vector(name)
    return encoded / np.maximum(np.linalg.norm(encoded, axis=-1, keepdims=True), 1.0)


def encode_text(text: str) -> NDArray:
    return encode_rows([[f"word={word.lower()}" for word, _, _ in tokenize(text)]])


def token_names(text: str) -> list[list[str]]:
    """Feature names of every token: the word, its shape and suffix, and its neighbours."""
    words = [word for word, _, _ in tokenize(text)]
    lowered = ["<start>", *(word.lower() for word in words), "<end>"]
    return [
        [f"word={lowered[index + 1]}", f"before={lowered[index]}", f"after={lowered[index + 2]}",
         f"suffix={lowered[index + 1][-3:]}",
         f"shape={re.sub('[^A-Z0-9]+', 'x', re.sub('[A-Z]+', 'A', re.sub('[0-9]+', '0', word)))}"]
        for index, word in enumerate(words)
    ]


def input_width(task: Task) -> int:
    return 2 * FEATURE_WIDTH if task.type == TaskType.CONTRASTIVE else FEATURE_WIDTH


def task_inputs(task: Task, sample, candidates: list) -> NDArray:
    """(rows, input_width) model input for one sample."""
    if task.type == TaskType.CLASSIFICATION:
        return encode_text(sample.text)
    if task.type == TaskType.CONTRASTIVE:
        anchor = encode_text(sample.text)
        others = np.vstack([np.zeros((0, FEATURE_WIDTH)), *(encode_text(candidate.text) for candidate in candidates)])
        return np.hstack([anchor * others * np.sqrt(FEATURE_WIDTH), np.abs(anchor - others)])
    return encode_rows(token_names(sample.text))


def task_targets(task: Task, sample, value: dict) -> NDArray:
    """(rows, output_columns) of 0 and 1 for a saved label, lined up with task_inputs. Later spans win overlaps."""
    columns = task.output_columns
    if task.type == TaskType.CLASSIFICATION:
        return np.isin(columns, labels_of(task, value)).astype(float)[None, :]
    if task.type == TaskType.SPAN:
        answers = [columns[0]] * len(tokenize(sample.text))
        for index, (_, start, end) in enumerate(tokenize(sample.text)):
            for span in value["spans"]:
                if span["start"] <= start and end <= span["end"]:
                    answers[index] = span["label"]
    else:
        answers = labels_of(task, value)
    return np.array([[float(column == answer) for column in columns] for answer in answers]).reshape(-1, len(columns))
