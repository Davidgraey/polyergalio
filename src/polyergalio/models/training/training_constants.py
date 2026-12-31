"""Enums for training schedules. Each accepts its string value: ScheduleCurve("linear")."""
from enum import Enum


class ScheduleCurve(Enum):
    """The path a scheduled value takes from its start to its end."""
    SIGMOID = "sigmoid"
    LINEAR = "linear"
