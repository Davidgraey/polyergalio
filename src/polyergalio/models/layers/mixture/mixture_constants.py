"""Enums for the mixture-of-experts layers. Each accepts its string value: VotingMode("gate")."""
from enum import Enum


class VotingMode(Enum):
    """What a vote does to its expert: scale it, or switch it fully on or off."""
    WEIGHT = "weight"
    GATE = "gate"


class VotingActivation(Enum):
    """Experts compete (softmax), compete with an option for none (softmax_one), or are scored independently."""
    SOFTMAX = "softmax"
    SOFTMAX_ONE = "softmax_one"
    SIGMOID = "sigmoid"


class RoutingUnit(Enum):
    """What casts one vote: every position, or a whole sample."""
    TOKEN = "token"
    SAMPLE = "sample"
