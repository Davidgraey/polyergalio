"""Enums for the operator layers. Each accepts its string value: SplitAxis("hidden")."""
from enum import Enum


# Operator Layer Constants
class SplitAxis(Enum):
    """The axis a SplitLayer divides: axis 1 (sequence) or the last (hidden)."""
    SEQUENCE = "sequence"
    HIDDEN = "hidden"


# Clusering Layer Constants
class PrototypeOutput(Enum):
    """What a prototype layer emits for each sample."""
    ASSIGNMENT = "assignment"
    DISTANCE = "distance"
    QUANTIZED = "quantized"
    COORDINATES = "coordinates"


# Decomposition Layer Constants
class DecompositionForm(Enum):
    ORTHO = "orthogonalized"
    WHITENED = "whitened"
    PROJECTION = "projection"