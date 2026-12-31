"""Enums for the structure of prototype maps. Each accepts its string value: StructureEvent("grow")."""
from enum import Enum


class StructureEvent(Enum):
    """A change to a map's prototypes between epochs."""
    GROW = "grow"
    PRUNE = "prune"
    REINIT = "reinit"
    MERGE = "merge"
