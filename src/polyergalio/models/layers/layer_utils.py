"""Helpers shared by the layers that build their own sublayers."""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from polyergalio.models.layers.basic_layers import Layer


def build_layer(config, layer_classes: dict[type, type[Layer]]) -> Layer:
    """
    Build the layer that a config describes.

    Parameters
    ----------
    config : a config dataclass holding the layer's constructor arguments
    layer_classes : {config class: layer class}, the layers accepted here
    """
    layer_class = layer_classes.get(type(config))
    if layer_class is None:
        accepted = ", ".join(sorted(config_class.__name__ for config_class in layer_classes))
        raise ValueError(f"cannot build a layer from {type(config).__name__}; expected one of {accepted}")
    return layer_class(**vars(config))
