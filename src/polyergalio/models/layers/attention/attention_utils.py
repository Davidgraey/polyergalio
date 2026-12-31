"""Checks shared by the attention decoders."""
from polyergalio.models.layers.basic_layers import Layer
from polyergalio.models.validation import CacheError


def check_eval_mode(layer: Layer) -> None:
    """Raise CacheError while the layer is training; decoding would overwrite the caches backward needs."""
    if layer.training:
        raise CacheError("call eval() before decoding so the training caches are left alone")


def check_decoding_started(cache, starters: str = "prefill() or reset_state()") -> None:
    """
    Raise CacheError when a decoder's cache is still None.

    Parameters
    ----------
    cache : the state that decoding continues from
    starters : the calls that create it, named in the error message
    """
    if cache is None:
        raise CacheError(f"call {starters} first")
