"""Defaults shared by the app, capture exports and training backends."""

from math import isfinite

DEFAULT_WEIGHT_DECAY = 0.000000317000
DEFAULT_PARAMETRIC_WEIGHT_DECAY = 0.000040000000
DEFAULT_WAVEFORM_LOSS_SCALE = 1.0
WAVEFORM_LOSS_SCALE_RANGE = (1e-9, 100.0)


def waveform_loss_scale(settings):
    """Multiplier of the Dual File ESR term only, shared by both training backends."""
    value = settings.get("waveform_loss_scale", DEFAULT_WAVEFORM_LOSS_SCALE)
    low, high = WAVEFORM_LOSS_SCALE_RANGE
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not isfinite(value)
        or not low <= value <= high
    ):
        raise ValueError(f"Waveform loss scale must be between {low:g} and {high:g}")
    return float(value)

