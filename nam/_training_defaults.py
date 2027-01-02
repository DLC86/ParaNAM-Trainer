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



MRSTFT_FLOOR_OFF_DBFS = -300.0


def mrstft_floor_dbfs(settings):
    """Soft log-magnitude floor relative to a full-scale sine; -300 disables it."""
    value = settings.get("mrstft_floor_dbfs", MRSTFT_FLOOR_OFF_DBFS)
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not isfinite(value) or not MRSTFT_FLOOR_OFF_DBFS <= value <= 0):
        raise ValueError("MRSTFT soft floor must be between -300 and 0 dBFS")
    return float(value)


DEFAULT_SYNTHETIC_MUTE_LOSS_WEIGHT = 1.0
SYNTHETIC_MUTE_LOSS_WEIGHT_RANGE = (0., 100.)


def synthetic_mute_loss_weight(settings):
    value = settings.get("synthetic_mute_loss_weight", DEFAULT_SYNTHETIC_MUTE_LOSS_WEIGHT)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or not SYNTHETIC_MUTE_LOSS_WEIGHT_RANGE[0] <= value <= SYNTHETIC_MUTE_LOSS_WEIGHT_RANGE[1]:
        raise ValueError("Synthetic Mute Loss Weight must be between 0 and 100")
    return float(value)




def synthetic_mute_loss_normalized(settings):
    """Frozen loss policy: pre-0.11 jobs used MSE; early 0.11 drafts normalized it.

    New job specs always store an explicit boolean. Older drafts already
    containing a mute weight retain their original objective on resume.
    """
    value = settings.get("synthetic_mute_loss_normalized",
                         "synthetic_mute_loss_weight" in settings)
    if type(value) is not bool:
        raise ValueError("Synthetic Mute Loss normalization must be boolean")
    return value
