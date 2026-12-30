"""Translate ParaNAM's Segment ESR setting to Bolt's replacement-waveform module.

The on-disk Bolt recipe is canonical; a marker allows resume checks to compare
the original user-selected objective without treating the implicit module as a
second independent option.
"""
from copy import deepcopy

MODULE = "segment_esr"
MARKER = "bolt_segment_esr_translated"


def for_bolt(spec):
    """Return spec unchanged unless a parametric Segment ESR choice needs conversion."""
    learning = spec.get("learning", {})
    if spec.get("static_captures") or learning.get("waveform_loss") != "segment_esr":
        return spec
    from nam.models.losses import waveform_loss_settings
    _, minimum = waveform_loss_settings(learning)
    spec = deepcopy(spec)
    learning = spec["learning"]
    modules = learning.setdefault("bolt_modules", {})
    if MODULE in modules:
        raise ValueError("Segment ESR is already selected as the waveform loss; remove the duplicate Bolt module.")
    modules[MODULE] = {"minimum": minimum}
    learning["waveform_loss"] = "mse"
    # The legacy Segment ESR implementation ignores capture-level RMS scaling.
    learning["rms_loss_normalization"] = False
    spec[MARKER] = True
    return spec


def logical_spec(spec):
    """Recover the logical recipe for resume validation only, not for launching Bolt."""
    if not spec.get(MARKER):
        return spec
    from nam.models.losses import waveform_loss_settings
    spec = deepcopy(spec)
    learning = spec["learning"]
    module = learning.get("bolt_modules", {}).pop(MODULE, None)
    if learning.get("waveform_loss") != "mse" or not isinstance(module, dict) or set(module) != {"minimum"}:
        raise ValueError("Invalid frozen Segment ESR module recipe")
    learning["waveform_loss"] = MODULE
    learning["segment_esr_min_rms_dbfs"] = module["minimum"]
    waveform_loss_settings(learning)
    if not learning["bolt_modules"]:
        del learning["bolt_modules"]
    del spec[MARKER]
    return spec
