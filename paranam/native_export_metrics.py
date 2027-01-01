"""Native A2 export metadata. Uses the exact NAM reference stimulus and PNAM-Engine."""
from importlib import resources
import ctypes
import math

import numpy as np


def reference_stimulus():
    """The original 48 kHz mono WAV, interpreted as float32 PCM without resampling."""
    import soundfile as sf
    resource = resources.files("nam").joinpath("models", "_resources", "loudness_input.wav")
    with resources.as_file(resource) as path:
        samples, rate = sf.read(path, dtype="float32")
    if rate != 48000 or samples.ndim != 1 or len(samples) < 7:
        raise ValueError("Invalid NAM metadata reference stimulus")
    return samples


def _format_metrics(loudness, gain):
    result = {}
    if math.isfinite(loudness):
        result["loudness"] = loudness
    if math.isfinite(gain):
        result["gain"] = gain
    return result


def static_a2_metadata(model, stimulus=None):
    """Measure a serialized static A2 (optionally followed by the trainable FIR).

    Do not reconstruct a Torch network or change the exported weights. The
    final serialized head scale is separate from the native parameter vector.
    """
    from nam._a2_options import acoustic_activation
    from .trainable_ir import split_nam, validate_taps
    from .gpugrad_model import ACTIVATIONS

    wave, ir = split_nam(model)
    if wave["architecture"] != "WaveNet":
        raise ValueError("Native export metadata requires an A2 WaveNet")
    flat = np.asarray(wave["weights"], dtype=np.float32)
    width = next((c for c in (3, 8, 16) if len(flat) - 1 == 179*c*c + 86*c + 1), None)
    if flat.ndim != 1 or width is None:
        raise ValueError("Unsupported static A2 export weight layout")
    scale = float(flat[-1])
    weights = flat[:-1]
    taps = 0
    if ir is not None:
        taps = validate_taps(len(ir["weights"]))
        if (not taps or ir["weights"][0] != 1.0 or
                ir["config"]["receptive_field"] != taps or ir["config"].get("bias")):
            raise ValueError("Invalid trainable IR in native export")
        weights = np.concatenate((weights, np.asarray(ir["weights"][1:], np.float32)))
    activation = ACTIVATIONS[acoustic_activation(wave["config"])]
    return conditioned_a2_metadata(weights, width, scale, activation, taps, stimulus)


def conditioned_a2_metadata(weights, width, scale, activation, taps=0, stimulus=None):
    """Measure an already conditioned A2 using the native acoustic graph."""
    from .gpugrad_model import _library, cpu_library_path

    x = np.ascontiguousarray(reference_stimulus() if stimulus is None else stimulus, dtype=np.float32)
    if x.ndim != 1 or len(x) < 7:
        raise ValueError("Expected a mono metadata stimulus")
    weights = np.ascontiguousarray(weights, dtype=np.float32)
    lib = _library(cpu_library_path())
    (measure,) = lib.require(("pnam_a2_metadata",), "native export metadata")
    loudness, gain = ctypes.c_double(), ctypes.c_double()
    lib.check(measure(weights, weights.size, width, scale, activation, taps,
                      x, x.size, ctypes.byref(loudness), ctypes.byref(gain)),
              "native A2 export metadata")
    return _format_metrics(loudness.value, gain.value)


def read_export_template(job, member):
    """Read the actual frozen member layout, not a reconstruction from GUI settings."""
    from pathlib import Path
    from .fast_cpu_training import read

    job = Path(job)
    template = read(job / f"member-{member}" / "native-template.json")
    if template is None:
        template = read(job / "fast-cpu-template.json")
    return template


def parametric_export_model(payload, template):
    """Load selected packed native weights using their original conditioner layout."""
    from .fast_cpu_training import Model

    if template is None:
        raise ValueError("Native parametric export requires its frozen training template")
    # The worker always retains both A2 slots, also for single-width jobs.
    # Check before native inference; never guess shapes from the current UI.
    if payload.get("architecture") not in ("HyperA2", "ParametricSlimmableContainer"):
        raise ValueError("Expected the packed native parametric checkpoint")
    children = payload["config"]["submodels"]
    if [c["name"] for c in children] != ["lite", "full"]:
        raise ValueError("Invalid native A2 checkpoint branch order")
    offset = 0
    for child in children:
        count = child["weight_count"]
        if child["weight_offset"] != offset or count <= child["base_weight_count"]:
            raise ValueError("Invalid native A2 checkpoint weight layout")
        offset += count
    if offset != len(payload["weights"]):
        raise ValueError("Native A2 checkpoint weights do not match branch layout")
    model = Model({**template, "model": payload})
    if model.channels != (3, 8):
        raise ValueError("Invalid native A2 checkpoint widths")
    actual = np.asarray(payload["weights"], np.float32)
    if actual.ndim != 1 or not np.isfinite(actual).all():
        raise ValueError("Native A2 checkpoint weights must be finite")
    if model.film:
        # FiLM stores shared Full weights and a serialized Lite prefix.
        # Check that the actual file is consistent before measuring a prefix
        # of Full: the reader must not hear different Lite weights.
        if model.scales[0] != model.scales[1] or np.any(model.branches[0].net.anchor) or not np.array_equal(
                actual, np.asarray(model.export()["weights"], np.float32)):
            raise ValueError("FiLMA2 serialized shared weights are inconsistent")
    model.require_host_conditioner()
    return model


def parametric_a2_metadata(model, sides, stimulus=None):
    """Condition at the exported nominal controls, then measure each active width.

    The payload parameter array is the frozen neural input order. Display
    indices and switch option display order do not change that order.
    """
    from .fast_cpu_training import controls
    from .gpugrad_model import ACTIVATIONS

    params = model.payload["config"]["params"]
    values = {p["name"]: p["default"] for p in params}
    if len(values) != len(params):
        raise ValueError("Duplicate native export control name")
    encoded = controls({"params": values}, params)
    for branch in model.branches:
        if len(encoded) != branch.net.widths[0]:
            raise ValueError("Native export control dimensions do not match conditioner")
    if not np.isfinite(encoded).all():
        raise ValueError("Nonfinite native export controls")
    conditioned = model.forward(encoded)
    x = reference_stimulus() if stimulus is None else stimulus
    activation = ACTIVATIONS[model.activation]
    return {side: conditioned_a2_metadata(conditioned[side], model.channels[side],
                model.scales[side], activation, stimulus=x) for side in sides}
