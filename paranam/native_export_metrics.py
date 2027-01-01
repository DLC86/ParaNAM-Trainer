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
    from .gpugrad_model import _library, cpu_library_path, ACTIVATIONS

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
    x = np.ascontiguousarray(reference_stimulus() if stimulus is None else stimulus, dtype=np.float32)
    if x.ndim != 1 or len(x) < 7:
        raise ValueError("Expected a mono metadata stimulus")
    weights = np.ascontiguousarray(weights)
    activation = ACTIVATIONS[acoustic_activation(wave["config"])]
    lib = _library(cpu_library_path())
    (measure,) = lib.require(("pnam_a2_metadata",), "native export metadata")
    loudness, gain = ctypes.c_double(), ctypes.c_double()
    lib.check(measure(weights, weights.size, width, scale, activation, taps,
                      x, x.size, ctypes.byref(loudness), ctypes.byref(gain)),
              "native A2 export metadata")
    return _format_metrics(loudness.value, gain.value)
