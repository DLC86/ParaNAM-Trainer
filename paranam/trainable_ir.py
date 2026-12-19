"""Experimental static A2 + causal FIR. Tap zero stays exactly one.

The FIR is shared between training windows of each width, independently for Lite
and Full. Its remaining taps are initialized to zero and trained by Adam.
Native engines keep the A2 on their original backend; the optional FIR runs
on the host with SciPy's direct/FFT convolution selection.
"""
from copy import deepcopy
import numpy as np


def validate_taps(value):
    if type(value) is not int or (value != 0 and not 2 <= value <= 8192):
        raise ValueError("Trainable IR must be Off or 2–8192 taps")
    return value


def split_nam(model):
    """Return acoustic WaveNet and optional linear FIR submodel."""
    if model["architecture"] != "Sequential":
        return model, None
    wave, ir = model["config"]["models"]
    if wave["architecture"] != "WaveNet" or ir["architecture"] != "Linear":
        raise ValueError("Expected A2 followed by a linear impulse response")
    return wave, ir


def wrap_nam(wave, tail):
    if len(tail) == 0:
        return wave
    ir = dict(version=wave["version"], architecture="Linear",
              config=dict(receptive_field=len(tail)+1, bias=False),
              weights=[1.0, *np.asarray(tail, np.float32).tolist()],
              sample_rate=wave["sample_rate"], metadata={})
    return dict(version=wave["version"], architecture="Sequential",
                config=dict(models=[wave, ir]), weights=[],
                sample_rate=wave["sample_rate"], metadata=deepcopy(wave["metadata"]))


def coefficients(tail):
    return np.concatenate((np.ones(1, np.float32), tail))


def forward(raw, tail):
    from scipy.signal import convolve
    return np.asarray(convolve(raw, coefficients(tail), mode="valid"), np.float32)


def backward(raw, tail, error):
    from scipy.signal import convolve, correlate
    dx = convolve(error, coefficients(tail)[::-1], mode="full")
    # Correlation runs from the oldest to the newest sample; reverse for
    # NAM's impulse-response order and drop the fixed first coefficient.
    dh = correlate(raw, error, mode="valid")[::-1][1:]
    return np.asarray(dx, np.float32), np.asarray(dh, np.float32)


class IRKernel:
    def __init__(self, channels, frames, scale, activation, taps):
        from .fast_cpu_model import Kernel
        self.kernel = Kernel(channels, frames+taps-1, scale, activation)
        self.count = self.kernel.count+taps-1

    def forward(self, weights, x):
        self.tail = weights[self.kernel.count:]
        self.raw = self.kernel.forward(weights[:self.kernel.count], x)
        return forward(self.raw, self.tail)

    def backward(self, error):
        dx, dh = backward(self.raw, self.tail, error)
        return np.concatenate((self.kernel.backward(dx), dh))
