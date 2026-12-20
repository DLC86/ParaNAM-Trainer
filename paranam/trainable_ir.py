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


class _FFTIR:
    """Reuse the acoustic and filter transforms across forward and adjoint.

    The first M-1 circular correlation indices are the linear valid
    correlations since both operands are zero padded.
    """
    def __init__(self, raw, tail):
        from scipy.fft import next_fast_len, rfft
        self.raw_size = len(raw)
        self.taps = len(tail)+1
        self.frames = self.raw_size-self.taps+1
        self.size = next_fast_len(self.raw_size+self.taps-1, real=True)
        self.signal = rfft(raw, self.size, workers=1)
        self.filter = rfft(coefficients(tail), self.size, workers=1)

    def forward(self):
        from scipy.fft import irfft
        start = self.taps-1
        return irfft(self.signal*self.filter, self.size, workers=1)[start:start+self.frames].copy()

    def backward(self, error):
        from scipy.fft import rfft, irfft
        spectrum = rfft(error, self.size, workers=1)
        correlation = irfft(spectrum*self.filter.conj(), self.size, workers=1)
        dx = np.concatenate((correlation[-(self.taps-1):], correlation[:self.frames]))
        dh = irfft(self.signal*spectrum.conj(), self.size, workers=1)[:self.taps-1][::-1].copy()
        return dx, dh


class IRKernel:
    def __init__(self, channels, frames, scale, activation, taps):
        from .fast_cpu_model import Kernel
        self.kernel = Kernel(channels, frames+taps-1, scale, activation)
        self.count = self.kernel.count+taps-1

    def forward(self, weights, x):
        self.tail = weights[self.kernel.count:]
        self.raw = self.kernel.forward(weights[:self.kernel.count], x)
        # Small IRs are faster with direct convolution. Reuse FFTs only
        # when SciPy would choose FFT convolution for the forward pass.
        from scipy.signal import choose_conv_method
        self.fft = None
        if (len(self.tail) >= 256 and np.isfinite(self.raw).all() and np.isfinite(self.tail).all()
                and choose_conv_method(self.raw, coefficients(self.tail), mode="valid") == "fft"):
            self.fft = _FFTIR(self.raw, self.tail)
        return self.fft.forward() if self.fft is not None else forward(self.raw, self.tail)

    def backward(self, error):
        dx, dh = (self.fft.backward(error) if self.fft is not None and np.isfinite(error).all()
                  else backward(self.raw, self.tail, error))
        return np.concatenate((self.kernel.backward(dx), dh))
