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
        self.native = None
        try:
            from .gpugrad_model import NativeFirFFT
            self.native = NativeFirFFT(raw, tail)
        except (RuntimeError, ValueError, MemoryError, OSError, AttributeError):
            pass
        if self.native is not None:
            return
        from scipy.fft import next_fast_len, rfft
        self.raw_size = len(raw)
        self.taps = len(tail)+1
        self.frames = self.raw_size-self.taps+1
        self.size = next_fast_len(self.raw_size+self.taps-1, real=True)
        self.signal = rfft(raw, self.size, workers=1)
        self.filter = rfft(coefficients(tail), self.size, workers=1)

    def forward(self):
        if self.native is not None:
            return self.native.forward()
        from scipy.fft import irfft
        start = self.taps-1
        return irfft(self.signal*self.filter, self.size, workers=1)[start:start+self.frames].copy()

    def backward(self, error):
        if self.native is not None:
            return self.native.backward(error)
        from scipy.fft import rfft, irfft
        spectrum = rfft(error, self.size, workers=1)
        correlation = irfft(spectrum*self.filter.conj(), self.size, workers=1)
        dx = np.concatenate((correlation[-(self.taps-1):], correlation[:self.frames]))
        dh = irfft(self.signal*spectrum.conj(), self.size, workers=1)[:self.taps-1][::-1].copy()
        return dx, dh


# Shape-specific direct vs cached FFT selection. No real model weights
# enter the benchmark, and concurrent kernel threads share the decision.
import threading
_ir_lock=threading.Lock()
_ir_choices={}
_ir_scope=None

def ir_method(frames,taps):
    global _ir_scope
    from . import native_autotune as tune
    import scipy
    import os
    forced=os.environ.get("PARANAM_FAST_CPU_IR_FFT","auto")
    if forced in ("0","1"):
        return "fft" if forced=="1" else "direct"
    if not tune.enabled() or os.environ.get("PARANAM_VULKAN_DETERMINISTIC")=="1":
        return "legacy"
    key=(frames,taps,scipy.__version__)
    with _ir_lock:
        token=tune.scope_token()
        if token is not _ir_scope:
            _ir_choices.clear()
            _ir_scope=token
        if key in _ir_choices:
            return _ir_choices[key]
        cached=tune.cached("cpu-ir",key,["direct","fft"])
        if cached is not None:
            _ir_choices[key]=cached
            return cached
        rng=np.random.default_rng(746)
        raw=rng.normal(0,.1,frames+taps-1).astype(np.float32)
        tail=rng.normal(0,.01,taps-1).astype(np.float32)
        err=rng.normal(0,.01,frames).astype(np.float32)
        from scipy.signal import convolve,correlate
        def call(choice):
            if choice=="fft":
                f=_FFTIR(raw,tail)
                return f.forward(),*f.backward(err)
            return (convolve(raw,coefficients(tail),mode="valid",method="direct"),
                    convolve(err,coefficients(tail)[::-1],mode="full",method="direct"),
                    correlate(raw,err,mode="valid",method="direct")[::-1][1:])
        try:
            choice,times=tune.choose("cpu-ir",key,"direct",["fft"],
                lambda c:tune.measure(lambda:call(c)),tolerance=2e-4)
        except (RuntimeError,MemoryError,OSError,ValueError):
            choice="legacy"
        _ir_choices[key]=choice
        return choice


class IRKernel:
    def __init__(self, channels, frames, scale, activation, taps, kernel=None):
        if kernel is None:
            from .fast_cpu_model import Kernel
            kernel = Kernel(channels, frames+taps-1, scale, activation)
        self.kernel = kernel
        self.count = self.kernel.count+taps-1
        self.method = ir_method(frames,taps)

    def forward(self, weights, x):
        self.tail = weights[self.kernel.count:]
        self.raw = self.kernel.forward(weights[:self.kernel.count], x)
        # Small IRs are faster with direct convolution. Reuse FFTs only
        # when SciPy would choose FFT convolution for the forward pass.
        from scipy.signal import choose_conv_method
        self.fft = None
        if ((self.method=="fft" or (self.method=="legacy" and len(self.tail)>=256 and
                choose_conv_method(self.raw,coefficients(self.tail),mode="valid")=="fft"))
                and np.isfinite(self.raw).all() and np.isfinite(self.tail).all()):
            self.fft = _FFTIR(self.raw, self.tail)
        if self.fft is not None:
            return self.fft.forward()
        if self.method=="direct":
            from scipy.signal import convolve
            return np.asarray(convolve(self.raw,coefficients(self.tail),mode="valid",method="direct"),np.float32)
        return forward(self.raw,self.tail)

    def backward(self, error):
        if self.fft is not None and np.isfinite(error).all():
            dx,dh=self.fft.backward(error)
        elif self.method=="direct":
            from scipy.signal import convolve,correlate
            dx=convolve(error,coefficients(self.tail)[::-1],mode="full",method="direct")
            dh=correlate(self.raw,error,mode="valid",method="direct")[::-1][1:]
        else:
            dx,dh=backward(self.raw,self.tail,error)
        return np.concatenate((self.kernel.backward(dx), dh))

