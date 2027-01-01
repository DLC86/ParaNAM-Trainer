"""NumPy/SciPy gradients for the ParaNAM waveform and spectral objectives."""
from functools import lru_cache
import math

import numpy as np
from scipy.fft import irfft, rfft

from nam._training_defaults import (synthetic_mute_loss_normalized,
                                   synthetic_mute_loss_weight, waveform_loss_scale)


def mean_power(x):
    return np.mean(np.square(x, dtype=np.float64))


def pre_emphasis(x, coefficient):
    return x[..., 1:] - coefficient*x[..., :-1]


def file_energies(targets, synthetic, coefficient, floor_db):
    result = [None if i in synthetic else
              (mean_power(y), mean_power(pre_emphasis(y, coefficient)))
              for i, y in enumerate(targets)]
    raw = sorted(e[0] for e in result if e is not None)
    if not raw or any(min(e) <= 0 or not np.isfinite(e).all()
                      for e in result if e is not None):
        raise ValueError("Dual File ESR requires positive energy in real captures")
    floor = raw[(len(raw)-1)//2] * 10**(-floor_db/10)
    # A silent target cannot normalize ESR. Use the real training corpus,
    # independently for raw and pre-emphasized energy (before flooring).
    reference = (tuple(float(np.median([e[j] for e in result if e is not None])) for j in (0, 1))
                 if synthetic else None)
    return [reference if e is None else tuple(v*max(1., floor/e[0]) for v in e)
            for e in result]


def mse_batch_scale(settings, energies, synthetic, scale):
    """Multiplier for a pure MSE batch, including Segment ESR's mute fallback."""
    if not synthetic:
        return scale
    weight = synthetic_mute_loss_weight(settings)
    mode = settings.get("waveform_loss", "mse")
    if mode == "mse":
        return weight * scale
    if mode == "segment_esr" and synthetic_mute_loss_normalized(settings):
        return weight / energies[0]
    return weight


def uses_mse_batch(settings, synthetic):
    """An ESR mute uses MSE in the legacy-compatible objective."""
    mode = settings.get("waveform_loss", "mse")
    return mode == "mse" or (synthetic and (
        mode == "segment_esr" or not synthetic_mute_loss_normalized(settings)))



def waveform_gradient(pred, target, settings, energies=None, synthetic=False, scale=1.):
    error = pred - target
    mode = settings.get("waveform_loss", "mse")
    if uses_mse_batch(settings, synthetic):
        return error * (2*mse_batch_scale(settings, energies, synthetic, scale)/error.size)
    if mode == "segment_esr":
        power = np.sum(target**2, axis=-1, keepdims=True)
        eligible = power >= target.shape[-1]*10**(settings["segment_esr_min_rms_dbfs"]/10)
        return np.where(eligible, 2*error/(power+1e-12), 0) / max(1, eligible.sum())
    raw, emphasized = energies
    scale = waveform_loss_scale(settings) * (synthetic_mute_loss_weight(settings) if synthetic else scale)
    pre = settings.get("dual_pre_emphasis", .85)
    grad = error * (2*settings.get("dual_raw_weight", 1.)*scale/(raw*error.size))
    hp = pre_emphasis(error, pre)
    hp *= 2*scale/(emphasized*hp.size)
    grad[:, 1:] += hp
    grad[:, :-1] -= pre*hp
    if mode == "dual_file_esr_level" and not synthetic:
        pred_power = np.mean(pred**2, axis=-1, keepdims=True) + 1e-14
        target_power = np.mean(target**2, axis=-1, keepdims=True)
        eligible = target_power >= 10**(settings["rms_level_min_rms_dbfs"]/10)
        error_db = 10*(np.log10(pred_power)-np.log10(target_power+1e-14))
        huber_slope = np.where(eligible, np.clip(error_db/3, -1, 1), 0)
        factor = settings["rms_level_weight"]*20/(3*np.log(10)*pred.shape[-1]*max(1, eligible.sum()))
        grad += factor*huber_slope*pred/pred_power
    return grad


def waveform_coefficients(target, settings, energies=None, synthetic=False, scale=1.):
    """waveform_gradient as per-window factors, for the GPU (vk_a2_step): (windows, 8) float32 with the error
    factor, the pre-emphasised error factor, the pre-emphasis, 0 (MRSTFT factor), the RMS level factor, the
    target level in dB, 1 (factor of the whole gradient) and 0."""
    batch, samples = target.shape
    out = np.zeros((batch, 8), np.float32)
    out[:, 6] = 1.
    mode = settings.get("waveform_loss", "mse")
    if uses_mse_batch(settings, synthetic):
        out[:, 0] = 2*mse_batch_scale(settings, energies, synthetic, scale)/target.size
        return out
    if mode == "segment_esr":
        power = np.sum(target**2, axis=-1)
        eligible = power >= samples*10**(settings["segment_esr_min_rms_dbfs"]/10)
        out[:, 0] = np.where(eligible, 2/(power+1e-12), 0) / max(1, eligible.sum())
        return out
    raw, emphasized = energies
    scale = waveform_loss_scale(settings) * (synthetic_mute_loss_weight(settings) if synthetic else scale)
    out[:, 0] = 2*settings.get("dual_raw_weight", 1.)*scale/(raw*target.size)
    out[:, 1] = 2*scale/(emphasized*batch*(samples-1))
    out[:, 2] = settings.get("dual_pre_emphasis", .85)
    if mode == "dual_file_esr_level" and not synthetic:
        power = np.mean(target**2, axis=-1) + 1e-14
        eligible = power >= 10**(settings["rms_level_min_rms_dbfs"]/10)
        factor = settings["rms_level_weight"]*20/(3*np.log(10)*samples*max(1, eligible.sum()))
        out[:, 4] = np.where(eligible, factor, 0)
        out[:, 5] = 10*np.log10(power+1e-14)
    return out


RESOLUTIONS = ((1024, 120, 600), (2048, 240, 1200), (512, 50, 240))


@lru_cache(maxsize=3)
def hann(n_fft, length):
    window = (.5 - .5*np.cos(2*np.pi*np.arange(length)/length)).astype(np.float32)
    left = (n_fft-length)//2
    return np.pad(window, (left, n_fft-length-left))


# The batch MRSTFT gradient is a series of elementwise passes over ~300 KB
# spectra. On Windows a fresh temporary for each pass costs more than the
# arithmetic, so every batch window keeps preallocated buffers and works in
# place. scipy's float32 FFTs are faster than numpy's even without an out=.


class _Resolution:
    def __init__(self, samples, fft, hop, length):
        self.fft, self.hop, self.pad = fft, hop, fft//2
        self.window = hann(fft, length)
        self.scaled_window = self.window*np.float32(fft/2)
        self.count = (samples + 2*self.pad - fft)//hop + 1
        shape = (self.count, fft//2 + 1)
        f32 = lambda *shape: np.empty(shape, np.float32)
        self.padded = f32(samples + 2*self.pad)
        self.frames = f32(self.count, fft)
        self.spectrum, self.adjoint = np.empty(shape, np.complex64), np.empty(shape, np.complex64)
        self.energy, self.magnitude, self.goal, self.difference, self.work = (f32(*shape) for _ in range(5))
        self.mask = np.empty(shape, bool)
        # Frames m apart never overlap, so m strided passes replace one
        # Python step per frame in the overlap-add.
        self.m = -(-fft // hop)
        self.stride = self.m*hop
        self.block = np.zeros((-(-self.count // self.m), self.stride), np.float32)
        self.centered = f32(samples + 2*self.pad + 2*self.stride)

    def transform(self, signal):
        pad, padded = self.pad, self.padded
        padded[pad:-pad] = signal
        padded[:pad] = signal[pad:0:-1]
        padded[-pad:] = signal[-2:-pad-2:-1]
        view = np.lib.stride_tricks.sliding_window_view(padded, self.fft)[::self.hop]
        np.multiply(view, self.window, out=self.frames)
        return rfft(self.frames, workers=1)

    def forward(self, pred, target):
        """Keep this window's spectra; return its share of the batch norms."""
        energy, magnitude, goal, work = self.energy, self.magnitude, self.goal, self.work
        np.abs(self.transform(target), out=goal)
        np.maximum(goal, 1e-4, out=goal)
        self.spectrum[...] = spectrum = self.transform(pred)
        np.multiply(spectrum.real, spectrum.real, out=energy)
        np.multiply(spectrum.imag, spectrum.imag, out=work)
        energy += work
        np.maximum(energy, 1e-8, out=magnitude)
        np.sqrt(magnitude, out=magnitude)
        np.subtract(magnitude, goal, out=self.difference)
        np.multiply(self.difference, self.difference, out=work)
        error = float(work.sum(dtype=np.float64))
        np.multiply(goal, goal, out=work)
        return error, float(work.sum(dtype=np.float64))

    def backward(self, norm, goal_norm, size, grad, floor_dbfs=-300.0):
        pad, hop, fft = self.pad, self.hop, self.fft
        derivative, magnitude = self.work, self.magnitude
        np.sign(self.difference, out=derivative)
        derivative /= magnitude
        derivative *= 1/size
        if floor_dbfs > -300.0:
            floor_power = (float(self.window.sum()) * .5 * 10.0**(floor_dbfs/20.0))**2
            power = magnitude*magnitude
            derivative *= power/(power+floor_power)
        if norm:
            np.multiply(self.difference, 1/(norm*goal_norm), out=self.goal)
            derivative += self.goal
        derivative /= magnitude
        np.less(self.energy, 1e-8, out=self.mask)
        np.copyto(derivative, 0, where=self.mask)
        adjoint = np.multiply(self.spectrum, derivative, out=self.adjoint)
        # A one-sided real DFT has one DC/Nyquist term and pairs elsewhere.
        adjoint[:, 0] *= 2
        adjoint[:, -1] *= 2
        frames = np.multiply(irfft(adjoint, n=fft, workers=1), self.scaled_window, out=self.frames)
        centered, block, m, stride = self.centered, self.block, self.m, self.stride
        centered[:] = 0
        for k in range(m):
            part = frames[k::m]
            block[:len(part), :fft] = part
            centered[k*hop:k*hop + len(part)*stride] += block[:len(part)].ravel()
        samples = len(grad)
        grad += centered[pad:pad+samples]
        grad[1:pad+1] += centered[:pad][::-1]
        grad[-pad-1:-1] += centered[samples+pad:samples+2*pad][::-1]


_workspaces = {}


def spectral_gradient(pred, target, map=map, native=None, *, floor_dbfs=-300.0,
                      spectral_convergence=True):
    """Gradient of the mean MRSTFT loss over a batch of windows.

    Spectral convergence uses norms over the whole batch, so each window
    first reports its partial sums, then computes its gradient. Pass a pool's
    map to spread windows over threads; the result does not depend on it.
    Calls must not overlap: windows reuse module-level buffers. With native,
    a list of fast_cpu_model.Spectral (one per window), the library does it.
    """
    batch, samples = pred.shape
    if samples <= RESOLUTIONS[1][0]//2:
        raise ValueError("MRSTFT requires NY greater than 1024 samples")
    if native is not None:
        return _native_spectral_gradient(pred, target, map, native[:batch],
                                         spectral_convergence)
    if samples not in _workspaces:
        _workspaces.clear()  # Keep only the current window length.
        _workspaces[samples] = []
    spaces = _workspaces[samples]
    while len(spaces) < batch:
        spaces.append([_Resolution(samples, *r) for r in RESOLUTIONS])
    pred = np.ascontiguousarray(pred, np.float32)
    target = np.ascontiguousarray(target, np.float32)
    rows = range(batch)
    sums = list(map(lambda i: [r.forward(pred[i], target[i]) for r in spaces[i]], rows))
    # Spectral convergence off: zero error norms remove exactly that
    # term in _Resolution.backward, leaving log-magnitude only.
    norms = [((math.sqrt(sum(s[r][0] for s in sums)) if spectral_convergence else 0.0),
              math.sqrt(sum(s[r][1] for s in sums)))
             for r in range(len(RESOLUTIONS))]
    result = np.zeros((batch, samples), np.float32)

    def backward(i):
        for r, (norm, goal_norm) in zip(spaces[i], norms):
            r.backward(norm, goal_norm, batch*r.magnitude.size, result[i], floor_dbfs)

    list(map(backward, rows))
    result /= len(RESOLUTIONS)
    return result


def _native_spectral_gradient(pred, target, map, states, spectral_convergence=True):
    """The same two passes in the Fast CPU library (one Spectral per window)."""
    batch, samples = pred.shape
    if any(s.samples != samples for s in states):
        raise ValueError("Native MRSTFT state does not match the window length")
    pred = np.ascontiguousarray(pred, np.float32)
    target = np.ascontiguousarray(target, np.float32)
    rows = range(batch)
    sums = list(map(lambda i: states[i].forward(pred[i], target[i]), rows))
    totals = np.zeros(2*len(RESOLUTIONS))
    for part in sums:  # Window order, so the result does not depend on the pool.
        totals += part
    norms = np.sqrt(totals)
    if not spectral_convergence:
        # Native backward adds the convergence term only for norm != 0.
        norms[0::2] = 0.0
    sizes = batch*states[0].counts
    result = np.zeros((batch, samples), np.float32)
    list(map(lambda i: states[i].backward(norms, sizes, result[i]), rows))
    result /= len(RESOLUTIONS)
    return result


def rates_for_update(config, base_rates, epoch, completed_updates, steps_per_epoch=None, planned_epochs=None):
    if not config:
        return base_rates
    kind, kwargs = config["class"], config["kwargs"]
    if kind == "DurationLR":
        from .training_strategies import schedule_factor, step_schedule_factor
        fraction = epoch / max(1, kwargs["epochs"]-1)
        factor = (step_schedule_factor(kwargs["kind"], kwargs["final"], completed_updates,
                     (planned_epochs or kwargs["epochs"])*steps_per_epoch, kwargs["warmup"])
                  if "warmup" in kwargs and steps_per_epoch else
                  schedule_factor(kwargs["kind"], kwargs["final"], fraction))
        return [base * factor for base in base_rates]
    if kind == "IndependentGroupLR":
        schedules = (kwargs["audio"], kwargs["hypernetwork"])
    else:
        schedules = (dict(interval=config.get("interval", "epoch"), **kwargs),)*2
    return [base * schedule["gamma"]**math.floor(
        (completed_updates if schedule["interval"] == "step" else epoch)
        / schedule.get("step_size", 1))
        for base, schedule in zip(base_rates, schedules)]



def capture_loss_scales(target, settings, synthetic=False, noise_power=None):
    """Match the PyTorch capture RMS and independently capped SNR weights.

    noise_power is already scaled to the effective target recording level.
    None represents unavailable pre-blip audio, not an invented measurement.
    """
    total = float(mean_power(target))
    reference = 10**(-18/10)
    if synthetic and settings.get("synthetic_mute_reference_rms"):
        total = reference
    if not np.isfinite(total):
        raise ValueError("Cannot normalize capture with non-finite power")
    rms = 1.0
    if settings.get("rms_loss_normalization"):
        rms = (reference / max(total, 10**(-58/10)))**(settings.get("rms_loss_normalization_exponent", 2.) / 2)
    reliability = 1.0
    if settings.get("snr_weighted_loss_normalization") and not synthetic and noise_power is not None:
        if not np.isfinite(noise_power) or noise_power < 0:
            raise ValueError("Invalid scaled noise power")
        reliability = max(0., 1.-noise_power/total) if total > 0 else (0. if noise_power > 0 else 1.)
    return rms * max(.1, reliability), max(.2, reliability**.5)
