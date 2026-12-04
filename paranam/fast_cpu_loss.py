"""NumPy/SciPy gradients for the ParaNAM waveform and spectral objectives."""
from functools import lru_cache
import math

import numpy as np
from scipy.fft import irfft, rfft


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
    return [None if e is None else tuple(v*max(1., floor/e[0]) for v in e)
            for e in result]


def waveform_gradient(pred, target, settings, energies=None, synthetic=False, scale=1.):
    error = pred - target
    mode = settings.get("waveform_loss", "mse")
    if synthetic or mode == "mse":
        # ESR objectives use ordinary unweighted MSE for synthetic mute.
        if synthetic and mode != "mse":
            scale = 1.
        return error * (2*scale/error.size)
    if mode == "segment_esr":
        power = np.sum(target**2, axis=-1, keepdims=True)
        eligible = power >= target.shape[-1]*10**(settings["segment_esr_min_rms_dbfs"]/10)
        return np.where(eligible, 2*error/(power+1e-12), 0) / max(1, eligible.sum())
    raw, emphasized = energies
    pre = settings.get("dual_pre_emphasis", .85)
    grad = error * (2*settings.get("dual_raw_weight", 1.)*scale/(raw*error.size))
    hp = pre_emphasis(error, pre)
    hp *= 2*scale/(emphasized*hp.size)
    grad[:, 1:] += hp
    grad[:, :-1] -= pre*hp
    if mode == "dual_file_esr_level":
        pred_power = np.mean(pred**2, axis=-1, keepdims=True) + 1e-14
        target_power = np.mean(target**2, axis=-1, keepdims=True)
        eligible = target_power >= 10**(settings["rms_level_min_rms_dbfs"]/10)
        error_db = 10*(np.log10(pred_power)-np.log10(target_power+1e-14))
        huber_slope = np.where(eligible, np.clip(error_db/3, -1, 1), 0)
        factor = settings["rms_level_weight"]*20/(3*np.log(10)*pred.shape[-1]*max(1, eligible.sum()))
        grad += factor*huber_slope*pred/pred_power
    return grad


RESOLUTIONS = ((1024, 120, 600), (2048, 240, 1200), (512, 50, 240))


@lru_cache(maxsize=3)
def hann(n_fft, length):
    window = (.5 - .5*np.cos(2*np.pi*np.arange(length)/length)).astype(np.float32)
    left = (n_fft-length)//2
    return np.pad(window, (left, n_fft-length-left))


def spectral_gradient(pred, target):
    grad = np.zeros_like(pred)
    for fft, hop, length in RESOLUTIONS:
        pad = fft//2
        if pred.shape[-1] <= pad:
            raise ValueError("MRSTFT requires NY greater than 1024 samples")
        window = hann(fft, length)

        def transform(signal):
            centered = np.pad(signal, ((0, 0), (pad, pad)), mode="reflect")
            frames = np.lib.stride_tricks.sliding_window_view(centered, fft, axis=-1)[:, ::hop]
            return rfft(frames*window)

        spectrum = transform(pred)
        energy = spectrum.real**2 + spectrum.imag**2
        magnitude = np.sqrt(np.maximum(energy, 1e-8))
        goal = np.maximum(np.abs(transform(target)), 1e-4)
        difference = magnitude - goal
        norm = np.linalg.norm(difference.ravel())
        derivative = np.sign(difference)/(magnitude*magnitude.size)
        if norm:
            derivative += difference/(norm*np.linalg.norm(goal.ravel()))
        adjoint = np.where(energy >= 1e-8, derivative/magnitude, 0)*spectrum
        # A one-sided real DFT has one DC/Nyquist term and pairs elsewhere.
        adjoint[..., (0, -1)] *= 2
        frames = irfft(adjoint, n=fft)*(fft/2)*window
        centered = np.zeros((pred.shape[0], pred.shape[-1]+2*pad), dtype=pred.dtype)
        for i in range(frames.shape[1]):
            centered[:, i*hop:i*hop+fft] += frames[:, i]
        center = centered[:, pad:-pad]
        center[:, 1:pad+1] += centered[:, :pad][:, ::-1]
        center[:, -pad-1:-1] += centered[:, -pad:][:, ::-1]
        grad += center
    return grad / len(RESOLUTIONS)


def rates_for_update(config, base_rates, epoch, completed_updates):
    if not config:
        return base_rates
    kind, kwargs = config["class"], config["kwargs"]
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
