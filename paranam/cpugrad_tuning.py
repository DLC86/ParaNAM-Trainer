"""Measure the actual A2 training and validation paths on cpugrad.

The procedure follows nam-cpu-trainer's tune strategy. GPU choices must
match CPU gradients before their timings can influence the recommendation.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import math
import threading
import time

import numpy as np

from . import gpugrad_model as gpu
from .fast_cpu_loss import spectral_gradient
from .fast_cpu_training import available_cpu_workers

FRAMES = 8192
BATCH = 16
TRAIN_WINDOWS = 80
VALIDATION_FRAMES = 48000 * 9
EPOCH_FRAMES = 9_120_000 - 48000 * (13 + 9)
SECONDS = .75
UNIFORM_GAIN = .02
KERNEL_GAIN = .10


def signal(length):
    """Deterministic, varying-level filtered noise; the target is the input."""
    rng = np.random.default_rng(123)
    noise = rng.standard_normal(length + 31).astype(np.float32)
    impulse = (.2 * .8 ** np.arange(32)).astype(np.float32)
    filtered = np.convolve(noise, impulse, mode="valid")
    levels = rng.uniform(.01, .5, math.ceil(length / 48000)).astype(np.float32)
    return filtered * levels[np.arange(length) // 48000]


def batches(data, frames, batch, windows):
    """Each target is aligned with the last input sample of its receptive field."""
    width = frames + gpu.RECEPTIVE_FIELD
    result = []
    for first in range(0, windows, batch):
        x = np.stack([data[(first+i)*frames:(first+i)*frames+width]
                      for i in range(batch)])
        result.append((x, np.ascontiguousarray(x[:, gpu.RECEPTIVE_FIELD:])))
    return result


def timed_steps(step, inputs, seconds=SECONDS, clock=time.perf_counter):
    start = clock()
    count = 0
    while count == 0 or clock() - start < seconds:
        step(*inputs[count % len(inputs)])
        count += 1
    elapsed = clock() - start
    return 1000 * elapsed / count


def epoch_seconds(step_ms, validation_ms, threads, on_gpu, frames=FRAMES, batch=BATCH):
    steps = math.ceil(math.ceil(EPOCH_FRAMES / frames) / batch)
    train = step_ms * steps
    return (max(train, validation_ms) if on_gpu and threads > 1
            else train + validation_ms) / 1000


def choose_uniform(plain_ms, uniform_ms):
    return uniform_ms < plain_ms * (1 - UNIFORM_GAIN)


def choose_limit(times):
    valid = {k: v for k, v in times.items() if v is not None and math.isfinite(v) and v > 0}
    if 0 not in valid:
        return 0
    best = min(valid, key=valid.get)
    return best if valid[best] < valid[0] * (1 - KERNEL_GAIN) else 0


def acceptable(actual, reference, tolerance):
    from .hardware_optimization import relative_error
    error = relative_error(actual, reference)
    return error is not None and error <= tolerance


class CpuProbe:
    def __init__(self, channels, frames, batch, threads, weights, stack):
        self.weights = weights
        self.pool = stack.enter_context(ThreadPoolExecutor(threads))
        # A kernel retains its forward state, so each worker owns its own.
        self.local = threading.local()
        self.kernels = []
        self.lock = threading.Lock()
        self.channels, self.frames = channels, frames
        self.train_kernels = [gpu.CpugradKernel(channels, frames, .01) for _ in range(batch)]
        self.spectral = [gpu.CpugradSpectralState(frames) for _ in range(batch)]
        for state in self.spectral:
            stack.callback(state.close)
        stack.callback(self.close)

    def close(self):
        for kernel in self.train_kernels:
            kernel.close()
        for kernel in self.kernels:
            kernel.close()

    def kernel(self):
        if not hasattr(self.local, "kernel"):
            self.local.kernel = gpu.CpugradKernel(self.channels, self.frames, .01)
            with self.lock:
                self.kernels.append(self.local.kernel)
        return self.local.kernel

    def forward(self, x, y):
        return np.stack(list(self.pool.map(lambda row: self.kernel().forward(self.weights, row), x)))

    def step(self, x, y):
        # Each window retains its own forward state across the batch loss.
        pred = np.stack(list(self.pool.map(
            lambda i: self.train_kernels[i].forward(self.weights, x[i]), range(len(x)))))
        error = loss_gradient(pred, y, self.spectral, self.pool.map)
        def backward(i):
            return self.train_kernels[i].backward(error[i])
        return np.sum(list(self.pool.map(backward, range(len(x)))), axis=0)


def loss_gradient(pred, target, states, map_fn):
    return (2. / target.size) * (pred - target) + .0005 * spectral_gradient(
        pred, target, map_fn, states)


def gpu_step(engine, weights, x, y, states, map_fn):
    pred, _ = engine.forward(weights, x)
    error = loss_gradient(pred, y, states, map_fn)
    return engine.backward(error, summed=True)


def measure_limits(engine, step, channels):
    # Avoid candidates that produce the same output tile for this width.
    # The default may be 64 on some drivers. Testing an equivalent candidate
    # is harmless, and keeps the device-specific default authoritative.
    limits = [0] + [n for n in (128, 64, 32) if channels * channels > n]
    samples = {n: [] for n in limits}
    engine.profile(True)
    try:
        for _ in range(2):
            for n in limits:
                engine.tuning(False, n)
                step()
                us = engine.weight_grad_us()
                if math.isfinite(us) and us > 0:
                    samples[n].append(us)
                engine.profile(True)
    finally:
        engine.profile(False)
    times = {n: min(values) if values else None for n, values in samples.items()}
    return choose_limit(times), times


def tune_size(channels, data_batches, validation, threads, use_gpu, device=None,
              frames=FRAMES, batch=BATCH, seconds=SECONDS):
    from .hardware_optimization import _weights
    rng = np.random.default_rng(123)
    weights = _weights(channels, gpu.weight_count(channels), rng)
    row = dict(channels=channels, frames=frames, batch=batch, threads=threads,
               recommended="cpu", uniform=False, max_sums=0)
    with ExitStack() as stack:
        cpu = CpuProbe(channels, frames, batch, threads, weights, stack)
        x, y = data_batches[0]
        reference = cpu.step(x, y)
        if not np.isfinite(reference).all():
            raise RuntimeError("Non-finite CPU tuning reference")
        cpu_ms = timed_steps(cpu.step, data_batches, seconds)
        start = time.perf_counter()
        cpu.forward(validation, None)
        val_ms = (time.perf_counter() - start) * 1000
        row.update(cpu_step_ms=cpu_ms, cpu_validation_ms=val_ms,
                   cpu_epoch_s=epoch_seconds(cpu_ms, val_ms, threads, False, frames, batch))
        if not use_gpu:
            return [row]
        results = []
        for half in (False, True):
            entry = dict(row, half=half, device_index=device, gpu_status="unavailable")
            results.append(entry)
            try:
                engine = gpu._Engine(gpu._library(), channels, frames, batch, .01,
                                     "LeakyReLU", device, half=half)
                try:
                    entry["device"] = engine.device
                    engine.tuning(False, 0)
                    step = lambda: gpu_step(engine, weights, x, y, cpu.spectral, cpu.pool.map)
                    limit, limit_times = measure_limits(engine, step, channels)
                    entry["weight_grad_us"] = limit_times
                    tolerance = .005 if half else .0001
                    engine.tuning(False, limit)
                    if not acceptable(step(), reference, tolerance):
                        limit = 0
                        engine.tuning(False, 0)
                    if not acceptable(step(), reference, tolerance):
                        entry["gpu_status"] = "numerical_mismatch"
                        continue
                    # Check both modes against the same CPU gradient.
                    engine.tuning(True, limit)
                    if not acceptable(step(), reference, tolerance):
                        entry["gpu_status"] = "numerical_mismatch"
                        continue
                    timings = [[], []]
                    for _ in range(2):
                        for uniform in (False, True):
                            engine.tuning(uniform, limit)
                            timings[int(uniform)].append(timed_steps(
                                lambda a, b: gpu_step(engine, weights, a, b, cpu.spectral, cpu.pool.map),
                                data_batches, seconds / 2))
                    plain, uniform_ms = (min(t) for t in timings)
                    uniform = choose_uniform(plain, uniform_ms)
                    # Validation is performed on CPU with one thread reserved
                    # for the GPU training loop, as in nam-cpu-trainer.
                    if threads > 1:
                        with ThreadPoolExecutor(threads - 1) as pool:
                            start = time.perf_counter()
                            list(pool.map(lambda a: cpu.kernel().forward(weights, a), validation))
                            gpu_val_ms = (time.perf_counter() - start) * 1000
                    else:
                        gpu_val_ms = val_ms
                    gpu_ms = uniform_ms if uniform else plain
                    epoch = epoch_seconds(gpu_ms, gpu_val_ms, threads, True, frames, batch)
                    entry.update(gpu_status="measured", uniform=uniform, max_sums=limit,
                                 gpu_step_ms=gpu_ms, gpu_plain_ms=plain,
                                 gpu_uniform_ms=uniform_ms, gpu_validation_ms=gpu_val_ms,
                                 gpu_epoch_s=epoch,
                                 recommended="gpu" if epoch < row["cpu_epoch_s"] else "cpu")
                finally:
                    engine.close()
            except (RuntimeError, ValueError, OSError, MemoryError) as exc:
                entry["reason"] = str(exc)
        return results


def run(use_gpu, devices=None, *, allow_missing_gpu=False):
    devices = (devices or [None]) if use_gpu else [None]
    # Train and validation regions are disjoint, as in a NAM capture.
    count = TRAIN_WINDOWS + math.ceil(VALIDATION_FRAMES / FRAMES) + 1
    data = signal(count * FRAMES + gpu.RECEPTIVE_FIELD)
    train = batches(data, FRAMES, BATCH, TRAIN_WINDOWS)
    start = TRAIN_WINDOWS * FRAMES
    validation = np.stack([data[start+i*FRAMES:start+(i+1)*FRAMES+gpu.RECEPTIVE_FIELD]
                           for i in range(math.ceil(VALIDATION_FRAMES / FRAMES))])
    threads = min(BATCH, 32, max(1, available_cpu_workers()))
    rows = []
    for device in devices:
        for channels in (3, 8):
            cases = tune_size(channels, train, validation, threads, use_gpu, device)
            rows.extend(cases)
            for row in cases:
                print(f"cpugrad {channels}ch: CPU {row['cpu_step_ms']:.2f} ms/step"
                      + (f", GPU {row['gpu_step_ms']:.2f} ms/step, recommend {row['recommended']}"
                         if row.get("gpu_status") == "measured" else
                         f", GPU {row['gpu_status']}" if use_gpu else ""), flush=True)
    if use_gpu and not allow_missing_gpu and not any(r.get("gpu_status") == "measured" for r in rows):
        raise RuntimeError("No GPU configuration passed the cpugrad tuning checks: "
                           + str([r.get("reason", r.get("gpu_status")) for r in rows]))
    return rows
