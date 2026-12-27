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
        self.spectral = [gpu.CpugradSpectralState(frames) for _ in range(batch)] if frames > 1024 else []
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
    gradient = (2. / target.size) * (pred - target)
    if states:
        gradient += .0005 * spectral_gradient(pred, target, map_fn, states)
    return gradient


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


def benchmark_step_options(engine, weights, batches, tolerance, cpu_spectral_step, cpu_validation, validation):
    """Compare optional GPU paths using the same loss and input in each trial."""
    x, y = batches[0]
    coefficients = np.zeros((engine.batch, 8), np.float32)
    coefficients[:, 0], coefficients[:, 6] = 2. / y.size, 1.
    choices, timings = {}, {}

    def compare(name, baseline, candidate):
        try:
            reference = baseline()
            actual = candidate()
            if not acceptable(actual, reference, tolerance):
                timings[name] = {"status": "numerical_mismatch"}
                return
            results = [[], []]
            for order in ((0, 1), (1, 0), (0, 1)):
                for i in order:
                    call = (baseline, candidate)[i]
                    start = time.perf_counter()
                    call()
                    results[i].append((time.perf_counter() - start) * 1000)
            host_ms, opt_ms = (float(np.median(samples)) for samples in results)
            choices[name] = opt_ms < host_ms * .97
            timings[name] = {"status": "measured", "baseline_ms": host_ms, "candidate_ms": opt_ms}
        except (RuntimeError, ValueError, MemoryError) as error:
            timings[name] = {"status": "unavailable", "reason": str(error)}

    def streamed():
        return engine.step(weights, x, y, coefficients)

    if engine.lib.has("pnam_gpu_step_options"):
        coefficients[:, 4] = .00001
        coefficients[:, 5] = 10 * np.log10(np.mean(y * y, axis=1) + 1e-14)

        def stepped(level, reuse):
            engine.step_options(level=level, reuse=reuse)
            streamed()
            return streamed()

        compare("level", lambda: stepped(False, True), lambda: stepped(True, True))
        coefficients[:, 4:6] = 0
        compare("reuse", lambda: stepped(False, False), lambda: stepped(False, True))
        engine.step_options(level=False, reuse=choices.get("reuse", True))

    if engine.frames > 1024 and cpu_spectral_step is not None:
        coefficients[:, 3] = .0005
        compare("gpu_mrstft", cpu_spectral_step, streamed)
        coefficients[:, 3] = 0

    if all(engine.lib.has(symbol) for symbol in ("pnam_gpu_set_training_data", "pnam_gpu_step_resident")):
        block = np.concatenate((x.ravel(), y.ravel()))
        offsets = np.column_stack((np.arange(engine.batch) * x.shape[1],
                                   x.size + np.arange(engine.batch) * y.shape[1])).astype(np.uint32)
        try:
            engine.set_training_data(block)
            resident = lambda: engine.step_resident(weights, offsets, coefficients)
            compare("resident", streamed, resident)
            if (engine.frames > 1024 and all(engine.lib.has(symbol) for symbol in
                    ("pnam_gpu_set_training_data_cached", "pnam_gpu_use_target_spectra"))
                    and engine.set_training_data(block, np.ascontiguousarray(offsets[:, 1]))):
                coefficients[:, 3] = .0005

                def spectral(cached):
                    engine.use_target_spectra(cached)
                    return resident()

                compare("spectra_cache", lambda: spectral(False), lambda: spectral(True))
        except (RuntimeError, ValueError, MemoryError) as error:
            timings.setdefault("resident", {"status": "unavailable", "reason": str(error)})
    coefficients[:, 3:6] = 0.
    inputs = batches[:2]
    if len(inputs) == 2:
        def pack(values):
            return tuple(np.array(value, dtype=np.float32, order="C", copy=True) for value in values)

        def sequential():
            return np.concatenate([engine.step(weights, *pack(values), coefficients) for values in inputs])

        with ThreadPoolExecutor(1) as producer:
            def pipelined():
                first = producer.submit(pack, inputs[0]).result()
                next_batch = producer.submit(pack, inputs[1])
                a = engine.step(weights, *first, coefficients)
                b = engine.step(weights, *next_batch.result(), coefficients)
                return np.concatenate((a, b))

            compare("prefetch", sequential, pipelined)
    if all(engine.lib.has(symbol) for symbol in gpu._GPU_PREFETCH) and engine.enable_batch_uploads():
        # Submit the next upload before consuming the current slot, as in
        # the worker. Return both gradients so stale audio fails the guard.
        def double_buffered():
            pending = []
            try:
                for slot, (samples, targets) in enumerate(inputs):
                    if not engine.prefetch_batch(samples, targets, slot):
                        raise RuntimeError("cpugrad GPU transfer slot is unavailable")
                    pending.append(slot)
                result = []
                for slot, (samples, targets) in enumerate(inputs):
                    engine.select_prefetch(slot)
                    result.append(engine.step(weights, samples, targets, coefficients))
                return np.concatenate(result)
            finally:
                for slot in pending:
                    engine.release_prefetch(slot)

        compare("double_buffer", lambda: np.concatenate(
            [engine.step(weights, samples, targets, coefficients) for samples, targets in inputs]),
            double_buffered)
    if engine.frames <= 8192 and engine.batch >= 2 and engine.batch % 2 == 0:
        # batches() supplies consecutive views of the same capture. A joined
        # pair keeps the complete first window and the second window's tail.
        if np.array_equal(x[::2, engine.frames:], x[1::2, :-engine.frames]):
            try:
                joined = gpu._Engine(engine.lib, engine.channels, 2 * engine.frames,
                                     engine.batch // 2, .01, "LeakyReLU",
                                     engine.device_index, half=engine.half)
                try:
                    packed = np.concatenate((x[::2], x[1::2, -engine.frames:]), axis=1)
                    targets = y.reshape(engine.batch // 2, 2 * engine.frames)
                    co = np.ascontiguousarray(coefficients[::2])
                    compare("activation_reuse", streamed, lambda: joined.step(weights, packed, targets, co))
                finally:
                    joined.close()
            except (RuntimeError, ValueError, MemoryError) as error:
                timings["activation_reuse"] = {"status": "unavailable", "reason": str(error)}
    if engine.lib.has("pnam_gpu_adam_create"):
        from .fast_cpu_training import optimize
        gradient = streamed()
        state = np.zeros(2 * weights.size, np.float32)
        scales = np.ones(1, np.float32)
        rate = .001

        def cpu_adam():
            updated = weights.copy()
            moments = [(np.zeros_like(weights), np.zeros_like(weights))]
            optimize([updated], [gradient.copy()], moments, 1, [rate],
                     {"class": "AdamW", "weight_decay": 0.}, None)
            return updated

        try:
            engine.gpu_adam_create((weights.size,), scales)

            def device_adam(defer=False):
                engine.gpu_adam_set_state(state)
                updated = engine.gpu_adam_update(weights, gradient, scales, 1, rate, 1., 0., defer=defer)
                return engine.gpu_adam_finish(weights.size) if defer else updated

            compare("adam", cpu_adam, device_adam)
            if engine.lib.has("pnam_gpu_adam_start") and engine.lib.has("pnam_gpu_adam_finish"):
                compare("async_adam", device_adam, lambda: device_adam(True))
        except (RuntimeError, ValueError, MemoryError) as error:
            timings.setdefault("adam", {"status": "unavailable", "reason": str(error)})
    for film in (False, True):
        name = "film" if film else "hyper"
        if engine.lib.has("pnam_gpu_film_create" if film else "pnam_gpu_hyper_create"):
            from .fast_cpu_model import Conditioner, HyperBranch
            rng = np.random.default_rng(128)
            size = min(128, weights.size)
            base = weights[:size].copy()
            dx = rng.normal(0, .1, size).astype(np.float32)
            controls = rng.uniform(size=4).astype(np.float32)
            outputs = 2 if film else size
            shapes = [(16, 4), (16,), (outputs, 16), (outputs,)]
            network = rng.normal(0, .04, sum(math.prod(shape) for shape in shapes)).astype(np.float32)
            widths = [4, 16, outputs]
            net = Conditioner(network, shapes, .01)

            def pack(output, gradient_base, gradient_parameters):
                return np.concatenate([output, gradient_base, *[g.ravel() for g in gradient_parameters]])

            conditioner = None
            try:
                conditioner = gpu._Engine(engine.lib, engine.channels, 64, 1, .01, "LeakyReLU",
                                          engine.device_index, half=engine.half)
                if film:
                    indices = np.arange(size, dtype=np.int32)
                    conditioner.gpu_film_create(size, widths, .01, indices, np.zeros_like(indices),
                                                indices, np.ones_like(indices))

                    def cpu():
                        gamma, beta = net.forward(controls)
                        gradient = np.array([np.dot(dx, base), np.sum(dx)], np.float32)
                        return pack(base * (1 + gamma) + beta, dx * (1 + gamma), net.backward(gradient))
                else:
                    anchor = np.zeros(size, np.float32)
                    conditioner.gpu_hyper_create(size, widths, .01, anchor, [(0, 0, size, 0, 0, 0)])
                    branch = HyperBranch(base, Conditioner(np.concatenate((network, anchor)), shapes, .01),
                                         [dict(mode="full", export_offset=0, numel=size)])

                    def cpu():
                        output = branch.forward(controls)
                        gradient_base, *gradient_parameters = branch.backward(dx)
                        return pack(output, gradient_base, gradient_parameters)

                def device():
                    output = conditioner.gpu_conditioner_forward(base, network, controls)
                    gradient_base, gradient_parameters = conditioner.gpu_conditioner_backward(dx, size, network.size)
                    return pack(output, gradient_base, [gradient_parameters])

                compare(name, cpu, device)
            except (RuntimeError, ValueError, MemoryError) as error:
                timings[name] = {"status": "unavailable", "reason": str(error)}
            finally:
                if conditioner is not None:
                    conditioner.close()

    if cpu_validation is not None:
        def device_validation():
            result = []
            for start in range(0, len(validation), engine.batch):
                windows = validation[start:start + engine.batch]
                padded = np.zeros((engine.batch, validation.shape[1]), np.float32)
                padded[:len(windows)] = windows
                prediction, _ = engine.forward(weights, padded)
                result.append(prediction[:len(windows)])
            return np.concatenate(result)

        compare("cpu_validation", device_validation, cpu_validation)
    return choices, timings


def tune_size(channels, data_batches, validation, threads, use_gpu, device=None,
              frames=FRAMES, batch=BATCH, seconds=SECONDS):
    from .hardware_optimization import _weights, relative_error
    rng = np.random.default_rng(123)
    weights = _weights(channels, gpu.weight_count(channels), rng)
    validation_scale = max(1., math.ceil(VALIDATION_FRAMES / frames) / max(1, len(validation)))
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
        val_ms = (time.perf_counter() - start) * 1000 * validation_scale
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
                                     "LeakyReLU", device, half=half,
                                     prefetch=all(gpu._library().has(name) for name in gpu._GPU_PREFETCH))
                try:
                    entry["device"] = engine.device
                    engine.tuning(False, 0)
                    step = lambda: gpu_step(engine, weights, x, y, cpu.spectral, cpu.pool.map)
                    limit, limit_times = measure_limits(engine, step, channels)
                    entry["weight_grad_us"] = limit_times
                    tolerance = .005 if half else .0001
                    engine.tuning(False, limit)
                    plain_gradient = step()
                    if limit and not acceptable(plain_gradient, reference, tolerance):
                        limit = 0
                        engine.tuning(False, 0)
                        plain_gradient = step()
                    if not acceptable(plain_gradient, reference, tolerance):
                        entry.update(gpu_status="numerical_mismatch",
                                     gradient_error=relative_error(plain_gradient, reference))
                        continue
                    # Keep the validated plain configuration if uniform fails its own check.
                    engine.tuning(True, limit)
                    uniform_gradient = step()
                    uniform_ok = acceptable(uniform_gradient, reference, tolerance)
                    modes = (False, True) if uniform_ok else (False,)
                    timings = {mode: [] for mode in modes}
                    for _ in range(2):
                        for mode in modes:
                            engine.tuning(mode, limit)
                            timings[mode].append(timed_steps(
                                lambda a, b: gpu_step(engine, weights, a, b, cpu.spectral, cpu.pool.map),
                                data_batches, seconds / 2))
                    plain = min(timings[False])
                    uniform_ms = min(timings[True]) if uniform_ok else None
                    uniform = uniform_ms is not None and choose_uniform(plain, uniform_ms)
                    if not uniform_ok:
                        entry["uniform_gradient_error"] = relative_error(uniform_gradient, reference)
                    # Reserve one CPU thread for the GPU submission loop.
                    with ThreadPoolExecutor(max(1, threads - 1)) as pool:
                        def cpu_validation():
                            return np.stack(list(pool.map(lambda a: cpu.kernel().forward(weights, a), validation)))

                        start = time.perf_counter()
                        cpu_validation()
                        gpu_val_ms = (time.perf_counter() - start) * 1000 * validation_scale
                        gpu_ms = uniform_ms if uniform else plain
                        epoch = epoch_seconds(gpu_ms, gpu_val_ms, threads, True, frames, batch)
                        entry.update(gpu_status="measured", uniform=uniform, max_sums=limit,
                                     gpu_step_ms=gpu_ms, gpu_plain_ms=plain,
                                     gpu_uniform_ms=uniform_ms, gpu_validation_ms=gpu_val_ms,
                                     gpu_epoch_s=epoch,
                                     recommended="gpu" if epoch < row["cpu_epoch_s"] else "cpu")
                        engine.tuning(uniform, limit)
                        options, timings = benchmark_step_options(
                            engine, weights, data_batches, max(tolerance, .0003), step, cpu_validation, validation)
                        entry.update(step_options=options, option_benchmarks=timings)
                finally:
                    engine.close()
            except (RuntimeError, ValueError, OSError, MemoryError) as exc:
                entry["reason"] = str(exc)
        return results


def run(use_gpu, devices=None, *, allow_missing_gpu=False, frames=FRAMES, batch=BATCH):
    devices = (devices or [None]) if use_gpu else [None]
    if frames < 1 or batch < 1:
        raise ValueError("Benchmark NY and batch size must be positive")
    # Train and validation regions are disjoint, as in a NAM capture.
    train_windows = min(max(2, math.ceil(TRAIN_WINDOWS / batch)), 5) * batch
    # Very short windows would materialize hundreds of thousands of copies
    # of the receptive field. Time a bounded subset and scale its epoch cost.
    validation_windows = math.ceil(VALIDATION_FRAMES / max(1024, frames))
    data = signal((train_windows + validation_windows) * frames + gpu.RECEPTIVE_FIELD)
    train = batches(data, frames, batch, train_windows)
    start = train_windows * frames
    validation = np.stack([data[start+i*frames:start+(i+1)*frames+gpu.RECEPTIVE_FIELD]
                           for i in range(validation_windows)])
    threads = min(batch, 32, max(1, available_cpu_workers()))
    rows = []
    for device in devices:
        for channels in (3, 8):
            cases = tune_size(channels, train, validation, threads, use_gpu, device, frames=frames, batch=batch)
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
