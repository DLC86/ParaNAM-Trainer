"""Measure the actual A2 training and validation paths on cpugrad.

The procedure follows nam-cpu-trainer's tune strategy. GPU choices must
match CPU gradients before their timings can influence the recommendation.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from functools import lru_cache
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
    def __init__(self, channels, frames, batch, threads, weights, stack, scale=.01):
        self.weights = weights
        self.pool = stack.enter_context(ThreadPoolExecutor(threads))
        # A kernel retains its forward state, so each worker owns its own.
        self.local = threading.local()
        self.kernels = []
        self.lock = threading.Lock()
        self.channels, self.frames, self.scale = channels, frames, scale
        self.train_kernels = [gpu.CpugradKernel(channels, frames, scale) for _ in range(batch)]
        self.library = self.train_kernels[0].lib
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
            self.local.kernel = gpu.CpugradKernel(self.channels, self.frames, self.scale, library=self.library)
            with self.lock:
                self.kernels.append(self.local.kernel)
        return self.local.kernel

    def forward(self, x, y=None, *, weights=None):
        weights = self.weights if weights is None else weights
        return np.stack(list(self.pool.map(lambda row: self.kernel().forward(weights, row), x)))

    def step(self, x, y, *, weights=None, spectral=True):
        weights = self.weights if weights is None else weights
        # Each window retains its own forward state across the batch loss.
        pred = np.stack(list(self.pool.map(
            lambda i: self.train_kernels[i].forward(weights, x[i]), range(len(x)))))
        error = loss_gradient(pred, y, self.spectral if spectral else [], self.pool.map)
        def backward(i):
            return self.train_kernels[i].backward(error[i])
        return np.sum(list(self.pool.map(backward, range(len(x)))), axis=0)


@lru_cache(maxsize=2)
def _parametric_template(workload):
    from .fast_cpu_prepare import build_template

    config = dict(params=[dict(name=f"Control {i+1}", min=0, max=1, default=.5)
                          for i in range(4)], head_scale=.01)
    if workload == "film":
        config["conditioning"] = "neural"
    else:
        config["hypernet"] = dict(hidden_sizes=[16], mode="low_rank", rank=4)
    name = "FiLMA2" if workload == "film" else "HyperA2"
    return build_template({"net": {"name": name, "config": config}}, {}, 48000)


class ParametricProbe:
    """One acoustic width with the native training conditioner's full parameter layout."""

    def __init__(self, workload, channels):
        from .fast_cpu_training import Model
        from .hardware_optimization import _weights

        self.model = Model(_parametric_template(workload))
        rng = np.random.default_rng(123)
        for width, base in zip(self.model.channels, self.model.bases):
            base[:] = _weights(width, base.size, rng)
        # Fresh templates zero-initialize the last conditioner layer. Use a
        # trained-like state so the check also exercises hidden-layer gradients.
        for branch in self.model.branches:
            for parameter in branch.net.params[-2:]:
                parameter[:] = rng.normal(0, .003, parameter.shape)
        self.side = self.model.channels.index(channels)
        self.controls = np.array([-.65, -.2, .4, .8], np.float32)
        self.other_gradient = np.zeros_like(self.model.bases[1 - self.side])
        self.weights = self.model.forward(self.controls)[self.side]

    def for_batch(self, x):
        controls = self.controls.copy()
        controls[0] = np.clip(x[0, 0] * 5, -1, 1)
        return controls

    def step(self, operation, controls=None, *, pair=None):
        controls = self.controls if controls is None else controls
        if pair is None and not self.model.film:
            branch = self.model.branches[self.side]
            return branch.backward(operation(branch.forward(controls)))

        weights = (self.model.forward(controls) if pair is None else
                   pair.conditioner_forward(self.model, controls))
        gradients = [self.other_gradient, self.other_gradient]
        gradients[self.side] = operation(weights[self.side])
        if pair is not None:
            result = pair.conditioner_backward(self.model, gradients)
            if not self.model.film:
                offset = 0 if self.side == 0 else len(self.model.groups[0])
                return result[offset:offset+len(self.model.groups[self.side])]
            return result
        return self.model.backward(gradients)

    @property
    def params(self):
        return self.model.params if self.model.film else self.model.groups[self.side]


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


def _compare_parametric_option(name, baseline, candidate, tolerance, choices, timings, *, reset=None):
    from . import native_autotune
    from .hardware_optimization import compare_vulkan_step

    def measure(call):
        if reset is not None:
            reset(call)
        return native_autotune.measure(call)

    try:
        if reset is not None:
            reset(baseline)
        reference = baseline()
        result = compare_vulkan_step(baseline, candidate, measure, reference, tolerance)
        if result["status"] == "eligible":
            result = compare_vulkan_step(baseline, candidate, measure, reference, tolerance)
            if result["status"] != "eligible":
                result["status"] = "confirmation_rejected"
        measured = result["seconds"] or result["observed_seconds"]
        timings[name] = dict(status=result["status"], reason=result["reason"],
                             baseline_ms=1000 * measured["default"] if "default" in measured else None,
                             candidate_ms=1000 * measured["candidate"] if "candidate" in measured else None,
                             gradient_error=result["gradient_error"])
        if result["status"] in ("eligible", "below_margin", "numerical_mismatch", "confirmation_rejected"):
            choices[name] = result["status"] == "eligible"
    except (RuntimeError, ValueError, MemoryError, OSError) as exc:
        timings[name] = {"status": "unavailable", "reason": str(exc)}


def benchmark_step_options(engine, weights, batches, tolerance, cpu_spectral_step, cpu_validation, validation,
                           *, probe=None, ir_taps=32):
    """Compare optional GPU paths using the same loss and input in each trial."""
    x, y = batches[0]
    coefficients = np.zeros((engine.batch, 8), np.float32)
    coefficients[:, 0], coefficients[:, 6] = 2. / y.size, 1.
    choices, timings = {}, {}

    def compare(name, baseline, candidate):
        if probe is not None:
            _compare_parametric_option(name, baseline, candidate, tolerance, choices, timings)
            return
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

    def acoustic(operation, samples=x):
        if probe is None:
            return operation(weights)
        result = probe.step(operation, probe.for_batch(samples))
        return np.concatenate([gradient.ravel() for gradient in result])

    def streamed():
        return acoustic(lambda w: engine.step(w, x, y, coefficients))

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
            resident = lambda: acoustic(lambda w: engine.step_resident(w, offsets, coefficients))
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

    def stream(samples, targets):
        return acoustic(lambda w: engine.step(w, samples, targets, coefficients), samples)

    if len(inputs) == 2:
        def pack(values):
            return tuple(np.array(value, dtype=np.float32, order="C", copy=True) for value in values)

        def sequential():
            return np.concatenate([stream(*pack(values)) for values in inputs])

        with ThreadPoolExecutor(1) as producer:
            def pipelined():
                first = producer.submit(pack, inputs[0]).result()
                next_batch = producer.submit(pack, inputs[1])
                a = stream(*first)
                b = stream(*next_batch.result())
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
                    result.append(stream(samples, targets))
                return np.concatenate(result)
            finally:
                for slot in pending:
                    engine.release_prefetch(slot)

        compare("double_buffer", lambda: np.concatenate(
            [stream(samples, targets) for samples, targets in inputs]),
            double_buffered)
    if engine.frames <= 8192 and engine.batch >= 2 and engine.batch % 2 == 0:
        # batches() supplies consecutive views of the same capture. A joined
        # pair keeps the complete first window and the second window's tail.
        if np.array_equal(x[::2, engine.frames:], x[1::2, :-engine.frames]):
            try:
                joined = gpu._Engine(engine.lib, engine.channels, 2 * engine.frames,
                                     engine.batch // 2, .01 if probe is None else probe.model.scales[probe.side], "LeakyReLU",
                                     engine.device_index, half=engine.half)
                try:
                    packed = np.concatenate((x[::2], x[1::2, -engine.frames:]), axis=1)
                    targets = y.reshape(engine.batch // 2, 2 * engine.frames)
                    co = np.ascontiguousarray(coefficients[::2])
                    compare("activation_reuse", streamed, lambda: acoustic(lambda w: joined.step(w, packed, targets, co)))
                finally:
                    joined.close()
            except (RuntimeError, ValueError, MemoryError) as error:
                timings["activation_reuse"] = {"status": "unavailable", "reason": str(error)}
    if cpu_validation is not None:
        def device_validation():
            current = weights if probe is None else probe.model.forward(probe.controls)[probe.side]
            result = []
            for start in range(0, len(validation), engine.batch):
                windows = validation[start:start + engine.batch]
                padded = np.zeros((engine.batch, validation.shape[1]), np.float32)
                padded[:len(windows)] = windows
                prediction, _ = engine.forward(current, padded)
                result.append(prediction[:len(windows)])
            return np.concatenate(result)

        compare("cpu_validation", device_validation, cpu_validation)
    if probe is None and ir_taps and engine.lib.has("pnam_gpu_ir_mode"):
        taps = ir_taps
        samples = np.pad(x, ((0, 0), (taps - 1, 0)))
        ir_weights = np.concatenate((weights, np.linspace(.003, -.003, taps - 1, dtype=np.float32)))
        coefficients[:, 4] = .00001
        coefficients[:, 5] = 10 * np.log10(np.mean(y * y, axis=1) + 1e-14)
        try:
            ir = gpu._Engine(engine.lib, engine.channels, engine.frames, engine.batch, .01, "LeakyReLU",
                             engine.device_index, half=engine.half, ir_taps=taps)
            try:
                def run_ir(fir, level):
                    ir.ir_mode(fir)
                    if ir.lib.has("pnam_gpu_step_options"):
                        ir.step_options(level=level, reuse=False)
                    return ir.step(ir_weights, samples, y, coefficients)

                compare("gpu_ir", lambda: run_ir(False, False), lambda: run_ir(True, False))
                compare("gpu_ir_level", lambda: run_ir(True, False), lambda: run_ir(True, True))
            finally:
                ir.close()
        except (RuntimeError, ValueError, MemoryError, OSError) as exc:
            timings["gpu_ir"] = {"status": "unavailable", "reason": str(exc)}
    return choices, timings


def _tune_arithmetic(engine, weights, samples, step):
    from . import native_autotune
    from .hardware_optimization import GPU_ARITHMETIC_MODES, compare_vulkan_step

    modes = engine.arithmetic_modes()
    if modes == 1:
        return "conventional", {}
    current = 0

    def trial(mode):
        nonlocal current
        if mode != current:
            engine.arithmetic(mode)
            current = mode
        gradient = step()
        output, _ = engine.forward(weights, samples)
        return output, gradient

    baseline = lambda: trial(0)
    reference = baseline()
    timings = {}
    for name in ("packed16", "packed_acc32", "cooperative_matrix"):
        mode = GPU_ARITHMETIC_MODES[name]
        if not modes & (1 << mode):
            timings[name] = {"status": "unavailable"}
            continue
        timings[name] = compare_vulkan_step(baseline, lambda: trial(mode), native_autotune.measure,
                                            reference, .001)
    eligible = [name for name, result in timings.items() if result["status"] == "eligible"]
    eligible.sort(key=lambda name: timings[name]["seconds"]["candidate"] / timings[name]["seconds"]["default"])
    selected = "conventional"
    for name in eligible:
        mode = GPU_ARITHMETIC_MODES[name]
        confirmation = compare_vulkan_step(baseline, lambda: trial(mode), native_autotune.measure,
                                            reference, .001)
        timings[name]["confirmation"] = confirmation
        if confirmation["status"] == "eligible":
            selected = name
            break
    engine.arithmetic(GPU_ARITHMETIC_MODES[selected])
    return selected, timings


def _tune_cpu_isa(channels, frames, batch, threads, weights, data_batches, stack, scale):
    from .hardware_optimization import env, KERNEL_STEP_TOLERANCE

    def create(isa):
        with env({"PARANAM_CPUGRAD_CPU_ISA": isa, "PARANAM_CPUGRAD_CPU_AMX": "0"}):
            return CpuProbe(channels, frames, batch, threads, weights, stack, scale)

    baseline = create("baseline")
    candidates = {"baseline": baseline}
    baseline_path = gpu.cpu_library_path("baseline")
    for isa in ("avx512", "sve", "sve2"):
        if gpu.cpu_library_path(isa) != baseline_path:
            candidates[isa] = create(isa)
    if len(candidates) == 1:
        return baseline, "baseline", {}
    x, y = data_batches[0]
    reference = baseline.step(x, y)
    times = {}
    for isa, candidate in candidates.items():
        if acceptable(candidate.step(x, y), reference, KERNEL_STEP_TOLERANCE):
            times[isa] = timed_steps(candidate.step, data_batches, .15)
    winner = min(times, key=times.get) if times else "baseline"
    if winner != "baseline":
        confirmed = timed_steps(candidates[winner].step, data_batches, .15)
        default = timed_steps(baseline.step, data_batches, .15)
        if confirmed >= default * .99:
            winner = "baseline"
    return candidates[winner], winner, times


def _tune_cpu_amx(cpu, data_batches):
    from .hardware_optimization import env, KERNEL_STEP_TOLERANCE

    if not cpu.train_kernels[0].lib.has("paranam_amx_outer"):
        return False, {}
    import ctypes
    function = cpu.train_kernels[0].lib.symbols["paranam_amx_outer"]
    function.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_size_t, ctypes.c_int, ctypes.c_int]
    function.restype = ctypes.c_int
    values = np.zeros((256, 8), np.float32)
    result = np.zeros((8, 8), np.float32)
    with env({"PARANAM_CPUGRAD_CPU_AMX": "1"}):
        if not function(values.ctypes.data, values.ctypes.data, result.ctypes.data, 256, 8, 8):
            return False, {"status": "unavailable", "reason": "AMX CPU or OS permission unavailable"}
    x, y = data_batches[0]
    with env({"PARANAM_CPUGRAD_CPU_AMX": "0"}):
        reference = cpu.step(x, y)
        baseline = timed_steps(cpu.step, data_batches, .15)
    with env({"PARANAM_CPUGRAD_CPU_AMX": "1"}):
        candidate = cpu.step(x, y)
        if not acceptable(candidate, reference, KERNEL_STEP_TOLERANCE):
            return False, {"status": "numerical_mismatch"}
        measured = timed_steps(cpu.step, data_batches, .15)
    enabled = measured < baseline * .99
    if enabled:
        with env({"PARANAM_CPUGRAD_CPU_AMX": "0"}):
            baseline = timed_steps(cpu.step, data_batches, .15)
        with env({"PARANAM_CPUGRAD_CPU_AMX": "1"}):
            measured = timed_steps(cpu.step, data_batches, .15)
        enabled = measured < baseline * .99
    return enabled, {"status": "measured", "baseline_ms": baseline, "candidate_ms": measured}


def tune_size(channels, data_batches, validation, threads, use_gpu, device=None,
              frames=FRAMES, batch=BATCH, seconds=SECONDS, *, workload="static", half_modes=(False, True), ir_taps=32):
    from .hardware_optimization import _weights, relative_error, KERNEL_STEP_TOLERANCE, STEP_MARGIN
    rng = np.random.default_rng(123)
    probe = None if workload == "static" else ParametricProbe(workload, channels)
    weights = _weights(channels, gpu.weight_count(channels), rng) if probe is None else probe.weights
    validation_scale = max(1., math.ceil(VALIDATION_FRAMES / frames) / max(1, len(validation)))
    row = dict(workload=workload, channels=channels, frames=frames, batch=batch, threads=threads,
               recommended="cpu", uniform=False, max_sums=0)
    with ExitStack() as stack:
        scale = .01 if probe is None else probe.model.scales[probe.side]
        cpu, isa, isa_times = _tune_cpu_isa(
            channels, frames, batch, threads, weights, data_batches, stack, scale)
        row.update(cpu_isa=isa, cpu_isa_ms=isa_times)
        amx, amx_times = _tune_cpu_amx(cpu, data_batches)
        from .hardware_optimization import env
        stack.enter_context(env({"PARANAM_CPUGRAD_CPU_AMX": "1" if amx else "0"}))
        row.update(cpu_amx=amx, cpu_amx_benchmark=amx_times)
        x, y = data_batches[0]
        def cpu_step(samples, targets, *, spectral=True):
            if probe is None:
                return cpu.step(samples, targets)
            return probe.step(lambda w: cpu.step(samples, targets, weights=w, spectral=spectral),
                              probe.for_batch(samples))

        # In a parametric case the CPU/GPU storage check isolates the
        # acoustic kernels and conditioner. MRSTFT is checked independently
        # against a reference with identical GPU predictions.
        reference = cpu_step(x, y, spectral=probe is None)
        if not acceptable(reference, reference, 0):
            raise RuntimeError("Non-finite CPU tuning reference")
        cpu_ms = timed_steps(cpu_step, data_batches, seconds)
        start = time.perf_counter()
        cpu.forward(validation, None)
        val_ms = (time.perf_counter() - start) * 1000 * validation_scale
        row.update(cpu_step_ms=cpu_ms, cpu_validation_ms=val_ms,
                   cpu_epoch_s=epoch_seconds(cpu_ms, val_ms, threads, False, frames, batch))
        if not use_gpu:
            return [row]
        results = []
        for half in half_modes:
            entry = dict(row, half=half, device_index=device, gpu_status="unavailable")
            results.append(entry)
            try:
                library = gpu._library()
                engine = gpu._Engine(library, channels, frames, batch, scale, "LeakyReLU",
                                     device, half=half, prefetch=all(library.has(name) for name in gpu._GPU_PREFETCH))
                try:
                    entry["device"] = engine.device
                    engine.tuning(False, 0)

                    def gpu_batch(samples, targets, *, spectral=True):
                        def acoustic(w):
                            states = cpu.spectral if spectral else []
                            return gpu_step(engine, w, samples, targets, states, cpu.pool.map)
                        if probe is None:
                            return acoustic(weights)
                        return probe.step(acoustic, probe.for_batch(samples))

                    def step():
                        return gpu_batch(x, y)

                    def storage_step():
                        return gpu_batch(x, y, spectral=probe is None)

                    if probe is not None:
                        warmup = time.monotonic() + 3.
                        while time.monotonic() < warmup:
                            step()
                    limit, limit_times = measure_limits(engine, step, channels)
                    entry["weight_grad_us"] = limit_times
                    tolerance = .005 if half else .0001
                    if probe is not None and limit:
                        engine.tuning(False, 0)
                        default_gradient = step()
                        engine.tuning(False, limit)
                        if not acceptable(step(), default_gradient, KERNEL_STEP_TOLERANCE):
                            limit = 0
                    engine.tuning(False, limit)
                    plain_gradient = storage_step()
                    if limit and not acceptable(plain_gradient, reference, tolerance):
                        limit = 0
                        engine.tuning(False, 0)
                        plain_gradient = storage_step()
                    if not acceptable(plain_gradient, reference, tolerance):
                        entry.update(gpu_status="numerical_mismatch",
                                     gradient_error=relative_error(plain_gradient, reference))
                        continue
                    if probe is not None:
                        current = probe.model.forward(probe.for_batch(x))[probe.side]
                        plain_output, _ = engine.forward(current, x)
                        cpu_output = cpu.forward(x, weights=current)
                        plain_full = step()
                        if not acceptable(plain_output, cpu_output, tolerance):
                            entry.update(gpu_status="numerical_mismatch",
                                         output_error=relative_error(plain_output, cpu_output))
                            continue
                    # Keep the validated plain configuration if uniform fails its own check.
                    engine.tuning(True, limit)
                    uniform_gradient = storage_step()
                    uniform_ok = acceptable(uniform_gradient, reference, tolerance)
                    if probe is not None and uniform_ok:
                        tuned_output, _ = engine.forward(current, x)
                        uniform_ok = (acceptable(tuned_output, plain_output, KERNEL_STEP_TOLERANCE)
                                      and acceptable(step(), plain_full, KERNEL_STEP_TOLERANCE))
                    modes = (False, True) if uniform_ok else (False,)
                    timings = {mode: [] for mode in modes}
                    for _ in range(2):
                        for mode in modes:
                            engine.tuning(mode, limit)
                            timings[mode].append(timed_steps(
                                gpu_batch, data_batches, seconds / 2))
                    plain = min(timings[False])
                    uniform_ms = min(timings[True]) if uniform_ok else None
                    uniform = (uniform_ms is not None and
                               (choose_uniform(plain, uniform_ms) if probe is None else
                                uniform_ms < plain * (1 - STEP_MARGIN)))
                    if not uniform_ok:
                        entry["uniform_gradient_error"] = relative_error(uniform_gradient, reference)
                    if probe is not None and uniform:
                        from . import native_autotune
                        from .hardware_optimization import compare_vulkan_step

                        active_mode = None

                        def uniform_step(mode):
                            nonlocal active_mode
                            if active_mode != mode:
                                engine.tuning(mode, limit)
                                active_mode = mode
                            return step()

                        default = lambda: uniform_step(False)
                        candidate = lambda: uniform_step(True)
                        comparison = compare_vulkan_step(default, candidate, native_autotune.measure,
                                                         plain_full, KERNEL_STEP_TOLERANCE)
                        if comparison["status"] == "eligible":
                            comparison = compare_vulkan_step(default, candidate, native_autotune.measure,
                                                             plain_full, KERNEL_STEP_TOLERANCE)
                        uniform = comparison["status"] == "eligible"
                        entry["uniform_confirmation"] = comparison
                    # Reserve one CPU thread for the GPU submission loop.
                    with ThreadPoolExecutor(max(1, threads - 1)) as pool:
                        def cpu_validation():
                            current = weights if probe is None else probe.model.forward(probe.controls)[probe.side]
                            return np.stack(list(pool.map(lambda a: cpu.kernel().forward(current, a), validation)))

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
                        conditioned = weights if probe is None else probe.model.forward(probe.for_batch(x))[probe.side]
                        arithmetic, arithmetic_timings = _tune_arithmetic(engine, conditioned, x, step)
                        entry.update(arithmetic=arithmetic, arithmetic_benchmarks=arithmetic_timings)

                        def spectral_reference():
                            result = step() if probe is None else probe.step(
                                lambda w: gpu_step(engine, w, x, y, cpu.spectral, cpu.pool.map), probe.for_batch(x))
                            return result if probe is None else np.concatenate([g.ravel() for g in result])

                        options, timings = benchmark_step_options(
                            engine, weights, data_batches,
                            max(tolerance, .0003) if probe is None else KERNEL_STEP_TOLERANCE,
                            spectral_reference, cpu_validation, validation, probe=probe, ir_taps=ir_taps)
                        entry.update(step_options=options, option_benchmarks=timings)
                        if "gpu_ir" in timings:
                            entry["ir_taps"] = ir_taps
                finally:
                    engine.close()
            except (RuntimeError, ValueError, OSError, MemoryError) as exc:
                entry["reason"] = str(exc)
        return results


def _geometry_inputs(frames, batch):
    # Train and validation regions are disjoint, as in a NAM capture.
    train_windows = min(max(2, math.ceil(TRAIN_WINDOWS / batch)), 5) * batch
    validation_windows = math.ceil(VALIDATION_FRAMES / max(1024, frames))
    data = signal((train_windows + validation_windows) * frames + gpu.RECEPTIVE_FIELD)
    train = batches(data, frames, batch, train_windows)
    start = train_windows * frames
    validation = np.stack([data[start+i*frames:start+(i+1)*frames+gpu.RECEPTIVE_FIELD]
                           for i in range(validation_windows)])
    return train, validation


def _parametric_passes(workload, channels, half, device):
    """The isolated conditioner and optimizer phase runs after the acoustic cases."""
    from .fast_cpu_training import optimize
    from .hardware_optimization import KERNEL_STEP_TOLERANCE

    probe = ParametricProbe(workload, channels)
    model = probe.model
    choices, timings = {}, {}

    def compare(name, baseline, candidate, *, reset=None):
        _compare_parametric_option(name, baseline, candidate, KERNEL_STEP_TOLERANCE, choices, timings, reset=reset)

    def unavailable(name, reason):
        timings[name] = {"status": "unavailable", "reason": str(reason)}

    # Match the trained layout, including hidden-layer and base gradients.
    acoustic_gradient = np.random.default_rng(128).normal(0, .1, probe.weights.size).astype(np.float32)
    try:
        pair = gpu.GpugradPair(64, 1, model.scales, (probe.side,),
                               None if device is None else [device], channels=model.channels,
                               half=half, workload=workload, use_profile=False)
    except (RuntimeError, ValueError, MemoryError, OSError) as exc:
        for name in (workload, "adam", "async_adam"):
            unavailable(name, exc)
        return choices, timings
    try:
        def conditioner(gpu_pair=None):
            def operation(weights):
                prediction[:] = weights
                return acoustic_gradient

            prediction = np.empty_like(acoustic_gradient)
            gradients = probe.step(operation, pair=gpu_pair)
            return (prediction, *gradients)

        if pair.configure_conditioner(model):
            compare(workload, conditioner, lambda: conditioner(pair))
        else:
            unavailable(workload, "GPU conditioner unsupported")

        params = probe.params
        gradients = probe.step(lambda _: acoustic_gradient)
        rates = [.001] + [.0003] * (len(params) - 1)
        optimizer = {"class": "AdamW", "weight_decay": 0.}
        initial_moments = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
        updated = []
        moments = []
        optimizer_step = 0

        def reset(call):
            nonlocal updated, moments, optimizer_step
            updated = [p.copy() for p in params]
            moments = [(m.copy(), v.copy()) for m, v in initial_moments]
            optimizer_step = 0
            if call is not cpu_adam:
                pair.set_gpu_adam_state(initial_moments)

        def cpu_adam():
            nonlocal optimizer_step
            optimizer_step += 1
            optimize(updated, gradients, moments, optimizer_step, rates, optimizer, None)
            return tuple(p.copy() for p in updated)

        if not pair.capabilities["gpu_adam"]:
            unavailable("adam", "GPU Adam unsupported")
            unavailable("async_adam", "GPU Adam unsupported")
        else:
            try:
                pair.configure_gpu_adam(params, initial_moments)

                def device_adam(defer=False):
                    nonlocal optimizer_step
                    optimizer_step += 1
                    pair.update_gpu_adam(updated, gradients, moments, rates, optimizer_step,
                                         None, optimizer, defer=defer)
                    if defer:
                        pair.finish_gpu_adam(updated)
                    return tuple(p.copy() for p in updated)

                compare("adam", cpu_adam, device_adam, reset=reset)
                if pair.capabilities["gpu_adam_async"]:
                    compare("async_adam", device_adam, lambda: device_adam(True), reset=reset)
                else:
                    unavailable("async_adam", "Asynchronous GPU Adam unsupported")
            except (RuntimeError, ValueError, MemoryError, OSError) as exc:
                unavailable("adam", exc)
                unavailable("async_adam", exc)
    finally:
        pair.close()
    return choices, timings


def _benchmark_parametric_passes(rows):
    results = {}
    for row in rows:
        if row["workload"] == "static" or row.get("gpu_status") != "measured":
            continue
        key = tuple(row[name] for name in ("workload", "channels", "half", "device_index"))
        if key not in results:
            results[key] = _parametric_passes(*key)
        choices, timings = results[key]
        row.setdefault("step_options", {}).update(choices)
        row.setdefault("option_benchmarks", {}).update(timings)


def _benchmark_resident_parametric(rows):
    from copy import deepcopy
    from statistics import median
    from .fast_cpu_training import optimize
    from .hardware_optimization import compare_vulkan_step, GPU_ARITHMETIC_MODES

    completed = {}
    for row in rows:
        if row["workload"] == "static" or row.get("gpu_status") != "measured":
            continue
        key = tuple(row[name] for name in ("workload", "frames", "batch", "half", "device_index"))
        if key in completed:
            selected, report = completed[key]
        else:
            workload, frames, batch, half, device = key
            selected, report = False, {"status": "unavailable"}
            reference_pair = actual_pair = None
            try:
                probe = ParametricProbe(workload, 8)
                source = probe.model
                model = deepcopy(source)
                x, y = _geometry_inputs(frames, batch)[0][0]
                coefficients = np.zeros((batch, 8), np.float32)
                coefficients[:, 0], coefficients[:, 3], coefficients[:, 6] = 2 / y.size, .0005 if frames > 1024 else 0., 1.
                devices = None if device is None else [device]
                reference_pair = gpu.GpugradPair(frames, batch, model.scales, devices=devices,
                                                 half=half, spectral=frames > 1024, use_profile=False)
                def apply_acoustic_tuning(pair):
                    for side in pair.active_sides:
                        tuning = next((r for r in rows if r.get("workload") == workload
                                       and r.get("frames") == frames and r.get("batch") == batch
                                       and r.get("half") == half and r.get("device_index") == device
                                       and r.get("channels") == model.channels[side]
                                       and r.get("gpu_status") == "measured"), {})
                        engine = pair.engines[side]
                        engine.tuning(tuning.get("uniform", False), tuning.get("max_sums", 0))
                        mode = GPU_ARITHMETIC_MODES.get(tuning.get("arithmetic", "conventional"), 0)
                        if mode and engine.arithmetic_modes() & (1 << mode):
                            engine.arithmetic(mode)
                apply_acoustic_tuning(reference_pair)
                moments = [(np.zeros_like(p), np.zeros_like(p)) for p in model.params]
                rates = [rate for group in model.groups for rate in [.001] + [.0003] * (len(group) - 1)]
                optimizer = {"class": "AdamW", "weight_decay": 0.}
                matching = [r for r in rows if all(r.get(name) == value for name, value in
                            zip(("workload", "frames", "batch", "half", "device_index"), key))
                            and r.get("gpu_status") == "measured"]
                def selected_option(name):
                    return bool(matching) and all((r.get("step_options") or {}).get(name) is True for r in matching)
                device_conditioner = selected_option(workload) and reference_pair.configure_conditioner(model)
                device_adam = selected_option("adam") and reference_pair.capabilities["gpu_adam"]
                if device_adam:
                    reference_pair.configure_gpu_adam(model.params, moments)
                resident = None
                step = 0

                def reset(call):
                    nonlocal actual_pair, resident, step
                    step = 0
                    for parameter, initial in zip(model.params, source.params):
                        parameter[:] = initial
                    for first, second in moments:
                        first.fill(0)
                        second.fill(0)
                    if call is baseline and device_adam:
                        reference_pair.set_gpu_adam_state(moments)
                    if actual_pair is not None:
                        actual_pair.close()
                        actual_pair = None
                    if call is candidate:
                        actual_pair = gpu.GpugradPair(frames, batch, model.scales, devices=devices,
                                                      half=half, spectral=frames > 1024, use_profile=False)
                        apply_acoustic_tuning(actual_pair)
                        resident = gpu.ResidentParametric(actual_pair, model, moments)

                def output():
                    return np.concatenate([p.ravel() for p in model.params] +
                                          [value.ravel() for pair in moments for value in pair])

                def baseline(download=True):
                    nonlocal step
                    step += 1
                    weights = (reference_pair.conditioner_forward(model, probe.controls) if device_conditioner
                               else model.forward(probe.controls))
                    acoustic = reference_pair.step_single(weights, x, y, coefficients)
                    gradients = (reference_pair.conditioner_backward(model, acoustic) if device_conditioner
                                 else model.backward(acoustic))
                    if device_adam:
                        reference_pair.update_gpu_adam(model.params, gradients, moments, rates, step, None, optimizer)
                        if download:
                            reference_pair.get_gpu_adam_state(moments)
                    else:
                        optimize(model.params, gradients, moments, step, rates, optimizer, None)
                    return output() if download else None

                def candidate(download=True):
                    nonlocal step
                    step += 1
                    resident.step(probe.controls, x, y, coefficients, step, .001, .0003, 0.)
                    if download:
                        resident.sync()
                        return output()
                    return None

                def measure(call):
                    reset(call)
                    reference = call()
                    call(False)
                    seconds = float("nan")
                    for _ in range(2):
                        elapsed = []
                        for _ in range(7):
                            started = time.perf_counter()
                            for _ in range(3):
                                call(False)
                            elapsed.append((time.perf_counter() - started) / 3)
                        if min(elapsed) > 0 and max(elapsed) <= min(elapsed) * 1.2:
                            seconds = median(elapsed)
                            break
                    return reference, seconds

                reset(baseline)
                reference = baseline()
                result = compare_vulkan_step(baseline, candidate, measure, reference, .001)
                if result["status"] == "eligible":
                    result = compare_vulkan_step(baseline, candidate, measure, reference, .001)
                    selected = result["status"] == "eligible"
                report = dict(status=result["status"], reason=result["reason"], gradient_error=result["gradient_error"])
                times = result["seconds"] or result["observed_seconds"]
                if times:
                    report.update(baseline_ms=1000 * times["default"] if "default" in times else None,
                                  candidate_ms=1000 * times["candidate"] if "candidate" in times else None)
            except (RuntimeError, ValueError, MemoryError, OSError) as exc:
                report = {"status": "unavailable", "reason": str(exc)}
            finally:
                if actual_pair is not None:
                    actual_pair.close()
                if reference_pair is not None:
                    reference_pair.close()
            completed[key] = selected, report
        row.setdefault("step_options", {})["parametric_resident"] = selected
        row.setdefault("option_benchmarks", {})["parametric_resident"] = report


def _benchmark_partition(rows, devices):
    from . import native_autotune
    from .hardware_optimization import compare_vulkan_step, KERNEL_STEP_TOLERANCE

    if len(devices) < 2:
        return
    groups = {}
    for row in rows:
        key = tuple(row[k] for k in ("workload", "channels", "frames", "batch", "half"))
        if row.get("gpu_status") == "measured":
            groups.setdefault(key, {})[row["device_index"]] = row
    for (workload, channels, frames, batch, half), matches in groups.items():
        selected = devices[:batch]
        if len(selected) < 2 or any(device not in matches for device in selected):
            continue
        scores = [batch / matches[device]["gpu_step_ms"] for device in selected]
        equal = gpu.device_shares(batch, len(selected))
        balanced = gpu.device_shares(batch, len(selected), scores)
        choice = False
        report = {"status": "below_margin", "reason": "Equal partition is already optimal"}
        if equal != balanced:
            try:
                from .hardware_optimization import _weights
                probe = None if workload == "static" else ParametricProbe(workload, channels)
                side = 0 if channels == 3 else 1
                scales = (.01, .01) if probe is None else probe.model.scales
                x, y = _geometry_inputs(frames, batch)[0][0]
                weights = _weights(channels, gpu.weight_count(channels), np.random.default_rng(123))
                with ExitStack() as stack:
                    def create(sizes):
                        pair = gpu.GpugradPair(frames, batch, scales, (side,), selected,
                                               half=half, partition_sizes=sizes,
                                               workload=workload, use_profile=False)
                        stack.callback(pair.close)
                        return pair

                    def step(pair):
                        def acoustic(w):
                            blocks = [None, None]
                            blocks[side] = w
                            result = pair.mse_step(blocks, x, y, 1.)
                            if result is None:
                                raise RuntimeError("Multi-GPU acoustic step unavailable")
                            return result[side]
                        return acoustic(weights) if probe is None else probe.step(acoustic, probe.for_batch(x))

                    baseline, candidate = create(equal), create(balanced)
                    call_base, call_candidate = lambda: step(baseline), lambda: step(candidate)
                    reference = call_base()
                    result = compare_vulkan_step(call_base, call_candidate, native_autotune.measure,
                                                 reference, KERNEL_STEP_TOLERANCE)
                    if result["status"] == "eligible":
                        result = compare_vulkan_step(call_base, call_candidate, native_autotune.measure,
                                                     reference, KERNEL_STEP_TOLERANCE)
                        choice = result["status"] == "eligible"
                    report = dict(status=result["status"], reason=result["reason"])
                    if result["seconds"]:
                        report.update(baseline_ms=1000 * result["seconds"]["default"],
                                      candidate_ms=1000 * result["seconds"]["candidate"])
            except (RuntimeError, ValueError, MemoryError, OSError) as exc:
                report = {"status": "unavailable", "reason": str(exc)}
        for row in matches.values():
            row.setdefault("step_options", {})["balance"] = choice
            row.setdefault("option_benchmarks", {})["balance"] = report


def run(use_gpu, devices=None, *, allow_missing_gpu=False, frames=FRAMES, batch=BATCH, ir_taps=32):
    from .hardware_optimization import env

    with env({"PARANAM_CPUGRAD_GPU_ARITHMETIC": "auto", "PARANAM_CPUGRAD_TUNING": "0",
              "PARANAM_CPUGRAD_REUSE_COMMANDS": None, "PARANAM_CPUGRAD_GPU_LEVEL": None}):
        return _run(use_gpu, devices, allow_missing_gpu=allow_missing_gpu,
                    frames=frames, batch=batch, ir_taps=ir_taps)


def _run(use_gpu, devices=None, *, allow_missing_gpu=False, frames=FRAMES, batch=BATCH, ir_taps=32):
    from .hardware_optimization import CPUGRAD_WORKLOAD_LABELS, VULKAN_CASES

    devices = list(dict.fromkeys(devices or [None])) if use_gpu else [None]
    if frames < 1 or batch < 1:
        raise ValueError("Benchmark NY and batch size must be positive")
    requested = tuple((width, frames, batch, half) for half in (False, True) for width in (8, 3))
    # The legacy schedule starts with both widths at 8192/16 in FP32, then
    # FP16, and checks its deadline between complete shapes.
    legacy = tuple((c, n, b, bool(half)) for c, n, b, half in VULKAN_CASES if c in (3, 8))
    parametric = tuple(dict.fromkeys((*legacy, *requested)))
    rows = []
    geometry = None
    clock = time.monotonic
    static = ((3, frames, batch, False), (8, frames, batch, False))
    for workloads, cases in ((("static",), static), (("hyper", "film"), parametric)):
        deadline = clock() + 180
        seen_cpu = set()
        for channels, ny, size, half in cases:
            key = (channels, ny, size)
            if not use_gpu and key in seen_cpu:
                continue
            seen_cpu.add(key)
            required = (channels, ny, size, half) in (*legacy[:4], *requested)
            if not required and clock() >= deadline:
                continue
            if geometry != (ny, size):
                try:
                    train, validation = _geometry_inputs(ny, size)
                except (RuntimeError, ValueError, MemoryError) as error:
                    print(f"Skipped benchmark shape {ny}/{size}: {error}", flush=True)
                    continue
                geometry = (ny, size)
            threads = min(size, 32, max(1, available_cpu_workers()))
            for device in devices:
                for workload in workloads:
                    label = CPUGRAD_WORKLOAD_LABELS[workload]
                    try:
                        cases_for_device = tune_size(channels, train, validation, threads, use_gpu, device,
                                                     frames=ny, batch=size, workload=workload,
                                                     half_modes=(False, True) if workload == "static" else (half,),
                                                     **({"ir_taps": ir_taps} if ir_taps != 32 else {}))
                    except (RuntimeError, ValueError, OSError, MemoryError) as error:
                        print(f"Skipped {label} {channels}ch {ny}/{size}: {error}", flush=True)
                        continue
                    rows.extend(cases_for_device)
                    for row in cases_for_device:
                        print(f"{label} {channels}ch {ny}/{size}: CPU {row['cpu_step_ms']:.2f} ms/step"
                              + (f", GPU {row['gpu_step_ms']:.2f} ms/step, recommend {row['recommended']}"
                                 if row.get("gpu_status") == "measured" else
                                 f", GPU {row['gpu_status']}" if use_gpu else ""), flush=True)
    if use_gpu:
        _benchmark_parametric_passes(rows)
        _benchmark_resident_parametric(rows)
        _benchmark_partition(rows, devices)
        if not allow_missing_gpu and not any(r.get("gpu_status") == "measured" for r in rows):
            raise RuntimeError("No GPU configuration passed the cpugrad tuning checks: "
                               + str([r.get("reason", r.get("gpu_status")) for r in rows]))
    return rows
