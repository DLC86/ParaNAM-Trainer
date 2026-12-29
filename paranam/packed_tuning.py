"""Packed Full+Lite hardware calibration using the production batch paths.

One record per workload/precision/device.  Only the factory training presets
are timed; a profile never changes the user's model, optimizer or loss.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from functools import lru_cache
from statistics import median
from types import SimpleNamespace
import ctypes
import math
import os
import time

import numpy as np

from . import gpugrad_model as gpu
from . import cpugrad_tuning as legacy
from . import hardware_optimization as opt
from .fast_cpu_training import (
    Audio, Model, available_cpu_workers, optimize, parametric_gradients,
    prepare_training_batch,
)
from .fast_cpu_loss import file_energies, waveform_coefficients

WORKLOADS = ("static", "hyper", "film")
ERRORS = (RuntimeError, ValueError, MemoryError, OSError)
MARGIN = .05


def defaults(workload):
    """Reference training workloads, independent of the current project's options."""
    from .workspace import Workspace, new_project_training_defaults
    from .recipes import training_preset
    kind = "static" if workload == "static" else "parametric"
    if kind == "static":
        _, options = new_project_training_defaults(kind)
        options.update(ny=8192, optimizer="Adam", weight_decay=0.,
                       learning_rate=.004, lr_decay=.993, gradient_clipping=False,
                       check_nonfinite_gradients=False, mrstft_weight=.0005,
                       mrstft_spectral_convergence=False)
    else:
        options = training_preset("HyperA2")
        options.update(ny=8192, weight_decay=4e-5, rms_loss_normalization=False,
                       check_nonfinite_gradients=True, waveform_loss_scale=1.)
        if workload == "film":
            # Bolt implements HyperA2, not FiLM. Keep the native architecture
            # while using the same representative training geometry and loss.
            film = training_preset("FiLMA2 Neural")
            options["hypernetwork_recipe"] = film["hypernetwork_recipe"]
            options["hypernetwork_rank"] = film["hypernetwork_rank"]
    fake = SimpleNamespace(preferences={"capture_type": kind, "advanced_" + kind: options},
                           project=SimpleNamespace(train_window=SimpleNamespace(ny=options["ny"])))
    return 16, Workspace.training_options(fake, kind)


def template(workload, options, controls=4):
    from .fast_cpu_prepare import build_template
    if workload == "static":
        from nam.train.core import _get_packed_model_config
        return build_template(_get_packed_model_config(), {}, 48000)
    params = ([dict(name=name, min=0, max=10, default=5) for name in ("Drive", "Tone", "Level")]
              if controls == 3 else [dict(name=f"Control {i+1}", min=0, max=1, default=.5)
                                    for i in range(controls)])
    config = dict(params=params, head_scale=.01)
    if workload == "film":
        from .recipes import FILM_PRESETS
        config["conditioning"] = FILM_PRESETS[options["hypernetwork_recipe"]]
    else:
        config["hypernet"] = dict(
            hidden_sizes=[options["hypernetwork_hidden_size"]] * options["hypernetwork_hidden_layers"],
            mode=options["hypernetwork_mode"], rank=options["hypernetwork_rank"],
            selector={} if options["condition_dilated_convolutions"] else {"exclude_suffixes": ["_conv.weight"]},
        )
    return build_template({"net": {"name": "FiLMA2" if workload == "film" else "HyperA2",
                                   "config": config}}, {}, 48000)


class Workload:
    def __init__(self, name):
        self.name = name
        self.batch, self.options = defaults(name)
        self.frames = self.options["ny"]
        self.template = template(name, self.options)
        self.initial = Model(self.template)
        rng = np.random.default_rng(202612)
        # Disjoint train/validation audio with level variation and different
        # controls, but the same ordered mini-batches for every candidate.
        self.train, self.batches, self.validation = [], [], []
        length = self.frames * self.batch * 3 + self.initial.context
        x = legacy.signal(length)
        val = legacy.signal(48000 * 9 + self.initial.context + self.frames)
        for i in range(1 if name == "static" else 3):
            p = rng.uniform(-1, 1, 4).astype(np.float32)
            y = np.tanh(x * (1.1 + .2 * i)).astype(np.float32)
            if name == "static":
                y *= np.float32(10**(-18/20) / np.sqrt(np.mean(y*y)))
            self.train.append((x, y, p))
            windows = [(i, j * self.frames) for j in range(3*self.batch)]
            rng.shuffle(windows)
            self.batches.extend(windows[j:j+self.batch] for j in range(0, len(windows), self.batch))
            self.validation.extend((val[j:j+self.frames+self.initial.context],
                                    np.tanh(val[j+self.initial.context:j+self.initial.context+self.frames] * (1.1+.2*i)),
                                    p) for j in range(0, 48000*9, self.frames)
                                   if j+self.frames <= 48000*9)
        rng.shuffle(self.batches)
        self.validation_sample = [self.validation[i] for i in np.linspace(
            0, len(self.validation)-1, min(self.batch, len(self.validation)), dtype=int)]
        self.spectral = self.options["mrstft_weight"] if self.options["fit_mrstft"] else 0.
        self.waveform = "mse" if name == "static" else self.options["waveform_loss"]
        self.learning = dict(self.options, waveform_loss=self.waveform)
        self.energies = (file_energies([y for _, y, _ in self.train], set(),
                         self.learning["dual_pre_emphasis"], self.learning["dual_floor_db"])
                         if self.waveform.startswith("dual_file_esr") else [None]*len(self.train))
        self.scales = [1.]*len(self.train)
        self.spectral_scales = [1.]*len(self.train)
        if name != "static":
            from .fast_cpu_training import capture_loss_scales
            for i, (_, y, _) in enumerate(self.train):
                self.scales[i], self.spectral_scales[i] = capture_loss_scales(y, self.learning, False, None)
        self.reduction = .5 if self.options.get("branch_loss_reduction") == "mean" and name != "static" else 1.
        self.optimizer = {"class": self.options["optimizer"], "weight_decay": self.options["weight_decay"]}
        self.clip = self.options["gradient_clip_val"] if self.options["gradient_clipping"] else None


class Trial:
    def __init__(self, work, cfg, stack, device=None, half=None):
        self.w, self.cfg = work, cfg
        self.model = model = Model(work.template)
        self.audio = audio = Audio(model, work.frames)
        audio.active_sides = tuple(getattr(work, "active_sides", (0, 1)))
        self.batch_rng = np.random.RandomState(1) if hasattr(work, "batch_at") else None
        from .fast_cpu_profile import PhaseTimer
        self.phase_timer = PhaseTimer(enabled=getattr(work, "speed_benchmark", False))
        audio.mrstft_backend = cfg.get("fft", "native-audiofft")
        audio.mrstft_floor_dbfs = work.options["mrstft_floor_dbfs"]
        audio.mrstft_spectral_convergence = work.options["mrstft_spectral_convergence"]
        self.pool = stack.enter_context(ThreadPoolExecutor(cfg["threads"]))
        self.moments = [(np.zeros_like(p), np.zeros_like(p)) for p in model.params]
        self.rates = [rate for group in model.groups for rate in
                      [work.options["learning_rate"]] + [work.options["hypernetwork_learning_rate"]]*(len(group)-1)]
        self.count = 0
        self.active_views = None
        if work.template.get("inactive_adam_count"):
            from .fast_cpu_training import active_adam_views
            self.active_views = active_adam_views(model.params, work.template["inactive_adam_spans"])
        if len(audio.active_sides) == 1 and not model.film:
            side = audio.active_sides[0]
            start = sum(len(group) for group in model.groups[:side])
            indices = range(start, start + len(model.groups[side]))
            self.active_views = ([(i, s) for i, s in self.active_views if i in indices]
                                 if self.active_views is not None else [(i, slice(None)) for i in indices])
        self.pair = self.resident = self.cache = None
        self.validation_offsets = None
        self.conditioner = self.adam = self.defer = self.uploads = False
        self.next = None
        self.is_gpu = half is not None
        self.device = None
        if self.is_gpu:
            pair = gpu.GpugradPair(work.frames, work.batch, model.scales,
                    active_sides=audio.active_sides, devices=None if device is None else [device], half=half,
                    workload=work.name, use_profile=False, prefetch=cfg["double_buffer"],
                    shared_packed=cfg.get("shared_context", True),
                    floor_dbfs=audio.mrstft_floor_dbfs,
                    spectral_convergence=audio.mrstft_spectral_convergence)
            stack.callback(pair.close)
            pair.set_packed_cache_limit(len(work.train) + 1)
            self.pair = audio.gpu = pair
            self.device = pair.device
            engines = [pair.engines[s] for s in audio.active_sides]
            if any(e.storage16 != half for e in engines):
                raise ValueError("requested GPU storage precision unavailable")
            for e in engines:
                e.tuning(cfg["uniform"], cfg["max_sums"])
                mode = opt.GPU_ARITHMETIC_MODES[cfg["arithmetic"]]
                if mode and e.arithmetic_modes() & (1 << mode):
                    e.arithmetic(mode)
                e.step_options(level=cfg["level"], reuse=cfg["reuse"])
            if cfg["arithmetic"] != "conventional" and not all(e.arithmetic_mode for e in engines):
                raise ValueError("requested GPU arithmetic unavailable")
            self.features = dict(pair.capabilities, arithmetic= [name for name, mode in
                opt.GPU_ARITHMETIC_MODES.items() if not mode or all(e.arithmetic_modes() & (1 << mode) for e in engines)],
                spectra_cache=all(pair.lib.has(name) for name in
                    ("pnam_gpu_set_training_data_cached", "pnam_gpu_use_target_spectra")),
                prefetch=all(pair.lib.has(name) for name in gpu._GPU_PREFETCH),
                resident_audio_half=pair.lib.has("pnam_gpu_set_training_data_fp16"))
            pair.benchmark_options = {k: v for k, v in cfg.items() if isinstance(v, bool)}
            if work.spectral and cfg["gpu_mrstft"]:
                pair.attach_spectral(audio.mrstft_floor_dbfs, spectral_convergence=audio.mrstft_spectral_convergence)
                if not pair.spectral_on_device:
                    raise ValueError("GPU MRSTFT unavailable")
                audio.gpu_spectral = pair.spectral
            if cfg.get("parametric_resident"):
                if work.name == "static" or (work.spectral and audio.gpu_spectral is None):
                    raise ValueError("resident parameters are incompatible with this configuration")
                self.resident = gpu.ResidentParametric(pair, model, self.moments)
            elif work.name != "static":
                if cfg.get(work.name, False):
                    self.conditioner = pair.configure_conditioner(model)
                    if not self.conditioner:
                        raise ValueError("GPU conditioner unavailable")
                if cfg.get("adam", False):
                    pair.configure_gpu_adam(model.params, self.moments)
                    self.adam = True
                    self.defer = cfg.get("async_adam", False) and work.clip is None and not work.options["check_nonfinite_gradients"]
            if cfg.get("resident_audio_half") and not self.features["resident_audio_half"]:
                raise ValueError("FP16 resident audio unavailable")
            if cfg["resident"]:
                cache_validation = not cfg.get("cpu_validation") and pair.supports_evaluation_prediction
                cache_captures = work.train + work.validation_sample if cache_validation else work.train
                for block, inputs, targets in gpu.audio_cache_candidates(cache_captures, pair=pair):
                    try:
                        offsets = None
                        if cfg["spectra_cache"] and work.spectral and pair.supports_target_spectra:
                            offsets = [targets[i] + pos + model.context for windows in work.batches
                                       for i, pos in windows if targets[i] >= 0]
                        cached = pair.attach_data(block, offsets) if offsets else pair.attach_data(block)
                        if cfg["spectra_cache"] and work.spectral and (not offsets or not cached):
                            raise ValueError("target FFT cache unavailable")
                        if offsets and cached:
                            pair.use_target_spectra(True)
                        self.cache = inputs[:len(work.train)], targets[:len(work.train)]
                        if cache_validation:
                            self.validation_offsets = inputs[len(work.train):]
                        break
                    except (RuntimeError, MemoryError):
                        continue
                if self.cache is None:
                    raise ValueError("resident audio unavailable")
            prefetch = cfg["prefetch"] or (cfg["double_buffer"] and pair.capabilities["prefetch"])
            all_cached = self.cache is not None and all(np.all(v >= 0) for v in self.cache)
            if prefetch and cfg["double_buffer"] and not (all_cached and (not work.spectral or pair.spectral_on_device)):
                self.uploads = bool(pair.enable_batch_uploads())
                if not self.uploads:
                    raise ValueError("double buffering unavailable")
        else:
            spare = max(0, available_cpu_workers() - cfg["threads"])
            async_validation = spare >= 2
            validation_workers = min(4, spare-1) if async_validation else 1
            prefetch = cfg.get("prefetch", False) and spare > (validation_workers+1 if async_validation else 0)
        self.reference_host = bool(self.is_gpu and work.name == "hyper" and self.resident is None
                                   and os.environ.get("PARANAM_CPUGRAD_HOST_EIGEN") != "0")
        if self.reference_host and not self.conditioner:
            model.enable_host_hyper()
        self.native_parametric = None
        if (self.is_gpu and work.name != "static" and self.resident is None and not self.conditioner
                and not self.adam and not prefetch and not cfg.get("activation_reuse")
                and self.cache is not None and not work.template.get("inactive_adam_count")
                and work.waveform in ("dual_file_esr", "mse") and work.spectral
                and audio.gpu_spectral is not None and self.pair.spectral_on_device
                and work.optimizer.get("class") in ("Adam", "AdamW") and (work.clip is None or work.clip > 0)):
            self.native_parametric = gpu.NativeHostParametric.try_create(
                self.pair, model, self.moments, work.train, self.cache, work.learning, work.energies,
                work.scales, work.spectral_scales, work.reduction, work.spectral, set())
            if self.native_parametric is not None:
                stack.callback(self.native_parametric.close)
        self.producer = stack.enter_context(ThreadPoolExecutor(1)) if prefetch else None

    def prepare(self, n, windows=None):
        w = self.w
        prepared = prepare_training_batch(
            windows if windows is not None else (w.batch_at(n, self.batch_rng) if self.batch_rng is not None else w.batches[n % len(w.batches)]),
            w.train, self.model.context, w.frames, w.batch,
            gpu=self.pair, gpu_spectral=self.audio.gpu_spectral is not None,
            hyper_data=None, device_hyper=False, resident_data=self.cache,
            use_recipe=True, modern=True, waveform=w.waveform, spectral_weight=w.spectral,
            synthetic_indices=set(), learning=w.learning, energies=w.energies,
            scales=w.scales, spectral_scales=w.spectral_scales, reduction=w.reduction,
            defer_resident_targets=self.resident is None)
        _, _, x, y, offsets, _, _ = prepared
        tickets = []
        if self.uploads and offsets is None and not isinstance(x, list):
            tickets = self.pair.prefetch_batch(x, y, n % 2)
        return prepared, tickets

    def native_sampled_round(self, seconds):
        w = self.w
        native = getattr(self, "native_parametric", None)
        if (native is None or self.batch_rng is None or not hasattr(w, "nwindows")
                or not native.can_sample(len(w.train))):
            return None
        with self.phase_timer("native parametric step"):
            count = native.sampled(self.count + 1, len(w.train), w.nwindows, w.frames,
                seconds, self.rates[0], self.rates[1], w.optimizer["weight_decay"],
                w.clip, w.optimizer["class"] == "AdamW")
        self.count += count
        return count

    def step(self):
        if self.native_sampled_round(0.) is not None:
            return
        w, m, pair = self.w, self.model, self.pair
        windows = None
        native = getattr(self, "native_parametric", None)
        if native is not None:
            windows = w.batch_at(self.count, self.batch_rng) if self.batch_rng is not None else w.batches[self.count % len(w.batches)]
            if native.can_step(windows):
                self.count += 1
                with self.phase_timer("native parametric step"):
                    if not native.step(windows, self.count, self.rates[0], self.rates[1],
                                       w.optimizer["weight_decay"], w.clip, w.optimizer["class"] == "AdamW"):
                        raise ValueError("nonfinite native parametric gradients")
                return
        # The producer overlaps packing and transfers with preceding compute.
        if self.next is None and self.producer:
            self.next = self.producer.submit(self.prepare, self.count)
        with self.phase_timer("batch preparation"):
            prepared, tickets = (self.next.result() if self.next is not None else
                                 self.prepare(self.count) if windows is None else self.prepare(self.count, windows))
            i, controls, x, y, offsets, co, _ = prepared
        if self.defer:
            with self.phase_timer("Adam wait"):
                pair.finish_gpu_adam(m.params)
        if tickets:
            pair.select_batch_uploads(tickets)
        self.count += 1
        self.next = self.producer.submit(self.prepare, self.count) if self.producer else None
        try:
            if self.resident is not None:
                if co is None:
                    co = waveform_coefficients(y, w.learning, w.energies[i], False, w.scales[i])
                    co[:, 3], co[:, 6] = w.spectral*w.spectral_scales[i], w.reduction
                with self.phase_timer("resident parametric step"):
                    if not self.resident.step(controls, x, y, co, self.count,
                            self.rates[0], self.rates[1], w.optimizer["weight_decay"],
                            w.clip, w.optimizer["class"] == "AdamW", offsets):
                        raise ValueError("nonfinite resident gradients")
                return
            single_hyper = not m.static and not m.film and len(self.audio.active_sides) == 1 and not self.conditioner
            with self.phase_timer("conditioner forward"):
                if single_hyper:
                    side = self.audio.active_sides[0]
                    weights = list(m.bases)
                    weights[side] = m.branches[side].forward(controls)
                else:
                    weights = pair.conditioner_forward(m, controls) if self.conditioner else m.forward(controls)
            with self.phase_timer("acoustic GPU step" if pair else "acoustic CPU step"):
                gradients = parametric_gradients(self.pool, self.audio, weights, x, y,
                            w.learning, w.energies[i], False, w.scales[i], w.spectral, w.reduction,
                            w.spectral_scales[i], device_offsets=offsets, prepared_coefficients=co)
            with self.phase_timer("conditioner backward"):
                if single_hyper:
                    active = m.branches[side].backward(gradients[side])
                    gradients = [g for j, group in enumerate(m.groups) for g in
                                 (active if j == side else [np.zeros_like(v) for v in group])]
                else:
                    gradients = pair.conditioner_backward(m, gradients) if self.conditioner else m.backward(gradients)
            with self.phase_timer("Adam"):
                if self.adam:
                    pair.update_gpu_adam(m.params, gradients, self.moments, self.rates, self.count,
                                         w.clip, w.optimizer, defer=self.defer)
                else:
                    optimize(m.params, gradients, self.moments, self.count, self.rates,
                             w.optimizer, w.clip, validate=w.options["check_nonfinite_gradients"],
                             active_views=self.active_views, reference_host=getattr(self, "reference_host", False))
        finally:
            if tickets:
                pair.release_batch_uploads(tickets)

    def sync(self):
        if self.resident:
            self.resident.sync()
        if self.adam:
            self.pair.finish_gpu_adam(self.model.params)
            self.pair.get_gpu_adam_state(self.moments)

    def state(self):
        self.sync()
        # Compare parameters and first/second moments separately, rather than
        # hiding gradient error behind large base weights or dividing by a
        # near-zero individual tensor's norm.
        return [np.concatenate([v.ravel() for v in self.model.params]),
                *[np.concatenate([ms[i].ravel() for ms in self.moments]) for i in (0,1)]]

    def validation(self, cpu=False):
        self.sync()
        jobs = [(self.model.forward(p), x, y) for x, y, p in self.w.validation_sample]
        if self.pair and not cpu:
            if self.pair.supports_evaluation_prediction:
                errors = []
                first = 0
                while first < len(jobs):
                    last = first + 1
                    while last < len(jobs) and np.array_equal(
                            self.w.validation_sample[first][2], self.w.validation_sample[last][2]):
                        last += 1
                    part = jobs[first:last]
                    offsets = None if self.validation_offsets is None else self.validation_offsets[first:last]
                    errors.extend(self.pair.evaluation_errors(part[0][0],
                                  [x for _, x, _ in part], [y for _, _, y in part], offsets))
                    first = last
                return np.asarray(errors)
            return self.audio.gpu_errors(jobs)
        audio = Audio(self.model, self.w.frames)
        with ThreadPoolExecutor(min(4, self.cfg["threads"]) if self.pair else self.cfg["threads"]) as pool:
            return np.asarray(list(pool.map(lambda job: audio.window(*job, False), jobs)))

    def drain(self):
        if self.next is not None:
            _, tickets = self.next.result()
            if tickets:
                self.pair.release_batch_uploads(tickets)
            self.next = None
        self.sync()


# Screening is deliberately bounded. Only the combined winner receives
# an order-balanced confirmation; validation is sampled once per profile.
MAX_CANDIDATES = 10


def timed_block(trial, duration):
    start, n = time.perf_counter(), 0
    while n < 2 or time.perf_counter() - start < duration:
        trial.step()
        n += 1
    trial.sync()
    return (time.perf_counter() - start) * 1000 / n


@lru_cache(maxsize=16)
def gpu_clock_probe(device_name):
    """Optional read-only NVML telemetry. Never change clocks or power limits."""
    if not device_name or "nvidia" not in device_name.lower():
        return None
    try:
        lib = ctypes.CDLL("nvml.dll" if os.name == "nt" else "libnvidia-ml.so.1")
        if lib.nvmlInit_v2() != 0:
            return None
        count = ctypes.c_uint()
        if lib.nvmlDeviceGetCount_v2(ctypes.byref(count)) != 0:
            return None
        matches = []
        for i in range(count.value):
            handle = ctypes.c_void_p()
            name = ctypes.create_string_buffer(128)
            if (lib.nvmlDeviceGetHandleByIndex_v2(i, ctypes.byref(handle)) == 0
                    and lib.nvmlDeviceGetName(handle, name, len(name)) == 0
                    and name.value.decode(errors="replace").casefold() == device_name.casefold()):
                matches.append(handle)
        if len(matches) != 1:
            return None  # Vulkan and NVML indices need not match
        handle = matches[0]
        def read():
            values = []
            for clock_type in (1, 2):  # SM, memory
                value = ctypes.c_uint()
                if lib.nvmlDeviceGetClockInfo(handle, clock_type, ctypes.byref(value)) != 0:
                    return None
                values.append(value.value)
            return tuple(values)
        def telemetry():
            readings = {}
            clocks = read()
            if clocks is not None:
                readings.update(sm_mhz=clocks[0], memory_mhz=clocks[1])
            for key, name, args, divisor in (
                ("temperature_c", "nvmlDeviceGetTemperature", (0,), 1),
                ("power_w", "nvmlDeviceGetPowerUsage", (), 1000),
                ("power_limit_w", "nvmlDeviceGetPowerManagementLimit", (), 1000),
                ("pstate", "nvmlDeviceGetPerformanceState", (), 1),
            ):
                try:
                    value = ctypes.c_uint()
                    if getattr(lib, name)(handle, *args, ctypes.byref(value)) == 0:
                        readings[key] = value.value / divisor
                except (AttributeError, OSError):
                    pass
            return readings
        read.telemetry = telemetry
        return read
    except (OSError, AttributeError, ValueError):
        return None


def warmup(trial, minimum=2., maximum=5., read_clocks=None):
    """Heat the actual CPU/GPU training workload and wait for throughput to plateau."""
    started = time.perf_counter()
    rates, clocks = [], []
    while True:
        rates.append(timed_block(trial, .25))
        if read_clocks is not None:
            clock = read_clocks()
            if clock is not None:
                clocks.append(clock)
        elapsed = time.perf_counter() - started
        stable = len(rates) >= 3 and max(rates[-3:]) <= 1.06 * min(rates[-3:])
        if read_clocks is not None and clocks:
            stable = stable and len(clocks) >= 3 and all(
                min(values[-3:]) >= .95 * max(values) for values in zip(*clocks))
        if elapsed >= minimum and stable:
            return True
        if elapsed >= maximum:
            return False


def measure(work, cfg, device=None, half=None, *, duration=.25, blocks=3, validate=False,
            warm_seconds=2.):
    keys = dict(PARANAM_CPUGRAD_CPU_ISA=cfg.get("isa", "baseline"),
                PARANAM_CPUGRAD_CPU_AMX="1" if cfg.get("amx") else "0",
                PARANAM_FAST_CPU_REUSE_ACTIVATIONS="1" if cfg.get("cpu_reuse", False) else "0",
                PARANAM_CPUGRAD_REUSE_ACTIVATIONS="1" if cfg.get("activation_reuse") else "0")
    with opt.env(keys), ExitStack() as stack:
        trial = Trial(work, cfg, stack, device, half)
        try:
            trial.step()
            initial = trial.state()
            if not all(np.isfinite(v).all() for v in initial):
                raise ValueError("nonfinite training state")
            clock_read = gpu_clock_probe(trial.device) if half is not None else None
            warmed = warmup(trial, minimum=warm_seconds, maximum=max(5., warm_seconds),
                            read_clocks=clock_read)
            samples = [timed_block(trial, duration) for _ in range(blocks)]
            trial.drain()
            step_ms = median(samples)
            steps = max(1, math.ceil(legacy.EPOCH_FRAMES/work.frames/work.batch)) * len(work.train)
            val_ms = 0.
            if validate:
                started = time.perf_counter()
                validation = trial.validation(cpu=cfg.get("cpu_validation", False))
                val_ms = (time.perf_counter()-started)*1000 * len(work.validation)/len(work.validation_sample)
                if not np.isfinite(validation).all():
                    raise ValueError("nonfinite validation")
            return dict(step_ms=step_ms, validation_ms=val_ms,
                        epoch_s=(step_ms*steps+val_ms)/1000,
                        state=initial, device=trial.device,
                        features=getattr(trial, "features", {}),
                        stable=warmed and max(samples) <= 1.08*min(samples))
        finally:
            trial.drain()


def compare(work, base, candidate, reference, device, half, *, final=False, reverse=False):
    """Warm both candidates separately; alternate order and confirm the winner ABBA."""
    from .native_autotune import equivalent
    try:
        order = (base, candidate, candidate, base) if final else (
            (candidate, base) if reverse else (base, candidate))
        records = [measure(work, cfg, device, half, duration=.40 if final else .25,
                           blocks=3, warm_seconds=3. if final else 2.) for cfg in order]
        tolerance = .02 if half else .001
        if not all(equivalent(v["state"], reference, tolerance) for v in records):
            return False, {"status":"numerical_mismatch"}
        if final:
            a = [records[0]["step_ms"], records[3]["step_ms"]]
            b = [records[1]["step_ms"], records[2]["step_ms"]]
        else:
            a = [records[int(reverse)]["step_ms"]]
            b = [records[int(not reverse)]["step_ms"]]
        if (not all(v["stable"] for v in records) or max(a)>1.08*min(a)
                or max(b)>1.08*min(b)):
            return False, {"status":"unstable", "baseline_ms":median(a), "candidate_ms":median(b)}
        gain = max(b) < min(a)*(1-MARGIN)
        return gain, {"status":"eligible" if gain else "below_margin",
                      "baseline_ms":median(a), "candidate_ms":median(b)}
    except ERRORS as exc:
        return False, {"status":"unavailable", "reason":str(exc)}


def search(work, base, groups, reference, device=None, half=None, *, initial=None, budget=None):
    """Bounded coordinate pass with a fresh warmed incumbent and correlated moves."""
    cfg = dict(base)
    deadline = time.monotonic() + budget if budget is not None else float('inf')
    reports, history = {}, []
    for name, changes in groups:
        for change in changes:
            if time.monotonic() >= deadline or len(history) >= MAX_CANDIDATES:
                reports.setdefault(name, {"status":"budget_exhausted"})
                break
            candidate = {**cfg, **change}
            if candidate == cfg:
                continue
            # These paths are bypassed by the fully resident training step.
            if cfg.get("parametric_resident") and name in ("hyper","film","adam","gpu_companions","activation_reuse"):
                continue
            if name == "gpu_mrstft" and cfg.get("parametric_resident"):
                continue
            if name == "activation_reuse" and cfg.get("resident"):
                continue
            if name == "cpu_prefetch" and available_cpu_workers()-cfg["threads"] <= 4:
                continue
            print(f"  {name}: {change}", flush=True)
            won, report = compare(work, cfg, candidate, reference, device, half,
                                  reverse=bool(len(history) % 2))
            reports[name] = report
            history.append({"option":name, "changes":change, **report})
            if won:
                cfg = candidate
    if cfg != base:
        won, result = compare(work, base, cfg, reference, device, half, final=True)
        history.append({"option":"final", "configuration":cfg, **result})
        if not won:
            cfg = dict(base)
    return cfg, reports, history


def cpu_reference(work):
    return dict(threads=max(1, min(32, work.batch, available_cpu_workers())),
                isa="baseline", amx=False, fft="native-audiofft",
                cpu_reuse=False, prefetch=False)


def gpu_reference(work, cpu):
    # nam-cpu-trainer: resident input/target FFT caching, CPU Adam/validation.
    # Bolt: resident audio without target FFT cache, host Adam/conditioner,
    # GPU validation. Both use conventional arithmetic and command reuse.
    return dict(threads=min(8, work.batch, os.cpu_count() or 1), uniform=opt.REFERENCE_GPU_UNIFORM, max_sums=0,
                arithmetic="conventional", isa="baseline", amx=False,
                **opt.reference_gpu_options(work.name))


def cpu_case(work):
    base = cpu_reference(work)
    initial = measure(work, base, warm_seconds=3.)
    reference = initial["state"]
    isas = [isa for isa in ("baseline", "avx512", "sve", "sve2")
            if isa == "baseline" or gpu.cpu_library_path(isa) != gpu.cpu_library_path("baseline")]
    groups = [("cpu_isa", [{"isa":v} for v in isas if v != base["isa"]]),
              ("threads", [{"threads":max(1,base["threads"]//2)}] if base["threads"]>2 else []),
              ("cpu_reuse", [{"cpu_reuse":True}]),
              ("cpu_prefetch", [{"prefetch":True}])]
    if gpu._library(gpu.cpu_library_path("baseline")).has("paranam_amx_outer"):
        groups.insert(1, ("cpu_amx", [{"amx":True}]))
    cfg, reports, history = search(work, base, groups, reference, initial=initial)
    result = measure(work, cfg, validate=True, warm_seconds=3.)
    print(f"  CPU reference: {1000/initial['step_ms']:.2f} it/s; selected: {1000/result['step_ms']:.2f} it/s", flush=True)
    return dict(packed=True, workload=work.name, channels=8, frames=work.frames, batch=work.batch,
                threads=cfg["threads"], cpu_isa=cfg["isa"], cpu_isas=isas, cpu_isa_ms={
                    entry["changes"]["isa"]:entry["candidate_ms"] for entry in history
                    if entry["option"] == "cpu_isa" and "candidate_ms" in entry},
                cpu_amx=cfg["amx"], cpu_amx_benchmark=reports.get("cpu_amx", {}),
                cpu_options={"reuse":cfg["cpu_reuse"], "prefetch":cfg["prefetch"]},
                cpu_reference_config=base, reference_source="nam-cpu-trainer" if work.name == "static" else "bolt-trainer",
                cpu_reference_step_ms=initial["step_ms"], cpu_step_ms=result["step_ms"], cpu_validation_ms=result["validation_ms"],
                cpu_epoch_s=result["epoch_s"], cpu_search_history=history), reference


def gpu_groups(work, base, features):
    groups = [("shared_context", [{"shared_context":False}])] if features.get("shared_context") else []
    if work.name != "static" and base["gpu_mrstft"]:
        if (features.get("conditioner") and features.get("gpu_adam_coupled")
                and not work.template.get("inactive_adam_count")):
            groups += [("parametric_resident", [{"parametric_resident":True}])]
        # Test the former GPU companion combination as a correlated move:
        # individually small benefits may otherwise never pass the margin.
        if features.get("conditioner") and features.get("gpu_adam_coupled"):
            groups += [("gpu_companions", [{work.name:True, "adam":True}])]
        if features.get("conditioner"):
            groups += [(work.name, [{work.name:True}])]
        if features.get("gpu_adam_coupled"):
            groups += [("adam", [{"adam":True}])]
    # Host preparation overlaps conditioning/packing even when the audio is
    # resident. Do not tie it to disabling resident data or creating a second
    # GPU context for a transfer queue.
    groups += [("prefetch", [{"prefetch":True}]),
               ("uniform", [{"uniform":not base["uniform"]}]), ("reuse", [{"reuse":False}])]
    if base["resident"] and features.get("resident_audio_half"):
        groups.insert(1, ("resident_audio_half", [{"resident_audio_half":True}]))
    if base["gpu_mrstft"] and features.get("spectra_cache") and base["resident"]:
        groups += [("spectra_cache", [{"spectra_cache":not base["spectra_cache"]}])]
    if features.get("prefetch"):
        groups += [("audio_pipeline", [{"resident":False,"spectra_cache":False,
                                        "prefetch":True,"double_buffer":True}])]
    elif base["resident"]:
        groups += [("audio_pipeline", [{"resident":False,"spectra_cache":False}])]
    groups += [("arithmetic", [{"arithmetic":v} for v in features.get("arithmetic", [])
                               if v != "conventional"]),
               ("max_sums", [{"max_sums":n} for n in (32,64)]),
               ("activation_reuse", [{"activation_reuse":True}])]
    if base["gpu_mrstft"]:
        groups += [("gpu_mrstft", [{"gpu_mrstft":False,"spectra_cache":False,"resident":False}])]
    return groups


def gpu_case(work, cpu, reference, device, half):
    from .native_autotune import equivalent
    original = gpu_reference(work, cpu)
    base = dict(original)
    row = dict(cpu, half=half, device_index=device, uniform=original["uniform"], max_sums=0,
               reference_config=original, gpu_status="unavailable",
               preset=work.options["hypernetwork_recipe"] if work.name != "static" else "Static")
    try:
        # Keep the original setup when supported. Degrade only resource-dependent
        # features, never the requested precision or the arithmetic mode.
        for change in ({}, {"spectra_cache":False},
                       {"resident":False, "spectra_cache":False},
                       {"gpu_mrstft":False,"resident":False,"spectra_cache":False}):
            candidate = {**original, **change}
            if candidate == base and change:
                continue
            base = candidate
            try:
                initial = measure(work, base, device, half, warm_seconds=3.)
                break
            except ERRORS as exc:
                failure = exc
        else:
            raise failure
        row["reference_fallback"] = base != original
        row["device"] = initial["device"]
        if not equivalent(initial["state"], reference, .01 if half else .001):
            row["gpu_status"] = "numerical_mismatch"
            return row
        cfg, reports, history = search(work, base, gpu_groups(work, base, initial["features"]),
                                             initial["state"], device, half, initial=initial)
        result = measure(work, cfg, device, half, validate=True, warm_seconds=3.)
        print(f"  GPU reference: {1000/initial['step_ms']:.2f} it/s; selected: {1000/result['step_ms']:.2f} it/s", flush=True)
        choices = {k:cfg[k] for k in opt.CPUGRAD_GPU_OPTIONS if k in cfg and
                   (k not in ("hyper","film","adam","async_adam","parametric_resident") or work.name != "static")}
        reports["async_adam"] = {"status":"not_applicable","reason":"reference optimizer checks and clipping"}
        reports["level"] = {"status":"not_applicable","reason":"reference loss has no level term"}
        arithmetic = {name:{"status":"not_tested"} for name in initial["features"].get("arithmetic", [])}
        arithmetic.update({entry["changes"]["arithmetic"]:{k:v for k,v in entry.items() if k not in ("option","changes")}
                           for entry in history if entry["option"] == "arithmetic"})
        row.update(gpu_status="measured", uniform=cfg["uniform"], max_sums=cfg["max_sums"],
                   arithmetic=cfg["arithmetic"], arithmetic_benchmarks=arithmetic,
                   host_threads=cfg["threads"], step_options=choices, option_benchmarks=reports,
                   gpu_reference_step_ms=initial["step_ms"], gpu_step_ms=result["step_ms"], gpu_validation_ms=result["validation_ms"],
                   gpu_epoch_s=result["epoch_s"], recommended="gpu" if result["epoch_s"] < cpu["cpu_epoch_s"] else "cpu",
                   search_history=history)
    except ERRORS as exc:
        row["reason"] = str(exc)
    return row


def run(use_gpu, devices=None, *, allow_missing_gpu=False):
    rows = []
    with opt.env({"PARANAM_CPUGRAD_TUNING":"0", "PARANAM_CPUGRAD_GPU_ARITHMETIC":"auto",
                  "PARANAM_CPUGRAD_REUSE_COMMANDS":None, "PARANAM_CPUGRAD_GPU_LEVEL":None,
                  "PARANAM_FAST_CPU_MRSTFT_RESIDUAL":None,"PARANAM_VULKAN_MRSTFT_RESIDUAL":None}):
        count = 0
        total = len(WORKLOADS) * (1 + 2*len(dict.fromkeys(devices or [None])) if use_gpu else 1)
        for name in WORKLOADS:
            work = Workload(name)
            count += 1
            print(f"[{count}/{total}] Packed {name}: CPU, reference NY {work.frames}, batch {work.batch}", flush=True)
            cpu, reference = cpu_case(work)
            if not use_gpu:
                rows.append(cpu)
                continue
            for device in dict.fromkeys(devices or [None]):
                for half in (False, True):
                    count += 1
                    print(f"[{count}/{total}] Packed {name}: GPU {16 if half else 32}-bit", flush=True)
                    rows.append(gpu_case(work, cpu, reference, device, half))
    if use_gpu and not allow_missing_gpu and not any(r["gpu_status"] == "measured" for r in rows):
        raise RuntimeError("No compatible packed GPU benchmark completed: " + str([r.get("reason") for r in rows]))
    return rows
