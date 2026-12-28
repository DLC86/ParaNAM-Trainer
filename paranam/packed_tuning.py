"""Packed Full+Lite hardware calibration using the production batch paths.

One record per workload/precision/device.  Only the factory training presets
are timed; a profile never changes the user's model, optimizer or loss.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from statistics import median
from types import SimpleNamespace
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
MARGIN = .025


def defaults(workload):
    """Reuse the actual factory preset, including FiLM's larger NY."""
    from .workspace import Workspace, new_project_training_defaults
    from .recipes import preset_batch_size, training_preset
    kind = "static" if workload == "static" else "parametric"
    if workload == "film":
        batch, options = preset_batch_size("FiLMA2 Neural"), training_preset("FiLMA2 Neural")
    else:
        batch, options = new_project_training_defaults(kind)
    fake = SimpleNamespace(preferences={"capture_type": kind, "advanced_" + kind: options},
                           project=SimpleNamespace(train_window=SimpleNamespace(ny=options["ny"])))
    return batch, Workspace.training_options(fake, kind)


def template(workload, options):
    from .fast_cpu_prepare import build_template
    if workload == "static":
        from nam.train.core import _get_packed_model_config
        return build_template(_get_packed_model_config(), {}, 48000)
    config = dict(params=[dict(name=f"Control {i+1}", min=0, max=1, default=.5)
                          for i in range(4)], head_scale=.01)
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
        self.pair = self.resident = self.cache = None
        self.conditioner = self.adam = self.defer = self.uploads = False
        self.next = None
        self.is_gpu = half is not None
        self.device = None
        if self.is_gpu:
            pair = gpu.GpugradPair(work.frames, work.batch, model.scales,
                    devices=None if device is None else [device], half=half,
                    workload=work.name, use_profile=False, prefetch=True)
            stack.callback(pair.close)
            self.pair = audio.gpu = pair
            self.device = pair.device
            if any(e.storage16 != half for e in pair.engines):
                raise ValueError("requested GPU storage precision unavailable")
            for e in pair.engines:
                e.tuning(cfg["uniform"], cfg["max_sums"])
                mode = opt.GPU_ARITHMETIC_MODES[cfg["arithmetic"]]
                if mode and e.arithmetic_modes() & (1 << mode):
                    e.arithmetic(mode)
                e.step_options(level=cfg["level"], reuse=cfg["reuse"])
            if cfg["arithmetic"] != "conventional" and not any(e.arithmetic_mode for e in pair.engines):
                raise ValueError("requested GPU arithmetic unavailable")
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
            if cfg["resident"]:
                for block, inputs, targets in gpu.audio_cache_candidates(work.train, pair=pair):
                    try:
                        offsets = None
                        if cfg["spectra_cache"] and work.spectral and pair.supports_target_spectra:
                            offsets = [targets[i] + pos + model.context for windows in work.batches
                                       for i, pos in windows if targets[i] >= 0]
                        cached = pair.attach_data(block, offsets) if offsets else pair.attach_data(block)
                        if cfg["spectra_cache"] and work.spectral and not cached:
                            raise ValueError("target FFT cache unavailable")
                        if offsets and cached:
                            pair.use_target_spectra(True)
                        self.cache = inputs, targets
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
        self.producer = stack.enter_context(ThreadPoolExecutor(1)) if prefetch else None

    def prepare(self, n):
        w = self.w
        prepared = prepare_training_batch(
            w.batches[n % len(w.batches)], w.train, self.model.context, w.frames, w.batch,
            gpu=self.pair, gpu_spectral=self.audio.gpu_spectral is not None,
            hyper_data=None, device_hyper=False, resident_data=self.cache,
            use_recipe=True, modern=True, waveform=w.waveform, spectral_weight=w.spectral,
            synthetic_indices=set(), learning=w.learning, energies=w.energies,
            scales=w.scales, spectral_scales=w.spectral_scales, reduction=w.reduction)
        _, _, x, y, offsets, _, _ = prepared
        tickets = []
        if self.uploads and offsets is None and not isinstance(x, list):
            tickets = self.pair.prefetch_batch(x, y, n % 2)
        return prepared, tickets

    def step(self):
        w, m, pair = self.w, self.model, self.pair
        # The producer overlaps packing and transfers with preceding compute.
        if self.next is None and self.producer:
            self.next = self.producer.submit(self.prepare, self.count)
        prepared, tickets = self.next.result() if self.next is not None else self.prepare(self.count)
        i, controls, x, y, offsets, co, _ = prepared
        if self.defer:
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
                if not self.resident.step(controls, x, y, co, self.count,
                        w.options["learning_rate"], w.options["hypernetwork_learning_rate"],
                        w.optimizer["weight_decay"], w.clip, w.optimizer["class"] == "AdamW", offsets):
                    raise ValueError("nonfinite resident gradients")
                return
            weights = pair.conditioner_forward(m, controls) if self.conditioner else m.forward(controls)
            gradients = parametric_gradients(self.pool, self.audio, weights, x, y,
                        w.learning, w.energies[i], False, w.scales[i], w.spectral, w.reduction,
                        w.spectral_scales[i], device_offsets=offsets, prepared_coefficients=co)
            gradients = pair.conditioner_backward(m, gradients) if self.conditioner else m.backward(gradients)
            if self.adam:
                pair.update_gpu_adam(m.params, gradients, self.moments, self.rates, self.count,
                                     w.clip, w.optimizer, defer=self.defer)
            else:
                optimize(m.params, gradients, self.moments, self.count, self.rates,
                         w.optimizer, w.clip, validate=w.options["check_nonfinite_gradients"],
                         active_views=self.active_views)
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
        jobs = [(self.model.forward(p), x, y) for x, y, p in self.w.validation]
        if self.pair and not cpu:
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


def measure(work, cfg, device=None, half=None, *, duration=.4, blocks=3):
    keys = dict(PARANAM_CPUGRAD_CPU_ISA=cfg.get("isa", "baseline"),
                PARANAM_CPUGRAD_CPU_AMX="1" if cfg.get("amx") else "0",
                PARANAM_FAST_CPU_REUSE_ACTIVATIONS="1" if cfg.get("cpu_reuse", True) else "0",
                PARANAM_CPUGRAD_REUSE_ACTIVATIONS="1" if cfg.get("activation_reuse") else "0")
    with opt.env(keys), ExitStack() as stack:
        trial = Trial(work, cfg, stack, device, half)
        try:
            trial.step()
            initial = trial.state()
            if not all(np.isfinite(v).all() for v in initial):
                raise ValueError("nonfinite training state")
            # Warm both the allocation and submission paths before sampling.
            start = time.perf_counter()
            while time.perf_counter()-start < max(.6, duration):
                trial.step()
            samples = []
            for _ in range(blocks):
                start, n = time.perf_counter(), 0
                while n < 2 or time.perf_counter()-start < duration:
                    trial.step()
                    n += 1
                trial.sync()
                samples.append((time.perf_counter()-start)*1000/n)
            trial.drain()
            started = time.perf_counter()
            validation = trial.validation(cpu=cfg.get("cpu_validation", False))
            val_ms = (time.perf_counter()-started)*1000
            if not np.isfinite(validation).all():
                raise ValueError("nonfinite validation")
            step_ms = median(samples)
            steps = max(1, math.ceil(legacy.EPOCH_FRAMES/work.frames/work.batch)) * len(work.train)
            # CPU async validation may overlap an epoch; use a conservative
            # sum unless we explicitly measured concurrent work below.
            score = step_ms*steps + val_ms
            spare = max(0, available_cpu_workers()-cfg["threads"])
            cpu_overlap = (trial.pair is not None and cfg.get("cpu_validation")) or (trial.pair is None and spare >= 2)
            if cpu_overlap:
                # Measure the actual overlap on a frozen copy while the next
                # batches run, as in the worker's asynchronous evaluation.
                snapshot = Model(work.template)
                for dst, src in zip(snapshot.params, trial.model.params):
                    dst[:] = src
                audio = Audio(snapshot, work.frames)
                jobs = [(snapshot.forward(p), x, y) for x, y, p in work.validation]
                validation_workers = min(4,cfg["threads"]) if trial.pair else min(4,spare-1)
                with ThreadPoolExecutor(1) as coordinator, ThreadPoolExecutor(validation_workers) as pool:
                    start = time.perf_counter()
                    future = coordinator.submit(lambda: list(pool.map(lambda job: audio.window(*job, False), jobs)))
                    n = 0
                    while not future.done() or n < 2:
                        trial.step()
                        n += 1
                    future.result()
                    trial.sync()
                    elapsed = (time.perf_counter()-start)*1000
                score = elapsed + max(0, steps-n)*step_ms
            return dict(step_ms=step_ms, validation_ms=val_ms, epoch_s=score/1000,
                        state=initial, device=trial.device,
                        stable=max(samples) <= 1.20*min(samples))
        finally:
            trial.drain()


def compare(work, base, candidate, reference, device, half, *, final=False):
    """Order-balanced confirmation; no winner from a noisy or invalid trial."""
    from .native_autotune import equivalent
    records = []
    try:
        for cfg in (base, candidate, candidate, base):
            result = measure(work, cfg, device, half, duration=1.2 if final else .35,
                             blocks=3 if final else 2)
            records.append(result)
            tolerance = .02 if half and (base.get("parametric_resident") or candidate.get("parametric_resident")) else .001
            if not equivalent(result["state"], reference, tolerance):
                return False, {"status": "numerical_mismatch"}
        a,b,c,d = records
        ms = [v["epoch_s"] for v in records]
        if not all(v["stable"] for v in records) or max(ms[0],ms[3]) > 1.12*min(ms[0],ms[3]) or max(ms[1],ms[2]) > 1.12*min(ms[1],ms[2]):
            return False, {"status": "unstable"}
        gain = ms[1] < ms[0]*(1-MARGIN) and ms[2] < ms[3]*(1-MARGIN)
        return gain, {"status":"eligible" if gain else "below_margin",
                      "baseline_ms":1000*median((ms[0],ms[3])),
                      "candidate_ms":1000*median((ms[1],ms[2]))}
    except ERRORS as exc:
        return False, {"status":"unavailable", "reason":str(exc)}


def search(work, base, groups, reference, device=None, half=None):
    """Coordinate descent and joint moves; long confirmation of finalists."""
    cfg = dict(base)
    reports, history, finalists = {}, [], []
    def visit(name, changes):
        nonlocal cfg
        for change in changes:
            candidate = {**cfg, **change}
            if candidate == cfg:
                continue
            print(f"  {name}: {change}", flush=True)
            won, result = compare(work, cfg, candidate, reference, device, half)
            reports[name] = result
            history.append({"option":name, "changes":change, **result})
            if won:
                cfg = candidate
                finalists.append((result["candidate_ms"], dict(cfg)))
    for name, changes in groups:
        visit(name, changes)
    # Revisit correlated flags, including reverting accepted choices when
    # their benefit disappears in a different combined configuration.
    for name, changes in groups:
        if name in ("audio_pipeline", "resident", "spectra_cache", "double_buffer",
                    "prefetch", "gpu_mrstft", "parametric_resident", "reuse",
                    "uniform", "max_sums", "arithmetic"):
            keys = {k for change in changes for k in change}
            visit(name, [{k:base[k] for k in keys}, *changes])
    # Keep the best intermediate as well as the final coordinate-descent
    # winner. Confirm on a longer ABBA run against the original baseline.
    candidates = [cfg] if cfg != base else []
    for _, candidate in sorted(finalists, key=lambda item:item[0]):
        if candidate not in candidates:
            candidates.append(candidate)
            if len(candidates) >= 2:
                break
    winner, best = dict(base), float("inf")
    for candidate in candidates:
        won, result = compare(work, base, candidate, reference, device, half, final=True)
        history.append({"option":"final", "configuration":candidate, **result})
        if won and result["candidate_ms"] < best:
            winner, best = candidate, result["candidate_ms"]
    return winner, reports, history


def cpu_case(work):
    max_threads = max(1, min(32, work.batch, available_cpu_workers()))
    base = dict(threads=max_threads, isa="baseline", amx=False, fft="native-audiofft",
                cpu_reuse=True, prefetch=False)
    initial = measure(work, base)
    reference = initial["state"]
    isas = [isa for isa in ("baseline", "avx512", "sve", "sve2")
            if isa == "baseline" or gpu.cpu_library_path(isa) != gpu.cpu_library_path("baseline")]
    groups = [("threads", [{"threads":n} for n in sorted({1, max_threads//2 or 1, max_threads})]),
              ("cpu_isa", [{"isa":v} for v in isas]),
              ("cpu_reuse", [{"cpu_reuse":False}]),
              ("cpu_prefetch", [{"prefetch":True}])]
    if gpu._library(gpu.cpu_library_path("baseline")).has("paranam_amx_outer"):
        groups.append(("cpu_amx", [{"amx":True}]))
    cfg, reports, history = search(work, base, groups, reference)
    result = measure(work, cfg, duration=1.)
    return dict(packed=True, workload=work.name, channels=8, frames=work.frames, batch=work.batch,
                threads=cfg["threads"], cpu_isa=cfg["isa"], cpu_isas=isas, cpu_isa_ms={
                    entry["changes"]["isa"]:entry["candidate_ms"] for entry in history
                    if entry["option"] == "cpu_isa" and "candidate_ms" in entry},
                cpu_amx=cfg["amx"], cpu_amx_benchmark=reports.get("cpu_amx", {}),
                cpu_options={"reuse":cfg["cpu_reuse"], "prefetch":cfg["prefetch"]},
                cpu_step_ms=result["step_ms"], cpu_validation_ms=result["validation_ms"],
                cpu_epoch_s=result["epoch_s"], cpu_search_history=history), reference


def gpu_case(work, cpu, reference, device, half):
    from .native_autotune import equivalent
    base = dict(threads=min(8, work.batch, os.cpu_count() or 1), uniform=False, max_sums=0,
                arithmetic="conventional", level=False, reuse=True, gpu_mrstft=True,
                resident=False, spectra_cache=False, prefetch=False, double_buffer=False,
                activation_reuse=False, hyper=False, film=False, adam=False,
                async_adam=False, parametric_resident=False, cpu_validation=False,
                isa=cpu["cpu_isa"], amx=cpu["cpu_amx"])
    row = dict(cpu, half=half, device_index=device, uniform=False, max_sums=0,
               gpu_status="unavailable", preset=work.options["hypernetwork_recipe"] if work.name != "static" else "Static")
    # Prefer the GPU spectral path, but still benchmark the CPU loss fallback
    # if its shaders are unavailable. Never silently change storage precision.
    try:
        try:
            initial = measure(work, base, device, half)
        except ERRORS:
            base["gpu_mrstft"] = False
            initial = measure(work, base, device, half)
        row["device"] = initial["device"]
        if not equivalent(initial["state"], reference, .01 if half else .001):
            row["gpu_status"] = "numerical_mismatch"
            return row
        groups = [
            ("uniform", [{"uniform":True}]),
            ("max_sums", [{"max_sums":n} for n in (32,64,128)]),
            ("arithmetic", [{"arithmetic":v} for v in ("packed16","packed_acc32","cooperative_matrix")] if half else []),
            ("reuse", [{"reuse":False}]),
            ("gpu_mrstft", [{"gpu_mrstft":False},{"gpu_mrstft":True}]),
            ("activation_reuse", [{"activation_reuse":True}]),
            ("host_threads", [{"threads":n} for n in sorted({1,2,4,base["threads"]}) if n <= work.batch]),
            ("resident", [{"resident":True,"spectra_cache":False}]),
            ("audio_pipeline", [
                {"resident":True,"spectra_cache":True,"prefetch":False,"double_buffer":False},
                {"resident":False,"spectra_cache":False,"prefetch":True,"double_buffer":True},
                {"resident":False,"spectra_cache":False,"prefetch":True,"double_buffer":False},
                {"resident":False,"spectra_cache":False,"prefetch":False,"double_buffer":False},
            ]),
            ("cpu_validation", [{"cpu_validation":True}]),
        ]
        if work.name != "static":
            groups += [(work.name, [{work.name:True}]), ("adam", [{"adam":True}])]
            if work.clip is None and not work.options["check_nonfinite_gradients"]:
                groups.append(("async_adam", [{"async_adam":True}]))
            groups.append(("parametric_resident", [{"parametric_resident":True,"gpu_mrstft":True},
                                                   {"parametric_resident":False}]))
        cfg, reports, history = search(work, base, groups, initial["state"], device, half)
        result = measure(work, cfg, device, half, duration=1.)
        choices = {k:cfg[k] for k in opt.CPUGRAD_GPU_OPTIONS if k in cfg and
                   (k not in ("hyper","film","adam","async_adam","parametric_resident") or work.name != "static")}
        # Selectable, but not active for the factory loss/optimizer. Manual
        # choices still pass the same runtime eligibility checks.
        if work.clip is not None:
            reports["async_adam"] = {"status":"not_applicable","reason":"default gradient clipping"}
        reports["level"] = {"status":"not_applicable","reason":"factory loss has no level term"}
        row.update(gpu_status="measured", uniform=cfg["uniform"], max_sums=cfg["max_sums"],
                   arithmetic=cfg["arithmetic"], arithmetic_benchmarks={
                       entry["changes"]["arithmetic"]:{k:v for k,v in entry.items() if k not in ("option","changes")}
                       for entry in history if entry["option"] == "arithmetic"},
                   host_threads=cfg["threads"], step_options=choices, option_benchmarks=reports,
                   gpu_step_ms=result["step_ms"], gpu_validation_ms=result["validation_ms"],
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
        for name in WORKLOADS:
            work = Workload(name)
            print(f"Packed {name}: factory NY {work.frames}, batch {work.batch}", flush=True)
            cpu, reference = cpu_case(work)
            if not use_gpu:
                rows.append(cpu)
                continue
            for device in dict.fromkeys(devices or [None]):
                for half in (False, True):
                    print(f"Packed {name}: GPU {16 if half else 32}-bit", flush=True)
                    rows.append(gpu_case(work, cpu, reference, device, half))
    if use_gpu and not allow_missing_gpu and not any(r["gpu_status"] == "measured" for r in rows):
        raise RuntimeError("No compatible packed GPU benchmark completed: " + str([r.get("reason") for r in rows]))
    return rows
