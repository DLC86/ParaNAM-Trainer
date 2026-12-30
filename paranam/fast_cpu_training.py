"""Fast CPU training worker. Both audio branches and their controls train without torch."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import copy
import ctypes
import json
import os
import sys
from pathlib import Path
import tempfile
import threading
import time

from filelock import FileLock
import numpy as np
import soundfile as sf

from nam._training_defaults import DEFAULT_WEIGHT_DECAY
from .fast_cpu_model import Conditioner, hidden_slope, FilmBranch, HyperBranch, Kernel, Spectral, SpectralCache, spectral_cache_budget, has_native_mrstft
from .fast_cpu_options import (CLOUD_TRAINING_DEVICES, MAC_VULKAN_DEVICES,
                               VULKAN_TRAINING_DEVICES, canonical_device,
                               migrate_preferences, resolve_automatic_device)
from .fast_cpu_profile import PhaseTimer
from .fast_cpu_loss import capture_loss_scales, file_energies, mean_power, mse_batch_scale, synthetic_mute_loss_weight, rates_for_update, spectral_gradient, waveform_coefficients, waveform_gradient
from .model_names import model_basename
from .batch_timing import BatchTiming
from .training_log import epoch_line
from .progress_reporter import ProgressReporter
from . import native_autotune as autotune


def gpu_capability(gpu, name, default=True):
    """Capability gate for optional cpugrad GPU paths."""
    if gpu is None:
        return False
    capabilities = getattr(gpu, "capabilities", None)
    if isinstance(capabilities, dict) and name in capabilities:
        return bool(capabilities[name])
    return bool(getattr(gpu, name, default))


def gpu_option_enabled(name, legacy_name, default="1"):
    """Read an explicit override, or return None for auto."""
    value = os.environ.get(name)
    if value is None and legacy_name:
        value = os.environ.get(legacy_name)
    value = str(default if value is None else value).strip().lower()
    if value in ("0", "off", "false", "no", "disabled"):
        return False
    if value in ("1", "on", "true", "yes", "enabled"):
        return True
    if value == "auto":
        return None
    raise ValueError(f"{name} must be 0, 1, or auto (got {value!r})")


def gpu_reuse_mode():
    """Activation reuse kept on the old ``auto`` default for Vulkan jobs."""
    value = os.environ.get(
        "PARANAM_CPUGRAD_REUSE_ACTIVATIONS",
        os.environ.get("PARANAM_VULKAN_REUSE_ACTIVATIONS", "auto")).strip().lower()
    if value not in ("0", "1", "auto"):
        raise ValueError("PARANAM_CPUGRAD_REUSE_ACTIVATIONS must be 0, 1, or auto")
    return value


def gpu_profile_option(gpu, option, override=None, *, default=False):
    if override is not None:
        return override
    return getattr(gpu, "benchmark_options", {}).get(option, default)


def gpu_parametric_option(gpu, name, option, film):
    legacy = "PARANAM_VULKAN_FILM" if film else "PARANAM_VULKAN_HYPER"
    if (film and name not in os.environ
            and gpu_option_enabled("PARANAM_VULKAN_HYPER", None, "auto") is False):
        return False
    return gpu_profile_option(gpu, option, gpu_option_enabled(name, legacy, "auto"))


def gpu_reuse_enabled(gpu):
    mode = gpu_reuse_mode()
    if getattr(gpu, "backend", None) == "cpugrad":
        return gpu_profile_option(gpu, "activation_reuse", None if mode == "auto" else mode == "1")
    return mode == "1"


def cpugrad_cpu_selected():
    from . import gpugrad_model
    return gpugrad_model.cpu_available()


def read(path, default=None):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def atomic(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
    try:
        with temp.open("wb") as stream:
            writer(stream)
        # Windows readers and antivirus can briefly deny replacement.
        # Retry without destroying the previous complete file.
        for attempt in range(40):
            try:
                os.replace(temp, path)
                break
            except PermissionError:
                if attempt == 39:
                    raise
                time.sleep(.025)
    finally:
        temp.unlink(missing_ok=True)


def save(path, data):
    atomic(path, lambda stream: stream.write(json.dumps(data, allow_nan=False).encode()))


class Model:
    def __init__(self, template, *, native_storage=False):
        self.payload = copy.deepcopy(template["model"])
        self.children = self.payload["config"]["submodels"]
        self.static = self.payload["architecture"] == "SlimmableContainer"
        from nam._a2_options import acoustic_activation
        from .trainable_ir import split_nam, validate_taps
        children = [split_nam(sub["model"]) if self.static else (sub, None) for sub in self.children]
        tap_counts = {len(ir["weights"]) if ir else 0 for _, ir in children}
        if len(tap_counts) != 1:
            raise ValueError("Both A2 widths must have the same IR length")
        self.ir_taps = validate_taps(tap_counts.pop())
        self.context = 6346 + max(0, self.ir_taps-1)
        activations = {acoustic_activation(wave["config"]) for wave, _ in children}
        if len(activations) != 1:
            raise ValueError("Full and Lite must use the same acoustic activation")
        self.activation = activations.pop()
        self.film = bool(template["layout"])
        self.workload = "static" if self.static else "film" if self.film else "hyper"
        self.bases, self.scales, self.groups, self.branches = [], [], [], []
        self.group_storage = []
        self.channels = []
        packed = np.asarray(self.payload["weights"], np.float32)
        for i, sub in enumerate(self.children):
            if self.static:
                wave, ir = children[i]
                flat = np.asarray(wave["weights"], np.float32)
                count = len(flat)
            else:
                start = sub["weight_offset"]
                flat = packed[start:start + sub["weight_count"]]
                count = sub["base_weight_count"]
            width = next((c for c in (3, 8, 16) if count-1 == 179*c*c+86*c+1), None)
            if width is None:
                raise ValueError(f"Unsupported A2 weight count: {count-1}")
            self.channels.append(width)
            base = flat[:count-1].copy()
            if self.static and ir is not None:
                if ir["weights"][0] != 1.0 or ir["config"]["receptive_field"] != self.ir_taps or ir["config"].get("bias"):
                    raise ValueError("Invalid trainable IR")
                base = np.concatenate((base, np.asarray(ir["weights"][1:], np.float32)))
            self.scales.append(float(flat[count-1]))
            self.bases.append(base)
            if self.film and i == 0:
                continue
            # One allocation for the trainable base and conditioner, excluding
            # the serialized head scale. Views remain writable for checkpoint,
            # Python fallback and native Adam, without a gather on each step.
            if native_storage:
                from .gpugrad_model import native_training_storage
                storage = native_training_storage(base.size + (0 if self.static else flat[count:].size))
                storage[:base.size] = base
                if not self.static:
                    storage[base.size:] = flat[count:]
            else:
                storage = base if self.static else np.concatenate((base, flat[count:]))
            base = storage[:base.size]
            self.bases[-1] = base
            group = [base]
            if not self.static:
                shapes = template["shapes"][0 if self.film else i]
                slope = 0. if self.film else hidden_slope(sub["config"]["hypernet"].get("activation"))
                net = Conditioner(storage[base.size:], shapes, slope)
                branch = (FilmBranch(base, net, template["layout"]) if self.film else
                          HyperBranch(base, net, sub["config"]["hypernet"]["delta_map"]))
                self.branches.append(branch)
                group.extend(net.params)
            self.groups.append(group)
            self.group_storage.append(storage[:sum(v.size for v in group)])
        self.channels = tuple(self.channels)
        self.params = [v for group in self.groups for v in group]

    def enable_host_hyper(self):
        if self.static or self.film or os.environ.get("PARANAM_CPUGRAD_HOST_EIGEN") == "0":
            return False
        from .gpugrad_model import NativeHostHyper
        try:
            sessions = [NativeHostHyper(branch, storage=self.group_storage[i])
                        for i,branch in enumerate(self.branches)]
        except (RuntimeError, ValueError, MemoryError, OSError):
            return False
        self.host_hyper = sessions
        for branch, session in zip(self.branches, sessions):
            branch.forward, branch.backward = session.forward, session.backward
        return True

    def enable_host_film(self):
        if not self.film or os.environ.get("PARANAM_CPUGRAD_HOST_EIGEN") == "0":
            return False
        from .gpugrad_model import NativeHostFilm
        try:
            session = NativeHostFilm(self.branches[0], storage=self.group_storage[0])
        except (RuntimeError, ValueError, MemoryError, OSError):
            return False
        self.host_film = session
        self.branches[0].forward, self.branches[0].backward = session.forward, session.backward
        return True

    def forward(self, p):
        if self.static:
            return self.bases
        if self.film:
            return self.branches[0].forward(p)
        return [branch.forward(p) for branch in self.branches]

    def backward(self, gradients):
        if self.static:
            return gradients
        if self.film:
            return self.branches[0].backward(*gradients)
        return [g for branch, grad in zip(self.branches, gradients)
                for g in branch.backward(grad)]

    def export(self):
        payload = copy.deepcopy(self.payload)
        if self.static:
            from .trainable_ir import split_nam
            for sub, base in zip(payload["config"]["submodels"], self.bases):
                wave, ir = split_nam(sub["model"])
                if ir is None:
                    wave["weights"][:-1] = base.tolist()
                else:
                    wave["weights"][:-1] = base[:-(self.ir_taps-1)].tolist()
                    ir["weights"][1:] = base[-(self.ir_taps-1):].tolist()
            return payload
        chunks = []
        for i, c in enumerate(self.channels):
            branch = self.branches[0 if self.film else i]
            base = branch.base[branch.lite] if self.film and i == 0 else branch.base
            net = branch.net
            state = list(net.params)
            anchor = net.anchor
            if self.film and i == 0:
                w, b = state[-2:]
                state[-2:] = [w.reshape(23, self.channels[1], 2, -1)[:, :c], b.reshape(23, self.channels[1], 2)[:, :c]]
                anchor = anchor.reshape(23, self.channels[1], 2)[:, :c]
            chunks.extend([base, np.array([self.scales[i]], np.float32), *state, anchor])
        payload["weights"] = np.concatenate([v.ravel() for v in chunks]).tolist()
        return payload


def controls(row, specs):
    values = []
    for spec in specs:
        raw = row["params"][spec["name"]]
        if spec.get("type") == "switch":
            n = len(spec.get("options") or spec["enum_names"])
            if isinstance(raw, str):  # a position name, as imported projects store them (PyTorch: enum_names.index)
                names = spec.get("enum_names") or [o["name"] for o in sorted(spec["options"], key=lambda o: o["value"])]
                if raw not in names:
                    raise ValueError(f"Invalid switch position {raw!r} for {spec['name']}")
                raw = names.index(raw)
            if int(raw) != raw or not 0 <= raw < n:
                raise ValueError(f"Invalid switch index {raw}")
            values.extend(float(i == raw) for i in range(n))
        else:
            v = (raw - spec["min"]) / (spec["max"] - spec["min"])
            values.append(v if spec.get("normalization") == "min_max_unit" else 2*v-1)
    return np.asarray(values, np.float32)


def load_capture(root, row, specs, rate, context=6346):
    x, xr = sf.read(root / row["x_path"], dtype="float32")
    y, yr = sf.read(root / row["y_path"], dtype="float32")
    if xr != rate or yr != rate or x.ndim != 1 or y.shape != x.shape:
        raise ValueError("Fast CPU requires matching mono capture files at the project sample rate")
    def sample(key):
        if row.get(key + "_samples") is not None:
            return row[key + "_samples"]
        val = row.get(key + "_seconds")
        return None if val is None else round(rate*val)
    mark = slice(sample("start"), sample("stop"))
    x, y = x[mark], y[mark]
    delay = row.get("delay", 0) or 0
    if int(delay) != delay:
        raise ValueError("Fast CPU requires captures with fractional alignment already applied")
    d = int(delay)
    if d > 0:
        x, y = x[:-d], y[d:]
    elif d < 0:
        x, y = x[-d:], y[:d]
    if len(x) <= context or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Capture is too short or contains nonfinite samples")
    if row.get("require_unclipped_raw_output") and np.max(np.abs(y)) >= 1:
        raise ValueError("Output clipped before calibration compensation")
    return (x * 10**(row.get("input_gain", 0)/20), y * row.get("y_scale", 1.0),
            controls(row, specs))


class Audio:
    def __init__(self, model, frames):
        self.model = model
        self.frames = frames
        self.local = threading.local()
        self.batch = []
        self.spectral = []
        self.spectral_cache = None
        self.mrstft_floor_dbfs = -300.0
        self.mrstft_spectral_convergence = True
        self.active_sides = (0, 1)
        self.gpu = None  # VulkanPair when the A2 runs on a Vulkan GPU (PARANAM_FAST_CPU_ENGINE=vulkan)
        self.gpu_spectral = None  # VulkanSpectral for the training batches' MRSTFT on that GPU

    def kernel(self, channels, frames, scale):
        activation = getattr(self.model, "activation", "LeakyReLU")
        taps = getattr(self.model, "ir_taps", 0)
        kernel = None
        if cpugrad_cpu_selected():
            from .gpugrad_model import CpugradKernel
            kernel = CpugradKernel(channels, frames + max(0, taps - 1), scale, activation)
        if taps:
            from .trainable_ir import IRKernel
            return IRKernel(channels, frames, scale, activation, taps, kernel=kernel)
        return kernel if kernel is not None else Kernel(channels, frames, scale, activation)

    def batch_kernels(self, count):
        """One Lite/Full kernel pair per batch window, so a backward reuses
        the state of that window's forward whichever thread runs it."""
        while len(self.batch) < count:
            self.batch.append([self.kernel(c, self.frames, scale) for c, scale in zip(getattr(self.model, "channels", (3, 8)), self.model.scales)])
        return self.batch[:count]

    def spectral_states(self, count):
        """One native MRSTFT state per batch window (training windows only).

        PARANAM_FAST_CPU_MRSTFT picks the implementation: native-audiofft
        (default, double precision, closest to a float64 reference),
        native-pffft (float32 SIMD FFT, slightly faster) or numpy (returns None;
        reproduces results from before the native MRSTFT exactly).
        """
        choice = getattr(self, "mrstft_backend", None)
        if choice is None:
            choice = os.environ.get("PARANAM_FAST_CPU_MRSTFT", "native-audiofft").lower()
        if choice == "auto":
            choice = "native-audiofft"  # until the CPU calibration selects a backend
        if choice not in ("native-pffft", "native-audiofft", "numpy"):
            raise ValueError("PARANAM_FAST_CPU_MRSTFT must be native-pffft, native-audiofft or numpy")
        if choice == "numpy":
            return None
        from . import gpugrad_model
        if gpugrad_model.cpu_mrstft_available():
            if getattr(self, "spectral_cache", None) is None:
                self.spectral_cache = gpugrad_model.CpugradSpectralCache(spectral_cache_budget())
            while len(self.spectral) < count:
                self.spectral.append(gpugrad_model.CpugradSpectralState(
                    self.frames, choice == "native-pffft",
                    getattr(self, "mrstft_floor_dbfs", -300.0), cache=self.spectral_cache,
                    residual=os.environ.get("PARANAM_FAST_CPU_MRSTFT_RESIDUAL") == "1"))
            if getattr(self, "reported_cpu_residual", False) is False and os.environ.get("PARANAM_FAST_CPU_MRSTFT_RESIDUAL") == "1":
                print(f"Fast CPU MRSTFT residual FFT: {'active' if all(state.residual for state in self.spectral) else 'unavailable; direct FFT fallback'}", flush=True)
                self.reported_cpu_residual = True
            return self.spectral[:count]
        if not self.spectral and not has_native_mrstft():
            if not getattr(self, "warned_mrstft", False):
                print("WARNING: the Fast CPU library predates the native MRSTFT; using NumPy. "
                      "Rebuild it with packaging/build_fast_cpu.py.", flush=True)
                self.warned_mrstft = True
            return None
        if getattr(self, "spectral_cache", None) is None:
            self.spectral_cache = SpectralCache(spectral_cache_budget())
        while len(self.spectral) < count:
            self.spectral.append(Spectral(self.frames, choice == "native-pffft",
                                          getattr(self, "mrstft_floor_dbfs", -300.0), cache=self.spectral_cache,
                                          residual=os.environ.get("PARANAM_FAST_CPU_MRSTFT_RESIDUAL") == "1"))
        if getattr(self, "reported_cpu_residual", False) is False and os.environ.get("PARANAM_FAST_CPU_MRSTFT_RESIDUAL") == "1":
            print(f"Fast CPU MRSTFT residual FFT: {'active' if all(state.residual for state in self.spectral) else 'unavailable; direct FFT fallback'}", flush=True)
            self.reported_cpu_residual = True
        return self.spectral[:count]

    def window_groups(self, samples, targets, pool, max_pairs=None, *, gpu=False):
        """Consecutive views of one capture with identical conditioned weights.

        Only combine within one optimizer step, never across captures, and
        retain the original independent loss boundaries.
        """
        groups = [(i,) for i in range(len(samples))]
        mode = gpu_reuse_mode() if gpu else os.environ.get("PARANAM_FAST_CPU_REUSE_ACTIVATIONS", "auto")
        reuse = mode == "1" or (mode == "auto" and (gpu or getattr(self,"_cpu_reuse",True)))
        if (reuse
                and not getattr(self, "deterministic", False)
                and not getattr(self.model, "ir_taps", 0) and self.frames <= 8192):
            pointers = {x.ctypes.data: i for i, x in enumerate(samples)
                        if x.ndim == 1 and x.flags.c_contiguous
                        and len(x) == self.frames+6346 and x.dtype == np.float32
                        and len(targets[i]) == self.frames}
            used = set()
            grouped = []
            merged = 0
            for i, x in enumerate(samples):
                if i in used:
                    continue
                j = pointers.get(x.ctypes.data+self.frames*4)
                if ((max_pairs is None or merged < max_pairs) and j is not None and j != i and j not in used
                        and x.ctypes.data in pointers and np.shares_memory(x, samples[j])):
                    grouped.append((i,j))
                    used.add(j)
                    merged += 1
                else:
                    grouped.append((i,))
                used.add(i)
            # If coalescing leaves insufficient tasks, use the normal path.
            if gpu or len(grouped)*len(self.active_sides) >= min(len(samples)*len(self.active_sides),
                                                           getattr(pool, "_max_workers", 1)):
                groups = grouped
        return groups

    def native_window_pool(self, kernels, workers):
        if getattr(self, "deterministic", False):
            return None
        from .gpugrad_model import NativeCpuPool
        native = getattr(self, "_native_window_workers", None)
        if native is not None and (native.workers != workers or not native.accepts(kernels)):
            native.close()
            native = None
        if native is None:
            native = NativeCpuPool.try_create(kernels, workers)
        self._native_window_workers = native
        return native

    def joined_batch_kernels(self, count):
        """Keep at most two additional double-window acoustic states."""
        if not hasattr(self, "joined_batch"):
            self.joined_batch = []
        while len(self.joined_batch) < count:
            self.joined_batch.append([self.kernel(c, 2*self.frames, scale)
                                      if side in self.active_sides else None
                                      for side, (c, scale) in enumerate(zip(
                                          getattr(self.model, "channels", (3,8)), self.model.scales))])
        return self.joined_batch[:count]

    def cpu_mse_gradients(self, weights, samples, targets, mse_multiplier, pool):
        """Schedule independent Full/Lite windows largest first, reduce in input order."""
        groups = self.window_groups(samples, targets, pool)
        tasks = [(side, indices) for side in (1, 0) if side in self.active_sides for indices in groups]

        def prepare(task):
            side, indices = task
            i = indices[0]
            x, target = samples[i], targets[i]
            if len(indices) == 2:
                j = indices[1]
                x = np.concatenate((x, samples[j][-self.frames:]))
                target = np.concatenate((target, targets[j]))
            return side, x, target

        def gradient(task):
            side, x, target = prepare(task)
            size = len(target)
            kernel = self.window_kernel(side, size)
            if hasattr(kernel, "mse"):
                return kernel.mse(weights[side], x, target, mse_multiplier)
            error = (kernel.forward(weights[side], x)-target)*(2*mse_multiplier/size)
            return kernel.backward(error)

        outputs = None
        if (not getattr(self, "deterministic", False) and not getattr(self.model, "ir_taps", 0)
                and not getattr(self, "_native_mse_unavailable", False) and cpugrad_cpu_selected()):
            from .gpugrad_model import NativeCpuPool
            workers = getattr(pool, "_max_workers", 1)
            native = getattr(self, "_native_window_workers", None)
            if native is None or native.workers != workers or not native.lib.has("pnam_cpu_pool_mse"):
                if native is not None:
                    native.close()
                native = NativeCpuPool.try_create_for_cpu(workers)
                self._native_window_workers = native
            if native is not None:
                # The worker caches a graph per geometry; memory stays bounded
                # by worker count, rather than one handle per MSE window.
                operands = [prepare(task) for task in tasks]
                channels = getattr(self.model, "channels", (3,8))
                try:
                    outputs = native.mse([channels[side] for side,_,_ in operands],
                                         [self.model.scales[side] for side,_,_ in operands],
                                         [weights[side] for side,_,_ in operands],
                                         [x for _,x,_ in operands], [y for _,_,y in operands],
                                         getattr(self.model, "activation", "LeakyReLU"), mse_multiplier)
                except (RuntimeError, ValueError, MemoryError) as error:
                    self._native_mse_unavailable = True
                    native.close()
                    self._native_window_workers = None
                    print(f"Native CPU MSE dispatch unavailable ({error}); using compatibility path", flush=True)
        by_side = [[], []]
        for (side, indices), grad in zip(tasks, outputs if outputs is not None else pool.map(gradient, tasks)):
            by_side[side].append(grad if len(indices) == 1 else grad*len(indices))
        if all(len(indices) == 1 for indices in groups):
            return [np.mean(by_side[i], axis=0) if by_side[i] else np.zeros_like(weights[i]) for i in range(2)]
        return [np.sum(by_side[i], axis=0)/len(samples) if by_side[i] else np.zeros_like(weights[i]) for i in range(2)]

    def _matching_gpu(self, frames, batch, *, spectral=False):
        """One auxiliary shape, configured with the original arithmetic."""
        original = self.gpu
        devices = original.devices or [original.device_index]
        if batch < len(devices):
            devices = devices[:1]
        if getattr(original, "backend", None) == "cpugrad":
            from .gpugrad_model import GpugradPair
            candidate = GpugradPair(
                frames, batch, original.scales, self.active_sides, devices,
                activation=original.activation, channels=original.channels,
                half=original.half, deterministic=original.deterministic,
                floor_dbfs=self.mrstft_floor_dbfs,
                spectral_convergence=self.mrstft_spectral_convergence,
                library=original.lib, workload=original.workload)
            if any(engine.storage16 != original._side_engines(side)[0].storage16
                   for side in self.active_sides for engine in candidate._side_engines(side)):
                candidate.close()
                raise RuntimeError("Auxiliary cpugrad engine precision differs")
            return candidate
        flags = [e.precision_flags for side in self.active_sides for e in original._side_engines(side)]
        if (not flags or any(f is None for f in flags) or len({f & 4 for f in flags}) != 1
                or any(len({e.precision_flags for e in original._side_engines(side)}) != 1
                       for side in self.active_sides)):
            raise RuntimeError("Auxiliary Vulkan engine requires matching precision")
        wanted = {"PARANAM_VULKAN_FP16": "1" if flags[0] & 4 else "0",
                  "PARANAM_VULKAN_PACKED": "3" if any(f & 32 for f in flags) else
                                          "2" if any(f & 8 for f in flags) else "0",
                  "PARANAM_VULKAN_COOP": "1" if any(f & 16 for f in flags) else "0"}
        saved = {k: os.environ.get(k) for k in wanted}
        from .vulkan_model import VulkanPair
        os.environ.update(wanted)
        try:
            candidate = VulkanPair(frames, batch, original.scales, self.active_sides,
                                   devices, original.activation, channels=original.channels)
            if spectral:
                candidate.attach_spectral(self.mrstft_floor_dbfs)
        finally:
            for k,v in saved.items():
                if v is None:
                    os.environ.pop(k,None)
                else:
                    os.environ[k]=v
        if any(e.precision_flags != original._side_engines(side)[0].precision_flags
               for side in self.active_sides for e in candidate._side_engines(side)):
            raise RuntimeError("Auxiliary Vulkan engine precision differs")
        return candidate

    def _joined_vulkan(self, samples, targets, pool):
        if not gpu_capability(self.gpu, "joined") or not gpu_reuse_enabled(self.gpu):
            return None
        cpugrad = getattr(self.gpu, "backend", None) == "cpugrad"
        if getattr(self, "_joined_gpu_unavailable", False):
            return None
        windows = self.window_groups(samples, targets, pool, gpu=True)
        groups = [group for group in windows if len(group) == 2]
        singles = [group[0] for group in windows if len(group) == 1]
        if not groups or (not cpugrad and (len(groups) < 2 or singles)):
            return None
        if len(groups) < len(self.gpu.devices or [self.gpu.device_index]):
            return None
        try:
            if getattr(self, "_joined_gpu", None) is None or self._joined_gpu.batch != len(groups):
                self._joined_gpu = None
                self._joined_gpu = self._matching_gpu(self.frames*2, len(groups))
            x = [np.concatenate((samples[i], samples[j][-self.frames:])) for i,j in groups]
            return self._joined_gpu, groups, x, singles
        except (RuntimeError, MemoryError, OSError):
            self._joined_gpu = None
            self._joined_gpu_unavailable = True
            return None

    def _joined_vulkan_mse(self, weights, samples, targets, multiplier, pool):
        """Same MSE objective on two adjacent windows sharing causal state."""
        if getattr(self,"_joined_mse_rejected",False):
            return None
        joined = self._joined_vulkan(samples, targets, pool)
        if joined is None:
            return None
        pair, groups, x, singles = joined
        y = np.stack([np.concatenate((targets[i],targets[j])) for i,j in groups])
        joined_weights = self._joined_weights(weights, groups)
        try:
            def joined_step():
                if not singles:
                    return pair.mse_step(joined_weights, x, y, multiplier)
                short = self.gpu._partial_pair(len(singles))
                if short is None:
                    return None
                ordinary = [samples[i] for i in singles]
                solo_weights = self._joined_weights(weights, [(i,) for i in singles])
                a = pair.mse_step(joined_weights, x, y, multiplier * (2 * len(groups) / len(samples)))
                b = short.mse_step(solo_weights, ordinary, np.asarray(targets)[singles],
                                   multiplier * (len(singles) / len(samples)))
                if a is None or b is None:
                    return None
                return [a[i] + b[i] if i in self.active_sides else None for i in range(2)]

            result = joined_step()
            if result is None:
                self._joined_mse_rejected=True
                self._joined_gpu=None
            return result
        except (RuntimeError, MemoryError):
            self._joined_gpu = None
            self._joined_gpu_unavailable = True
            return None

    def joined_vulkan_gradients(self, weights, samples, targets, pool, loss):
        """Reuse acoustic work but evaluate each loss on its original window.

        Particularly important for pre-emphasis, level ESR and STFT reflection
        padding, whose boundaries must never cross adjacent windows.
        """
        if getattr(self,"_joined_spectral_rejected",False):
            return None
        joined = self._joined_vulkan(samples, targets, pool)
        if joined is None:
            return None
        pair, groups, x, singles = joined
        order = np.asarray(groups).ravel()
        joined_weights = self._joined_weights(weights, groups)
        def original_loss(side, prediction):
            pred = np.empty_like(targets)
            pred[order] = prediction.reshape(len(order), self.frames)
            gradient = loss(side, pred)
            return np.ascontiguousarray(gradient[order].reshape(len(groups), 2*self.frames))
        try:
            def joined_step():
                if not singles:
                    return pair.step(joined_weights,x,original_loss,summed=True)
                short = self.gpu._partial_pair(len(singles))
                if short is None:
                    return None
                solo_weights = self._joined_weights(weights, [(i,) for i in singles])
                a = pair.forward(joined_weights, x)
                b = short.forward(solo_weights, [samples[i] for i in singles])
                joined_error, solo_error = [None, None], [None, None]
                for side in self.active_sides:
                    pred = np.empty_like(targets)
                    pred[order] = a[side].reshape(len(order), self.frames)
                    pred[singles] = b[side]
                    gradient = loss(side, pred)
                    joined_error[side] = gradient[order].reshape(len(groups), 2*self.frames)
                    solo_error[side] = gradient[singles]
                ga = pair.backward(joined_error, summed=True)
                gb = short.backward(solo_error, summed=True)
                return [ga[side] + gb[side] if side in self.active_sides else None
                        for side in range(2)]

            result = joined_step()
            if result is None:
                self._joined_spectral_rejected=True
                self._joined_gpu=None
            return result
        except (RuntimeError, MemoryError):
            self._joined_gpu = None
            self._joined_gpu_unavailable = True
            return None

    @staticmethod
    def _joined_weights(weights, groups):
        """Use each joined pair's first conditioned vector (controls match)."""
        result = list(weights)
        for side, value in enumerate(weights):
            if value is None:
                continue
            rows = np.asarray(value)
            if rows.ndim > 1:
                result[side] = np.ascontiguousarray(rows[[pair[0] for pair in groups]])
        return result

    def partial_vulkan_step(self, weights, samples, targets, coefficients):
        """Keep both waveform and spectral loss on GPU for short batches."""
        if not gpu_capability(self.gpu, "partial_step"):
            return None
        if not getattr(self, "mrstft_spectral_convergence", True):
            return None  # legacy GPU spectral always includes convergence
        count = len(samples)
        if getattr(self.model, "ir_taps", 0) or getattr(self, "_partial_gpu_unavailable", False):
            return None
        try:
            if getattr(self, "_partial_gpu", None) is None or self._partial_gpu.batch != count:
                self._partial_gpu = None
                self._partial_gpu = self._matching_gpu(self.frames, count, spectral=True)
            pair = self._partial_gpu
            if pair.split_submit:
                return pair.step_split(weights, samples, targets, coefficients)
            if pair.single_submit:
                return pair.step_single(weights, samples, targets, coefficients)
        except (RuntimeError, MemoryError, OSError):
            self._partial_gpu = None
            self._partial_gpu_unavailable = True
        return None

    def gpu_mse_gradients(self, weights, samples, targets, mse_multiplier, pool, offsets=None):
        """Mean MSE gradient of a batch per side, as audio.window(..., True) averaged over windows."""
        if (offsets is not None and getattr(self.gpu, "backend", None) == "cpugrad"
                and not self.model.ir_taps and all(np.ndim(weights[s]) == 1 for s in self.active_sides)):
            coefficients = np.zeros((len(samples), 8), np.float32)
            coefficients[:, 0] = 2 * mse_multiplier / (len(samples) * targets.shape[1])
            coefficients[:, 6] = 1.
            fused = self.gpu.step_resident(weights, offsets, coefficients)
            return [fused[s] if s in self.active_sides else np.zeros_like(weights[s])
                    for s in range(2)]
        fused = self._joined_vulkan_mse(weights, samples, targets, mse_multiplier, pool)
        if fused is None:
            fused = (self.gpu.mse_step(weights, samples, targets, mse_multiplier)
                     if hasattr(self.gpu, "mse_step") else None)
        if fused is not None:
            return [fused[side] if side in self.active_sides else np.zeros_like(weights[side])
                    for side in range(2)]
        outputs = self.gpu.forward(weights, samples, pool)
        errors = [None, None]
        for side in self.active_sides:
            diff = outputs[side][:len(samples)] - targets
            errors[side] = diff * (2*mse_multiplier/targets.shape[1])
        grads = self.gpu.backward(errors, pool, summed=True)
        return [grads[side] / len(samples) if side in self.active_sides else np.zeros_like(weights[side])
                for side in range(2)]

    def gpu_errors(self, jobs):
        """Squared errors [Lite, Full] of each (weights, x, target) window, as audio.window(..., False)."""
        weights = [np.stack([w[side] for w, _, _ in jobs]) if side in self.active_sides else None
                   for side in range(2)]
        return list(self.gpu.errors(weights, [x for _, x, _ in jobs], [t for _, _, t in jobs]))

    def window_kernel(self, side, size):
        cache = getattr(self.local, "kernels", None)
        if cache is None:
            self.local.kernels = cache = {}
        # Bound memory when the last validation window has a different length.
        if size not in cache:
            if len(cache) >= 2:
                cache.pop(next(n for n in cache if n != self.frames))
            cache[size] = [None, None]
        if cache[size][side] is None:
            cache[size][side] = self.kernel(getattr(self.model, "channels", (3, 8))[side], size, self.model.scales[side])
        return cache[size][side]

    def window(self, weights, x, target, train, output_gradient=None, mse_multiplier=1.):
        size = len(target)
        result = []
        for i, w in enumerate(weights):
            if i not in self.active_sides:
                result.append(None)
                continue
            k = self.window_kernel(i, size)
            if train and output_gradient is None and hasattr(k, "mse"):
                result.append(k.mse(w, x, target, mse_multiplier))
                continue
            prediction = k.forward(w, x)
            if train is None:
                result.append(prediction)
                continue
            if output_gradient is not None:
                result.append(k.backward(output_gradient[i]))
                continue
            diff = prediction - target
            result.append(k.backward(diff * (2*mse_multiplier/size)) if train else float(np.sum(diff**2, dtype=np.float64)))
        if len(self.active_sides) == 1:
            selected = self.active_sides[0]
            other = 1 - selected
            result[other] = (np.zeros_like(weights[other]) if train or output_gradient is not None else result[selected])
        return result


class _Done:
    """An already computed window result, read like a Future."""
    def __init__(self, value):
        self.value = value

    def result(self):
        return self.value

    def cancel(self):
        return False


def active_adam_views(params, inactive_spans):
    """Exclude structurally disconnected static weights from Adam and decay."""
    if len(inactive_spans) != len(params):
        raise ValueError("Invalid inactive Adam layout")
    views = []
    for i, (p, spans) in enumerate(zip(params, inactive_spans)):
        if p.ndim != 1:
            raise ValueError("Inactive Adam layout requires flat static vectors")
        offset = 0
        for start, end in spans:
            if not offset <= start < end <= p.size:
                raise ValueError("Invalid inactive Adam span")
            if offset < start:
                views.append((i, slice(offset, start)))
            offset = end
        if offset < p.size:
            views.append((i, slice(offset, p.size)))
    return views


_adam = None


def native_adam():
    """The Fast CPU library's single-pass Adam, or None (no library, an older one, or PARANAM_NATIVE_ADAM=0)."""
    global _adam
    if _adam is None:
        _adam = False
        if os.environ.get("PARANAM_NATIVE_ADAM", "1") != "0":
            from . import gpugrad_model
            _adam = gpugrad_model.adam_update() or False
            if _adam:
                return _adam
        from . import fast_cpu_model
        if os.environ.get("PARANAM_NATIVE_ADAM", "1") != "0" and fast_cpu_model.available():
            lib = ctypes.CDLL(str(fast_cpu_model.library_path().resolve()))
            if hasattr(lib, "adam_update"):
                # Raw pointers: optimize() checks dtype, shape and layout itself (ndpointer costs ~9 us a call).
                lib.adam_update.argtypes = [ctypes.c_void_p]*4 + [ctypes.c_size_t, ctypes.c_double,
                                            ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float,
                                            ctypes.c_float, ctypes.c_float]
                lib.adam_update.restype = None
                _adam = lib.adam_update
    return _adam or None


def _native_ready(w, g, m, v):
    return all(a.dtype == np.float32 and a.flags.c_contiguous for a in (w, g, m, v)) and \
        all(a.flags.writeable for a in (w, m, v)) and w.shape == g.shape == m.shape == v.shape


def optimize(params, gradients, moments, step, rates, optimizer, clip, *, validate=True, active_views=None, reference_host=False, native_grouped=False):
    if active_views is not None:
        # Basic slices are views, so optimizer writes update the checkpoint
        # vectors directly. Excluded parameters receive neither Adam nor decay.
        params, gradients, moments, rates = (
            [params[i][s] for i, s in active_views],
            [gradients[i][s] for i, s in active_views],
            [(moments[i][0][s], moments[i][1][s]) for i, s in active_views],
            [rates[i] for i, _ in active_views],
        )
    if (reference_host and os.environ.get("PARANAM_CPUGRAD_HOST_EIGEN") != "0"
            and optimizer.get("class") == "Adam" and (clip is None or clip > 0) and params
            and all(_native_ready(w, g, m, v) for w, g, (m, v) in zip(params, gradients, moments))):
        from .gpugrad_model import host_eigen_adam
        if host_eigen_adam(params, gradients, moments, step, rates,
                           optimizer.get("weight_decay", DEFAULT_WEIGHT_DECAY), clip):
            return
    if (native_grouped and params and
            all(_native_ready(w, g, m, v) for w,g,(m,v) in zip(params,gradients,moments))):
        from .gpugrad_model import grouped_host_adam
        if grouped_host_adam(params, gradients, moments, step, rates,
                             optimizer.get("weight_decay", DEFAULT_WEIGHT_DECAY), clip,
                             optimizer.get("class") == "AdamW", validate):
            return
    if validate and not all(np.isfinite(g).all() for g in gradients):
        raise ValueError("Nonfinite native training gradient")
    factor = None
    if clip is not None:
        norm = np.sqrt(sum(np.sum(np.square(g, dtype=np.float64)) for g in gradients))
        factor = min(1.0, clip/(norm+1e-6))
    decay = optimizer.get("weight_decay", DEFAULT_WEIGHT_DECAY)
    adam = native_adam()
    if adam is not None and all(_native_ready(w, g, m, v)
                                for w, g, (m, v) in zip(params, gradients, moments)):
        # Same float operations as below, in one pass per vector (bit for bit; NumPy 2 does the clipped
        # gradient and the moment updates in float64, which the library reproduces).
        wide = factor is not None and np.result_type(gradients[0], factor) == np.float64
        adamw = optimizer.get("class") == "AdamW"
        mode = 2 if adamw else 1 if decay else 0
        bias2 = 1-0.999**step
        for w, g, (m, v), lr in zip(params, gradients, moments, rates):
            adam(w.ctypes.data, g.ctypes.data, m.ctypes.data, v.ctypes.data, w.size,
                 1.0 if factor is None else float(factor), int(wide), mode,
                 decay, 1-lr*decay, lr / (1-0.9**step), bias2)
        return
    if factor is not None:
        gradients = [g*factor for g in gradients]
    for w, g, (m, v), lr in zip(params, gradients, moments, rates):
        if optimizer.get("class") == "AdamW":
            w *= 1-lr*decay
        elif decay:
            g = g + decay*w
        m *= 0.9
        m += 0.1*g
        v *= 0.999
        v += 0.001*g*g
        w -= (lr / (1-0.9**step))*m / (np.sqrt(v/(1-0.999**step)) + 1e-8)


_cpu_spectral_lock = threading.Lock()


def prepare_training_batch(windows, train, context, frames, batch, *, gpu, gpu_spectral, hyper_data,
                           device_hyper, resident_data, use_recipe, modern, waveform,
                           spectral_weight, synthetic_indices, learning, energies, scales,
                           spectral_scales, reduction, device_waveform=False,
                           defer_resident_targets=False):
    """Prepare immutable inputs for one batch without touching model or device state.

    Only this host work may overlap a preceding GPU step. All weights, gradients,
    GPU mappings and Adam state remain ordered on the training consumer.
    """
    index = windows[0][0]
    x, y, p = train[index]
    synthetic = index in synthetic_indices
    count = len(windows)
    mse = modern and (waveform == "mse" or synthetic) and (not spectral_weight or synthetic)
    hyper = bool(device_hyper and use_recipe and count == batch and
                 ((spectral_weight and not synthetic) or (device_waveform and (mse or not spectral_weight))))
    fused = bool(gpu is not None and gpu_spectral and use_recipe and spectral_weight and count == batch
                 and not mse and (gpu.single_submit or gpu.split_submit))
    offsets = None
    data = hyper_data if hyper else resident_data
    cpugrad = getattr(gpu, "backend", None) == "cpugrad"
    if data is not None and (hyper or ((cpugrad or use_recipe) and not synthetic and count == batch)):
        from .gpugrad_model import cache_offsets
        offsets = cache_offsets(data, index, windows, context)
    # The packed resident loss reads the actual samples from VRAM. For dual
    # file ESR its coefficients depend only on geometry and file energies.
    # Retain views for the rare CPU/streaming fallback, rather than copying the
    # entire target batch on every resident step.
    lazy_targets = bool(defer_resident_targets and cpugrad and fused and not hyper
                        and offsets is not None and waveform == "dual_file_esr"
                        and getattr(gpu, "spectral_on_device", False)
                        and hasattr(gpu, "step_resident"))
    # HyperA2's resident path only needs target values for level-dependent losses.
    if lazy_targets:
        targets = [y[pos+context:pos+context+frames] for _, pos in windows]
    elif hyper and offsets is not None and waveform not in ("segment_esr", "dual_file_esr_level"):
        targets = np.broadcast_to(np.float32(0), (count, frames))
    else:
        targets = np.stack([y[pos+context:pos+context+frames] for _, pos in windows])
    coefficients = None
    if hyper or fused:
        coeff_target = np.broadcast_to(np.float32(0), (count, frames)) if lazy_targets else targets
        coefficients = waveform_coefficients(coeff_target, learning, energies[index], synthetic, scales[index])
        if not synthetic:
            coefficients[:, 3] = spectral_weight*spectral_scales[index]
        coefficients[:, 6] = reduction
    samples = [x[pos:pos+frames+context] for _, pos in windows]
    if offsets is None and (hyper or fused) and data is not None:
        from .gpugrad_model import rounded_audio, resident_audio_dtype
        dtype = resident_audio_dtype(gpu)
        samples, targets = rounded_audio(samples, dtype), rounded_audio(targets, dtype)
    # For streamed GPU batches, this is the second host buffer: pack on the
    # producer rather than copying on the submission thread. Short final batches
    # still use the existing padding path.
    positions = {pos for _,pos in windows}
    available_pairs = sum(pos + frames in positions for pos in positions)
    potentially_joined = (not hyper and gpu_capability(gpu, "joined", default=False)
                          and len(positions) == count
                          and gpu_reuse_enabled(gpu)
                          and (available_pairs > 0 if cpugrad else
                               count % 2 == 0 and all(pos+frames in positions or pos-frames in positions
                                                      for pos in positions)))
    if gpu is not None and offsets is None and not potentially_joined:
        samples = np.ascontiguousarray(samples, dtype=np.float32)
    return index, p, samples, targets, offsets, coefficients, hyper


def parametric_gradients(pool, audio, weights, samples, targets, settings, energies,
                         synthetic, mse_scale, spectral_weight, reduction, spectral_scale=1.,
                         timer=PhaseTimer(False), device_offsets=None, round_streamed_audio=False,
                         prepared_coefficients=None):
    count = len(samples)
    if (device_offsets is not None and spectral_weight and
            (audio.gpu_spectral is None or not getattr(audio.gpu, "spectral_on_device", True))):
        device_offsets = None
    if (device_offsets is not None and audio.gpu is not None
            and any(np.ndim(weights[s]) != 1 for s in audio.active_sides)):
        device_offsets = None
    # A deferred target is used only by the resident dual-file ESR path.
    # Materialize before any non-resident loss consumes sample values.
    if isinstance(targets, list) and device_offsets is None:
        targets = np.stack(targets)
    def report_mrstft_route(route):
        if not (spectral_weight and not synthetic and audio.gpu is not None):
            return
        routes = getattr(audio, "_reported_mrstft_routes", None)
        if routes is None:
            routes = audio._reported_mrstft_routes = set()
        if route not in routes:
            routes.add(route)
            print(f"Training MRSTFT path: {route}", flush=True)

    def side_loss(side, pred):
        spectral_job = None
        if spectral_weight and not synthetic and (count == audio.gpu.batch
                or hasattr(audio.gpu, "partial_spectral")):
            spectral_job = audio.gpu.start_spectral(side, pred, targets)
        gradient = waveform_gradient(pred, targets, settings, energies, synthetic, mse_scale)
        if spectral_weight and not synthetic:
            spectral = None
            if spectral_job is not None:
                try:
                    spectral = spectral_job.result()
                except (RuntimeError, MemoryError):
                    if count == audio.gpu.batch:
                        raise
            if spectral is None:  # allocation/driver fallback for partial batches
                with _cpu_spectral_lock:
                    spectral = spectral_gradient(pred, targets, pool.map, audio.spectral_states(count), floor_dbfs=audio.mrstft_floor_dbfs,
                                          spectral_convergence=getattr(audio, "mrstft_spectral_convergence", True))
            gradient += spectral_weight*spectral_scale*spectral
        return gradient * reduction
    if (audio.gpu is not None and audio.gpu_spectral is not None and spectral_weight
            and not synthetic and 0 < count <= audio.gpu.batch and device_offsets is None
            and not round_streamed_audio and hasattr(audio.gpu, "spectral_step")):
        coefficients = prepared_coefficients
        if coefficients is None:
            coefficients = waveform_coefficients(targets, settings, energies, synthetic, mse_scale)
            coefficients[:, 3] = spectral_weight * spectral_scale
            coefficients[:, 6] = reduction
        with timer("cpugrad GPU spectral step"):
            result = audio.gpu.spectral_step(weights, samples, targets, coefficients)
        if result is not None:
            report_mrstft_route("fused GPU")
            return [result[i] if i in audio.active_sides else np.zeros_like(weights[i]) for i in range(2)]
    if (synthetic and audio.gpu is not None and device_offsets is None
            and hasattr(audio.gpu, "waveform_step")):
        coefficients = waveform_coefficients(targets, settings, energies, True, mse_scale)
        coefficients[:, 6] = reduction
        with timer("native mute waveform step"):
            result = audio.gpu.waveform_step(weights, samples, targets, coefficients)
        if result is not None:
            return [result[i] if i in audio.active_sides else np.zeros_like(weights[i]) for i in range(2)]
    if (audio.gpu is not None and audio.gpu_spectral is not None and device_offsets is None
            and gpu_capability(audio.gpu, "joined")
            and not round_streamed_audio and hasattr(audio, "joined_vulkan_gradients")
            and isinstance(samples,list)
            and gpu_reuse_enabled(audio.gpu)):
        with timer("vulkan joined windows"):
            joined = audio.joined_vulkan_gradients(weights, samples, targets, pool, side_loss)
        if joined is not None:
            report_mrstft_route("separate FFT with activation reuse")
            return [joined[i] if i in audio.active_sides else np.zeros_like(weights[i]) for i in range(2)]
    if (audio.gpu is not None and not synthetic and not spectral_weight
            and hasattr(audio.gpu, "waveform_step") and device_offsets is None):
        coefficients = waveform_coefficients(targets, settings, energies, synthetic, mse_scale)
        coefficients[:, 6] = reduction
        with timer("vulkan waveform step"):
            result = audio.gpu.waveform_step(weights, samples, targets, coefficients)
        if result is not None:
            return [result[i] if i in audio.active_sides else np.zeros_like(weights[i]) for i in range(2)]
    if (audio.gpu is not None and device_offsets is not None and not synthetic
            and count == audio.gpu.batch and hasattr(audio.gpu, "step_resident")):
        coefficients = prepared_coefficients
        if coefficients is None:
            coefficients = waveform_coefficients(targets, settings, energies, synthetic, mse_scale)
            coefficients[:, 3] = spectral_weight * spectral_scale
            coefficients[:, 6] = reduction
        if all(np.all(coefficients[:, field] == coefficients[0, field])
               for field in (0, 1, 2, 3, 4, 6)):
            with timer("resident GPU fused step"):
                by_side = audio.gpu.step_resident(weights, device_offsets, coefficients)
            report_mrstft_route("fused GPU with resident audio")
            return [by_side[i] if i in audio.active_sides else np.zeros_like(weights[i]) for i in range(2)]
        device_offsets = None
    if isinstance(targets, list):
        targets = np.stack(targets)
    if (audio.gpu is not None and audio.gpu_spectral is not None and spectral_weight and not synthetic
            and count < audio.gpu.batch and hasattr(audio, "partial_vulkan_step")):
        coefficients = waveform_coefficients(targets, settings, energies, synthetic, mse_scale)
        if not synthetic:
            coefficients[:, 3] = spectral_weight*spectral_scale
        coefficients[:, 6] = reduction
        with timer("vulkan partial fused step"):
            partial = audio.partial_vulkan_step(weights, samples, targets, coefficients)
        if partial is not None:
            report_mrstft_route("fused partial GPU")
            return [partial[i] if i in audio.active_sides else np.zeros_like(weights[i]) for i in range(2)]
    if (audio.gpu is not None and audio.gpu_spectral is not None and spectral_weight and not synthetic
            and (audio.gpu.single_submit or getattr(audio.gpu, "split_submit", False)) and count == audio.gpu.batch):
        coefficients = prepared_coefficients
        if coefficients is None:
            coefficients = waveform_coefficients(targets, settings, energies, synthetic, mse_scale)
            if not synthetic:
                coefficients[:, 3] = spectral_weight*spectral_scale
            coefficients[:, 6] = reduction
        with timer("vulkan step"):
            fused_step = audio.gpu.step_split if getattr(audio.gpu, "split_submit", False) else audio.gpu.step_single
            if device_offsets is not None:
                by_side = audio.gpu.step_resident(weights, device_offsets, coefficients)
            else:
                if round_streamed_audio:
                    from .gpugrad_model import rounded_audio, resident_audio_dtype
                    dtype = resident_audio_dtype(audio.gpu)
                    samples = rounded_audio(samples, dtype)
                    targets = rounded_audio(targets, dtype)
                by_side = fused_step(weights, samples, targets, coefficients)
        if by_side is not None:
            report_mrstft_route("fused GPU")
            return [by_side[i] if i in audio.active_sides else np.zeros_like(weights[i]) for i in range(2)]
    if audio.gpu is not None and audio.gpu_spectral is not None:
        report_mrstft_route("separate GPU or CPU FFT")
        with timer("vulkan step"):
            by_side = audio.gpu.step(weights, samples, side_loss, summed=True)
        return [by_side[i] if i in audio.active_sides else np.zeros_like(weights[i]) for i in range(2)]
    report_mrstft_route("CPU FFT")
    # Upstream static training keeps a complete independent window on one
    # worker. For log-MRSTFT without global convergence, no batch-wide
    # forward/loss barrier is necessary. Preserve the existing joined,
    # deterministic and multi-side paths.
    if (audio.gpu is None and getattr(getattr(audio, "model", None), "static", False)
            and len(audio.active_sides) == 1 and count and spectral_weight and not synthetic
            and settings.get("waveform_loss", "mse") == "mse"
            and not getattr(audio, "mrstft_spectral_convergence", True)
            and not getattr(audio, "deterministic", False)
            and os.environ.get("PARANAM_FAST_CPU_REUSE_ACTIVATIONS", "auto") == "0"):
        states = audio.spectral_states(count)
        if states is not None:
            side = audio.active_sides[0]
            sizes = count * states[0].counts
            frames = len(targets[0])
            waveform_scale = 2*mse_batch_scale(settings, energies, synthetic, mse_scale)/(count*frames)
            def window_step(i):
                kernel = audio.window_kernel(side, frames)
                pred = kernel.forward(weights[side], samples[i])
                gradient = (pred - targets[i]) * waveform_scale
                state = states[i]
                norms = np.sqrt(state.forward(pred, targets[i]))
                norms[0::2] = 0.
                spectral = np.zeros(frames, np.float32)
                state.backward(norms, sizes, spectral)
                spectral /= len(sizes)
                gradient += spectral_weight*spectral_scale*spectral
                return kernel.backward(np.ascontiguousarray(gradient * reduction))
            with timer("native complete window"):
                summed = np.sum(list(pool.map(window_step, range(count))), axis=0)
            return [summed if i == side else np.zeros_like(weights[i]) for i in range(2)]
    groups = [(i,) for i in range(count)]
    group_kernels = None
    if audio.gpu is None:
        kernels = audio.batch_kernels(count)
        if hasattr(audio, "window_groups"):
            try:
                groups = audio.window_groups(samples, targets, pool, max_pairs=2)
                joined = iter(audio.joined_batch_kernels(sum(len(g)==2 for g in groups)))
                group_kernels = [next(joined) if len(g)==2 else kernels[g[0]] for g in groups]
            except (RuntimeError, MemoryError):
                groups = [(i,) for i in range(count)]
        if group_kernels is None:
            group_kernels = kernels
    tasks = [(group, side) for side in (1,0) if side in audio.active_sides for group in range(len(groups))]

    native_pool = None
    task_kernels = None
    if groups and audio.gpu is None and hasattr(audio, "native_window_pool"):
        task_kernels = [group_kernels[group][side] for group, side in tasks]
        native_pool = audio.native_window_pool(task_kernels, getattr(pool, "_max_workers", 1))

    def input_for(group):
        indices = groups[group]
        x = samples[indices[0]]
        if len(indices)==2:
            x = np.concatenate((x, samples[indices[1]][-len(targets[indices[1]]):]))
        return x

    def predict(task):
        group, side = task
        return group_kernels[group][side].forward(weights[side], input_for(group))

    with timer("native forward"):
        predictions = np.empty((count, 2, len(targets[0])), np.float32)
        if audio.gpu is not None:
            for side, output in enumerate(audio.gpu.forward(weights, samples, pool)):
                if output is not None:
                    predictions[:, side] = output[:count]
        else:
            outputs = (native_pool.run(task_kernels, [input_for(g) for g, _ in tasks],
                                       [weights[side] for _, side in tasks])
                       if native_pool is not None else pool.map(predict, tasks))
            for (g, side), output in zip(tasks, outputs):
                # Preserve waveform, ESR and spectral normalization on the
                # ORIGINAL windows, not the longer joined acoustic stream.
                predictions[list(groups[g]), side] = output.reshape(len(groups[g]), -1)
    gradients = np.empty_like(predictions)
    native_coefficients = None
    if native_pool is not None and native_pool.lib.has("pnam_cpu_pool_loss"):
        native_coefficients = waveform_coefficients(targets, settings, energies, synthetic, mse_scale)
        if spectral_weight and not synthetic:
            native_coefficients[:,3] = spectral_weight*spectral_scale
        native_coefficients[:,6] = reduction
    for i in audio.active_sides:
        pred = predictions[:, i].copy()
        if native_coefficients is not None:
            states = audio.spectral_states(count) if spectral_weight and not synthetic else None
            with timer("native loss"):
                gradient = native_pool.loss(pred, targets, native_coefficients, states,
                                            getattr(audio, "mrstft_spectral_convergence", True))
            if gradient is not None:
                gradients[:,i] = gradient
                continue
        with timer("loss waveform"):
            gradient = waveform_gradient(pred, targets, settings, energies, synthetic, mse_scale)
        if spectral_weight and not synthetic:
            with timer("loss mrstft"):
                if audio.gpu_spectral is not None and count == audio.gpu_spectral.batch:
                    spectral = audio.gpu_spectral.gradient(pred, targets)
                else:
                    spectral = spectral_gradient(pred, targets, pool.map, audio.spectral_states(count), floor_dbfs=audio.mrstft_floor_dbfs,
                                          spectral_convergence=getattr(audio, "mrstft_spectral_convergence", True))
                gradient += spectral_weight*spectral_scale*spectral
        gradients[:, i] = gradient * reduction

    def error_for(g, side):
        return np.ascontiguousarray(gradients[list(groups[g]), side]).ravel()

    def backward(task):
        g, side = task
        return group_kernels[g][side].backward(error_for(g, side))

    with timer("native backward"):
        if audio.gpu is not None:
            by_side = audio.gpu.backward([gradients[:, 0], gradients[:, 1]], pool, summed=True)
            return [by_side[i] if i in audio.active_sides else np.zeros_like(weights[i]) for i in range(2)]
        else:
            by_side = [[None]*len(groups), [None]*len(groups)]
            outputs = (native_pool.run(task_kernels, [error_for(g, side) for g, side in tasks])
                       if native_pool is not None else pool.map(backward, tasks))
            for (i, side), result in zip(tasks, outputs):
                by_side[side][i] = result
    # Joined backward already sums both original windows; no extra scaling.
    # Deterministic training retains the original independent-window order.
    return [np.sum(by_side[i], axis=0) if i in audio.active_sides else np.zeros_like(weights[i]) for i in range(2)]


def available_cpu_workers():
    """Use physical cores and affinity instead of an arbitrary eight-thread cap."""
    logical = os.cpu_count() or 1
    try:
        logical = min(logical, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        pass
    try:
        import psutil
        physical = psutil.cpu_count(logical=False) or logical
    except (ImportError, OSError):
        physical = logical
    return max(1, min(logical, physical))


def effective_native_options(options, batch, deterministic, *, vulkan=False):
    """Freeze GUI settings per job; explicit developer env overrides remain supported."""
    from .fast_cpu_options import FAST_CPU_DEFAULTS, FAST_CPU_MRSTFT_CHOICES

    backend = os.environ.get("PARANAM_FAST_CPU_MRSTFT", options.get("fast_cpu_mrstft", "auto")).lower()
    if backend == "auto" and deterministic:
        backend = "native-audiofft"
    if backend not in FAST_CPU_MRSTFT_CHOICES:
        raise ValueError("Invalid Fast CPU MRSTFT backend")
    requested = options.get("fast_cpu_threads", 0)
    if type(requested) is not int or not 0 <= requested <= 256:
        raise ValueError("Fast CPU training threads must be between 0 and 256")
    # The larger physical-core worker pool is for CPU training only. Vulkan
    # already executes the acoustic kernels on the GPU; keep its previous
    # host-thread budget to avoid oversubscription and driver contention.
    automatic_workers = min(8, batch, os.cpu_count() or 1) if vulkan else min(32, batch, available_cpu_workers())
    workers = 1 if deterministic else requested or automatic_workers
    if not deterministic and os.environ.get("PARANAM_FAST_CPU_THREADS"):
        workers = max(1, int(os.environ["PARANAM_FAST_CPU_THREADS"]))
    profile = options.get("fast_cpu_profile", False)
    if "PARANAM_FAST_CPU_PROFILE" in os.environ:
        profile = os.environ["PARANAM_FAST_CPU_PROFILE"] == "1"
    return backend, workers, profile


def effective_engine(options, device=None, preferences=None):
    """Select the native engine for the four-device model.

    GPU/Kaggle/Colab run the cpugrad GPU engine, CPU the cpugrad CPU
    engine.  Legacy device values (vulkan, fast_cpu, mac drivers, the
    fast_cpu_vulkan flag) map onto those; Automatic resolves to GPU when
    the cpugrad GPU backend is built in, else CPU.  The developer env override
    still wins.
    """
    if device == "auto":
        device = resolve_automatic_device(preferences)
        options = {**options, "fast_cpu_vulkan": False}
    elif device is not None:
        device, _ = canonical_device(device)
    requested = device == "gpu" or device in CLOUD_TRAINING_DEVICES \
        or options.get("fast_cpu_vulkan") is True
    engine = os.environ.get("PARANAM_FAST_CPU_ENGINE", "vulkan" if requested else "cpu").lower()
    if engine not in ("cpu", "vulkan"):
        raise ValueError("PARANAM_FAST_CPU_ENGINE must be cpu or vulkan")
    return engine


class VulkanUnavailable(RuntimeError):
    """A Vulkan device or its buffers could not be initialized."""


@contextmanager
def _requested_mac_driver(device):
    if device not in MAC_VULKAN_DEVICES:
        yield
        return
    if sys.platform != "darwin":
        raise VulkanUnavailable(f"{MAC_VULKAN_DEVICES[device]} is only available on macOS")
    key = "PARANAM_VULKAN_DRIVER"
    previous = os.environ.get(key)
    os.environ[key] = device
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = previous


@contextmanager
def _engine_storage(half, *, force_fp32=False):
    """Preserve developer overrides except when explicitly retrying without unsupported storage."""
    keys = ("PARANAM_VULKAN_FP16", "PARANAM_VULKAN_PACKED")
    previous = {key: os.environ.get(key) for key in keys}
    if force_fp32:
        os.environ.update(dict.fromkeys(keys, "0"))
    elif half:
        os.environ.setdefault(keys[0], "1")
        os.environ.setdefault(keys[1], "auto")
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def live_arithmetic_candidates(pair):
    """Retry conventional arithmetic on the real training step if native
    synthetic tuning selected packed/cooperative arithmetic. Preserve storage,
    and never override explicit developer settings."""
    if any(os.environ.get(k) not in (None, "auto") for k in
           ("PARANAM_VULKAN_PACKED", "PARANAM_VULKAN_COOP")):
        return (False,)
    if any((e.precision_flags or 0) & (8|16|32)
           for side in pair.active_sides for e in pair._side_engines(side)):
        return (True, False)
    return (False,)


def rebalance_training(audio, model, moments, optimizer, clip, train, windows,
                       device_net, device_data, resident_data, spectral_weight, learning, energies, scales,
                       spectral_scales, reduction, synthetic_indices, use_recipe, modern, waveform, *, recheck=False, film_net=None, pool=None, conventional=False, split_gradient=None,
                       probe_batches=None, probe_step=None, probe_rates=None, profile_name=None, submit_mode=None, remaining_batches=None):
    """Only invoked between epochs, after pending Adam has been flushed.
    Construct all replacement data/conditioner arenas before swapping owners,
    compare a real batch including loss/global reduction and preserve old
    engines on allocation failure or a slower/numerically different trial."""
    pair=audio.gpu
    # This branch rebalances cpugrad's native A2 partitions. The retired
    # Vulkan conditioner owns separate replicas and is not part of this path.
    if device_net is not None:
        return None
    sizes=pair.balance_proposal() if pair.devices else None
    if windows is None or (sizes is None and not recheck):
        return None
    if sizes is None and pair.devices:
        sizes=pair.sizes
    from .gpugrad_model import audio_cache_candidates
    def same_coverage(old,new):
        return old is None or (new is not None and
            np.all((np.asarray(old[0])<0)|(np.asarray(new[0])>=0)))
    candidate_net=None
    setup_started=time.perf_counter()
    previous_async=getattr(device_net,"allow_async",False)
    if device_net is not None:
        device_net.allow_async=False  # complete-step trial must return its actual norm
    try:
        candidate=(pair.clone_partition(sizes, conventional=True) if conventional else
                   pair.clone_partition(sizes, split_gradient=split_gradient) if split_gradient is not None else
                   pair.clone_partition(sizes))
        if split_gradient is not None:
            print(f"Vulkan live autotune: complete step with weight-gradient split={int(split_gradient)}",flush=True)
        if conventional:
            print("Vulkan live autotune: comparing conventional FP32 arithmetic with unchanged storage precision",flush=True)
        candidate_data=None
        candidate_resident=None
        if resident_data is not None:
            for block,inputs,targets in audio_cache_candidates(train,pair=candidate):
                if not same_coverage(resident_data,(inputs,targets)):
                    continue
                try:
                    candidate.attach_data(block)
                    candidate_resident=(inputs,targets)
                    break
                except (RuntimeError,MemoryError):
                    continue
            if candidate_resident is None:
                return None
        # FiLM has its own conditioner/Adam arena: keep it on its original
        # device (partitioning only changes acoustic window shares). IR and
        # non-fused FiLM paths must compare the actual loss/backward, not
        # substitute MSE or call an unsupported fused waveform entry point.
        special = bool(model.ir_taps or model.film)
        def prepare_probe(gpu,net,data,resident,probe_windows):
            return prepare_training_batch(probe_windows,train,model.context,audio.frames,gpu.batch,
                gpu=gpu,gpu_spectral=any(s is not None for s in gpu.spectral),hyper_data=data,
                device_hyper=net is not None,resident_data=resident,use_recipe=use_recipe,modern=modern,
                waveform=waveform,spectral_weight=spectral_weight,synthetic_indices=synthetic_indices,
                learning=learning,energies=energies,scales=scales,spectral_scales=spectral_scales,
                reduction=reduction,device_waveform=bool(net and net.waveform_supported))
        def trial(gpu,net,data,resident,probe_windows=windows):
            idx,controls,x,y,offsets,co,hyper=prepare_probe(gpu,net,data,resident,probe_windows)
            if getattr(gpu, "backend", None) == "cpugrad":
                probe = Audio(model, audio.frames)
                probe.active_sides = audio.active_sides
                probe.gpu = gpu
                probe.gpu_spectral = gpu.spectral if any(s is not None for s in gpu.spectral) else None
                probe.mrstft_floor_dbfs = audio.mrstft_floor_dbfs
                probe.mrstft_spectral_convergence = getattr(audio, "mrstft_spectral_convergence", True)
                def cpugrad_probe():
                    weights = model.forward(controls)
                    synthetic = idx in synthetic_indices
                    if modern and (waveform == "mse" or (synthetic and waveform == "segment_esr")) and (not spectral_weight or synthetic):
                        scale = mse_batch_scale(learning, energies[idx], synthetic, scales[idx]) * reduction
                        return probe.gpu_mse_gradients(weights, x, y, scale, pool)
                    if use_recipe:
                        return parametric_gradients(pool, probe, weights, x, y, learning, energies[idx],
                            synthetic, scales[idx], spectral_weight, reduction, spectral_scales[idx])
                    return probe.gpu_mse_gradients(weights, x, y, 1., pool)
                return cpugrad_probe
            if hyper:
                if offsets is not None:
                    # Compare the base resident engines, not nested mixed/joined
                    # or asynchronous trials on a single calibration batch.
                    def resident_probe():
                        net._switch_joined(False)
                        return net._raw_resident(controls,offsets,co,
                            waveform=bool(net.waveform_supported and not np.any(co[:,3])))
                    return resident_probe
                if net.waveform_supported and not np.any(co[:,3]):
                    return lambda:net.waveform_step(controls,x,y,None,co)
                return lambda:net.step(controls,x,y,co)
            if special:
                # The probe has independent loss/auxiliary caches. Never swap
                # audio.gpu temporarily: evaluation may still own the old audio.
                probe = Audio(model, audio.frames)
                probe.active_sides = audio.active_sides
                probe.gpu = gpu
                probe.gpu_spectral = gpu.spectral if any(s is not None for s in gpu.spectral) else None
                probe.mrstft_floor_dbfs = audio.mrstft_floor_dbfs
                probe.mrstft_backend = getattr(audio, "mrstft_backend", "native-audiofft")
                probe.deterministic = getattr(audio, "deterministic", False)
                synthetic = idx in synthetic_indices
                def call():
                    weights = film_net.forward(controls) if film_net is not None else model.forward(controls)
                    if modern and (waveform == "mse" or (synthetic and waveform == "segment_esr")) and (not spectral_weight or synthetic):
                        scale = mse_batch_scale(learning, energies[idx], synthetic, scales[idx]) * reduction
                        acoustic = probe.gpu_mse_gradients(weights,x,y,scale,pool)
                    elif use_recipe:
                        acoustic = parametric_gradients(pool,probe,weights,x,y,learning,energies[idx],
                            synthetic,scales[idx],spectral_weight,reduction,spectral_scales[idx],
                            device_offsets=offsets,prepared_coefficients=co)
                    else:
                        acoustic = probe.gpu_mse_gradients(weights,x,y,1.,pool)
                    result = [acoustic[i] for i in gpu.active_sides]
                    # Check the full IR tail and the shared FiLM derivative,
                    # including the clipping norm if Adam is resident. Never
                    # schedule an optimizer update during a calibration.
                    if model.film:
                        gradients = film_net.backward(*acoustic) if film_net is not None else model.backward(acoustic)
                        result.append(gradients)
                    return result
                return call
            weights=model.forward(controls)
            if offsets is not None and co is not None:
                return lambda:gpu.step_resident(weights,offsets,co)
            if co is not None and gpu.split_submit:
                return lambda:gpu.step_split(weights,x,y,co)
            if co is not None and gpu.single_submit:
                return lambda:gpu.step_single(weights,x,y,co)
            if use_recipe and waveform!="mse" and (not spectral_weight or idx in synthetic_indices):
                co=waveform_coefficients(y,learning,energies[idx],idx in synthetic_indices,scales[idx])
                co[:,6]=reduction
                return lambda:gpu.waveform_step(weights,x,y,co)
            if not spectral_weight or idx in synthetic_indices:
                return lambda:gpu.mse_step(weights,x,y,mse_batch_scale(learning, energies[idx], idx in synthetic_indices, scales[idx])*reduction if modern else 1.)
            raise RuntimeError("no complete fused step to compare")
        setup_seconds=time.perf_counter()-setup_started
        use_batches=probe_batches or [windows]
        def measured(gpu,net,data,resident):
            if net is not None and probe_step is not None and probe_rates is not None:
                arrays=[*model.params,*(a for mv in moments for a in mv)]
                def run():
                    for offset,probe_windows in enumerate(use_batches):
                        _,controls,x,y,offsets,co,hyper=prepare_probe(gpu,net,data,resident,probe_windows)
                        if not hyper:
                            raise RuntimeError("ineligible resident optimizer probe batch")
                        wave=bool(net.waveform_supported and not np.any(co[:,3]))
                        net._switch_joined(False)
                        if offsets is None:
                            squares=net.waveform_step(controls,x,y,None,co) if wave else net.step(controls,x,y,co)
                        else:
                            # Compare the real submission policy, without creating
                            # nested calibration engines during the probe.
                            selected=getattr(net,"async_choices",{}).get(wave)=="async"
                            if net is candidate_net and submit_mode is not None:
                                selected=submit_mode=="async"
                            if net is device_net:
                                permitted=previous_async
                            else:
                                permitted=previous_async and not net.split
                            async_submit=bool(selected and permitted and not net.split and clip is None
                                and all(hasattr(e.lib,"vk_a2_hyper_wait") for e in net.engines if e is not None))
                            squares=net._raw_resident(controls,offsets,co,wave,async_submit=async_submit)
                        if not np.isfinite(squares):
                            raise RuntimeError("nonfinite probe gradient")
                        net.update(squares,probe_step+offset+1,*probe_rates)
                def gradients():
                    return [net.base_replicas[i][0].gradient_snapshot() for i in net.active_sides]
                def release_probe():
                    try:
                        net.release()
                    except Exception:
                        # Never leave a failed probe's pending Adam on the live
                        # owner; the restored host snapshot is authoritative.
                        net.resident=False
                        net.pending[:]=0
                        raise
                output,seconds=autotune.measure(lambda:autotune.isolated_optimizer_probe(arrays,run,release_probe,gradients))
                return output,seconds/len(use_batches)
            # Other architectures: compare preparation, conditioner and the
            # actual acoustic loss/gradient over identical distinct batches.
            # Do not update the live optimizer in this path.
            if probe_batches is not None:
                def call():
                    outputs=[]
                    for w in use_batches:
                        value=trial(gpu,net,data,resident,w)()
                        if net is None and not special and isinstance(value,(list,tuple)):
                            value=[value[i] for i in gpu.active_sides]
                        outputs.append(value)
                    if net is not None:
                        outputs.extend(net.replicas[i][0].gradient_snapshot() for i in gpu.active_sides)
                    return outputs
                output,seconds=autotune.measure(call)
                return output,seconds/len(use_batches)
            call=trial(gpu,net,data,resident)
            output,seconds=autotune.measure(call)
            if output is None:
                raise RuntimeError("ineligible batch")
            if special and net is None:
                # Already filtered by side, with the shared FiLM gradient.
                pass
            elif isinstance(output,(list,tuple)):
                output=[output[i] for i in gpu.active_sides]
            elif net is not None:
                output=[output,*[net.replicas[i][0].gradient_snapshot() for i in gpu.active_sides]]
            return output,seconds
        def variant(choice):
            return measured(pair,device_net,device_data,resident_data) if choice=="old" else measured(candidate,candidate_net,candidate_data,candidate_resident)
        label = "vulkan-live-arithmetic" if conventional else "vulkan-live-wgrad" if split_gradient is not None else "vulkan-live-partition"
        if profile_name:
            label="vulkan-full-step-"+profile_name
        selection,times=autotune.choose(label,[],"old",["new"],variant,tolerance=1e-3 if conventional else 1e-4,margin=.03,cache=False)
        if selection=="new" and remaining_batches is not None:
            gain=(times.get("old",0)-times.get("new",0))*remaining_batches
            # Account for engine allocation/upload and calibration rather than
            # selecting a variant which cannot repay its startup overhead.
            if gain <= time.perf_counter()-setup_started:
                selection="old"
        if profile_name:
            print(f"Vulkan full-step {profile_name}: {selection}; {len(use_batches)} distinct batches; setup {setup_seconds:.2f}s; seconds/batch {times}",flush=True)
        if selection!="new":
            print(f"Vulkan live autotune retained {getattr(pair,'sizes',[pair.batch])}: {times}",flush=True)
            return None
        print(f"Vulkan live autotune: {getattr(pair,'sizes',[pair.batch])} -> {sizes or [pair.batch]}; complete step: {times}",flush=True)
        if candidate_net is not None and submit_mode is not None:
            # The exact policy compared above is used on subsequent real steps.
            candidate_net.async_choices={False:submit_mode,True:submit_mode}
        return candidate,candidate_net,candidate_data,candidate_resident
    except (RuntimeError,MemoryError,OSError,ValueError) as error:
        print(f"Vulkan adaptive partition retained: {error}",flush=True)
        return None
    finally:
        if device_net is not None:
            device_net.release()
            device_net.allow_async=previous_async
        if candidate_net is not None:
            candidate_net.release()
        if film_net is not None:
            # Epoch-end release has already committed the real pending Adam
            # update. The probe only did forward/backward; flush no new update.
            film_net.release()


def attach_gpugrad(audio, frames, batch, spectral_weight, gpu_mrstft, *, required=False,
                   half=False, devices=None):
    """Put the A2 (and training MRSTFT) on the cpugrad GPU engine.

    False, with a warning, if impossible and not required; an explicit GPU
    request (required=True: GPU device, Kaggle/Colab, mac legacy) hard-fails
    instead of silently training somewhere else.  The MRSTFT residual
    checkbox is authoritative: residual is requested from the backend
    exactly when PARANAM_VULKAN_MRSTFT_RESIDUAL=1 (set from the checkbox),
    never enabled by default and never dropped silently.
    """
    from . import gpugrad_model
    if not gpugrad_model.available():
        message = (f"GPU was requested but the cpugrad library is not installed "
                   f"({gpugrad_model.library_path()})")
        if required:
            raise VulkanUnavailable(message)
        print(f"WARNING: {message}; training on the CPU.", flush=True)
        return False
    try:
        if devices is None:
            raw = os.environ.get("PARANAM_VULKAN_DEVICES", "").strip()
            devices = [int(d) for d in raw.split(",")] if raw else None
            single = os.environ.get("PARANAM_VULKAN_DEVICE", "").strip()
            if devices is None and single:
                devices = [int(single)]
        spectral = bool(spectral_weight and frames > 1024 and gpu_mrstft)
        residual = bool(spectral and os.environ.get("PARANAM_VULKAN_MRSTFT_RESIDUAL") == "1")
        workload = getattr(audio.model, "workload", "static")

        def create(storage16):
            channels = getattr(audio.model, "channels", (3, 8))
            ir_taps = getattr(audio.model, "ir_taps", 0)
            deterministic = bool(getattr(audio, "deterministic", False))
            selected = devices[:batch] if devices else []
            partition = None
            if len(selected) > 1 and not deterministic and os.environ.get("PARANAM_CPUGRAD_BALANCE") != "0":
                from .hardware_optimization import gpu_partition_rates
                rates = gpu_partition_rates(frames + max(0, ir_taps - 1), batch,
                                            [channels[side] for side in audio.active_sides], storage16, selected,
                                            workload=workload)
                if rates is not None:
                    partition = gpugrad_model.device_shares(batch, len(selected), rates)
            # Transfer-queue creation is a native context option, not just
            # a later upload toggle. Match the benchmark's configuration
            # before building the engines (including after Reset optimization).
            from .hardware_optimization import gpu_benchmark_options, load
            host_prefetch = gpu_option_enabled("PARANAM_CPUGRAD_PREFETCH",
                                               "PARANAM_VULKAN_PREFETCH", "auto")
            double_buffer = gpu_option_enabled("PARANAM_CPUGRAD_DOUBLE_BUFFER",
                                                "PARANAM_VULKAN_DOUBLE_BUFFER", "auto")
            saved = load("vulkan") if not deterministic and os.environ.get("PARANAM_CPUGRAD_TUNING") != "0" else None
            choices = []
            if saved and saved.get("engine") == "cpugrad":
                for index in selected or [None]:
                    name = gpugrad_model.device_name(index)
                    if name:
                        choices.append(gpu_benchmark_options(
                            frames, batch, channels[audio.active_sides[0]], storage16,
                            name, index, profile=saved, workload=workload))
            if double_buffer is None:
                double_buffer = bool(choices) and all(c.get("double_buffer") is True for c in choices)
            shared = all(c.get("shared_context", True) for c in choices)
            transfer_queue = host_prefetch is not False and double_buffer is True
            return gpugrad_model.GpugradPair(
                frames, batch, audio.model.scales, audio.active_sides, devices,
                activation=getattr(audio.model, "activation", "LeakyReLU"),
                ir_taps=ir_taps,
                channels=channels,
                half=storage16, deterministic=deterministic, partition_sizes=partition, workload=workload,
                floor_dbfs=audio.mrstft_floor_dbfs, residual=residual,
                spectral_convergence=getattr(audio, "mrstft_spectral_convergence", True),
                prefetch=transfer_queue, shared_packed=shared)

        try:
            audio.gpu = create(half)
        except RuntimeError as error:
            if not half or "no 16-bit storage buffer access" not in str(error):
                raise
            audio.gpu = create(False)
            print("WARNING: GPU does not support 16-bit storage; using FP32.", flush=True)
        profile_fft = gpu_profile_option(audio.gpu, "gpu_mrstft", default=True)
        if spectral and (residual or os.environ.get("PARANAM_VULKAN_MRSTFT") == "gpu" or profile_fft):
            audio.gpu.attach_spectral(audio.mrstft_floor_dbfs, residual=residual,
                                      spectral_convergence=getattr(audio, "mrstft_spectral_convergence", True))
            audio.gpu_spectral = audio.gpu.spectral
    except (OSError, RuntimeError, ValueError) as error:
        audio.gpu = audio.gpu_spectral = None
        if required:
            raise VulkanUnavailable(f"cpugrad GPU unavailable ({error})") from error
        print(f"WARNING: cpugrad GPU unavailable ({error}); training on the CPU.", flush=True)
        return False
    driver = f", driver {audio.gpu.driver}" if audio.gpu.driver else ""
    # Unsupported batches retain the native CPU spectral loss.
    spectral_backend = ""
    if spectral_weight:
        if audio.gpu_spectral is not None and audio.gpu.spectral_on_device:
            spectral_backend = f"; MRSTFT GPU {'residual' if residual else 'direct'} / CPU fallback"
        elif not gpu_mrstft:
            spectral_backend = "; MRSTFT on CPU (explicit backend)"
        elif spectral and not profile_fft and not residual:
            spectral_backend = "; MRSTFT on CPU (saved benchmark)"
        else:
            spectral_backend = "; MRSTFT on CPU (GPU FFT unavailable for this configuration)"
    if getattr(audio.gpu, "backend", None) == "cpugrad" and len(audio.active_sides) == 2:
        print("GPU Full+Lite: " + ("shared Vulkan context / joint step" if
              getattr(audio.gpu, "shared_packed", False) else "separate Vulkan contexts"), flush=True)
    print(f"GPU: A2 on cpugrad/gpugrad ({audio.gpu.device}{driver}; "
          f"library {gpugrad_model.version()}){spectral_backend}",
          flush=True)
    # Always state both MRSTFT contracts, even at MRSTFT weight 0 (where
    # no spectral state is attached): the checkboxes are authoritative
    # and the log is the user's guarantee.  Spectral convergence stays
    # on unless explicitly disabled; residual stays off unless
    # explicitly requested and active.
    active = audio.gpu_spectral is not None and all(state.residual_enabled for state in audio.gpu.spectral
                                    if state is not None)
    print(f"MRSTFT residual FFT: {'requested and active' if residual and active else 'off'}",
          flush=True)
    print("MRSTFT spectral convergence: "
          f"{'on' if getattr(audio, 'mrstft_spectral_convergence', True) else 'off (log-magnitude only)'}",
          flush=True)
    report = audio.gpu.precision_report()
    print(f"GPU precision: 16-bit checkbox {'ON' if half else 'OFF'}", flush=True)
    for record in report:
        storage = record["storage16"]
        mode = ("16-bit activations/gradients (gpugrad half memory, FP32 head sum)"
                if storage else "FP32 storage and arithmetic")
        print(f"  {record['width']} on {record['device']}: {mode}", flush=True)
    if half and getattr(audio, "deterministic", False) and any(r["storage16"] is not True for r in report):
        print("WARNING: 16-bit storage was requested but deterministic mode "
              "forces it off in the cpugrad engine.", flush=True)
    return True


def attach_training_gpu(audio, frames, batch, spectral_weight, gpu_mrstft, *,
                        required=False, half=False, requested_driver=None):
    """Route a GPU-device job to the cpugrad backend.

    The cpugrad DSO is the only GPU engine: there is no legacy Vulkan
    fallback.  An explicit GPU/Kaggle/Colab request (required=True)
    hard-fails when the DSO is absent, CPU-only, or cannot create an
    engine, rather than silently training on another backend; a
    non-explicit request returns False and the caller trains on CPU.
    Legacy macOS driver devices migrate to GPU with the system Vulkan
    driver (the migration note is printed by migrate_preferences).
    """
    if requested_driver in MAC_VULKAN_DEVICES:
        print(f"NOTE: {MAC_VULKAN_DEVICES[requested_driver]} now uses the "
              "cpugrad GPU backend with the system Vulkan driver.", flush=True)
    if attach_gpugrad(audio, frames, batch, spectral_weight, gpu_mrstft,
                      required=required, half=half):
        # Saved legacy-Vulkan hardware profiles must not steer cpugrad.
        for key in ("PARANAM_VULKAN_TUNE_CACHE_DIR", "PARANAM_VULKAN_TUNE_READONLY",
                    "PARANAM_VULKAN_VALIDATE_PROFILE"):
            os.environ.pop(key, None)
        return True
    return False

@contextmanager
def _requested_residual_mrstft(options):
    """Keep per-job native FFT and shader choices active, including later Vulkan resident replicas.

    As with GPU storage precision, an explicit developer environment override wins.
    Restore the worker's previous environment on exit (also after errors or pause).
    """
    keys = {"PARANAM_FAST_CPU_MRSTFT_RESIDUAL": "fast_cpu_mrstft_residual",
            "PARANAM_VULKAN_MRSTFT_RESIDUAL": "fast_cpu_vulkan_mrstft_residual"}
    extra = ("PARANAM_VULKAN_MRSTFT_HOST_CACHE_MB", "PARANAM_VULKAN_MRSTFT_THREADS")
    previous = {key: os.environ.get(key) for key in (*keys, *extra)}
    for key, option in keys.items():
        if options.get(option) is True:
            os.environ.setdefault(key, "1")
    if os.environ.get("PARANAM_VULKAN_MRSTFT_RESIDUAL") == "1":
        try:
            import psutil
            available = psutil.virtual_memory().available // (1 << 20)
            os.environ.setdefault(extra[0], str(max(0, min(4096, available // 8))))
        except (ImportError, OSError):
            pass  # native bounded default
        devices = max(1, len(os.environ.get("PARANAM_VULKAN_DEVICES", "").split(",")))
        try:
            cpus = len(os.sched_getaffinity(0))
        except (AttributeError, OSError):
            cpus = os.cpu_count() or 1
        os.environ.setdefault(extra[1], str(max(1, min(4, cpus // (2*devices)))))
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


@contextmanager
def _level_loss_scope(spec):
    """Record the RMS level dispatch only for the loss that can use it.

    Coefficient 4 of the waveform loss is nonzero only in
    dual_file_esr_level mode; static jobs always train with MSE. The native
    engine reads this when it records its command buffers, so the scope
    covers the whole worker invocation and restores the previous value.
    """
    key = "PARANAM_VULKAN_LEVEL_LOSS"
    previous = os.environ.get(key)
    needed = (not spec.get("static_captures")
              and spec.get("learning", {}).get("waveform_loss") == "dual_file_esr_level")
    os.environ[key] = "1" if needed else "0"
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = previous


@contextmanager
def _deterministic_vulkan(spec):
    """Keep the chunk summation order fixed for reproducible native jobs."""
    key = "PARANAM_VULKAN_DETERMINISTIC"
    previous = os.environ.get(key)
    if spec.get("learning", {}).get("trainer", {}).get("deterministic", False):
        os.environ[key] = "1"
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = previous


@contextmanager
def _native_cpu_isa_scope():
    keys = ("PARANAM_FAST_CPU_ISA", "PARANAM_FAST_CPU_AMX", "PARANAM_CPUGRAD_CPU_ISA", "PARANAM_CPUGRAD_CPU_AMX",
            "PARANAM_FAST_CPU_REUSE_ACTIVATIONS", "PARANAM_FAST_CPU_PREFETCH")
    previous = {k: os.environ.get(k) for k in keys}
    try:
        yield
    finally:
        for k, v in previous.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


@contextmanager
def _native_autotune_policy(options, deterministic=False):
    """Disable every timed native calibration for this invocation only."""
    keys=("PARANAM_NATIVE_AUTOTUNE","PARANAM_VULKAN_AUTOTUNE","PARANAM_VULKAN_BALANCE",
          "PARANAM_VULKAN_HEURISTIC")
    previous={k:os.environ.get(k) for k in keys}
    # Performance calibration is now exclusively an explicit application task.
    for key in keys[:3]:
        os.environ[key]="0"
    if not deterministic:
        os.environ[keys[3]]="1"
    else:
        os.environ.pop(keys[3],None)
    try:
        yield
    finally:
        for key,value in previous.items():
            if value is None:
                os.environ.pop(key,None)
            else:
                os.environ[key]=value


def run(job, *, require_vulkan=False):
    spec = read(job / "spec.json")
    project = Path(spec["project"])
    device = spec["preferences"].get("device")
    from .hardware_optimization import training_profile
    with (_native_cpu_isa_scope(),
          _native_autotune_policy(spec["preferences"].get("advanced_training", {}),
              spec.get("learning", {}).get("trainer", {}).get("deterministic", False)),
          training_profile(spec["preferences"], spec.get("learning", {}).get("trainer", {}).get("deterministic", False)),
          _requested_mac_driver(device),
          _level_loss_scope(spec),
          _deterministic_vulkan(spec),
          _requested_residual_mrstft(spec["preferences"].get("advanced_training", {})),
          FileLock(str(project / "training" / "worker.lock"), timeout=0)):
        from .training_log import member_marker
        print(member_marker(-1), end="", flush=True)
        # Re-read under the lock: a device switch may have frozen a new
        # spec (and a pending cloud checkpoint archive) since the first read.
        spec = read(job / "spec.json")
        if spec.get("restore_colab_checkpoint"):
            # Import the verified cloud archive before training; its paths
            # are rebased to this job and the restore flag is cleared.
            from .device_transfer import restore_colab_checkpoint
            restore_colab_checkpoint(job, spec)
            spec = read(job / "spec.json")
        # A checkpoint restored from a pre-cpugrad cloud run (or left by a
        # legacy job) is still in PyTorch format.  Convert it now that the
        # archive import has settled which checkpoint is authoritative;
        # native checkpoints are a no-op and need no torch import.
        from .checkpoint_format import native_file
        if any(not native_file(path) for path in sorted(job.glob("resume-*.ckpt"))):
            from .native_transfer import convert_job
            convert_job(job, spec, native=True)
        device = spec["preferences"].get("device")
        for note in migrate_preferences(spec["preferences"]):
            print(f"Device migration: {note}", flush=True)
        learning = spec.setdefault("learning", {})
        if (spec.get("queue_snapshot")
                and learning.get("snr_weighted_loss_normalization")
                and "snr_noise_powers" not in learning):
            # Older queue snapshots renamed recordings without keeping
            # the noise measurement, and the frozen paths no longer
            # match the original captures_raw manifest. Recover it
            # only from matching source WAVs, as the PyTorch worker
            # did; recomputing from the frozen path cannot match.
            from .training_queue import freeze_snr_noise
            from .workspace import Workspace

            learning["snr_noise_powers"] = freeze_snr_noise(
                spec["original_project"], Workspace(Path(spec["project"]))
            )
            save(job / "spec.json", spec)
        if (spec.get("static_captures") is None
                and "rms_loss_normalization" not in learning
                and learning.get("waveform_loss", "mse") == "mse"):
            # Legacy parametric specs predate the RMS toggle; the
            # PyTorch worker defaulted it on for MSE.
            learning["rms_loss_normalization"] = True
        print("cpugrad: preparing training data", flush=True)
        # Progress must go through recovery, not a raw JSON read: a blackout
        # can leave progress.json as NUL bytes while the native checkpoint
        # is complete. Holding worker.lock, this worker is the one reader
        # allowed to rebuild progress from that checkpoint (external
        # readers defer to Review recovery); an unrecoverable file must
        # stop the worker before the reporter overwrites the damaged bytes.
        from .recovery import RecoveryRequired, require_resolved
        from .workspace import read_json

        def progress_reader(path):
            return read_json(path, {}, worker_lock_held=True)

        reporter = ProgressReporter(
            job, progress_reader, save, lambda message: print(message, flush=True)
        )
        if reporter.data.get("recovery_required"):
            raise RecoveryRequired(
                reporter.data.get("message")
                or "Resolve the damaged training progress before resuming."
            )
        require_resolved(job / "progress.json")
        with reporter:
            reporter.write(status="running", message="Preparing Fast CPU training",
                           device_name="CPU (cpugrad)")
            return _run(job, spec, project, reporter, require_vulkan=require_vulkan or device in MAC_VULKAN_DEVICES
                        or spec["preferences"].get("device") in ("gpu", "kaggle", "colab_auto"))


def _noise_power(project, row, settings, rate, synthetic):
    if synthetic or not settings.get("snr_weighted_loss_normalization"):
        return None
    import warnings
    from nam.capture.session import pre_blip_noise_power
    path = Path(row["y_path"])
    frozen = settings.get("snr_noise_powers")
    if frozen is not None:
        if path.as_posix() not in frozen:
            raise ValueError(f"Missing frozen noise record for {path}")
        noise = frozen[path.as_posix()]
    else:
        source = project / path
        try:
            noise = pre_blip_noise_power(source, rate)
        except ValueError as error:
            if any((parent / "captures_raw" / "manifest.json").exists() for parent in source.parents):
                raise
            warnings.warn(f"SNR unavailable for {path.name}: {error}. Using unity SNR weights.")
            noise = None
    if noise is None:
        return None
    if type(noise) not in (int, float) or not np.isfinite(noise) or noise < 0:
        raise ValueError(f"Invalid frozen noise power for {path}")
    return noise * row.get("y_scale", 1.)**2


def train_esr_due(every, epoch, last_epoch, method):
    """Always measure the first/last and scheduled epochs; ESR-based selection needs every epoch.
    A new validation minimum does not override the requested interval. Missing Train ESR
    of the selected model is calculated once at final export."""
    return (every <= 1 or method != "validation" or epoch == 1 or epoch >= last_epoch
            or epoch % every == 0)


def update_selected_train_esr(history, training):
    """Late scores belong to the selected width's epoch, not the last epoch.
    Full and Lite may come from different checkpoints. Never replace a score
    already measured at that epoch, or invent an epoch in the history."""
    changed = False
    for side in ("full", "lite"):
        value = training.get(f"train_esr_{side}")
        epoch = training.get(f"epoch_{side}", training.get("epoch"))
        if value is None or epoch is None:
            continue
        key = f"train_{side}"
        for row in history:
            if row["epoch"] == epoch and row.get(key) is None:
                row[key] = value
                changed = True
                break
    return changed


def _select_native(frontier, candidate, method, alpha):
    from .checkpoint_selection import add_candidate, select_candidate
    if method == "validation":
        return [select_candidate([*frontier, candidate], method, alpha)]
    return add_candidate(frontier, candidate, method, alpha)


def _selected_payload(directory, frontier, method, alpha, shared):
    from .checkpoint_selection import select_candidate
    full = select_candidate(frontier["full"], method, alpha)
    lite = full if shared else select_candidate(frontier["lite"], method, alpha)
    def load(item):
        return read(directory / f"epoch-{item['epoch']:06d}.json")
    payload = load(full)
    if lite["epoch"] != full["epoch"]:
        other = load(lite)
        if payload["architecture"] == "SlimmableContainer":
            payload["config"]["submodels"][0] = other["config"]["submodels"][0]
        else:
            boundary = payload["config"]["submodels"][1]["weight_offset"]
            payload["weights"][:boundary] = other["weights"][:boundary]
        training = payload["metadata"]["training"]
        for stem in ("validation_esr", "train_esr", "epoch"):
            key = stem + "_lite"
            training[key] = other["metadata"]["training"][key]
    return payload


def checkpoint_payload(job, spec, member):
    """Export payload from a native resume checkpoint, or None.

    None means there is no native checkpoint to export (absent, or a
    legacy PyTorch checkpoint the caller handles in its own format).
    This covers a job paused before its first validation epoch: the
    initial checkpoint (epoch 0, initial or partially trained weights)
    is the paused best, with no validation ESR to annotate. A committed
    epoch whose best-model file is missing exports its checkpoint
    weights with the recorded best/lite ESRs.
    """
    job = Path(job)
    checkpoint = job / f"resume-{member}.ckpt"
    if not checkpoint.is_file():
        return None
    try:
        with np.load(checkpoint, allow_pickle=False) as state:
            if "w0" not in state.files:
                return None
            saved = {key: state[key] for key in state.files}
    except (OSError, ValueError):
        return None  # not an .npz: legacy PyTorch checkpoint
    template = read(job / f"member-{member}" / "native-template.json",
                    read(job / "fast-cpu-template.json"))
    if template is None:
        raise ValueError("Native checkpoint has no frozen template to export from")
    model = Model(template)
    for i, param in enumerate(model.params):
        weights = np.asarray(saved[f"w{i}"], np.float32)
        if weights.shape != param.shape:
            raise ValueError("Native checkpoint weights do not match the template")
        param[:] = weights
    payload = model.export()
    payload["metadata"].update(spec.get("model", {}).get("metadata", {}))
    epoch = int(saved.get("epoch", 0))
    if spec.get("static_captures"):
        capture = spec["static_captures"][member]
        normalization = float(saved["normalization"]) if "normalization" in saved else None
        if epoch > 0 and normalization:
            # Committed static weights predict the -18 dBFS normalized
            # target; publish in physical units as commit_epoch does.
            # The epoch-0 initial checkpoint is still in template units.
            for sub in payload["config"]["submodels"]:
                from .trainable_ir import split_nam
                wave, _ = split_nam(sub["model"])
                wave["weights"][-1] /= normalization
                wave["config"]["head_scale"] = wave["weights"][-1]
        for meta in [payload, *[s["model"] for s in payload["config"]["submodels"]]]:
            meta["metadata"].update(capture.get("metadata", {}), name=capture["name"])
    best = float(saved.get("best", float("inf")))
    lite_best = float(saved.get("lite_best", float("inf")))
    training = dict(epoch=epoch, epoch_full=epoch, epoch_lite=epoch,
                    intermediate=True)
    if epoch > 0 and np.isfinite(best) and np.isfinite(lite_best):
        training.update(validation_reference="full", validation_esr=best,
                        validation_esr_full=best, validation_esr_lite=lite_best,
                        train_esr_full=None, train_esr_lite=None)
    payload["metadata"]["training"] = training
    return payload


def _run(job, spec, project, reporter, *, require_vulkan=False):
    template = read(job / "fast-cpu-template.json")
    progress = reporter.data
    progress_write = reporter.write
    from . import member_control

    def member_action():
        if spec.get("static_captures"):
            return member_control.action(job, member)
        return read(job / "command.json", {}).get("action")

    def interrupted():
        request = read(job / "export-request.json", {})
        if request and request["id"] != read(job / "export-result.json", {}).get("id"):
            export_member = progress.get("member", 0)
            path = job / f"member-{export_member}" / ("model.nam" if spec.get("static_captures") else "model_parametric.pnam")
            try:
                payload = read(path) if path.exists() else checkpoint_payload(
                    job, read(job / "spec.json", spec), export_member)
            except (OSError, ValueError):
                payload = None
            if payload is not None:
                try:
                    from .export_metadata import finalize_native_export
                    save(Path(request["path"]), finalize_native_export(
                        payload, read(job / "spec.json", spec), export_member, intermediate=True))
                    result = dict(id=request["id"], ok=True, path=request["path"])
                except (OSError, ValueError) as error:
                    result = dict(id=request["id"], ok=False, error=str(error))
                save(job / "export-result.json", result)
        action = member_action()
        if action in ("stop", "pause"):
            # Pausing before the first epoch completes (e.g. during capture
            # loading) must still leave a resumable checkpoint, as the
            # PyTorch worker did; otherwise resume/validation see a paused
            # job with no resume-*.ckpt. Initial weights, zero moments.
            try:
                checkpoint = job / f"resume-{member}.ckpt"
                if not checkpoint.exists():
                    # No normalization key: static resume recomputes it from
                    # the capture when the saved checkpoint predates it.
                    state = dict(epoch=0, step=0, schedule_step=0,
                                 best=float("inf"), lite_best=float("inf"),
                                 history=json.dumps([]),
                                 frontier=json.dumps({"full": [], "lite": []}))
                    if member_template.get("inactive_adam_count"):
                        state["inactive_adam_steps"] = np.full(
                            member_template["inactive_adam_count"], -1, dtype=np.int64)
                    for i, p in enumerate(model.params):
                        state.update({f"w{i}": p, f"m{i}": np.zeros_like(p),
                                      f"v{i}": np.zeros_like(p)})
                    atomic(checkpoint, lambda stream: np.savez(stream, **state))
                    save(job / f"resume-{member}.json",
                         dict(completed_epoch=0, restart_epoch=1, global_step=0,
                              adam_step=0, best_esr=None))
            except NameError:
                pass  # paused before the member/model exist: nothing to save
            try:
                done_epoch = int(progress.get("completed_epoch") or
                                 read(job / f"resume-{member}.json", {}).get("completed_epoch") or 0)
            except NameError:
                done_epoch = int(progress.get("completed_epoch") or 0)
            saved = read(job / f"resume-{progress.get('member', 0)}.json", {})
            progress_write(status="paused" if action == "pause" else "stopped",
                           eta=saved.get("eta", progress.get("eta")) if action == "pause" else None,
                           iterations_per_second=saved.get("iterations_per_second", progress.get("iterations_per_second")),
                           batch_fraction=0, completed_epoch=done_epoch)
            return True
        return False
    prefs = spec["preferences"]
    # Old jobs keep their original fingerprint, but these retired controls no
    # longer influence runtime selection.
    options = dict(prefs["advanced_training"], fast_cpu_mrstft="native-audiofft")
    frames = options["ny"]
    batch = prefs["batch_size"]
    modern = template.get("native_recipe_version", 0) >= 2
    use_recipe = modern or bool(template.get("parametric_recipe_version"))
    learning = spec.get("learning", {}) if use_recipe else {}
    model_config = spec["model"] if use_recipe else {}
    loss_config = model_config.get("loss", {})
    # Static PyTorch uses MSE (the parametric waveform selector is hidden).
    if modern and spec.get("static_captures"):
        learning = {**learning, "waveform_loss": "mse"}
    waveform = learning.get("waveform_loss", "mse")
    spectral_weight = loss_config.get("mrstft_weight") or 0
    optimizer = model_config.get("optimizer", {})
    clip = learning.get("trainer", {}).get("gradient_clip_val")
    synthetic_indices = set(learning.get("synthetic_mute_train_indices", []))
    excluded_validation = set(learning.get("synthetic_mute_validation_indices", []))
    reduction = .5 if loss_config.get("training_recipe") == "legacy" else 1.
    flavor = options.get("a2_flavor", "packed")
    if flavor != "packed":
        reduction = 1.
    # Parametric jobs train spec["members"] ensemble members (active
    # learning); each has its own checkpoint, best model and, when
    # frozen at queue time, its own initial-weight template.
    members = spec.get("static_captures") or [None] * max(1, spec.get("members", 1))
    method = options.get("checkpoint_method", "validation") if modern and not spec.get("static_captures") else "validation"
    alpha = options.get("checkpoint_alpha", .75)
    train_esr_every = options.get("train_esr_every", 1)
    deterministic = modern and learning.get("trainer", {}).get("deterministic", False)
    training_seed = learning.get("seed", 938) if modern else 938
    from .fast_cpu_options import uses_cloud_vulkan
    cloud_vulkan = uses_cloud_vulkan(prefs)
    engine = "vulkan" if cloud_vulkan or require_vulkan else effective_engine(options, prefs.get("device"), prefs)
    backend, workers, profile = effective_native_options(options, batch, deterministic, vulkan=engine == "vulkan")
    gpu_mrstft = os.environ.get("PARANAM_VULKAN_MRSTFT", "gpu").lower()
    if gpu_mrstft not in ("gpu", "cpu"):
        raise ValueError("PARANAM_VULKAN_MRSTFT must be gpu or cpu")
    gpu_mrstft = gpu_mrstft == "gpu"
    print(f"Fast CPU options: MRSTFT {backend} | Workers {workers} | Profiling {'on' if profile else 'off'}"
          f" | Vulkan GPU {'requested' if engine == 'vulkan' else 'off'}"
          f" | Hardware optimization: {'saved Vulkan profile (exact matches)' if os.environ.get('PARANAM_VULKAN_TUNE_READONLY') else 'hardware defaults or saved CPU profile'}", flush=True)
    if engine == "vulkan" and spectral_weight and frames > 1024 and gpu_mrstft:
        print(f"Vulkan MRSTFT residual FFT: {'requested' if os.environ.get('PARANAM_VULKAN_MRSTFT_RESIDUAL') == '1' else 'off'}",
              flush=True)
    completed = list(progress.get("completed_members", []))
    progress_write(epochs=prefs["epochs"], members=len(members), batch_size=batch,
                   train_batches=None, batch_fraction=0)
    from .chunk_signals import chunks_enabled
    from .evaluation import chunk_esr_with_context

    chunked = chunks_enabled(prefs)
    for member, capture in enumerate(members):
        if capture and str(member) in member_control.holds(job):
            continue
        saved = read(job / f"resume-{member}.json", {})
        target_epochs = read(job / "epoch-target.json", {}).get("epochs", prefs["epochs"])
        if member in completed and int(saved.get("completed_epoch") or 0) >= target_epochs:
            continue
        if member in completed:
            completed.remove(member)
            progress_write(completed_members=list(completed))
        if capture:
            from .training_log import member_marker
            print(member_marker(member), end="", flush=True)
        label = (f"A2 Full + Lite: {capture['name']}" if capture else
                 template["model"]["architecture"] +
                 (f" member {member + 1}/{len(members)}" if len(members) > 1 else ""))
        progress_write(member=member, training_label=label, training_phase="Preparing",
                       epoch_iterations_per_second=None,
                       message=f"Loading captures for {label}")
        print(f"Fast CPU: {label} | Batch size {batch} | NY {frames} | {waveform} | MRSTFT {spectral_weight:g}", flush=True)
        print(f"Training seed: {training_seed} | Deterministic training: {'on' if deterministic else 'off'}"
              + (f" | Batch-order seed: {training_seed + member}" if member else ""), flush=True)
        member_template = read(job / f"member-{member}" / "native-template.json", template)
        model = Model(member_template, native_storage=True)
        audio = Audio(model, frames)
        audio.deterministic = deterministic
        context = model.context
        if model.ir_taps:
            print(f"Trainable IR: {model.ir_taps} taps (first tap fixed)", flush=True)
        if flavor != "packed":
            audio.active_sides = (0 if flavor == "lite" else 1,)
        audio.mrstft_backend = backend
        from nam._training_defaults import mrstft_floor_dbfs
        audio.mrstft_floor_dbfs = mrstft_floor_dbfs(loss_config)
        # Absent in old specs = historical loss (convergence on).
        audio.mrstft_spectral_convergence = bool(
            loss_config.get("mrstft_spectral_convergence", True))
        if engine == "vulkan":
            # CPU validation uses the same SIMD choice measured by the offline
            # benchmark, while submission workers retain their GPU settings.
            from .hardware_optimization import cpu_choices
            cpu_choices(prefs, frames, batch, workers, backend, options, deterministic,
                        channels=[model.channels[i] for i in audio.active_sides], workload=model.workload)
            if attach_training_gpu(audio, frames, batch, spectral_weight, gpu_mrstft,
                                   required=cloud_vulkan or require_vulkan,
                                   half=options.get("fast_cpu_vulkan_16bit", True) is True,
                                   requested_driver=prefs.get("device")):
                if (not deterministic and not options.get("fast_cpu_threads")
                        and not os.environ.get("PARANAM_FAST_CPU_THREADS")
                        and getattr(audio.gpu, "host_threads", None) is not None):
                    workers = min(batch, audio.gpu.host_threads)
                if profile and hasattr(audio.gpu, "enable_profiling"):
                    audio.gpu.enable_profiling()
                requested_driver = prefs.get("device")
                if requested_driver in MAC_VULKAN_DEVICES and requested_driver not in audio.gpu.driver.lower():
                    raise VulkanUnavailable(f"{MAC_VULKAN_DEVICES[requested_driver]} was requested but the actual driver is {audio.gpu.driver}")
                details = audio.gpu.device
                if sys.platform == "darwin" and audio.gpu.driver:
                    details += f"; {audio.gpu.driver}"
                progress_write(device="vulkan", device_name=f"Vulkan GPU ({details})")  # prefix parsed by queue/cloud labels
            else:
                progress_write(device="cpu", device_name="CPU (cpugrad, GPU fallback)")
        if audio.gpu is None and not cpugrad_cpu_selected():
            from .hardware_optimization import apply_cpu_isa
            apply_cpu_isa(prefs, deterministic)
        if audio.gpu is None and cpugrad_cpu_selected():
            from .hardware_optimization import cpu_choices
            workers, backend = cpu_choices(prefs, frames, batch, workers, backend, options,
                                           deterministic, channels=[model.channels[i] for i in audio.active_sides], workload=model.workload)
            audio.mrstft_backend = backend
            print(f"CPU (cpugrad): {workers} workers | MRSTFT {backend}", flush=True)
        elif audio.gpu is None:
            from .hardware_optimization import cpu_choices
            workers,selected_backend=cpu_choices(prefs,frames,batch,workers,backend,options,deterministic,
                channels=[model.channels[i] for i in audio.active_sides], workload=model.workload)
            audio.mrstft_backend=selected_backend
            print(f"Fast CPU hardware settings: {workers} workers | MRSTFT {selected_backend}",flush=True)
        elif backend=="auto":
            audio.mrstft_backend="native-audiofft"
        params = model.payload["config"].get("params", [])
        splits = {}
        train_rows = []
        for split in (("train", "validation") if model.static else ("train", "validation", "train_evaluation")):
            rows = spec["data"][split]
            if capture:
                paths = template["capture_paths"][capture["id"]]
                rows = [r for r in rows if r["y_path"] in paths]
            rows = [{**spec["data"].get("common", {}), **r} for r in rows]
            if split == "train":
                train_rows = rows
            if not rows:
                raise ValueError(f"No {split} captures for this model")
            splits[split] = []
            last_report = 0.
            for index, row in enumerate(rows, 1):
                if interrupted():
                    return
                if split == "train_evaluation" and chunked:
                    row = chunk_esr_with_context(row, context+1, model.payload["sample_rate"])
                splits[split].append(load_capture(project, row, params, model.payload["sample_rate"], context))
                now = time.monotonic()
                if now-last_report >= .5 or index == len(rows):
                    message = f"Loading {split} captures: {index}/{len(rows)}"
                    progress_write(message=message)
                    print("\r" + message, end="\n" if index == len(rows) else "", flush=True)
                    last_report = now
        checkpoint = job / f"resume-{member}.ckpt"
        normalization = 1.0
        if capture:
            target = splits["train"][0][1]
            rms = float(np.sqrt(np.mean(target**2, dtype=np.float64)))
            if rms == 0:
                raise ValueError("The static training capture is silent")
            normalization = 10**(-18/20) / rms
            if checkpoint.exists():
                with np.load(checkpoint, allow_pickle=False) as saved_state:
                    if "normalization" in saved_state:
                        saved_scale = float(saved_state["normalization"])
                        if not np.isclose(normalization, saved_scale, rtol=2e-6, atol=0.):
                            raise ValueError("Saved static output normalization differs from capture")
                        normalization = saved_scale
            for split, rows in splits.items():
                splits[split] = [(x, y*normalization, p) for x, y, p in rows]
        train = splits["train"]
        progress_write(message="Preparing loss normalization and training windows")
        print("Preparing loss normalization and training windows", flush=True)
        energies = (file_energies([y for _, y, _ in train], synthetic_indices,
                                  learning.get("dual_pre_emphasis", .85), learning.get("dual_floor_db", 30.))
                    if waveform.startswith("dual_file_esr") else [None]*len(train))
        if synthetic_indices and waveform == "segment_esr":
            powers = [mean_power(y) for i, (_, y, _) in enumerate(train) if i not in synthetic_indices]
            positive = [p for p in powers if np.isfinite(p) and p > 0]
            if not positive:
                raise ValueError("Synthetic Mute ESR needs positive reference energy")
            reference = float(np.median(positive))
            for i in synthetic_indices:
                energies[i] = (reference, reference)
        if synthetic_indices:
            weight = synthetic_mute_loss_weight(learning)
            if waveform != "mse":
                print(f"Synthetic Mute loss: reference={energies[min(synthetic_indices)]}, weight={weight:g}", flush=True)
        scales = [1.]*len(train)
        spectral_scales = [1.]*len(train)
        if modern and not capture:
            for i, (_, y, _) in enumerate(train):
                synthetic = i in synthetic_indices
                noise = _noise_power(project, train_rows[i], learning, model.payload["sample_rate"], synthetic)
                scales[i], spectral_scales[i] = capture_loss_scales(y, learning, synthetic, noise)
        elif not modern and learning.get("rms_loss_normalization") and waveform == "mse":
            exponent = learning["rms_loss_normalization_exponent"]/2
            reference = 10**(-18/10)
            scales = [(reference / max(10**(-58/10), mean_power(y)))**exponent
                      if i not in synthetic_indices or not learning.get("synthetic_mute_reference_rms")
                      else 1. for i, (_, y, _) in enumerate(train)]
        chunks = [[(i, offset) for offset in range(0, len(x)-context-frames+1, frames)]
                  for i, (x, _, _) in enumerate(train)]
        if not any(len(windows) >= (batch if use_recipe else 1) for windows in chunks):
            raise ValueError("No complete Fast CPU window. Reduce NY or provide longer audio.")
        from .gpugrad_model import native_training_storage
        moment_storage = native_training_storage(2*sum(p.size for p in model.params))
        moments = []
        moment_offset = 0
        for parameter in model.params:
            n = parameter.size
            moments.append((moment_storage[moment_offset:moment_offset+n].reshape(parameter.shape),
                            moment_storage[moment_offset+n:moment_offset+2*n].reshape(parameter.shape)))
            moment_offset += 2*n
        inactive_count = member_template.get("inactive_adam_count", 0)
        active_views = None
        inactive_steps = None
        if inactive_count:
            active_views = active_adam_views(model.params, member_template["inactive_adam_spans"])
            inactive_steps = np.full(inactive_count, -1, dtype=np.int64)
        # Independent HyperA2 widths must stay frozen when not selected, also
        # during CPU fallback batches (including AdamW decay and old moments).
        optimizer_views = active_views
        if not model.film and len(audio.active_sides) == 1:
            side = audio.active_sides[0]
            start = sum(len(group) for group in model.groups[:side])
            end = start+len(model.groups[side])
            optimizer_views = ([(i,s) for i,s in active_views if start<=i<end]
                               if active_views is not None else [(i,slice(None)) for i in range(start,end)])
        epoch = step = schedule_step = 0
        previous_batches, previous_seconds, previous_validation = 0, 0., []
        best = float("inf")
        lite_best = float("inf")
        frontier = {"full": [], "lite": []}
        history = list(progress.get("esr_history", [])) if progress.get("esr_history_member") == member else []
        if checkpoint.exists():
            with np.load(checkpoint, allow_pickle=False) as state:
                epoch, step, best = int(state["epoch"]), int(state["step"]), float(state["best"])
                previous_batches = int(state.get("timing_batches", 0))
                previous_seconds = float(state.get("timing_seconds", 0.))
                previous_validation = np.asarray(state.get("timing_validation", []), dtype=float).tolist()
                schedule_step = int(state["schedule_step"]) if "schedule_step" in state else step
                lite_best = float(state["lite_best"]) if "lite_best" in state else float("inf")
                if modern:
                    if "frontier" not in state:
                        raise ValueError("Missing native checkpoint selection state")
                    frontier = json.loads(str(state["frontier"]))
                if "history" in state:
                    history = json.loads(str(state["history"]))
                if inactive_steps is not None:
                    # Legacy native jobs already updated the residual projection.
                    # Keep those moments and their historical clocks as-is.
                    saved_steps = np.asarray(state.get(
                        "inactive_adam_steps", np.full(inactive_count, step if step else -1, dtype=np.int64)))
                    if (saved_steps.shape != (inactive_count,)
                            or not np.issubdtype(saved_steps.dtype, np.integer)
                            or np.any(saved_steps < -1) or np.any(saved_steps > step)):
                        raise ValueError("Invalid inactive Adam clocks")
                    inactive_steps = saved_steps.copy()
                elif "inactive_adam_steps" in state:
                    raise ValueError("Checkpoint is missing its inactive Adam layout")
                for i, (p, (m, v)) in enumerate(zip(model.params, moments)):
                    p[:], m[:], v[:] = state[f"w{i}"], state[f"m{i}"], state[f"v{i}"]
        gpu_resident = None
        resident_requested = gpu_profile_option(audio.gpu, "parametric_resident",
            gpu_option_enabled("PARANAM_CPUGRAD_PARAMETRIC_RESIDENT", None, "auto"))
        if (resident_requested and audio.gpu is not None and not model.static and not model.ir_taps
                and not deterministic and optimizer_views is None
                and optimizer.get("class") in ("Adam", "AdamW")
                and gpu_option_enabled("PARANAM_CPUGRAD_GPU_ADAM", "PARANAM_VULKAN_HYPER", "auto") is not False
                and gpu_option_enabled("PARANAM_CPUGRAD_CONDITIONER",
                                       "PARANAM_VULKAN_FILM" if model.film else "PARANAM_VULKAN_HYPER", "auto") is not False
                and (not spectral_weight or audio.gpu_spectral is not None and audio.gpu.spectral_on_device)
                and (waveform != "dual_file_esr_level" or gpu_profile_option(
                    audio.gpu, "level", gpu_option_enabled("PARANAM_CPUGRAD_GPU_LEVEL", None, "auto")))):
            try:
                from .gpugrad_model import ResidentParametric
                gpu_resident = ResidentParametric(audio.gpu, model, moments)
                print("cpugrad parametric parameters, gradients and Adam resident on GPU", flush=True)
            except (RuntimeError, ValueError, MemoryError, OSError) as exc:
                print(f"WARNING: resident parametric path unavailable ({exc}); using ordinary training", flush=True)
        gpu_adam = None
        gpu_adam_requested = gpu_parametric_option(audio.gpu, "PARANAM_CPUGRAD_GPU_ADAM", "adam", model.film)
        decay = optimizer.get("weight_decay", DEFAULT_WEIGHT_DECAY)
        adam_supported = (optimizer.get("class") == "AdamW" or
                          (optimizer.get("class") == "Adam" and
                           (decay == 0 or gpu_capability(audio.gpu,"gpu_adam_coupled",False))))
        if (gpu_resident is None and gpu_adam_requested and audio.gpu is not None
                and not model.static and optimizer_views is None and not (model.film and deterministic)
                and not audio.gpu.devices
                and gpu_capability(audio.gpu, "gpu_adam", False)
                and adam_supported and (audio.gpu.single_submit or audio.gpu.split_submit)):
            try:
                audio.gpu.configure_gpu_adam(model.params, moments)
                gpu_adam = audio.gpu
                print(f"cpugrad GPU Adam enabled ({optimizer.get('class')}, weight decay {decay:g})", flush=True)
            except (RuntimeError, ValueError) as error:
                print(f"WARNING: cpugrad GPU Adam unavailable ({error}); using host Adam", flush=True)

        if gpu_adam_requested and not adam_supported and gpu_resident is None:
            print("cpugrad GPU Adam not active: native optimizer mode unavailable", flush=True)

        def sync_gpu_adam_state():
            nonlocal gpu_resident
            if gpu_resident is not None:
                if native_parametric is not None and native_parametric.resident_optimizer and not native_parametric.resident_active():
                    native_parametric.resident_optimizer = False
                    gpu_resident = None
                    print("Native GPU resident optimizer transferred to native host Adam for incompatible batch geometry/loss", flush=True)
                else:
                    gpu_resident.sync()
            if gpu_adam is not None:
                gpu_adam.finish_gpu_adam(model.params)
                gpu_adam.get_gpu_adam_state(moments)

        defer_gpu_adam = (gpu_adam is not None and not (profile or deterministic)
                          and clip is None and not model_config.get("check_nonfinite_gradients")
                          and gpu_capability(gpu_adam, "gpu_adam_async", False)
                          and gpu_profile_option(gpu_adam, "async_adam",
                              gpu_option_enabled("PARANAM_CPUGRAD_ASYNC_ADAM", None, "auto")))

        if spec.get("static_captures") is not None:
            # Publish the restored member's history before its first epoch.
            # Otherwise the queue can briefly show the preceding member's ESR.
            train_scores = []  # static jobs no longer calculate Train ESR
            progress_write(member=member, epoch=epoch, completed_epoch=epoch,
                           esr_history=history, esr_history_member=member,
                           best_esr=best if np.isfinite(best) else None,
                           best_train_esr=min(train_scores, default=None), best_validation=None)
        base_rates = (options["learning_rate"], options.get("hypernetwork_learning_rate", options["learning_rate"]))
        def epoch_limit():
            return read(job / "epoch-target.json", {}).get("epochs", prefs["epochs"])
        best_path = job / f"member-{member}" / ("model.nam" if capture else "model_parametric.pnam")
        checkpoint_candidates_dir = best_path.parent / "native-selection"
        if modern and frontier["full"]:
            save(best_path, _selected_payload(checkpoint_candidates_dir, frontier, method, alpha, model.film))
        # A fresh shuffle from canonical windows each epoch makes native resume
        # independent of how many epochs ran in this process.
        from contextlib import nullcontext
        if deterministic:
            from threadpoolctl import threadpool_limits
        timing = BatchTiming(previous_batches, previous_seconds)
        timing.validation_times.extend(v for v in previous_validation if np.isfinite(v) and v >= 0)
        progress_write(iterations_per_second=timing.iterations_per_second)
        timer = PhaseTimer(enabled=profile)
        # A2 and its training audio use cpugrad. GPU conditioner and Adam
        # sessions are optional companions; the host implementations remain
        # the fallback and can be selected independently.
        device_net = None
        device_data = None
        resident_data = None
        spectra_cache_active = False
        film_net = None
        conditioner_requested = gpu_parametric_option(audio.gpu, "PARANAM_CPUGRAD_CONDITIONER",
                                                      "film" if model.film else "hyper", model.film)
        gpu_conditioner = None
        gpu_conditioner_enabled = False
        if (conditioner_requested and audio.gpu is not None
                and not model.static and not (model.film and deterministic)
                and gpu_capability(audio.gpu, "conditioner", False)):
            if audio.gpu.configure_conditioner(model):
                gpu_conditioner = audio.gpu
                gpu_conditioner_enabled = True
                print("cpugrad GPU HyperA2/FiLM conditioner enabled", flush=True)
            else:
                gpu_conditioner_enabled = False
        elif conditioner_requested is True and not model.static and audio.gpu is not None:
            gpu_conditioner_enabled = False
            print("WARNING: cpugrad GPU conditioner unavailable; using host conditioner", flush=True)
        reference_host = bool(getattr(audio.gpu, "backend", None) == "cpugrad" and not deterministic and not model.static and not model.film
                              and gpu_resident is None and os.environ.get("PARANAM_CPUGRAD_HOST_EIGEN") != "0")
        # CPU and GPU compatibility paths use the same native conditioner;
        # deterministic jobs retain the original arithmetic/ordering.
        native_conditioner = (not deterministic and not model.static and
                              gpu_conditioner is None and gpu_resident is None and
                              (reference_host or audio.gpu is None or
                               getattr(audio.gpu,"backend",None) == "cpugrad"))
        if native_conditioner and model.film and model.enable_host_film():
            print("cpugrad native FP32 host FiLM enabled", flush=True)
        elif native_conditioner and not model.film and model.enable_host_hyper():
            print("cpugrad native FP32 host HyperA2 enabled", flush=True)
        if reference_host and gpu_adam is None and optimizer.get("class") == "Adam":
            print("cpugrad native FP32 host Adam preferred", flush=True)
        cpu_validation = audio.gpu is not None and gpu_profile_option(
            audio.gpu, "cpu_validation", gpu_option_enabled("PARANAM_VULKAN_ASYNC_VALIDATION", None, "auto"),
            default=bool(options.get("fast_cpu_vulkan_async_validation")))
        if audio.gpu is not None and hasattr(audio.gpu, "set_packed_cache_limit"):
            audio.gpu.set_packed_cache_limit(len(train) + 1)
        resident_option = gpu_profile_option(audio.gpu, "resident", gpu_option_enabled(
            "PARANAM_CPUGRAD_DATA", "PARANAM_VULKAN_DATA", "auto"), default=True)
        if (resident_option and not model.ir_taps and gpu_capability(audio.gpu, "resident")
                and (audio.gpu.single_submit or audio.gpu.split_submit)):
            from .gpugrad_model import audio_cache_candidates, print_audio_cache
            wants_spectra = (spectral_weight > 0 and audio.gpu_spectral is not None
                and getattr(audio.gpu, "supports_target_spectra", False)
                and gpu_profile_option(audio.gpu, "spectra_cache",
                    gpu_option_enabled("PARANAM_CPUGRAD_SPECTRA_CACHE", None, "auto")))
            try:
                cache_validation = not cpu_validation and getattr(audio.gpu, "supports_evaluation_prediction", False)
                cache_captures = train + splits["validation"] if cache_validation else train
                for block, inputs, targets in audio_cache_candidates(cache_captures, pair=audio.gpu):
                    try:
                        target_offsets = None
                        if wants_spectra:
                            target_offsets = [targets[index] + position + context
                                              for windows in chunks for index, position in windows
                                              if targets[index] >= 0 and index not in synthetic_indices]
                            target_offsets = target_offsets or None
                        cached = (audio.gpu.attach_data(block, target_offsets) if target_offsets is not None
                                  else audio.gpu.attach_data(block))
                        if target_offsets is not None and cached:
                            try:
                                audio.gpu.use_target_spectra(True)
                                spectra_cache_active = True
                            except (RuntimeError, MemoryError) as error:
                                print(f"WARNING: GPU FFT cache unavailable ({error}); using uncached spectra.", flush=True)
                                audio.gpu.attach_data(block)
                        resident_data = inputs[:len(train)], targets[:len(train)]
                        if cache_validation:
                            audio.gpu.validation_resident_inputs = inputs[len(train):]
                            cached_validation = int(np.count_nonzero(audio.gpu.validation_resident_inputs >= 0))
                            print(f"Validation audio resident on cpugrad: {cached_validation}/{len(splits['validation'])} captures", flush=True)
                        print_audio_cache(block, resident_data[0],
                                          "cpugrad optimizer + validation" if cache_validation else "cpugrad optimizer")
                        break
                    except (RuntimeError, MemoryError) as error:
                        print(f"WARNING: resident audio allocation failed ({error}); trying a smaller cache", flush=True)
                if resident_data is None:
                    print("WARNING: training audio stays in system memory", flush=True)
            except (RuntimeError, MemoryError) as error:
                print(f"WARNING: training audio stays in system memory ({error})", flush=True)
            finally:
                block = None
        if audio.gpu is not None:
            owner = device_net if device_net is not None else audio.gpu
            for name, engine in (("resident training" if device_net is not None else "training", owner),
                                 ("evaluation/fallback", audio.gpu if device_net is not None else None)):
                if engine is None or not hasattr(engine, "kernel_report"):
                    continue
                try:
                    for record in engine.kernel_report():
                        cfg = record["config"]
                        if cfg is not None:
                            print(f"Vulkan kernels ({name}, {record['width']} GPU {record['gpu']}, "
                                  f"{record['device']}, batch {record['batch']}): "
                                  + json.dumps(cfg, separators=(",", ":")), flush=True)
                except (RuntimeError, ValueError, AttributeError) as error:
                    print(f"WARNING: Vulkan kernel diagnostics unavailable ({error})", flush=True)
        # Fix validation placement at startup from the saved profile or explicit override.
        cpu_spare = max(0, available_cpu_workers() - workers) if audio.gpu is None else 0
        cpu_async = (audio.gpu is None and not deterministic and cpu_spare >= 2
                     and os.environ.get("PARANAM_FAST_CPU_ASYNC_VALIDATION", "1") != "0")
        async_validation = cpu_validation or cpu_async
        validation_workers = (min(4, cpu_spare-1) if cpu_async else
                              max(1, min(workers, int(os.environ.get("PARANAM_VULKAN_VALIDATION_THREADS", "4"))))
                              if async_validation else 1)
        completed_epoch = epoch
        separate_lite = use_recipe and not model.film
        pending_epoch = None

        def evaluate(model, audio, pool, epoch, limit, timer, background=False, train_only=False, epoch_rate=None):
            def report(**updates):
                if not background:
                    progress_write(**updates)
            def show(message):
                if not background:
                    print("\r" + epoch_line(epoch+1, epoch_limit(), label, 1, message,
                                            epoch_rate if epoch_rate is not None else progress.get("epoch_iterations_per_second")), end="", flush=True)
            def cancelled():
                return not background and interrupted()
            metrics = {}
            for split in (("validation",) if model.static else
                          ("train_evaluation",) if train_only else ("validation", "train_evaluation")):
                if split == "train_evaluation" and not train_only:
                    if not train_esr_due(train_esr_every, epoch+1, limit, method):
                        continue
                split_started = time.perf_counter()
                phase = "Validation ESR" if split == "validation" else "Train ESR"
                report(message=phase, training_phase=phase, batch_fraction=1)
                show(phase)
                # Every window of every capture is queued at once so all
                # workers stay busy; errors are summed afterwards in the
                # serial window order, keeping the float64 totals identical.
                queued = []
                for i, (x, y, p) in enumerate(splits[split]):
                    if split == "validation" and i in excluded_validation:
                        continue
                    if split == "train_evaluation" and not capture and i in synthetic_indices:
                        # Rows match the train indices; a synthetic mute has no meaningful ESR
                        # denominator (as paranam.evaluation.TrainEvaluator).
                        continue
                    target = y[context:]
                    power = np.sum(target**2, dtype=np.float64)
                    if power == 0:
                        continue
                    w = model.forward(p)
                    if audio.gpu is not None:
                        queued.append((i, power, [(w, x[pos:pos+frames+context], target[pos:pos+frames])
                                                  for pos in range(0, len(target), frames)]))
                        continue
                    queued.append((i, power, [
                        pool.submit(audio.window, w, x[pos:pos+frames+context], target[pos:pos+frames], False)
                        for pos in range(0, len(target), frames)]))
                if audio.gpu is not None:
                    # Windows of every capture go to the GPU a batch at a time (weights per window);
                    # each capture's errors are then summed in window order, as on the CPU.
                    jobs = [job for _, _, windows in queued for job in windows]
                    results = []
                    last_report = 0.
                    group = 8*batch  # windows per call: both sides stay busy, progress and stop stay responsive
                    # Bolt-like evaluation: one set of weights per capture,
                    # resident offsets when available, and separate GPU commands.
                    if getattr(audio.gpu, "supports_evaluation_prediction", False):
                        cached_inputs = getattr(audio.gpu, "validation_resident_inputs", None) if split == "validation" else None
                        groups = ((i, start, windows[start:start+group])
                                  for i, _, windows in queued
                                  for start in range(0, len(windows), group))
                    else:
                        groups = ((None, start, jobs[start:start+group])
                                  for start in range(0, len(jobs), group))
                        cached_inputs = None
                    for i, start, part in groups:
                        if cancelled():
                            return None
                        if i is None:
                            results.extend(audio.gpu_errors(part))
                        else:
                            offsets = None
                            if cached_inputs is not None and cached_inputs[i] >= 0:
                                offsets = cached_inputs[i] + (start + np.arange(len(part), dtype=np.int64))*frames
                            results.extend(audio.gpu.evaluation_errors(part[0][0],
                                [x for _, x, _ in part], [t for _, _, t in part], offsets))
                        now = time.monotonic()
                        if now-last_report >= .5:
                            message = f"{phase}: {100*len(results)/len(jobs):.0f}%"
                            report(message=message)
                            show(message)
                            last_report = now
                    done = iter(results)
                    queued = [(i, power, [_Done(next(done)) for _ in windows]) for i, power, windows in queued]
                scores = []
                last_report = 0.
                for i, power, windows in queued:
                    error = np.zeros(2)
                    for n, future in enumerate(windows, 1):
                        # interrupted() reads request files: skip it for results the GPU already computed
                        # (checked once per group above), as it cost more than the validation forwards.
                        if not isinstance(future, _Done) and cancelled():
                            for _, _, pending in queued:
                                for f in pending:
                                    f.cancel()
                            return None
                        error += future.result()
                        now = time.monotonic()
                        if now-last_report >= .5:
                            message = f"{phase}: capture {i+1}/{len(splits[split])}, {100*n/len(windows):.0f}%"
                            report(message=message)
                            show(message)
                            last_report = now
                    scores.append(error/power)
                if not scores:
                    raise ValueError("Validation requires non-silent audio")
                metrics[split] = np.mean(scores, axis=0).tolist()
                timer.add(split, time.perf_counter()-split_started)
            return metrics

        def commit_epoch(epoch, model, moments, step, schedule_step, inactive_steps, metrics, timer, total, skipped, epoch_rate=None, cumulative_rate=None, timing_snapshot=None):
            nonlocal best, lite_best, frontier, history, completed_epoch
            checkpoint_started = time.perf_counter()
            progress_write(message="Saving checkpoint")
            lite, full = metrics["validation"]
            tl, tf = metrics.get("train_evaluation", (None, None))
            record = dict(epoch=epoch, full=full, lite=lite, mean=(lite+full)/2)
            if tf is not None:
                record.update(train_full=tf, train_lite=tl)
            replace_full = full < best
            replace_lite = lite < lite_best if separate_lite else replace_full
            if modern:
                previous_frontier = copy.deepcopy(frontier)
                for size, val, train_esr in (("full", full, tf), ("lite", lite, tl)):
                    if size == "lite" and model.film:
                        continue
                    frontier[size] = _select_native(frontier[size], dict(epoch=epoch, val=val, train=train_esr), method, alpha)
                changed = frontier != previous_frontier
                best, lite_best = min(best, full), min(lite_best, lite)
            else:
                changed = replace_full or replace_lite
            if changed:
                if not modern:
                    best = min(best, full)
                    if replace_lite:
                        lite_best = lite
                payload = model.export()
                current = read(job / "spec.json", spec)
                payload["metadata"].update(current["model"].get("metadata", {}))
                if capture:
                    export_capture = current["static_captures"][member]
                    for sub in payload["config"]["submodels"]:
                        from .trainable_ir import split_nam
                        wave, _ = split_nam(sub["model"])
                        weights = wave["weights"]
                        weights[-1] /= normalization
                        wave["config"]["head_scale"] = weights[-1]
                    for m in [payload, *[s["model"] for s in payload["config"]["submodels"]]]:
                        m["metadata"].update(export_capture.get("metadata", {}), name=export_capture["name"])
                backend_name = ("Fast CPU (Mike Oliphant)" if audio.gpu is None
                                else f"cpugrad GPU (gpugrad/Vulkan, {audio.gpu.device})")
                training = dict(backend=backend_name, optimizer=optimizer.get("class", "Adam"),
                    waveform_loss=waveform, mrstft_weight=spectral_weight, validation_reference="full",
                    validation_esr=full, validation_esr_full=full, validation_esr_lite=lite,
                    train_esr_full=tf, train_esr_lite=tl, epoch=epoch, epoch_full=epoch, epoch_lite=epoch)
                if not modern and separate_lite and best_path.exists() and not (replace_full and replace_lite):
                    previous = read(best_path)
                    boundary = payload["config"]["submodels"][1]["weight_offset"]
                    old_training = previous["metadata"]["training"]
                    if not replace_lite:
                        payload["weights"][:boundary] = previous["weights"][:boundary]
                        old_size = "lite"
                    else:
                        payload["weights"][boundary:] = previous["weights"][boundary:]
                        old_size = "full"
                        for key in ("validation_esr", "epoch"):
                            training[key] = old_training[key]
                    for stem in ("validation_esr", "train_esr", "epoch"):
                        key = f"{stem}_{old_size}"
                        training[key] = old_training[key]
                payload["metadata"]["training"] = training
                if modern:
                    training.update(checkpoint_method=method, checkpoint_alpha=alpha,
                                    deterministic_training=deterministic, seed=training_seed,
                                    batch_seed=training_seed + member)
                    save(checkpoint_candidates_dir / f"epoch-{epoch:06d}.json", payload)
                else:
                    save(best_path, payload)
            history = [r for r in history if r["epoch"] < epoch] + [record]
            state = dict(epoch=epoch, step=step, best=best, lite_best=lite_best,
                         history=json.dumps(history), normalization=normalization)
            if timing_snapshot is not None:
                state["timing_batches"], state["timing_seconds"] = timing_snapshot
                state["timing_validation"] = np.asarray(timing.validation_times, dtype=np.float64)
            if modern:
                state["frontier"] = json.dumps(frontier)
                state["schedule_step"] = schedule_step
            if inactive_steps is not None:
                state["inactive_adam_steps"] = inactive_steps
            for i, (p, (m, v)) in enumerate(zip(model.params, moments)):
                state.update({f"w{i}":p, f"m{i}":m, f"v{i}":v})
            atomic(checkpoint, lambda stream: np.savez(stream, **state))
            if modern and changed:
                save(best_path, _selected_payload(checkpoint_candidates_dir, frontier, method, alpha, model.film))
                retained = {f"epoch-{item['epoch']:06d}.json" for entries in frontier.values() for item in entries}
                for path in checkpoint_candidates_dir.glob("epoch-*.json"):
                    if path.name not in retained:
                        path.unlink(missing_ok=True)
            resume_info = dict(completed_epoch=epoch, restart_epoch=epoch+1,
                global_step=schedule_step, adam_step=step, best_esr=best,
                iterations_per_second=cumulative_rate, epoch_iterations_per_second=epoch_rate,
                elapsed=progress.get("elapsed", 0),
                eta=timing.remaining(max(0, epoch_limit()-epoch)*total, max(0, epoch_limit()-epoch)))
            if spec.get("static_captures") is not None:
                resume_info.update(esr_history=list(history),
                                   best_train_esr=min((r["train_full"] for r in history if not model.static and "train_full" in r),
                                                      default=None))
            save(job / f"resume-{member}.json", resume_info)
            timer.add("checkpoint", time.perf_counter()-checkpoint_started)
            timer.report(epoch, total, job / "fast-cpu-profile.jsonl")
            progress_write(epoch=epoch, completed_epoch=epoch, batch_fraction=1,
                           epoch_iterations_per_second=epoch_rate,
                           iterations_per_second=timing.iterations_per_second,
                           training_phase="Validation ESR", validation_esr_full=full, validation_esr_lite=lite,
                           best_esr=best,
                           train_esr_full=tf, train_esr_lite=tl,
                           best_train_esr=min((r["train_full"] for r in history if not model.static and "train_full" in r),
                                              default=None),
                           esr_history=history, esr_history_member=member, resume_available=True,
                           eta=timing.remaining(max(0, epoch_limit()-epoch)*total, max(0, epoch_limit()-epoch)),
                           message="Epoch completed")
            if os.environ.get("PARANAM_COLAB_LIVE_CHECKPOINT") == "1":
                from .colab_backend import LIVE_CHECKPOINT
                from .device_transfer import write_local_checkpoint

                try:
                    write_local_checkpoint(job, spec, job.parent / LIVE_CHECKPOINT)
                except (OSError, ValueError, RuntimeError) as error:
                    print("Colab checkpoint backup unavailable: " + type(error).__name__, flush=True)
            print("\r" + epoch_line(epoch, epoch_limit(), label, 1, "Validation ESR",
                                    epoch_rate)
                  + f" | Full={full:.6g} | Lite={lite:.6g}"
                  + (f" | Train ESR Full={tf:.6g} | Lite={tl:.6g}" if tf is not None else "")
                  + (f" | Skipped batches={skipped}" if skipped else ""), flush=True)
            completed_epoch = epoch

        def finish_pending():
            nonlocal pending_epoch
            if pending_epoch is not None:
                future, args = pending_epoch
                started = time.monotonic()
                if not future.done():
                    progress_write(message="Waiting for CPU ESR")
                metrics = future.result()
                waited = time.monotonic()-started
                timing.validation_times.append(waited)
                commit_epoch(*args[:6], metrics, *args[6:])
                pending_epoch = None

        prefetch_override = gpu_option_enabled("PARANAM_CPUGRAD_PREFETCH", "PARANAM_VULKAN_PREFETCH", "auto")
        double_buffer_enabled = gpu_profile_option(audio.gpu, "double_buffer", gpu_option_enabled(
            "PARANAM_CPUGRAD_DOUBLE_BUFFER", "PARANAM_VULKAN_DOUBLE_BUFFER", "auto"))
        if audio.gpu is not None:
            prefetch_enabled = gpu_profile_option(
                audio.gpu, "prefetch", prefetch_override, default=True
            ) or (prefetch_override is not False and double_buffer_enabled and gpu_capability(audio.gpu, "prefetch"))
        else:
            prefetch_enabled = (not deterministic and cpu_spare > (validation_workers+1 if cpu_async else 0)
                                and os.environ.get("PARANAM_FAST_CPU_PREFETCH", "1") != "0")
        if prefetch_enabled and audio.gpu is not None:
            print("cpugrad GPU: asynchronous batch preparation (two host buffers)", flush=True)

        def configure_uploads():
            owner = device_net if device_net is not None else audio.gpu
            if (not gpu_capability(audio.gpu, "prefetch") or not prefetch_enabled
                    or not double_buffer_enabled):
                return owner, False
            cached_data = device_data if device_net is not None else resident_data
            all_resident = cached_data is not None and all(np.all(offsets >= 0) for offsets in cached_data)
            if all_resident and (not spectral_weight or getattr(owner, "spectral_on_device", True)):
                return owner, False
            count = owner.enable_batch_uploads()
            print(f"GPU double buffering: {count} engines enabled" if count else
                  "GPU double buffering unavailable; using host prefetch", flush=True)
            return owner, count > 0

        upload_owner, gpu_uploads = configure_uploads()
        native_parametric = None
        # The old, pre-recipe trainer used unweighted MSE including its short
        # final batches. Recipe-v1 jobs keep their own loss and LR clock.
        native_learning = learning if use_recipe else {"waveform_loss":"mse"}
        native_scales = scales if use_recipe else [1.]*len(train)
        native_spectral = spectral_weight if use_recipe else 0.
        native_reduction = reduction if use_recipe else 1.
        strict_finite = not modern and not bool(model_config.get("check_nonfinite_gradients"))
        # GPU binds just the selected independent group, so only structural
        # holes need explicit views; the CPU binds both groups.
        gpu_views = optimizer_views if inactive_count else None
        if ((not model.ir_taps or model.static)
                and getattr(audio.gpu, "backend", None) == "cpugrad"
                and device_net is None and film_net is None
                and waveform in ("dual_file_esr", "mse", "dual_file_esr_level", "segment_esr")
                and (not native_spectral or backend == "native-audiofft")
                and optimizer.get("class","Adam") in ("Adam", "AdamW") and (clip is None or clip >= 0)):
            from .gpugrad_model import NativeHostParametric
            native_parametric = NativeHostParametric.try_create(
                audio.gpu, model, moments, train, resident_data, native_learning, energies, native_scales,
                spectral_scales, native_reduction, native_spectral, synthetic_indices,
                resident_optimizer=gpu_resident is not None, device_conditioner=gpu_conditioner is not None,
                device_adam=gpu_adam is not None, async_adam=defer_gpu_adam,
                host_prefetch=prefetch_enabled, device_prefetch=gpu_uploads,
                activation_reuse=gpu_reuse_enabled(audio.gpu), ir_workers=workers,
                gpu_spectral=bool(audio.gpu_spectral is not None and audio.gpu.spectral_on_device),
                optimizer_views=gpu_views, legacy_clock=not modern, strict_finite=strict_finite,
                profiling=profile, clip_zero=clip==0)
            if native_parametric is not None:
                print(f"Native C++ GPU step: {len(native_parametric.eligible)}/{len(train)} compatible captures "
                      f"({native_parametric.resident_count} audio resident; "
                      f"resident optimizer={native_parametric.resident_optimizer}, device conditioner={native_parametric.device_conditioner}, "
                      f"device Adam={native_parametric.device_adam})",flush=True)
        if (audio.gpu is None and (not model.ir_taps or model.static)
                and cpugrad_cpu_selected() and backend in ("native-audiofft","native-pffft")
                and waveform in ("mse","dual_file_esr","dual_file_esr_level","segment_esr")
                and optimizer.get("class","Adam") in ("Adam","AdamW")):
            from .gpugrad_model import NativeHostCpu
            reuse = os.environ.get("PARANAM_FAST_CPU_REUSE_ACTIVATIONS","auto")
            native_parametric = NativeHostCpu.try_create(
                audio,model,moments,train,native_learning,energies,native_scales,spectral_scales,native_reduction,
                native_spectral,synthetic_indices,batch,workers,
                reuse=="1" or (reuse=="auto" and getattr(audio,"_cpu_reuse",True)),
                bool(model_config.get("check_nonfinite_gradients")),deterministic=deterministic,
                optimizer_views=optimizer_views,legacy_clock=not modern,strict_finite=strict_finite,profiling=profile)
            if native_parametric is not None:
                # The native CPU session reads directly from registered captures.
                # No host prepare/prefetch thread is needed.
                prefetch_enabled = False
                print(f"Native C++ CPU trainer: {len(native_parametric.eligible)}/{len(train)} captures "
                      "(conditioner + acoustic + loss + Adam)",flush=True)
        if audio.gpu is None and prefetch_enabled:
            print("Fast CPU: asynchronous batch preparation (two host buffers)",flush=True)
        if audio.gpu is not None:
            print("cpugrad effective GPU options: " + json.dumps(dict(
                saved=getattr(audio.gpu,"benchmark_options",{}),
                host_workers=workers,
                resident_parameters=gpu_resident is not None,
                native_host_parametric=native_parametric is not None,
                resident_audio_precision=getattr(getattr(audio.gpu, "_resident_audio", None), "dtype", np.dtype("float32")).name,
                gpu_conditioner=gpu_conditioner_enabled or gpu_resident is not None,
                gpu_adam=gpu_adam is not None or gpu_resident is not None,
                async_adam=bool(defer_gpu_adam),
                resident_captures=0 if resident_data is None else int(np.count_nonzero(resident_data[0] >= 0)),
                resident_validation_captures=int(np.count_nonzero(getattr(audio.gpu, "validation_resident_inputs", np.empty(0, np.int64)) >= 0)),
                total_validation_captures=len(splits["validation"]),
                packed_recording_limit=getattr(audio.gpu, "packed_recording_limit", None),
                total_captures=len(train),
                target_fft_cache=spectra_cache_active,
                gpu_mrstft=audio.gpu_spectral is not None and getattr(audio.gpu,"spectral_on_device",False),
                host_prefetch=bool(prefetch_enabled), double_buffer=bool(gpu_uploads),
                activation_reuse=gpu_reuse_enabled(audio.gpu), cpu_validation=bool(cpu_validation),
                gradient_clip=clip, check_nonfinite=bool(model_config.get("check_nonfinite_gradients")),
                cpu_isa=os.environ.get("PARANAM_CPUGRAD_CPU_ISA","baseline"),
                cpu_amx=os.environ.get("PARANAM_CPUGRAD_CPU_AMX","0"),
                audio_cache_native_budget_mib=round((getattr(audio.gpu, "data_budget_bytes", 0) or 0) / 1024**2, 1),
                audio_cache_limit_mb=os.environ.get("PARANAM_VULKAN_AUDIO_CACHE_MB"),
            ), separators=(",",":")), flush=True)

        def prepare(windows, slot=0):
            prepared = prepare_training_batch(
                windows, train, context, frames, batch, gpu=audio.gpu, gpu_spectral=audio.gpu_spectral is not None,
                hyper_data=device_data, device_hyper=device_net is not None, resident_data=resident_data,
                use_recipe=use_recipe, modern=modern, waveform=waveform, spectral_weight=spectral_weight,
                synthetic_indices=synthetic_indices, learning=learning, energies=energies, scales=scales,
                spectral_scales=spectral_scales, reduction=reduction,
                device_waveform=device_net is not None and device_net.waveform_supported,
                defer_resident_targets=gpu_resident is None and device_net is None)
            _, _, samples, targets, offsets, coefficients, hyper = prepared
            tickets = []
            # Waveform-only commands have no transfer slots; don't enqueue a
            # ticket that would survive into the following spectral batch.
            cpugrad = getattr(upload_owner, "backend", None) == "cpugrad"
            if (gpu_uploads and (offsets is None or
                                 (spectral_weight and not getattr(upload_owner, "spectral_on_device", True)))
                    and (coefficients is not None or cpugrad)
                    and (hyper or not isinstance(samples,list))
                    and not (hyper and device_net.waveform_supported and not np.any(coefficients[:, 3]))):
                owner = device_net if hyper else audio.gpu
                if owner is upload_owner:
                    tickets = owner.prefetch_batch(samples, targets, slot)
            return prepared, tickets

        from .gpugrad_model import NativeTrainingDriver
        training_driver = NativeTrainingDriver(getattr(native_parametric, "lib", None))
        if async_validation:
            label_esr = "Validation ESR" if model.static else "Validation ESR / Train ESR"
            print(f"{'Fast CPU' if cpu_async else 'Vulkan'}: asynchronous CPU {label_esr} ({validation_workers} threads)", flush=True)
        with (threadpool_limits(limits=1) if deterministic else nullcontext()), ThreadPoolExecutor(workers) as pool, \
                (ThreadPoolExecutor(validation_workers) if async_validation else nullcontext()) as validation_pool, \
                (ThreadPoolExecutor(1) if async_validation else nullcontext()) as coordinator, \
                (ThreadPoolExecutor(1, thread_name_prefix="vulkan-prefetch") if prefetch_enabled else nullcontext()) as prefetch_pool:
            def execute_epoch(current_epoch):
                nonlocal epoch, step, schedule_step, timer, pending_epoch, gpu_resident, gpu_conditioner_enabled
                if current_epoch != epoch:
                    raise RuntimeError("Native epoch index disagrees with checkpoint")
                rng = np.random.default_rng(training_seed + member + epoch*1009)
                batches = training_driver.plan(chunks, rng, batch, use_recipe, modern)
                total = len(batches)
                if device_net is not None:
                    device_net.reuse_remaining=max(0,epoch_limit()-epoch)*total
                skipped = 0
                epoch_batch_seconds = 0.
                epoch_batch_count = 0
                # Phase timing is enabled only by Performance profiling.
                gpu_ms_total, gpu_ms_count = {}, {}
                last_report = 0.
                progress_write(status="running", member=member, epoch=epoch+1, completed_epoch=completed_epoch,
                               epochs=epoch_limit(), train_batches=total, batch_fraction=0,
                               batches_completed=0, iterations_per_second=timing.iterations_per_second,
                               epoch_iterations_per_second=None, training_phase="Training",
                               eta=timing.remaining(max(0, epoch_limit()-epoch)*total, max(0, epoch_limit()-epoch)),
                               message="Training " + label)
                print("\r" + epoch_line(epoch+1, epoch_limit(), label, 0, "Training"), end="", flush=True)

                def report_batch(done, started, count=1, elapsed=None):
                    nonlocal last_report, epoch_batch_seconds, epoch_batch_count
                    # Native blocks report aggregate wall time without inflating
                    # the iteration count or including checkpoint/pause downtime.
                    elapsed = time.perf_counter()-started if elapsed is None else elapsed
                    for _ in range(count):
                        timing.record(elapsed/count)
                    if elapsed > 0:
                        epoch_batch_seconds += elapsed
                        epoch_batch_count += count
                    now = time.monotonic()
                    if now-last_report >= .5 or done == total:
                        fraction = done / total
                        remaining = total-done + max(0, epoch_limit()-epoch-1)*total
                        epoch_rate = epoch_batch_count / epoch_batch_seconds if epoch_batch_seconds > 0 else None
                        progress_write(batch_fraction=fraction, batches_completed=done,
                                       epoch_iterations_per_second=epoch_rate,
                                       epochs=epoch_limit(), iterations_per_second=timing.iterations_per_second,
                                       eta=timing.remaining(remaining, max(1, epoch_limit()-epoch)),
                                       skipped_batches=skipped)
                        print("\r" + epoch_line(epoch+1, epoch_limit(), label, fraction, "Training",
                                                epoch_rate), end="", flush=True)
                        last_report = time.monotonic()


                # The engine dispatches the complete resident schedule, while
                # Python only prepares input for batches requiring a fallback.
                native_schedule = native_parametric.prepare_schedule(batches) if native_parametric is not None else None
                if native_schedule is not None and getattr(native_parametric,"strict_native_schedule",False):
                    # An optimized device session owns state across updates. Do not mix
                    # it with an incompatible batch that may deactivate that session.
                    if (any(item is None for item in native_schedule) or
                        (native_parametric.resident_optimizer and gpu_resident is None) or
                        (native_parametric.device_conditioner and not gpu_conditioner_enabled)):
                        native_schedule = None
                native_rates = ([rates_for_update(model_config.get("lr_scheduler"), base_rates,
                                                 epoch, (schedule_step if modern else step)+i) for i in range(total)]
                                if native_schedule is not None else None)
                next_batch = prefetch_pool.submit(prepare, batches[0], 0) if prefetch_pool is not None and batches and native_schedule is None else None

                def poll_batches(_done):
                    action = member_action() if pending_epoch is not None else None
                    if action in ("stop", "pause", "switch_device"):
                        finish_pending()
                        if action == "switch_device":
                            progress_write(status="paused", batch_fraction=0,
                                           message="Device switch: complete native epoch checkpoint saved")
                            return False
                    if interrupted():
                        finish_pending()
                        interrupted()
                        return False
                    return True

                def native_progress(done, count, rejected, elapsed):
                    nonlocal step, schedule_step, skipped
                    step += count-rejected
                    schedule_step += count if modern else count-rejected
                    skipped += rejected
                    if profile:
                        phases = native_parametric.phase_totals()
                        for name, seconds in phases.items():
                            timer.add(name,seconds)
                        timer.add("native dispatch overhead",max(0.,elapsed-sum(phases.values())))
                        if not getattr(native_parametric,"cpu",False):
                            for phase,(ms,n) in native_parametric.gpu_profile().items():
                                gpu_ms_total[phase]=gpu_ms_total.get(phase,0.)+ms
                                gpu_ms_count[phase]=gpu_ms_count.get(phase,0)+n
                    report_batch(done, time.perf_counter(), count, elapsed=elapsed)

                def execute_fallback(index_in_epoch):
                    nonlocal next_batch, step, schedule_step, skipped, gpu_resident, gpu_conditioner_enabled
                    done = index_in_epoch+1
                    windows = batches[index_in_epoch]
                    previous_step = step
                    batch_started = time.perf_counter()
                    # Consume the prepared host slot and immediately launch the
                    # next one. At most one future is in flight, and the GPU sees
                    # batches in exactly the original shuffled order.
                    with timer("batch preparation wait"):
                        prepared, tickets = next_batch.result() if next_batch is not None else prepare(windows)
                        index, p, samples, targets, offsets, coefficients, hyper = prepared
                    if defer_gpu_adam:
                        with timer("adam wait"):
                            gpu_adam.finish_gpu_adam(model.params)
                    if tickets:
                        if getattr(upload_owner, "backend", None) == "cpugrad":
                            upload_owner.select_batch_uploads(tickets)
                        else:
                            from .vulkan_model import select_batch_uploads
                            select_batch_uploads(tickets)
                    if prefetch_pool is not None and done < total:
                        next_batch = prefetch_pool.submit(prepare, batches[done], done % 2)
                    else:
                        next_batch = None
                    if gpu_resident is not None:
                        resident_coefficients = coefficients
                        if resident_coefficients is None:
                            resident_coefficients = waveform_coefficients(
                                targets, learning, energies[index], index in synthetic_indices, scales[index])
                            if index not in synthetic_indices:
                                resident_coefficients[:, 3] = spectral_weight * spectral_scales[index]
                            resident_coefficients[:, 6] = reduction
                        compatible = (len(windows) == batch and all(
                            np.all(resident_coefficients[:, column] == resident_coefficients[0, column])
                            for column in (0, 1, 2, 3, 4, 6)))
                        if compatible:
                            audio_lr, hyper_lr = rates_for_update(
                                model_config.get("lr_scheduler"), base_rates, epoch,
                                schedule_step if modern else step)
                            with timer("resident parametric step"):
                                updated = gpu_resident.step(
                                    p, samples, targets, resident_coefficients, step + 1, audio_lr, hyper_lr,
                                    optimizer.get("weight_decay", DEFAULT_WEIGHT_DECAY),
                                    clip, optimizer.get("class") == "AdamW", offsets=offsets)
                            if tickets:
                                upload_owner.release_batch_uploads(tickets)
                            if not updated:
                                if modern:
                                    schedule_step += 1
                                skipped += 1
                                report_batch(done, batch_started)
                                return step-previous_step
                            step += 1
                            schedule_step += 1
                            report_batch(done, batch_started)
                            return step-previous_step
                        gpu_resident.sync()
                        gpu_resident = None
                        print("cpugrad resident parametric batch incompatible; continuing ordinary training", flush=True)
                    if hyper:
                        # Conditioner, loss and Adam remain on the device.
                        waveform_only = device_net.waveform_supported and not np.any(coefficients[:, 3])
                        with timer("vulkan resident MSE" if waveform_only else "vulkan step"):
                            if waveform_only:
                                squares = device_net.waveform_step(p, samples, targets, offsets, coefficients)
                            elif offsets is None:
                                squares = device_net.step(p, samples, targets, coefficients)
                            else:
                                squares = device_net.step_data(p, offsets, coefficients)
                        if profile:
                            timings = (device_net.waveform_timings(offsets is not None) if waveform_only
                                       else device_net.timings(offsets is not None))
                            for phase, ms in timings.items():
                                gpu_ms_total[phase] = gpu_ms_total.get(phase, 0.) + ms
                                gpu_ms_count[phase] = gpu_ms_count.get(phase, 0) + 1
                        if model_config.get("check_nonfinite_gradients") and not np.isfinite(squares):
                            if modern:
                                schedule_step += 1
                            skipped += 1
                            report_batch(done, batch_started)
                            return step-previous_step
                        audio_lr, hyper_lr = rates_for_update(model_config.get("lr_scheduler"), base_rates, epoch, schedule_step if modern else step)
                        step += 1
                        schedule_step += 1
                        device_net.update(squares, step, audio_lr, hyper_lr)
                        report_batch(done, batch_started)
                        return step-previous_step
                    if device_net is not None:
                        device_net.release()
                    with timer("conditioner forward"):
                        if gpu_conditioner is not None:
                            if gpu_conditioner_enabled:
                                try:
                                    weights = gpu_conditioner.conditioner_forward(model, p)
                                except (RuntimeError, ValueError, MemoryError) as error:
                                    gpu_conditioner_enabled = False
                                    print(f"WARNING: cpugrad GPU conditioner forward failed ({error}); "
                                          "using host conditioner", flush=True)
                                    weights = film_net.forward(p) if film_net is not None else model.forward(p)
                            else:
                                weights = film_net.forward(p) if film_net is not None else model.forward(p)
                        else:
                            weights = film_net.forward(p) if film_net is not None else model.forward(p)
                    if modern and (waveform == "mse" or (index in synthetic_indices and waveform == "segment_esr")) and (
                        not spectral_weight or index in synthetic_indices
                    ):
                        # MSE has a local per-window gradient; avoid a second
                        # native forward when no batch spectral objective is needed.
                        scale = mse_batch_scale(learning, energies[index], index in synthetic_indices, scales[index]) * reduction
                        with timer("native forward + backward (mse)"):
                            if audio.gpu is not None:
                                acoustic = audio.gpu_mse_gradients(weights, samples, targets,
                                                                   scale, pool, offsets)
                            else:
                                acoustic = audio.cpu_mse_gradients(weights, samples, targets, scale, pool)
                    elif use_recipe:
                        acoustic = parametric_gradients(
                            pool, audio, weights, samples, targets, learning, energies[index],
                            index in synthetic_indices, scales[index], spectral_weight, reduction, spectral_scales[index],
                            timer=timer, device_offsets=offsets, prepared_coefficients=coefficients)
                    else:
                        with timer("native forward + backward (mse)"):
                            if audio.gpu is not None:
                                acoustic = audio.gpu_mse_gradients(weights, samples, targets,
                                                                   1., pool, offsets)
                            else:
                                acoustic = audio.cpu_mse_gradients(weights, samples, targets, 1., pool)
                    if tickets and getattr(upload_owner, "backend", None) == "cpugrad":
                        upload_owner.release_batch_uploads(tickets)
                    if profile and audio.gpu is not None:
                        # Read the native timestamps before validation overwrites them.
                        # These are per-submission GPU elapsed times, not additive
                        # wall-clock times (Lite/Full can overlap).
                        spectral_used = bool(use_recipe and spectral_weight and index not in synthetic_indices
                                             and len(windows) == batch and audio.gpu_spectral is not None)
                        for phase, ms in audio.gpu.batch_gpu_timings(spectral=spectral_used).items():
                            gpu_ms_total[phase] = gpu_ms_total.get(phase, 0.) + ms
                            gpu_ms_count[phase] = gpu_ms_count.get(phase, 0) + 1
                    with timer("conditioner backward"):
                        if gpu_conditioner is not None and gpu_conditioner_enabled:
                            try:
                                gradients = gpu_conditioner.conditioner_backward(model, acoustic)
                            except (RuntimeError, ValueError, MemoryError) as error:
                                gpu_conditioner_enabled = False
                                print(f"WARNING: cpugrad GPU conditioner backward failed ({error}); "
                                      "using host conditioner", flush=True)
                                model.forward(p)
                                gradients = film_net.backward(*acoustic) if film_net is not None else model.backward(acoustic)
                        else:
                            gradients = film_net.backward(*acoustic) if film_net is not None else model.backward(acoustic)
                    film_adam = film_net is not None and film_net.optimizer_enabled
                    check_finite = model_config.get("check_nonfinite_gradients")
                    finite = (np.isfinite(gradients) if film_adam else
                              not check_finite or all(np.isfinite(g).all() for g in gradients))
                    if film_adam and not modern and not finite and not check_finite:
                        raise ValueError("Nonfinite native training gradient")
                    if check_finite and not finite:
                        if modern:
                            # Lightning advances the scheduler clock even when
                            # the optimizer has no gradients; Adam's moments do not.
                            schedule_step += 1
                        skipped += 1
                        report_batch(done, batch_started)
                        return step-previous_step
                    audio_lr, hyper_lr = rates_for_update(model_config.get("lr_scheduler"), base_rates, epoch, schedule_step if modern else step)
                    rates = [audio_lr if i == 0 else hyper_lr
                             for group in model.groups for i in range(len(group))]
                    step += 1
                    schedule_step += 1
                    with timer("adam"):
                        if film_adam:
                            film_net.update(gradients, step, audio_lr, hyper_lr)
                        elif gpu_adam is not None:
                            gpu_adam.update_gpu_adam(
                                model.params, gradients, moments, rates, step, clip, optimizer,
                                defer=defer_gpu_adam)
                        else:
                            optimize(model.params, gradients, moments, step, rates, optimizer, clip,
                                     validate=not modern, active_views=optimizer_views, reference_host=reference_host,
                                     native_grouped=not deterministic)
                    report_batch(done, batch_started)
                    return step-previous_step

                if not training_driver.batches(total, batch, step+1, poll_batches,
                        execute_fallback, native_progress, native=native_parametric if native_schedule is not None else None,
                        schedule=native_schedule, rates=native_rates,
                        decay=optimizer.get("weight_decay", DEFAULT_WEIGHT_DECAY),
                        clip=clip, adamw=optimizer.get("class") == "AdamW"):
                    return False
                sync_gpu_adam_state()
                if device_net is not None:
                    device_net.release()
                if film_net is not None:
                    film_net.release()
                if gpu_ms_count:
                    averages = {phase: gpu_ms_total[phase] / count for phase, count in gpu_ms_count.items()}
                    print(f"\nVulkan GPU profile epoch {epoch+1} (mean ms/submission, overlapping phases): "
                          + " | ".join(f"{phase} {ms:.3f}" for phase, ms in averages.items()), flush=True)
                    with (job / "vulkan-gpu-profile.jsonl").open("a", encoding="utf-8") as stream:
                        stream.write(json.dumps(dict(epoch=epoch+1, member=member, mean_ms=averages,
                                                     counts=gpu_ms_count, precision=audio.gpu.precision_report())) + "\n")
                if profile and audio.spectral_cache is not None:
                    stats = audio.spectral_cache.stats()
                    print(f"Fast CPU MRSTFT cache: {stats['hits']} hits, {stats['misses']} misses, "
                          f"{stats['entries']} windows, {stats['bytes']/1048576:.1f} MiB", flush=True)
                epoch_rate = epoch_batch_count / epoch_batch_seconds if epoch_batch_seconds > 0 else None
                # The epoch line already reports this average; detailed timing
                # belongs exclusively to explicit Performance profiling.
                if profile and epoch_rate is not None and audio.gpu is not None:
                    phases = {name: 1000 * seconds / epoch_batch_count
                              for name, seconds in timer.totals.items()}
                    # The phase timers are disjoint during training. Report
                    # unmatched host time as well, excluding validation.
                    total_ms = 1000 * epoch_batch_seconds / epoch_batch_count
                    details = [f"{name} {ms:.3f}" for name, ms in phases.items()]
                    details.append(f"other {max(0., total_ms - sum(phases.values())):.3f}")
                    print(f"\nTraining step timing epoch {epoch+1} (host wall ms/batch, total {total_ms:.3f}): "
                          + " | ".join(details), flush=True)
                cumulative_rate = timing.iterations_per_second
                timing_snapshot = timing.snapshot()
                # Finalize the previous epoch before deciding this epoch's Train ESR
                # cadence or checkpoint selection. Training already overlapped its CPU evaluation.
                finish_pending()
                limit = epoch_limit()
                if async_validation and epoch+1 < limit:
                    snapshot = Model(member_template)
                    for destination, source in zip(snapshot.params, model.params):
                        destination[:] = source
                    snapshot_audio = Audio(snapshot, frames)
                    snapshot_audio.active_sides = audio.active_sides
                    args = (epoch+1, snapshot, [(m.copy(), v.copy()) for m, v in moments],
                            step, schedule_step, None if inactive_steps is None else inactive_steps.copy(),
                            timer, total, skipped, epoch_rate, cumulative_rate, timing_snapshot)
                    future = coordinator.submit(evaluate, snapshot, snapshot_audio, validation_pool,
                                                epoch, limit, timer, True)
                    pending_epoch = (future, args)
                    timer = PhaseTimer(enabled=profile)
                    epoch += 1
                else:
                    validation_started = time.monotonic()
                    if cpu_validation:
                        validation_audio = Audio(model, frames)
                        validation_audio.active_sides = audio.active_sides
                        metrics = evaluate(model, validation_audio, validation_pool, epoch, limit, timer, epoch_rate=epoch_rate)
                    else:
                        metrics = evaluate(model, audio, pool, epoch, limit, timer, epoch_rate=epoch_rate)
                    if metrics is None:
                        return False
                    elapsed = time.monotonic()-validation_started
                    timing.validation_times.append(elapsed)
                    epoch += 1
                    commit_epoch(epoch, model, moments, step, schedule_step, inactive_steps,
                                 metrics, timer, total, skipped, epoch_rate, cumulative_rate, timing_snapshot)
                action = member_action()
                if action in ("stop", "pause", "switch_device") or epoch >= epoch_limit():
                    finish_pending()
                if interrupted():
                    finish_pending()
                    interrupted()
                    return False
                if action == "switch_device" and epoch < epoch_limit():
                    progress_write(status="paused", batch_fraction=1,
                                   message="Device switch: complete native epoch checkpoint saved")
                    return False
                return True

            if not training_driver.epochs(epoch, lambda current: current < epoch_limit(), execute_epoch):
                return
            finish_pending()
            # Measure missing Train ESR only for the selected exported weights,
            # not for every interim validation improvement. Packed selection may
            # combine Lite and Full from different epochs; evaluate both together.
            selected = read(best_path)
            training = selected["metadata"]["training"]
            if model.static:
                # Old best checkpoints can contain Train ESR; no new static export needs it.
                training.update(train_esr_full=None, train_esr_lite=None)
                save(best_path, selected)
            elif any(training.get(f"train_esr_{side}") is None for side in ("full", "lite")):
                selected_model = Model({**member_template, "model": selected})
                selected_audio = Audio(selected_model, frames)
                selected_audio.active_sides = audio.active_sides
                if not cpu_validation:
                    selected_audio.gpu = audio.gpu
                progress_write(message="Train ESR of selected model")
                scores = evaluate(selected_model, selected_audio, pool, epoch-1, epoch,
                                  PhaseTimer(enabled=False), train_only=True)
                if scores is None:
                    return
                lite, full = scores["train_evaluation"]
                for side, value in (("full", full), ("lite", lite)):
                    if training.get(f"train_esr_{side}") is None:
                        training[f"train_esr_{side}"] = value
                save(best_path, selected)
            if not model.static and update_selected_train_esr(history, training):
                # Persist the history as part of the resumable checkpoint, not
                # only in progress.json. Candidate files must also preserve the
                # matching width's metric when a later resume rebuilds best_path.
                if modern:
                    for side in ("full", "lite"):
                        selected_epoch = training.get(f"epoch_{side}", training.get("epoch"))
                        value = training.get(f"train_esr_{side}")
                        if selected_epoch is None or value is None:
                            continue
                        path = checkpoint_candidates_dir / f"epoch-{selected_epoch:06d}.json"
                        if path.exists():
                            candidate = read(path)
                            meta = candidate["metadata"]["training"]
                            if meta.get(f"train_esr_{side}") is None:
                                meta[f"train_esr_{side}"] = value
                                save(path, candidate)
                if checkpoint.exists():
                    with np.load(checkpoint, allow_pickle=False) as saved_state:
                        state = {key: saved_state[key] for key in saved_state.files}
                    state["history"] = json.dumps(history)
                    atomic(checkpoint, lambda stream: np.savez(stream, **state))
                best_train = min((row["train_full"] for row in history if row.get("train_full") is not None),
                                 default=None)
                resume_path = job / f"resume-{member}.json"
                resume_info = read(resume_path, {})
                resume_info.update(esr_history=list(history), best_train_esr=best_train)
                save(resume_path, resume_info)
                progress_write(esr_history=list(history), esr_history_member=member, best_train_esr=best_train)
            if not model.static:
                # Recovery can leave these fields unset, and the selected
                # widths may come from different epochs. Publish the scores
                # of the actual exported weights once they are available.
                progress_write(train_esr_full=training.get("train_esr_full"),
                               train_esr_lite=training.get("train_esr_lite"))
        model_file = read(best_path)
        name = model_file["metadata"].get("name") or "ParaNAM"
        root = Path(spec.get("models_directory") or project / "models" / job.name)
        target = root / (model_basename(name, "ParaNAM") + best_path.suffix)
        exports = progress.get("exports", [])
        member_exports = dict(progress.get("member_exports", dict(zip(map(str, completed), exports))))
        if str(target) in member_exports.values() and member_exports.get(str(member)) != str(target) and capture:
            target = root / capture["id"] / target.name
        elif len(members) > 1 and not capture:
            # Ensemble members publish side by side, never over each other.
            target = root / f"member-{member}" / target.name
        progress_write(message="Calculating export loudness and gain")
        print("Calculating export loudness and gain", flush=True)
        from .export_metadata import finalize_native_export
        # The best_path remains an uncompacted checkpoint snapshot. Only the
        # published model is finalized, so resume and candidate selection
        # never consume rounded decimal values.
        save(target, finalize_native_export(model_file, read(job / "spec.json", spec), member))
        if member not in completed:
            completed.append(member)
        results = dict(progress.get("member_results", {}))
        results[str(member)] = dict(completed_at=time.time(), completed_epoch=progress.get("completed_epoch"),
                                    best_esr=progress.get("best_esr"), best_train_esr=progress.get("best_train_esr"),
                                    esr_history=list(history))
        member_exports[str(member)] = str(target)
        progress_write(completed_members=completed, member_results=results, export=str(target),
                       member_exports=member_exports, exports=[member_exports[k] for k in sorted(member_exports, key=int)])
        if member + 1 < len(members) and read(job / "command.json", {}).get("action") == "switch_device":
            progress_write(status="paused", member=member + 1, eta=None,
                           message="Device switch: native batch member completed")
            return
    incomplete = member_control.pending(job, spec, progress) if spec.get("static_captures") else []
    state = member_control.terminal_status(job, incomplete)
    if state == "completed" and not spec.get("static_captures") and len(members) > 1:
        # Publish the best ensemble member as the job export (the
        # PyTorch worker's chosen member), keeping every member's file.
        results = progress.get("member_results", {})
        member_exports = progress.get("member_exports", {})
        scored = [(results[k].get("best_esr"), k) for k in member_exports
                  if results.get(k, {}).get("best_esr") is not None]
        if scored:
            best_esr, chosen = min(scored)
            progress_write(export=member_exports[chosen], best_esr=best_esr)
    if (state == "completed" and prefs.get("mode") == "active_learning"
            and spec.get("round", 0) + 1 < prefs.get("rounds", 1)):
        # Uncertainty sampling over the trained ensemble, then back to
        # capture: the same proposal the PyTorch worker made, scored
        # from the cpugrad members' exported models.
        from .training import TrainingPaused, TrainingStopped, _propose_captures
        from .workspace import Workspace
        try:
            additions = _propose_captures(Workspace(project), job, spec, progress)
        except (TrainingPaused, TrainingStopped) as error:
            progress_write(status="paused" if isinstance(error, TrainingPaused) else "stopped",
                           eta=None, message="Active learning capture proposal interrupted")
            return
        if additions:
            progress_write(status="needs_captures", completed_at=None, eta=0,
                           additions=len(additions),
                           message=f"{len(additions)} new captures suggested")
            return
    if state != "completed" and incomplete:
        next_member = incomplete[0]
        epoch = int(read(job / f"resume-{next_member}.json", {}).get("completed_epoch") or 0)
        progress_write(member=next_member, epoch=epoch, completed_epoch=epoch, batch_fraction=0)
    progress_write(status=state, completed_at=time.time() if state == "completed" else None, eta=0, message="Fast CPU training " + state)



