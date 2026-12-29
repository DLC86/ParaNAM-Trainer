"""Explicit, app-wide hardware calibration. Training only reads profiles.

The native cache contains validated exact-shape choices, never model data.
A profile is published atomically only after the standalone worker succeeds.
New libraries retain compatible choices; unknown geometries, changed GPU drivers
and cloud jobs use defaults.
"""
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
import time
import uuid

SCHEMA = 5
ENV_CACHE = "PARANAM_VULKAN_TUNE_CACHE_DIR"
ENV_READONLY = "PARANAM_VULKAN_TUNE_READONLY"
# (channels, frames, batch, storage16) in priority order. The packed static
# shapes at the default 8192/16 geometry come first, FP32 before 16-bit, so
# the soft benchmark deadline cannot starve either Lite or Full of the exact
# profile ordinary static training loads.
VULKAN_CASES = ((8,8192,16,0),(3,8192,16,0),(8,8192,16,1),(3,8192,16,1),
                (8,4096,8,1),(3,2048,4,0),(16,4096,8,1),(8,16384,16,1),
                (8,48000,4,1))
# The HyperA2 dense probe runs after the acoustic cases, in time reserved
# from the same soft deadline instead of ahead of them.
DENSE_BUDGET_SECONDS = 15


def root():
    # Identical path in the GUI, frozen worker and ordinary Python worker.
    return Path(os.environ.get("PARANAM_HARDWARE_PROFILE_DIR",
                               str(Path.home() / ".paranam" / "hardware-optimization")))


def identity(backend):
    from . import native_autotune as tune
    from . import gpugrad_model as gpu
    try:
        version = gpu.version() if gpu.available() else "unavailable"
    except RuntimeError:
        version = "unavailable"
    return [SCHEMA, tune.hardware_identity(), version]


def compatible_identity(saved, current):
    """The profile schema and physical host matter, not app/NumPy updates.
    Vulkan's native keys additionally match the exact GPU and driver."""
    if not isinstance(saved,list) or not isinstance(current,list) or len(saved)<2 or len(current)<2 or saved[0]!=current[0]:
        return False
    old,new=saved[1],current[1]
    if isinstance(old,list) and isinstance(new,list) and len(old)==len(new)==6:
        same_engine = (saved[2:]==current[2:] if len(saved)>2 and isinstance(saved[2], str) else True)
        return all(old[i]==new[i] for i in (0,2,3,4)) and same_engine
    return old==new and saved[2:]==current[2:]


def load(backend):
    try:
        data = json.loads((root() / (backend + ".json")).read_text(encoding="utf-8"))
        if not compatible_identity(data.get("identity"), identity(backend)):
            return None
        generation = data.get("generation", "")
        if backend == "vulkan" and (not isinstance(generation, str)
                or len(generation) != 32 or any(c not in "0123456789abcdef" for c in generation)
                or not (root() / generation).is_dir()):
            return None
        return data
    except (OSError, ValueError, TypeError, AttributeError, RuntimeError):
        return None


def reset():
    for backend in ("cpu", "vulkan", "performance-benchmark"):
        (root() / (backend + ".json")).unlink(missing_ok=True)
    # Readers from another process may still own a generation; do not delete
    # their files. They are small, and orphan generations can be cleaned later.


def status():
    return "\n".join(f"{name}: " + ((f"{len(p.get('results', []))} measured cases" if any(r.get("cpu_step_ms") is not None for r in p.get("results", [])) else f"{len(p.get('results', []))} unmeasured reference cases")+(" · imported profile" if p.get("imported") else " · manually edited" if p.get("manual") else "")
        if (p := load(key)) else "Upstream reference defaults (no compatible benchmark)")
        for key, name in (("cpu", "CPU (cpugrad)"), ("vulkan", "GPU (cpugrad)")))


@contextmanager
def env(values):
    previous = {k: os.environ.get(k) for k in values}
    try:
        for k, v in values.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = str(v)
        yield
    finally:
        for k, v in previous.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


@contextmanager
def training_profile(preferences, deterministic=False):
    """No measurement and no profile on cloud or deterministic training."""
    # cpugrad uses the explicit tuning choices below. Legacy Vulkan cache
    # files are never applied to the new engine.
    local = preferences.get("device") not in ("kaggle", "colab", "colab_auto")
    current = load("vulkan") if local and not deterministic else None
    if not current or current.get("engine") == "cpugrad":
        with env({"PARANAM_CPUGRAD_TUNING": os.environ.get("PARANAM_CPUGRAD_TUNING", "1") if local and not deterministic else "0",
                  ENV_CACHE: None, ENV_READONLY: None}):
            yield
        return
    from .fast_cpu_options import canonical_device
    # Legacy GPU aliases (vulkan/kosmickrisp/moltenvk/cuda/mps) are the GPU
    # device now; VULKAN_TRAINING_DEVICES no longer contains them, so a
    # frozen legacy spec must be canonicalized or its profile env
    # (PARANAM_VULKAN_TUNE_*) silently disappears.
    try:
        device = canonical_device(preferences.get("device", "gpu"))[0]
    except ValueError:
        device = preferences.get("device")
    native_gpu = device == "gpu" or bool(
        preferences.get("advanced_training", {}).get("fast_cpu_vulkan"))
    profile = load("vulkan") if local and native_gpu and not deterministic else None
    path = str(root() / profile["generation"]) if profile else None
    validate = bool(profile and (profile.get("manual") or profile.get("identity") != identity("vulkan")))
    with env({ENV_CACHE: path, ENV_READONLY: "1" if profile else None,
              "PARANAM_VULKAN_VALIDATE_PROFILE": "1" if validate else None}):
        yield


def apply_cpu_isa(preferences, deterministic=False):
    if (deterministic or preferences.get("device") in ("kaggle","colab","colab_auto")
            or os.environ.get("PARANAM_FAST_CPU_ISA")):
        return
    if profile := load("cpu"):
        from .fast_cpu_model import _isa_path
        isa = next((r.get("isa") for r in profile.get("results", [])), None)
        if isa in ("baseline","avx512","sve","sve2") and _isa_path(isa) is not None:
            os.environ["PARANAM_FAST_CPU_ISA"] = isa


CPUGRAD_WORKLOAD_LABELS = {
    "static": "Static",
    "hyper": "Parametric (HyperA2)",
    "film": "Parametric (FiLM)",
}

REFERENCE_GPU_UNIFORM = True

CPUGRAD_GPU_OPTIONS = {
    "shared_context": "Shared Full+Lite GPU context",
    "parametric_resident": "Resident parametric training",
    "level": "GPU level loss", "reuse": "Command reuse", "gpu_mrstft": "GPU MRSTFT",
    "resident": "Resident audio", "resident_audio_half": "Resident audio precision", "spectra_cache": "Target FFT cache", "prefetch": "Host prefetch",
    "double_buffer": "Double buffer", "activation_reuse": "Activation reuse",
    "hyper": "GPU HyperA2", "film": "GPU FiLM", "adam": "GPU Adam",
    "gpu_ir": "GPU trainable FIR", "gpu_ir_level": "GPU level loss with FIR",
    "async_adam": "Async Adam", "cpu_validation": "CPU validation", "balance": "Multi-GPU balance",
}


def reference_gpu_options(workload):
    """Original upstream feature combinations; newer paths are opt-in/profile choices."""
    return dict(shared_context=True, level=False, reuse=True, gpu_mrstft=True, resident=True, resident_audio_half=False,
                spectra_cache=workload == "static", prefetch=False,
                double_buffer=False, activation_reuse=False,
                hyper=False, film=False, adam=False, async_adam=False,
                parametric_resident=False, cpu_validation=workload == "static")


def reference_profile(backend):
    """Editable native defaults without training, timing or publishing a profile."""
    from . import gpugrad_model as gpu
    from .fast_cpu_training import available_cpu_workers
    threads = max(1, min(32, 16, available_cpu_workers()))
    isas = [isa for isa in ("baseline","avx512","sve","sve2")
            if isa == "baseline" or gpu.cpu_library_path(isa) != gpu.cpu_library_path("baseline")]
    try:
        amx = gpu._library(gpu.cpu_library_path("baseline")).has("paranam_amx_outer")
    except (RuntimeError, OSError):
        amx = False
    device = gpu.device_name() if backend == "vulkan" else None
    if backend == "vulkan" and not device:
        return None
    rows = []
    for workload in CPUGRAD_WORKLOAD_LABELS:
        row = dict(packed=True, workload=workload, channels=8, frames=8192, batch=16,
                   threads=threads, cpu_isa="baseline", cpu_isas=isas, cpu_amx=False,
                   cpu_amx_benchmark={"status":"not_tested"} if amx else {},
                   cpu_options={"reuse":False,"prefetch":False},
                   cpu_step_ms=None, cpu_epoch_s=None, cpu_validation_ms=None,
                   reference_source="nam-cpu-trainer" if workload == "static" else "bolt-trainer")
        if backend == "cpu":
            rows.append(row)
        else:
            for half in (False, True):
                choices = reference_gpu_options(workload)
                rows.append(dict(row, half=half, device=device, device_index=None,
                                 gpu_status="reference", uniform=REFERENCE_GPU_UNIFORM, max_sums=0,
                                 host_threads=min(8,os.cpu_count() or 1), arithmetic="conventional",
                                 step_options=choices, arithmetic_benchmarks={
                                     mode:{"status":"not_tested"} for mode in GPU_ARITHMETIC_MODES
                                     if half or mode == "conventional"}))
    return dict(identity=identity(backend), generation=None, engine="cpugrad",
                results=rows, completed=time.time())


def cpugrad_workload(preferences):
    if (preferences or {}).get("capture_type") != "parametric":
        return "static"
    recipe = ((preferences or {}).get("advanced_training") or {}).get("hypernetwork_recipe", "")
    return "film" if recipe in ("FiLMA2 Linear", "FiLMA2 Neural") else "hyper"


def cpu_choices(preferences, frames, batch, workers, backend, options, deterministic=False, *, channels=None, workload=None):
    if deterministic or preferences.get("device") in ("kaggle", "colab", "colab_auto"):
        return workers, backend
    if not (profile := load("cpu")):
        # Reset optimization removes the saved profile. The native reference
        # path then remains available, with explicit environment overrides.
        if workload is not None:
            os.environ.setdefault("PARANAM_FAST_CPU_REUSE_ACTIVATIONS", "0")
            os.environ.setdefault("PARANAM_FAST_CPU_PREFETCH", "0")
            if "PARANAM_FAST_CPU_AMX" not in os.environ:
                os.environ.setdefault("PARANAM_CPUGRAD_CPU_AMX", "0")
        return workers, backend
    if profile.get("engine") == "cpugrad":
        workload = workload or cpugrad_workload(preferences)
        rows = [r for r in profile.get("results", [])
                if r.get("workload", "static") == workload and (r.get("packed") is True or (r.get("frames") == frames and r.get("batch") == batch
                     and (channels is None or r.get("channels") in channels)))]
        if rows and not options.get("fast_cpu_threads") and not os.environ.get("PARANAM_FAST_CPU_THREADS"):
            n = rows[0].get("threads")
            if type(n) is int and 1 <= n <= 32:
                workers = min(n, batch)
        isa = next((r.get("cpu_isa") for r in rows if r.get("cpu_isa") in
                    ("baseline", "avx512", "sve", "sve2")), None)
        measured = [r.get("cpu_isa_ms") or {} for r in rows]
        # A unanimous saved selection includes edits made in the profile UI.
        # Only reconcile timings when the two acoustic widths chose differently.
        selections = {r.get("cpu_isa", "baseline") for r in rows}
        if len(selections) > 1 and measured and all(measured):
            candidates = set.intersection(*(set(times) for times in measured))
            candidates = {name for name in candidates if name in ("baseline", "avx512", "sve", "sve2")
                          and all(type(times[name]) in (int, float) and 0 < times[name] < float("inf")
                                  for times in measured)}
            if candidates:
                isa = min(candidates, key=lambda name: sum(times[name] for times in measured))
        if (isa and not os.environ.get("PARANAM_CPUGRAD_CPU_ISA")
                and os.environ.get("PARANAM_FAST_CPU_ISA", "auto") == "auto"):
            os.environ["PARANAM_CPUGRAD_CPU_ISA"] = isa
        if rows and not any(key in os.environ for key in ("PARANAM_CPUGRAD_CPU_AMX", "PARANAM_FAST_CPU_AMX")):
            os.environ["PARANAM_CPUGRAD_CPU_AMX"] = "1" if all(r.get("cpu_amx") is True for r in rows) else "0"
        if rows and rows[0].get("packed"):
            for name, key in (("reuse", "PARANAM_FAST_CPU_REUSE_ACTIVATIONS"),
                              ("prefetch", "PARANAM_FAST_CPU_PREFETCH")):
                value = (rows[0].get("cpu_options") or {}).get(name)
                if type(value) is bool:
                    os.environ.setdefault(key, "1" if value else "0")
        return workers, backend
    # Exact shape: no extrapolation across different transform sizes.
    rows = [r for r in profile.get("results", []) if r.get("frames") == frames
            and r.get("batch") == batch]
    row = next((r for r in rows if channels is None or r.get("channels") == list(channels)), {})
    if not options.get("fast_cpu_threads") and not os.environ.get("PARANAM_FAST_CPU_THREADS"):
        n = row.get("workers")
        if type(n) is int and 1 <= n <= min(batch, 32):
            workers = n
    fft = (row or next(iter(rows), {})).get("fft")
    if (not os.environ.get("PARANAM_FAST_CPU_MRSTFT")
            and fft in ("native-audiofft", "native-pffft", "numpy")
            and not (fft == "numpy" and options.get("fast_cpu_mrstft_residual"))):
        backend = fft
    return workers, backend


def _publish(backend, results, directory=None, *, engine=None):
    if not results:
        raise RuntimeError("No compatible benchmark cases completed")
    base = root()
    base.mkdir(parents=True, exist_ok=True)
    generation = uuid.uuid4().hex
    if directory is not None:
        shutil.copytree(directory, base / generation)
    data = dict(identity=identity(backend), generation=generation,
                results=results, completed=time.time())
    if engine:
        data["engine"] = engine
    write_profile(backend,data)


def write_profile(backend,data):
    base=root()
    base.mkdir(parents=True,exist_ok=True)
    fd, filename = tempfile.mkstemp(suffix=".json", dir=base)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as out:
            json.dump(data, out, indent=2, allow_nan=False)
        os.replace(filename, base / (backend + ".json"))
    finally:
        Path(filename).unlink(missing_ok=True)


def _weights(c, count, rng):
    import numpy as np
    parts = [np.full(c, 1.)]
    for k in [6]*14 + [15, 15] + [6]*7:
        parts += [np.full(c*c*k, 1/np.sqrt(c*k)), np.full(c, .1),
                  np.full(c, .5), np.full(c*c, 1/np.sqrt(c)), np.full(c, .1)]
    parts += [np.full(c*16, 1/np.sqrt(c*16)), np.full(1, .1)]
    scale = np.concatenate(parts)
    if len(scale) != count:
        raise RuntimeError("Unsupported acoustic layout")
    return (rng.standard_normal(count)*scale).astype(np.float32)


def _cpu(deadline):
    import numpy as np
    from concurrent.futures import ThreadPoolExecutor
    from . import native_autotune as tune
    from .fast_cpu_model import Kernel, Spectral, SpectralCache, calibrate_native_isa
    from .fast_cpu_loss import spectral_gradient
    from .fast_cpu_training import available_cpu_workers
    rng = np.random.default_rng(952401)
    rows = []
    # ISA selection is guarded against the baseline. Worker/FFT choices are
    # measured in the selected native implementation.
    isa, times = calibrate_native_isa([3,8], 2048, [.01,.01], "LeakyReLU")
    for frames, batch, channels in ((8192,16,(8,)),(8192,16,(3,8)),(2048,4,(3,)),
                                   (4096,8,(8,)),(8192,8,(8,)),(16384,16,(8,)),(2048,8,(16,))):
        if time.monotonic() >= deadline:
            break
        workers = min(32,batch,available_cpu_workers())
        default_workers = workers
        x = rng.normal(0,.1,(batch,frames+6346)).astype(np.float32)
        y = rng.normal(0,.1,(batch,frames)).astype(np.float32)
        weights = [_weights(c, Kernel(c,frames,.01).count, rng) for c in channels]
        def trial(n):
            kernels=[[Kernel(c,frames,.01) for c in channels] for _ in range(batch)]
            def one(i):
                return np.concatenate([k.mse(w,x[i],y[i]) for k,w in zip(kernels[i],weights)])
            with ThreadPoolExecutor(n) as pool:
                return tune.measure(lambda: np.stack(list(pool.map(one,range(batch)))), repeats=3)
        workers, timings = tune.choose("offline-cpu-workers", [frames,batch,channels], workers,
            sorted({1,max(1,workers//2)}-{workers}), trial, cache=False, tolerance=2e-4)
        prediction = y*.8
        near = y + rng.normal(0,.0001,y.shape).astype(np.float32)
        def fft_trial(choice):
            states = None if choice=="numpy" else [Spectral(frames,choice=="native-pffft",
                     cache=SpectralCache(32<<20)) for _ in range(batch)]
            with ThreadPoolExecutor(workers) as pool:
                return tune.measure(lambda: [spectral_gradient(p,y,pool.map,states) for p in (prediction,near)], repeats=7)
        fft, ft = tune.choose("offline-cpu-fft",[frames,batch],"native-audiofft",
                              ["native-pffft","numpy"],fft_trial,cache=False,tolerance=2e-4)
        rows.append(dict(frames=frames,batch=batch,channels=channels,workers=workers,fft=fft,
                         isa=isa, default_workers=default_workers, worker_seconds=timings, fft_seconds=ft))
        print(f"Fast CPU: {frames}/{batch}: {workers} workers, {fft}",flush=True)
    return rows


def vulkan_step_tolerance(baseline_flags, candidate_flags):
    """Allow 0.1% relative L2 only for an arithmetic-mode change.

    Packed FP16 (including FP32 accumulation) and Cooperative Matrix keep
    the same activation/gradient storage as the conventional reference.
    Scheduling-only changes use 0.01%; storage changes retain the strict
    comparison and are not an optimization of unchanged arithmetic.
    """
    arithmetic = 8 | 16 | 32
    if (baseline_flags ^ candidate_flags) & 4:
        return 1e-5
    if (baseline_flags ^ candidate_flags) & arithmetic:
        return 1e-3
    return 1e-4


# Native arithmetic IDs and actual precision-flag bits (not requested flags).
VULKAN_ARITHMETICS = (
    ("fp32", 0, 0), ("packed_fp16", 1, 8),
    ("packed_fp32_accumulation", 2, 8 | 32), ("cooperative_matrix", 3, 16),
)
ARITHMETIC_MASK = 8 | 16 | 32
STEP_MARGIN = .01
KERNEL_STEP_TOLERANCE = 1e-4


def relative_error(value, reference):
    """JSON-safe relative L2 error; None means non-finite or incompatible."""
    import numpy as np
    if isinstance(reference, (tuple, list)):
        if not isinstance(value, (tuple, list)) or len(value) != len(reference):
            return None
        values = [relative_error(a, b) for a, b in zip(value, reference)]
        return max(values, default=0.) if all(v is not None for v in values) else None
    a, b = np.asarray(value, dtype=np.float64), np.asarray(reference, dtype=np.float64)
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        return None
    result = float(np.linalg.norm(a-b)/max(np.linalg.norm(b), 1e-12))
    return result if np.isfinite(result) else None


def arithmetic_supported(channels, half, flags, mode):
    if mode == 0:
        return True
    if not half or not flags & 2:
        return False
    return (channels == 8 if mode == 1 else channels in (3, 8)
            if mode == 2 else channels >= 8)


def compare_vulkan_step(baseline, candidate, measure, reference, tolerance):
    """Compare every valid arithmetic against the same conventional baseline.

    Record the actual elapsed samples even when the numerical or stability
    guard rejects the candidate. A non-finite diagnostic is never serialized.
    """
    import math
    from statistics import median
    from . import native_autotune as tune
    errors, samples = [], {"default": [], "candidate": []}
    def trial(which):
        output, seconds = measure(baseline if which == "default" else candidate)
        if math.isfinite(seconds) and seconds > 0:
            samples[which].append(seconds)
        if which == "candidate":
            errors.append(relative_error(output, reference))
        return output, seconds
    faster, valid, times, reason = tune.compare(
        trial, "default", "candidate", reference, tolerance, STEP_MARGIN)
    observed = {k: median(v) for k,v in samples.items() if v}
    status = ("eligible" if faster else "below_margin" if valid else
              "numerical_mismatch" if reason == "numerical mismatch" else reason)
    return dict(status=status, reason=reason, seconds=times,
                observed_seconds=observed, gradient_error=(max(errors)
                if errors and all(e is not None for e in errors) else None))


def kernel_step_errors(output, gradient, reference_output, reference_gradient):
    """Check scheduling changes separately from arithmetic precision."""
    errors = dict(output=relative_error(output, reference_output),
                  gradient=relative_error(gradient, reference_gradient))
    valid = all(error is not None and error <= KERNEL_STEP_TOLERANCE
                for error in errors.values())
    return valid, errors


def _dense_vulkan(directory, deadline):
    """Measure isolated dense layers after acoustic tuning; exact geometry
    profiles may be reused by resident HyperA2 and standalone FiLMA2."""
    import ctypes
    import numpy as np
    from . import native_autotune as tune
    from .fast_cpu_model import Conditioner, HyperBranch
    from .vulkan_hyper import VulkanHyper
    rng = np.random.default_rng(202603)
    results = []
    devices = [int(x) for x in os.environ.get("PARANAM_VULKAN_DEVICES", "").split(",") if x.strip()] or [None]
    for device in devices:
        for inputs, outputs in ((2,16),(4,16),(8,16),(16,16),(16,256),(16,1024),(16,4096),(32,1024),(64,4096)):
            if time.monotonic() >= deadline:
                return results
            row = dict(inputs=inputs, outputs=outputs, device=device, winner="default", seconds={})
            results.append(row)
            base=alt=None
            try:
                shapes=[(outputs,inputs),(outputs,)]
                state=rng.normal(0,.1,outputs*(inputs+2)).astype(np.float32)
                branch=HyperBranch(np.zeros(outputs,np.float32),Conditioner(state,shapes,.01),
                    [dict(mode="full", export_offset=0,numel=outputs,out_features=outputs,rank=0,rest_features=1)])
                x=rng.normal(0,.1,inputs).astype(np.float32)
                g=rng.normal(0,.1,outputs).astype(np.float32)
                with env({"PARANAM_VULKAN_DENSE_SHARED":0}):
                    base=VulkanHyper(branch,device)
                with env({"PARANAM_VULKAN_DENSE_SHARED":1}):
                    alt=VulkanHyper(branch,device)
                for name in ("vk_hyper_dense_physical","vk_hyper_dense_mode","vk_hyper_save_dense"):
                    fn=getattr(base.lib,name)
                    fn.argtypes=[ctypes.c_void_p]
                    fn.restype=None if name.endswith("save_dense") else ctypes.c_int
                if not base.lib.vk_hyper_dense_physical(base.handle):
                    row.update(status="not_supported",reason="No physical GPU")
                    break
                def call(engine):
                    return engine.forward(x), engine.backward(g)
                ref=call(base)
                def trial(choice):
                    engine=alt if choice=="shared" else base
                    return tune.measure(lambda:call(engine))
                # Same 0.01% gate as organizational changes; measure forward
                # and the full conditioner gradient, not only the dense shader.
                faster,stable,times,reason=tune.compare(trial,"default","shared",ref,KERNEL_STEP_TOLERANCE,.01)
                row.update(seconds=times,status=reason)
                selected=alt if faster and stable else base
                with env({ENV_CACHE:directory,ENV_READONLY:None}):
                    selected.lib.vk_hyper_save_dense(selected.handle)
                if faster and stable:
                    row["winner"]="shared"
            except (RuntimeError, ValueError, OSError, AttributeError) as exc:
                row.update(status="unavailable",reason=str(exc))
            finally:
                del alt,base
    return results


def _vulkan(deadline, directory):
    import numpy as np
    from . import native_autotune as tune
    from .vulkan_model import VulkanA2, physical_engine
    rng = np.random.default_rng(952402)
    rows = []
    devices = [int(x) for x in os.environ.get("PARANAM_VULKAN_DEVICES", "").split(",") if x.strip()] or [None]
    # Finish all arithmetic modes of a shape before checking the soft deadline.
    for c, frames, batch, half in VULKAN_CASES:
        for device in devices:
            if time.monotonic() >= deadline:
                return rows
            with tempfile.TemporaryDirectory(prefix="paranam-hardware-case-") as case:
                x=rng.normal(0,.1,(batch,frames+6346)).astype(np.float32)
                y=rng.normal(0,.1,(batch,frames)).astype(np.float32)
                data=np.concatenate((x.ravel(),y.ravel())).astype(np.float16 if half else np.float32)
                offsets=np.array([(i*x.shape[1],x.size+i*frames) for i in range(batch)],np.uint32)
                co=np.zeros((batch,8),np.float32)
                co[:,0]=2./(batch*frames)
                co[:,3]=.0005
                co[:,6]=1.
                common={"PARANAM_VULKAN_FP16":half,"PARANAM_VULKAN_HEURISTIC":1}
                def engine(cache, autotune, arithmetic=None, record_defaults=False):
                    with env({**common, ENV_CACHE:cache, ENV_READONLY:None if autotune or cache is None or record_defaults else "1",
                              "PARANAM_VULKAN_RECORD_DEFAULTS":1 if record_defaults else None,
                              "PARANAM_VULKAN_AUTOTUNE":int(autotune),
                              "PARANAM_VULKAN_BENCHMARK_ARITHMETIC":arithmetic}):
                        return VulkanA2(c,frames,batch,.01,device,single_submit=True,data=data)
                baseline=None
                try:
                    default_folder=Path(case)/"defaults"
                    default_folder.mkdir()
                    baseline=engine(str(default_folder),False,record_defaults=True)
                    if not physical_engine(baseline):
                        raise RuntimeError("No physical Vulkan GPU")
                    if baseline.precision_flags is None or baseline.precision_flags & ARITHMETIC_MASK:
                        raise RuntimeError("Conventional precision reference unavailable")
                    w=np.stack([_weights(c,baseline.count,rng) for _ in range(batch)])
                    def step(e):
                        return e.resident_step(w,offsets,co)
                    def measure(e):
                        return tune.measure(lambda: step(e))
                    start=time.monotonic()
                    while time.monotonic()-start<3:
                        step(baseline)
                    reference, initial=measure(baseline)
                    reference_output=baseline.forward(w,x)
                    if not tune.equivalent(reference,reference,0.) or not np.isfinite(reference_output).all():
                        raise RuntimeError("Invalid benchmark reference")
                    import math
                    seconds={"default":initial} if math.isfinite(initial) and initial>0 else {}
                    reports={}
                    eligible=[]
                    mode_references={}
                    profile_folders={}
                    winner="default"
                    selected_flags=baseline.precision_flags
                    selected_kernels=baseline.kernel_config()
                    # Keep only baseline + one candidate in VRAM at a time.
                    for name, mode, requested in VULKAN_ARITHMETICS:
                        report=reports[name]={"mode":mode, "requested_arithmetic_flags":requested,
                                              "status":"not_supported"}
                        if not arithmetic_supported(c,half,baseline.precision_flags,mode):
                            report["reason"]="storage, FP16 arithmetic or channel geometry unsupported"
                            continue
                        folder=Path(case)/name
                        folder.mkdir()
                        calibrated=candidate=None
                        try:
                            calibrated=engine(str(folder),True,mode)
                            flags=calibrated.precision_flags
                            report.update(precision_flags=flags, kernels=calibrated.kernel_config(),
                                          native_errors=calibrated.precision_errors())
                            check=report["kernels"].get("precision_check",0)
                            if flags is None or flags & ARITHMETIC_MASK != requested or (requested and check!=1):
                                report.update(status="native_precision_rejected" if check==2 else "not_supported",
                                              reason="native arithmetic unavailable or failed self-check")
                                continue
                            del calibrated
                            calibrated=None
                            # Isolate organizational changes from arithmetic.
                            # Read only the arithmetic selection, leaving every
                            # kernel at its normal default for this same mode.
                            mode_output, mode_gradient = reference_output, reference
                            if requested:
                                reference_folder=Path(case)/(name+"-arithmetic-only")
                                reference_folder.mkdir()
                                arithmetic_files=list(folder.glob("arithmetic-v3-*.tune"))
                                if not arithmetic_files:
                                    report.update(status="profile_mismatch",reason="missing arithmetic selection")
                                    continue
                                for path in arithmetic_files:
                                    shutil.copyfile(path,reference_folder/path.name)
                                calibrated=engine(str(reference_folder),False)
                                if calibrated.precision_flags!=flags:
                                    report.update(status="native_precision_rejected",
                                                  reason="same-arithmetic reference unavailable")
                                    continue
                                mode_gradient=step(calibrated)
                                mode_output=calibrated.forward(w,x)
                                del calibrated
                                calibrated=None
                            # Test exactly the read-only profile that training will load.
                            candidate=engine(str(folder),False)
                            if candidate.precision_flags!=flags or candidate.kernel_config()!=report["kernels"]:
                                report.update(status="profile_mismatch",reason="cached configuration differs from calibration")
                                continue
                            valid, errors=kernel_step_errors(candidate.forward(w,x),step(candidate),
                                                            mode_output,mode_gradient)
                            report.update(kernel_tolerance=KERNEL_STEP_TOLERANCE,
                                          kernel_errors=errors)
                            if not valid:
                                report["rejected_kernel_config"]=report["kernels"]
                                if not requested:
                                    report.update(status="numerical_mismatch",
                                                  reason="full-step kernel error exceeds tolerance")
                                    continue
                                # The arithmetic may still be useful even if the
                                # fast kernel combination failed the strict gate.
                                del candidate
                                candidate=None
                                folder=reference_folder
                                candidate=engine(str(folder),False)
                                if candidate.precision_flags!=flags:
                                    report.update(status="profile_mismatch",reason="arithmetic fallback differs")
                                    continue
                                valid, fallback_errors=kernel_step_errors(candidate.forward(w,x), step(candidate),
                                                                         mode_output,mode_gradient)
                                report.update(kernel_fallback=True, fallback_kernel_errors=fallback_errors,
                                              kernels=candidate.kernel_config(),
                                              native_errors=candidate.precision_errors())
                                if not valid:
                                    report.update(status="numerical_mismatch",
                                                  reason="arithmetic-only fallback failed kernel guard")
                                    continue
                            tolerance=vulkan_step_tolerance(baseline.precision_flags,flags)
                            output_error=relative_error(candidate.forward(w,x),reference_output)
                            report.update(tolerance=tolerance,output_error=output_error)
                            report.update(compare_vulkan_step(baseline,candidate,measure,reference,tolerance))
                            if output_error is None or output_error>tolerance:
                                report.update(status="numerical_mismatch",reason="forward output exceeds tolerance")
                            if report["status"]=="eligible":
                                t=report["seconds"]
                                seconds[name]=t["candidate"]
                                eligible.append((t["candidate"]/t["default"],name))
                                mode_references[name]=(mode_output,mode_gradient)
                                profile_folders[name]=folder
                        except (RuntimeError, ValueError, MemoryError, OSError) as exc:
                            report.update(status="unavailable",reason=str(exc))
                        finally:
                            del candidate,calibrated
                            print(f"Vulkan {c}ch {frames}/{batch} {name}: {report['status']}",flush=True)
                    # Even a case where defaults win is editable later.
                    for path in default_folder.glob("*.tune"):
                        shutil.copyfile(path,Path(directory)/path.name)
                    # Compare all candidates before ranking; confirm the best again.
                    for _,name in sorted(eligible):
                        report=reports[name]
                        candidate=None
                        try:
                            candidate=engine(str(profile_folders[name]),False)
                            if candidate.precision_flags!=report["precision_flags"] or candidate.kernel_config()!=report["kernels"]:
                                report.update(status="profile_mismatch",reason="confirmation profile differs")
                                continue
                            valid, errors=kernel_step_errors(candidate.forward(w,x),step(candidate),
                                                            *mode_references[name])
                            report["kernel_confirmation_errors"]=errors
                            if not valid:
                                report.update(status="confirmation_rejected",reason="full-step kernel error exceeds tolerance")
                                continue
                            confirm=compare_vulkan_step(baseline,candidate,measure,reference,report["tolerance"])
                            report["confirmation"]=confirm
                            if confirm["status"]!="eligible":
                                report.update(status="confirmation_rejected",reason=confirm["status"])
                                continue
                            seconds.update(default=confirm["seconds"]["default"])
                            seconds[name]=confirm["seconds"]["candidate"]
                            for path in profile_folders[name].glob("*.tune"):
                                shutil.copyfile(path,Path(directory)/path.name)
                            winner=name
                            report["status"]="selected"
                            selected_flags=candidate.precision_flags
                            selected_kernels=candidate.kernel_config()
                            break
                        except (RuntimeError, ValueError, MemoryError, OSError) as exc:
                            report.update(status="unavailable",reason=str(exc))
                        finally:
                            del candidate
                    for report in reports.values():
                        if report["status"]=="eligible":
                            report.update(status="not_selected",reason="another valid candidate was faster")
                    rows.append(dict(channels=c,frames=frames,batch=batch,storage16=bool(half),
                                     device=baseline.device,driver=baseline.driver,winner=winner,
                                     selected_arithmetic="fp32" if winner=="default" else winner,
                                     precision_flags=selected_flags, default_precision_flags=baseline.precision_flags,
                                     seconds=seconds,kernels=selected_kernels,candidates=reports))
                    print(f"Vulkan {c}ch {frames}/{batch}: {winner} {seconds}",flush=True)
                except (RuntimeError, ValueError, MemoryError, OSError) as exc:
                    print(f"Skipped Vulkan {c}ch {frames}/{batch}: {exc}",flush=True)
                finally:
                    del baseline
    return rows


# Developer overrides of a kernel choice skip its native search, so a benchmark
# started from an app with such a variable would not measure the alternatives.
VULKAN_KERNEL_KNOBS = tuple("PARANAM_VULKAN_"+k for k in (
    "WGRAD_S", "WGRAD_SHARED", "WGRAD_SPLIT", "WGRAD_TILE", "DEFER_WGRAD", "WGRAD_ADAPTIVE",
    "WEIGHT_LAYOUT", "HIERARCHICAL_REDUCE", "FORWARD_WG", "WEIGHT_VEC4", "DX_WG", "DPRE_WG",
    "WGRAD_TREE", "WGRAD_TILE_ROWS", "WGRAD_TAP_GROUP", "SCOPED_FORWARD", "COOP_DIRECT",
    "COOP_DX_CACHE", "UNIFORM_WEIGHTS", "ACTIVATION_VEC", "GRADIENT_VEC", "MRSTFT_WG", "MRSTFT_WG_2048", "MRSTFT_WG_512", "FUSED_OLA", "OLA_WG",
    "GATHER_FUSED", "LAZY_TIMING", "TARGET_INDEX", "IR_FFT", "DX_SCALE", "EXTENDED_AUTOTUNE", "DENSE_SHARED"))


def without_kernel_overrides():
    return {k+suffix: None for k in VULKAN_KERNEL_KNOBS for suffix in ("", "_C3", "_C8", "_C16")}


def _run_legacy(backend):
    if backend not in ("cpu", "vulkan"):
        raise ValueError("Invalid benchmark backend")
    from . import native_autotune as tune
    deadline=time.monotonic()+180
    with tempfile.TemporaryDirectory(prefix="paranam-hardware-") as directory, tune.native_cache_scope(), env({
        **without_kernel_overrides(), "PARANAM_NATIVE_AUTOTUNE":1, "PARANAM_VULKAN_AUTOTUNE":1,
        "PARANAM_VULKAN_HEURISTIC":1, ENV_READONLY:None,
        "PARANAM_VULKAN_BENCHMARK_ARITHMETIC":None, "PARANAM_VULKAN_RECORD_DEFAULTS":None, "PARANAM_VULKAN_VALIDATE_PROFILE":None, "PARANAM_VULKAN_PACKED":None,
        # Benchmark coefficients never set the RMS level factor, matching
        # the static MSE step training records.
        "PARANAM_VULKAN_LEVEL_LOSS":0,
        "PARANAM_VULKAN_COOP":None, "PARANAM_VULKAN_DETERMINISTIC":None,
        "PARANAM_VULKAN_PRECISION_CHECK":1}):
        if backend=="cpu":
            rows = _cpu(deadline)
        else:
            # Reserve the dense probe's budget at the end: acoustic shapes
            # (including both packed static branches) are measured first and
            # cannot be crowded out by the HyperA2-only dense candidates.
            rows = _vulkan(deadline-DENSE_BUDGET_SECONDS,directory)
            dense = _dense_vulkan(directory,min(deadline,
                                                time.monotonic()+DENSE_BUDGET_SECONDS))
            if rows:
                rows[0]["dense_candidates"]=dense
        _publish(backend,rows,directory if backend=="vulkan" else None)
    print("Hardware optimization completed.",flush=True)
    return 0


def run(backend="all", *, frames=8192, batch=16, ir_taps=32):
    if backend not in ("all", "cpu", "vulkan"):
        raise ValueError("Invalid benchmark backend")
    from . import cpugrad_tuning
    devices = [int(x) for x in os.environ.get("PARANAM_VULKAN_DEVICES", "").split(",")
               if x.strip()] or None
    if devices is None and (device := os.environ.get("PARANAM_VULKAN_DEVICE", "").strip()):
        devices = [int(device)]
    geometry = {"frames": frames, "batch": batch}
    if ir_taps != 32:
        geometry["ir_taps"] = ir_taps
    if backend == "all":
        # The GPU tuner already measures and validates against the same CPU
        # step. Keep that CPU measurement as its profile instead of timing it
        # again in a separate run.
        rows = cpugrad_tuning.run(True, devices, allow_missing_gpu=True, **geometry)
        cpu_rows = {}
        for row in rows:
            workload = row.get("workload", "static")
            shape = (workload,) if row.get("packed") else (workload, row["channels"], row["frames"], row["batch"])
            cpu_rows.setdefault(shape, dict({key: row[key] for key in
                ("channels", "frames", "batch", "threads", "cpu_step_ms",
                 "cpu_validation_ms", "cpu_epoch_s")}, workload=workload,
                 packed=row.get("packed", False), cpu_options=row.get("cpu_options", {}),
                 cpu_reference_config=row.get("cpu_reference_config", {}), reference_source=row.get("reference_source"),
                 cpu_isas=row.get("cpu_isas", []), cpu_search_history=row.get("cpu_search_history", []),
                 cpu_isa=row.get("cpu_isa", "baseline"), cpu_isa_ms=row.get("cpu_isa_ms", {}), cpu_amx=row.get("cpu_amx", False),
                 cpu_amx_benchmark=row.get("cpu_amx_benchmark", {})))
        _publish("cpu", list(cpu_rows.values()), engine="cpugrad")
    else:
        rows = cpugrad_tuning.run(backend == "vulkan", devices, **geometry)
    if backend == "vulkan" or (backend == "all" and any(
            row.get("gpu_status") in ("measured", "numerical_mismatch") for row in rows)):
        # A generation directory keeps profile publication and editing atomic.
        with tempfile.TemporaryDirectory(prefix="paranam-cpugrad-") as directory:
            _publish("vulkan", rows, directory, engine="cpugrad")
    elif backend == "cpu":
        _publish("cpu", rows, engine="cpugrad")
    else:
        print("No compatible GPU benchmark result. CPU results saved.", flush=True)
    print("cpugrad tuning completed.", flush=True)
    return 0


def _cpugrad_gpu_rows(profile=None):
    if os.environ.get("PARANAM_CPUGRAD_TUNING") == "0":
        return ()
    if profile is None:
        profile = load("vulkan")
    if not profile or profile.get("engine") != "cpugrad":
        return ()
    return [row for row in profile.get("results", []) if row.get("gpu_status") in ("measured", "reference")]


def _matching_gpu_row(frames, batch, channels, half, device_name, device_index, profile=None, *, workload="static"):
    return next((row for row in _cpugrad_gpu_rows(profile) if
                 row.get("workload", "static") == workload
                 and (row.get("packed") is True or (row.get("frames") == frames and row.get("batch") == batch
                      and row.get("channels") == channels)) and row.get("half") == bool(half)
                 and row.get("device") == device_name and row.get("device_index") == device_index), {})


def gpu_tuning(frames, batch, channels, half, device_name, device_index, profile=None, *, workload="static"):
    """Reuse a packed factory profile for this workload/device/precision."""
    row = _matching_gpu_row(frames, batch, channels, half, device_name, device_index, profile, workload=workload)
    if (type(row.get("max_sums")) is int and row["max_sums"] in (0, 32, 64, 128)
            and type(row.get("uniform")) is bool):
        return row["uniform"], row["max_sums"]
    return None


GPU_ARITHMETIC_MODES = {"conventional": 0, "packed16": 1, "packed_acc32": 2, "cooperative_matrix": 3}


def gpu_host_threads(frames, batch, channels, half, device_name, device_index, profile=None, *, workload="static"):
    value = _matching_gpu_row(frames, batch, channels, half, device_name, device_index, profile,
                              workload=workload).get("host_threads")
    return min(batch, value) if type(value) is int and 1 <= value <= 32 else None


def gpu_arithmetic(frames, batch, channels, half, device_name, device_index, profile=None, *, workload="static"):
    value = os.environ.get("PARANAM_CPUGRAD_GPU_ARITHMETIC", "auto")
    if value != "auto":
        if value not in GPU_ARITHMETIC_MODES:
            raise ValueError(f"Unknown cpugrad GPU arithmetic {value!r}")
        return GPU_ARITHMETIC_MODES[value]
    row = _matching_gpu_row(frames, batch, channels, half, device_name, device_index, profile, workload=workload)
    value = row.get("arithmetic", "conventional")
    return GPU_ARITHMETIC_MODES.get(value, 0) if isinstance(value, str) else 0


def gpu_benchmark_options(frames, batch, channels, half, device_name, device_index, profile=None, *,
                          workload="static", ir_taps=0):
    row = _matching_gpu_row(frames, batch, channels, half, device_name, device_index, profile, workload=workload)
    choices = row.get("step_options")
    if not isinstance(choices, dict):
        return {}
    return {name: enabled for name, enabled in choices.items() if type(enabled) is bool
            and (name not in ("gpu_ir", "gpu_ir_level") or ir_taps == row.get("ir_taps"))}


def gpu_step_options(frames, batch, channels, half, device_name, device_index, profile=None, *, workload="static"):
    choices = gpu_benchmark_options(frames, batch, channels, half, device_name, device_index, profile, workload=workload)
    overrides = {name: os.environ.get(key) for name, key in (
        ("level", "PARANAM_CPUGRAD_GPU_LEVEL"), ("reuse", "PARANAM_CPUGRAD_REUSE_COMMANDS"))}
    if not choices and all(value not in ("0", "1") for value in overrides.values()):
        return None
    return {name: overrides[name] == "1" if overrides[name] in ("0", "1") else choices.get(name, default)
            for name, default in (("level", False), ("reuse", True))}


def gpu_partition_rates(frames, batch, channels, half, devices, *, workload="static"):
    """Estimate partition rates from the benchmark's full-batch measurements."""
    rows = _cpugrad_gpu_rows()
    rates = []
    for device in devices:
        times = []
        for width in channels:
            match = next((row for row in rows if row.get("workload", "static") == workload
                          and (row.get("packed") is True or (row.get("frames") == frames
                          and row.get("batch") == batch and row.get("channels") == width))
                          and row.get("half") == bool(half) and row.get("device_index") == device), {})
            if (os.environ.get("PARANAM_CPUGRAD_BALANCE") != "1"
                    and (match.get("step_options") or {}).get("balance") is not True):
                return None
            elapsed = match.get("gpu_step_ms")
            if type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed <= 0:
                return None
            times.append(elapsed)
        rates.append(batch / max(times))
    return rates


def benchmark_device(preferences=None, device_name=None):
    """Return a measured local recommendation, or None without a complete match."""
    preferences = preferences or {}
    if not device_name:
        return None
    profile = load("vulkan")
    if not profile or profile.get("engine") != "cpugrad":
        return None
    options = preferences.get("advanced_training") or {}
    frames = options.get("ny", 8192)
    batch = preferences.get("batch_size", 16)
    half = options.get("fast_cpu_vulkan_16bit", True) is True
    flavor = options.get("a2_flavor", "packed")
    widths = (3,) if flavor == "lite" else (8,) if flavor == "full" else (3, 8)
    workload = cpugrad_workload(preferences)
    packed = next((r for r in profile.get("results", [])
                   if r.get("packed") is True and r.get("workload") == workload
                   and r.get("half") == half and r.get("device") == device_name
                   and r.get("device_index") is None), None)
    if packed is not None:
        # Apply optimization choices to other shapes, but do not extrapolate
        # CPU-vs-GPU speed predictions beyond the measured factory preset.
        if flavor != "packed" or packed.get("frames") != frames or packed.get("batch") != batch:
            return None
        if packed.get("gpu_status") == "numerical_mismatch":
            return "cpu"
        if packed.get("gpu_status") != "measured":
            return None
        c, g = packed.get("cpu_epoch_s"), packed.get("gpu_epoch_s")
        if all(type(v) in (float, int) and 0 < v < float("inf") for v in (c, g)):
            return "gpu" if g < c else "cpu"
        return None
    selected = []
    for width in widths:
        row = next((r for r in profile.get("results", [])
                    if r.get("workload", "static") == workload
                    and r.get("channels") == width and r.get("frames") == frames
                    and r.get("batch") == batch and r.get("half") == half
                    and r.get("device") == device_name and r.get("device_index") is None), None)
        if not row:
            return None
        if row.get("gpu_status") == "numerical_mismatch":
            return "cpu"
        if row.get("gpu_status") != "measured":
            return None
        cpu, gpu = row.get("cpu_epoch_s"), row.get("gpu_epoch_s")
        if not all(type(v) in (float, int) and 0 < v < float("inf") for v in (cpu, gpu)):
            return None
        selected.append((cpu, gpu))
    return "gpu" if sum(g for _, g in selected) < sum(c for c, _ in selected) else "cpu"


def benchmark_gains(backend, row):
    """Throughput gain, not time saved; missing measurements are unavailable."""
    if "cpu_step_ms" in row:
        if row.get("cpu_step_ms") is None:
            return {"Confirmed gain vs baseline":None}
        def speed(a, b):
            if all(type(value) in (float, int) and 0 < value < float("inf") for value in (a, b)):
                return (a / b - 1) * 100
            return None
        if row.get("packed"):
            history = row.get("search_history" if backend == "vulkan" else "cpu_search_history", [])
            confirmed = [entry for entry in history if entry.get("option") == "final" and entry.get("status") == "eligible"]
            winner = min(confirmed, key=lambda x:x["candidate_ms"], default=None)
            gains = {"Confirmed gain vs baseline": speed(winner["baseline_ms"], winner["candidate_ms"]) if winner else (0.0 if backend == "cpu" or row.get("gpu_status") == "measured" else None)}
            if backend == "vulkan":
                gains["GPU vs CPU"] = speed(row.get("cpu_epoch_s"), row.get("gpu_epoch_s"))
            return gains
        gains = {"GPU vs CPU": speed(row.get("cpu_epoch_s"), row.get("gpu_epoch_s")),
                 "Uniform weights": speed(row.get("gpu_plain_ms"), row.get("gpu_uniform_ms"))}
        labels = CPUGRAD_GPU_OPTIONS
        trials = row.get("option_benchmarks")
        for key, trial in (trials.items() if isinstance(trials, dict) else ()):
            if key in labels and isinstance(trial, dict):
                gains[labels[key]] = speed(trial.get("baseline_ms"), trial.get("candidate_ms"))
        return gains
    import math
    def gain(times, default, chosen):
        try:
            a = float(times.get(default, times.get(str(default))))
            b = float(times.get(chosen, times.get(str(chosen))))
            if min(a, b) > 0 and math.isfinite(a) and math.isfinite(b):
                return (a / b - 1) * 100
        except (TypeError, ValueError, ZeroDivisionError):
            pass
        return None
    if backend == "vulkan":
        return {"Step": gain(row.get("seconds", {}), "default", row.get("winner"))}
    timings = row.get("worker_seconds", {})
    default = row.get("default_workers") or max((int(k) for k in timings), default=None)
    return {"Workers": gain(timings, default, row.get("workers")),
            "MRSTFT": gain(row.get("fft_seconds", {}), "native-audiofft", row.get("fft"))}
