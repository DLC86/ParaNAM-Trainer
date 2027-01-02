"""ctypes layer for the cpugrad backend DSO (``paranam_cpugrad``).

One shared library carries both engines that replace the legacy Vulkan A2
library and the Fast CPU library.  The ABI is exactly ``native/cpugrad/
engine.h``; there are no alias names and no optional query symbols:

* ``const char *pnam_cpugrad_version(void)``,
  ``const char *pnam_last_error(void)`` (thread-local),
  ``uint32_t pnam_capabilities(void)`` and
  ``int pnam_cpugrad_has_gpu(void)`` (1 only in gpugrad/Vulkan builds).
* CPU symbols compatible with the Fast CPU library: ``a2_*``, ``mrstft_*``
  and ``adam_update`` (same signatures as ``paranam.fast_cpu_model``).
* GPU (gpugrad/Vulkan) engine, one handle per device/batch/frame count
  with one or two sides added before use::

      PnamGpuEngine *pnam_gpu_create(int batch, int frames, int half,
                                     int device_index);   // -1 = default
      PnamGpuEngine *pnam_gpu_create_ex(const PnamGpuOptions *options);
      void pnam_gpu_destroy(PnamGpuEngine *e);
      const char *pnam_gpu_device_name(PnamGpuEngine *e);
      int pnam_gpu_add_side(PnamGpuEngine *e, int channels, float head_scale,
                            int activation, int ir_taps);  // -> side index
      size_t pnam_gpu_side_count(PnamGpuEngine *e, int side);
      int pnam_gpu_side_channels(PnamGpuEngine *e, int side);
      int pnam_gpu_set_weights(PnamGpuEngine *e, int side, const float *w);
      int pnam_gpu_forward(e, side, weights /*(count,) shared*/,
                           inputs, targets /*nullable*/, outputs,
                           errors /*nullable (batch,2) MSE/power*/);
      int pnam_gpu_forward_per_window(e, side, weights /*(batch,count)*/,
                                      inputs, targets, outputs, errors);
      int pnam_gpu_backward(e, side, error, gradient /*(count,) summed*/);
      int pnam_gpu_backward_per_window(e, side, error,
                                       gradient /*(batch,count)*/);
      int pnam_gpu_step(e, side, weights, inputs, targets,
                        coefficients /*(batch,8), homogeneous*/,
                        gradient /*(count,)*/, stats /*nullable*/);
      int pnam_gpu_step_per_window(...);   // arbitrary per-window coeffs
      int pnam_gpu_step_begin/finish(...); // split step, multi-GPU norms

  ``PnamGpuOptions`` is ``{uint32 struct_size; int batch, frames, half,
  device_index, deterministic, check_nonfinite; float mrstft_floor_dbfs;
  int mrstft_residual; int mrstft_spectral_convergence;}``.  This module supports a shared context for packed Lite+Full and separate
  contexts for independent devices or incompatible optional paths.

Return-code convention: 0 = success, negative = failure with
``pnam_last_error()`` describing it.  Create functions return NULL on
failure.  Backward requires the matching forward (shared vs per-window)
on the same engine; ``_Engine`` re-runs a per-window forward when the
training loop asks for per-window gradients after a shared forward.

Direct and residual MR-STFT can run on the GPU with the native fused or split
step. Older libraries and unsupported batches use the selected CPU loss.

Trainable IR is applied on the host (``paranam.trainable_ir``), as with
the legacy Vulkan pair: the engine frames include the IR tail and the
weight tail is stripped before upload.  The native ``ir_taps`` side
option is not used by this layer.
"""
from concurrent.futures import ThreadPoolExecutor
import ctypes
import weakref
import hashlib
import os
from pathlib import Path
import sys
import threading
import time

import numpy as np

RECEPTIVE_FIELD = 6346
CHANNELS = (3, 8)  # Lite, Full (same order as the Fast CPU kernels)

# Kept for callers/tests that describe the request; the native ABI takes
# explicit half/deterministic fields, not a flags word.
FLAG_HALF = 1
FLAG_DETERMINISTIC = 2

ACTIVATIONS = {"LeakyReLU": 0, "Fasttanh": 1}

# pnam_capabilities() bits (engine.h).
CAP_CPU_GRAPH = 1
CAP_GPU = 2
CAP_PER_WINDOW_GPU = 4
CAP_CONDITIONER = 8
CAP_TRAINABLE_IR = 16
CAP_GPU_DIRECT_MRSTFT = 32
CAP_GPU_RESIDUAL_MRSTFT = 64
CAP_GPU_FIXED_ORDER_PARALLEL = 128


def _gpu_spectral_fft(library, residual):
    required = CAP_GPU_RESIDUAL_MRSTFT if residual else CAP_GPU_DIRECT_MRSTFT
    return bool((library.capabilities() or 0) & required)


class CpugradUnavailable(RuntimeError):
    """The cpugrad library, a required symbol, or a GPU engine is unavailable."""


def library_filename(platform=None):
    platform = sys.platform if platform is None else platform
    return {"win32": "paranam_cpugrad.dll",
            "darwin": "libparanam_cpugrad.dylib"}.get(platform, "libparanam_cpugrad.so")


def library_path():
    override = os.environ.get("PARANAM_CPUGRAD_LIBRARY")
    return Path(override) if override else Path(__file__).with_name(library_filename())


def cpu_library_path(isa=None):
    """Use a CPU SIMD library only after checking OS-enabled features."""
    baseline = library_path()
    if os.environ.get("PARANAM_CPUGRAD_LIBRARY"):
        return baseline
    isa = isa or os.environ.get("PARANAM_CPUGRAD_CPU_ISA",
                               os.environ.get("PARANAM_FAST_CPU_ISA", "baseline")).lower()
    if isa in ("baseline", "auto"):
        return baseline
    if isa not in ("avx512", "sve", "sve2"):
        raise ValueError(f"Unknown cpugrad CPU instruction set {isa!r}")
    from .fast_cpu_model import _isa_supported
    variant = baseline.with_name(baseline.stem + "_" + isa + baseline.suffix)
    supported = _isa_supported(isa)
    if supported and isa in ("sve", "sve2"):
        try:
            prctl = ctypes.CDLL(None).prctl
            prctl.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong]
            prctl.restype = ctypes.c_int
            # Eigen uses a fixed 128-bit SVE ABI. A different active vector
            # length must stay on the NEON backend.
            supported = (prctl(51, 0, 0, 0, 0) & 0xffff) == 16
        except (OSError, AttributeError):
            supported = False
    return variant if supported and variant.is_file() else baseline


def resident_audio_dtype(pair=None):
    """Resident audio storage is independent of acoustic activation precision."""
    half = bool(getattr(pair, "benchmark_options", {}).get("resident_audio_half", False))
    lib = getattr(pair, "lib", None)
    return np.dtype(np.float16 if half and lib is not None
                    and lib.has("pnam_gpu_set_training_data_fp16") else np.float32)


def resident_audio_budget(pair):
    """Conservative cache ceiling reported by every active cpugrad side/device."""
    return max(0, int(getattr(pair, "data_budget_bytes", 0)))


def training_data(captures, max_samples=None, dtype=np.float32):
    """Pack input/target captures and deduplicate identical input recordings."""
    parts, seen, inputs, targets, at = [], {}, [], [], 0
    for x, y, *_ in captures:
        value = np.ascontiguousarray(x)
        key = (value.size, hashlib.sha1(value.data).digest())
        needed = (0 if key in seen else value.size) + y.size
        if max_samples is not None and at + needed > max_samples:
            inputs.append(-1)
            targets.append(-1)
            continue
        if key not in seen:
            seen[key] = at
            parts.append(value.astype(dtype))
            at += value.size
        inputs.append(seen[key])
        targets.append(at)
        parts.append(np.asarray(y).astype(dtype))
        at += y.size
    block = np.concatenate(parts) if parts else np.empty(0, dtype)
    return block, np.asarray(inputs, np.int64), np.asarray(targets, np.int64)


def audio_cache_candidates(captures, *, pair=None, max_bytes=None, dtype=None):
    """Yield progressively smaller complete capture caches that fit cpugrad."""
    dtype = np.dtype(dtype if dtype is not None else resident_audio_dtype(pair))
    if pair is not None:
        safe = resident_audio_budget(pair)
        max_bytes = safe if max_bytes is None else min(safe, max_bytes)
    limit = os.environ.get("PARANAM_VULKAN_AUDIO_CACHE_MB")
    if limit is not None:
        try:
            cap = max(0, int(float(limit) * 1024**2))
        except (ValueError, OverflowError):
            cap = 0
        max_bytes = cap if max_bytes is None else min(max_bytes, cap)
    budget = min((1 << 31) - 1, max_bytes // dtype.itemsize) if max_bytes is not None else (1 << 31) - 1
    for _ in range(8):
        if budget <= 0:
            return
        block, inputs, targets = training_data(captures, budget, dtype)
        if not block.size:
            return
        yield block, inputs, targets
        budget = block.size // 2
        del block


def print_audio_cache(block, inputs, mode):
    cached = int(np.count_nonzero(inputs >= 0))
    print(f"Training audio resident on cpugrad ({block.nbytes / 1e9:.2f} GB per GPU, "
          f"{cached}/{len(inputs)} captures; {mode}) - {block.dtype.name}", flush=True)


def cache_offsets(data, index, windows, context):
    if data is None or data[0][index] < 0 or data[1][index] < 0:
        return None
    return np.asarray([(data[0][index] + pos, data[1][index] + pos + context)
                       for _, pos in windows], dtype=np.uint32)


def rounded_audio(value, dtype=np.float32):
    """Convert streamed windows to the dtype used by resident cpugrad audio."""
    return np.asarray(value, dtype).astype(np.float32, copy=False)


def device_shares(batch, devices, rates=None):
    """Split whole windows across devices to minimize predicted finish time."""
    if devices < 1:
        raise ValueError("At least one GPU is required")
    if rates is None or batch < devices:
        return [batch // devices + (i < batch % devices) for i in range(devices)]
    rates = np.asarray(rates, dtype=np.float64)
    if rates.shape != (devices,) or not np.isfinite(rates).all() or np.min(rates) <= 0:
        raise ValueError("Invalid cpugrad device rates")
    result = [1] * devices
    for _ in range(batch - devices):
        i = min(range(devices), key=lambda j: (result[j] + 1) / rates[j])
        result[i] += 1
    return result


def available():
    """The DSO file is present (symbols/GPU are probed on load/create)."""
    return library_path().is_file()


def _cdll(path):
    return ctypes.CDLL(str(Path(path).resolve()))


class _GpuOptions(ctypes.Structure):
    """PnamGpuOptions from engine.h, field for field."""
    _fields_ = [("struct_size", ctypes.c_uint32),
                ("batch", ctypes.c_int),
                ("frames", ctypes.c_int),
                ("half", ctypes.c_int),
                ("device_index", ctypes.c_int),
                ("deterministic", ctypes.c_int),
                ("check_nonfinite", ctypes.c_int),
                ("mrstft_floor_dbfs", ctypes.c_float),
                ("mrstft_residual", ctypes.c_int),
                ("mrstft_spectral_convergence", ctypes.c_int),
                ("transfer_queue", ctypes.c_int),
                ("disable_recording_reuse", ctypes.c_int)]


class _GpuHyperTarget(ctypes.Structure):
    _fields_ = [("mode", ctypes.c_int), ("offset", ctypes.c_int),
                ("count", ctypes.c_int), ("out", ctypes.c_int),
                ("rank", ctypes.c_int), ("rest", ctypes.c_int)]



_TrainingShuffle = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_size_t), ctypes.c_size_t, ctypes.c_void_p)
_TrainingEpochCallback = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_size_t, ctypes.c_void_p)
_TrainingFallback = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t), ctypes.c_void_p)
_TrainingNativeProgress = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_double, ctypes.c_void_p)

# Every symbol this layer may call, by its exact engine.h name.
_SYMBOLS = (
    "pnam_cpugrad_version", "pnam_last_error", "pnam_capabilities",
    "pnam_cpugrad_has_gpu", "pnam_metadata_loudness", "pnam_metadata_gain",
    "pnam_a2_metadata", "pnam_a2_initialize_packed_v1", "pnam_a2_initial_config_v1", "pnam_a2_hyper_layout_v1", "pnam_a2_initialize_hyper_v1", "pnam_a2_initialize_hyper_v2", "pnam_a2_initialize_film_v1", "pnam_hyper_create", "pnam_hyper_destroy", "pnam_hyper_enable_eigen",
    "pnam_hyper_forward", "pnam_hyper_backward", "pnam_adam_eigen", "pnam_adam_grouped", "pnam_gpu_step_times",
    "pnam_film_create", "pnam_film_destroy", "pnam_film_forward", "pnam_film_backward", "pnam_host_parametric_create",
    "pnam_host_parametric_bind", "pnam_host_parametric_capture", "pnam_host_parametric_capture_host", "pnam_host_parametric_step",
    "pnam_host_parametric_times", "pnam_host_parametric_destroy", "pnam_host_parametric_options", "pnam_host_parametric_create_split", "pnam_host_parametric_prefetch_options", "pnam_host_parametric_activation_options", "pnam_host_parametric_batch_options", "pnam_host_training_options", "pnam_host_training_views", "pnam_host_mixed_step", "pnam_host_training_policy", "pnam_host_mixed_levels", "pnam_host_cpu_times", "pnam_host_gpu_profile_at", "pnam_host_gpu_profile_reset",
    "pnam_host_parametric_capture_batch", "pnam_host_parametric_resident_active",
    "pnam_host_parametric_contiguous", "pnam_host_parametric_sampled",
    "pnam_host_parametric_run_schedule", "pnam_training_storage_create", "pnam_training_storage_destroy",
    "pnam_checkpoint_write_v1", "pnam_checkpoint_open_v1", "pnam_checkpoint_close_v1",
    "pnam_checkpoint_count_v1", "pnam_checkpoint_info_v1", "pnam_checkpoint_read_v1",
    "pnam_checkpoint_write_atomic_v1", "pnam_checkpoint_replace_field_v1",
    "pnam_training_checkpoint_write_v1", "pnam_training_checkpoint_clocks_v1",
    "pnam_training_checkpoint_restore_v1", "pnam_training_checkpoint_inactive_v1", "pnam_training_checkpoint_guard_v1",
    "pnam_training_session_create_v1", "pnam_training_session_destroy_v1",
    "pnam_training_session_begin_v1", "pnam_training_session_progress_v1",
    "pnam_training_session_finish_v1", "pnam_training_session_commit_v1", "pnam_training_selection_v1",
    "pnam_training_telemetry_create_v1",
    "pnam_training_telemetry_destroy_v1",
    "pnam_training_telemetry_record_v1",
    "pnam_training_telemetry_validation_v1",
    "pnam_training_telemetry_timing_v1",
    "pnam_training_telemetry_validation_count_v1",
    "pnam_training_telemetry_validations_v1",
    "pnam_training_telemetry_append_v1",
    "pnam_training_telemetry_late_v1",
    "pnam_training_telemetry_history_count_v1",
    "pnam_training_telemetry_history_v1",
    "pnam_training_telemetry_due_v1",
    "pnam_training_file_write_v1", "pnam_training_file_candidate_v1", "pnam_training_file_publish_v1",
    "pnam_training_file_prune_v1", "pnam_training_file_late_v1",
    "pnam_training_progress_create_v1", "pnam_training_progress_destroy_v1", "pnam_training_progress_start_v1",
    "pnam_training_progress_update_v1", "pnam_training_progress_get_v1", "pnam_training_progress_warning_v1",
    "pnam_training_progress_stop_v1",
    "pnam_training_control_create_v1", "pnam_training_control_destroy_v1", "pnam_training_control_decide_v1",
    "pnam_training_control_epoch_target_v1", "pnam_training_control_export_request_v1", "pnam_training_control_export_result_v1",
    "pnam_training_model_layout_create_v1", "pnam_training_model_layout_clone_v1", "pnam_training_model_layout_destroy_v1",
    "pnam_training_model_layout_info_v1", "pnam_training_model_layout_storage_v1", "pnam_training_model_layout_export_v1",
    "pnam_training_buffers_create_v1", "pnam_training_buffers_destroy_v1", "pnam_training_buffers_slot_v1",
    "pnam_training_buffers_info_v1", "pnam_training_buffers_restore_v1",
    "pnam_training_buffers_initialize_step_v1", "pnam_training_buffers_update_v1",
    "pnam_training_buffers_policy_configure_v1", "pnam_training_buffers_policy_state_v1",
    "pnam_training_rates_v1", "pnam_training_validate_weights_v1", "pnam_training_validate_adam_v1", "pnam_training_average_v1",
    "pnam_cpu_pool_create", "pnam_cpu_pool_destroy", "pnam_cpu_pool_run",
    "pnam_training_batch_plan", "pnam_training_batch_plan_seeded_v1", "pnam_training_epoch_loop", "pnam_training_batch_loop",
    "pnam_fir_fft_create", "pnam_fir_fft_destroy", "pnam_fir_fft_forward", "pnam_fir_fft_backward",
    "pnam_host_cpu_options", "pnam_host_cpu_create", "pnam_host_cpu_destroy", "pnam_host_cpu_bind", "pnam_host_cpu_capture", "pnam_host_cpu_capture_ex", "pnam_host_cpu_step",
    "pnam_cpu_pool_mse", "pnam_cpu_pool_loss",
    "pnam_gpu_create", "pnam_gpu_create_ex", "pnam_gpu_destroy",
    "pnam_gpu_device_name", "pnam_gpu_driver_name", "pnam_gpu_data_budget", "pnam_gpu_add_side", "pnam_gpu_add_packed", "pnam_gpu_packed_step", "pnam_gpu_set_packed_cache_limit", "pnam_gpu_packed_recording_count", "pnam_gpu_predict", "pnam_gpu_side_count",
    "pnam_gpu_side_channels", "pnam_gpu_set_weights", "pnam_gpu_forward",
    "pnam_gpu_forward_per_window", "pnam_gpu_backward",
    "pnam_gpu_backward_per_window", "pnam_gpu_step",
    "pnam_gpu_step_per_window", "pnam_gpu_set_training_data", "pnam_gpu_step_resident",
    "pnam_gpu_set_training_data_cached", "pnam_gpu_set_training_data_fp16", "pnam_gpu_use_target_spectra",
    "pnam_gpu_adam_create", "pnam_gpu_adam_update",
    "pnam_gpu_adam_set_state", "pnam_gpu_adam_get_state",
    "pnam_gpu_adam_start", "pnam_gpu_adam_finish",
    "pnam_gpu_adam_update_mode", "pnam_gpu_adam_start_mode",
    "pnam_gpu_hyper_create", "pnam_gpu_film_create", "pnam_gpu_select_conditioner",
    "pnam_gpu_conditioner_forward", "pnam_gpu_conditioner_backward",
    "pnam_gpu_enable_prefetch", "pnam_gpu_prefetch",
    "pnam_gpu_select_prefetch", "pnam_gpu_release_prefetch",
    "pnam_gpu_step_begin", "pnam_gpu_step_begin_resident", "pnam_gpu_step_finish",
    "pnam_gpu_resident_init", "pnam_gpu_resident_prepare", "pnam_gpu_resident_update", "pnam_gpu_resident_sync",
    "pnam_gpu_resident_shared_supported",
    "paranam_amx_outer",
    "pnam_gpu_arithmetic_modes", "pnam_gpu_arithmetic",
    "pnam_gpu_tuning", "pnam_gpu_step_options", "pnam_gpu_ir_mode", "pnam_gpu_profile", "pnam_gpu_weight_grad_us",
    "pnam_gpu_kernel_time", "pnam_gpu_clear_kernel_times",
    "a2_create", "a2_create_activation", "a2_destroy", "a2_count",
    "a2_forward", "a2_backward", "a2_mse",
    "mrstft_create", "mrstft_create_floor", "mrstft_destroy",
    "mrstft_enable_residual", "mrstft_cache_create", "mrstft_cache_destroy",
    "mrstft_set_cache", "mrstft_cache_stats", "mrstft_forward",
    "mrstft_backward", "mrstft_count",
    "adam_update",
)

_GPU_REQUIRED = ("pnam_gpu_create_ex", "pnam_gpu_destroy", "pnam_gpu_add_side",
                 "pnam_gpu_side_count", "pnam_gpu_device_name",
                 "pnam_gpu_forward", "pnam_gpu_forward_per_window",
                 "pnam_gpu_backward", "pnam_gpu_backward_per_window")
_CPU_REQUIRED = ("a2_create", "a2_destroy", "a2_count", "a2_forward", "a2_backward")
_CPU_MRSTFT_REQUIRED = ("mrstft_create", "mrstft_destroy", "mrstft_count",
                        "mrstft_forward", "mrstft_backward")
_GPU_PREFETCH = ("pnam_gpu_enable_prefetch", "pnam_gpu_prefetch",
                 "pnam_gpu_select_prefetch", "pnam_gpu_release_prefetch")


class _Library:
    """A loaded DSO with probed symbols; missing ones are named, not hidden."""

    def __init__(self, raw, path):
        self.raw = raw
        self.path = Path(path)
        self.symbols = {}
        self._driver_lock = threading.Lock()
        self._driver_request = None
        self._driver_name = ""
        for name in _SYMBOLS:
            fn = getattr(raw, name, None)
            if fn is not None:
                self.symbols[name] = fn
        self._configure()

    def _configure(self):
        handle = ctypes.c_void_p
        f32 = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
        f64 = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
        s = self.symbols

        def sig(name, argtypes, restype):
            if name in s:
                s[name].argtypes = argtypes
                s[name].restype = restype

        sig("pnam_cpugrad_version", [], ctypes.c_char_p)
        sig("pnam_last_error", [], ctypes.c_char_p)
        sig("pnam_capabilities", [], ctypes.c_uint32)
        sig("pnam_cpugrad_has_gpu", [], ctypes.c_int)
        dp = ctypes.POINTER(ctypes.c_double)
        sig("pnam_metadata_loudness", [f32, ctypes.c_size_t, ctypes.c_size_t, dp], ctypes.c_int)
        sig("pnam_metadata_gain", [f64, dp], ctypes.c_int)
        sig("pnam_a2_metadata", [f32, ctypes.c_size_t, ctypes.c_int, ctypes.c_float,
            ctypes.c_int, ctypes.c_int, f32, ctypes.c_size_t, dp, dp], ctypes.c_int)
        sizep = ctypes.POINTER(ctypes.c_size_t)
        sig("pnam_a2_initialize_packed_v1", [ctypes.c_uint64, ctypes.c_int,
            f32, ctypes.c_size_t, f32, ctypes.c_size_t, sizep, sizep], ctypes.c_int)
        i32 = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
        sig("pnam_a2_hyper_layout_v1", [ctypes.c_int], ctypes.c_char_p)
        sig("pnam_a2_initialize_hyper_v1", [ctypes.c_uint64, ctypes.c_uint64,
            ctypes.c_int, ctypes.c_int, i32, ctypes.c_size_t, f32, ctypes.c_size_t,
            i32, ctypes.c_size_t, f32, ctypes.c_size_t, ctypes.POINTER(ctypes.c_uint64)], ctypes.c_int)
        sig("pnam_a2_initialize_hyper_v2", [ctypes.c_uint64, ctypes.c_uint64,
            ctypes.c_int, ctypes.c_int, i32, ctypes.c_size_t, f32, ctypes.c_size_t,
            i32, ctypes.c_size_t, f32, ctypes.c_size_t, ctypes.POINTER(ctypes.c_uint64)], ctypes.c_int)
        sig("pnam_a2_initialize_film_v1", [ctypes.c_uint64, ctypes.c_int, ctypes.c_int,
            f32, ctypes.c_size_t, f32, ctypes.c_size_t], ctypes.c_int)
        sig("pnam_a2_initial_config_v1", [ctypes.c_int, ctypes.c_int], ctypes.c_char_p)
        sig("pnam_gpu_create", [ctypes.c_int] * 4, handle)
        sig("pnam_gpu_create_ex", [ctypes.POINTER(_GpuOptions)], handle)
        sig("pnam_gpu_destroy", [handle], None)
        sig("pnam_gpu_device_name", [handle], ctypes.c_char_p)
        sig("pnam_gpu_driver_name", [handle], ctypes.c_char_p)
        sig("pnam_gpu_data_budget", [handle, ctypes.c_int], ctypes.c_size_t)
        u32 = np.ctypeslib.ndpointer(np.uint32, flags="C_CONTIGUOUS")
        sig("pnam_gpu_set_training_data_cached", [handle, ctypes.c_int, f32, ctypes.c_size_t,
                                                  u32, ctypes.c_size_t], ctypes.c_int)
        sig("pnam_gpu_use_target_spectra", [handle, ctypes.c_int, ctypes.c_int], ctypes.c_int)
        sig("pnam_gpu_enable_prefetch", [handle, ctypes.c_int], ctypes.c_int)
        sig("pnam_gpu_prefetch", [handle, ctypes.c_int, ctypes.c_int, f32, f32], ctypes.c_int)
        for name in ("pnam_gpu_select_prefetch", "pnam_gpu_release_prefetch"):
            sig(name, [handle, ctypes.c_int, ctypes.c_int], ctypes.c_int)
        sizes = np.ctypeslib.ndpointer(np.uintp, ndim=1, flags="C_CONTIGUOUS")
        flat = np.ctypeslib.ndpointer(np.float32, ndim=1, flags="C_CONTIGUOUS")
        sig("pnam_gpu_adam_create", [handle, ctypes.c_size_t, sizes, flat], ctypes.c_int)
        sig("pnam_gpu_adam_update", [handle, flat, flat, flat, ctypes.c_size_t,
                                      ctypes.c_float, ctypes.c_float, ctypes.c_float,
                                      flat], ctypes.c_int)
        sig("pnam_gpu_adam_set_state", [handle, flat], ctypes.c_int)
        sig("pnam_gpu_adam_get_state", [handle, flat], ctypes.c_int)
        sig("pnam_gpu_adam_start", [handle, flat, flat, flat, ctypes.c_size_t,
                                     ctypes.c_float, ctypes.c_float, ctypes.c_float], ctypes.c_int)
        sig("pnam_gpu_adam_finish", [handle, flat], ctypes.c_int)
        sig("pnam_gpu_adam_update_mode", [handle, flat, flat, flat, ctypes.c_size_t,
                                           ctypes.c_float, ctypes.c_float, ctypes.c_float,
                                           ctypes.c_int, flat], ctypes.c_int)
        sig("pnam_gpu_adam_start_mode", [handle, flat, flat, flat, ctypes.c_size_t,
                                          ctypes.c_float, ctypes.c_float, ctypes.c_float,
                                          ctypes.c_int], ctypes.c_int)
        ints = np.ctypeslib.ndpointer(np.int32, ndim=1, flags="C_CONTIGUOUS")
        target = ctypes.POINTER(_GpuHyperTarget)
        sig("pnam_hyper_create", [ctypes.c_int, ints, ctypes.c_int, ctypes.c_float, flat, target, ctypes.c_int], handle)
        sig("pnam_film_create", [ctypes.c_int, ctypes.c_int, ints, ints, ctypes.c_int,
                                 ctypes.c_float, ints, ints, ctypes.c_int, ints, ints, ctypes.c_int], handle)
        sig("pnam_film_destroy", [handle], None)
        sig("pnam_film_forward", [handle, flat, flat, flat, flat], ctypes.c_int)
        sig("pnam_film_backward", [handle, flat, flat, flat], ctypes.c_int)
        sig("pnam_host_parametric_create", [handle, handle, handle, handle, ctypes.c_uint], handle)
        sig("pnam_host_parametric_create_split", [sizes, ints, ctypes.c_size_t, ctypes.c_size_t,
            handle, handle, handle, ctypes.c_uint, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_int], handle)
        sig("pnam_host_parametric_activation_options", [handle, ctypes.c_int], ctypes.c_int)
        sig("pnam_host_training_options", [handle,handle,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_uint,ctypes.c_int,ctypes.c_int],ctypes.c_int)
        sig("pnam_host_mixed_levels", [handle,handle,flat,ctypes.c_size_t],ctypes.c_int)
        sig("pnam_host_training_policy", [handle, handle, sizes, sizes, sizes, sizes, ctypes.c_size_t,
            ctypes.c_size_t, handle, handle, handle], ctypes.c_int)
        sig("pnam_host_mixed_step", [handle, handle, sizes, u32, ctypes.c_size_t, ctypes.c_size_t,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_int], ctypes.c_int)
        sig("pnam_host_training_views", [handle,handle,sizes,sizes,sizes,ctypes.c_size_t],ctypes.c_int)
        sig("pnam_host_cpu_times", [handle,f64,ctypes.c_int],ctypes.c_int)
        sig("pnam_host_gpu_profile_at", [handle,ctypes.c_size_t,ctypes.POINTER(ctypes.c_double),ctypes.POINTER(ctypes.c_size_t)],ctypes.c_char_p)
        sig("pnam_host_gpu_profile_reset", [handle],None)
        sig("pnam_host_parametric_batch_options", [handle,ctypes.c_float,ctypes.c_int,ctypes.c_int,ctypes.c_int],ctypes.c_int)
        sig("pnam_host_parametric_capture_batch", [handle,ctypes.c_size_t,f32,f32,ctypes.c_int,ctypes.c_double,ctypes.c_double],ctypes.c_int)
        sig("pnam_host_parametric_resident_active", [handle],ctypes.c_int)
        sig("pnam_host_parametric_prefetch_options", [handle, ctypes.c_int, ctypes.c_int], ctypes.c_int)
        sig("pnam_host_parametric_options", [handle, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int], ctypes.c_int)
        sig("pnam_host_parametric_bind", [handle, ctypes.c_int, sizes, sizes, sizes, sizes, ctypes.c_size_t], ctypes.c_int)
        sig("pnam_host_parametric_contiguous", [handle, ctypes.c_int, flat, ctypes.c_size_t], ctypes.c_int)
        sig("pnam_host_parametric_sampled", [handle, ctypes.c_size_t, ctypes.c_size_t,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int,
            ctypes.POINTER(ctypes.c_size_t)], ctypes.c_int)
        sig("pnam_cpu_pool_create", [ctypes.c_size_t], handle)
        sig("pnam_cpu_pool_destroy", [handle], None)
        sig("pnam_cpu_pool_run", [handle, sizes, sizes, sizes, sizes, ctypes.c_size_t, ctypes.c_int], ctypes.c_int)
        sig("pnam_cpu_pool_mse", [handle, ints, ints, flat, ctypes.c_int,
            sizes, sizes, sizes, sizes, ctypes.c_size_t, ctypes.c_double], ctypes.c_int)
        sig("pnam_cpu_pool_loss", [handle, flat, flat, flat, ctypes.c_size_t,
            ctypes.c_size_t, sizes, ctypes.c_int, flat], ctypes.c_int)
        sig("pnam_training_batch_plan", [sizes, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_int,
            _TrainingShuffle, handle, sizes, sizes, sizes, ctypes.POINTER(ctypes.c_size_t)], ctypes.c_int)
        sig("pnam_training_batch_plan_seeded_v1", [sizes, ctypes.c_size_t, ctypes.c_void_p,
            ctypes.c_size_t, ctypes.c_int, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
            ctypes.c_size_t, sizes, sizes, sizes, ctypes.POINTER(ctypes.c_size_t)], ctypes.c_int)
        sig("pnam_training_epoch_loop", [ctypes.c_size_t, _TrainingEpochCallback,
            _TrainingEpochCallback, handle], ctypes.c_int)
        sig("pnam_host_cpu_create", [ctypes.c_int, ctypes.c_int, ctypes.c_int, ints, flat,
            ctypes.c_int, ctypes.c_int, handle, handle, handle, ctypes.c_int, ctypes.c_int,
            ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_size_t, ctypes.c_int, ctypes.c_int], handle)
        sig("pnam_fir_fft_create", [ctypes.c_size_t, ctypes.c_size_t], handle)
        sig("pnam_fir_fft_destroy", [handle], None)
        sig("pnam_fir_fft_forward", [handle, flat, flat, flat], ctypes.c_int)
        sig("pnam_fir_fft_backward", [handle, flat, flat, flat], ctypes.c_int)
        sig("pnam_host_cpu_options", [handle, ctypes.c_int, ctypes.c_int, ctypes.c_int], ctypes.c_int)
        sig("pnam_host_cpu_destroy", [handle], None)
        sig("pnam_host_cpu_bind", [handle, ctypes.c_int, sizes, sizes, sizes, sizes, ctypes.c_size_t, handle], ctypes.c_int)
        sig("pnam_host_cpu_capture", [handle, ctypes.c_size_t, flat, flat, ctypes.c_size_t, flat, ctypes.c_size_t, flat], ctypes.c_int)
        sig("pnam_host_cpu_capture_ex", [handle, ctypes.c_size_t, flat, flat, ctypes.c_size_t, flat, ctypes.c_size_t, flat,
            ctypes.c_int, ctypes.c_double, ctypes.c_double], ctypes.c_int)
        sig("pnam_host_cpu_step", [handle, ctypes.c_size_t, u32, ctypes.c_size_t, ctypes.c_size_t,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_int], ctypes.c_int)
        sig("pnam_training_batch_loop", [handle, handle, sizes, u32, f64, ctypes.c_size_t,
            ctypes.c_size_t, ctypes.c_size_t, ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_int,
            _TrainingEpochCallback, _TrainingFallback, _TrainingNativeProgress, handle], ctypes.c_int)
        from .native_checkpoint_io import CheckpointEntry, TrainingCheckpointBlock, TrainingCheckpointClocks
        entryp = ctypes.POINTER(CheckpointEntry)
        sig("pnam_checkpoint_write_v1", [ctypes.c_char_p, entryp, ctypes.c_size_t], ctypes.c_int)
        sig("pnam_checkpoint_open_v1", [ctypes.c_char_p], handle)
        sig("pnam_checkpoint_close_v1", [handle], None)
        sig("pnam_checkpoint_count_v1", [handle], ctypes.c_size_t)
        sig("pnam_checkpoint_info_v1", [handle, ctypes.c_size_t, entryp], ctypes.c_int)
        sig("pnam_checkpoint_read_v1", [handle, ctypes.c_size_t, handle, ctypes.c_size_t], ctypes.c_int)
        blockp = ctypes.POINTER(TrainingCheckpointBlock)
        clockp = ctypes.POINTER(TrainingCheckpointClocks)
        sig("pnam_checkpoint_write_atomic_v1", [ctypes.c_char_p, entryp, ctypes.c_size_t], ctypes.c_int)
        sig("pnam_checkpoint_replace_field_v1", [ctypes.c_char_p, entryp], ctypes.c_int)
        sig("pnam_training_checkpoint_write_v1", [ctypes.c_char_p, clockp, blockp, ctypes.c_size_t,
            entryp, ctypes.c_size_t, ctypes.c_int], ctypes.c_int)
        sig("pnam_training_checkpoint_clocks_v1", [handle, clockp], ctypes.c_int)
        sig("pnam_training_checkpoint_restore_v1", [handle, blockp, ctypes.c_size_t], ctypes.c_int)
        sig("pnam_training_checkpoint_inactive_v1", [handle, ctypes.c_uint64, handle, ctypes.c_size_t], ctypes.c_int)
        sig("pnam_training_checkpoint_guard_v1", [handle, handle, handle, ctypes.c_size_t], ctypes.c_int)
        from .native_training_state import SessionClocks, Candidate, HistoryRow, TrainingTiming
        u64 = ctypes.c_uint64
        sessionp = ctypes.POINTER(SessionClocks)
        sig("pnam_training_session_create_v1", [u64, u64, u64, ctypes.c_int], handle)
        sig("pnam_training_session_destroy_v1", [handle], None)
        sig("pnam_training_session_begin_v1", [handle, u64, u64], ctypes.c_int)
        sig("pnam_training_session_progress_v1", [handle, u64, u64, u64, sessionp], ctypes.c_int)
        sig("pnam_training_session_finish_v1", [handle, sessionp], ctypes.c_int)
        sig("pnam_training_session_commit_v1", [handle, u64, u64, u64], ctypes.c_int)
        sig("pnam_training_selection_v1", [ctypes.POINTER(Candidate), ctypes.c_size_t, ctypes.c_int,
            ctypes.c_double, ctypes.c_int, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)], ctypes.c_int)
        dp, hp, tp, ip = (ctypes.POINTER(x) for x in (ctypes.c_double, HistoryRow, TrainingTiming, ctypes.c_int))
        sig("pnam_training_telemetry_create_v1", [u64, ctypes.c_double, dp, ctypes.c_size_t, hp, ctypes.c_size_t], handle)
        sig("pnam_training_telemetry_destroy_v1", [handle], None)
        sig("pnam_training_telemetry_record_v1", [handle, u64, ctypes.c_double], ctypes.c_int)
        sig("pnam_training_telemetry_validation_v1", [handle, ctypes.c_double], ctypes.c_int)
        sig("pnam_training_telemetry_timing_v1", [handle, u64, u64, tp], ctypes.c_int)
        sig("pnam_training_telemetry_validation_count_v1", [handle], ctypes.c_size_t)
        sig("pnam_training_telemetry_validations_v1", [handle, dp, ctypes.c_size_t], ctypes.c_int)
        sig("pnam_training_telemetry_append_v1", [handle, u64] + [ctypes.c_double]*4, ctypes.c_int)
        sig("pnam_training_telemetry_late_v1", [handle, ctypes.c_int, u64, ctypes.c_double, ip], ctypes.c_int)
        sig("pnam_training_telemetry_history_count_v1", [handle], ctypes.c_size_t)
        sig("pnam_training_telemetry_history_v1", [handle, hp, ctypes.c_size_t, dp], ctypes.c_int)
        sig("pnam_training_telemetry_due_v1", [u64, u64, u64, ctypes.c_int, ip], ctypes.c_int)
        sig("pnam_training_file_write_v1", [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t], ctypes.c_int)
        sig("pnam_training_file_candidate_v1", [ctypes.c_char_p, u64, ctypes.c_char_p, ctypes.c_size_t], ctypes.c_int)
        sig("pnam_training_file_publish_v1", [ctypes.c_char_p, ctypes.c_char_p, u64, u64], ctypes.c_int)
        sig("pnam_training_file_prune_v1", [ctypes.c_char_p, ctypes.POINTER(u64), ctypes.c_size_t], ctypes.c_int)
        sig("pnam_training_file_late_v1", [ctypes.c_char_p, u64, ctypes.c_int, ctypes.c_double], ctypes.c_int)
        sig("pnam_training_progress_create_v1", [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_double], handle)
        sig("pnam_training_progress_destroy_v1", [handle], None)
        sig("pnam_training_progress_start_v1", [handle], ctypes.c_int)
        sig("pnam_training_progress_update_v1", [handle, ctypes.c_char_p], ctypes.c_int)
        sig("pnam_training_progress_get_v1", [handle, ctypes.c_char_p, ctypes.POINTER(ctypes.c_char_p)], ctypes.c_int)
        sig("pnam_training_progress_warning_v1", [handle, ctypes.POINTER(ctypes.c_char_p)], ctypes.c_int)
        sig("pnam_training_progress_stop_v1", [handle, ctypes.c_int], ctypes.c_int)
        from .native_training_control import ControlDecision
        sig("pnam_training_control_create_v1", [ctypes.c_char_p, ctypes.c_int], handle)
        sig("pnam_training_control_destroy_v1", [handle], None)
        sig("pnam_training_control_decide_v1", [handle, handle, u64, ctypes.c_int, u64, ctypes.c_char_p,
            ctypes.c_char_p, ctypes.POINTER(ControlDecision)], ctypes.c_int)
        sig("pnam_training_control_epoch_target_v1", [handle, u64, ctypes.POINTER(u64)], ctypes.c_int)
        sig("pnam_training_control_export_request_v1", [handle, ctypes.POINTER(ctypes.c_char_p)], ctypes.c_int)
        sig("pnam_training_control_export_result_v1", [handle, ctypes.c_int, ctypes.c_char_p], ctypes.c_int)
        sig("pnam_training_rates_v1", [ctypes.c_int, ctypes.c_double, ctypes.c_double,
            ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
            ctypes.c_double, f64, ctypes.c_size_t], ctypes.c_int)
        sig("pnam_training_validate_weights_v1", [f32, ctypes.c_size_t], ctypes.c_int)
        sig("pnam_training_validate_adam_v1", [f32, f32, f32, ctypes.c_size_t], ctypes.c_int)
        sig("pnam_training_average_v1", [f32, f32, ctypes.c_size_t, ctypes.c_double], ctypes.c_int)
        sig("pnam_training_model_layout_create_v1", [ctypes.c_char_p], handle)
        sig("pnam_training_model_layout_clone_v1", [handle], handle)
        sig("pnam_training_model_layout_destroy_v1", [handle], None)
        sig("pnam_training_model_layout_info_v1", [handle, ctypes.POINTER(ctypes.c_char_p)], ctypes.c_int)
        sig("pnam_training_model_layout_export_v1", [handle, ctypes.POINTER(ctypes.c_char_p)], ctypes.c_int)
        sig("pnam_training_model_layout_storage_v1", [handle, ctypes.c_size_t, ctypes.POINTER(handle), sizep], ctypes.c_int)
        sig("pnam_training_buffers_create_v1", [ctypes.POINTER(handle), sizep, ctypes.c_size_t,
            ctypes.c_int, ctypes.c_uint64, ctypes.c_int], handle)
        sig("pnam_training_buffers_destroy_v1", [handle], None)
        sig("pnam_training_buffers_slot_v1", [handle, ctypes.c_size_t, ctypes.c_int, ctypes.POINTER(handle)], ctypes.c_int)
        sig("pnam_training_buffers_info_v1", [handle, ctypes.POINTER(handle), ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_int)], ctypes.c_int)
        sig("pnam_training_buffers_restore_v1", [handle, ctypes.c_uint64, ctypes.c_uint64], ctypes.c_int)
        sig("pnam_training_buffers_initialize_step_v1", [handle], ctypes.c_int)
        sig("pnam_training_buffers_update_v1", [handle, ctypes.c_uint64], ctypes.c_int)
        sig("pnam_training_buffers_policy_configure_v1", [handle, sizep, ctypes.c_size_t,
            ctypes.c_uint, ctypes.c_int, ctypes.c_size_t, sizep, sizep, ctypes.c_size_t, ctypes.c_int], ctypes.c_int)
        sig("pnam_training_buffers_policy_state_v1", [handle, ctypes.POINTER(handle), sizep,
            ctypes.POINTER(handle), ctypes.POINTER(handle), ctypes.POINTER(handle), sizep,
            ctypes.POINTER(ctypes.c_int)], ctypes.c_int)
        sig("pnam_training_storage_create", [ctypes.c_size_t], handle)
        sig("pnam_training_storage_destroy", [handle], None)
        sig("pnam_host_parametric_run_schedule", [handle, sizes, u32, f64,
            ctypes.c_size_t, ctypes.c_size_t, ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_int, ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_size_t)], ctypes.c_int)
        sig("pnam_host_parametric_capture", [handle, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_uint32,
                                            ctypes.c_uint32, flat, ctypes.c_size_t, flat], ctypes.c_int)
        sig("pnam_host_parametric_capture_host", [handle, ctypes.c_size_t, flat, flat,
            ctypes.c_uint32, flat, ctypes.c_size_t, flat], ctypes.c_int)
        sig("pnam_host_parametric_step", [handle, ctypes.c_size_t, u32, ctypes.c_size_t, ctypes.c_size_t,
                                         ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int], ctypes.c_int)
        sig("pnam_host_parametric_times", [handle, f64, ctypes.c_int], ctypes.c_int)
        sig("pnam_host_parametric_destroy", [handle], None)
        sig("pnam_hyper_enable_eigen", [handle], ctypes.c_int)
        sig("pnam_hyper_destroy", [handle], None)
        sig("pnam_hyper_forward", [handle, flat, flat, flat], ctypes.c_int)
        sig("pnam_hyper_backward", [handle, flat, flat], ctypes.c_int)
        sig("pnam_adam_grouped", [sizes, sizes, sizes, sizes, sizes, f64,
            ctypes.c_size_t, ctypes.c_size_t, ctypes.c_double, ctypes.c_double,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int], ctypes.c_int)
        sig("pnam_adam_eigen", [sizes, sizes, sizes, sizes, sizes, f64, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_double, ctypes.c_double], ctypes.c_int)
        sig("pnam_gpu_step_times", [handle, ctypes.c_int, f64, ctypes.c_int], ctypes.c_int)
        sig("pnam_gpu_select_conditioner", [handle, ctypes.c_int], ctypes.c_int)
        sig("pnam_gpu_hyper_create", [handle, ctypes.c_int, ints, ctypes.c_int,
                                       ctypes.c_float, flat, target, ctypes.c_int], ctypes.c_int)
        sig("pnam_gpu_film_create", [handle, ctypes.c_int, ints, ctypes.c_int,
                                      ctypes.c_float, ints, ints, ctypes.c_int,
                                      ints, ints, ctypes.c_int], ctypes.c_int)
        sig("pnam_gpu_conditioner_forward", [handle, flat, flat, flat, flat], ctypes.c_int)
        sig("pnam_gpu_conditioner_backward", [handle, flat, flat, flat], ctypes.c_int)
        sig("pnam_gpu_add_side",
            [handle, ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_int],
            ctypes.c_int)
        sig("pnam_gpu_add_packed", [handle, ctypes.c_float, ctypes.c_float, ctypes.c_int], ctypes.c_int)
        sig("pnam_gpu_set_packed_cache_limit", [handle, ctypes.c_size_t], ctypes.c_int)
        sig("pnam_gpu_packed_recording_count", [handle], ctypes.c_size_t)
        sig("pnam_gpu_predict", [handle, ctypes.c_int, f32, ctypes.c_void_p, ctypes.c_void_p, f32], ctypes.c_int)
        sig("pnam_gpu_packed_step", [handle, f32, f32, ctypes.c_void_p, ctypes.c_void_p,
                                 ctypes.c_void_p, f32, f32, f32], ctypes.c_int)
        sig("pnam_gpu_side_count", [handle, ctypes.c_int], ctypes.c_size_t)
        sig("pnam_gpu_side_channels", [handle, ctypes.c_int], ctypes.c_int)
        sig("pnam_gpu_set_weights", [handle, ctypes.c_int, f32], ctypes.c_int)
        sig("pnam_gpu_tuning", [handle, ctypes.c_int, ctypes.c_int, ctypes.c_uint32], ctypes.c_int)
        sig("pnam_gpu_resident_init", [handle, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
                                      f32, f32, f32, f32], ctypes.c_int)
        sig("pnam_gpu_resident_prepare", [handle, f32, f32, f32, f32, ctypes.c_void_p, f64], ctypes.c_int)
        sig("pnam_gpu_resident_update", [handle, ctypes.c_size_t, ctypes.c_float, ctypes.c_float,
                                        ctypes.c_float, ctypes.c_float, ctypes.c_int], ctypes.c_int)
        sig("pnam_gpu_resident_sync", [handle, f32, f32, f32, f32], ctypes.c_int)
        sig("pnam_gpu_arithmetic_modes", [handle, ctypes.c_int], ctypes.c_int)
        sig("pnam_gpu_arithmetic", [handle, ctypes.c_int, ctypes.c_uint], ctypes.c_int)
        sig("pnam_gpu_ir_mode", [handle, ctypes.c_int, ctypes.c_int], ctypes.c_int)
        sig("pnam_gpu_step_options", [handle, ctypes.c_int, ctypes.c_int, ctypes.c_int], ctypes.c_int)
        sig("pnam_gpu_profile", [handle, ctypes.c_int, ctypes.c_int], ctypes.c_int)
        sig("pnam_gpu_weight_grad_us", [handle, ctypes.c_int], ctypes.c_double)
        sig("pnam_gpu_kernel_time", [handle, ctypes.c_int, ctypes.c_size_t,
                                    ctypes.POINTER(ctypes.c_double),
                                    ctypes.POINTER(ctypes.c_size_t)], ctypes.c_char_p)
        sig("pnam_gpu_clear_kernel_times", [handle, ctypes.c_int], ctypes.c_int)
        for name in ("pnam_gpu_forward", "pnam_gpu_forward_per_window"):
            # targets/errors are nullable: pass None or an array, so the
            # pointer slots stay untyped (c_void_p accepts both via .ctypes).
            sig(name, [handle, ctypes.c_int, f32, f32,
                       ctypes.c_void_p, f32, ctypes.c_void_p], ctypes.c_int)
        for name in ("pnam_gpu_backward", "pnam_gpu_backward_per_window"):
            sig(name, [handle, ctypes.c_int, f32, f32], ctypes.c_int)
        sig("pnam_gpu_step",
            [handle, ctypes.c_int, f32, f32, f32, f32, f32, ctypes.c_void_p],
            ctypes.c_int)
        sig("pnam_gpu_set_training_data_fp16", [handle, ctypes.c_int, f32, ctypes.c_void_p,
            ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t], ctypes.c_int)
        sig("pnam_gpu_resident_shared_supported", [], ctypes.c_int)
        sig("pnam_gpu_set_training_data", [handle, ctypes.c_int, f32, ctypes.c_size_t], ctypes.c_int)
        u32_2d = np.ctypeslib.ndpointer(np.uint32, ndim=2, flags="C_CONTIGUOUS")
        sig("pnam_gpu_step_resident", [handle, ctypes.c_int, f32, u32_2d, f32, f32], ctypes.c_int)
        sig("pnam_gpu_step_per_window",
            [handle, ctypes.c_int, f32, f32, f32, f32,
             ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p], ctypes.c_int)
        sig("pnam_gpu_step_begin",
            [handle, ctypes.c_int, f32, f32, f32, f32, ctypes.c_int, f32],
            ctypes.c_int)
        sig("pnam_gpu_step_begin_resident",
            [handle, ctypes.c_int, f32, u32_2d, f32, ctypes.c_int, f32], ctypes.c_int)
        sig("pnam_gpu_step_finish",
            [handle, ctypes.c_int, f32, f32, ctypes.c_void_p], ctypes.c_int)
        # CPU-compatible surface (identical to fast_cpu_model).
        flat = np.ctypeslib.ndpointer(np.float32, ndim=1, flags="C_CONTIGUOUS")
        doubles = np.ctypeslib.ndpointer(np.float64, ndim=1, flags="C_CONTIGUOUS")
        sig("a2_create", [ctypes.c_int, ctypes.c_int, ctypes.c_float], handle)
        sig("a2_create_activation",
            [ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_int], handle)
        sig("a2_destroy", [handle], None)
        sig("a2_count", [handle], ctypes.c_size_t)
        sig("a2_forward", [handle, flat, flat, flat], ctypes.c_int)
        sig("a2_backward", [handle, flat, flat], ctypes.c_int)
        sig("a2_mse", [handle, flat, flat, flat, ctypes.c_float, flat],
            ctypes.c_int)
        sig("mrstft_create", [ctypes.c_int, ctypes.c_int], handle)
        sig("mrstft_create_floor",
            [ctypes.c_int, ctypes.c_int, ctypes.c_float], handle)
        sig("mrstft_destroy", [handle], None)
        sig("mrstft_enable_residual", [handle], ctypes.c_int)
        sig("mrstft_count", [handle, ctypes.c_int], ctypes.c_int)
        sig("mrstft_forward", [handle, flat, flat, doubles], ctypes.c_int)
        sig("mrstft_backward", [handle, doubles, doubles, flat], ctypes.c_int)
        sig("mrstft_cache_create", [ctypes.c_size_t], handle)
        sig("mrstft_cache_destroy", [handle], None)
        sig("mrstft_set_cache", [handle, handle], None)
        sig("mrstft_cache_stats", [handle, ctypes.POINTER(ctypes.c_size_t)], None)
        sig("adam_update",
            [ctypes.c_void_p] * 4 + [ctypes.c_size_t, ctypes.c_double,
             ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float,
             ctypes.c_float, ctypes.c_float], None)

    def has(self, name):
        return name in self.symbols

    def require(self, names, what):
        missing = [name for name in names if name not in self.symbols]
        if missing:
            raise CpugradUnavailable(
                f"cpugrad library {self.path} lacks the {what} symbol(s): "
                + ", ".join(missing))
        return [self.symbols[name] for name in names]

    def last_error(self):
        fn = self.symbols.get("pnam_last_error")
        if fn is None:
            return ""
        try:
            value = fn()
        except Exception:
            return ""
        if not value:
            return ""
        return value.decode(errors="replace") if isinstance(value, bytes) else str(value)

    def fail(self, what):
        detail = self.last_error()
        raise CpugradUnavailable(f"{what} failed" + (f": {detail}" if detail else ""))

    def check(self, status, what):
        if status:
            self.fail(what)

    def version(self):
        fn = self.symbols.get("pnam_cpugrad_version")
        if fn is not None:
            value = fn()
            if value:
                return value.decode(errors="replace") if isinstance(value, bytes) else str(value)
        return "unknown"

    def capabilities(self):
        fn = self.symbols.get("pnam_capabilities")
        return int(fn()) if fn is not None else None

    def has_gpu(self):
        fn = self.symbols.get("pnam_cpugrad_has_gpu")
        if fn is not None:
            return bool(fn())
        caps = self.capabilities()
        return bool(caps & CAP_GPU) if caps is not None else False

    def open_gpu(self, options):
        create = self.symbols["pnam_gpu_create_ex"]
        if sys.platform == "darwin":
            from . import vulkan_driver
            with self._driver_lock:
                request = vulkan_driver.requested()
                if request != self._driver_request:
                    def available():
                        handle = create(ctypes.byref(options))
                        if handle:
                            self.symbols["pnam_gpu_destroy"](handle)
                        return bool(handle)

                    self._driver_name = vulkan_driver.select(available) or ""
                    self._driver_request = request
                return create(ctypes.byref(options))
        return create(ctypes.byref(options))

    def driver_name(self, handle):
        fn = self.symbols.get("pnam_gpu_driver_name")
        value = fn(handle) if fn else None
        return value.decode(errors="replace") if value else self._driver_name


_lib = None
_lib_path = None


def _library(path=None):
    global _lib, _lib_path
    path = Path(path) if path is not None else library_path()
    if _lib is None or _lib_path != path:
        if not path.is_file():
            raise CpugradUnavailable(
                f"cpugrad library is not installed: {path} "
                "(set PARANAM_CPUGRAD_LIBRARY to its location)")
        try:
            raw = _cdll(path)
        except OSError as error:
            raise CpugradUnavailable(f"cpugrad library {path} cannot be loaded: {error}") from error
        _lib = _Library(raw, path)
        _lib_path = path
    return _lib


def reset_library_cache():
    """Forget the loaded DSO (tests, and PARANAM_CPUGRAD_LIBRARY changes)."""
    global _lib, _lib_path
    _lib = _lib_path = None


def gpu_available():
    """DSO present, GPU symbols exported, and built with gpugrad."""
    if not available():
        return False
    try:
        lib = _library()
    except CpugradUnavailable:
        return False
    return lib.has_gpu() and all(lib.has(name) for name in _GPU_REQUIRED)


def has_gpu():
    """pnam_cpugrad_has_gpu() of the installed DSO (False if absent)."""
    if not available():
        return False
    try:
        return _library().has_gpu()
    except CpugradUnavailable:
        return False


def device_name(device=None):
    """Probe the physical GPU without allocating a training graph."""
    if not gpu_available():
        return None
    lib = _library()
    options = _GpuOptions(struct_size=ctypes.sizeof(_GpuOptions), batch=1, frames=1,
                          device_index=-1 if device is None else int(device),
                          mrstft_floor_dbfs=-300., mrstft_spectral_convergence=1)
    try:
        handle = lib.open_gpu(options)
    except RuntimeError:
        return None
    if not handle:
        return None
    try:
        name = lib.symbols["pnam_gpu_device_name"](handle)
        return name.decode(errors="replace") if name else None
    finally:
        lib.symbols["pnam_gpu_destroy"](handle)


def require_native_training(lib=None, *, gpu=False):
    """Reject missing or obsolete training engines before scheduling work."""
    lib = _library(cpu_library_path()) if lib is None else lib
    if not (int(lib.capabilities() or 0) & CAP_CPU_GRAPH):
        raise CpugradUnavailable("PNAM-Engine with cpugrad CPU graph is required")
    lib.require(("pnam_training_batch_plan", "pnam_training_batch_plan_seeded_v1", "pnam_training_epoch_loop", "pnam_training_batch_loop",
                 "pnam_host_training_options", "pnam_host_training_views",
                 "pnam_host_cpu_create", "pnam_host_cpu_capture_ex", "pnam_host_cpu_options",
                 "pnam_host_parametric_batch_options"), "current native training ABI")
    if gpu:
        if not lib.has_gpu():
            raise CpugradUnavailable("PNAM-Engine was built without Vulkan GPU support")
        lib.require(("pnam_host_parametric_create", "pnam_host_parametric_create_split",
                     "pnam_host_parametric_capture_host", "pnam_host_parametric_capture_batch",
                     "pnam_host_parametric_activation_options"), "current GPU training ABI")
    return lib


def cpu_available():
    if not available():
        return False
    try:
        lib = _library()
    except CpugradUnavailable:
        return False
    return all(lib.has(name) for name in _CPU_REQUIRED)


def cpu_mrstft_available():
    if not available():
        return False
    try:
        lib = _library()
    except CpugradUnavailable:
        return False
    return all(lib.has(name) for name in _CPU_MRSTFT_REQUIRED)


def version():
    return _library().version()


def weight_count(channels):
    return 179 * channels * channels + 86 * channels + 1


def _shares(batch, devices):
    """Equal whole-window shares, at least one window per device."""
    if batch < devices:
        raise ValueError("More GPU devices than windows in the batch")
    return [batch // devices + (i < batch % devices) for i in range(devices)]


class _Engine:
    """One width on one GPU device for a fixed share of the batch.

    Owns a native handle or views the Full side of a packed handle.
    Forward bookkeeping stays independent for each model.
    """

    def __init__(self, lib, channels, frames, batch, scale, activation, device,
                 half=False, deterministic=False, floor_dbfs=-300.0,
                 residual=False, spectral_convergence=True, prefetch=False, ir_taps=0,
                 packed_scales=None):
        self.lib = lib
        self.channels, self.frames, self.batch = channels, frames, batch
        self.device_index = device
        self.half, self.deterministic = bool(half), bool(deterministic)
        self.arithmetic_mode = 0
        self.tuning_choice = (False, 0)
        self.residual_requested = bool(residual)
        self.spectral_convergence = bool(spectral_convergence)
        lib.require(_GPU_REQUIRED, "GPU engine")
        if not lib.has_gpu():
            raise CpugradUnavailable(
                f"cpugrad library {lib.path} is a CPU-only build "
                f"({lib.version()}); the GPU backend (gpugrad/Vulkan) is absent")
        options = _GpuOptions(
            struct_size=ctypes.sizeof(_GpuOptions), batch=batch, frames=frames,
            half=int(half), device_index=-1 if device is None else int(device),
            deterministic=int(deterministic), check_nonfinite=0,
            mrstft_floor_dbfs=float(floor_dbfs),
            mrstft_residual=int(bool(residual)),
            mrstft_spectral_convergence=int(bool(spectral_convergence)),
            transfer_queue=int(prefetch),
            disable_recording_reuse=int(os.environ.get("PARANAM_CPUGRAD_REUSE_COMMANDS") == "0"))
        self._owns_handle = True
        self._packed_handle = packed_scales is not None
        self.handle = lib.open_gpu(options)
        if not self.handle:
            lib.fail(f"cpugrad GPU engine creation (batch={batch}, frames={frames}, "
                     f"half={int(half)}, device={device})")
        try:
            if packed_scales is None:
                side = lib.symbols["pnam_gpu_add_side"](
                    self.handle, channels, float(scale), ACTIVATIONS[activation], ir_taps)
            else:
                side = lib.symbols["pnam_gpu_add_packed"](
                    self.handle, *map(float, packed_scales), ACTIVATIONS[activation])
            if side < 0:
                lib.fail(f"cpugrad GPU add_side (channels={channels}, "
                         f"activation={activation})")
            self.side = side
            self.count = weight_count(channels) + max(0, ir_taps - 1)
            native = int(lib.symbols["pnam_gpu_side_count"](self.handle, side))
            if native != self.count:
                raise CpugradUnavailable(
                    f"cpugrad GPU weight count {native} differs from the A2 layout {self.count}")
            if lib.has("pnam_gpu_side_channels"):
                native_channels = int(lib.symbols["pnam_gpu_side_channels"](
                    self.handle, side))
                if native_channels != channels:
                    raise CpugradUnavailable(
                        f"cpugrad GPU side channels {native_channels} != {channels}")
        except Exception:
            self.close()
            raise
        value = lib.symbols["pnam_gpu_device_name"](self.handle)
        self.device = (value.decode(errors="replace")
                       if isinstance(value, bytes) and value else
                       str(value) if value else "Vulkan GPU (cpugrad)")
        self.driver = lib.driver_name(self.handle)
        # Older DSOs forced FP32 in deterministic mode. Only report FP16
        # if the native capability confirms the new fixed-order path.
        self.fixed_order_parallel = bool((lib.capabilities() or 0) & CAP_GPU_FIXED_ORDER_PARALLEL)
        self.storage16 = bool(half) and (not deterministic or self.fixed_order_parallel)
        self.precision_flags = 4 if self.storage16 else 0
        self._last_weights = None   # (count,) shared or (batch, count)
        self._last_inputs = None
        self._last_per_window = False
        self.last_step_ms = 0.
        self.batch_upload_enabled = False

    def packed_view(self):
        from copy import copy
        full = copy(self)
        full._owns_handle = False
        full.side, full.channels, full.count = 1, 8, weight_count(8)
        if int(self.lib.symbols["pnam_gpu_side_count"](self.handle, 1)) != full.count:
            raise CpugradUnavailable("packed Full weight count mismatch")
        return full

    def enable_batch_uploads(self):
        status = self.lib.symbols["pnam_gpu_enable_prefetch"](self.handle, self.side)
        self.batch_upload_enabled = status == 1
        return self.batch_upload_enabled

    def prefetch_batch(self, x, y, slot):
        status = self.lib.symbols["pnam_gpu_prefetch"](self.handle, self.side, slot, x, y)
        if status < 0:
            print("WARNING: cpugrad transfer queue failed; this engine will use host uploads", flush=True)
            self.batch_upload_enabled = False
        return status == 1

    def select_prefetch(self, slot):
        self.lib.check(self.lib.symbols["pnam_gpu_select_prefetch"](
            self.handle, self.side, slot), "cpugrad GPU select upload slot")

    def release_prefetch(self, slot):
        self.lib.check(self.lib.symbols["pnam_gpu_release_prefetch"](
            self.handle, self.side, slot), "cpugrad GPU release upload slot")

    def close(self):
        if getattr(self, "handle", None):
            if getattr(self, "_owns_handle", True):
                self.lib.symbols["pnam_gpu_destroy"](self.handle)
            self.handle = None

    def arithmetic_modes(self):
        if not self.lib.has("pnam_gpu_arithmetic_modes"):
            return 1
        modes = self.lib.symbols["pnam_gpu_arithmetic_modes"](self.handle, self.side)
        if modes < 0:
            self.lib.fail("cpugrad GPU arithmetic capabilities")
        return modes

    def arithmetic(self, mode):
        self.lib.check(self.lib.symbols["pnam_gpu_arithmetic"](self.handle, self.side, mode),
                       "cpugrad GPU arithmetic")
        self.arithmetic_mode = int(mode)

    def ir_mode(self, enabled):
        self.lib.check(self.lib.symbols["pnam_gpu_ir_mode"](self.handle, self.side, int(enabled)),
                       "cpugrad GPU FIR mode")

    def step_options(self, *, level=False, reuse=True):
        self.lib.check(self.lib.symbols["pnam_gpu_step_options"](
            self.handle, self.side, int(level), int(reuse)), "cpugrad GPU step options")
        self.step_options_choice = dict(level=bool(level), reuse=bool(reuse))

    def tuning(self, uniform=False, max_sums=0):
        self.lib.require(("pnam_gpu_tuning",), "GPU tuning")
        if not 0 <= int(max_sums) <= 0xffffffff:
            raise ValueError("Invalid GPU weight-gradient limit")
        self.lib.check(self.lib.symbols["pnam_gpu_tuning"](
            self.handle, self.side, int(bool(uniform)), int(max_sums)), "cpugrad GPU tuning")
        self.tuning_choice = bool(uniform), int(max_sums)

    def data_budget_bytes(self):
        if not self.lib.has("pnam_gpu_data_budget"):
            return 0
        return int(self.lib.symbols["pnam_gpu_data_budget"](self.handle, self.side))

    def set_training_data(self, data, target_offsets=None):
        self.lib.require(("pnam_gpu_set_training_data",), "resident GPU training data")
        if data.dtype == np.float16:
            self.lib.require(("pnam_gpu_set_training_data_fp16",), "FP16 resident audio")
            half = np.ascontiguousarray(data, np.float16)
            rounded = half.astype(np.float32)
            offsets = None if target_offsets is None else np.ascontiguousarray(target_offsets, np.uint32)
            status = self.lib.symbols["pnam_gpu_set_training_data_fp16"](
                self.handle, self.side, rounded, half.ctypes.data, half.size,
                None if offsets is None else offsets.ctypes.data, 0 if offsets is None else offsets.size)
            if status < 0:
                self.lib.fail("cpugrad GPU FP16 resident audio upload")
            return status
        data = np.ascontiguousarray(data, np.float32)
        if target_offsets is not None:
            status = self.lib.symbols["pnam_gpu_set_training_data_cached"](
                self.handle, self.side, data, data.size, target_offsets, target_offsets.size)
            if status < 0:
                self.lib.fail("cpugrad GPU target spectra upload")
            return status
        status = self.lib.symbols["pnam_gpu_set_training_data"](
            self.handle, self.side, data, data.size)
        self.lib.check(status, "cpugrad GPU training-data upload")
        return 0

    def use_target_spectra(self, enabled):
        self.lib.check(self.lib.symbols["pnam_gpu_use_target_spectra"](
            self.handle, self.side, int(bool(enabled))), "cpugrad GPU target spectra selection")

    def gpu_adam_create(self, block_sizes, learning_rate_scales):
        self.lib.require(("pnam_gpu_adam_create", "pnam_gpu_adam_update",
                          "pnam_gpu_adam_set_state", "pnam_gpu_adam_get_state"),
                         "GPU Adam")
        sizes = np.ascontiguousarray(block_sizes, dtype=np.uintp)
        scales = np.ascontiguousarray(learning_rate_scales, np.float32)
        if sizes.ndim != 1 or not sizes.size or scales.shape != sizes.shape or np.any(sizes == 0):
            raise ValueError("Invalid cpugrad GPU Adam block layout")
        status = self.lib.symbols["pnam_gpu_adam_create"](
            self.handle, sizes.size, sizes, scales)
        self.lib.check(status, "cpugrad GPU Adam create")

    def gpu_adam_update(self, weights, gradients, learning_rate_scales, step,
                        learning_rate, gradient_scale, decay, *, defer=False, adamw=True):
        weights = np.ascontiguousarray(weights, np.float32)
        gradients = np.ascontiguousarray(gradients, np.float32)
        scales = np.ascontiguousarray(learning_rate_scales, np.float32)
        args = (self.handle, weights, gradients, scales, int(step), float(learning_rate),
                float(gradient_scale), float(decay))
        symbol = "pnam_gpu_adam_start" if defer else "pnam_gpu_adam_update"
        if self.lib.has(symbol + "_mode"):
            symbol += "_mode"
            args += (int(adamw),)
        elif not adamw and decay:
            raise CpugradUnavailable("This cpugrad library lacks coupled GPU Adam weight decay")
        if defer:
            status = self.lib.symbols[symbol](*args)
            self.lib.check(status, "cpugrad GPU Adam submit")
            return None
        updated = np.empty_like(weights)
        status = self.lib.symbols[symbol](*args, updated)
        self.lib.check(status, "cpugrad GPU Adam update")
        return updated

    def gpu_adam_finish(self, count):
        updated = np.empty(count, np.float32)
        status = self.lib.symbols["pnam_gpu_adam_finish"](self.handle, updated)
        self.lib.check(status, "cpugrad GPU Adam completion")
        return updated

    def gpu_adam_set_state(self, state):
        state = np.ascontiguousarray(state, np.float32)
        status = self.lib.symbols["pnam_gpu_adam_set_state"](self.handle, state)
        self.lib.check(status, "cpugrad GPU Adam state upload")

    def gpu_adam_get_state(self, count):
        state = np.empty(int(count), np.float32)
        status = self.lib.symbols["pnam_gpu_adam_get_state"](self.handle, state)
        self.lib.check(status, "cpugrad GPU Adam state download")
        return state

    def _select_conditioner(self):
        if getattr(self, '_packed_handle', False):
            self.lib.check(self.lib.symbols['pnam_gpu_select_conditioner'](self.handle, self.side),
                           'cpugrad packed conditioner selection')

    def gpu_hyper_create(self, count, widths, slope, anchor, targets):
        self._select_conditioner()
        self.lib.require(("pnam_gpu_hyper_create",), "GPU HyperA2 conditioner")
        widths = np.ascontiguousarray(widths, np.int32)
        anchor = np.ascontiguousarray(anchor, np.float32)
        packed = (_GpuHyperTarget * len(targets))(*[
            _GpuHyperTarget(int(mode), int(offset), int(size), int(out),
                            int(rank), int(rest))
            for mode, offset, size, out, rank, rest in targets])
        status = self.lib.symbols["pnam_gpu_hyper_create"](
            self.handle, int(count), widths, int(widths.size), float(slope),
            anchor, packed, len(targets))
        self.lib.check(status, "cpugrad GPU HyperA2 create")

    def gpu_film_create(self, count, widths, slope, gamma_index, gamma_slot,
                        beta_index, beta_slot):
        self._select_conditioner()
        self.lib.require(("pnam_gpu_film_create",), "GPU FiLM conditioner")
        widths = np.ascontiguousarray(widths, np.int32)
        gamma_index = np.ascontiguousarray(gamma_index, np.int32)
        gamma_slot = np.ascontiguousarray(gamma_slot, np.int32)
        beta_index = np.ascontiguousarray(beta_index, np.int32)
        beta_slot = np.ascontiguousarray(beta_slot, np.int32)
        status = self.lib.symbols["pnam_gpu_film_create"](
            self.handle, int(count), widths, int(widths.size), float(slope),
            gamma_index, gamma_slot, int(gamma_index.size),
            beta_index, beta_slot, int(beta_index.size))
        self.lib.check(status, "cpugrad GPU FiLM create")

    def gpu_conditioner_forward(self, base, conditioner_params, controls):
        self._select_conditioner()
        base = np.ascontiguousarray(base, np.float32)
        conditioner_params = np.ascontiguousarray(conditioner_params, np.float32)
        controls = np.ascontiguousarray(controls, np.float32)
        weights = np.empty_like(base)
        status = self.lib.symbols["pnam_gpu_conditioner_forward"](
            self.handle, base, conditioner_params, controls, weights)
        self.lib.check(status, "cpugrad GPU conditioner forward")
        return weights

    def gpu_conditioner_backward(self, gradient_weights, count, param_count):
        self._select_conditioner()
        gradient_weights = np.ascontiguousarray(gradient_weights, np.float32)
        gradient_base = np.empty(int(count), np.float32)
        gradient_params = np.empty(int(param_count), np.float32)
        status = self.lib.symbols["pnam_gpu_conditioner_backward"](
            self.handle, gradient_weights, gradient_base, gradient_params)
        self.lib.check(status, "cpugrad GPU conditioner backward")
        return gradient_base, gradient_params

    def profile(self, enabled):
        self.lib.require(("pnam_gpu_profile", "pnam_gpu_weight_grad_us"), "GPU profiling")
        self.lib.check(self.lib.symbols["pnam_gpu_profile"](
            self.handle, self.side, int(bool(enabled))), "cpugrad GPU profiling")

    def weight_grad_us(self):
        return float(self.lib.symbols["pnam_gpu_weight_grad_us"](self.handle, self.side))

    def kernel_times(self):
        if not all(self.lib.has(n) for n in ("pnam_gpu_kernel_time", "pnam_gpu_clear_kernel_times")):
            return {}
        result = {}
        us, count = ctypes.c_double(), ctypes.c_size_t()
        for i in range(4096):
            name = self.lib.symbols["pnam_gpu_kernel_time"](
                self.handle, self.side, i, ctypes.byref(us), ctypes.byref(count))
            if not name:
                break
            result[name.decode(errors="replace")] = (us.value / 1000., count.value)
        self.lib.check(self.lib.symbols["pnam_gpu_clear_kernel_times"](
            self.handle, self.side), "cpugrad GPU clear timings")
        return result

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def predict(self, weights, inputs=None, starts=None):
        output = np.empty((self.batch, self.frames), np.float32)
        weights = np.ascontiguousarray(weights, np.float32)
        if starts is not None:
            starts = np.ascontiguousarray(starts, np.uint32)
        if inputs is not None:
            inputs = np.ascontiguousarray(inputs, np.float32)
        self.lib.check(self.lib.symbols["pnam_gpu_predict"](
            self.handle, self.side, weights,
            None if inputs is None else inputs.ctypes.data,
            None if starts is None else starts.ctypes.data, output), "cpugrad GPU evaluation prediction")
        return output

    def forward(self, weights, inputs, per_window=False, targets=None):
        """Predictions (batch, frames); weights shared (count,) or per-window."""
        weights = np.ascontiguousarray(weights, np.float32)
        inputs = np.ascontiguousarray(inputs, np.float32)
        output = np.empty((self.batch, self.frames), np.float32)
        errors = None
        if targets is not None:
            targets = np.ascontiguousarray(targets, np.float32)
            errors = np.empty((self.batch, 2), np.float64)
        name = "pnam_gpu_forward_per_window" if per_window else "pnam_gpu_forward"
        status = self.lib.symbols[name](
            self.handle, self.side, weights, inputs,
            targets.ctypes.data if targets is not None else None,
            output, errors.ctypes.data if errors is not None else None)
        self.lib.check(status, f"cpugrad GPU forward ({name})")
        self._last_weights, self._last_inputs = weights, inputs
        self._last_per_window = bool(per_window)
        return output, errors

    def backward(self, error, summed=False):
        """Gradient for the last forward: (count,) summed or (batch, count)."""
        error = np.ascontiguousarray(error, np.float32)
        if self._last_weights is None:
            raise CpugradUnavailable("cpugrad GPU backward without a forward")
        if summed and not self._last_per_window:
            result = np.empty(self.count, np.float32)
            status = self.lib.symbols["pnam_gpu_backward"](
                self.handle, self.side, error, result)
            self.lib.check(status, "cpugrad GPU backward")
            return result
        if not self._last_per_window:
            # Per-window gradients after a shared forward: broadcast the
            # weights and re-forward per window (the native backward
            # re-runs its forward anyway), then backward per window.
            weights = np.repeat(self._last_weights[None, :], self.batch, axis=0)
            self.forward(weights, self._last_inputs, per_window=True)
        result = np.empty((self.batch, self.count), np.float32)
        status = self.lib.symbols["pnam_gpu_backward_per_window"](
            self.handle, self.side, error, result)
        self.lib.check(status, "cpugrad GPU backward (per-window)")
        return result.sum(axis=0) if summed else result

    def step(self, weights, inputs, targets, coefficients):
        """Fused shared-weight step with homogeneous coefficients."""
        if np.any(coefficients[:, 3] != 0) and not _gpu_spectral_fft(self.lib, self.residual_requested):
            raise CpugradUnavailable("This cpugrad library lacks the selected GPU spectral loss")
        result = np.empty(self.count, np.float32)
        started = time.perf_counter()
        status = self.lib.symbols["pnam_gpu_step"](
            self.handle, self.side,
            np.ascontiguousarray(weights, np.float32),
            np.ascontiguousarray(inputs, np.float32),
            np.ascontiguousarray(targets, np.float32),
            np.ascontiguousarray(coefficients, np.float32), result, None)
        self.lib.check(status, "cpugrad GPU step")
        self.last_step_ms = (time.perf_counter() - started) * 1000.
        self._last_weights = None
        return result

    def step_resident(self, weights, offsets, coefficients):
        self.lib.require(("pnam_gpu_step_resident",), "resident GPU training step")
        offsets = np.ascontiguousarray(offsets, np.uint32)
        coefficients = np.ascontiguousarray(coefficients, np.float32)
        if offsets.shape != (self.batch, 2) or coefficients.shape != (self.batch, 8):
            raise ValueError("Invalid cpugrad resident step shape")
        result = np.empty(self.count, np.float32)
        started = time.perf_counter()
        status = self.lib.symbols["pnam_gpu_step_resident"](
            self.handle, self.side, np.ascontiguousarray(weights, np.float32),
            offsets, coefficients, result)
        self.lib.check(status, "cpugrad GPU resident step")
        self.last_step_ms = (time.perf_counter() - started) * 1000.
        self._last_weights = None
        return result

    def step_ms(self):
        return 0.0  # engine.h exposes no timing query

    def spectral_begin(self, weights, inputs, targets, coefficients, total):
        norms = np.empty(6, np.float32)
        started = time.perf_counter()
        status = self.lib.symbols["pnam_gpu_step_begin"](
            self.handle, self.side, np.ascontiguousarray(weights, np.float32),
            np.ascontiguousarray(inputs, np.float32),
            np.ascontiguousarray(targets, np.float32),
            np.ascontiguousarray(coefficients, np.float32), total, norms)
        self.lib.check(status, "cpugrad GPU spectral begin")
        self.last_step_ms = (time.perf_counter() - started) * 1000.
        return norms

    def spectral_begin_resident(self, weights, offsets, coefficients, total):
        self.lib.require(("pnam_gpu_step_begin_resident",), "resident split MRSTFT")
        offsets = np.ascontiguousarray(offsets, np.uint32)
        coefficients = np.ascontiguousarray(coefficients, np.float32)
        if offsets.shape != (self.batch, 2) or coefficients.shape != (self.batch, 8):
            raise ValueError("Invalid cpugrad resident spectral-begin shape")
        norms = np.empty(6, np.float32)
        started = time.perf_counter()
        status = self.lib.symbols["pnam_gpu_step_begin_resident"](
            self.handle, self.side, np.ascontiguousarray(weights, np.float32),
            offsets, coefficients, total, norms)
        self.lib.check(status, "cpugrad GPU resident spectral begin")
        self.last_step_ms = (time.perf_counter() - started) * 1000.
        return norms

    def spectral_finish(self, norms):
        result = np.empty(self.count, np.float32)
        started = time.perf_counter()
        status = self.lib.symbols["pnam_gpu_step_finish"](
            self.handle, self.side, np.ascontiguousarray(norms, np.float32), result, None)
        self.lib.check(status, "cpugrad GPU spectral finish")
        self.last_step_ms += (time.perf_counter() - started) * 1000.
        self._last_weights = None
        return result



def _host_parameter_buffer(arrays, storage):
    sizes = [a.size for a in arrays]
    if (storage is not None and storage.dtype == np.float32 and storage.flags.c_contiguous
            and storage.size == sum(sizes)):
        offsets = np.cumsum([0,*[a.nbytes for a in arrays[:-1]]])
        if all(a.dtype == np.float32 and a.flags.c_contiguous and
               a.ctypes.data == storage.ctypes.data+offset for a,offset in zip(arrays,offsets)):
            return storage.reshape(-1), True
    return np.empty(sum(sizes),np.float32), False


class NativeHostFilm:
    """FiLM conditioner implemented in PNAM-Engine, with native-owned model views."""
    def __init__(self, branch, library=None, storage=None):
        self.lib = lib = library if library is not None else _library()
        lib.require(("pnam_film_create", "pnam_film_forward", "pnam_film_backward",
                     "pnam_film_destroy"), "native host FiLM")
        self.arrays = [branch.base,*branch.net.params]
        self.params, self.shared = _host_parameter_buffer(self.arrays, storage)
        self.grad = np.empty_like(self.params)
        limits = np.cumsum([0,*[a.size for a in self.arrays]])
        self.param_views = [self.params[a:b].reshape(v.shape) for a,b,v in zip(limits[:-1],limits[1:],self.arrays)]
        self.grad_views = [self.grad[a:b].reshape(v.shape) for a,b,v in zip(limits[:-1],limits[1:],self.arrays)]
        self.small = np.empty(len(branch.lite),np.float32)
        self.full = np.empty_like(branch.base)
        widths = branch.net.widths
        gi = np.ascontiguousarray(np.concatenate([ix for ix,_ in branch.gamma]),np.int32)
        gs = np.ascontiguousarray(np.concatenate([slot for _,slot in branch.gamma]),np.int32)
        bi = np.ascontiguousarray(np.concatenate([ix for ix,_ in branch.beta]),np.int32)
        bs = np.ascontiguousarray(np.concatenate([slot for _,slot in branch.beta]),np.int32)
        lite = np.ascontiguousarray(branch.lite,np.int32)
        self.handle = lib.symbols["pnam_film_create"](branch.base.size,lite.size,lite,
            widths,len(widths),branch.net.slope,gi,gs,gi.size,bi,bs,bi.size)
        if not self.handle:
            lib.fail("native host FiLM creation")

    def forward(self, controls):
        if not self.shared:
            for dest,src in zip(self.param_views,self.arrays):
                np.copyto(dest,src)
        self.lib.check(self.lib.symbols["pnam_film_forward"](
            self.handle,self.params,np.ascontiguousarray(controls,np.float32),self.small,self.full),
            "native host FiLM forward")
        return self.small.copy(),self.full.copy()

    def backward(self, small, full):
        self.lib.check(self.lib.symbols["pnam_film_backward"](
            self.handle,np.ascontiguousarray(small,np.float32),np.ascontiguousarray(full,np.float32),self.grad),
            "native host FiLM backward")
        return self.grad_views

    def close(self):
        if getattr(self,"handle",None):
            self.lib.symbols["pnam_film_destroy"](self.handle)
            self.handle = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def grouped_host_adam(params, gradients, moments, step, rates, decay, clip, adamw, validate):
    try:
        lib = _library()
    except (RuntimeError,OSError):
        return False
    if not lib.has("pnam_adam_grouped"):
        return False
    ptrs = lambda arrays: np.asarray([a.ctypes.data for a in arrays],np.uintp)
    wide = np.result_type(gradients[0],np.float64(.5)) == np.float64
    status = lib.symbols["pnam_adam_grouped"](
        ptrs(params),ptrs(gradients),ptrs([m for m,v in moments]),ptrs([v for m,v in moments]),
        np.asarray([a.size for a in params],np.uintp),np.asarray(rates,np.float64),len(params),step,
        decay,clip or 0.,int(clip is not None),int(wide),int(adamw),int(validate))
    lib.check(status,"native grouped Adam")
    return True


class NativeHostHyper:
    """Native FP32 HyperA2 path; source arrays stay checkpoint-compatible."""
    def __init__(self, branch, library=None, storage=None):
        self.lib = lib = library if library is not None else _library()
        symbols = ("pnam_hyper_create", "pnam_hyper_enable_eigen", "pnam_hyper_destroy",
                   "pnam_hyper_forward", "pnam_hyper_backward")
        lib.require(symbols, "native host HyperA2")
        self.arrays = [branch.base, *branch.net.params]
        self.sizes = [a.size for a in self.arrays]
        self.params, self.shared = _host_parameter_buffer(self.arrays, storage)
        self.gradient = np.empty_like(self.params)
        self.weights = np.empty_like(branch.base)
        limits = np.cumsum([0, *self.sizes])
        self.param_views = [self.params[a:b].reshape(v.shape) for a,b,v in
                            zip(limits[:-1], limits[1:], self.arrays)]
        self.grad_views = [self.gradient[a:b].reshape(v.shape) for a,b,v in
                           zip(limits[:-1], limits[1:], self.arrays)]
        widths = branch.net.widths
        targets = (_GpuHyperTarget * len(branch.targets))(*[
            _GpuHyperTarget(int(t["mode"] != "full"), t["export_offset"], t["numel"],
                            t.get("out_features", 0), t.get("rank", 0), t.get("rest_features", 0))
            for t in branch.targets])
        self.handle = lib.symbols["pnam_hyper_create"](
            branch.base.size, widths, len(widths), float(branch.net.slope),
            np.ascontiguousarray(branch.net.anchor, np.float32), targets, len(targets))
        if not self.handle:
            lib.fail("native host HyperA2 creation")
        try:
            lib.check(lib.symbols["pnam_hyper_enable_eigen"](self.handle), "native host HyperA2 Eigen")
        except Exception:
            self.close()
            raise

    def forward(self, controls):
        if not self.shared:
            for dest, src in zip(self.param_views, self.arrays):
                np.copyto(dest, src)
        self.lib.check(self.lib.symbols["pnam_hyper_forward"](
            self.handle, self.params, np.ascontiguousarray(controls, np.float32), self.weights),
            "native host HyperA2 forward")
        # Validation queues weights for multiple captures before dispatching.
        # Do not let the next conditioner forward overwrite a queued result.
        return self.weights.copy()

    def backward(self, gradient):
        self.lib.check(self.lib.symbols["pnam_hyper_backward"](
            self.handle, np.ascontiguousarray(gradient, np.float32), self.gradient),
            "native host HyperA2 backward")
        return self.grad_views

    def close(self):
        if getattr(self, "handle", None):
            self.lib.symbols["pnam_hyper_destroy"](self.handle)
            self.handle = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def host_eigen_adam(params, gradients, moments, step, rates, decay, clip):
    try:
        lib = _library()
    except (RuntimeError, OSError):
        return False
    if not lib.has("pnam_adam_eigen"):
        return False
    pointers = lambda arrays: np.asarray([a.ctypes.data for a in arrays], np.uintp)
    code = lib.symbols["pnam_adam_eigen"](
        pointers(params), pointers(gradients), pointers([m for m,v in moments]),
        pointers([v for m,v in moments]), np.asarray([a.size for a in params], np.uintp),
        np.asarray(rates, np.float64), len(params), step, decay, clip or 0.)
    return code == 0


class GpugradSpectral:
    """Batch MRSTFT gradient for one side; whole-batch norms.

    engine.h has no standalone GPU spectral-gradient entry point and
    gpugrad's fused GPU MR-STFT is always the residual formulation, so
    the spectral gradient runs on the ``mrstft_*`` states of the same
    DSO: direct FFT when the residual checkbox is off, residual FFT
    only when it is explicitly on.  A residual request the DSO cannot
    honour is refused, never silently dropped; residual is never
    enabled when it was not requested.
    """

    def __init__(self, lib, samples, batch, device=None, floor_dbfs=-300.0,
                 residual=False, deterministic=False, spectral_convergence=True, cache=None):
        self.lib = lib
        self.samples, self.batch = samples, batch
        self.floor_dbfs = floor_dbfs
        self.residual_requested = bool(residual)
        self.spectral_convergence = bool(spectral_convergence)
        lib.require(_CPU_MRSTFT_REQUIRED, "MRSTFT")
        self.states = [CpugradSpectralState(samples, False, floor_dbfs,
                                            cache=cache, residual=residual, library=lib)
                       for _ in range(batch)]
        self.residual_enabled = all(state.residual for state in self.states)
        if residual and not self.residual_enabled:
            self.close()
            raise CpugradUnavailable(
                "MRSTFT residual FFT was requested but the cpugrad backend "
                "did not enable it; refusing to train with the direct FFT instead")
        if not residual and self.residual_enabled:
            self.close()
            raise CpugradUnavailable(
                "cpugrad backend enabled MRSTFT residual FFT although it is "
                "off in the advanced settings; refusing to override the checkbox")

    def close(self):
        self.states = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def gradient(self, pred, target, map=map):
        pred = np.ascontiguousarray(pred, np.float32)
        target = np.ascontiguousarray(target, np.float32)
        if pred.shape != (self.batch, self.samples) or target.shape != pred.shape:
            raise ValueError("cpugrad MRSTFT batch shape mismatch")
        from .fast_cpu_loss import spectral_gradient
        return spectral_gradient(pred, target, map, self.states,
                                 floor_dbfs=self.floor_dbfs,
                                 spectral_convergence=self.spectral_convergence)

    def gpu_ms(self):
        return 0.0


def _native_session_options(session, model, active, views, *, legacy_clock=False,
                            strict_finite=False, profiling=False, clip_zero=False):
    cpu = bool(getattr(session,"cpu",False))
    lib = session.lib
    handles = (None,session.handle) if cpu else (session.handle,None)
    scalar_arithmetic=os.environ.get("PARANAM_CPUGRAD_HOST_EIGEN")=="0"
    required = legacy_clock or strict_finite or profiling or clip_zero or scalar_arithmetic or views is not None or (cpu and len(active)!=2)
    if not lib.has("pnam_host_training_options"):
        if required:
            raise CpugradUnavailable("native training policy ABI unavailable")
        return
    lib.check(lib.symbols["pnam_host_training_options"](*handles,int(legacy_clock),
        int(strict_finite),int(profiling),sum(1<<int(side) for side in active),int(clip_zero),int(scalar_arithmetic)),
        "native training policy")
    if views is not None:
        lib.require(("pnam_host_training_views",),"native optimizer views")
        # GPU independent branches bind only the active groups; CPU binds both.
        index_map = {}
        global_index = bound_index = 0
        for group, params in enumerate(model.groups):
            for param in params:
                if cpu or model.film or group in active:
                    index_map[global_index] = bound_index
                    bound_index += 1
                global_index += 1
        ranges=[]
        for i, span in views:
            if i not in index_map:
                continue
            start,stop,stride=span.indices(model.params[i].size)
            if stride!=1:
                raise ValueError("Noncontiguous native optimizer view")
            if stop>start:
                ranges.append((index_map[i],start,stop-start))
        if not ranges:
            raise ValueError("Empty native optimizer view")
        indices,starts,lengths = (np.ascontiguousarray(v,np.uintp) for v in zip(*ranges))
        lib.check(lib.symbols["pnam_host_training_views"](*handles,indices,starts,lengths,len(ranges)),
                  "native optimizer views")


def _native_phase_totals(session, kind, reset=True):
    name="pnam_host_"+kind+"_times"
    if not session.lib.has(name):
        return {}
    totals=np.zeros(6,np.float64)
    session.lib.check(session.lib.symbols[name](session.handle,totals,int(reset)), "native training timings")
    names=("batch preparation","conditioner forward","acoustic "+("CPU" if kind=="cpu" else "GPU")+" step",
           "conditioner backward","adam")
    return {name:float(value/1000.) for name,value in zip(names,totals[1:])} if totals[0] else {}


class NativeHostParametric:
    """Native host/GPU session; borrowed parameters remain checkpoint-compatible."""

    def __init__(self, pair, model, moments, train, cache, learning, energies,
                 scales, spectral_scales, reduction, spectral, synthetic_indices,
                 *, resident_optimizer=False, device_conditioner=False, device_adam=False, async_adam=False,
                 host_prefetch=False, device_prefetch=False, activation_reuse=False, ir_workers=1, gpu_spectral=True,
                 optimizer_views=None, legacy_clock=False, strict_finite=False, profiling=False, clip_zero=False):
        from .fast_cpu_loss import waveform_coefficients
        self.resident_optimizer = resident_optimizer
        self.device_conditioner = device_conditioner
        self.device_adam = device_adam
        self.strict_native_schedule = resident_optimizer or device_conditioner or device_adam or host_prefetch
        self.activation_reuse = activation_reuse and not pair.ir_taps
        self.streamed_mse = set()
        self.handle = None
        self.pair, self.model, self.moments = pair, model, moments
        self.lib = lib = pair.lib
        self.variable_batches = lib.has("pnam_host_parametric_capture_batch")
        self.eligible = set()
        self.positions = np.empty(pair.batch, np.uint32)
        active = tuple(pair.active_sides)
        engine = pair.engines[active[0]]

        host_loss = bool(spectral and not gpu_spectral)
        split = bool(host_loss or pair.ir_taps or pair.devices or (engine.deterministic and not getattr(engine, "fixed_order_parallel", False)) or (len(active)==2 and not pair.shared_packed))
        ir_tail = max(0, int(pair.ir_taps)-1)
        host_ir, fft_ir = host_loss, False
        selected = {side: pair.parts[side] for side in active}
        if ir_tail:
            if not model.static:
                raise CpugradUnavailable("native Trainable IR requires static acoustic weights")
            # Preserve the explicit GPU FIR choice. Host/FFT FIR uses the
            # raw A2 graph, with both loss and adjoints inside the C++ step.
            fused = ({side: pair._fused_ir_parts(side) for side in active}
                     if not spectral or gpu_spectral else {})
            host_ir = not fused or any(parts is None for parts in fused.values())
            if not host_ir:
                selected = fused
            else:
                from .trainable_ir import ir_method
                method = ir_method(pair.frames, pair.ir_taps)
                if method == "legacy":
                    from scipy.signal import choose_conv_method
                    method = choose_conv_method(np.zeros(pair.frames+ir_tail,np.float32),
                        np.ones(pair.ir_taps,np.float32),mode="valid") if pair.ir_taps>=256 else "direct"
                fft_ir = method == "fft"
        if split:
            lib.require(("pnam_host_parametric_create_split",),"native separate GPU contexts")
        lib.require(tuple("pnam_host_parametric_" + n for n in
                          ("create", "bind", "capture", "step", "times", "destroy")),
                    "native host parametric step")
        hyper = [None, None]
        static_handles = [None,None]
        film = None
        try:
            if model.static:
                for side in active:
                    static_handles[side] = lib.symbols["pnam_hyper_create"](
                        model.bases[side].size,np.empty(0,np.int32),0,0.,np.empty(0,np.float32),None,0)
                    if not static_handles[side]:
                        lib.fail("native static training branch")
            elif model.film:
                lib.require(("pnam_film_create", "pnam_film_destroy"), "native FiLM")
                branch = model.branches[0]
                widths = pair._conditioner_shape(branch)
                gi = np.ascontiguousarray(np.concatenate([ix for ix, _ in branch.gamma]), np.int32)
                gs = np.ascontiguousarray(np.concatenate([slot for _, slot in branch.gamma]), np.int32)
                bi = np.ascontiguousarray(np.concatenate([ix for ix, _ in branch.beta]), np.int32)
                bs = np.ascontiguousarray(np.concatenate([slot for _, slot in branch.beta]), np.int32)
                lite = np.ascontiguousarray(branch.lite, np.int32)
                film = lib.symbols["pnam_film_create"](branch.base.size, lite.size, lite,
                    widths, len(widths), branch.net.slope, gi, gs, gi.size, bi, bs, bi.size)
                if not film:
                    lib.fail("native host FiLM creation")
            else:
                for side in active:
                    hyper[side] = NativeHostHyper(model.branches[side], library=lib)

            handles=[static_handles[i] if model.static else h.handle if h else None for i,h in enumerate(hyper)]
            mask=sum(1 << side for side in active)
            if split:
                parts=[(side,part) for side in active for part in selected[side]]
                self.handle=lib.symbols["pnam_host_parametric_create_split"](
                    np.asarray([part.handle for _,part in parts],np.uintp),np.asarray([side for side,_ in parts],np.int32),
                    len(parts),pair.batch,*handles,film,mask,
                    int(np.result_type(np.empty(1,np.float32),np.float64(.5))==np.float64),
                    ir_tail,int(host_ir),int(fft_ir),float(getattr(pair,"floor_dbfs",-300.)),
                    int(getattr(pair,"residual_requested",False)),int(getattr(pair,"spectral_convergence",True)),int(ir_workers))
            else:
                self.handle=lib.symbols["pnam_host_parametric_create"](engine.handle,*handles,film,mask)
            if not self.handle:
                lib.fail("native host parametric creation")
            offset = 0
            for group, params in enumerate(model.groups):
                state = moments[offset:offset+len(params)]
                offset += len(params)
                if not model.film and group not in active:
                    continue
                m, v = zip(*state)
                if any(a.dtype != np.float32 or not a.flags.c_contiguous or not a.flags.writeable
                       for a in (*params, *m, *v)) or any(
                           p.shape != a.shape or p.shape != b.shape for p, a, b in zip(params, m, v)):
                    raise ValueError("native optimizer arrays must be writable contiguous FP32")
                ptrs = lambda arrays: np.asarray([a.ctypes.data for a in arrays], np.uintp)
                lib.check(lib.symbols["pnam_host_parametric_bind"](self.handle, group,
                    ptrs(params), ptrs(m), ptrs(v), np.asarray([a.size for a in params], np.uintp), len(params)),
                    "native host parametric binding")
                storage = getattr(model, "group_storage", ())
                if group < len(storage) and lib.has("pnam_host_parametric_contiguous"):
                    block = storage[group]
                    # Deep-copied/custom models may not preserve the view graph.
                    # Only opt in when the original parameter views really alias.
                    offsets = np.cumsum([0, *[a.nbytes for a in params[:-1]]])
                    if (block.dtype == np.float32 and block.flags.c_contiguous
                            and block.size == sum(a.size for a in params)
                            and all(a.ctypes.data == block.ctypes.data + off
                                    for a, off in zip(params, offsets))):
                        lib.check(lib.symbols["pnam_host_parametric_contiguous"](
                            self.handle, group, block, block.size),
                            "native contiguous parametric binding")
            self.native_activation_reuse = bool(self.activation_reuse and lib.has("pnam_host_parametric_activation_options")
                and (not pair.devices or lib.has("pnam_host_training_options")))
            if self.variable_batches:
                lib.check(lib.symbols["pnam_host_parametric_batch_options"](self.handle,float(pair.floor_dbfs),
                    int(pair.residual_requested),int(pair.spectral_convergence),int(ir_workers)),"native batch options")
            if self.native_activation_reuse:
                lib.check(lib.symbols["pnam_host_parametric_activation_options"](self.handle,1),"native activation reuse")
            if host_prefetch:
                lib.require(("pnam_host_parametric_prefetch_options",),"native host prefetch")
                lib.check(lib.symbols["pnam_host_parametric_prefetch_options"](self.handle,1,int(device_prefetch and not host_ir)),
                          "native prefetch settings")
            if resident_optimizer or device_conditioner or device_adam:
                lib.require(("pnam_host_parametric_options",), "native GPU optimization session")

                if resident_optimizer and len(active)!=2:
                    raise CpugradUnavailable("native resident optimizer requires both widths")
                lib.check(lib.symbols["pnam_host_parametric_options"](self.handle,int(resident_optimizer),
                    int(device_conditioner),int(device_adam),int(async_adam)), "native GPU training options")
            _native_session_options(self,model,active,optimizer_views,legacy_clock=legacy_clock,
                                    strict_finite=strict_finite,profiling=profiling,clip_zero=clip_zero)
            self.streamed_buffers = []
            self.resident_count = 0
            dummy = np.broadcast_to(np.float32(0), (pair.batch, pair.frames))
            for i, (x, y, controls) in enumerate(train):
                synthetic = i in synthetic_indices
                resident = (not host_ir and not ir_tail and not synthetic and cache is not None and cache[0][i] >= 0 and cache[1][i] >= 0)
                if not resident and not lib.has("pnam_host_parametric_capture_host"):
                    continue
                maximum = min(len(x), len(y)) - model.context - pair.frames
                if maximum < 0 or maximum >= np.iinfo(np.uint32).max:
                    continue
                wave = learning.get("waveform_loss","mse")
                dynamic = 0 if synthetic else {"segment_esr":1,"dual_file_esr_level":3}.get(wave,0)
                if dynamic and not self.variable_batches:
                    continue
                floor = float(learning.get("segment_esr_min_rms_dbfs",-60.) if dynamic==1 else
                              learning.get("rms_level_min_rms_dbfs",-60.))
                options = {**learning,"waveform_loss":"dual_file_esr"} if dynamic==3 else learning
                co = waveform_coefficients(dummy, options, energies[i], synthetic, scales[i])
                co[:, 3], co[:, 6] = (0. if synthetic else spectral * spectral_scales[i]), reduction
                controls = (np.empty(0,np.float32) if model.static else
                            np.ascontiguousarray(controls, np.float32).reshape(-1))
                if self.variable_batches or not resident:
                    if cache is not None and not synthetic and (resident or spectral):
                        dtype = resident_audio_dtype(pair)
                        x = rounded_audio(x,dtype)
                        y = rounded_audio(y,dtype)
                    x = np.ascontiguousarray(x,np.float32)
                    y = np.ascontiguousarray(y[model.context:],np.float32)
                    self.streamed_buffers.append((x,y))
                if resident:
                    rc = lib.symbols["pnam_host_parametric_capture"](self.handle, i,
                        int(cache[0][i]), int(cache[1][i]), maximum, controls, controls.size,
                        np.ascontiguousarray(co[0]))
                    self.resident_count += 1
                else:
                    rc = lib.symbols["pnam_host_parametric_capture_host"](self.handle,i,x,y,maximum,
                        controls,controls.size,np.ascontiguousarray(co[0]))
                lib.check(rc,"native host GPU capture")
                if self.variable_batches:
                    lib.check(lib.symbols["pnam_host_parametric_capture_batch"](self.handle,i,x,y,
                        dynamic,floor,float(learning.get("rms_level_weight",0.))),"native variable batch capture")
                self.eligible.add(i)
                if not resident and (learning.get("waveform_loss")=="mse" or synthetic) and not co[0,3]:
                    self.streamed_mse.add(i)
            if not self.eligible:
                raise CpugradUnavailable("no compatible native GPU captures")
        except Exception:
            self.close()
            raise
        finally:
            for h in hyper:
                if h is not None:
                    h.close()
            for h in static_handles:
                if h:
                    lib.symbols["pnam_hyper_destroy"](h)
            if film:
                lib.symbols["pnam_film_destroy"](film)

    @classmethod
    def try_create(cls, *args, **kwargs):
        try:
            return cls(*args, **kwargs)
        except (RuntimeError, ValueError, MemoryError, AttributeError) as error:
            print(f"Native host parametric step unavailable: {error}", flush=True)
            return None

    def can_step(self, windows):
        if not (0 < len(windows) <= self.pair.batch and
                (self.variable_batches or len(windows)==self.pair.batch) and windows[0][0] in self.eligible
                and all(i == windows[0][0] for i, _ in windows)):
            return False
        # The existing joined-window GPU MSE route has its own geometry;
        # avoid overriding it when that option is enabled and there is a pair.
        if self.activation_reuse and not self.native_activation_reuse and windows[0][0] in self.streamed_mse:
            positions={pos for _,pos in windows}
            if any(pos+self.pair.frames in positions for pos in positions):
                return False
        return True

    def prepare_schedule(self, batches):
        """Pack the exact epoch schedule once, retaining unsupported batches."""
        schedule = [None] * len(batches)
        for i, windows in enumerate(batches):
            if self.can_step(windows):
                positions = np.full(self.pair.batch,np.iinfo(np.uint32).max,np.uint32)
                positions[:len(windows)] = [pos for _,pos in windows]
                schedule[i] = (windows[0][0], positions)
        return schedule

    def step(self, windows, step, audio_rate, hyper_rate, decay, clip, adamw):
        for j, (_, pos) in enumerate(windows):
            self.positions[j] = pos
        return self.step_positions(windows[0][0], self.positions[:len(windows)], step,
                                   audio_rate, hyper_rate, decay, clip, adamw)

    def resident_active(self):
        if self.lib.has("pnam_host_parametric_resident_active"):
            return bool(self.lib.symbols["pnam_host_parametric_resident_active"](self.handle))
        return self.resident_optimizer

    def can_run_schedule(self):
        return self.lib.has("pnam_host_parametric_run_schedule")

    def run_schedule(self, schedule, first_step, rates, decay, clip, adamw, seconds=.10):
        captures = np.asarray([c for c, _ in schedule], dtype=np.uintp)
        positions = np.ascontiguousarray([p for _, p in schedule], dtype=np.uint32)
        rates = np.ascontiguousarray(rates, dtype=np.float64)
        if positions.shape != (len(schedule), self.pair.batch) or rates.shape != (len(schedule), 2):
            raise ValueError("Invalid native training schedule shape")
        completed, skipped = ctypes.c_size_t(), ctypes.c_size_t()
        for side in self.pair.active_sides:
            self.pair.engines[side]._last_weights = None
        status = self.lib.symbols["pnam_host_parametric_run_schedule"](
            self.handle, captures, positions, rates, len(schedule), first_step,
            seconds, decay, clip or 0., int(adamw), ctypes.byref(completed), ctypes.byref(skipped))
        self.lib.check(status, "native scheduled parametric training")
        if not (0 < completed.value <= len(schedule) and skipped.value <= completed.value):
            raise RuntimeError("Invalid native scheduled training counts")
        return completed.value, skipped.value

    def step_positions(self, capture, positions, step, audio_rate, hyper_rate, decay, clip, adamw):
        for side in self.pair.active_sides:
            self.pair.engines[side]._last_weights = None
        status = self.lib.symbols["pnam_host_parametric_step"](self.handle, capture,
            positions, len(positions), step, audio_rate, hyper_rate, decay, clip or 0., int(adamw))
        if status == -2:
            return False
        self.lib.check(status, "native host parametric step")
        return True

    def can_sample(self, captures):
        return (self.lib.has("pnam_host_parametric_sampled")
                and self.eligible.issuperset(range(captures)))

    def sampled(self, first_step, captures, windows, stride, seconds,
                audio_rate, hyper_rate, decay, clip, adamw):
        completed = ctypes.c_size_t()
        for side in self.pair.active_sides:
            self.pair.engines[side]._last_weights = None
        status = self.lib.symbols["pnam_host_parametric_sampled"](
            self.handle, first_step, captures, windows, stride, seconds,
            audio_rate, hyper_rate, decay, clip or 0., int(adamw), ctypes.byref(completed))
        self.lib.check(status, "native sampled parametric round")
        return completed.value

    def phase_totals(self):
        return _native_phase_totals(self,"parametric")

    def gpu_profile(self):
        if not self.lib.has("pnam_host_gpu_profile_at"):
            return {}
        result={}
        total,count=ctypes.c_double(),ctypes.c_size_t()
        i=0
        while True:
            name=self.lib.symbols["pnam_host_gpu_profile_at"](self.handle,i,ctypes.byref(total),ctypes.byref(count))
            if not name:
                break
            result[name.decode(errors="replace")]=(total.value,count.value)
            i+=1
        self.lib.symbols["pnam_host_gpu_profile_reset"](self.handle)
        return result

    def times(self, reset=False):
        totals = np.zeros(6, np.float64)
        self.lib.check(self.lib.symbols["pnam_host_parametric_times"](self.handle, totals, int(reset)),
                       "native host parametric timings")
        names = ("preparation", "conditioner forward", "acoustic GPU step", "conditioner backward", "Adam")
        return {name: float(value / totals[0]) for name, value in zip(names, totals[1:])} if totals[0] else {}

    def close(self):
        if self.handle:
            self.lib.symbols["pnam_host_parametric_destroy"](self.handle)
            self.handle = None

    def __del__(self):
        self.close()


class GpugradPair:
    """Lite/Full cpugrad GPU engines with the training loop's batch API.

    This pair runs A2 forward/backward, MRSTFT, and resident audio through
    cpugrad/gpugrad. Optional HyperA2/FiLM and Adam sessions attach to the same
    handles; host implementations remain available. This class never loads
    the retired Vulkan A2 DSO.
    """

    backend = "cpugrad"
    capabilities = {"resident": False, "autotune": False, "joined": True, "balance": False,
                    "prefetch": False, "partial_step": False,
                    "hardware_profile": False, "multi_device": True, "conditioner": False,
                    "gpu_adam": False, "gpu_adam_async": False}
    resident = True
    autotune = False
    joined = True
    single_submit = False
    split_submit = False

    def __init__(self, frames, batch, scales, active_sides=(0, 1), devices=None,
                 activation="LeakyReLU", ir_taps=0, channels=CHANNELS,
                 half=False, deterministic=False, floor_dbfs=-300.0,
                 residual=False, spectral=False, library=None,
                 spectral_convergence=True, partition_sizes=None, prefetch=False,
                 workload="static", use_profile=True, shared_packed=False):
        if activation not in ACTIVATIONS:
            raise ValueError(f"Unsupported acoustic activation: {activation!r}")
        self.channels = tuple(channels)
        if len(self.channels) != 2 or any(c not in (3, 8) for c in self.channels):
            raise ValueError(
                "Unsupported A2 widths for the GPU engine (Lite 3 / Full 8; "
                "16 channels is CPU-only in engine.h)")
        if batch < 1 or frames < 1:
            raise ValueError("cpugrad GPU batch and NY must be positive")
        self.lib = library if library is not None else _library()
        self.lib.require(_GPU_REQUIRED, "GPU engine")
        if not self.lib.has_gpu():
            raise CpugradUnavailable(
                f"cpugrad library {self.lib.path} is a CPU-only build "
                f"({self.lib.version()}); the GPU backend (gpugrad/Vulkan) is absent")
        self.frames, self.batch = frames, batch
        self.workload = workload
        self.use_profile = use_profile
        self.capabilities = dict(type(self).capabilities)
        self.active_sides = tuple(active_sides)
        self.scales, self.activation = tuple(scales), activation
        self.ir_taps = int(ir_taps or 0)
        self.engine_frames = frames + max(0, self.ir_taps - 1)
        self.ir_state = [None, None]
        self.half, self.deterministic = bool(half), bool(deterministic)
        self.floor_dbfs = floor_dbfs
        self.residual_requested = bool(residual)
        self.spectral_convergence = bool(spectral_convergence)
        self.prefetch_requested = bool(prefetch) and not self.ir_taps
        devices = list(devices) if devices else [None]
        devices = devices[:batch]
        self.devices = devices if len(devices) > 1 else None
        self.device_index = devices[0]
        self.sizes = _shares(batch, len(devices)) if partition_sizes is None else list(partition_sizes)
        if (len(self.sizes) != len(devices) or any(type(n) is not int or n < 1 for n in self.sizes)
                or sum(self.sizes) != batch):
            raise ValueError("Invalid cpugrad GPU partition")
        self.bounds = list(zip(np.cumsum([0, *self.sizes[:-1]]), np.cumsum(self.sizes)))
        self.parts = [None, None]
        self.engines = [None, None]
        self.spectral = [None, None]
        self.spectral_cache = None
        self._partial = None
        self._ir_engines = {}
        self._ir_rejected = False
        self._partial_rejected = set()
        self._gpu_adam_engine = None
        self._gpu_adam_block_sizes = None
        self._gpu_adam_pending = False
        self._gpu_conditioners = {}
        self._profiling = False
        self._last_partial = False
        self._last_timed = False
        self._balance_samples = []
        self._chains = ThreadPoolExecutor(2, thread_name_prefix="cpugrad-side")
        self._devices = (ThreadPoolExecutor(len(devices), thread_name_prefix="cpugrad-device")
                         if len(devices) > 1 else None)
        self._spectra = ThreadPoolExecutor(2, thread_name_prefix="cpugrad-mrstft")
        # Native CPU FFT calls release the GIL. Share window workers between
        # sides so residual-FFT and other host fallbacks can run in parallel.
        self._spectral_windows = ThreadPoolExecutor(
            min(batch, os.cpu_count() or 1, 8), thread_name_prefix="cpugrad-fft")
        self.shared_packed = False
        try:
            if (shared_packed and self.active_sides == (0, 1) and self.channels == (3, 8)
                    and len(devices) == 1 and not self.ir_taps
                    and (not deterministic or bool((self.lib.capabilities() or 0) & CAP_GPU_FIXED_ORDER_PARALLEL))
                    and not self.prefetch_requested
                    and os.environ.get("PARANAM_CPUGRAD_SHARED_CONTEXT") != "0"
                    and all(self.lib.has(n) for n in ("pnam_gpu_add_packed", "pnam_gpu_packed_step", "pnam_gpu_select_conditioner"))):
                first = None
                try:
                    first = _Engine(self.lib, 3, frames, batch, self.scales[0], activation, devices[0],
                                    half=half, deterministic=deterministic, floor_dbfs=floor_dbfs, residual=residual,
                                    spectral_convergence=spectral_convergence, packed_scales=self.scales)
                    full = first.packed_view()
                    self.parts = [[first], [full]]
                    self.engines = [first, full]
                    self.shared_packed = True
                except (RuntimeError, ValueError, MemoryError, OSError) as exc:
                    if first is not None:
                        first.close()
                    print(f"WARNING: packed GPU context unavailable ({exc}); using separate contexts.", flush=True)
            for side in (() if self.shared_packed else self.active_sides):
                self.parts[side] = [
                    _Engine(self.lib, self.channels[side], self.engine_frames, size,
                            self.scales[side], activation, device,
                            half=half, deterministic=deterministic,
                            floor_dbfs=floor_dbfs, residual=residual,
                            spectral_convergence=spectral_convergence,
                            prefetch=self.prefetch_requested)
                    for size, device in zip(self.sizes, devices)]
                self.engines[side] = self.parts[side][0]
            self.single_submit = all(self.lib.has(name) for name in
                                     ("pnam_gpu_step", "pnam_gpu_step_resident"))
            self.split_submit = all(self.lib.has(name) for name in
                                    ("pnam_gpu_step_begin", "pnam_gpu_step_begin_resident",
                                     "pnam_gpu_step_finish"))
            self.capabilities["resident"] = self.lib.has("pnam_gpu_set_training_data") and (
                self.lib.has("pnam_gpu_step_resident") or
                self.lib.has("pnam_gpu_step_begin_resident"))
            self.capabilities["gpu_adam"] = all(self.lib.has(name) for name in (
                "pnam_gpu_adam_create", "pnam_gpu_adam_update",
                "pnam_gpu_adam_set_state", "pnam_gpu_adam_get_state"))
            self.capabilities["gpu_adam_coupled"] = self.capabilities["gpu_adam"] and self.lib.has("pnam_gpu_adam_update_mode")
            self.capabilities["gpu_adam_async"] = self.capabilities["gpu_adam"] and all(
                self.lib.has(name) for name in ("pnam_gpu_adam_start", "pnam_gpu_adam_finish"))
            self.capabilities["conditioner"] = all(self.lib.has(name) for name in (
                "pnam_gpu_hyper_create", "pnam_gpu_film_create",
                "pnam_gpu_conditioner_forward", "pnam_gpu_conditioner_backward"))
            if self.shared_packed:
                self.capabilities["conditioner"] &= self.lib.has("pnam_gpu_select_conditioner")
            self.capabilities["shared_context"] = self.shared_packed
            self.capabilities["prefetch"] = self.prefetch_requested and all(
                self.lib.has(name) for name in _GPU_PREFETCH)
            from .hardware_optimization import gpu_tuning, gpu_step_options, gpu_benchmark_options, gpu_arithmetic, gpu_host_threads, load, reference_gpu_options, REFERENCE_GPU_UNIFORM
            profile = {}
            if use_profile and not deterministic and os.environ.get("PARANAM_CPUGRAD_TUNING") != "0":
                profile = load("vulkan") or {}
            benchmark_options = []
            host_threads = []
            for side in self.active_sides:
                for engine in self.parts[side]:
                    geometry = (self.engine_frames, engine.batch, self.channels[side],
                                half, engine.device, engine.device_index)
                    if not deterministic:
                        n = gpu_host_threads(*geometry, profile=profile, workload=workload)
                        if n is not None:
                            host_threads.append(n)
                        choice = gpu_tuning(*geometry, profile=profile, workload=workload)
                        if choice is None and use_profile and self.lib.has("pnam_gpu_tuning"):
                            choice = (REFERENCE_GPU_UNIFORM, 0)
                        if choice is not None:
                            engine.tuning(*choice)
                        measured = gpu_benchmark_options(*geometry, profile=profile, workload=workload)
                        if not measured and self.devices:
                            # The offline tuner measures each GPU at the full job
                            # batch. Its feature choices can guide the partition,
                            # while kernel launch parameters require an exact match.
                            measured = gpu_benchmark_options(
                                self.engine_frames, self.batch, self.channels[side],
                                half, engine.device, engine.device_index, profile=profile, workload=workload)
                        if self.ir_taps:
                            ir_choices = gpu_benchmark_options(
                                self.frames, self.batch, self.channels[side], half,
                                engine.device, engine.device_index, profile=profile, workload=workload,
                                ir_taps=self.ir_taps)
                            measured.update({key: ir_choices[key] for key in ("gpu_ir", "gpu_ir_level")
                                             if key in ir_choices})
                        if not measured and use_profile:
                            measured = reference_gpu_options(workload)
                        benchmark_options.append(measured)
                        mode = gpu_arithmetic(*geometry, profile=profile, workload=workload)
                        if mode and engine.arithmetic_modes() & (1 << mode):
                            engine.arithmetic(mode)
                    if deterministic and engine.fixed_order_parallel and self.lib.has("pnam_gpu_tuning"):
                        # A constant conventional kernel policy, not timed tuning.
                        engine.tuning(REFERENCE_GPU_UNIFORM, 0)
                    if self.lib.has("pnam_gpu_step_options"):
                        options = gpu_step_options(*geometry, profile=profile, workload=workload)
                        if options is not None:
                            engine.step_options(**options)
            # Enable pair-wide optimizations only when every participating engine measured them.
            self.benchmark_options = {
                name: all(options[name] for options in benchmark_options)
                for name in (benchmark_options[0] if benchmark_options else ())
                if all(name in options for options in benchmark_options)
            }
            self.host_threads = min(host_threads) if host_threads else None
            names = [e.device for e in self.parts[self.active_sides[0]]]
            self.device = " + ".join(names) if len(set(names)) > 1 else \
                (f"{len(names)} x {names[0]}" if len(names) > 1 else names[0])
            self.driver = " + ".join(dict.fromkeys(
                engine.driver for engine in self.parts[self.active_sides[0]] if engine.driver))
            if spectral:
                self.attach_spectral(floor_dbfs, residual=residual,
                                     spectral_convergence=spectral_convergence)
        except Exception:
            self.close()
            raise

    # -- lifecycle -----------------------------------------------------
    def close(self):
        for engine in getattr(self, "_ir_engines", {}).values():
            engine.close()
        self._ir_engines = {}
        partial = getattr(self, "_partial", None)
        if partial is not None:
            self._partial = None
            partial.close()
        # Finish spectral work before releasing its native states or workers.
        for name in ("_spectra", "_spectral_windows"):
            pool = getattr(self, name, None)
            if pool is not None:
                pool.shutdown(wait=True)
                setattr(self, name, None)
        for side in (0, 1):
            for engine in (getattr(self, "parts", [None, None])[side] or []):
                engine.close()
            spectral = getattr(self, "spectral", [None, None])[side]
            if spectral is not None:
                spectral.close()
        cache = getattr(self, "spectral_cache", None)
        if cache is not None:
            cache.close()
            self.spectral_cache = None
        self.parts = [None, None]
        self.engines = [None, None]
        self.spectral = [None, None]
        for pool in (getattr(self, "_chains", None), getattr(self, "_devices", None)):
            if pool is not None:
                pool.shutdown(wait=False)
        self._chains = self._devices = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def attach_spectral(self, floor_dbfs=-300.0, residual=False,
                        spectral_convergence=True):
        self.floor_dbfs = floor_dbfs
        self.residual_requested = bool(residual)
        self.spectral_convergence = bool(spectral_convergence)
        if self.spectral_cache is None:
            from .fast_cpu_model import spectral_cache_budget
            self.spectral_cache = CpugradSpectralCache(spectral_cache_budget(), library=self.lib)
        for side in self.active_sides:
            self.spectral[side] = GpugradSpectral(
                self.lib, self.frames, self.batch, self.device_index,
                floor_dbfs, residual=residual, deterministic=self.deterministic,
                spectral_convergence=spectral_convergence, cache=self.spectral_cache)

    # -- reporting -----------------------------------------------------
    def _side_engines(self, side):
        return self.parts[side]

    @property
    def data_budget_bytes(self):
        engines = [engine for side in self.active_sides for engine in self.parts[side]]
        return min((engine.data_budget_bytes() for engine in engines), default=0)

    def attach_data(self, block, target_offsets=None):
        block = np.ascontiguousarray(block, np.float16 if np.asarray(block).dtype == np.float16 else np.float32)
        if block.ndim != 1 or not block.size:
            raise ValueError("Invalid cpugrad resident audio array")
        engines = [engine for side in self.active_sides for engine in self.parts[side]]
        if getattr(self, 'shared_packed', False):
            engines = engines[:1]  # the native pair shares audio and target FFTs
        if target_offsets is not None and self.supports_target_spectra:
            target_offsets = np.unique(np.asarray(target_offsets, np.uint32))
            if not target_offsets.size:
                target_offsets = None
        else:
            target_offsets = None
        try:
            counts = [engine.set_training_data(block, target_offsets) for engine in engines]
        except (RuntimeError, MemoryError):
            if target_offsets is None:
                raise
            print("WARNING: GPU target spectra cache unavailable; using uncached spectra.", flush=True)
            counts = [engine.set_training_data(block) for engine in engines]
        self._resident_audio = block
        return min(counts, default=0)

    @property
    def supports_target_spectra(self):
        return self.spectral_on_device and all(self.lib.has(name) for name in
            ("pnam_gpu_set_training_data_cached", "pnam_gpu_use_target_spectra"))

    def use_target_spectra(self, enabled):
        for side in self.active_sides:
            for engine in self.parts[side]:
                engine.use_target_spectra(enabled)

    def enable_batch_uploads(self):
        if not self.capabilities["prefetch"]:
            return 0
        return sum(engine.enable_batch_uploads()
                   for side in self.active_sides for engine in self.parts[side])

    def disable_batch_uploads(self):
        for side in self.active_sides:
            for engine in self.parts[side]:
                engine.batch_upload_enabled = False

    def prefetch_batch(self, samples, targets, slot):
        # Only enqueue arrays that the matching fused step can pass to C
        # without repacking. Keeping their references in the tickets also
        # prevents their addresses from being reused by another batch.
        if (not isinstance(samples, np.ndarray) or samples.dtype != np.float32
                or not samples.flags.c_contiguous
                or samples.shape != (self.batch, self.engine_frames + RECEPTIVE_FIELD)
                or not isinstance(targets, np.ndarray) or targets.dtype != np.float32
                or not targets.flags.c_contiguous or targets.shape != (self.batch, self.frames)):
            return []
        tickets = []
        for side in self.active_sides:
            for engine, (start, stop) in zip(self.parts[side], self.bounds):
                if not engine.batch_upload_enabled:
                    continue
                x, y = samples[start:stop], targets[start:stop]
                if engine.prefetch_batch(x, y, slot):
                    tickets.append((engine, slot, x, y))
        return tickets

    @staticmethod
    def select_batch_uploads(tickets):
        for engine, slot, _, _ in tickets:
            engine.select_prefetch(slot)

    @staticmethod
    def release_batch_uploads(tickets):
        for engine, slot, _, _ in tickets:
            engine.release_prefetch(slot)

    @staticmethod
    def _conditioner_shape(branch):
        return branch.net.widths

    @staticmethod
    def _conditioner_params(branch):
        return np.concatenate([p.reshape(-1) for p in branch.net.params]).astype(
            np.float32, copy=False)

    def configure_conditioner(self, model):
        """Attach optional HyperA2/FiLM passes beside cpugrad's A2 engines."""
        if model.static or not self.capabilities.get("conditioner"):
            return False
        if self._gpu_conditioners:
            return True
        try:
            if model.film:
                branch = model.branches[0]
                side = 1 if 1 in self.active_sides else self.active_sides[0]
                engine = self.parts[side][0]
                widths = self._conditioner_shape(branch)
                gamma_index = np.concatenate([ix for ix, _ in branch.gamma]).astype(np.int32)
                gamma_slot = np.concatenate([slot for _, slot in branch.gamma]).astype(np.int32)
                beta_index = np.concatenate([ix for ix, _ in branch.beta]).astype(np.int32)
                beta_slot = np.concatenate([slot for _, slot in branch.beta]).astype(np.int32)
                engine.gpu_film_create(branch.base.size, widths, branch.net.slope,
                                       gamma_index, gamma_slot, beta_index, beta_slot)
                self._gpu_conditioners["film"] = (engine, branch)
            else:
                for side, branch in enumerate(model.branches):
                    if side not in self.active_sides:
                        continue
                    engine = self.parts[side][0]
                    targets = []
                    for target in branch.targets:
                        low_rank = target["mode"] != "full"
                        targets.append((1 if low_rank else 0,
                                        int(target["export_offset"]), int(target["numel"]),
                                        int(target.get("out_features", 0)),
                                        int(target.get("rank", 0)),
                                        int(target.get("rest_features", 0))))
                    widths = self._conditioner_shape(branch)
                    engine.gpu_hyper_create(branch.base.size, widths, branch.net.slope,
                                            branch.net.anchor, targets)
                    self._gpu_conditioners[side] = (engine, branch)
            return bool(self._gpu_conditioners)
        except (RuntimeError, ValueError, MemoryError) as error:
            self._gpu_conditioners.clear()
            print(f"WARNING: cpugrad GPU conditioner unavailable ({error}); using host conditioner", flush=True)
            return False

    def conditioner_forward(self, model, controls):
        if not self._gpu_conditioners:
            return model.forward(controls)
        if model.film:
            engine, branch = self._gpu_conditioners["film"]
            weights = engine.gpu_conditioner_forward(
                branch.base, self._conditioner_params(branch), controls)
            return weights[branch.lite].copy(), weights
        result = []
        for side, branch in enumerate(model.branches):
            entry = self._gpu_conditioners.get(side)
            if entry is None:
                result.append(branch.forward(controls))
            else:
                engine, _ = entry
                result.append(engine.gpu_conditioner_forward(
                    branch.base, self._conditioner_params(branch), controls))
        return result

    def conditioner_backward(self, model, acoustic):
        if not self._gpu_conditioners:
            return model.backward(acoustic)
        if model.film:
            entry = self._gpu_conditioners.get("film")
            if entry is None:
                return model.backward(acoustic)
            engine, branch = entry
            grad = np.ascontiguousarray(acoustic[1], np.float32).copy()
            grad[branch.lite] += acoustic[0]
            base, flat = engine.gpu_conditioner_backward(
                grad, branch.base.size, self._conditioner_params(branch).size)
            result = [base]
            offset = 0
            for param in branch.net.params:
                size = param.size
                result.append(flat[offset:offset + size].reshape(param.shape).copy())
                offset += size
            return result

        result = []
        for side, branch in enumerate(model.branches):
            entry = self._gpu_conditioners.get(side)
            if entry is None:
                result.extend(branch.backward(acoustic[side]))
                continue
            engine, _ = entry
            base, flat = engine.gpu_conditioner_backward(
                acoustic[side], branch.base.size, self._conditioner_params(branch).size)
            result.append(base)
            offset = 0
            for param in branch.net.params:
                size = param.size
                result.append(flat[offset:offset + size].reshape(param.shape).copy())
                offset += size
        return result

    def configure_gpu_adam(self, params, moments):
        """Lazily add the optional GPU optimizer beside ordinary cpugrad steps."""
        sizes = tuple(int(p.size) for p in params)
        if not sizes or any(n <= 0 for n in sizes):
            raise CpugradUnavailable("GPU Adam needs non-empty parameter arrays")
        if self._gpu_adam_engine is None:
            side = self.active_sides[0]
            self._gpu_adam_engine = self.parts[side][0]
            scales = np.ones(len(sizes), np.float32)
            self._gpu_adam_engine.gpu_adam_create(sizes, scales)
            self._gpu_adam_block_sizes = sizes
            self.set_gpu_adam_state(moments)
        elif self._gpu_adam_block_sizes != sizes:
            raise CpugradUnavailable("GPU Adam parameter layout changed during training")

    def _pack_gpu_adam_state(self, moments):
        if len(moments) != len(self._gpu_adam_block_sizes):
            raise CpugradUnavailable("GPU Adam moment layout differs from parameters")
        state = np.empty(2 * sum(self._gpu_adam_block_sizes), np.float32)
        offset = 0
        for size, (first, second) in zip(self._gpu_adam_block_sizes, moments):
            if first.size != size or second.size != size:
                raise CpugradUnavailable("GPU Adam moment shape differs from parameters")
            state[offset:offset+size] = first.reshape(-1)
            state[offset+size:offset+2*size] = second.reshape(-1)
            offset += 2*size
        return state

    def set_gpu_adam_state(self, moments):
        self._gpu_adam_engine.gpu_adam_set_state(self._pack_gpu_adam_state(moments))

    def get_gpu_adam_state(self, moments):
        if self._gpu_adam_engine is None:
            return
        state = self._gpu_adam_engine.gpu_adam_get_state(
            2 * sum(self._gpu_adam_block_sizes))
        offset = 0
        for size, (first, second) in zip(self._gpu_adam_block_sizes, moments):
            first[...] = state[offset:offset+size].reshape(first.shape)
            second[...] = state[offset+size:offset+2*size].reshape(second.shape)
            offset += 2*size

    def update_gpu_adam(self, params, gradients, moments, rates, step, clip,
                        optimizer, *, defer=False):
        self.configure_gpu_adam(params, moments)
        if len(gradients) != len(params) or len(rates) != len(params):
            raise CpugradUnavailable("GPU Adam input layout differs from parameters")
        values = np.asarray(rates, np.float32)
        base_rate = float(np.max(values)) if values.size else 0.
        scales = values / base_rate if base_rate > 0 else np.ones_like(values)
        gradient_scale = 1.
        if clip is not None:
            norm = np.sqrt(sum(np.sum(np.square(g, dtype=np.float64)) for g in gradients))
            gradient_scale = min(1., float(clip)/(float(norm)+1e-6))
        flat_weights = np.concatenate([p.reshape(-1) for p in params]).astype(np.float32, copy=False)
        flat_gradients = np.concatenate([g.reshape(-1) for g in gradients]).astype(np.float32, copy=False)
        from nam._training_defaults import DEFAULT_WEIGHT_DECAY
        adamw = optimizer.get("class") == "AdamW"
        decay = (float(optimizer.get("weight_decay", DEFAULT_WEIGHT_DECAY))
                 if optimizer.get("class") in ("Adam","AdamW") else 0.)
        updated = self._gpu_adam_engine.gpu_adam_update(
            flat_weights, flat_gradients, scales, step, base_rate,
            gradient_scale, decay, defer=defer, adamw=adamw)
        self._gpu_adam_pending = defer
        if updated is not None:
            self._apply_gpu_adam(params, updated)

    def finish_gpu_adam(self, params):
        if self._gpu_adam_pending:
            updated = self._gpu_adam_engine.gpu_adam_finish(sum(self._gpu_adam_block_sizes))
            self._gpu_adam_pending = False
            self._apply_gpu_adam(params, updated)

    def _apply_gpu_adam(self, params, updated):
        offset = 0
        for param, size in zip(params, self._gpu_adam_block_sizes):
            param[...] = updated[offset:offset+size].reshape(param.shape)
            offset += size

    def step_resident(self, weights, offsets, coefficients):
        offsets = np.ascontiguousarray(offsets, np.uint32)
        coefficients = np.ascontiguousarray(coefficients, np.float32)
        if offsets.shape != (self.batch, 2) or coefficients.shape != (self.batch, 8):
            raise ValueError("Invalid cpugrad resident batch")
        if any(np.any(coefficients[:, field] != coefficients[0, field])
               for field in (0, 1, 2, 3, 4, 6)):
            raise CpugradUnavailable("cpugrad resident fused step needs homogeneous coefficients")
        self._last_timed = False
        packed = self._packed_step(weights, coefficients, offsets=offsets)
        if packed is not None:
            return packed

        def chain(side):
            parts = self.parts[side]
            w = np.ascontiguousarray(weights[side], np.float32)
            if len(parts) == 1:
                return parts[0].step_resident(w, offsets, coefficients)
            bounds = self.bounds
            if coefficients[0, 3] != 0:
                if not self.spectral_on_device or self.frames <= 1024:
                    raise CpugradUnavailable("cpugrad split resident MRSTFT needs a GPU FFT and frames > 1024")
                with ThreadPoolExecutor(len(parts), thread_name_prefix="cpugrad-resident") as pool:
                    norms = list(pool.map(
                        lambda i: parts[i].spectral_begin_resident(
                            w, offsets[slice(*bounds[i])], coefficients[slice(*bounds[i])], self.batch),
                        range(len(parts))))
                    combined = np.sqrt(np.sum(np.square(np.asarray(norms, np.float64)), axis=0))
                    grads = list(pool.map(lambda p: p.spectral_finish(combined), parts))
                return np.sum(grads, axis=0)
            with ThreadPoolExecutor(len(parts), thread_name_prefix="cpugrad-resident") as pool:
                grads = list(pool.map(
                    lambda i: parts[i].step_resident(
                        w, offsets[slice(*bounds[i])], coefficients[slice(*bounds[i])]),
                    range(len(parts))))
            return np.sum(grads, axis=0)

        result = self._both(chain)
        self._last_timed = True
        return result

    def precision_report(self):
        records = []
        for side in self.active_sides:
            for engine in self.parts[side]:
                records.append(dict(
                    width=("Lite", "Full")[side], device=engine.device,
                    storage16_supported=None,
                    float16_supported=None,
                    storage16=engine.storage16,
                    packed16=False,
                    cooperative_matrix=False,
                    packed_acc32=False,
                    backend="cpugrad", half_requested=self.half,
                    deterministic=self.deterministic))
        return records

    def kernel_report(self):
        return [dict(width=("Lite", "Full")[side], gpu=i, device=engine.device,
                     batch=engine.batch, config=dict(
                         uniform=getattr(engine,"tuning_choice",(False,0))[0],
                         max_sums=getattr(engine,"tuning_choice",(False,0))[1],
                         arithmetic=getattr(engine,"arithmetic_mode",0), storage16=getattr(engine,"storage16",False),
                         **getattr(engine,"step_options_choice",{})))
                for side in self.active_sides
                for i, engine in enumerate(self.parts[side])]

    def batch_gpu_timings(self, *, spectral=False):
        if not self._profiling:
            return {}
        if self._last_partial and self._partial is not None:
            return self._partial.batch_gpu_timings(spectral=spectral)
        timings = {}
        for side in self.active_sides:
            for i, engine in enumerate(self.parts[side]):
                for name, (ms, _) in engine.kernel_times().items():
                    # These are GPU kernel times, summed over dispatches.
                    timings[f"{('Lite', 'Full')[side]} GPU {i} {name}"] = ms
        return timings

    def enable_profiling(self):
        names = ("pnam_gpu_profile", "pnam_gpu_kernel_time", "pnam_gpu_clear_kernel_times")
        if not all(self.lib.has(n) for n in names):
            return False
        for side in self.active_sides:
            for engine in self.parts[side]:
                engine.profile(True)
        self._profiling = True
        return True

    def record_balance_sample(self, owner=None, spectral=False, from_data=False):
        if not self.devices or not self._last_timed:
            return
        times = [max(self.parts[s][i].last_step_ms for s in self.active_sides)
                 for i in range(len(self.sizes))]
        if all(np.isfinite(t) and t > 0 for t in times):
            self._balance_samples = (self._balance_samples + [times])[-16:]

    def balance_proposal(self):
        if not self.devices or len(self._balance_samples) < 8:
            return None
        times = np.median(self._balance_samples, axis=0)
        self._balance_samples.clear()
        rates = np.asarray(self.sizes) / times
        sizes = [int(n) for n in device_shares(self.batch, len(self.devices), rates)]
        if sizes != self.sizes and max(np.asarray(sizes) / rates) < .9 * max(times):
            return sizes
        return None

    def clone_partition(self, sizes):
        candidate = GpugradPair(
            self.frames, self.batch, self.scales, self.active_sides, self.devices,
            activation=self.activation, ir_taps=self.ir_taps, channels=self.channels,
            half=self.half, deterministic=self.deterministic, floor_dbfs=self.floor_dbfs,
            residual=self.residual_requested, spectral=any(s is not None for s in self.spectral),
            library=self.lib, spectral_convergence=self.spectral_convergence,
            partition_sizes=sizes, prefetch=self.prefetch_requested,
            workload=self.workload, use_profile=self.use_profile)
        if self._profiling:
            candidate.enable_profiling()
        return candidate

    # -- batch plumbing -------------------------------------------------
    def _inputs(self, samples):
        if len(samples) > self.batch:
            raise ValueError("More windows than the cpugrad GPU batch")
        shape = (self.batch, self.engine_frames + RECEPTIVE_FIELD)
        if isinstance(samples, np.ndarray) and samples.dtype == np.float32 \
                and samples.shape == shape and samples.flags.c_contiguous:
            return samples
        x = np.zeros(shape, np.float32)
        for i, s in enumerate(samples):
            x[i, :len(s)] = s
        return x

    def _side_weights(self, side, weights, count):
        """(per_window, array) for one side, IR tail stripped (host FIR).

        Shared weights stay a (count,) vector for pnam_gpu_forward;
        per-window weights become a padded (batch, count) block for
        pnam_gpu_forward_per_window.
        """
        w = np.asarray(weights[side], np.float32)
        count_weights = weight_count(self.channels[side])
        if self.ir_taps:
            w = w[..., :count_weights]
        if w.ndim == 1:
            return False, np.ascontiguousarray(w)
        out = np.zeros((self.batch, count_weights), np.float32)
        out[:count] = w[:count]
        return True, np.ascontiguousarray(out)

    def _forward_side(self, side, weights, count, x, targets=None):
        per_window, w = self._side_weights(side, weights, count)
        parts = self.parts[side]
        if len(parts) == 1:
            raw, errors = parts[0].forward(w, x, per_window=per_window,
                                           targets=targets)
        else:
            def run(i):
                lo, hi = self.bounds[i]
                return parts[i].forward(
                    w[lo:hi] if per_window else w, x[lo:hi],
                    per_window=per_window,
                    targets=None if targets is None else targets[lo:hi])
            with ThreadPoolExecutor(len(parts),
                                    thread_name_prefix="cpugrad-device") as pool:
                results = list(pool.map(run, range(len(parts))))
            raw = np.concatenate([r[0] for r in results])
            errors = (np.concatenate([r[1] for r in results])
                      if targets is not None else None)
        if targets is not None:
            return raw, errors
        if not self.ir_taps:
            return raw
        from .trainable_ir import forward, _FFTIR, ir_method
        tail = np.asarray(weights[side], np.float32)[..., weight_count(self.channels[side]):]
        tails = np.zeros((self.batch, self.ir_taps - 1), np.float32)
        tails[:count] = tail if tail.ndim == 2 else tail[None, :]

        method=ir_method(self.frames,self.ir_taps)
        if method=="legacy" and self.ir_taps>=256:
            from scipy.signal import choose_conv_method
            method=choose_conv_method(raw[0],np.r_[np.float32(1),tails[0]],mode="valid")
        ffts=[_FFTIR(y,h) if method=="fft" and np.isfinite(y).all() and np.isfinite(h).all()
              else None for y,h in zip(raw,tails)]
        self.ir_state[side] = (raw, tails, ffts)
        return np.stack([f.forward() if f is not None else forward(y,h)
                         for y,h,f in zip(raw,tails,ffts)])

    def _backward_side(self, side, error, count, summed):
        e = np.zeros((self.batch, self.engine_frames), np.float32)
        ir_grads = None
        if self.ir_taps:
            from .trainable_ir import backward

            raw, tails, ffts = self.ir_state[side]
            values = [ffts[i].backward(error[i]) if ffts[i] is not None and np.isfinite(error[i]).all()
                      else backward(raw[i], tails[i], error[i]) for i in range(count)]
            e[:count] = np.stack([dx for dx, _ in values])
            ir_grads = np.stack([dh for _, dh in values])
        else:
            e[:count] = error
        parts = self.parts[side]
        if len(parts) == 1:
            grad = parts[0].backward(e, summed=summed)
            if not summed:
                grad = grad[:count]
        else:
            def run(i):
                lo, hi = self.bounds[i]
                return parts[i].backward(np.ascontiguousarray(e[lo:hi]),
                                         summed=summed)
            with ThreadPoolExecutor(len(parts),
                                    thread_name_prefix="cpugrad-device") as pool:
                results = list(pool.map(run, range(len(parts))))
            grad = (np.sum(results, axis=0) if summed
                    else np.concatenate(results)[:count])
        if ir_grads is not None:
            grad = np.concatenate(
                (grad, ir_grads.sum(axis=0) if summed else ir_grads), axis=-1)
        return grad

    def _both(self, run, pool=None):
        sides = [s for s in (1, 0) if s in self.active_sides]  # Full first
        pool = pool if pool is not None else self._chains
        if pool is not None and len(sides) > 1 and not getattr(self, "shared_packed", False):
            results = list(pool.map(run, sides))
        else:
            results = [run(s) for s in sides]
        out = [None, None]
        for s, r in zip(sides, results):
            out[s] = r
        return out

    def _packed_step(self, weights, coefficients, *, x=None, y=None, offsets=None):
        if not getattr(self, "shared_packed", False):
            return None
        if any(np.ndim(weights[s]) != 1 for s in (0, 1)):
            return None
        if np.any(coefficients[:, 4]) and not all(
                getattr(e, "step_options_choice", {}).get("level", False) for e in self.engines):
            return None
        w = [np.ascontiguousarray(weights[s], np.float32) for s in (0, 1)]
        gradients = [np.empty(e.count, np.float32) for e in self.engines]
        if any(v.shape != (e.count,) for v, e in zip(w, self.engines)):
            raise ValueError("Invalid packed GPU weights")
        pointer = lambda array: None if array is None else array.ctypes.data
        start = time.perf_counter()
        status = self.lib.symbols["pnam_gpu_packed_step"](
            self.engines[0].handle, *w, pointer(x), pointer(y), pointer(offsets),
            coefficients, *gradients)
        self.lib.check(status, "cpugrad packed Lite+Full step")
        elapsed = (time.perf_counter() - start) * 1000.
        for e in self.engines:
            e._last_weights = None
            e.last_step_ms = elapsed / 2
        self._last_timed = True
        return gradients

    # -- VulkanPair duck-type surface -----------------------------------
    def forward(self, weights, samples, pool=None):
        """Predictions per side, each (batch, frames); None if inactive."""
        x = self._inputs(samples)
        count = len(samples)
        return self._both(lambda side: self._forward_side(side, weights, count, x), pool)

    def backward(self, errors, pool=None, *, summed=False):
        """errors[side]: (windows, frames) -> per-window or summed gradients."""
        return self._both(
            lambda side: self._backward_side(side, errors[side], len(errors[side]), summed),
            pool)

    def step(self, weights, samples, loss, *, summed=False):
        """Forward, Python loss(side, predictions), backward, per side.

        This is the path every waveform/spectral advanced setting takes:
        the loss gradient is computed by the training loop, unchanged.
        """
        self._last_timed = False
        self._last_partial = False
        x = self._inputs(samples)
        count = len(samples)

        def chain(side):
            prediction = self._forward_side(side, weights, count, x)[:count]
            return self._backward_side(side, loss(side, prediction), count, summed)

        return self._both(chain)

    def _partial_pair(self, count):
        """Reuse a correctly sized GPU engine for the final short batch.

        Never pad spectral norms with synthetic windows. If the extra arena
        does not fit, retain the established host fallback.
        """
        if (not 0 < count < self.batch or self.ir_taps or not self.spectral_on_device
                or count in self._partial_rejected):
            return None
        if self._partial is not None and self._partial.batch != count:
            self._partial.close()
            self._partial = None
        if self._partial is None:
            try:
                self._partial = GpugradPair(
                    self.frames, count, self.scales, self.active_sides,
                    self.devices or [self.device_index], activation=self.activation,
                    channels=self.channels, half=self.half, deterministic=self.deterministic,
                    floor_dbfs=self.floor_dbfs, spectral_convergence=self.spectral_convergence,
                    residual=self.residual_requested, library=self.lib,
                    workload=getattr(self, "workload", "static"), use_profile=getattr(self, "use_profile", True))
                if self._profiling:
                    self._partial.enable_profiling()
            except (RuntimeError, MemoryError, OSError):
                self._partial_rejected.add(count)
                return None
        return self._partial

    @property
    def spectral_on_device(self):
        return _gpu_spectral_fft(self.lib, self.residual_requested)

    def _fused_ir_parts(self, side):
        if not self.ir_taps:
            return self.parts[side]
        override = os.environ.get("PARANAM_CPUGRAD_GPU_IR")
        enabled = (override == "1" if override in ("0", "1")
                   else self.benchmark_options.get("gpu_ir", False))
        if not enabled or self._ir_rejected or not self.lib.has("pnam_gpu_ir_mode"):
            return None
        try:
            for index, original in enumerate(self.parts[side]):
                key = side, index
                if key not in self._ir_engines:
                    engine = _Engine(self.lib, self.channels[side], self.frames, original.batch,
                                     self.scales[side], self.activation, original.device_index,
                                     half=self.half, deterministic=self.deterministic,
                                     floor_dbfs=self.floor_dbfs, residual=self.residual_requested,
                                     spectral_convergence=self.spectral_convergence, ir_taps=self.ir_taps)
                    self._ir_engines[key] = engine
                    engine.ir_mode(True)
                    if self.lib.has("pnam_gpu_step_options"):
                        level = os.environ.get("PARANAM_CPUGRAD_GPU_LEVEL")
                        enabled_level = level == "1" if level in ("0", "1") else self.benchmark_options.get("gpu_ir_level", False)
                        engine.step_options(level=enabled_level, reuse=False)
            return [self._ir_engines[side, index] for index in range(len(self.parts[side]))]
        except (RuntimeError, ValueError, MemoryError, OSError) as exc:
            self._ir_rejected = True
            for engine in self._ir_engines.values():
                engine.close()
            self._ir_engines.clear()
            print(f"WARNING: GPU FIR unavailable ({exc}); using host FIR.", flush=True)
            return None

    def spectral_step(self, weights, samples, targets, coefficients):
        """Run the selected MR-STFT on GPU, sharing norms across devices."""
        self._last_timed = False
        self._last_partial = len(samples) < self.batch
        if len(samples) < self.batch:
            partial = self._partial_pair(len(samples))
            return (partial.spectral_step(weights, samples, targets, coefficients)
                    if partial is not None else None)
        if (len(samples) != self.batch or not self.spectral_on_device
                or not all(self.lib.has(n) for n in
                           ("pnam_gpu_step", "pnam_gpu_step_begin", "pnam_gpu_step_finish"))
                or any(np.ndim(weights[s]) != 1 for s in self.active_sides)):
            return None
        co = np.ascontiguousarray(coefficients, np.float32)
        y = np.ascontiguousarray(targets, np.float32)
        if co.shape != (self.batch, 8) or y.shape != (self.batch, self.frames):
            return None
        # Native split steps accept scalar coefficients except target level.
        if any(np.any(co[:, f] != co[0, f]) for f in (0, 1, 2, 3, 4, 6)):
            return None
        selected = {side: self._fused_ir_parts(side) for side in self.active_sides}
        if any(parts is None for parts in selected.values()):
            return None
        x = self._inputs(samples)
        packed = self._packed_step(weights, co, x=x, y=y)
        if packed is not None:
            return packed

        def chain(side):
            parts = selected[side]
            w = np.ascontiguousarray(weights[side], np.float32)

            def begin(i):
                sl = slice(*self.bounds[i])
                return parts[i].spectral_begin(w, x[sl], y[sl], co[sl], self.batch)

            if len(parts) == 1:
                return parts[0].step(w, x, y, co)
            with ThreadPoolExecutor(len(parts), thread_name_prefix="cpugrad-device") as pool:
                norms = list(pool.map(begin, range(len(parts))))
                combined = np.sqrt(np.sum(np.square(np.asarray(norms, np.float64)), axis=0))
                return np.sum(list(pool.map(lambda p: p.spectral_finish(combined), parts)), axis=0)

        try:
            result = self._both(chain)
        except (RuntimeError, ValueError, MemoryError, OSError) as exc:
            if not self.ir_taps:
                raise
            self._ir_rejected = True
            print(f"WARNING: GPU FIR step failed ({exc}); using host FIR.", flush=True)
            return None
        self._last_timed = True
        return result

    def waveform_step(self, weights, samples, targets, coefficients):
        """Fused native waveform loss for a full batch with shared weights."""
        self._last_timed = False
        self._last_partial = len(samples) < self.batch
        if 0 < len(samples) < self.batch:
            partial = self._partial_pair(len(samples))
            if partial is not None:
                return partial.waveform_step(weights, samples, targets, coefficients)
        if (len(samples) != self.batch
                or not self.lib.has("pnam_gpu_step")
                or any(np.ndim(weights[s]) != 1 for s in self.active_sides)):
            return None
        co = np.ascontiguousarray(coefficients, np.float32)
        y = np.ascontiguousarray(targets, np.float32)
        if (co.shape != (self.batch, 8) or y.shape != (self.batch, self.frames)
                or np.any(co[:, 3])
                or any(np.any(co[:, f] != co[0, f]) for f in (0, 1, 2, 4, 6))):
            return None
        selected = {side: self._fused_ir_parts(side) for side in self.active_sides}
        if any(parts is None for parts in selected.values()):
            return None
        x = self._inputs(samples)
        packed = self._packed_step(weights, co, x=x, y=y)
        if packed is not None:
            return packed

        def chain(side):
            parts = selected[side]
            w = np.ascontiguousarray(weights[side], np.float32)
            if len(parts) == 1:
                return parts[0].step(w, x, y, co)

            def run(i):
                sl = slice(*self.bounds[i])
                return parts[i].step(w, x[sl], y[sl], co[sl])

            return np.sum(list(self._devices.map(run, range(len(parts)))), axis=0)

        try:
            result = self._both(chain)
        except (RuntimeError, ValueError, MemoryError, OSError) as exc:
            if not self.ir_taps:
                raise
            self._ir_rejected = True
            print(f"WARNING: GPU FIR step failed ({exc}); using host FIR.", flush=True)
            return None
        self._last_timed = True
        return result

    def step_single(self, weights, samples, targets, coefficients):
        if np.any(np.asarray(coefficients)[:, 3]):
            return self.spectral_step(weights, samples, targets, coefficients)
        return self.waveform_step(weights, samples, targets, coefficients)

    step_split = step_single  # spectral_step shares norms across devices

    def mse_step(self, weights, samples, targets, multiplier):
        """Summed MSE gradient per side (mean over windows, as the CPU path).

        Uses the fused native step (pnam_gpu_step, spectral column zero)
        for shared weights on a full batch. Short batches use a cached
        smaller engine when available, or the generic path. The objective is
        ``multiplier * mean((pred-target)^2)`` per side.
        """
        self._last_timed = False
        count = len(samples)
        self._last_partial = count < self.batch
        if not 0 < count <= self.batch:
            return None
        targets = np.ascontiguousarray(targets, np.float32)
        if targets.shape != (count, self.frames):
            return None
        if count < self.batch:
            partial = self._partial_pair(count)
            if partial is not None:
                return partial.mse_step(weights, samples, targets, multiplier)
        factor = 2 * multiplier / (count * self.frames)
        if self.ir_taps and count == self.batch:
            coefficients = np.zeros((self.batch, 8), np.float32)
            coefficients[:, 0] = factor
            coefficients[:, 6] = 1.
            result = self.waveform_step(weights, samples, targets, coefficients)
            if result is not None:
                return result
        if not self.ir_taps and count == self.batch and \
                self.lib.has("pnam_gpu_step") and \
                all(np.ndim(weights[s]) == 1 for s in self.active_sides):
            x = self._inputs(samples)
            coefficients = np.zeros((self.batch, 8), np.float32)
            coefficients[:, 0] = factor
            coefficients[:, 6] = 1.0
            packed = self._packed_step(weights, coefficients, x=x, y=targets)
            if packed is not None:
                return packed

            def chain(side):
                w = np.ascontiguousarray(weights[side], np.float32)
                parts = self.parts[side]
                if len(parts) == 1:
                    return parts[0].step(w, x, targets, coefficients)
                with ThreadPoolExecutor(len(parts),
                                        thread_name_prefix="cpugrad-device") as pool:
                    grads = list(pool.map(
                        lambda i: parts[i].step(
                            w, x[slice(*self.bounds[i])],
                            targets[slice(*self.bounds[i])],
                            coefficients[slice(*self.bounds[i])]),
                        range(len(parts))))
                return np.sum(grads, axis=0)

            result = self._both(chain)
            self._last_timed = True
            return result
        outputs = self.forward(weights, samples)
        errors = [None, None]
        for side in self.active_sides:
            errors[side] = (outputs[side][:count] - targets) * factor
        return self.backward(errors, summed=True)

    @property
    def supports_evaluation_prediction(self):
        return not self.devices and not self.ir_taps and not self.deterministic and self.lib.has("pnam_gpu_predict")

    def set_packed_cache_limit(self, captures):
        if self.lib.has("pnam_gpu_set_packed_cache_limit"):
            limit = max(16, int(captures))
            # The older ABI supported only packed pairs. Keep that behavior
            # with old DSOs; the timing symbol identifies the extended ABI.
            if self.shared_packed or self.lib.has("pnam_gpu_step_times"):
                for engine in self._unique_step_engines():
                    self.lib.check(self.lib.symbols["pnam_gpu_set_packed_cache_limit"](
                        engine.handle, limit), "cpugrad recording capacity")
                self.packed_recording_limit = limit

    def _unique_step_engines(self):
        seen = set()
        for side in self.active_sides:
            for engine in self.parts[side]:
                if engine.handle not in seen:
                    seen.add(engine.handle)
                    yield engine

    def native_step_times(self, reset=False):
        if not self.lib.has("pnam_gpu_step_times"):
            return None
        rows = []
        for engine in self._unique_step_engines():
            totals = np.zeros(7, np.float64)
            self.lib.check(self.lib.symbols["pnam_gpu_step_times"](
                engine.handle, engine.side, totals, int(reset)), "GPU step timing")
            if totals[0]:
                rows.append(dict(zip(("steps", "host_write_ms", "record_ms", "submit_wait_ms",
                                      "gpu_timestamp_ms", "host_read_ms", "reused"), totals.tolist())))
        return rows

    def evaluation_errors(self, weights, samples, targets, starts=None):
        """One capture at a time: shared weights, optional resident input offsets.
        Independent validation command buffers preserve training recordings.
        """
        if not self.supports_evaluation_prediction:
            raise CpugradUnavailable("GPU evaluation prediction unavailable")
        n = len(samples)
        result = np.zeros((n, 2), np.float64)
        resident = getattr(self, "_resident_audio", None)
        for start in range(0, n, self.batch):
            stop = min(n, start + self.batch)
            count = stop - start
            offsets = None
            if starts is not None and resident is not None:
                candidate = np.asarray(starts[start:stop], np.int64)
                if np.all(candidate >= 0) and np.all(candidate + self.engine_frames + RECEPTIVE_FIELD <= resident.size):
                    offsets = np.pad(candidate, (0, self.batch-count), mode="edge").astype(np.uint32)
            x = None if offsets is not None else self._inputs(samples[start:stop])
            for side in self.active_sides:
                prediction = self.engines[side].predict(weights[side], x, offsets)
                for i, target in enumerate(targets[start:stop]):
                    diff = prediction[i, :len(target)].astype(np.float64) - target
                    result[start+i, side] = np.sum(diff**2, dtype=np.float64)
        if len(self.active_sides) == 1:
            side = self.active_sides[0]
            result[:, 1-side] = result[:, side]
        return result

    def errors(self, weights, samples, targets):
        """Squared-error sum per window and side, float64 (windows, 2)."""
        n = len(samples)
        result = np.zeros((n, 2))

        def chain(side):
            for start in range(0, n, self.batch):
                stop = min(n, start + self.batch)
                chunk_w = {side: np.asarray(weights[side][start:stop], np.float32)}
                if (not self.ir_taps and stop - start == self.batch
                        and all(len(t) == self.frames
                                for t in targets[start:stop])):
                    # Native per-window forward with (batch, 2) MSE/power
                    # errors; squared sum = MSE * frames.  A short final
                    # window must take the host path below: padding its
                    # target with zeros would add prediction energy past
                    # the end of the capture to the ESR numerator.
                    y = np.ascontiguousarray(
                        np.stack([t[:self.frames]
                                  for t in targets[start:stop]]), np.float32)
                    _, errors = self._forward_side(
                        side, chunk_w, self.batch,
                        self._inputs(samples[start:stop]), targets=y)
                    result[start:stop, side] = errors[:, 0] * self.frames
                    continue
                prediction = self._forward_side(
                    side, chunk_w, stop - start, self._inputs(samples[start:stop]))
                for i in range(stop - start):
                    target = targets[start + i]
                    diff = prediction[i, :len(target)] - target
                    result[start + i, side] = float(np.sum(diff ** 2, dtype=np.float64))

        sides = [s for s in (1, 0) if s in self.active_sides]
        futures = [self._chains.submit(chain, s) for s in sides] \
            if self._chains is not None and len(sides) > 1 and not getattr(self, "shared_packed", False) else None
        if futures:
            for f in futures:
                f.result()
        else:
            for s in sides:
                chain(s)
        if len(sides) == 1:
            result[:, 1 - sides[0]] = result[:, sides[0]]
        return result

    def start_spectral(self, side, prediction, target):
        """The side's MRSTFT gradient, computed while the loop does waveform."""
        if self.spectral[side] is None:
            raise CpugradUnavailable("cpugrad MRSTFT was not attached for this side")
        if self._spectra is None:
            class _Done:
                def __init__(self, value):
                    self._value = value

                def result(self):
                    return self._value
            return _Done(self.spectral[side].gradient(prediction, target))
        windows = getattr(self, "_spectral_windows", None)
        return self._spectra.submit(self.spectral[side].gradient, prediction, target,
                                    windows.map if windows is not None else map)


# ----------------------------------------------------------------------
# CPU surface (Fast CPU path): same contracts as fast_cpu_model.
# ----------------------------------------------------------------------

class ResidentParametric:
    """Keep model parameters, conditioner gradients and Adam state on device."""

    def __init__(self, pair, model, moments):
        required = ("pnam_gpu_resident_init", "pnam_gpu_resident_prepare", "pnam_gpu_resident_update", "pnam_gpu_resident_sync")
        pair.lib.require(required, "resident parametric training")
        if (pair.devices or pair.ir_taps or pair.deterministic or model.static
                or tuple(pair.active_sides) != (0, 1)):
            raise CpugradUnavailable("Resident training needs a single GPU and both acoustic widths")
        if pair.shared_packed and not pair.lib.has("pnam_gpu_resident_shared_supported"):
            raise CpugradUnavailable("Native library lacks shared resident parameters")
        if not pair.configure_conditioner(model):
            raise CpugradUnavailable("Resident GPU conditioner is unavailable")
        self.pair, self.model, self.entries = pair, model, []
        offset = 0
        for index, group in enumerate(model.groups):
            branch = model.branches[index]
            entry = pair._gpu_conditioners["film" if model.film else index]
            engine = entry[0]
            lite_side, mapping = -1, None
            if model.film:
                if pair.shared_packed:
                    lite_side = pair.engines[0].side
                else:
                    lite_side = pair.lib.symbols["pnam_gpu_add_side"](
                        engine.handle, model.channels[0], float(model.scales[0]), ACTIVATIONS[model.activation], 0)
                    if lite_side < 0:
                        pair.lib.fail("resident FiLM Lite side")
                mapping = np.ascontiguousarray(branch.lite, np.uint32)
                if mapping.size != weight_count(model.channels[0]) or np.unique(mapping).size != mapping.size:
                    raise ValueError("Invalid resident FiLM Lite mapping")
                small = pair.engines[0]
                if pair.lib.has("pnam_gpu_tuning"):
                    uniform, limit = small.tuning_choice
                    pair.lib.check(pair.lib.symbols["pnam_gpu_tuning"](
                        engine.handle, lite_side, int(uniform), limit), "resident FiLM Lite tuning")
                if small.arithmetic_mode:
                    pair.lib.check(pair.lib.symbols["pnam_gpu_arithmetic"](
                        engine.handle, lite_side, small.arithmetic_mode), "resident FiLM Lite arithmetic")
            local_moments = moments[offset:offset + len(group)]
            offset += len(group)
            network = np.concatenate([p.ravel() for p in branch.net.params]).astype(np.float32)
            first = np.concatenate([m.ravel() for m, _ in local_moments[1:]])
            second = np.concatenate([v.ravel() for _, v in local_moments[1:]])
            base_state = np.concatenate(local_moments[0]).astype(np.float32)
            net_state = np.concatenate((first, second)).astype(np.float32)
            engine._select_conditioner()
            pair.lib.check(pair.lib.symbols["pnam_gpu_resident_init"](
                engine.handle, engine.side, lite_side, mapping.ctypes.data if mapping is not None else None,
                branch.base, network, base_state, net_state), "resident parametric initialization")
            self.entries.append((engine, branch, local_moments, network, base_state, net_state))

    def step(self, controls, samples, targets, coefficients, step, audio_rate, net_rate, decay, clip=None, adamw=True, offsets=None):
        controls, samples, targets, coefficients = [
            np.ascontiguousarray(value, np.float32) for value in (controls, samples, targets, coefficients)]
        expected = (self.pair.batch, self.pair.frames)
        if targets.shape != expected or samples.shape != (expected[0], expected[1] + RECEPTIVE_FIELD):
            raise ValueError("Resident parametric batch shape differs from its session")
        if coefficients.shape != (self.pair.batch, 8):
            raise ValueError("Resident parametric loss shape differs from its session")
        if offsets is not None:
            offsets = np.ascontiguousarray(offsets, np.uint32)
            if offsets.shape != (self.pair.batch, 2):
                raise ValueError("Resident audio offsets differ from the batch")
        norms = []
        for engine, branch, *_ in self.entries:
            if controls.shape != (branch.net.params[0].shape[1],):
                raise ValueError("Resident conditioner control count differs from the model")
            norm = np.empty(1, np.float64)
            engine._select_conditioner()
            self.pair.lib.check(self.pair.lib.symbols["pnam_gpu_resident_prepare"](
                engine.handle, controls, samples, targets, coefficients,
                offsets.ctypes.data if offsets is not None else None, norm), "resident parametric backward")
            norms.append(float(norm[0]))
        if not np.isfinite(norms).all():
            return False
        norm = np.sqrt(sum(norms))
        scale = min(1., float(clip) / (norm + 1e-6)) if clip is not None else 1.
        for engine, *_ in self.entries:
            engine._select_conditioner()
            self.pair.lib.check(self.pair.lib.symbols["pnam_gpu_resident_update"](
                engine.handle, step, audio_rate, net_rate, decay, scale, int(adamw)), "resident parametric Adam")
        return True

    def sync(self):
        for engine, branch, moments, network, base_state, net_state in self.entries:
            engine._select_conditioner()
            self.pair.lib.check(self.pair.lib.symbols["pnam_gpu_resident_sync"](
                engine.handle, branch.base, network, base_state, net_state), "resident parametric synchronization")
            size = branch.base.size
            moments[0][0][:], moments[0][1][:] = base_state[:size], base_state[size:]
            offset = 0
            net_size = network.size
            for parameter, (first, second) in zip(branch.net.params, moments[1:]):
                count = parameter.size
                parameter[:] = network[offset:offset + count].reshape(parameter.shape)
                first[:] = net_state[offset:offset + count].reshape(first.shape)
                second[:] = net_state[net_size + offset:net_size + offset + count].reshape(second.shape)
                offset += count




class NativeFirFFT:
    """Reusable native FFT convolution and both adjoints (fixed leading tap)."""

    def __init__(self, raw, tail):
        raw,tail = np.ascontiguousarray(raw,np.float32),np.ascontiguousarray(tail,np.float32)
        self.frames,self.taps = raw.size-tail.size,tail.size+1
        self.lib = lib = _library(cpu_library_path())
        lib.require(("pnam_fir_fft_create","pnam_fir_fft_forward",
                     "pnam_fir_fft_backward","pnam_fir_fft_destroy"),"native Trainable IR FFT")
        self.handle = lib.symbols["pnam_fir_fft_create"](self.frames,self.taps)
        if not self.handle:
            lib.fail("native Trainable IR FFT allocation")
        self.output=np.empty(self.frames,np.float32)
        try:
            lib.check(lib.symbols["pnam_fir_fft_forward"](self.handle,raw,tail,self.output),"native IR forward")
        except Exception:
            self.close()
            raise

    def forward(self):
        return self.output

    def backward(self,error):
        error=np.ascontiguousarray(error,np.float32)
        if error.shape!=(self.frames,):
            raise ValueError("Invalid trainable IR error shape")
        dx=np.empty(self.frames+self.taps-1,np.float32)
        dh=np.empty(self.taps-1,np.float32)
        self.lib.check(self.lib.symbols["pnam_fir_fft_backward"](self.handle,error,dx,dh),"native IR backward")
        return dx,dh

    def close(self):
        if getattr(self,"handle",None):
            self.lib.symbols["pnam_fir_fft_destroy"](self.handle)
            self.handle=None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


class NativeHostCpu:
    """Full static/HyperA2/FiLM CPU step; captures and checkpoint views stay alive."""
    cpu = True

    def __init__(self, audio, model, moments, train, learning, energies, scales,
                 spectral_scales, reduction, spectral, synthetic_indices, batch, workers,
                 reuse, check_nonfinite, *, deterministic=False, optimizer_views=None,
                 legacy_clock=False, strict_finite=False, profiling=False):
        from .fast_cpu_loss import waveform_coefficients
        from .fast_cpu_model import spectral_cache_budget
        self.handle = None
        self.batch = batch
        self.lib = lib = _library(cpu_library_path())
        self.variable_batches = lib.has("pnam_host_parametric_batch_options")
        lib.require(tuple("pnam_host_cpu_"+n for n in ("create","bind","capture","step","destroy"))+
                    ("pnam_training_batch_loop",),"native CPU trainer")
        mode = 0 if model.static else 2 if model.film else 1
        hyper, film = [], None
        if mode == 1:
            hyper = [NativeHostHyper(branch,library=lib,storage=model.group_storage[i])
                     for i,branch in enumerate(model.branches)]
        elif mode == 2:
            film = NativeHostFilm(model.branches[0],library=lib,storage=model.group_storage[0])
        try:
            self.handle = lib.symbols["pnam_host_cpu_create"](
                audio.frames,batch,workers,np.asarray(model.channels,np.int32),np.asarray(model.scales,np.float32),
                ACTIVATIONS[model.activation],mode,
                hyper[0].handle if hyper else None,hyper[1].handle if hyper else None,film.handle if film else None,
                int(reuse),int(audio.mrstft_backend=="native-pffft"),float(audio.mrstft_floor_dbfs),
                int(os.environ.get("PARANAM_FAST_CPU_MRSTFT_RESIDUAL")=="1"),
                int(audio.mrstft_spectral_convergence),int(spectral_cache_budget()),
                int(check_nonfinite or strict_finite),int(np.result_type(np.empty(1,np.float32),np.float64(.5))==np.float64))
            if not self.handle:
                lib.fail("native CPU training session creation")
            if deterministic or model.ir_taps:
                lib.require(("pnam_host_cpu_options",),"native CPU deterministic/IR training")
                fft = False
                if model.ir_taps:
                    from .trainable_ir import ir_method
                    method=ir_method(audio.frames,model.ir_taps)
                    if method=="legacy":
                        from scipy.signal import choose_conv_method
                        method=choose_conv_method(np.zeros(audio.frames+model.ir_taps-1,np.float32),
                            np.ones(model.ir_taps,np.float32),mode="valid") if model.ir_taps>=256 else "direct"
                    fft=method=="fft"
                lib.check(lib.symbols["pnam_host_cpu_options"](self.handle,int(deterministic),
                    int(model.ir_taps),int(fft)),"native CPU training options")
            self.model,self.moments,self.train = model,moments,train
            self.eligible = set()
            self.capture_buffers = []
            offset = 0
            for i, params in enumerate(model.groups):
                state = moments[offset:offset+len(params)]
                offset += len(params)
                m,v = zip(*state)
                ptrs=lambda arrays: np.asarray([a.ctypes.data for a in arrays],np.uintp)
                storage=model.group_storage[i]
                offsets=np.cumsum([0,*[a.nbytes for a in params[:-1]]])
                if not all(a.ctypes.data==storage.ctypes.data+off for a,off in zip(params,offsets)):
                    raise ValueError("Native CPU training parameter layout")
                lib.check(lib.symbols["pnam_host_cpu_bind"](self.handle,i,ptrs(params),ptrs(m),ptrs(v),
                    np.asarray([a.size for a in params],np.uintp),len(params),storage.ctypes.data),
                    "native CPU training state binding")
            _native_session_options(self,model,tuple(audio.active_sides),optimizer_views,
                                    legacy_clock=legacy_clock,strict_finite=strict_finite,profiling=profiling)
            dummy=np.broadcast_to(np.float32(0),(batch,audio.frames))
            for i,(x,y,controls) in enumerate(train):
                maximum=min(len(x),len(y))-model.context-audio.frames
                if maximum<0 or maximum>np.iinfo(np.uint32).max:
                    continue
                synthetic=i in synthetic_indices
                wave = learning.get("waveform_loss","mse")
                dynamic = 0 if synthetic else {"segment_esr":1,"dual_file_esr_level":3}.get(wave,0)
                floor = float(learning.get("segment_esr_min_rms_dbfs",-60.) if dynamic==1 else
                              learning.get("rms_level_min_rms_dbfs",-60.))
                options = {**learning,"waveform_loss":"dual_file_esr"} if dynamic==3 else learning
                coeff=waveform_coefficients(dummy,options,energies[i],synthetic,scales[i])
                coeff[:,3] = 0. if synthetic else spectral*spectral_scales[i]
                coeff[:,6] = reduction
                x,y = np.ascontiguousarray(x,np.float32),np.ascontiguousarray(y[model.context:],np.float32)
                controls=np.empty(0,np.float32) if mode==0 else np.ascontiguousarray(controls,np.float32).reshape(-1)
                self.capture_buffers.append((x,y,controls))
                args=(self.handle,i,x,y,maximum,controls,controls.size,np.ascontiguousarray(coeff[0]))
                if lib.has("pnam_host_cpu_capture_ex"):
                    rc=lib.symbols["pnam_host_cpu_capture_ex"](*args,dynamic,floor,float(learning.get("rms_level_weight",0.)))
                elif dynamic:
                    continue
                else:
                    rc=lib.symbols["pnam_host_cpu_capture"](*args)
                lib.check(rc,"native CPU capture binding")
                self.eligible.add(i)
            if not self.eligible:
                raise CpugradUnavailable("no compatible native CPU captures")
        except Exception:
            self.close()
            raise
        finally:
            for branch in hyper: branch.close()
            if film is not None: film.close()

    @classmethod
    def try_create(cls,*args,**kwargs):
        try:
            return cls(*args,**kwargs)
        except (RuntimeError, ValueError, MemoryError, AttributeError, OSError) as error:
            print(f"Native CPU training session unavailable: {error}",flush=True)
            return None

    def prepare_schedule(self,batches):
        schedule=[]
        for windows in batches:
            if (0<len(windows)<=self.batch and (self.variable_batches or len(windows)==self.batch)
                    and windows[0][0] in self.eligible and all(i==windows[0][0] for i,_ in windows)):
                positions=np.full(self.batch,np.iinfo(np.uint32).max,np.uint32)
                positions[:len(windows)]=[pos for _,pos in windows]
                schedule.append((windows[0][0],positions))
            else:
                schedule.append(None)
        return schedule

    def step(self, windows, step, audio_rate, hyper_rate, decay, clip, adamw):
        positions = np.asarray([pos for _, pos in windows], np.uint32)
        status = self.lib.symbols["pnam_host_cpu_step"](
            self.handle, windows[0][0], positions, len(positions), step,
            audio_rate, hyper_rate, decay, clip or 0., int(clip is not None), int(adamw))
        if status == -2:
            return False
        self.lib.check(status, "native CPU training step")
        return True

    def phase_totals(self):
        return _native_phase_totals(self,"cpu")

    def close(self):
        if getattr(self,"handle",None):
            self.lib.symbols["pnam_host_cpu_destroy"](self.handle)
            self.handle=None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


class NativeTrainingDriver:
    """PNAM-Engine owns scheduling and dispatch; the host supplies I/O callbacks.

    The seeded planner uses a native NumPy-compatible PCG64 stream. The
    callback planner is retained for isolated parity tests and ABI clients.
    Production must pass required=True.
    """
    def __init__(self, library=None, *, required=False):
        self.lib = library
        if required:
            self.lib = require_native_training(library)
        if self.lib is None:
            try:
                self.lib = _library(cpu_library_path())
            except (RuntimeError, OSError):
                pass

    def has(self, symbol):
        return self.lib is not None and self.lib.has(symbol)

    def plan(self, chunks, rng, batch, drop_last, copy_chunks):
        if not self.has("pnam_training_batch_plan"):
            batches = []
            for windows in chunks:
                if copy_chunks:
                    windows = list(windows)
                rng.shuffle(windows)
                end = len(windows)//batch*batch if drop_last else len(windows)
                batches.extend(windows[j:j+batch] for j in range(0, end, batch))
            rng.shuffle(batches)
            return batches
        lengths = np.asarray([len(w) for w in chunks], np.uintp)
        count = int(lengths.sum())
        windows = [window for chunk in chunks for window in chunk]
        perm, starts, sizes = (np.empty(count, np.uintp) for _ in range(3))
        total = ctypes.c_size_t()
        errors = []

        @_TrainingShuffle
        def shuffle(values, n, _):
            try:
                if n:
                    rng.shuffle(np.ctypeslib.as_array(values, shape=(n,)))
                return 0
            except BaseException as error:
                errors.append(error)
                return -1

        rc = self.lib.symbols["pnam_training_batch_plan"](
            lengths, len(chunks), batch, int(drop_last), shuffle, None, perm, starts, sizes, ctypes.byref(total))
        if errors:
            raise errors[0]
        self.lib.check(rc, "native batch plan")
        order = [windows[int(i)] for i in perm]
        if not copy_chunks:
            offset = 0
            for chunk in chunks:
                chunk[:] = order[offset:offset+len(chunk)]
                offset += len(chunk)
        return [order[int(start):int(start)+int(size)]
                for start, size in zip(starts[:total.value], sizes[:total.value])]

    def plan_seeded(self, chunks, seed, batch, drop_last, copy_chunks, combinations=1,
                    synthetic_indices=()):
        """Marshal capture windows; C++ owns shuffle and mixed-batch policy."""
        import operator
        seed = operator.index(seed)
        if seed < 0:
            raise ValueError("Training seed must be nonnegative")
        entropy = np.asarray([(seed >> i) & 0xffffffff
                              for i in range(0, max(1, seed.bit_length()), 32)], np.uint32)
        lengths = np.asarray([len(w) for w in chunks], np.uintp)
        count = sum(map(len, chunks))
        windows = [window for chunk in chunks for window in chunk]
        synthetic = np.asarray([i in synthetic_indices for i in range(len(chunks))], np.uint8)
        perm, indices, sizes = (np.empty(count, np.uintp) for _ in range(3))
        total = ctypes.c_size_t()
        fn, = self.lib.require(("pnam_training_batch_plan_seeded_v1",), "native seeded batch plan")
        self.lib.check(fn(lengths, len(chunks), synthetic.ctypes.data, batch, int(drop_last),
                          combinations, entropy.ctypes.data, len(entropy), count,
                          perm, indices, sizes, ctypes.byref(total)), "native seeded batch plan")
        if not copy_chunks:
            offset = 0
            for chunk in chunks:
                chunk[:] = [windows[int(i)] for i in perm[offset:offset+len(chunk)]]
                offset += len(chunk)
        order = [windows[int(i)] for i in indices[:int(sizes[:total.value].sum())]]
        result, offset = [], 0
        for size in sizes[:total.value]:
            end = offset + int(size)
            result.append(order[offset:end])
            offset = end
        return result

    def epochs(self, start, should_run, execute):
        """Return False on orderly interruption, rethrow original host errors."""
        if not self.has("pnam_training_epoch_loop"):
            epoch = start
            while should_run(epoch):
                if not execute(epoch):
                    return False
                epoch += 1
            return True
        errors = []

        def protect(function):
            @_TrainingEpochCallback
            def wrapped(epoch, _):
                try:
                    return int(bool(function(epoch)))
                except BaseException as error:
                    errors.append(error)
                    return -1
            return wrapped

        check, run = protect(should_run), protect(execute)
        rc = self.lib.symbols["pnam_training_epoch_loop"](start, check, run, None)
        if errors:
            raise errors[0]
        if rc != 1:
            self.lib.check(rc, "native epoch loop")
        return rc == 0

    def configure_mixed_levels(self, native, energies):
        native.lib.require(("pnam_host_mixed_levels",), "native mixed capture loss")
        handles = (None,native.handle) if getattr(native,"cpu",False) else (native.handle,None)
        levels = np.asarray([1./np.sqrt(max(e[0],1e-12)) if e is not None else 1. for e in energies],np.float32)
        native.lib.check(native.lib.symbols["pnam_host_mixed_levels"](*handles,levels,len(levels)), "mixed capture levels")

    def configure_policy(self, native, model, averaging, guard, steps):
        native.lib.require(("pnam_host_training_policy",), "native training policy")
        cpu = getattr(native, "cpu", False)
        handles = (None, native.handle) if cpu else (native.handle, None)
        params = model.params
        as_size = lambda x: np.asarray(x, dtype=np.uintp)
        groups = [i for i, group in enumerate(model.groups) for _ in group]
        averaging.initialize_step(params)
        shadow = as_size([w.ctypes.data for w in averaging.weights] if averaging.step_ema else [0]*len(params))
        native.lib.check(native.lib.symbols["pnam_host_training_policy"](
            *handles, as_size([w.ctypes.data for w in params]), shadow,
            as_size([w.size for w in params]), as_size(groups), len(params), steps,
            averaging.counter.ctypes.data if averaging.step_ema else None,
            guard.typical.ctypes.data if guard.enabled else None,
            guard.seen.ctypes.data if guard.enabled else None), "native training policy")

    def mixed_batches(self, batches, first_step, poll, progress, *, native, rates, decay, clip, adamw):
        native.lib.require(("pnam_host_mixed_step",), "mixed capture training")
        if any(not windows or any(i not in native.eligible for i, _ in windows) for windows in batches):
            raise ValueError("Mixed batch contains unsupported captures")
        cpu = getattr(native, "cpu", False)
        handles = (None, native.handle) if cpu else (native.handle, None)
        step, last_poll = first_step, 0.
        for index, windows in enumerate(batches):
            now = time.monotonic()
            if now-last_poll >= .25:
                last_poll = now
                if not poll(index):
                    return False
            started = time.perf_counter()
            captures = np.asarray([i for i, _ in windows], dtype=np.uintp)
            positions = np.asarray([p for _, p in windows], dtype=np.uint32)
            if not cpu:
                for side in native.pair.active_sides:
                    native.pair.engines[side]._last_weights = None
            rc = native.lib.symbols["pnam_host_mixed_step"](
                *handles, captures, positions, len(windows), step, *rates[index],
                decay, clip or 0., int(clip is not None), int(adamw))
            rejected = int(rc == -2)
            if not rejected:
                native.lib.check(rc, "native mixed capture training")
                step += 1
            progress(index+1, 1, rejected, time.perf_counter()-started)
        return True

    def native_batches(self, total, batch, first_step, poll, progress, *, native, schedule, rates, **kwargs):
        require_native_training(native.lib, gpu=not getattr(native, "cpu", False))
        if len(schedule) != total or any(item is None for item in schedule):
            raise ValueError("Incomplete native training schedule")
        def unexpected(_index):
            raise RuntimeError("PNAM-Engine requested an unsupported host training step")
        return self.batches(total, batch, first_step, poll, unexpected, progress,
                            native=native, schedule=schedule, rates=rates, **kwargs)

    def batches(self, total, batch, first_step, poll, fallback, progress, *,
                native=None, schedule=None, rates=None, decay=0., clip=None, adamw=False):
        """Execute all native runs directly, and delegate only ineligible steps.

        Fallback(index) returns the number of accepted Adam updates (0 or 1).
        Progress(done, completed, skipped, seconds) publishes native results.
        """
        lib = native.lib if native is not None else self.lib
        if lib is None or not lib.has("pnam_training_batch_loop"):
            # Binary compatibility: old DLLs still support the same exact plan.
            done, step, last_poll = 0, first_step, 0.
            while done < total:
                now = time.monotonic()
                if not done or now-last_poll >= .25:
                    last_poll = now
                    if not poll(done):
                        return False
                if native is not None and schedule[done] is not None:
                    started = time.perf_counter()
                    block = [schedule[done]]
                    if native.can_run_schedule():
                        for candidate in schedule[done+1:min(total, done+16)]:
                            if candidate is None:
                                break
                            block.append(candidate)
                        completed, skipped = native.run_schedule(
                            block, step, rates[done:done+len(block)], decay, clip, adamw)
                    else:
                        updated = native.step_positions(*block[0], step, *rates[done], decay, clip, adamw)
                        completed, skipped = 1, int(not updated)
                    done += completed
                    step += completed-skipped
                    progress(done, completed, skipped, time.perf_counter()-started)
                else:
                    step += fallback(done)
                    done += 1
            return True
        captures = np.empty(0, np.uintp)
        positions = np.empty(0, np.uint32)
        lr = np.empty(0, np.float64)
        if native is not None:
            captures = np.full(total, np.iinfo(np.uintp).max, np.uintp)
            positions = np.zeros((total, batch), np.uint32)
            for i, item in enumerate(schedule):
                if item is not None:
                    captures[i], positions[i] = item
            lr = np.ascontiguousarray(rates, np.float64).reshape(total, 2)
            if not getattr(native,"cpu",False):
                for side in native.pair.active_sides:
                    native.pair.engines[side]._last_weights = None
        errors = []

        @_TrainingEpochCallback
        def on_poll(done, _):
            try:
                return int(bool(poll(done)))
            except BaseException as error:
                errors.append(error)
                return -1

        @_TrainingFallback
        def on_fallback(index, accepted, _):
            try:
                accepted[0] = fallback(index)
                if native is not None and not getattr(native,"cpu",False):
                    for side in native.pair.active_sides:
                        native.pair.engines[side]._last_weights = None
                return 1
            except BaseException as error:
                errors.append(error)
                return -1

        @_TrainingNativeProgress
        def on_progress(done, count, skipped, seconds, _):
            try:
                if native is not None and not getattr(native,"cpu",False):
                    for side in native.pair.active_sides:
                        native.pair.engines[side]._last_weights = None
                progress(done, count, skipped, seconds)
                return 1
            except BaseException as error:
                errors.append(error)
                return -1

        rc = lib.symbols["pnam_training_batch_loop"](
            native.handle if native is not None and not getattr(native,"cpu",False) else None,
            native.handle if native is not None and getattr(native,"cpu",False) else None,
            captures, positions, lr, total, batch, first_step, decay, clip or 0., int(clip is not None), int(adamw),
            on_poll, on_fallback, on_progress, None)
        if errors:
            raise errors[0]
        if rc != 1:
            lib.check(rc, "native batch loop")
        return rc == 0


def native_training_storage(count):
    """Native allocation with NumPy views retaining the allocation owner."""
    count = int(count)
    if count <= 0:
        return np.zeros(count, np.float32)
    try:
        lib = _library()
    except (RuntimeError, OSError):
        return np.zeros(count, np.float32)
    if not all(lib.has(name) for name in ("pnam_training_storage_create", "pnam_training_storage_destroy")):
        return np.zeros(count, np.float32)
    address = lib.symbols["pnam_training_storage_create"](count)
    if not address:
        lib.fail("native training storage allocation")
    try:
        raw = (ctypes.c_float * count).from_address(address)
        # NumPy's memoryview retains raw. The finalizer retains the DSO and
        # only frees after the last view (including checkpoint views) dies.
        weakref.finalize(raw, lambda: lib.symbols["pnam_training_storage_destroy"](address))
    except BaseException:
        lib.symbols["pnam_training_storage_destroy"](address)
        raise
    return np.ctypeslib.as_array(raw)


class CpugradKernel:
    """One A2 network on the CPU through the cpugrad ``a2_*`` symbols."""

    backend = "cpugrad"

    def __init__(self, channels, frames, scale, activation="LeakyReLU", *, library=None):
        if activation not in ACTIVATIONS:
            raise ValueError(f"Unsupported acoustic activation: {activation!r}")
        self.frames = frames
        self.lib = lib = library if library is not None else _library(cpu_library_path())
        lib.require(_CPU_REQUIRED, "CPU A2")
        if activation == "Fasttanh":
            if not lib.has("a2_create_activation"):
                raise CpugradUnavailable(
                    "cpugrad library lacks a2_create_activation for FastTanh")
            self.handle = lib.symbols["a2_create_activation"](
                channels, frames, float(scale), 1)
        else:
            self.handle = lib.symbols["a2_create"](channels, frames, float(scale))
        if not self.handle:
            lib.fail("cpugrad CPU A2 creation")
        self.count = int(lib.symbols["a2_count"](self.handle))

    def close(self):
        if getattr(self, "handle", None):
            self.lib.symbols["a2_destroy"](self.handle)
            self.handle = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def forward(self, w, x):
        w, x = [np.ascontiguousarray(v, np.float32) for v in (w, x)]
        if w.shape != (self.count,) or x.shape != (self.frames + RECEPTIVE_FIELD,):
            raise ValueError("Invalid A2 weight or input shape")
        y = np.empty(self.frames, np.float32)
        if self.lib.symbols["a2_forward"](self.handle, w, x, y):
            self.lib.fail("cpugrad CPU A2 forward")
        return y

    def backward(self, error):
        error = np.ascontiguousarray(error, np.float32)
        if error.shape != (self.frames,):
            raise ValueError("Invalid A2 output gradient")
        result = np.empty(self.count, np.float32)
        if self.lib.symbols["a2_backward"](self.handle, error, result):
            self.lib.fail("cpugrad CPU A2 backward (requires a matching forward)")
        return result

    def mse(self, w, x, target, multiplier=1.):
        w, x, target = [np.ascontiguousarray(v, np.float32) for v in (w, x, target)]
        if w.shape != (self.count,) or x.shape != (self.frames + RECEPTIVE_FIELD,) \
                or target.shape != (self.frames,):
            raise ValueError("Invalid A2 MSE shapes")
        factor = 2 * multiplier / self.frames
        if not self.lib.has("a2_mse"):
            return self.backward((self.forward(w, x) - target) * factor)
        grad = np.empty(self.count, np.float32)
        if self.lib.symbols["a2_mse"](self.handle, w, x, target, factor, grad):
            self.lib.fail("cpugrad CPU A2 MSE step")
        return grad


class NativeCpuPool:
    """Persistent native dispatch of independent cpugrad window graphs."""

    def __init__(self, library, workers):
        self.lib, self.workers = library, workers
        self.handle = library.symbols["pnam_cpu_pool_create"](workers)
        if not self.handle:
            library.fail("native CPU worker pool")

    @classmethod
    def try_create(cls, kernels, workers):
        if not kernels or not all(isinstance(k, CpugradKernel) for k in kernels):
            return None
        lib = kernels[0].lib
        if not all(k.lib is lib for k in kernels) or not all(
                lib.has(n) for n in ("pnam_cpu_pool_create", "pnam_cpu_pool_destroy", "pnam_cpu_pool_run")):
            return None
        try:
            return cls(lib, workers)
        except (RuntimeError, ValueError, MemoryError):
            return None

    def accepts(self, kernels):
        return all(isinstance(k, CpugradKernel) and k.lib is self.lib and k.handle for k in kernels)

    def run(self, kernels, inputs, weights=None):
        backward = weights is None
        if not self.accepts(kernels) or len(inputs) != len(kernels):
            raise ValueError("Invalid native CPU tasks")
        inputs = [np.ascontiguousarray(v, np.float32) for v in inputs]
        if not backward:
            weights = [np.ascontiguousarray(v, np.float32) for v in weights]
        if any(v.shape != (k.frames if backward else k.frames+RECEPTIVE_FIELD,)
               for k, v in zip(kernels, inputs)):
            raise ValueError("Invalid native CPU input shape")
        if not backward and (len(weights) != len(kernels) or
                any(w.shape != (k.count,) for k, w in zip(kernels, weights))):
            raise ValueError("Invalid native CPU weight shape")
        outputs = [np.empty(k.count if backward else k.frames, np.float32) for k in kernels]
        ptrs = lambda arrays: np.asarray([a.ctypes.data for a in arrays], np.uintp)
        self.lib.check(self.lib.symbols["pnam_cpu_pool_run"](
            self.handle, np.asarray([k.handle for k in kernels], np.uintp),
            np.zeros(len(kernels), np.uintp) if backward else ptrs(weights),
            ptrs(inputs), ptrs(outputs), len(kernels), int(backward)), "native CPU batch dispatch")
        return outputs


    @classmethod
    def try_create_for_cpu(cls, workers):
        try:
            lib = _library(cpu_library_path())
            if not all(lib.has(name) for name in ("pnam_cpu_pool_create", "pnam_cpu_pool_destroy", "pnam_cpu_pool_mse")):
                return None
            return cls(lib, workers)
        except (RuntimeError, ValueError, MemoryError, OSError):
            return None

    def mse(self, channels, scales, weights, inputs, targets, activation, multiplier):
        """One native cached graph per worker and audio shape."""
        channels = np.asarray(channels, np.int32)
        frames = np.asarray([len(target) for target in targets], np.int32)
        scales = np.asarray(scales, np.float32)
        weights, inputs, targets = ([np.ascontiguousarray(v, np.float32) for v in group]
                                    for group in (weights, inputs, targets))
        if not (len(channels) == len(frames) == len(scales) == len(weights) == len(inputs) == len(targets)):
            raise ValueError("Invalid native CPU MSE task list")
        if any(w.shape != (weight_count(int(c)),) or x.shape != (int(f)+RECEPTIVE_FIELD,) or y.shape != (int(f),)
               for c,f,w,x,y in zip(channels,frames,weights,inputs,targets)):
            raise ValueError("Invalid native CPU MSE shapes")
        outputs = [np.empty_like(w) for w in weights]
        ptrs = lambda arrays: np.asarray([a.ctypes.data for a in arrays], np.uintp)
        self.lib.check(self.lib.symbols["pnam_cpu_pool_mse"](
            self.handle, channels, frames, scales, int(activation == "Fasttanh"),
            ptrs(weights), ptrs(inputs), ptrs(targets), ptrs(outputs), len(weights), multiplier),
            "native CPU MSE tasks")
        return outputs

    def loss(self, predictions, targets, coefficients, spectral_states, spectral_convergence):
        """Native waveform and batch-wide MRSTFT loss; legacy backends return None."""
        if not self.lib.has("pnam_cpu_pool_loss"):
            return None
        pred, target, coeff = [np.ascontiguousarray(v, np.float32)
                               for v in (predictions, targets, coefficients)]
        if pred.ndim != 2 or pred.shape != target.shape or coeff.shape != (len(pred), 8):
            raise ValueError("Invalid native CPU loss shape")
        if np.any(coeff[:,3]):
            if spectral_states is None or len(spectral_states) < len(pred) or not all(
                    isinstance(state, CpugradSpectralState) and state.lib is self.lib and state.samples == pred.shape[1]
                    for state in spectral_states[:len(pred)]):
                return None
            states = np.asarray([state.handle for state in spectral_states[:len(pred)]], np.uintp)
        else:
            states = np.zeros(len(pred), np.uintp)
        grad = np.empty_like(pred)
        self.lib.check(self.lib.symbols["pnam_cpu_pool_loss"](
            self.handle, pred.ravel(), target.ravel(), coeff.ravel(), len(pred), pred.shape[1],
            states, int(spectral_convergence), grad.ravel()), "native CPU loss")
        return grad

    def close(self):
        if getattr(self, "handle", None):
            self.lib.symbols["pnam_cpu_pool_destroy"](self.handle)
            self.handle = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


class CpugradSpectralCache:
    """Bounded cache shared by cpugrad CPU MRSTFT states, when exported."""

    def __init__(self, budget, *, library=None):
        self.handle = None
        self.lib = library if library is not None else _library()
        if budget <= 0 or not self.lib.has("mrstft_cache_create"):
            return
        self.handle = self.lib.symbols["mrstft_cache_create"](int(budget))

    def attach(self, spectral):
        if self.handle and self.lib.has("mrstft_set_cache"):
            self.lib.symbols["mrstft_set_cache"](spectral.handle, self.handle)

    def stats(self):
        if not self.handle or not self.lib.has("mrstft_cache_stats"):
            return dict(hits=0, misses=0, bytes=0, entries=0)
        out = (ctypes.c_size_t * 4)()
        self.lib.symbols["mrstft_cache_stats"](self.handle, out)
        return dict(zip(("hits", "misses", "bytes", "entries"), out))

    def close(self):
        if getattr(self, "handle", None):
            self.lib.symbols["mrstft_cache_destroy"](self.handle)
            self.handle = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


class CpugradSpectralState:
    """One window's CPU MRSTFT state; contract of fast_cpu_model.Spectral.

    ``residual`` is enabled only when explicitly requested (the checkbox);
    when requested but the DSO cannot enable it, ``self.residual`` stays
    False and the caller reports/refuses instead of silently changing
    the objective.
    """

    RESOLUTIONS = 3
    backend = "cpugrad"

    def __init__(self, samples, fast=False, floor_dbfs=-300.0, cache=None,
                 residual=False, *, library=None):
        self.samples = samples
        self.lib = lib = library if library is not None else _library()
        lib.require(_CPU_MRSTFT_REQUIRED, "CPU MRSTFT")
        if floor_dbfs > -300.0:
            if not lib.has("mrstft_create_floor"):
                raise CpugradUnavailable(
                    "cpugrad library lacks mrstft_create_floor for the MRSTFT soft floor")
            self.handle = lib.symbols["mrstft_create_floor"](
                samples, int(fast), float(floor_dbfs))
        else:
            self.handle = lib.symbols["mrstft_create"](samples, int(fast))
        if not self.handle:
            lib.fail("cpugrad CPU MRSTFT creation")
        self.residual = False
        if residual and lib.has("mrstft_enable_residual"):
            self.residual = lib.symbols["mrstft_enable_residual"](self.handle) == 0
        self.counts = np.array(
            [lib.symbols["mrstft_count"](self.handle, r)
             for r in range(self.RESOLUTIONS)], np.float64)
        if cache is not None:
            cache.attach(self)

    def close(self):
        if getattr(self, "handle", None):
            self.lib.symbols["mrstft_destroy"](self.handle)
            self.handle = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def forward(self, pred, target):
        pred, target = [np.ascontiguousarray(v, np.float32) for v in (pred, target)]
        if pred.shape != (self.samples,) or target.shape != (self.samples,):
            raise ValueError("Invalid native MRSTFT window shape")
        sums = np.empty(2 * self.RESOLUTIONS, np.float64)
        if self.lib.symbols["mrstft_forward"](self.handle, pred, target, sums):
            self.lib.fail("cpugrad CPU MRSTFT forward")
        return sums

    def backward(self, norms, sizes, grad):
        if self.lib.symbols["mrstft_backward"](self.handle, norms, sizes, grad):
            self.lib.fail("cpugrad CPU MRSTFT backward")


def adam_update():
    """The cpugrad ``adam_update`` callable, or None when not exported."""
    if not available():
        return None
    try:
        lib = _library()
    except CpugradUnavailable:
        return None
    return lib.symbols.get("adam_update")

