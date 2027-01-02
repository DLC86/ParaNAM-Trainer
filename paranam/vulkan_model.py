"""Experimental Vulkan engine for the Fast CPU A2 worker. No torch dependency.

The native library (packaging/build_vulkan_a2.py) runs the A2 forward and backward of a whole batch of
windows on a Vulkan GPU, with the weight layout of the Fast CPU library. The worker keeps everything
else (conditioner, losses, MRSTFT, Adam, checkpoints) unchanged.
"""
from concurrent.futures import ThreadPoolExecutor
import ctypes
import os
from pathlib import Path
import sys

import numpy as np

RECEPTIVE_FIELD = 6346
CHANNELS = (3, 8)  # Lite, Full (same order as the Fast CPU kernels)


def library_path():
    filename = {"win32": "paranam_vulkan_a2.dll", "darwin": "libparanam_vulkan_a2.dylib"}.get(
        sys.platform, "libparanam_vulkan_a2.so")
    override = os.environ.get("PARANAM_VULKAN_LIBRARY")
    return Path(override) if override else Path(__file__).with_name(filename)


def training_device_supported():
    return sys.platform in ("win32", "darwin") or sys.platform.startswith("linux")


def training_device_available():
    from .fast_cpu_model import available as native_available

    return training_device_supported() and available() and native_available()


def mac_driver_available(device):
    # Cheap UI check only: actual GPU initialization is done by the worker.
    if sys.platform != "darwin" or not training_device_available():
        return False
    from . import vulkan_driver
    if device == "kosmickrisp" and not vulkan_driver.supports_kosmickrisp():
        return False
    if device not in vulkan_driver.NAMES:
        return False
    try:
        return device in vulkan_driver.manifests()
    except (OSError, ValueError, RuntimeError, KeyError):
        return False


def available():
    return library_path().is_file()


_lib = None
_driver = None  # Selected macOS ICD, also used when native driver information is absent.


def _library():
    global _lib, _driver
    if _lib is None:
        lib = ctypes.CDLL(str(library_path().resolve()))
        handle = ctypes.c_void_p
        array = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
        lib.vk_a2_create.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float]
        lib.vk_a2_create.restype = handle
        if hasattr(lib, "vk_a2_create_activation"):
            lib.vk_a2_create_activation.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_int]
            lib.vk_a2_create_activation.restype = handle
        lib.vk_a2_error.argtypes = []
        lib.vk_a2_error.restype = ctypes.c_char_p
        lib.vk_a2_device_name.argtypes = [handle]
        lib.vk_a2_device_name.restype = ctypes.c_char_p
        lib.vk_a2_destroy.argtypes = [handle]
        lib.vk_a2_destroy.restype = None
        lib.vk_a2_count.argtypes = lib.vk_a2_input_length.argtypes = [handle]
        lib.vk_a2_count.restype = lib.vk_a2_input_length.restype = ctypes.c_size_t
        lib.vk_a2_forward.argtypes = [handle, array, array, array]
        lib.vk_a2_backward.argtypes = [handle, array, array]
        if hasattr(lib, "vk_a2_backward_sum"):
            lib.vk_a2_backward_sum.argtypes = [handle, array, array]
            lib.vk_a2_backward_sum.restype = ctypes.c_int
        lib.vk_a2_gpu_ms.argtypes = [handle, np.ctypeslib.ndpointer(np.float64)]
        lib.vk_a2_gpu_ms.restype = None
        if hasattr(lib, "vk_a2_step"):  # whole training steps in one submission
            lib.vk_a2_create_step.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
                                              ctypes.c_int, ctypes.c_float]
            lib.vk_a2_create_step.restype = handle
            lib.vk_a2_step.argtypes = [handle, array, array, array, array, array]
            if hasattr(lib, "vk_a2_step_shared"):
                lib.vk_a2_step_shared.argtypes = lib.vk_a2_step.argtypes
                lib.vk_a2_step_shared.restype = ctypes.c_int
                lib.vk_a2_shared_weights.argtypes = [handle]
                lib.vk_a2_shared_weights.restype = ctypes.c_int
            lib.vk_a2_step_ms.argtypes = [handle]
            lib.vk_a2_step_ms.restype = ctypes.c_double
        if hasattr(lib, "vk_a2_enable_prefetch"):
            lib.vk_a2_enable_prefetch.argtypes = [handle]
            lib.vk_a2_prefetch.argtypes = [handle, ctypes.c_int, array, array]
            lib.vk_a2_select_prefetch.argtypes = [handle, ctypes.c_int]
            for name in ("vk_a2_enable_prefetch", "vk_a2_prefetch", "vk_a2_select_prefetch"):
                getattr(lib, name).restype = ctypes.c_int
        if hasattr(lib, "vk_a2_create_split_step"):
            lib.vk_a2_create_split_step.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                                    ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_float]
            lib.vk_a2_create_split_step.restype = handle
            lib.vk_a2_step_partial_sizes.argtypes = [handle, np.ctypeslib.ndpointer(np.uintp)]
            lib.vk_a2_step_partial_sizes.restype = None
            lib.vk_a2_step_partials.argtypes = [handle, array, array, array, array, array]
            lib.vk_a2_step_partials.restype = ctypes.c_int
            lib.vk_a2_step_finish.argtypes = [handle, array, array]
            lib.vk_a2_step_finish.restype = ctypes.c_int
            if hasattr(lib, "vk_a2_step_partials_shared"):
                lib.vk_a2_step_partials_shared.argtypes = lib.vk_a2_step_partials.argtypes
                lib.vk_a2_step_partials_shared.restype = ctypes.c_int
                lib.vk_a2_step_finish_shared.argtypes = lib.vk_a2_step_finish.argtypes
                lib.vk_a2_step_finish_shared.restype = ctypes.c_int
        if hasattr(lib, "vk_a2_create_resident_step"):
            lib.vk_a2_create_resident_step.argtypes = [ctypes.c_int]*5 + [
                ctypes.c_float, ctypes.c_int, ctypes.c_float, ctypes.c_uint64]
            lib.vk_a2_create_resident_step.restype = handle
            uints = np.ctypeslib.ndpointer(np.uint32, flags="C_CONTIGUOUS")
            lib.vk_a2_resident_step.argtypes = [handle, array, uints, array, array]
            if hasattr(lib, "vk_a2_resident_step_shared"):
                lib.vk_a2_resident_step_shared.argtypes = lib.vk_a2_resident_step.argtypes
                lib.vk_a2_resident_step_shared.restype = ctypes.c_int
            if hasattr(lib, "vk_a2_create_shared_resident_step"):
                lib.vk_a2_create_shared_resident_step.argtypes = [handle] + lib.vk_a2_create_resident_step.argtypes
                lib.vk_a2_create_shared_resident_step.restype = handle
                lib.vk_a2_shares_audio.argtypes = [handle, handle]
                lib.vk_a2_shares_audio.restype = ctypes.c_int
            lib.vk_a2_set_data.argtypes = [handle, np.ctypeslib.ndpointer(np.uint16, flags="C_CONTIGUOUS"), ctypes.c_uint64]
        if hasattr(lib, "vk_a2_set_data_f32"):
            lib.vk_a2_set_data_f32.argtypes = [handle, array, ctypes.c_uint64]
            lib.vk_a2_set_data_f32.restype = ctypes.c_int
        if hasattr(lib, "vk_a2_audio_budget"):
            for fn in (lib.vk_a2_audio_budget, lib.vk_a2_engine_bytes, lib.vk_a2_audio_range):
                fn.argtypes = [handle]
                fn.restype = ctypes.c_uint64
        if hasattr(lib, "vk_a2_residual_enabled"):
            lib.vk_a2_residual_enabled.argtypes = [handle]
            lib.vk_mrstft_residual_enabled.argtypes = [handle]
            lib.vk_a2_residual_enabled.restype = lib.vk_mrstft_residual_enabled.restype = ctypes.c_int
            lib.vk_a2_prepare_resident_spectra.argtypes = [handle, array]
            lib.vk_a2_prepare_resident_spectra.restype = ctypes.c_int
            if hasattr(lib, "vk_a2_prepare_resident_spectra_cached"):
                uints = np.ctypeslib.ndpointer(np.uint32, flags="C_CONTIGUOUS")
                lib.vk_a2_prepare_resident_spectra_cached.argtypes = [handle, uints, ctypes.c_uint32]
                lib.vk_a2_prepare_resident_spectra_cached.restype = ctypes.c_int
                lib.vk_a2_prepare_resident_spectra_indexed.argtypes = [handle, array, uints, ctypes.c_uint32]
                lib.vk_a2_prepare_resident_spectra_indexed.restype = ctypes.c_int
        if hasattr(lib, "vk_mrstft_cache_counters"):
            lib.vk_mrstft_cache_counters.argtypes = [handle, np.ctypeslib.ndpointer(np.uint64, flags="C_CONTIGUOUS")]
            lib.vk_mrstft_cache_counters.restype = None
        lib.vk_mrstft_create.argtypes = [ctypes.c_int, ctypes.c_int]
        lib.vk_mrstft_create.restype = handle
        if hasattr(lib, "vk_mrstft_create_floor"):
            lib.vk_mrstft_create_floor.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float]
            lib.vk_mrstft_create_floor.restype = handle
        lib.vk_mrstft_destroy.argtypes = [handle]
        lib.vk_mrstft_destroy.restype = None
        lib.vk_mrstft_gradient.argtypes = [handle, array, array, array]
        lib.vk_mrstft_gpu_ms.argtypes = [handle]
        lib.vk_mrstft_gpu_ms.restype = ctypes.c_double
        if hasattr(lib, "vk_a2_waveform"):
            lib.vk_a2_waveform.argtypes = [handle, array, array, array, array, array]
            lib.vk_a2_waveform.restype = ctypes.c_int
        if hasattr(lib, "vk_a2_mse_masked"):
            lib.vk_a2_mse_masked.argtypes = [handle, array, array, array, ctypes.c_float, ctypes.c_int, array]
            lib.vk_a2_mse_masked.restype = ctypes.c_int
        if hasattr(lib, "vk_a2_create_mse_ir"):
            lib.vk_a2_create_mse_ir.argtypes = [ctypes.c_int]*4 + [ctypes.c_float, ctypes.c_int, ctypes.c_int]
            lib.vk_a2_create_mse_ir.restype = handle
        if hasattr(lib, "vk_a2_mse"):
            lib.vk_a2_mse.argtypes = [handle, array, array, array, ctypes.c_float, array]
            lib.vk_a2_mse.restype = ctypes.c_int
            lib.vk_a2_mse_ms.argtypes = [handle]
            lib.vk_a2_mse_ms.restype = ctypes.c_double
        if hasattr(lib, "vk_a2_kernel_config"):
            lib.vk_a2_kernel_config.argtypes = [handle, np.ctypeslib.ndpointer(np.int32)]
            lib.vk_a2_kernel_config.restype = None
        for name in ("vk_a2_forward_wg", "vk_a2_weight_vec4", "vk_a2_hierarchical_reduce", "vk_a2_ir_fft_size",
                     "vk_a2_mrstft_wg", "vk_mrstft_wg", "vk_a2_wgrad_shared", "vk_a2_adaptive_chunks", "vk_a2_precision_check", "vk_a2_device_group_size"):
            if hasattr(lib, name):
                fn = getattr(lib, name)
                fn.argtypes = [handle]
                fn.restype = ctypes.c_uint32
        for name in ("dx_wg","dpre_wg","wgrad_tree","tile_rows","tap_group","scoped_forward",
                     "coop_direct","coop_dx_cache","uniform_weights","activation_vec","gradient_vec","fused_gather","lazy_timing","target_index","mrstft_wg_2048",
                     "mrstft_wg_512","ola_wg","fused_ola", "defer_wgrad", "compact_partials", "shared_weights", "dual_queue", "scoped_backward", "dx_slide"):
            fn = getattr(lib,"vk_a2_"+name,None)
            if fn is not None:
                fn.argtypes = [handle]
                fn.restype = ctypes.c_int
        for name in ("vk_a2_precision_output_error", "vk_a2_precision_gradient_error"):
            if hasattr(lib, name):
                fn = getattr(lib, name)
                fn.argtypes = [handle]
                fn.restype = ctypes.c_double
        if hasattr(lib, "vk_a2_precision_flags"):
            lib.vk_a2_precision_flags.argtypes = [handle]
            lib.vk_a2_precision_flags.restype = ctypes.c_uint32
        if hasattr(lib, "vk_a2_device_driver"):
            lib.vk_a2_device_driver.argtypes = [handle]
            lib.vk_a2_device_driver.restype = ctypes.c_char_p
        if hasattr(lib, "vk_a2_create_on"):  # several devices (libraries built since the batch split)
            lib.vk_a2_create_on.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float]
            lib.vk_a2_create_on.restype = handle
            lib.vk_mrstft_create_on.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
            lib.vk_mrstft_create_on.restype = handle
            lib.vk_mrstft_partial_sizes.argtypes = [handle, np.ctypeslib.ndpointer(np.uintp)]
            lib.vk_mrstft_partial_sizes.restype = None
            lib.vk_mrstft_partials.argtypes = [handle, array, array, array]
            lib.vk_mrstft_finish.argtypes = [handle, array, array]
        if sys.platform == "darwin":
            from . import vulkan_driver

            def starts():
                # Driver selection must not fail just because optional 16-bit
                # storage is unavailable. Test the default FP32 engine first.
                keys = ("PARANAM_VULKAN_FP16", "PARANAM_VULKAN_PACKED")
                previous = {key: os.environ.get(key) for key in keys}
                try:
                    os.environ.update(dict.fromkeys(keys, "0"))
                    engine = lib.vk_a2_create(CHANNELS[0], 64, 1, .01)
                    if engine:
                        lib.vk_a2_destroy(engine)
                    return bool(engine)
                finally:
                    for key, value in previous.items():
                        if value is None:
                            os.environ.pop(key, None)
                        else:
                            os.environ[key] = value

            _driver = vulkan_driver.select(starts)
        _lib = lib
    return _lib


def resident_sample_count(lib, data):
    """Native ABI: bit 32 selects FP32; old libraries support FP16 only."""
    if data is None:
        return 0
    if not 0 < data.size < (1 << 32) or not data.flags.c_contiguous:
        raise ValueError("Invalid resident audio buffer")
    if data.dtype == np.float16:
        return data.size
    if data.dtype == np.float32:
        if not hasattr(lib, "vk_a2_set_data_f32"):
            raise RuntimeError("Rebuild Vulkan library for FP32 resident audio")
        return data.size | (1 << 32)
    raise ValueError("Resident audio must be FP16 or FP32")


def upload_resident_audio(lib, handle, data):
    if data.dtype == np.float32:
        return lib.vk_a2_set_data_f32(handle, data, data.size)
    return lib.vk_a2_set_data(handle, data.view(np.uint16), data.size)


def resident_audio_dtype(pair):
    # Use FP16 only when all active replicas actually use 16-bit storage;
    # if a driver falls back to FP32, audio must not be silently quantized.
    engines = [e for side in pair.active_sides for e in pair._side_engines(side)]
    return np.dtype(np.float16 if engines and all((e.precision_flags or 0) & 4 for e in engines)
                    else np.float32)


def resident_audio_budget(pair):
    """Bytes for one shared cache on every selected GPU, including headroom
    for new acoustic/conditioner engines while the old engines are alive."""
    budgets = []
    for i in range(len(pair.devices) if pair.devices else 1):
        engines = [pair._side_engines(side)[i] for side in pair.active_sides]
        if not all(hasattr(e.lib, "vk_a2_audio_budget") for e in engines):
            # No trustworthy capacity query: prefer streaming with old libraries.
            return 0
        available = min(e.lib.vk_a2_audio_budget(e.handle) for e in engines)
        # New replicas coexist with the old ones. Include optimizer/cache/staging
        # overhead in addition to the current measured arena sizes.
        replacement = sum(e.lib.vk_a2_engine_bytes(e.handle) for e in engines)
        budgets.append(min(max(0, available - replacement - (64 << 20)),
                           min(e.lib.vk_a2_audio_range(e.handle) for e in engines)))
    return min(budgets, default=0)


def prepare_resident_spectra(engine, offsets):
    """Use exactly the FP16 or FP32 targets uploaded to the resident audio buffer.

    Retain the shared NumPy allocation only while the experimental cache is active.
    The native LRU uploads only misses; the usual GPU gather remains unchanged.
    """
    if not engine.residual_enabled or engine.spectral_data is None:
        return
    offsets = np.asarray(offsets, dtype=np.uint32)
    starts = offsets[:, 1].astype(np.int64)
    if np.any(starts + engine.frames > engine.spectral_data.size):
        raise ValueError("Vulkan target window outside resident audio")
    # Joined acoustic geometry still has independent original loss rows.
    # An offset is stable within an immutable resident allocation; native
    # upload revision invalidates it for all peers on a new upload.
    indexed = hasattr(engine.lib, "vk_a2_prepare_resident_spectra_cached")
    if indexed:
        segments = getattr(engine, "loss_segments", 1)
        loss_frames = engine.frames // segments
        ids = np.ascontiguousarray((starts[:,None] +
                np.arange(segments, dtype=np.int64)[None,:]*loss_frames).ravel(), dtype=np.uint32)
        status = engine.lib.vk_a2_prepare_resident_spectra_cached(engine.handle, ids, ids.size)
        if status == 1:
            return
        if status < 0:
            raise RuntimeError(f"Vulkan target spectra failed: {engine.lib.vk_a2_error().decode(errors='replace')}")
    targets = np.ascontiguousarray(
        np.stack([engine.spectral_data[i:i+engine.frames] for i in starts]), dtype=np.float32)
    status = (engine.lib.vk_a2_prepare_resident_spectra_indexed(engine.handle, targets, ids, ids.size)
              if indexed else engine.lib.vk_a2_prepare_resident_spectra(engine.handle, targets))
    if status:
        raise RuntimeError(f"Vulkan target spectra failed: {engine.lib.vk_a2_error().decode(errors='replace')}")


def shared_weights_enabled():
    """One weight vector uploaded once per fused step (W.stride=0) instead of
    replicated per window. Numerically identical; PARANAM_VULKAN_SHARED_WEIGHTS=0
    restores the replicated upload for A/B measurement."""
    return os.environ.get("PARANAM_VULKAN_SHARED_WEIGHTS", "1") != "0"


def enable_batch_uploads(engines):
    """Allocate transfer slots only after all training/audio arenas are ready."""
    enabled = 0
    for engine in engines:
        result = engine.lib.vk_a2_enable_prefetch(engine.handle) if hasattr(engine.lib, "vk_a2_enable_prefetch") else 0
        engine.batch_upload_enabled = result == 1
        enabled += int(engine.batch_upload_enabled)
    return enabled


def disable_batch_uploads(engines):
    for engine in engines:
        if getattr(engine,"batch_upload_enabled",False):
            if hasattr(engine.lib,"vk_a2_disable_prefetch"):
                engine.lib.vk_a2_disable_prefetch.argtypes=[ctypes.c_void_p]
                if engine.lib.vk_a2_disable_prefetch(engine.handle):
                    raise RuntimeError("Unable to retire Vulkan transfer slots")
            engine.batch_upload_enabled=False


def prefetch_batch_uploads(parts, bounds, samples, targets, slot):
    """The producer owns this slot until its future publishes the upload tickets."""
    tickets = []
    for side in parts:
        for i, engine in enumerate(side or ()):
            if not getattr(engine, "batch_upload_enabled", False):
                continue
            cut = slice(*bounds[i])
            x = np.ascontiguousarray(samples[cut], np.float32)
            y = np.ascontiguousarray(targets[cut], np.float32)
            if x.shape != (engine.batch, engine.frames + RECEPTIVE_FIELD) or y.shape != (engine.batch, engine.frames):
                continue
            result = engine.lib.vk_a2_prefetch(engine.handle, slot, x, y)
            if result == 1:
                tickets.append((engine, slot))
            elif result < 0:
                raise RuntimeError(f"Vulkan batch upload failed: {engine.lib.vk_a2_error().decode(errors='replace')}")
    return tickets


def select_batch_uploads(tickets):
    for engine, slot in tickets:
        if engine.lib.vk_a2_select_prefetch(engine.handle, slot):
            raise RuntimeError("Invalid Vulkan prefetch slot")


class VulkanA2:
    """One A2 network for a fixed batch (3/8 channels; 16 for experimental forward/backward)."""

    def __init__(self, channels, frames, batch, scale, device=None, activation="LeakyReLU", single_submit=False,
                 floor_dbfs=-300.0, total=None, data=None, peer=None, ir_taps=0):
        self.lib = lib = _library()
        self.frames, self.batch, self.total = frames, batch, total or batch
        if activation not in ("LeakyReLU", "Fasttanh"):
            raise ValueError(f"Unsupported acoustic activation: {activation!r}")
        self.ir_taps = ir_taps if hasattr(lib, "vk_a2_create_mse_ir") else 0
        if self.ir_taps:
            if single_submit or data is not None:
                raise ValueError("IR MSE requires a non-spectral acoustic engine")
            self.handle = lib.vk_a2_create_mse_ir(-1 if device is None else device, channels, frames,
                                                  batch, scale, activation == "Fasttanh", ir_taps)
        elif data is not None:
            if not single_submit or not hasattr(lib, "vk_a2_create_resident_step"):
                raise RuntimeError("Rebuild Vulkan library for resident audio")
            args = (-1 if device is None else device, channels, frames, batch, self.total, scale,
                    activation == "Fasttanh", floor_dbfs, resident_sample_count(lib, data))
            if peer is not None:
                if not hasattr(lib, "vk_a2_create_shared_resident_step"):
                    raise RuntimeError("Rebuild Vulkan library for shared resident audio")
                self.handle = lib.vk_a2_create_shared_resident_step(peer.handle, *args)
            else:
                self.handle = lib.vk_a2_create_resident_step(*args)
        elif single_submit and self.total != batch:
            self.handle = lib.vk_a2_create_split_step(-1 if device is None else device, channels, frames,
                                                      batch, self.total, scale, activation == "Fasttanh", floor_dbfs)
        elif single_submit:
            self.handle = lib.vk_a2_create_step(-1 if device is None else device, channels, frames, batch, scale,
                                                activation == "Fasttanh", floor_dbfs)
        elif activation == "Fasttanh":
            if not hasattr(lib, "vk_a2_create_activation"):
                raise RuntimeError("The Vulkan library must be rebuilt for FastTanh")
            self.handle = lib.vk_a2_create_activation(-1 if device is None else device, channels, frames, batch, scale, 1)
        else:
            self.handle = (lib.vk_a2_create(channels, frames, batch, scale) if device is None
                           else _require_devices(lib).vk_a2_create_on(device, channels, frames, batch, scale))
        if not self.handle:
            raise RuntimeError(f"Vulkan A2 engine unavailable: {lib.vk_a2_error().decode(errors='replace')}")
        if data is not None and peer is None and upload_resident_audio(lib, self.handle, data):
            raise RuntimeError(f"Vulkan training audio upload failed: {lib.vk_a2_error().decode(errors='replace')}")
        self.residual_enabled = bool(hasattr(lib, "vk_a2_residual_enabled") and lib.vk_a2_residual_enabled(self.handle))
        self.shared_weights = bool(hasattr(lib, "vk_a2_shared_weights") and lib.vk_a2_shared_weights(self.handle))
        self.spectral_data = data if self.residual_enabled else None
        self.precision_flags = (lib.vk_a2_precision_flags(self.handle)
                                if hasattr(lib, "vk_a2_precision_flags") else None)
        self.count = lib.vk_a2_count(self.handle)
        if lib.vk_a2_input_length(self.handle) != frames + RECEPTIVE_FIELD:
            raise RuntimeError("Vulkan A2 receptive field differs from the Fast CPU kernels")
        self.device = lib.vk_a2_device_name(self.handle).decode(errors="replace")
        self.driver = (lib.vk_a2_device_driver(self.handle).decode(errors="replace")
                       if hasattr(lib, "vk_a2_device_driver") else "")
        if _driver and _driver.lower() not in self.driver.lower():
            self.driver = f"{_driver}: {self.driver}" if self.driver else _driver

    def __del__(self):
        if getattr(self, "handle", None):
            self.lib.vk_a2_destroy(self.handle)

    def forward(self, weights, inputs):
        """weights: (batch, count); inputs: (batch, frames + 6346). Returns (batch, frames)."""
        output = np.empty((self.batch, self.frames), np.float32)
        if self.lib.vk_a2_forward(self.handle, weights, inputs, output):
            raise RuntimeError(f"Vulkan A2 forward failed: {self.lib.vk_a2_error().decode(errors='replace')}")
        return output

    def backward(self, error):
        """error: (batch, frames), dLoss/dOutput of the last forward. Returns (batch, count)."""
        result = np.empty((self.batch, self.count), np.float32)
        if self.lib.vk_a2_backward(self.handle, error, result):
            raise RuntimeError(f"Vulkan A2 backward failed: {self.lib.vk_a2_error().decode(errors='replace')}")
        return result

    def backward_sum(self, error):
        """Reduce the whole batch gradient on the device when available."""
        if not hasattr(self.lib, "vk_a2_backward_sum"):
            return np.sum(self.backward(error), axis=0)
        result = np.empty(self.count, np.float32)
        if self.lib.vk_a2_backward_sum(self.handle, error, result):
            raise RuntimeError(f"Vulkan A2 summed backward failed: {self.lib.vk_a2_error().decode(errors='replace')}")
        return result

    def mse(self, weights, inputs, targets, factor, active=None):
        weights = np.ascontiguousarray(weights, np.float32)
        inputs = np.ascontiguousarray(inputs, np.float32)
        targets = np.ascontiguousarray(targets, np.float32)
        tail = max(0, self.ir_taps-1)
        if (weights.shape != (self.count+tail,) or inputs.shape != (self.batch, self.frames + RECEPTIVE_FIELD)
                or targets.shape != (self.batch, self.frames-tail)):
            raise ValueError("Vulkan MSE shape mismatch")
        result = np.empty(self.count+tail, np.float32)
        active = self.batch if active is None else active
        if hasattr(self.lib, "vk_a2_mse_masked"):
            failed = self.lib.vk_a2_mse_masked(self.handle, weights, inputs, targets, factor, active, result)
        elif active == self.batch and not tail:
            failed = self.lib.vk_a2_mse(self.handle, weights, inputs, targets, factor, result)
        else:
            raise RuntimeError("Rebuild Vulkan library for masked MSE")
        if failed:
            raise RuntimeError(f"Vulkan MSE failed: {self.lib.vk_a2_error().decode(errors='replace')}")
        return result

    def waveform(self, weights, inputs, targets, coefficients):
        weights, inputs, targets, coefficients = [np.ascontiguousarray(v,np.float32)
                                                  for v in (weights,inputs,targets,coefficients)]
        if (self.ir_taps or weights.shape != (self.count,) or
                inputs.shape != (self.batch,self.frames+RECEPTIVE_FIELD) or
                targets.shape != (self.batch,self.frames) or coefficients.shape != (self.batch,8)):
            raise ValueError("Vulkan waveform shape mismatch")
        result = np.empty(self.count,np.float32)
        if self.lib.vk_a2_waveform(self.handle,weights,inputs,targets,coefficients,result):
            raise RuntimeError(f"Vulkan waveform failed: {self.lib.vk_a2_error().decode(errors='replace')}")
        return result

    def step(self, weights, inputs, target, coefficients):
        """forward(), the loss gradient and backward() in one submission (engines made with single_submit);
        coefficients: (batch, 8), see vk_a2_step. All windows must have the same weights; returns their summed
        gradient, (count,)."""
        target = np.ascontiguousarray(target, np.float32)
        coefficients = np.ascontiguousarray(coefficients, np.float32)
        if target.shape != (self.batch, self.frames) or coefficients.shape != (self.batch, 8):
            raise ValueError("Vulkan A2 step batch shape mismatch")
        weights = np.ascontiguousarray(weights, np.float32)
        shared = weights.ndim == 1
        if shared and not (self.shared_weights and shared_weights_enabled()):
            weights = np.repeat(weights[None, :], self.batch, axis=0)
            shared = False
        if weights.shape != ((self.count,) if shared else (self.batch, self.count)):
            raise ValueError("Vulkan A2 step weights shape mismatch")
        result = np.empty(self.count, np.float32)
        fn = self.lib.vk_a2_step_shared if shared else self.lib.vk_a2_step
        if fn(self.handle, weights, inputs, target, coefficients, result):
            raise RuntimeError(f"Vulkan A2 step failed: {self.lib.vk_a2_error().decode(errors='replace')}")
        return result

    def resident_step(self, weights, offsets, coefficients):
        weights = np.ascontiguousarray(weights, np.float32)
        offsets = np.ascontiguousarray(offsets, np.uint32)
        coefficients = np.ascontiguousarray(coefficients, np.float32)
        shared = weights.ndim == 1
        if shared and not (self.shared_weights and shared_weights_enabled()):
            weights = np.repeat(weights[None, :], self.batch, axis=0)
            shared = False
        if weights.shape != ((self.count,) if shared else (self.batch, self.count)) or offsets.shape != (self.batch, 2) or coefficients.shape != (self.batch, 8):
            raise ValueError("Vulkan resident step batch shape mismatch")
        sizes = self.step_partial_sizes() if self.total != self.batch else None
        result = np.empty(self.batch*sum(sizes) if sizes else self.count, np.float32)
        self._shared_partials = shared  # split finish must match the partials' weight stride
        prepare_resident_spectra(self, offsets)
        fn = self.lib.vk_a2_resident_step_shared if shared else self.lib.vk_a2_resident_step
        if fn(self.handle, weights, offsets, coefficients, result):
            raise RuntimeError(f"Vulkan resident step failed: {self.lib.vk_a2_error().decode(errors='replace')}")
        if sizes:
            bounds = np.cumsum([0] + [self.batch*n for n in sizes])
            return [result[a:b].reshape(self.batch, n) for a, b, n in zip(bounds, bounds[1:], sizes)]
        return result

    def step_partial_sizes(self):
        sizes = np.zeros(3, np.uintp)
        self.lib.vk_a2_step_partial_sizes(self.handle, sizes)
        return [int(n) for n in sizes]

    def step_partials(self, weights, inputs, target, coefficients):
        """Forward and local MRSTFT partials; weights and activation state remain on this device."""
        weights = np.ascontiguousarray(weights, np.float32)
        inputs = np.ascontiguousarray(inputs, np.float32)
        target = np.ascontiguousarray(target, np.float32)
        coefficients = np.ascontiguousarray(coefficients, np.float32)
        shared = weights.ndim == 1
        if shared and not (self.shared_weights and shared_weights_enabled()):
            weights = np.repeat(weights[None, :], self.batch, axis=0)
            shared = False
        if (weights.shape != ((self.count,) if shared else (self.batch, self.count))
                or inputs.shape != (self.batch, self.frames + RECEPTIVE_FIELD)
                or target.shape != (self.batch, self.frames)
                or coefficients.shape != (self.batch, 8)):
            raise ValueError("Vulkan split step batch shape mismatch")
        self._shared_partials = shared
        sizes = self.step_partial_sizes()
        result = np.empty(self.batch * sum(sizes), np.float32)
        fn = self.lib.vk_a2_step_partials_shared if shared else self.lib.vk_a2_step_partials
        if fn(self.handle, weights, inputs, target, coefficients, result):
            raise RuntimeError(f"Vulkan split step failed: {self.lib.vk_a2_error().decode(errors='replace')}")
        bounds = np.cumsum([0] + [self.batch * n for n in sizes])
        return [result[a:b].reshape(self.batch, n) for a, b, n in zip(bounds, bounds[1:], sizes)]

    def step_finish(self, whole):
        """Global MRSTFT norms, waveform loss and backward; return the local summed weight gradient."""
        sizes = self.step_partial_sizes()
        if len(whole) != len(sizes) or any(p.shape != (self.total, n) for p, n in zip(whole, sizes)):
            raise ValueError("Vulkan split step needs the whole batch partials in order")
        flat = np.ascontiguousarray(np.concatenate([p.ravel() for p in whole]), np.float32)
        result = np.empty(self.count, np.float32)
        fn = (self.lib.vk_a2_step_finish_shared if getattr(self, "_shared_partials", False)
              else self.lib.vk_a2_step_finish)
        if fn(self.handle, flat, result):
            raise RuntimeError(f"Vulkan split step failed: {self.lib.vk_a2_error().decode(errors='replace')}")
        return result

    def step_ms(self):
        return self.lib.vk_a2_step_ms(self.handle)

    def kernel_config(self):
        return native_kernel_config(self)

    def precision_errors(self):
        """Native self-check errors, including rejected arithmetic candidates."""
        import math
        errors = {}
        for key in ("output", "gradient"):
            fn = getattr(self.lib, "vk_a2_precision_"+key+"_error", None)
            value = float(fn(self.handle)) if fn is not None else float("nan")
            errors[key] = value if math.isfinite(value) else None
        return errors

    def gpu_ms(self):
        out = np.zeros(2)
        self.lib.vk_a2_gpu_ms(self.handle, out)
        return out


def physical_engine(engine):
    # Engines without the native capability report (including test doubles
    # and older libraries) must not be treated as physical GPUs.
    fn = getattr(getattr(engine, "lib", None), "vk_a2_physical_gpu", None)
    if fn is None:
        return False
    fn.argtypes = [ctypes.c_void_p]
    fn.restype = ctypes.c_int
    return bool(fn(engine.handle))


def native_kernel_config(self):
    """Actual native choices, including the per-layer backward chunk sizes."""
    if not hasattr(self.lib, "vk_a2_kernel_config"):
        return None
    out = np.empty(27, np.int32)
    self.lib.vk_a2_kernel_config(self.handle, out)
    result = dict(split=bool(out[0]), tiled=bool(out[1]), weight_layout=bool(out[2]),
                  layer_samples=out[3:26].tolist(), head_samples=int(out[26]))
    for field in ("forward_wg", "weight_vec4", "hierarchical_reduce", "ir_fft_size", "mrstft_wg", "wgrad_shared", "adaptive_chunks", "precision_check", "device_group_size", "dx_wg", "dpre_wg", "wgrad_tree", "tile_rows", "tap_group", "scoped_forward", "coop_direct", "coop_dx_cache", "uniform_weights", "activation_vec", "gradient_vec", "fused_gather", "lazy_timing", "target_index", "mrstft_wg_2048", "mrstft_wg_512", "ola_wg", "fused_ola", "shared_weights", "dual_queue", "scoped_backward", "dx_slide"):
        fn = getattr(self.lib, "vk_a2_"+field, None)
        if fn is not None:
            result[field] = int(fn(self.handle))
    if hasattr(self.lib, "vk_a2_residual_enabled"):
        result["mrstft_residual"] = int(bool(self.lib.vk_a2_residual_enabled(self.handle)))
    return result



class VulkanSpectral:
    """Gradient of the batch MRSTFT loss on a Vulkan GPU, as fast_cpu_loss.spectral_gradient.

    Fewer windows than the batch are not allowed: the spectral convergence norms span the whole batch.
    """

    def __init__(self, samples, batch, total=None, device=None, floor_dbfs=-300.0):
        """total: windows of the whole batch when this is a share of it on one of several devices
        (partials and finish); None for a whole batch on one device (gradient)."""
        self.lib = lib = _library()
        self.samples, self.batch, self.total = samples, batch, total or batch
        if floor_dbfs > -300.0:
            if not hasattr(lib, "vk_mrstft_create_floor"):
                raise RuntimeError("The Vulkan library must be rebuilt for the MRSTFT soft floor")
            self.handle = lib.vk_mrstft_create_floor(-1 if device is None else device, samples, batch, self.total, floor_dbfs)
        else:
            self.handle = (lib.vk_mrstft_create(samples, batch) if total is None and device is None else
                           _require_devices(lib).vk_mrstft_create_on(-1 if device is None else device, samples, batch,
                                                                     self.total))
        if not self.handle:
            raise RuntimeError(f"Vulkan MRSTFT unavailable: {lib.vk_a2_error().decode(errors='replace')}")
        self.residual_enabled = bool(hasattr(lib, "vk_mrstft_residual_enabled") and lib.vk_mrstft_residual_enabled(self.handle))

    def __del__(self):
        if getattr(self, "handle", None):
            self.lib.vk_mrstft_destroy(self.handle)

    @property
    def workgroup(self):
        fn = getattr(self.lib, "vk_mrstft_wg", None)
        return int(fn(self.handle)) if fn is not None else 256

    def gradient(self, pred, target):
        pred = np.ascontiguousarray(pred, np.float32)
        target = np.ascontiguousarray(target, np.float32)
        if pred.shape != (self.batch, self.samples) or target.shape != pred.shape:
            raise ValueError("Vulkan MRSTFT batch shape mismatch")
        grad = np.empty_like(pred)
        if self.lib.vk_mrstft_gradient(self.handle, pred, target, grad):
            raise RuntimeError(f"Vulkan MRSTFT failed: {self.lib.vk_a2_error().decode(errors='replace')}")
        return grad

    def cache_counters(self):
        """GPU and host cache hit/miss counters (per engine)."""
        counters = np.zeros(4, np.uint64)
        self.lib.vk_mrstft_cache_counters(self.handle, counters)
        return tuple(int(v) for v in counters)

    def gpu_ms(self):
        return self.lib.vk_mrstft_gpu_ms(self.handle)

    def partial_sizes(self):
        """Floats per window of the partial sums of each resolution."""
        out = np.zeros(3, np.uintp)
        self.lib.vk_mrstft_partial_sizes(self.handle, out)
        return [int(v) for v in out]

    def partials(self, pred, target):
        """A share's first step: per-window or per-frame partial sums of its windows, (resolution) -> (batch, size) arrays."""
        pred = np.ascontiguousarray(pred, np.float32)
        target = np.ascontiguousarray(target, np.float32)
        if pred.shape != (self.batch, self.samples) or target.shape != pred.shape:
            raise ValueError("Vulkan MRSTFT share shape mismatch")
        sizes = self.partial_sizes()
        out = np.empty(self.batch * sum(sizes), np.float32)
        if self.lib.vk_mrstft_partials(self.handle, pred, target, out):
            raise RuntimeError(f"Vulkan MRSTFT failed: {self.lib.vk_a2_error().decode(errors='replace')}")
        bounds = np.cumsum([0] + [self.batch * n for n in sizes])
        return [out[a:b].reshape(self.batch, n) for a, b, n in zip(bounds, bounds[1:], sizes)]

    def finish(self, partials):
        """Second step: partials of the whole batch, per resolution in window order -> this share's gradient."""
        flat = np.ascontiguousarray(np.concatenate([np.asarray(p, np.float32).ravel() for p in partials]))
        if flat.size != self.total * sum(self.partial_sizes()):
            raise ValueError("Vulkan MRSTFT partials of the whole batch expected")
        grad = np.empty((self.batch, self.samples), np.float32)
        if self.lib.vk_mrstft_finish(self.handle, flat, grad):
            raise RuntimeError(f"Vulkan MRSTFT failed: {self.lib.vk_a2_error().decode(errors='replace')}")
        return grad


def _require_devices(lib):
    if not hasattr(lib, "vk_a2_create_on"):
        raise RuntimeError("this Vulkan A2 library cannot choose devices; rebuild it (packaging/build_vulkan_a2.py)")
    return lib


def shares(batch, devices, rates=None):
    """Distribute whole windows to minimize predicted finish time, with at least one per GPU."""
    if rates is None or batch < devices:
        return [batch // devices + (i < batch % devices) for i in range(devices)]
    if len(rates) != devices or not all(np.isfinite(rates)) or min(rates) <= 0:
        raise ValueError("Invalid Vulkan device rates")
    result = [1] * devices
    for _ in range(batch-devices):
        i = min(range(devices), key=lambda i: (result[i]+1)/rates[i])
        result[i] += 1
    return result


def calibrate_shares(parts, batch, frames):
    """Measure actual forward/backward throughput with the selected precision and NY.
    No optimizer state is touched; the partition stays fixed for the job/checkpoints.
    """
    from time import perf_counter
    fixtures=[]
    rng=np.random.default_rng(695)
    for engine in parts:
        n=engine.batch
        weights=rng.normal(0,.025,(n,engine.count)).astype(np.float32)
        samples=rng.normal(0,.1,(n,frames+RECEPTIVE_FIELD)).astype(np.float32)
        error=rng.normal(0,.001,(n,frames)).astype(np.float32)
        fixtures.append((engine,weights,samples,error))
    def run(i):
        engine,w,x,e=fixtures[i]
        engine.forward(w,x);engine.backward_sum(e)
        return sum(engine.gpu_ms())
    # Warm each physical GPU concurrently rather than favoring the last device.
    def warm(i):
        started=perf_counter()
        run(i);run(i)
        if physical_engine(parts[i]):
            while perf_counter()-started<2.: run(i)
    with ThreadPoolExecutor(len(parts)) as pool:
        list(pool.map(warm,range(len(parts))))
        for attempt in range(2):
            times=np.asarray([list(pool.map(run,range(len(parts)))) for _ in range(8)])
            if np.isfinite(times).all() and np.min(times)>0 and np.all(np.max(times,axis=0)<=1.2*np.min(times,axis=0)):
                rates=[e.batch/ms for e,ms in zip(parts,np.median(times,axis=0))]
                return shares(batch,len(parts),rates),rates
    raise RuntimeError("unstable Vulkan device calibration; equal shares retained")


class SplitSpectral:
    """The batch MRSTFT gradient with the windows split across devices, as VulkanSpectral.gradient on one device.

    Each device computes the partial sums of its windows; they are joined in window order, so every device reduces
    the whole-batch partials to global norms, then backpropagates its own windows.
    Compact partials differ only in floating-point summation order.
    """

    def __init__(self, samples, batch, devices, pool, floor_dbfs=-300.0, lazy=False, sizes=None):
        self.samples, self.batch, self.pool = samples, batch, pool
        self.devices, self.floor_dbfs = devices, floor_dbfs
        self.sizes = list(sizes) if sizes is not None else shares(batch, len(devices))
        self.bounds = np.cumsum([0, *self.sizes])
        self._parts = None
        if not lazy:
            self.parts  # allocate now and report driver errors during initialization

    @property
    def parts(self):
        if self._parts is None:
            self._parts = [VulkanSpectral(self.samples, n, self.batch, d, self.floor_dbfs)
                           for n, d in zip(self.sizes, self.devices)]
        return self._parts

    def gradient(self, pred, target):
        pred = np.ascontiguousarray(pred, np.float32)
        target = np.ascontiguousarray(target, np.float32)
        if pred.shape != (self.batch, self.samples) or target.shape != pred.shape:
            raise ValueError("Vulkan MRSTFT batch shape mismatch")
        cuts = list(zip(self.bounds, self.bounds[1:]))
        partials = list(self.pool.map(lambda i: self.parts[i].partials(pred[slice(*cuts[i])], target[slice(*cuts[i])]),
                                      range(len(self.parts))))
        whole = [np.concatenate([p[r] for p in partials]) for r in range(3)]
        return np.concatenate(list(self.pool.map(lambda part: part.finish(whole), self.parts)))

    def gpu_ms(self):
        return max(p.gpu_ms() for p in self.parts)


class VulkanPair:
    """Lite and Full engines for one batch size; both sides run concurrently on two threads.

    Fewer windows than the batch are padded with silence and a zero error, which add nothing to the
    gradients. Windows shorter than `frames` (the end of a validation capture) are padded likewise:
    the network is causal, so the outputs of the real samples do not change.

    With several `devices` (Vulkan device indices) each side's batch is split across them, a consecutive share
    of the windows per device (shares()). Every window's output and gradient is computed as on one device and the
    MRSTFT norms span the whole batch (SplitSpectral), so the results equal one device running the whole batch.
    """

    single_submit = False  # step_single() available (set by attach_spectral)
    split_submit = False   # step_split() available (two submissions per device)

    def __init__(self, frames, batch, scales, active_sides=(0, 1), devices=None, activation="LeakyReLU", ir_taps=0, channels=CHANNELS,
                 fixed_sizes=None):
        self.channels = tuple(channels)
        if len(self.channels) != 2 or any(c not in (3,8,16) for c in self.channels):
            raise ValueError("Unsupported A2 widths")
        self.frames, self.batch, self.active_sides = frames, batch, tuple(active_sides)
        self.ir_taps = ir_taps
        self.engine_frames = frames + max(0, ir_taps-1)
        self.ir_state = [None, None]
        ir_kwargs = {"ir_taps": ir_taps} if ir_taps else {}
        self.scales, self.activation = scales, activation
        self.devices = list(devices) if devices is not None and len(devices) > 1 else None
        if self.devices:
            sizes = list(fixed_sizes) if fixed_sizes is not None else shares(batch,len(self.devices))
            if len(sizes)!=len(self.devices) or sum(sizes)!=batch or min(sizes)<1:
                raise ValueError("More Vulkan devices than windows in the batch")
            def build_parts(sizes):
                return [[VulkanA2(c, self.engine_frames, n, s, d, activation, **ir_kwargs) for n, d in zip(sizes, self.devices)]
                        if side in self.active_sides else None for side, (c, s) in enumerate(zip(self.channels, scales))]
            self.parts = build_parts(sizes)
            names = [e.device for e in next(p for p in self.parts if p)]
            if fixed_sizes is None and len(set(names)) > 1 and os.environ.get("PARANAM_VULKAN_BALANCE", "1") != "0":
                try:
                    candidate, rates = calibrate_shares(self.parts[max(self.active_sides)], batch, self.engine_frames)
                    print(f"Vulkan device calibration: windows/ms {rates}; proposed shares {candidate}", flush=True)
                    if candidate != sizes:
                        # Keep the initial allocation until successfully replaced; OOM keeps equal shares.
                        try:
                            parts = build_parts(candidate)
                            self.parts = parts
                            sizes = candidate
                        except (RuntimeError, MemoryError) as error:
                            print(f"WARNING: balanced Vulkan allocation unavailable ({error}); equal shares", flush=True)
                except (RuntimeError, ValueError, MemoryError) as error:
                    print(f"WARNING: Vulkan calibration unavailable ({error}); equal shares", flush=True)
            self.sizes = sizes
            self.bounds = list(zip(np.cumsum([0, *sizes[:-1]]), np.cumsum(sizes)))
            self.engines = [p[0] if p else None for p in self.parts]
            self._devices = ThreadPoolExecutor(2 * len(self.devices), thread_name_prefix="vulkan-device")
            self.device = " + ".join(names) if len(set(names)) > 1 else f"{len(names)} x {names[0]}"
            print(f"Vulkan batch partition: {self.sizes}", flush=True)
        else:
            device = self.device_index = devices[0] if devices else None
            self.engines = [VulkanA2(c, self.engine_frames, batch, s, device, activation, **ir_kwargs) if side in self.active_sides else None
                            for side, (c, s) in enumerate(zip(self.channels, scales))]
            self.device = next(e.device for e in self.engines if e is not None)
        self.driver = next(e.driver for e in self.engines if e is not None)
        self._partial_spectral = [None, None]
        self.spectral = [None, None]  # per side, so both sides can run their MRSTFT at once (attach_spectral)
        self._chains = ThreadPoolExecutor(2, thread_name_prefix="vulkan-side")
        self._spectra = ThreadPoolExecutor(2, thread_name_prefix="vulkan-mrstft")  # one per side

    def record_balance_sample(self, owner=None, spectral=False, from_data=False):
        if (not self.devices or len(set(self.devices))<2 or
                not all(physical_engine(e) for side in self.active_sides for e in self._side_engines(side)) or
                os.environ.get("PARANAM_VULKAN_BALANCE","1")=="0" or
                os.environ.get("PARANAM_VULKAN_DETERMINISTIC")=="1"):
            return
        if owner is not None and (getattr(owner,"active_joined",False) or getattr(owner,"last_mixed",False)):
            return  # different geometry, do not mix samples
        times=[]
        for i in range(len(self.devices)):
            local=[]
            for side in self.active_sides:
                e=owner.replicas[side][i] if owner is not None else self.parts[side][i]
                if owner is not None:
                    if spectral:
                        ms=e.lib.vk_a2_hyper_training_ms(e.handle,int(from_data))
                    else:
                        ms=e.lib.vk_a2_hyper_waveform_ms(e.handle,int(from_data))
                elif spectral and self.split_submit:
                    ms=e.step_ms()
                elif getattr(self,"last_mse",False):
                    ms=e.lib.vk_a2_mse_ms(e.handle)
                else:
                    ms=sum(e.gpu_ms())
                local.append(float(ms))
            times.append(max(local))
        if min(times)>0 and all(np.isfinite(times)):
            samples=getattr(self,"balance_samples",[])
            samples.append(times)
            self.balance_samples=samples[-64:]

    def balance_proposal(self):
        samples=getattr(self,"balance_samples",[])
        if len(samples)<8:
            return None
        self.balance_samples=[]
        ms=np.median(samples,axis=0)
        rates=np.asarray(self.sizes)/ms
        candidate=shares(self.batch,len(self.devices),rates)
        expected=max(np.asarray(candidate)/rates)
        if candidate!=self.sizes and expected<max(ms)*.90:
            return candidate
        return None

    def clone_partition(self,sizes, *, conventional=False, split_gradient=None):
        """Allocate replacement engines before releasing the old ones.
        A live full-step comparison may trial FP32 arithmetic with the same
        16-bit storage; explicit user/diagnostic arithmetic overrides remain."""
        flags=[e.precision_flags for side in self.active_sides for e in self._side_engines(side)]
        previous={k:os.environ.get(k) for k in ("PARANAM_VULKAN_FP16","PARANAM_VULKAN_PACKED","PARANAM_VULKAN_COOP","PARANAM_VULKAN_WGRAD_SPLIT")}
        try:
            os.environ["PARANAM_VULKAN_FP16"]="1" if all(f&4 for f in flags) else "0"
            if conventional:
                if any(previous[k] not in (None,"auto") for k in ("PARANAM_VULKAN_PACKED","PARANAM_VULKAN_COOP")):
                    raise RuntimeError("explicit arithmetic override")
                os.environ["PARANAM_VULKAN_PACKED"]="0"
                os.environ["PARANAM_VULKAN_COOP"]="0"
            elif not any(f & (8|16|32) for f in flags):
                # Do not reroll experimental arithmetic on a conventional
                # live partition; it is a separate numerical decision.
                os.environ["PARANAM_VULKAN_PACKED"]="0"
                os.environ["PARANAM_VULKAN_COOP"]="0"
            if split_gradient is not None:
                if any(os.environ.get(k) is not None for k in ("PARANAM_VULKAN_WGRAD_SPLIT",
                        "PARANAM_VULKAN_WGRAD_SPLIT_C3","PARANAM_VULKAN_WGRAD_SPLIT_C8","PARANAM_VULKAN_WGRAD_SPLIT_C16")):
                    raise RuntimeError("explicit weight-gradient override")
                os.environ["PARANAM_VULKAN_WGRAD_SPLIT"]=str(int(split_gradient))
            # Ordinary repartition must retain arithmetic. The explicit FP32
            # trial is compared on the real loss and gradients by the caller.
            candidate=VulkanPair(self.frames,self.batch,self.scales,self.active_sides,self.devices or ([self.device_index] if self.device_index is not None else None),
                self.activation,self.ir_taps,self.channels,fixed_sizes=sizes)
            if any(s is not None for s in self.spectral):
                candidate.attach_spectral(self.floor_dbfs)
        finally:
            for k,v in previous.items():
                if v is None:
                    os.environ.pop(k,None)
                else:
                    os.environ[k]=v
        new_flags=[e.precision_flags for side in self.active_sides for e in candidate._side_engines(side)]
        expected = [f & ~(8|16|32) for f in flags] if conventional else flags
        if expected!=new_flags or candidate.split_submit!=self.split_submit:
            raise RuntimeError("repartition changes storage, requested arithmetic or fusion")
        return candidate

    def _side_engines(self, side):
        return self.parts[side] if self.devices else [self.engines[side]]

    def kernel_report(self):
        return [dict(width=("Lite", "Full")[side], gpu=i, device=engine.device,
                     batch=engine.batch, config=native_kernel_config(engine))
                for side in self.active_sides for i, engine in enumerate(self._side_engines(side))]

    def precision_report(self):
        """One record per active width/device, obtained from the native engine."""
        records = []
        for side in self.active_sides:
            for engine in self._side_engines(side):
                flags = engine.precision_flags
                records.append(dict(width=("Lite", "Full")[side], device=engine.device,
                                    storage16_supported=None if flags is None else bool(flags & 1),
                                    float16_supported=None if flags is None else bool(flags & 2),
                                    storage16=None if flags is None else bool(flags & 4),
                                    packed16=None if flags is None else bool(flags & 8),
                                    cooperative_matrix=bool(flags and flags & 16),
                                    packed_acc32=bool(flags and flags & 32)))
        return records

    def batch_gpu_timings(self, *, spectral=False):
        """Latest training submissions in ms. A split side uses the slowest
        device for each phase; concurrent side timings are not additive."""
        timings = {}
        if getattr(self, "last_mse", False):
            self.last_mse = False
            return {f"{('Lite', 'Full')[side]} GPU {i} fused MSE": float(e.lib.vk_a2_mse_ms(e.handle))
                    for side in self.active_sides for i, e in enumerate(self._side_engines(side))
                    if not self.devices or self.bounds[i][0] < self.last_mse_count}
        for side in self.active_sides:
            label = ("Lite", "Full")[side]
            if (self.single_submit or self.split_submit) and spectral:
                devices = self._side_engines(side)
                timings[f"{label} step"] = max(float(e.step_ms()) for e in devices)
                if self.devices:
                    for i, engine in enumerate(devices):
                        timings[f"{label} GPU {i} step"] = float(engine.step_ms())
                continue
            values = np.max([engine.gpu_ms() for engine in self._side_engines(side)], axis=0)
            timings[f"{label} forward"] = float(values[0])
            timings[f"{label} backward"] = float(values[1])
            if spectral and self.spectral[side] is not None:
                timings[f"{label} MRSTFT"] = float(self.spectral[side].gpu_ms())
        return timings

    def attach_spectral(self, floor_dbfs=-300.0):
        self.floor_dbfs = floor_dbfs
        split_candidate = bool(self.devices and not self.ir_taps and self.frames > 1024
                               and hasattr(_library(), "vk_a2_create_split_step")
                               and os.environ.get("PARANAM_VULKAN_SINGLE_SUBMIT") != "0"
                               and os.environ.get("PARANAM_VULKAN_SPLIT_SUBMIT", "1") != "0")
        # The fused split path has its own spectral buffers. Allocate the separate
        # ones only if requested by a caller or needed for a fallback.
        self.spectral = [(SplitSpectral(self.frames, self.batch, self.devices, self._devices, floor_dbfs,
                                        lazy=split_candidate, sizes=self.sizes) if self.devices
                          else VulkanSpectral(self.frames, self.batch, device=self.device_index, floor_dbfs=floor_dbfs)) if side in self.active_sides else None
                         for side in range(2)]
        # On one device the whole step can run in one submission (PARANAM_VULKAN_SINGLE_SUBMIT=0: three)
        # The trainable IR filters on the CPU between forward and loss: three submissions.
        if (not self.devices and not self.ir_taps and self.frames > 1024 and hasattr(_library(), "vk_a2_step")
                and os.environ.get("PARANAM_VULKAN_SINGLE_SUBMIT") != "0"):
            device = self.device_index
            for side in self.active_sides:
                self.engines[side] = None  # free the device memory before the larger engine
                self.engines[side] = VulkanA2(self.channels[side], self.frames, self.batch, self.scales[side], device,
                                              self.activation, True, floor_dbfs)
            self.single_submit = True
        elif split_candidate:
            # Release the old engines before attempting the larger combined arenas.
            # If a driver/storage limit prevents fusion, rebuild the established path.
            self.engines = [None, None]
            self.parts = [None, None]
            sizes = self.sizes
            try:
                for side in self.active_sides:
                    self.parts[side] = [VulkanA2(self.channels[side], self.frames, n, self.scales[side], d,
                                                self.activation, True, floor_dbfs, total=self.batch)
                                        for n, d in zip(sizes, self.devices)]
                self.split_submit = True
            except (RuntimeError, OSError) as exc:
                print(f"WARNING: Vulkan split-step fusion unavailable ({exc}); using separate submissions.", flush=True)
                self.parts = [None, None]
            if not self.split_submit:
                for side in self.active_sides:
                    self.parts[side] = [VulkanA2(self.channels[side], self.frames, n, self.scales[side], d,
                                                self.activation) for n, d in zip(sizes, self.devices)]
                    self.spectral[side].parts  # verify the fallback spectral engine too
            self.engines = [p[0] if p else None for p in self.parts]

    def attach_data(self, block):
        """Install fused engines with resident audio, keeping old engines intact if allocation fails."""
        if not (self.single_submit or self.split_submit):
            raise RuntimeError("Resident audio requires a fused Vulkan step")
        new_parts = [None, None]
        owners = {}
        for side in self.active_sides:
            new_parts[side] = []
            for i, original in enumerate(self._side_engines(side)):
                flags = original.precision_flags or 0
                wanted = {"PARANAM_VULKAN_FP16": "1" if flags & 4 else "0",
                          "PARANAM_VULKAN_PACKED": "3" if flags & 32 else "2" if flags & 8 else "0",
                          "PARANAM_VULKAN_COOP": "1" if flags & 16 else "0"}
                previous = {k: os.environ.get(k) for k in wanted}
                os.environ.update(wanted)
                try:
                    device = self.devices[i] if self.devices else self.device_index
                    engine = VulkanA2(self.channels[side], self.frames, original.batch, self.scales[side],
                                      device, self.activation, True, self.floor_dbfs, total=self.batch, data=block, peer=owners.get(i))
                    owners.setdefault(i, engine)
                finally:
                    for key, value in previous.items():
                        if value is None:
                            os.environ.pop(key, None)
                        else:
                            os.environ[key] = value
                if engine.precision_flags != flags:
                    raise RuntimeError("Resident audio engine precision mismatch")
                new_parts[side].append(engine)
        if self.devices:
            self.parts = new_parts
        self.engines = [p[0] if p else None for p in new_parts]

    def disable_batch_uploads(self):
        disable_batch_uploads([engine for side in self.active_sides for engine in self._side_engines(side)])

    def enable_batch_uploads(self):
        if not (self.single_submit or self.split_submit):
            return 0
        return enable_batch_uploads([engine for side in self.active_sides for engine in self._side_engines(side)])

    def prefetch_batch(self, samples, targets, slot):
        parts = [self._side_engines(side) for side in self.active_sides]
        bounds = self.bounds if self.devices else [(0, self.batch)]
        return prefetch_batch_uploads(parts, bounds, samples, targets, slot)

    def mse_step(self, weights, samples, targets, multiplier):
        """One upload of shared capture weights, with inactive windows masked.
        Older native libraries and per-window weights keep the reference path."""
        self.last_mse = False
        count = len(samples)
        if (not 0 < count <= self.batch or
                os.environ.get("PARANAM_VULKAN_FUSED_MSE", "1") == "0" or
                os.environ.get("PARANAM_VULKAN_SUM_GRADIENTS", "1") == "0" or
                any(np.ndim(weights[s]) != 1 for s in self.active_sides)):
            return None
        for side in self.active_sides:
            for e in self._side_engines(side):
                if not hasattr(e.lib, "vk_a2_mse") or (
                    (count != self.batch or self.ir_taps) and not hasattr(e.lib, "vk_a2_mse_masked")
                ) or getattr(e, "ir_taps", 0) != self.ir_taps:
                    return None
        y = np.ascontiguousarray(targets, np.float32)
        if y.shape != (count, self.frames):
            return None
        x = self._inputs(samples)
        if count < self.batch:
            # Valid duplicate inputs keep the unused forward values finite;
            # only the actual windows contribute to the objective.
            x[count:] = x[count-1]
            y = np.concatenate((y, np.repeat(y[-1:], self.batch-count, axis=0)))
        factor = 2 * multiplier / (count * self.frames)

        def chain(side):
            if not self.devices:
                return self.engines[side].mse(weights[side], x, y, factor, count)
            parts = self.parts[side]
            def run(i):
                start, stop = self.bounds[i]
                active = min(stop, count)-start
                return parts[i].mse(weights[side], x[start:stop], y[start:stop], factor, active)
            return np.sum(list(self._devices.map(run, [i for i, (start, _) in enumerate(self.bounds)
                                                       if start < count])), axis=0)

        result = self._both(chain, self._chains)
        self.last_mse_count = count
        self.last_mse = True
        return result

    def waveform_step(self, weights, samples, targets, coefficients):
        """One waveform-only GPU submission per active width/device, retaining global norms."""
        count = len(samples)
        if (self.ir_taps or not 0 < count <= self.batch or
                any(np.ndim(weights[s]) != 1 for s in self.active_sides) or
                not all(hasattr(e.lib,"vk_a2_waveform") for s in self.active_sides for e in self._side_engines(s))):
            return None
        x = self._inputs(samples)
        y = np.asarray(targets,np.float32)
        co = np.zeros((self.batch,8),np.float32)
        co[:count] = coefficients
        if count < self.batch:
            x[count:] = x[count-1]
            y = np.concatenate((y,np.repeat(y[-1:],self.batch-count,axis=0)))
        self.last_mse = False
        def chain(side):
            if not self.devices:
                return self.engines[side].waveform(weights[side],x,y,co)
            def run(i):
                cut = slice(*self.bounds[i])
                return self.parts[side][i].waveform(weights[side],x[cut],y[cut],co[cut])
            return np.sum(list(self._devices.map(run,[i for i,(start,_) in enumerate(self.bounds)
                                                       if start<count])),axis=0)
        return self._both(chain,self._chains)

    def step_resident(self, weights, offsets, coefficients):
        def chain(side):
            w = self._step_weights(side, weights, self.batch)
            if not self.devices:
                return self.engines[side].resident_step(w, offsets, coefficients)
            parts = self.parts[side]
            partials = list(self._devices.map(
                lambda i: parts[i].resident_step(w if w.ndim == 1 else w[slice(*self.bounds[i])],
                                                 offsets[slice(*self.bounds[i])],
                                                 coefficients[slice(*self.bounds[i])]),
                range(len(parts))))
            whole = [np.concatenate([p[r] for p in partials], axis=0) for r in range(3)]
            grads = list(self._devices.map(lambda part: part.step_finish(whole), parts))
            return np.sum(grads, axis=0)
        return self._both(chain, self._chains)

    def step_split(self, weights, samples, targets, coefficients):
        """Two submissions per device, sharing whole-batch MRSTFT partials per width."""
        if not self.split_submit or len(samples) != self.batch:
            raise ValueError("Vulkan split step requires a complete batch and fused engines")
        x = self._inputs(samples)
        targets = np.ascontiguousarray(targets, np.float32)
        coefficients = np.ascontiguousarray(coefficients, np.float32)
        if targets.shape != (self.batch, self.frames) or coefficients.shape != (self.batch, 8):
            raise ValueError("Vulkan split step batch shape mismatch")

        def chain(side):
            parts = self.parts[side]
            w = self._step_weights(side, weights, self.batch)
            partials = list(self._devices.map(
                lambda i: parts[i].step_partials(w if w.ndim == 1 else w[slice(*self.bounds[i])],
                                                 x[slice(*self.bounds[i])],
                                                 targets[slice(*self.bounds[i])],
                                                 coefficients[slice(*self.bounds[i])]),
                range(len(parts))))
            # Same per-resolution, per-window order as SplitSpectral and a whole batch.
            whole = [np.concatenate([p[r] for p in partials], axis=0) for r in range(3)]
            grads = list(self._devices.map(lambda part: part.step_finish(whole), parts))
            return np.sum(grads, axis=0)

        return self._both(chain, self._chains)

    def step_single(self, weights, samples, targets, coefficients):
        """step() with the loss on the GPU too, one submission per side; only for a whole batch on one device.
        The batch gradient per side (one weight vector for all windows), (count,); None if inactive."""
        x = self._inputs(samples)
        return self._both(lambda s: self.engines[s].step(self._step_weights(s, weights, len(samples)), x,
                                                          targets, coefficients), self._chains)

    def partial_spectral(self, side, prediction, target):
        """Exact-size MRSTFT for a short batch, retaining global norms.

        One bounded spare engine per side; on multi-GPU small remainders use
        the first device rather than padding or misnormalizing a split.
        """
        count = len(prediction)
        if not 0 < count < self.batch:
            raise ValueError("Invalid partial spectral batch")
        if not hasattr(self, "_partial_spectral"):
            self._partial_spectral = [None, None]
        engine = self._partial_spectral[side]
        if engine is None or engine.batch != count:
            self._partial_spectral[side] = None
            engine = VulkanSpectral(self.frames, count,
                                    device=self.devices[0] if self.devices else self.device_index,
                                    floor_dbfs=self.floor_dbfs)
            self._partial_spectral[side] = engine
        return engine.gradient(prediction, target)

    def start_spectral(self, side, prediction, target):
        """The side's MRSTFT gradient on the GPU while the caller computes the waveform loss on the CPU."""
        if len(prediction) != self.batch:
            return self._spectra.submit(self.partial_spectral, side, prediction, target)
        return self._spectra.submit(self.spectral[side].gradient, prediction, target)

    def _run(self, side, method, *arrays):
        """An engine call for a whole batch: one engine, or each device on its share at once, joined in order."""
        if not self.devices:
            return getattr(self.engines[side], method)(*arrays)
        parts = self.parts[side]
        return np.concatenate(list(self._devices.map(
            lambda i: getattr(parts[i], method)(*(a[self.bounds[i][0]:self.bounds[i][1]] for a in arrays)),
            range(len(parts)))))

    def _inputs(self, samples):
        if len(samples) > self.batch:
            raise ValueError("More windows than the Vulkan batch")
        shape = (self.batch, self.engine_frames + RECEPTIVE_FIELD)
        if isinstance(samples, np.ndarray) and samples.dtype == np.float32 and samples.shape == shape and samples.flags.c_contiguous:
            return samples  # already packed in the host prefetch slot
        x = np.zeros(shape, np.float32)
        for i, s in enumerate(samples):
            x[i, :len(s)] = s
        return x

    def _weights(self, side, weights, count):
        """weights[side] is one vector for every window, or one vector per window."""
        w = np.asarray(weights[side], np.float32)
        out = np.zeros((self.batch, self.engines[side].count), np.float32)
        if self.ir_taps:
            w = w[..., :self.engines[side].count]
        out[:count] = w if w.ndim == 2 else w[None, :]
        return out

    def _step_weights(self, side, weights, count):
        """Fused-step weights: a 1D vector stays 1D (uploaded once, W.stride=0)
        when every engine of the side supports shared weights and they are
        enabled; per-window 2D weights keep the replicated upload."""
        w = np.asarray(weights[side], np.float32)
        if (w.ndim == 1 and count == self.batch and not self.ir_taps
                and shared_weights_enabled()
                and all(getattr(e, "shared_weights", False) for e in self._side_engines(side))):
            return np.ascontiguousarray(w[:self.engines[side].count], np.float32)
        return self._weights(side, weights, count)

    def _forward_side(self, side, weights, count, x):
        raw = self._run(side, "forward", self._weights(side, weights, count), x)
        if not self.ir_taps:
            return raw
        from .trainable_ir import forward
        tail = np.asarray(weights[side], np.float32)[..., self.engines[side].count:]
        tails = np.zeros((self.batch, self.ir_taps-1), np.float32)
        tails[:count] = tail if tail.ndim == 2 else tail[None, :]
        self.ir_state[side] = (raw, tails)
        return np.stack([forward(y, h) for y, h in zip(raw, tails)])

    def _backward_side(self, side, error, count, summed):
        e = np.zeros((self.batch, self.engine_frames), np.float32)
        ir_grads = None
        if self.ir_taps:
            from .trainable_ir import backward
            raw, tails = self.ir_state[side]
            values = [backward(raw[i], tails[i], error[i]) for i in range(count)]
            e[:count] = np.stack([dx for dx, _ in values])
            ir_grads = np.stack([dh for _, dh in values])
        else:
            e[:count] = error
        grad = (self._backward_sum(side, e, count) if summed
                else self._run(side, "backward", e)[:count])
        if ir_grads is not None:
            grad = np.concatenate((grad, ir_grads.sum(axis=0) if summed else ir_grads), axis=-1)
        return grad

    def _both(self, run, pool):
        sides = [s for s in (1, 0) if s in self.active_sides]  # Full first: the longer job
        results = list(pool.map(run, sides)) if pool is not None and len(sides) > 1 else [run(s) for s in sides]
        out = [None, None]
        for s, r in zip(sides, results):
            out[s] = r
        return out

    def _backward_sum(self, side, error, count):
        # Use one reduced gradient vector per device on complete batches.
        if count == self.batch and os.environ.get("PARANAM_VULKAN_SUM_GRADIENTS", "1") != "0":
            if not self.devices:
                return self.engines[side].backward_sum(error)
            parts = self.parts[side]
            gradients = list(self._devices.map(
                lambda i: parts[i].backward_sum(error[slice(*self.bounds[i])]), range(len(parts))))
            return np.sum(gradients, axis=0)
        return np.sum(self._run(side, "backward", error)[:count], axis=0)

    def step(self, weights, samples, loss, *, summed=False):
        """One training step, each side as its own chain on its own thread: forward, then
        loss(side, predictions) -> dLoss/dOutput (CPU waveform loss, GPU MRSTFT), then backward. While one
        side computes its loss on the CPU the GPU runs the other, so it rarely idles. Each side's arithmetic
        is the same as forward + backward. Per-window gradients per side, (windows, count); None if inactive."""
        x = self._inputs(samples)
        count = len(samples)

        def chain(side):
            prediction = self._forward_side(side, weights, count, x)[:count]
            return self._backward_side(side, loss(side, prediction), count, summed)

        sides = [s for s in (1, 0) if s in self.active_sides]  # Full first: the longer chain
        futures = [self._chains.submit(chain, s) for s in sides]
        out = [None, None]
        for s, f in zip(sides, futures):
            out[s] = f.result()
        return out

    def errors(self, weights, samples, targets):
        """Squared error sum of each window, float64, shape (windows, 2); any number of windows.

        weights[side]: (windows, count), one vector per window. Each side runs all its batches in a row on its
        own thread, so the GPU always has the other side's work while one side sums errors on the CPU.
        An inactive side gets the active side's errors, as the CPU path does."""
        n = len(samples)
        result = np.zeros((n, 2))

        def chain(side):
            for start in range(0, n, self.batch):
                stop = min(n, start + self.batch)
                prediction = self._forward_side(side, {side: weights[side][start:stop]}, stop-start,
                                                self._inputs(samples[start:stop]))
                for i in range(stop - start):
                    target = targets[start + i]
                    diff = prediction[i, :len(target)] - target
                    result[start + i, side] = float(np.sum(diff**2, dtype=np.float64))

        sides = [s for s in (1, 0) if s in self.active_sides]
        for f in [self._chains.submit(chain, s) for s in sides]:
            f.result()
        if len(sides) == 1:
            result[:, 1 - sides[0]] = result[:, sides[0]]
        return result

    def forward(self, weights, samples, pool=None):
        """Predictions per side, each (batch, frames); None for an inactive side."""
        x = self._inputs(samples)
        count = len(samples)
        return self._both(lambda side: self._forward_side(side, weights, count, x), pool)

    def backward(self, errors, pool=None, *, summed=False):
        """errors[side]: (windows, frames). Per-window gradients per side, each (windows, count)."""
        def run(side):
            return self._backward_side(side, errors[side], len(errors[side]), summed)
        return self._both(run, pool)


