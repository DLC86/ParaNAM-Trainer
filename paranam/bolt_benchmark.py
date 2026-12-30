"""Lightweight, read-only Bolt benchmark recommendation for the queue and GUI.

The benchmark is an approximate throughput reference, not a per-project
training measurement. A recommendation must match the executable, host,
dispatch environment, model family, width, batch and window geometry.
"""
import json
import math
import os
from pathlib import Path
import platform

SCHEMA = 2
ENV_KEYS = ("PNAM_GPU", "BOLT_THREADS", "VK_ICD_FILENAMES", "VK_DRIVER_FILES",
            "VK_LOADER_DRIVERS_SELECT", "VK_LOADER_DRIVERS_DISABLE",
            "CUDA_VISIBLE_DEVICES", "DRI_PRIME")


def results_path():
    root = Path(os.environ.get("PARANAM_HARDWARE_PROFILE_DIR",
                               str(Path.home() / ".paranam" / "hardware-optimization")))
    return root / "performance-benchmark.json"


def load_results():
    try:
        data = json.loads(results_path().read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def signature():
    from .bolt_training import program
    exe = program()
    if exe is None:
        return None
    try:
        exe = exe.resolve()
        stat = exe.stat()
    except OSError:
        return None
    return dict(binary=[str(exe), stat.st_size, stat.st_mtime_ns],
                host=[platform.node(), platform.system(), platform.release(),
                      platform.machine(), platform.processor(), os.cpu_count()],
                environment={key: os.environ.get(key) for key in ENV_KEYS})


def recommended_device(preferences=None):
    """Only choose CPU on clear evidence; GPU-first remains the conservative default."""
    prefs = preferences or {}
    options = prefs.get("advanced_training") or prefs.get("advanced_parametric") or {}
    if (prefs.get("capture_type") != "parametric"
            or options.get("hypernetwork_recipe", "HyperA2") != "HyperA2"
            or options.get("a2_activation", "LeakyReLU") != "LeakyReLU"
            or options.get("trainable_ir_taps", 0)
            or options.get("bolt_modules")
            or options.get("waveform_loss") == "segment_esr"):
        return None
    sides = {"packed": [0, 1], "lite": [0], "full": [1]}.get(options.get("a2_flavor", "packed"))
    if sides is None or os.environ.get("PNAM_GPU", "1") not in ("1", "2"):
        return None
    report = load_results()
    if not report or report.get("engine") != "bolt" or report.get("schema") != SCHEMA:
        return None
    current = signature()
    if current is None or report.get("signature") != current:
        return None
    try:
        cpu, gpu = report["devices"]["cpu"], report["devices"]["gpu"]
        if not cpu or not gpu:
            return None  # absence of a GPU today is handled by Bolt's code-4 fallback
        if len(gpu["gpus"]) != int(os.environ.get("PNAM_GPU", "1")):
            return None
        threads = options.get("fast_cpu_threads", 0)
        if threads and threads != cpu["threads"]:
            return None
        batch, frames = prefs.get("batch_size"), options.get("ny")
        if any(d["batch"] != batch or d["window"] != frames for d in (cpu, gpu)):
            return None
        gpu_bits = 16 if options.get("fast_cpu_vulkan_16bit", True) else 32
        if gpu_bits == 16 and not gpu["half_precision"]:
            return None
        def interval(backend, bits):
            rows = [r for r in report["results"] if r.get("engine") == "bolt"
                    and r.get("workload") == "hyper" and r["backend"] == backend
                    and r["sides"] == sides and r["bits"] == bits
                    and r["batch"] == batch and r["frames"] == frames]
            if len(rows) != 1:
                return None
            speed, spread = float(rows[0]["it_per_s"]), float(rows[0]["spread"])
            if not math.isfinite(speed) or speed <= 0 or not math.isfinite(spread) or spread < 0:
                return None
            # Bolt reports the full (max-min)/median spread. Use that full
            # range around the median as a conservative uncertainty bound.
            return max(0., speed*(1-spread)), speed*(1+spread)
        c, g = interval("cpu", 32), interval("vulkan", gpu_bits)
        if c is None or g is None:
            return None
        return "cpu" if c[0] > g[1] else "gpu"
    except (KeyError, TypeError, ValueError, AttributeError, OverflowError):
        return None
