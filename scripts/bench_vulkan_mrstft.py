"""Cold and warm MRSTFT benchmark on one Vulkan GPU or a split batch.

Example: python scripts/bench_vulkan_mrstft.py --devices 0,1 --frames 8192 --batch 16
Run only after building the native Vulkan library. Wall time includes cache
preparation, transfers, submissions and synchronization; GPU time alone does not.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import statistics
import sys
import time

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", default="0")
    parser.add_argument("--frames", type=int, default=8192)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--floor", type=float, default=-55.)
    parser.add_argument("--cache-mb", default="64")
    args = parser.parse_args()
    devices = [int(i) for i in args.devices.split(",")]
    if len(set(devices)) != len(devices) or min(devices) < 0 or args.batch < len(devices) or args.repeats < 1:
        parser.error("Use distinct device indices, at least one window per device and positive repeats.")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from paranam.vulkan_model import VulkanSpectral, SplitSpectral
    from paranam.fast_cpu_loss import spectral_gradient
    rng = np.random.default_rng(2026)
    target = rng.normal(0, .1, (args.batch, args.frames)).astype(np.float32)
    pred = (target*.95 + rng.normal(0, .001, target.shape)).astype(np.float32)
    reference = spectral_gradient(pred, target, floor_dbfs=args.floor)
    report = {}
    os.environ["PARANAM_VULKAN_MRSTFT_CACHE_MB"] = args.cache_mb
    for mode in ("0", "1"):
        os.environ["PARANAM_VULKAN_MRSTFT_RESIDUAL"] = mode
        with ThreadPoolExecutor(len(devices)) as pool:
            if len(devices) == 1:
                engine = VulkanSpectral(args.frames, args.batch, device=devices[0], floor_dbfs=args.floor)
                parts = [engine]
            else:
                engine = SplitSpectral(args.frames, args.batch, devices, pool, args.floor)
                parts = engine.parts
            if mode == "1" and not all(p.residual_enabled for p in parts):
                raise RuntimeError("Cache did not activate on every selected device; reduce batch/NY or adjust cache budget.")
            start = time.perf_counter()
            result = engine.gradient(pred, target)
            cold = (time.perf_counter()-start)*1000
            warm = []
            for _ in range(args.repeats):
                start = time.perf_counter()
                engine.gradient(pred, target)
                warm.append((time.perf_counter()-start)*1000)
            misses = []
            for _ in range(args.repeats):
                other = rng.normal(0, .1, target.shape).astype(np.float32)
                start = time.perf_counter()
                engine.gradient(pred, other)
                misses.append((time.perf_counter()-start)*1000)
            report["residual" if mode == "1" else "legacy"] = dict(
                cold_ms=cold, warm_median_ms=statistics.median(warm),
                changing_targets_median_ms=statistics.median(misses),
                relative_gradient_error=float(np.linalg.norm(result-reference)/np.linalg.norm(reference)))
            del parts, engine
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
