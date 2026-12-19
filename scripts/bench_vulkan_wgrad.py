"""Compare Vulkan backward scheduling and tiled gradients on one device.

Build native Vulkan first. Run from the repository root:
    python scripts/bench_vulkan_wgrad.py --device 0 --frames 8192 --batch 16
16 channels is a native kernel experiment, not an available app architecture.
"""
import argparse
import json
import os
from pathlib import Path
import statistics
import sys
import time

import numpy as np


def weights(count, channels, batch):
    rng = np.random.default_rng(42)
    c = channels
    sizes = [np.ones(c)]
    for k in [6]*14 + [15, 15] + [6]*7:
        sizes += [np.full(c*c*k, 1/np.sqrt(c*k)), np.full(c, .1), np.full(c, .5),
                  np.full(c*c, 1/np.sqrt(c)), np.full(c, .1)]
    sizes += [np.full(c*16, 1/np.sqrt(c*16)), np.full(1, .1)]
    scale = np.concatenate(sizes)
    assert scale.size == count
    return (rng.normal(size=(batch, count))*scale).astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--frames", type=int, default=8192)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if min(args.frames, args.batch, args.repeats) < 1:
        parser.error("frames, batch and repeats must be positive")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from paranam.vulkan_model import VulkanA2, RECEPTIVE_FIELD
    os.environ["PARANAM_VULKAN_FP16"] = "0"
    os.environ["PARANAM_VULKAN_WGRAD_SHARED"] = "1"
    os.environ.pop("PARANAM_VULKAN_PROFILE", None)
    rng = np.random.default_rng(7)
    x = rng.normal(0, .1, (args.batch, args.frames + RECEPTIVE_FIELD)).astype(np.float32)
    error = rng.normal(0, .1, (args.batch, args.frames)).astype(np.float32)
    results = []
    for c in (3, 8, 16):
        reference = None
        baseline = None
        for defer, tile in ((0, 0), (1, 0), (0, 1), (1, 1)) if c == 8 else ((0, 0), (1, 0)):
            os.environ["PARANAM_VULKAN_DEFER_WGRAD"] = str(defer)
            os.environ["PARANAM_VULKAN_WGRAD_TILE"] = str(tile)
            engine = VulkanA2(c, args.frames, args.batch, .01, device=args.device)
            w = weights(engine.count, c, args.batch)
            engine.forward(w, x)
            g = engine.backward(error)
            assert np.isfinite(g).all()
            if reference is None:
                reference = g.copy()
            relative = float(np.linalg.norm(g-reference)/max(np.linalg.norm(reference), 1e-30))
            if relative > 2e-6:
                raise RuntimeError(f"Gradient regression ({c} channels): {relative}")
            times = []
            for _ in range(args.repeats):
                engine.forward(w, x)
                start = time.perf_counter()
                engine.backward(error)
                times.append(time.perf_counter()-start)
            median = statistics.median(times)
            if baseline is None:
                baseline = median
            results.append(dict(device=engine.device, channels=c, deferred=bool(defer), tiled=c == 16 or bool(tile),
                                backward_ms=1000*median, speedup=baseline/median, relative_gradient_error=relative))
            del engine
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
