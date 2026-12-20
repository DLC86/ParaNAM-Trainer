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
    parser.add_argument("--channels", type=int, nargs="+", choices=(3, 8, 16), default=[3, 8, 16])
    parser.add_argument("--sweep", action="store_true", help="Tune chunk size, shared reduction and tiling")
    parser.add_argument("--precision", choices=("fp32", "storage16", "packed", "packed32", "cooperative"), default="fp32")
    parser.add_argument("--profile", choices=("groups", "kernels", "layers", "dispatches"),
                        help="Profile the fastest valid configuration separately, on stderr")
    parser.add_argument("--output", type=Path, help="Save JSON results and recommended diagnostic overrides")
    args = parser.parse_args()
    if min(args.frames, args.batch, args.repeats) < 1:
        parser.error("frames, batch and repeats must be positive")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from paranam.vulkan_model import VulkanA2, RECEPTIVE_FIELD
    os.environ["PARANAM_VULKAN_FP16"] = str(int(args.precision != "fp32"))
    os.environ["PARANAM_VULKAN_PACKED"] = {"packed": "2", "packed32": "3"}.get(args.precision, "0")
    os.environ["PARANAM_VULKAN_COOP"] = str(int(args.precision == "cooperative"))
    os.environ["PARANAM_VULKAN_AUTOTUNE"] = "0"
    os.environ.pop("PARANAM_VULKAN_PROFILE", None)
    rng = np.random.default_rng(7)
    x = rng.normal(0, .1, (args.batch, args.frames + RECEPTIVE_FIELD)).astype(np.float32)
    error = rng.normal(0, .1, (args.batch, args.frames)).astype(np.float32)
    results = []
    best = {}
    prefix = "PARANAM_VULKAN_"
    keys = ("WGRAD_S", "WGRAD_SHARED", "WGRAD_SPLIT", "WGRAD_TILE", "DEFER_WGRAD", "WGRAD_ADAPTIVE", "WEIGHT_LAYOUT")

    def apply(config):
        for key in keys:
            os.environ.pop(prefix+key, None)
            for width in (3, 8, 16):
                os.environ.pop(f"{prefix}{key}_C{width}", None)
        os.environ.update({prefix+key: str(value) for key, value in config.items()})

    for c in args.channels:
        reference, baseline = None, None
        candidates = [{}, dict(WGRAD_ADAPTIVE=1), dict(WGRAD_ADAPTIVE=32), dict(WGRAD_ADAPTIVE=64),
                      dict(WEIGHT_LAYOUT=1), dict(WGRAD_ADAPTIVE=1, WEIGHT_LAYOUT=1)]  # baseline: the actual architecture-dependent defaults
        if args.sweep:
            for chunk in (8, 16, 32, 64):
                for shared in (0, 1):
                    for split in (0, 1):
                        for tile in ((0, 1) if c == 8 else (int(c == 16),)):
                            if c == 16 and (not shared or not split):
                                # In the tiled C=16 kernel these switches have no effect.
                                continue
                            candidates.append(dict(WGRAD_S=chunk, WGRAD_SHARED=shared,
                                                   WGRAD_SPLIT=split, WGRAD_TILE=tile, DEFER_WGRAD=1))
        else:
            candidates += [dict(DEFER_WGRAD=defer, WGRAD_TILE=tile)
                           for defer, tile in ((0, 0), (1, 0), (0, 1), (1, 1))
                           if c == 8 or not tile]
        valid = []
        for config in candidates:
            apply(config)
            try:
                engine = VulkanA2(c, args.frames, args.batch, .01, device=args.device)
            except RuntimeError as exc:
                if not config:
                    raise
                results.append(dict(channels=c, overrides=config, error=str(exc)))
                continue
            w = weights(engine.count, c, args.batch)
            engine.forward(w, x)
            g = engine.backward(error)
            actual_precision = engine.precision_flags
            if args.precision == "packed" and c == 8 and not (actual_precision & 8):
                raise RuntimeError("Packed arithmetic did not activate on this GPU")
            if args.precision == "packed32" and not (actual_precision & 32):
                raise RuntimeError("Packed arithmetic with FP32 accumulation did not activate")
            if args.precision == "cooperative" and c >= 8 and not (actual_precision & 16):
                raise RuntimeError("Cooperative matrix forward/backward did not activate")
            if args.precision != "fp32" and not (actual_precision & 4):
                raise RuntimeError("16-bit storage did not activate on this GPU")
            if not np.isfinite(g).all():
                raise RuntimeError(f"Nonfinite gradient: {c} channels, {config}")
            if reference is None:
                reference = g.copy()
            relative = float(np.linalg.norm(g-reference)/max(np.linalg.norm(reference), 1e-30))
            if relative > 1e-5:
                results.append(dict(channels=c, overrides=config, relative_gradient_error=relative,
                                    rejected="gradient regression"))
                del engine
                continue
            times, forward, backward = [], [], []
            for _ in range(args.repeats):
                engine.forward(w, x)
                start = time.perf_counter()
                engine.backward(error)
                times.append(time.perf_counter()-start)
                fwd, bwd = engine.gpu_ms()
                forward.append(float(fwd))
                backward.append(float(bwd))
            median = statistics.median(times)
            if baseline is None:
                baseline = median
            row = dict(device=engine.device, channels=c, precision_flags=actual_precision, overrides=config, kernel_config=engine.kernel_config(),
                       backward_ms=1000*median, gpu_forward_ms=statistics.median(forward),
                       gpu_backward_ms=statistics.median(backward), speedup=baseline/median,
                       relative_gradient_error=relative)
            results.append(row)
            valid.append(row)
            del engine
        winner = min(valid, key=lambda row: row["backward_ms"])
        best[str(c)] = dict(winner, recommended_environment={
            f"{prefix}{key}_C{c}": str(value) for key, value in winner["overrides"].items()
            if key != "DEFER_WGRAD"
        })
        if args.profile:
            apply(winner["overrides"])
            os.environ["PARANAM_VULKAN_PROFILE"] = args.profile
            engine = VulkanA2(c, args.frames, args.batch, .01, device=args.device)
            engine.forward(weights(engine.count, c, args.batch), x)
            engine.backward(error)
            del engine
            os.environ.pop("PARANAM_VULKAN_PROFILE", None)
    report = dict(precision=args.precision, frames=args.frames, batch=args.batch, best=best, results=results)
    output = json.dumps(report, indent=2)
    if args.output:
        args.output.write_text(output + "\n")
    print(output)


if __name__ == "__main__":
    main()


