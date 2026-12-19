"""Reproducible, same-runner A/B benchmark of the native A2 training kernels.

Execute with --compare BASELINE CANDIDATE. Independent processes avoid loading one
version's shared library into the other. Default options are compared first;
opt-in FastTanh is reported separately, not as a like-for-like accuracy result.
"""
import argparse
import json
import os
import platform
from pathlib import Path
import statistics
import subprocess
import sys
import time

import numpy as np


def weights(count, channels, rng):
    c = channels
    parts = [np.full(c, 1.)]
    for k in [6]*14 + [15, 15] + [6]*7:
        parts += [np.full(c*c*k, 1/np.sqrt(c*k)), np.full(c, .1),
                  np.full(c, .5), np.full(c*c, 1/np.sqrt(c)), np.full(c, .1)]
    parts += [np.full(c*16, 1/np.sqrt(c*16)), np.full(1, .1)]
    scale = np.concatenate(parts)
    assert len(scale) == count
    return (rng.standard_normal(count)*scale).astype(np.float32)


def timed(step, repetitions):
    # Warm up both execution and memory allocation; exclude initialization.
    step()
    step()
    times = []
    for _ in range(repetitions):
        start = time.perf_counter()
        y, g = step()
        times.append(time.perf_counter() - start)
    assert np.isfinite(y).all() and np.isfinite(g).all()
    return times, y, g


def one(repo, backend, output, experimental=False):
    sys.path.insert(0, str(repo.resolve()))
    from paranam.fast_cpu_model import Kernel
    from paranam import __version__
    if backend == "vulkan":
        from paranam.vulkan_model import VulkanA2
    result = {"version": __version__, "platform": platform.platform(),
              "processor": platform.processor(), "machine": platform.machine(),
              "cpu_count": os.cpu_count(), "numpy": np.__version__, "cases": {}}
    outputs = {}
    activations = ["LeakyReLU"] + (["Fasttanh"] if experimental else [])
    for activation in activations:
        for c in (3, 8):
            for frames in ((2048, 8192) if backend == "cpu" else (300, 1024)):
                rng = np.random.default_rng(938)
                kwargs = {"activation": activation} if activation != "LeakyReLU" else {}
                if backend == "cpu":
                    eng = Kernel(c, frames, .01, **kwargs)
                    w = weights(eng.count, c, rng)
                    x = (.1*rng.standard_normal(frames+6346)).astype(np.float32)
                    error = (.1*rng.standard_normal(frames)).astype(np.float32)

                    def step():
                        y = eng.forward(w, x)
                        return y, eng.backward(error)

                    batch, repetitions = 1, 7
                    modes = [("window", step)]
                else:
                    batch, repetitions = 4, 5
                    eng = VulkanA2(c, frames, batch, .01, **kwargs)
                    result["device"] = eng.device
                    result["driver"] = getattr(eng, "driver", "")
                    w = np.repeat(weights(eng.count, c, rng)[None, :], batch, axis=0)
                    x = (.1*rng.standard_normal((batch, frames+6346))).astype(np.float32)
                    error = (.1*rng.standard_normal((batch, frames))).astype(np.float32)

                    def step():
                        y = eng.forward(w, x)
                        return y, eng.backward(error)

                    def summed():
                        y = eng.forward(w, x)
                        # Baseline reduces on the CPU; candidate reduces in Vulkan.
                        g = eng.backward_sum(error) if hasattr(eng, "backward_sum") else eng.backward(error).sum(axis=0)
                        return y, g

                    modes = [("per-window", step), ("shared-weight-sum", summed)]
                for mode, call in modes:
                    key = f"{backend}/{activation}/{c}ch/{frames}samples/{batch}win/{mode}"
                    times, y, g = timed(call, repetitions)
                    result["cases"][key] = {"seconds": times, "windows": batch}
                    outputs[key + "/output"] = y
                    outputs[key + "/gradient"] = g
                    print(key, f"{1000*statistics.median(times):.2f} ms", flush=True)
                del eng
    if backend == "cpu" and not experimental:
        from paranam.fast_cpu_model import Spectral
        for fast in (False, True):
            rng = np.random.default_rng(128)
            samples = 8192
            target = rng.normal(0, .1, (2, samples)).astype(np.float32)
            prediction = rng.normal(0, .1, (2, 2, samples)).astype(np.float32)
            state = Spectral(samples, fast)
            iteration = 0

            def step():
                nonlocal iteration
                index = iteration % 2
                iteration += 1
                norms, grad = [], []
                # A new target each step, but identical for Lite and Full.
                for side in range(2):
                    sums = state.forward(prediction[index, side], target[index])
                    g = np.zeros(samples, np.float32)
                    state.backward(np.sqrt(sums), state.counts, g)
                    norms.append(sums)
                    grad.append(g)
                return np.stack(norms), np.stack(grad)

            key = "cpu/MRSTFT/" + ("PFFFT" if fast else "AudioFFT") + "/8192samples/two-widths"
            times, y, g = timed(step, 7)
            result["cases"][key] = {"seconds": times, "windows": 2}
            outputs[key + "/output"] = y
            outputs[key + "/gradient"] = g
            print(key, f"{1000*statistics.median(times):.2f} ms", flush=True)
    output.write_text(json.dumps(result, indent=2))
    np.savez_compressed(output.with_suffix(".npz"), **outputs)


def relative(a, b):
    a, b = a.astype(np.float64), b.astype(np.float64)
    return float(np.linalg.norm(a-b) / max(np.linalg.norm(a), 1e-12))


def compare(baseline, candidate, backend, directory):
    directory.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", PARANAM_VULKAN_FP16="0", PARANAM_VULKAN_PACKED="0")
    # ABBA balances drift and avoids running both benchmarks concurrently.
    records = {"baseline": [], "candidate": []}
    for i, (name, repo) in enumerate([("baseline", baseline), ("candidate", candidate),
                                     ("candidate", candidate), ("baseline", baseline)]):
        output = directory / f"{name}-{i}.json"
        args = [sys.executable, str(Path(__file__).resolve()), "--repo", str(repo.resolve()),
                "--backend", backend, "--output", str(output)]
        subprocess.run(args, env=env, check=True)
        records[name].append(output)
    a, b = [[json.loads(p.read_text()) for p in records[k]] for k in ("baseline", "candidate")]
    aa, bb = [np.load(records[k][0].with_suffix(".npz")) for k in ("baseline", "candidate")]
    text = [f"## {backend.upper()} — {a[0]['platform']}",
            f"Baseline {a[0]['version']} vs candidate {b[0]['version']}, {a[0]['machine']}, "
            f"{a[0]['cpu_count']} logical CPUs, NumPy {a[0]['numpy']}.",
            "Median of two alternating runs; warm-up excluded. FP32, default activation.",
            "Measures native forward + backward including Python/native transfers and shared-weight reduction; not full training time."]
    if backend == "vulkan":
        text += [f"Vulkan device: **{a[0]['device']}** ({a[0]['driver']}).",
                 "Software Vulkan (lavapipe/llvmpipe) is NOT a physical GPU performance result."]
        assert a[0]["device"] == b[0]["device"]
    text += ["", "| Workload | 0.10.0 ms | 0.10.1 ms | Speedup | Gradient relative L2 |",
             "|---|---:|---:|---:|---:|"]
    comparisons = {}
    valid = True
    for key in a[0]["cases"]:
        ta, tb = [statistics.median([t for run in runs for t in run["cases"][key]["seconds"]])
                  for runs in (a, b)]
        output_error = relative(aa[key + "/output"], bb[key + "/output"])
        grad_error = relative(aa[key + "/gradient"], bb[key + "/gradient"])
        comparisons[key] = dict(baseline_seconds=ta, candidate_seconds=tb, speedup=ta/tb,
                                output_relative_l2=output_error, gradient_relative_l2=grad_error)
        valid &= output_error < 1e-4 and grad_error < 1e-4
        text.append(f"| {key} | {1000*ta:.2f} | {1000*tb:.2f} | {ta/tb:.3f}x | {grad_error:.2e} |")
    text += ["", "Default-option numerical parity: " + ("PASS" if valid else "FAIL")]
    summary = "\n".join(text) + "\n"
    print(summary)
    (directory / "summary.md").write_text(summary, encoding="utf-8")
    (directory / "comparison.json").write_text(json.dumps(comparisons, indent=2))
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as file:
            file.write(summary)
    assert valid, "Default A/B parity exceeded the relative L2 tolerance of 1e-4"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path)
    parser.add_argument("--compare", type=Path, nargs=2)
    parser.add_argument("--backend", choices=("cpu", "vulkan"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--experimental", action="store_true")
    args = parser.parse_args()
    if args.compare:
        compare(*args.compare, args.backend, args.output)
    else:
        one(args.repo, args.backend, args.output, args.experimental)
