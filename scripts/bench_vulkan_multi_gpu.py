"""End-to-end benchmark on two *physical* Vulkan GPUs (Kaggle T4 x2 supported).

Build native libraries first. On Kaggle:
  python scripts/bench_vulkan_multi_gpu.py /kaggle/working/vulkan-bench --notebook
The output directory must be new. No training data or tokens are required.
"""
import argparse
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--notebook", action="store_true", help="Configure the NVIDIA notebook Vulkan ICD")
    parser.add_argument("--baseline", type=Path, help="Optional checkout with its own built native libraries")
    parser.add_argument("--devices", default="0,1")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--captures", type=int, default=4)
    parser.add_argument("--seconds", type=float, default=30)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--cache-mb", type=int, default=8, help="Partial cache budget")
    args = parser.parse_args()
    ids = list(map(int, args.devices.split(",")))
    if len(ids) != 2 or len(set(ids)) != 2 or min(ids) < 0:
        raise ValueError("Select exactly two distinct Vulkan device indices")
    if args.repeats < 1:
        raise ValueError("At least one repeat required")
    root = Path(__file__).resolve().parents[1]
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               QT_QPA_PLATFORM="offscreen", PARANAM_FAST_CPU_ENGINE="vulkan",
               PARANAM_VULKAN_HYPER="1", PARANAM_VULKAN_DATA="1", PARANAM_VULKAN_FP16="0",
               PARANAM_VULKAN_PACKED="0", PARANAM_VULKAN_PROFILE="0")
    # Native detailed profiling is enabled by the presence of the variable.
    env.pop("PARANAM_VULKAN_PROFILE", None)
    env.pop("PARANAM_VULKAN_DEVICE", None)
    env.pop("PARANAM_VULKAN_AUDIO_CACHE_MB", None)
    if args.notebook:
        sys.path.insert(0, str(root))
        from paranam.cloud_vulkan import runtime_environment
        setup = out / "runtime"
        setup.mkdir()
        (setup / "spec.json").write_text(json.dumps({"preferences": {"device": "kaggle", "batch_size": 16}}))
        env.update(runtime_environment(setup))
        env.pop("PARANAM_VULKAN_DEVICE", None)
        env.pop("PARANAM_VULKAN_AUDIO_CACHE_MB", None)
        env.pop("PARANAM_VULKAN_PROFILE", None)
    summary = subprocess.check_output(["vulkaninfo", "--summary"], env=env, text=True)
    (out / "vulkaninfo.txt").write_text(summary)
    sections = re.split(r"(?m)^\s*GPU(\d+)\s*:", summary)
    physical = {int(sections[i]): sections[i+1] for i in range(1, len(sections), 2)}
    for index in ids:
        if index not in physical or not re.search(r"PHYSICAL_DEVICE_TYPE_(DISCRETE|INTEGRATED|VIRTUAL)_GPU", physical[index]):
            raise RuntimeError(f"Vulkan device {index} is not a physical GPU")
    # UUIDs reject software aliases / two logical engines on one GPU.
    uuid = [re.search(r"deviceUUID\s*=\s*(\S+)", physical[i]) for i in ids]
    if not all(uuid) or uuid[0].group(1) == uuid[1].group(1):
        raise RuntimeError("Two distinguishable physical Vulkan device UUIDs required")
    try:
        nvidia = subprocess.check_output(["nvidia-smi", "-L"], env=env, text=True)
        (out / "nvidia-smi.txt").write_text(nvidia)
    except (OSError, subprocess.SubprocessError):
        pass
    cases = [("one", root, str(ids[0]), None), ("two-shared", root, args.devices, None),
             ("two-partial", root, args.devices, str(args.cache_mb))]
    if args.baseline:
        cases += [("baseline-two", args.baseline.resolve(), args.devices, None)]
    results = {label: [] for label, *_ in cases}
    for repeat in range(args.repeats):
        order = cases if repeat % 2 == 0 else list(reversed(cases))
        for label, repo, devices, cap in order:
            destination = out / f"{label}-{repeat+1}"
            e = dict(env, PYTHONPATH=str(repo), PARANAM_VULKAN_DEVICES=devices)
            if cap is not None:
                e["PARANAM_VULKAN_AUDIO_CACHE_MB"] = cap
            else:
                e.pop("PARANAM_VULKAN_AUDIO_CACHE_MB", None)
            command = [sys.executable, str(repo / "scripts/bench_fast_cpu.py"), str(destination),
                       "--captures", str(args.captures), "--seconds", str(args.seconds), "--validation", "1",
                       "--epochs", str(args.epochs), "--threads", "4", "--preset", "HyperA2"]
            done = subprocess.run(command, cwd=repo, env=e, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            (out / f"{label}-{repeat+1}.log").write_text(done.stdout)
            done.check_returncode()
            if "on Vulkan" not in done.stdout or "Vulkan GPU unavailable" in done.stdout:
                raise RuntimeError(f"{label} fell back to CPU; see log")
            report = json.loads(done.stdout[done.stdout.rfind("\n{"):])
            report["resident_audio"] = "training audio on Vulkan" in done.stdout
            report["resident_optimizer"] = "hypernetwork and Adam on Vulkan" in done.stdout
            results[label].append(report)
            print(label, repeat+1, report["wall_seconds"], flush=True)
            (out / "results.json").write_text(json.dumps(results, indent=2))
    medians = {k: statistics.median(r["wall_seconds"] for r in v) for k,v in results.items()}
    text = ["| Configuration | Median seconds | Speedup vs one GPU |", "|---|---:|---:|"]
    for k,v in medians.items():
        text.append(f"| {k} | {v:.3f} | {medians['one']/v:.3f}x |")
    (out / "summary.md").write_text("\n".join(text)+"\n")
    print("\n".join(text))


if __name__ == "__main__":
    main()
