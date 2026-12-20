"""End-to-end benchmark on one or two *physical* Vulkan GPUs (Kaggle T4 x2 supported).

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
import threading



def run_measured(command, cwd, env, log):
    """Sample NVIDIA VRAM during the run, without requiring NVIDIA on other GPUs."""
    samples = []
    stop = threading.Event()

    def monitor():
        while not stop.is_set():
            try:
                raw = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu",
                     "--format=csv,noheader,nounits"], env=env, text=True,
                    stderr=subprocess.DEVNULL, timeout=5)
                for line in raw.splitlines():
                    index, memory, utilization = map(int, line.split(","))
                    samples.append((index, memory, utilization))
            except (OSError, ValueError, subprocess.SubprocessError):
                return
            stop.wait(1)

    sampler = threading.Thread(target=monitor, daemon=True)
    sampler.start()
    try:
        # Keep the complete output even if the notebook is interrupted.
        with log.open("w") as stream:
            subprocess.run(command, cwd=cwd, env=env, stdout=stream,
                           stderr=subprocess.STDOUT, text=True, check=True)
    finally:
        stop.set()
        sampler.join()
    peaks = {}
    for index, memory, utilization in samples:
        entry = peaks.setdefault(str(index), {"peak_vram_mib": 0, "utilization_samples": []})
        entry["peak_vram_mib"] = max(entry["peak_vram_mib"], memory)
        entry["utilization_samples"].append(utilization)
    for entry in peaks.values():
        values = entry.pop("utilization_samples")
        entry["mean_utilization_percent"] = round(statistics.mean(values), 1)
        entry["samples"] = len(values)
    return log.read_text(), peaks


def validate_run(label, output, devices):
    if "on Vulkan" not in output or "Vulkan GPU unavailable" in output:
        raise RuntimeError(f"{label} fell back to CPU; see log")
    # Precision reporting supplies one line per width and actual active GPU.
    for width in ("Lite", "Full"):
        if len(re.findall(rf"(?m)^  {width} on .+:", output)) != len(devices.split(",")):
            raise RuntimeError(f"{label} did not activate all selected GPUs for {width}; see log")
    if label == "baseline-two" or label.endswith(("-host-audio", "-host-optimizer", "-stream", "-vram-buffer")):
        return {}
    if "hypernetwork and Adam on Vulkan" not in output:
        raise RuntimeError(f"{label} optimizer fell back to CPU; see log")
    cache = re.search(r"training audio on Vulkan \(.*?shared Lite/Full; (\d+)/(\d+) captures;", output)
    if not cache:
        raise RuntimeError(f"{label} did not enable shared resident audio; see log")
    count, total = map(int, cache.groups())
    if label.removesuffix("-residual") == "two-partial" and not 0 < count < total:
        raise RuntimeError("Partial cache did not cache a strict subset; adjust --cache-mb")
    if label.removesuffix("-residual") != "two-partial" and count != total:
        raise RuntimeError(f"{label} did not cache the whole dataset; see log")
    return {"cached_captures": count, "total_captures": total}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--notebook", action="store_true", help="Configure the NVIDIA notebook Vulkan ICD")
    parser.add_argument("--pipeline", action="store_true", help="Compare deferred barriers, CPU ESR overlap and both combined")
    parser.add_argument("--residual", action="store_true", help="Also compare cached double-target residual FFT on one/two GPUs")
    parser.add_argument("--exchange", action="store_true", help="Compare compact MRSTFT/norm transfers against legacy readback")
    parser.add_argument("--ablation", action="store_true", help="Isolate audio residency, GPU optimizer, host prefetch and VRAM double buffer")
    parser.add_argument("--baseline", type=Path, help="Optional checkout with its own built native libraries")
    parser.add_argument("--devices", default="0,1")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--captures", type=int, default=4)
    parser.add_argument("--seconds", type=float, default=30)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--cache-mb", type=int, default=8, help="Partial cache budget")
    args = parser.parse_args()
    ids = list(map(int, args.devices.split(",")))
    if len(ids) not in (1, 2) or len(set(ids)) != len(ids) or min(ids) < 0:
        raise ValueError("Select one or two distinct Vulkan device indices")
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
        runtime = runtime_environment(setup)
        env.update({k: runtime[k] for k in ("LD_LIBRARY_PATH", "VK_DRIVER_FILES", "VK_ICD_FILENAMES",
                                            "XDG_RUNTIME_DIR") if k in runtime})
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
    if not all(uuid) or (len(uuid) == 2 and uuid[0].group(1) == uuid[1].group(1)):
        raise RuntimeError("Distinct physical Vulkan device UUIDs required")
    try:
        nvidia = subprocess.check_output(["nvidia-smi", "-L"], env=env, text=True)
        (out / "nvidia-smi.txt").write_text(nvidia)
    except (OSError, subprocess.SubprocessError):
        pass
    cases = [("one", root, str(ids[0]), None), ("two-shared", root, args.devices, None),
             ("two-partial", root, args.devices, str(args.cache_mb))]
    if args.residual:
        cases += [("one-residual", root, str(ids[0]), None), ("two-shared-residual", root, args.devices, None),
                  ("two-partial-residual", root, args.devices, str(args.cache_mb))]
    if len(ids) == 1:
        cases = [case for case in cases if case[0].startswith("one")]
    if args.pipeline:
        configurations = [case for case in cases if case[0] in ("one", "two-shared")]
        cases += [(label + "-" + variant, repo, devices, cap)
                  for label, repo, devices, cap in configurations
                  for variant in ("barriers", "async", "combined")]
    if args.exchange and len(ids) == 2:
        cases.append(("two-shared-legacy-exchange", root, args.devices, None))
    if args.ablation:
        cases += [("one-" + variant, root, str(ids[0]), None)
                  for variant in ("host-audio", "host-optimizer", "no-prefetch", "stream", "vram-buffer")]
        if len(ids) == 2:
            cases += [("two-shared-" + variant, root, args.devices, None)
                      for variant in ("host-audio", "host-optimizer", "no-prefetch", "stream", "vram-buffer")]
    if args.baseline and len(ids) == 2:
        cases += [("baseline-two", args.baseline.resolve(), args.devices, None)]
    results = {label: [] for label, *_ in cases}
    for repeat in range(args.repeats):
        order = cases if repeat % 2 == 0 else list(reversed(cases))
        for label, repo, devices, cap in order:
            destination = out / f"{label}-{repeat+1}"
            e = dict(env, PYTHONPATH=str(repo), PARANAM_VULKAN_DEVICES=devices)
            e["PARANAM_VULKAN_DEFER_WGRAD"] = "1" if not args.pipeline or label.endswith(("-barriers", "-combined")) else "0"
            e["PARANAM_VULKAN_COMPACT_PARTIALS"] = "0" if label.endswith("-legacy-exchange") else "1"
            e["PARANAM_VULKAN_COMPACT_NORM"] = e["PARANAM_VULKAN_COMPACT_PARTIALS"]
            e["PARANAM_VULKAN_ASYNC_VALIDATION"] = "1" if label.endswith(("-async", "-combined")) else "0"
            e["PARANAM_VULKAN_MRSTFT_RESIDUAL"] = "1" if label.endswith("-residual") else "0"
            e["PARANAM_VULKAN_DATA"] = "0" if label.endswith(("-host-audio", "-stream", "-vram-buffer")) else "1"
            e["PARANAM_VULKAN_HYPER"] = "0" if label.endswith("-host-optimizer") else "1"
            e["PARANAM_VULKAN_PREFETCH"] = "0" if label.endswith("-no-prefetch") else "1"
            e["PARANAM_VULKAN_DOUBLE_BUFFER"] = "1" if label.endswith("-vram-buffer") else "0"
            if cap is not None:
                e["PARANAM_VULKAN_AUDIO_CACHE_MB"] = cap
            else:
                e.pop("PARANAM_VULKAN_AUDIO_CACHE_MB", None)
            command = [sys.executable, str(repo / "scripts/bench_fast_cpu.py"), str(destination),
                       "--captures", str(args.captures), "--seconds", str(args.seconds), "--validation", "1",
                       "--epochs", str(args.epochs), "--threads", "4", "--preset", "HyperA2"]
            output, peaks = run_measured(command, repo, e, out / f"{label}-{repeat+1}.log")
            cache = validate_run(label, output, devices)
            if label.endswith("-residual") and "Vulkan MRSTFT target cache:" not in output:
                raise RuntimeError(f"{label} did not activate the residual FFT cache; see log")
            cache["residual_cache_enabled"] = "Vulkan MRSTFT target cache:" in output
            cache["residual_cache_fallback"] = "using dual-real FFT" in output
            report = json.loads(output[output.rfind("\n{"):])
            report["deferred_barriers"] = e["PARANAM_VULKAN_DEFER_WGRAD"] == "1"
            report["async_cpu_esr"] = "asynchronous CPU Validation ESR / Train ESR" in output
            if report["async_cpu_esr"] != (e["PARANAM_VULKAN_ASYNC_VALIDATION"] == "1"):
                raise RuntimeError(f"{label} did not select the requested ESR evaluator")
            report["compact_partials"] = e["PARANAM_VULKAN_COMPACT_PARTIALS"] == "1"
            report["compact_gradient_norm"] = e["PARANAM_VULKAN_COMPACT_NORM"] == "1"
            report["resident_audio"] = "training audio on Vulkan" in output
            report["resident_optimizer"] = "hypernetwork and Adam on Vulkan" in output
            report["host_prefetch"] = "asynchronous batch preparation" in output
            report["vram_double_buffer"] = bool(re.search(r"VRAM double buffering: [1-9]\d* engines enabled", output))
            report["vram_double_buffer_requested"] = e["PARANAM_VULKAN_DOUBLE_BUFFER"] == "1"
            report["vram_double_buffer_status"] = ("active" if report["vram_double_buffer"] else
                "unavailable" if report["vram_double_buffer_requested"] else "off")
            if label.endswith("-host-optimizer") and report["resident_optimizer"]:
                raise RuntimeError("Host optimizer ablation did not disable GPU optimizer")
            if label.endswith(("-host-audio", "-stream", "-vram-buffer")) and report["resident_audio"]:
                raise RuntimeError("Streamed ablation unexpectedly used resident audio")
            if label.endswith("-no-prefetch") and report["host_prefetch"]:
                raise RuntimeError("Host prefetch ablation did not disable prefetch")
            report["nvidia_gpu_samples"] = peaks
            report.update(cache)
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

