"""Time complete synthetic training jobs on the same runner, using the existing
bench_fast_cpu fixture and identical settings in both source revisions."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def main(baseline, candidate, directory):
    directory.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", QT_QPA_PLATFORM="offscreen")
    results = {}
    for preset in ("HyperA2", "FiLMA2 Linear"):
        values = {}
        seconds = "40" if preset == "FiLMA2 Linear" else "30"
        order = [("0.10.0", baseline), ("0.10.1", candidate)]
        if preset == "FiLMA2 Linear":
            order.reverse()
        for version, repo in order:
            repo = repo.resolve()
            name = preset.replace(" ", "-") + "-" + version
            output = directory.resolve() / name
            command = [sys.executable, str(repo / "scripts/bench_fast_cpu.py"),
                       str(output), "--captures", "2", "--seconds", seconds,
                       "--validation", "1", "--epochs", "1", "--threads", "2",
                       "--preset", preset]
            completed = subprocess.run(command, cwd=repo, text=True, stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT, env={**env, "PYTHONPATH": str(repo)})
            (directory / (name+".log")).write_text(completed.stdout, encoding="utf-8")
            print(completed.stdout, flush=True)
            completed.check_returncode()
            # Last JSON block is the script's timing report, after training logs.
            index = completed.stdout.rfind("\n{")
            if index < 0:
                raise RuntimeError("Training benchmark did not emit JSON")
            values[version] = json.loads(completed.stdout[index:])
        results[preset] = values
    summary = ["## End-to-end Fast CPU training (synthetic captures)",
               "One epoch, two captures per preset (30 s HyperA2, 40 s FiLMA2 Linear), one validation capture, 2 workers.",
               "Wall time includes training, validation and checkpoint/export. One run per version.",
               "", "| Preset | 0.10.0 seconds | 0.10.1 seconds | Speedup | 0.10.0 val ESR Full | 0.10.1 val ESR Full |",
               "|---|---:|---:|---:|---:|---:|"]
    for preset, versions in results.items():
        a, b = [versions[k] for k in ("0.10.0", "0.10.1")]
        ta, tb = a["wall_seconds"], b["wall_seconds"]
        summary.append(f"| {preset} | {ta:.2f} | {tb:.2f} | {ta/tb:.3f}x | {a['esr']['full']:.7g} | {b['esr']['full']:.7g} |")
    report = "\n".join(summary) + "\n"
    print(report)
    (directory / "summary.md").write_text(report, encoding="utf-8")
    (directory / "comparison.json").write_text(json.dumps(results, indent=2))
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as file:
            file.write(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    main(args.baseline, args.candidate, args.directory)
