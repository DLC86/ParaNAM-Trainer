"""Check external module registration and, on Linux, run all GPU gradient tests."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-tests", action="store_true")
    args = parser.parse_args()
    modules = sorted(p for p in (ROOT / "bolt_modules").iterdir()
                     if p.is_dir() and (p / (p.name + ".h")).is_file())
    if not modules:
        raise RuntimeError("No external Bolt modules found")
    suffix = ".exe" if sys.platform == "win32" else ""
    executable = ROOT / "paranam" / "bolt" / ("bolt" + suffix)
    help_text = subprocess.check_output([str(executable), "help", "modules", "--json"], text=True)
    print(help_text)
    catalog = json.loads(help_text)
    if catalog.get("version") != 1:
        raise RuntimeError("Unknown Bolt module catalog version")
    registered = {entry["name"] for entry in catalog["modules"]}
    for module in modules:
        if module.name not in registered:
            raise RuntimeError(f"Bolt did not register {module.name}")
    if args.run_tests:
        missing = [p.name for p in modules if not (p / "test.cpp").is_file()]
        if missing:
            raise RuntimeError(f"Modules without gradient tests: {missing}")
        targets = [p.name + "_test" for p in modules]
        build = ROOT / "build" / "bolt"
        subprocess.run(["cmake", "--build", str(build), "--target", *targets, "--parallel"], check=True)
        for target in targets:
            subprocess.run([str(build / (target + suffix))], check=True)


if __name__ == "__main__":
    main()
