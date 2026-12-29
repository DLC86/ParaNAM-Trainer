"""Check external module registration and, on Linux, run all GPU gradient tests."""
import argparse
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
    help_text = subprocess.check_output([str(executable), "help", "modules"], text=True)
    print(help_text)
    for module in modules:
        if module.name not in help_text:
            raise RuntimeError(f"Bolt did not register {module.name}")
    if args.run_tests:
        targets = [p.name + "_test" for p in modules if (p / "test.cpp").is_file()]
        if not targets:
            raise RuntimeError("No external module tests found")
        build = ROOT / "build" / "bolt"
        subprocess.run(["cmake", "--build", str(build), "--target", *targets, "--parallel"], check=True)
        for target in targets:
            subprocess.run([str(build / (target + suffix))], check=True)


if __name__ == "__main__":
    main()
