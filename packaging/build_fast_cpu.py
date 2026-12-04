"""Build the optional Mike Oliphant A2 component from pinned source."""
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PIN = "562e61e1bd4997d5114464164975747a5a2e4d4d"
URL = "https://github.com/mikeoliphant/nam-cpu-trainer.git"


def build():
    source = ROOT / "build" / "nam-cpu-trainer"
    output = ROOT / "build" / "fast-cpu"

    def run(*cmd):
        subprocess.run([str(x) for x in cmd], cwd=ROOT, check=True)

    if not source.exists():
        run("git", "init", source)
        run("git", "-C", source, "remote", "add", "origin", URL)
    if not (source / "NAM.h").exists():
        run("git", "-C", source, "fetch", "--depth", "1", "origin", PIN)
        run("git", "-C", source, "checkout", "--detach", PIN)
    head = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if head != PIN:
        raise RuntimeError(f"Fast CPU source must be {PIN}")
    run("git", "-C", source, "submodule", "update", "--init", "--recursive")
    run("cmake", "-S", ROOT / "native/fast_cpu", "-B", output,
        "-DCMAKE_BUILD_TYPE=Release", f"-DMIKE_TRAINER={source}",
        *(["-DCMAKE_CXX_COMPILER=clang++"] if sys.platform == "linux" else []))
    run("cmake", "--build", output, "--config", "Release", "--parallel", "2")
    run("cmake", "--install", output, "--config", "Release", "--prefix", ROOT / "paranam")
    shutil.copyfile(source / "LICENSE", output / "LICENSE-nam-cpu-trainer.txt")
    shutil.copyfile(source / "deps/cpugrad/LICENSE", output / "LICENSE-cpugrad.txt")


if __name__ == "__main__":
    build()
