"""Compile the pinned plugin DSP on the build host; end users receive the library."""

import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent


def build():
    def run(*args):
        subprocess.run([str(a) for a in args], cwd=ROOT, check=True)

    run("git", "submodule", "sync", "--", "external/playback-runtime")
    run("git", "submodule", "update", "--init", "external/playback-runtime")
    runtime = ROOT / "external" / "playback-runtime"
    # Existing worktrees may still have the former upstream core URL in git config.
    run("git", "-C", runtime, "submodule", "sync", "--", "external/nam_core_parametric", "external/AudioDSPTools")
    run(
        "git",
        "-C",
        runtime,
        "submodule",
        "update",
        "--init",
        "external/nam_core_parametric",
        "external/AudioDSPTools",
    )
    run(
        "git",
        "-C",
        runtime / "external" / "nam_core_parametric",
        "submodule",
        "update",
        "--init",
        "--recursive",
        "Dependencies/eigen",
        "Dependencies/AudioDSPTools",
    )
    run(
        "cmake",
        "-S",
        ROOT / "native",
        "-B",
        ROOT / "build" / "playback",
        "-DCMAKE_BUILD_TYPE=Release",
        # Select a compatible libstdc++ header set only for playback, without
        # leaking its CXX flags into Bolt or cpugrad's GCC build.
        *([f"-DCMAKE_CXX_FLAGS={os.environ['PARANAM_PLAYBACK_CXX_FLAGS']}"]
          if sys.platform.startswith("linux") and os.environ.get("PARANAM_PLAYBACK_CXX_FLAGS") else []),
        # The pinned AudioDSPTools headers require Clang on Linux, as in the plugin.
        *([f"-DCMAKE_CXX_COMPILER={os.environ.get('PARANAM_PLAYBACK_CXX', 'clang++')}"] if sys.platform.startswith("linux") else []),
    )
    run(
        "cmake",
        "--build",
        ROOT / "build" / "playback",
        "--config",
        "Release",
        "--parallel",
        "2",
    )
    run(
        "cmake",
        "--install",
        ROOT / "build" / "playback",
        "--config",
        "Release",
        "--prefix",
        ROOT / "paranam" / "native",
    )


if __name__ == "__main__":
    build()
