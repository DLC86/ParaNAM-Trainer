"""Install the pinned LunarG Vulkan SDK on a build machine (CI): headers, loader import library and glslc.

Needed to build the cpugrad GPU backend (packaging/build_cpugrad.py, chained by
packaging/build_vulkan_a2.py in CI) and, on macOS, to bundle the loader/ICD drivers;
the application itself uses the Vulkan loader that comes with the GPU driver. The download is checked against LunarG's published SHA-256.
Usage: python packaging/install_vulkan_sdk.py DIRECTORY
Prints the SDK root; on GitHub Actions also sets VULKAN_SDK and adds its tools to PATH for later steps.
"""
import hashlib
import os
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

VERSION = "1.4.363.1"
FILES = {
    "win32": ("windows", f"vulkansdk-windows-X64-{VERSION}.exe",
              "c02932bd9a968b22d404536108adaacac908c081cd6b0113f5bfefc523dd0a6a"),
    "linux": ("linux", f"vulkansdk-linux-x86_64-{VERSION}.tar.xz",
              "b7867d8ca658563813af666f34b93db87f1b1c7d9d69d97e924c210c7ba33eb8"),
}


def download(url, target, sha256):
    digest = hashlib.sha256()
    # LunarG refuses urllib's default User-Agent (HTTP 403).
    request = urllib.request.Request(url, headers={"User-Agent": "paranam-build"})
    with urllib.request.urlopen(request, timeout=120) as response, open(target, "wb") as out:
        while chunk := response.read(1 << 20):
            digest.update(chunk)
            out.write(chunk)
    if digest.hexdigest() != sha256:
        raise RuntimeError(f"{url}: SHA-256 {digest.hexdigest()} differs from the pinned {sha256}")


def install(directory):
    if sys.platform not in FILES:
        raise SystemExit("The Vulkan engine is built on Windows and Linux only")
    platform, name, sha256 = FILES[sys.platform]
    directory = Path(directory).resolve()
    with tempfile.TemporaryDirectory() as temp:
        archive = Path(temp) / name
        download(f"https://sdk.lunarg.com/sdk/download/{VERSION}/{platform}/{name}", archive, sha256)
        if sys.platform == "win32":
            root = directory / VERSION
            # CI needs the SDK files only. Skip the runtime installer and system changes.
            print(f"Copying Vulkan SDK {VERSION} files to {root}", flush=True)
            try:
                subprocess.run(
                    [str(archive), "--root", str(root), "--accept-licenses", "--default-answer",
                     "--confirm-command", "install", "copy_only=1"],
                    check=True,
                    timeout=300,
                )
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError("Copying the Windows Vulkan SDK files timed out after 5 minutes") from exc
            tools = root / "Bin"
            for sdk_file in (root / "Include" / "vulkan" / "vulkan.h", root / "Lib" / "vulkan-1.lib"):
                if not sdk_file.is_file():
                    raise RuntimeError(f"Vulkan SDK file missing: {sdk_file}")
        else:
            directory.mkdir(parents=True, exist_ok=True)
            with tarfile.open(archive) as tar:
                tar.extractall(directory, filter="tar" if hasattr(tarfile, "tar_filter") else None)
            root = directory / VERSION / "x86_64"
            tools = root / "bin"
    if not (tools / ("glslc.exe" if sys.platform == "win32" else "glslc")).is_file():
        raise RuntimeError(f"glslc missing from the Vulkan SDK in {root}")
    if os.environ.get("GITHUB_ENV"):
        with open(os.environ["GITHUB_ENV"], "a", encoding="utf-8") as env:
            env.write(f"VULKAN_SDK={root}\n")
        with open(os.environ["GITHUB_PATH"], "a", encoding="utf-8") as path:
            path.write(f"{tools}\n")
    print(root)
    return root


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    install(sys.argv[1])
