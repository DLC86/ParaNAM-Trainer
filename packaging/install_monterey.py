"""Resolve and install Intel Mac dependencies using Monterey-compatible wheels."""
import os
from pathlib import Path
import platform
import subprocess
import sys
import tomllib

ROOT = Path(__file__).resolve().parents[1]
assert sys.platform == "darwin" and platform.machine() == "x86_64"
assert sys.version_info[:2] == (3, 12)
project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
requirements = [
    *project["dependencies"], *project["optional-dependencies"]["cloud"],
    "torch==2.2.2", "numpy==1.26.4", "pytorch-lightning==2.6.1",
    "PySide6==6.8.3", "pyinstaller>=6.13,<7", "pytest", "pytest-mock",
    "Pillow", "setuptools>=61", "wheel",
]
wheelhouse = ROOT / "build" / "monterey-wheels"
wheelhouse.mkdir(parents=True, exist_ok=True)
constraint = ROOT / "packaging" / "constraints-macos-15-intel.txt"

def pip(*args):
    subprocess.run([sys.executable, "-m", "pip", *map(str, args)], check=True, cwd=ROOT)

pip("download", "--only-binary=:all:", "--platform", "macosx_12_0_x86_64",
    "--python-version", "3.12", "--implementation", "cp",
    "--dest", wheelhouse, "-c", constraint, *requirements)
pip("install", "--no-index", "--only-binary=:all:", "--find-links", wheelhouse,
    "-c", constraint, *requirements)
pip("install", "--no-deps", "--no-build-isolation", "-e", ".[cloud]")
pip("check")
