"""Copy the licenses of the pinned Linux Bolt build into the cloud artifact."""
from pathlib import Path
import runpy
import shutil

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "external" / "bolt"
DEST = ROOT / "build" / "cloud-vulkan" / "bolt"


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    license_dir = DEST / "licenses"
    license_dir.mkdir(exist_ok=True)
    for name in ("LICENSE", "THIRD_PARTY.md"):
        shutil.copy2(SOURCE / name, DEST / ("LICENSE.txt" if name == "LICENSE" else name))
    # Keep upstream's list in sync with its pinned source rather than duplicating it.
    for name, relative in runpy.run_path(str(SOURCE / "package.py"))["LICENSES"].items():
        path = SOURCE / relative
        if path.is_dir():
            shutil.copytree(path, license_dir / name, dirs_exist_ok=True)
        else:
            shutil.copy2(path, license_dir / (name + ".txt"))


if __name__ == "__main__":
    main()
