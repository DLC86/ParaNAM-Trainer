"""Remove the old, application-managed NVIDIA training runtime on upgrade."""

import json
import re

from . import gpu_runtime

_ID = re.compile(r"[a-f0-9]{64}")
_BACKUP = re.compile(r"replaced-[a-f0-9]{32}")


def _legacy_directory(path):
    """Recognize receipts written by the former GPU component installer."""
    try:
        if path.name.startswith("install-"):
            if not _ID.fullmatch(path.name[8:]):
                return False
            wheels = json.loads((path / "installed-wheels.json").read_text(encoding="utf-8"))
            return (isinstance(wheels, list) and bool(wheels)
                    and all(isinstance(w, str) and _ID.fullmatch(w) for w in wheels))
        if not (_ID.fullmatch(path.name) or _BACKUP.fullmatch(path.name)):
            return False
        receipt = json.loads((path / "ready.json").read_text(encoding="utf-8"))
        identifier = receipt.get("id", "")
        return (isinstance(identifier, str) and bool(_ID.fullmatch(identifier))
                and (bool(_BACKUP.fullmatch(path.name)) or identifier == path.name)
                and isinstance(receipt.get("torch"), str) and bool(receipt["torch"])
                and isinstance(receipt.get("cuda"), str) and bool(receipt["cuda"]))
    except (OSError, ValueError, TypeError, AttributeError):
        return False


def remove_legacy_gpu_runtime():
    """Best effort cleanup. Leave active, locked and unrecognized files in place."""
    from filelock import FileLock, Timeout

    root = gpu_runtime.runtime_root()
    if (not root.is_dir() or root.is_symlink()
            or getattr(root, "is_junction", lambda: False)()):
        return
    try:
        candidates = [p for p in root.iterdir()
                      if gpu_runtime._plain_directory(p, root) and _legacy_directory(p)]
        if not candidates:
            return
        with FileLock(str(root / "install.lock"), timeout=0):
            if gpu_runtime._gpu_worker_running():
                return
            for candidate in candidates:
                if not gpu_runtime._plain_directory(candidate, root) or not _legacy_directory(candidate):
                    continue
                try:
                    gpu_runtime._remove_runtime(candidate)
                except OSError:
                    # A running older application may still have files open.
                    continue
    except (OSError, Timeout):
        # Another installer may own the lock. Retry on the next launch.
        return
