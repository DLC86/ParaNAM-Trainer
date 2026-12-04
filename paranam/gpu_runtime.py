"""Optional, versioned GPU wheels; the bundled CPU engine always stays available."""

from __future__ import annotations

import hashlib
import importlib
import json
import os
from pathlib import Path, PurePosixPath
import platform
import re
import shutil
import stat
import subprocess
import sys
import time
import urllib.parse
import urllib.request
import uuid
import zipfile


class InstallCancelled(Exception):
    pass


# Covers filesystem allocation overhead, small temporary files and probe output.
SPACE_MARGIN = 256 * 1024**2


def platform_key():
    return {"win32": "windows-x86_64", "linux": "linux-x86_64"}.get(sys.platform)


def manifest_id(manifest):
    content = {k: v for k, v in manifest.items() if k != "id"}
    return hashlib.sha256(
        json.dumps(content, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def validate_url(url):
    parsed = urllib.parse.urlparse(url)
    host = (parsed.hostname or "").lower()
    allowed = host in ("files.pythonhosted.org", "pypi.nvidia.com") or host.endswith(
        ".pytorch.org"
    )
    if (
        parsed.scheme != "https"
        or not allowed
        or parsed.username
        or parsed.password
        or parsed.port not in (None, 443)
    ):
        raise ValueError(
            "GPU downloads must come from official PyTorch/NVIDIA package sources"
        )


def load_manifest():
    key = platform_key()
    if not key or platform.machine().lower() not in ("amd64", "x86_64"):
        return None
    path = Path(__file__).resolve().parent / "assets" / f"gpu-{key}.json"
    if not path.exists():
        return None
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if (
        manifest.get("schema") != 1
        or manifest.get("platform") != key
        or manifest.get("python")
        != f"{sys.version_info.major}.{sys.version_info.minor}"
        or manifest.get("id") != manifest_id(manifest)
    ):
        raise ValueError("The GPU component manifest does not match this application")
    if not manifest.get("wheels") or not any(
        w["name"] == "torch" for w in manifest["wheels"]
    ):
        raise ValueError("GPU manifest has no PyTorch engine")
    for wheel in manifest["wheels"]:
        validate_url(wheel["url"])
        if not re.fullmatch(r"[a-f0-9]{64}", wheel["sha256"]):
            raise ValueError("Missing GPU component checksum")
        if Path(wheel["filename"]).name != wheel["filename"] or not wheel[
            "filename"
        ].endswith(".whl"):
            raise ValueError("Invalid GPU package name")
        if "unpacked_size" in wheel and (type(wheel["unpacked_size"]) is not int or wheel["unpacked_size"] < 0):
            raise ValueError("Invalid GPU package unpacked size")
    return manifest


def runtime_root():
    override = os.environ.get("PARANAM_RUNTIME_ROOT")
    if override:
        return Path(override).resolve()
    if sys.platform == "win32":
        return (
            Path(os.environ.get("LOCALAPPDATA", Path.home()))
            / "ParaNAM Trainer"
            / "runtimes"
        )
    return (
        Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
        / "paranam-trainer"
        / "runtimes"
    )


def runtime_path(manifest):
    identifier = manifest["id"]
    if not re.fullmatch(r"[a-f0-9]{64}", identifier):
        raise ValueError("Invalid GPU runtime identifier")
    return runtime_root() / identifier


def installed_runtime(manifest=None):
    """Find a verified engine, including 0.2.0 installs from earlier app builds.

    Manifest IDs also cover download locations and sizes. Those can change without
    changing any engine bytes, so compare the installed wheel checksums as well.
    Never consider interrupted staging directories or a different engine version.
    """
    try:
        manifest = manifest or load_manifest()
    except (OSError, ValueError):
        return None
    if not manifest:
        return None
    target = runtime_path(manifest)
    root = runtime_root().resolve()
    required = {wheel["sha256"] for wheel in manifest["wheels"]}
    candidates = [target, *sorted(root.glob("*"))]
    for candidate in candidates:
        if _compatible_runtime(candidate, manifest, root, target, required):
            return candidate
    return None


def _plain_directory(path, root):
    return (
        path.is_dir()
        and not path.is_symlink()
        and not getattr(path, "is_junction", lambda: False)()
        and path.resolve().parent == root.resolve()
    )


def _compatible_runtime(candidate, manifest, root, target, required):
    if not re.fullmatch(r"[a-f0-9]{64}", candidate.name) or not _plain_directory(candidate, root):
        return False
    try:
        marker = json.loads((candidate / "ready.json").read_text(encoding="utf-8"))
        if (
            marker.get("id") != candidate.name
            or marker.get("torch") != manifest.get("torch")
            or marker.get("cuda") != manifest.get("cuda")
            or (marker.get("python") is not None and marker["python"] != manifest.get("python"))
            or not (candidate / "site-packages" / "torch" / "__init__.py").is_file()
        ):
            return False
        if candidate == target:
            return True
        installed = set(json.loads((candidate / "installed-wheels.json").read_text(encoding="utf-8")))
        return bool(required and installed == required)
    except (OSError, ValueError, TypeError, AttributeError):
        return False


def _gpu_worker_running():
    # A worker may survive the desktop window, especially during an update.
    # Do not remove any managed engine while a GPU training worker is active.
    import psutil

    for process in psutil.process_iter(["cmdline"]):
        try:
            args = process.info.get("cmdline") or []
            if "--train-worker" in args and "--gpu-runtime" in args:
                return True
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return False


def _remove_runtime(path):
    if os.name == "nt":
        # Match the extended-length paths used by wheel extraction.
        absolute = str(path.resolve())
        if absolute.startswith("\\\\"):
            path = Path("\\\\?\\UNC\\" + absolute[2:])
        else:
            path = Path("\\\\?\\" + absolute)
    shutil.rmtree(path)


def _cleanup_locked(manifest, root, progress, cancelled):
    """Remove obsolete app-owned runtimes, not arbitrary directories or links."""
    if cancelled():
        raise InstallCancelled()
    if _gpu_worker_running():
        progress(0, 0, "Skipping old GPU cleanup while a training worker is running")
        return
    target = runtime_path(manifest)
    required = {wheel["sha256"] for wheel in manifest["wheels"]}
    current_stage = "install-" + manifest["id"]
    for candidate in sorted(root.iterdir()):
        if cancelled():
            raise InstallCancelled()
        if not _plain_directory(candidate, root):
            continue
        name = candidate.name
        obsolete = False
        if re.fullmatch(r"[a-f0-9]{64}", name):
            # A ready marker identifies a directory managed by ParaNAM.
            try:
                marker = json.loads((candidate / "ready.json").read_text(encoding="utf-8"))
                obsolete = (
                    marker.get("id") == name
                    and not _compatible_runtime(candidate, manifest, root, target, required)
                )
            except (OSError, ValueError, TypeError, AttributeError):
                continue
        elif re.fullmatch(r"install-[a-f0-9]{64}", name) and name != current_stage:
            # Only staging directories with the installer's receipt or extracted files.
            obsolete = (candidate / "installed-wheels.json").is_file() or (candidate / "site-packages").is_dir()
        elif re.fullmatch(r"replaced-[a-f0-9]{32}", name):
            try:
                marker = json.loads((candidate / "ready.json").read_text(encoding="utf-8"))
                obsolete = bool(re.fullmatch(r"[a-f0-9]{64}", str(marker.get("id", ""))))
            except (OSError, ValueError, TypeError, AttributeError):
                continue
        if obsolete:
            progress(0, 0, "Removing obsolete NVIDIA runtime")
            try:
                _remove_runtime(candidate)
            except OSError:
                # A locked runtime is left intact. The actual disk check below
                # accounts for the bytes that were not reclaimed.
                progress(0, 0, "An old NVIDIA runtime could not be removed (files may be in use)")
    cache = root / "downloads"
    if _plain_directory(cache, root):
        for partial in cache.iterdir():
            if cancelled():
                raise InstallCancelled()
            match = re.fullmatch(r"([a-f0-9]{64})\.partial", partial.name)
            if match and match.group(1) not in required and partial.is_file() and not partial.is_symlink():
                try:
                    partial.unlink()
                except OSError:
                    pass


def cleanup_obsolete(progress=lambda *args: None, cancelled=lambda: False):
    """Also used by the installer fast path when a compatible runtime exists."""
    from filelock import FileLock

    manifest = load_manifest()
    if not manifest:
        return
    root = runtime_root()
    if not root.is_dir():
        return
    with FileLock(str(root / "install.lock"), timeout=0):
        _cleanup_locked(manifest, root, progress, cancelled)


def _cached_bytes(cache, wheel):
    partial = cache / (wheel["sha256"] + ".partial")
    size = int(wheel.get("size", 0))
    if partial.is_file() and not partial.is_symlink():
        present = partial.stat().st_size
        if 0 <= present <= size:
            return present
    return 0


def _peak_additional_space(wheels, cache):
    """Peak additional bytes for sequential download/extract/delete.

    Return None if a wheel has no verified central-directory size metadata.
    In that case the installer checks each download and actual ZIP before
    extraction rather than inventing a compression ratio.
    """
    retained = peak = 0
    for wheel in wheels:
        if "unpacked_size" not in wheel or not wheel.get("size"):
            return None
        compressed = int(wheel["size"])
        cached = _cached_bytes(cache, wheel)
        unpacked = int(wheel["unpacked_size"])
        peak = max(peak, retained + compressed - cached + unpacked)
        retained += unpacked - cached
    return max(0, peak)


def _require_space(root, extra, operation):
    required = max(0, extra) + SPACE_MARGIN
    free = shutil.disk_usage(root).free
    if extra > 0 and free < required:
        raise RuntimeError(
            f"NVIDIA {operation} needs {required / 1024**3:.2f} GiB free "
            f"({free / 1024**3:.2f} GiB available; "
            f"free another {(required - free) / 1024**3:.2f} GiB)"
        )


def _zip_extra_bytes(archive_path, destination):
    """Read the actual archive directory; count only growth of existing files."""
    root = destination.resolve()
    extra = 0
    with zipfile.ZipFile(archive_path) as archive:
        for member in archive.infolist():
            if member.is_dir():
                continue
            relative = PurePosixPath(member.filename)
            if relative.is_absolute() or ".." in relative.parts or "\\" in member.orig_filename or ":" in member.filename:
                raise ValueError("Unsafe path in downloaded GPU package")
            parts = list(relative.parts)
            if parts and parts[0].endswith(".data") and len(parts) > 2 and parts[1] in ("purelib", "platlib"):
                parts = parts[2:]
            target = root.joinpath(*parts).resolve()
            if not target.is_relative_to(root) or stat.S_ISLNK(member.external_attr >> 16):
                raise ValueError("Unsafe link in downloaded GPU package")
            # A previous interrupted extraction may already occupy some bytes.
            # Round up new allocations to typical filesystem blocks.
            new = (member.file_size + 4095) // 4096 * 4096
            old = (target.stat().st_size // 4096 * 4096) if target.is_file() else 0
            extra += max(0, new - old)
    return extra


def ready(manifest=None):
    return installed_runtime(manifest) is not None


def remember_choice():
    root = runtime_root()
    root.mkdir(parents=True, exist_ok=True)
    _write_json(root / "setup.json", {"completed": True})


def choice_made():
    return (runtime_root() / "setup.json").is_file()


def _write_json(path, value):
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    temporary.write_text(json.dumps(value), encoding="utf-8")
    temporary.replace(path)


class _OfficialRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        validate_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _open(request):
    return urllib.request.build_opener(_OfficialRedirects()).open(request, timeout=30)


def _hash(path, cancelled):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(4 * 1024 * 1024):
            if cancelled():
                raise InstallCancelled()
            digest.update(chunk)
    return digest.hexdigest()


def _download(wheel, cache, progress, cancelled, completed, total):
    partial = cache / (wheel["sha256"] + ".partial")
    offset = partial.stat().st_size if partial.exists() else 0
    if wheel.get("size") and offset > wheel["size"]:
        partial.unlink()
        offset = 0
    if not wheel.get("size") or offset != wheel["size"]:
        headers = {"User-Agent": "ParaNAM-Trainer-GPU-Setup"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        progress(
            completed + offset,
            total,
            f"Connecting to the official source for {wheel['name']}",
        )
        with _open(urllib.request.Request(wheel["url"], headers=headers)) as response:
            if offset and response.status != 206:
                offset = 0  # Server did not accept resuming; restart safely.
            if offset and not response.headers.get("Content-Range", "").startswith(
                f"bytes {offset}-"
            ):
                raise RuntimeError(
                    "The download server returned an invalid resume range"
                )
            with partial.open("ab" if offset else "wb") as output:
                read = getattr(response, "read1", response.read)
                last_update = 0
                while chunk := read(1024 * 1024):
                    if cancelled():
                        raise InstallCancelled()
                    output.write(chunk)
                    offset += len(chunk)
                    if time.monotonic() - last_update > 0.1:
                        progress(
                            completed + offset, total, f"Downloading {wheel['name']}"
                        )
                        last_update = time.monotonic()
    if _hash(partial, cancelled) != wheel["sha256"]:
        partial.unlink()
        raise RuntimeError(
            f"Checksum verification failed for {wheel['name']}. Retry the download."
        )
    return partial


def _extract(wheel, destination, cancelled):
    root = destination.resolve()
    if os.name == "nt":
        # PyTorch wheels contain headers whose full paths can exceed MAX_PATH.
        # Use the extended namespace for extraction regardless of system policy.
        absolute = str(root)
        if not absolute.startswith("\\\\?\\"):
            if absolute.startswith("\\\\"):
                root = Path("\\\\?\\UNC\\" + absolute[2:])
            else:
                root = Path("\\\\?\\" + absolute)
    with zipfile.ZipFile(wheel) as archive:
        for member in archive.infolist():
            if cancelled():
                raise InstallCancelled()
            relative = PurePosixPath(member.filename)
            if (
                relative.is_absolute()
                or ".." in relative.parts
                or "\\" in member.orig_filename
                or ":" in member.filename
            ):
                raise ValueError("Unsafe path in downloaded GPU package")
            parts = list(relative.parts)
            if (
                parts
                and parts[0].endswith(".data")
                and len(parts) > 2
                and parts[1] in ("purelib", "platlib")
            ):
                parts = parts[2:]
            target = root.joinpath(*parts).resolve()
            if not target.is_relative_to(root) or stat.S_ISLNK(
                member.external_attr >> 16
            ):
                raise ValueError("Unsafe link in downloaded GPU package")
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as source, target.open("wb") as output:
                shutil.copyfileobj(source, output, 1024 * 1024)
            if os.name != "nt":
                target.chmod(0o755 if member.external_attr >> 16 & 0o111 else 0o644)


def worker_command(*args):
    return [
        sys.executable,
        *([] if getattr(sys, "frozen", False) else ["-m", "paranam"]),
        *map(str, args),
    ]


def probe(path, manifest):
    report = path / ("probe-" + uuid.uuid4().hex + ".json")
    environment = dict(os.environ)
    environment["PARANAM_GPU_PROBE_PATH"] = str(path.resolve())
    environment["PARANAM_GPU_PROBE_ID"] = manifest["id"]
    result = subprocess.run(
        worker_command("--gpu-probe", report),
        env=environment,
        timeout=180,
        creationflags=0x08000000 if os.name == "nt" else 0,
    )
    if not report.exists():
        raise RuntimeError("Could not start the GPU engine verification")
    data = json.loads(report.read_text(encoding="utf-8"))
    report.unlink()
    if (
        result.returncode
        or not data.get("ok")
        or data.get("torch") != manifest["torch"]
        or data.get("cuda") != manifest["cuda"]
    ):
        raise RuntimeError(
            data.get("error", "The GPU engine did not pass verification")
        )
    return data


def install(progress=lambda *args: None, cancelled=lambda: False):
    from filelock import FileLock

    manifest = load_manifest()
    if not manifest:
        raise RuntimeError("This installer has no NVIDIA component for this computer")
    root = runtime_root()
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(str(root / "install.lock"), timeout=0):
        _cleanup_locked(manifest, root, progress, cancelled)
        target = runtime_path(manifest)
        existing = installed_runtime(manifest)
        if existing is not None:
            progress(0, 0, "Checking the installed NVIDIA support")
            result = probe(existing, manifest)
            remember_choice()
            return result
        total = sum(w.get("size", 0) for w in manifest["wheels"])
        cache = root / "downloads"
        cache.mkdir(exist_ok=True)
        stage = root / ("install-" + manifest["id"])
        stage.mkdir(exist_ok=True)
        if not _plain_directory(cache, root) or not _plain_directory(stage, root):
            raise ValueError("Unsafe NVIDIA setup directory")
        state = stage / "installed-wheels.json"
        installed = set(json.loads(state.read_text())) if state.exists() else set()
        pending = [w for w in manifest["wheels"] if w["sha256"] not in installed]
        # For a fresh staging directory, the manifest's central-directory
        # sizes give the complete peak. On interrupted extraction, existing
        # files are counted precisely by the per-wheel checks below.
        if not (stage / "site-packages").exists():
            peak = _peak_additional_space(pending, cache)
            if peak is not None:
                _require_space(root, peak, "setup")
        completed = 0
        try:
            for wheel in manifest["wheels"]:
                if wheel["sha256"] in installed:
                    completed += wheel.get("size", 0)
                    continue
                if cancelled():
                    raise InstallCancelled()
                _require_space(root, max(0, int(wheel.get("size", 0)) - _cached_bytes(cache, wheel)), "download")
                archive = _download(wheel, cache, progress, cancelled, completed, total)
                progress(completed, total, f"Installing {wheel['name']}")
                _require_space(root, _zip_extra_bytes(archive, stage / "site-packages"), "extraction")
                _extract(archive, stage / "site-packages", cancelled)
                installed.add(wheel["sha256"])
                _write_json(state, sorted(installed))
                completed += wheel.get("size", archive.stat().st_size)
                archive.unlink()  # Installed files remain; avoid keeping gigabytes of duplicate archives.
            progress(total, total, "Verifying the NVIDIA training engine")
            result = probe(stage, manifest)
            _write_json(
                stage / "ready.json",
                {
                    "id": manifest["id"],
                    "python": manifest.get("python"),
                    "torch": result["torch"],
                    "cuda": result["cuda"],
                },
            )
            if target.exists():
                if not _plain_directory(target, root):
                    raise ValueError("Unsafe NVIDIA runtime destination")
                # The verified staging engine is ready; remove the obsolete
                # target rather than accumulating another multi-GiB backup.
                _remove_runtime(target)
            stage.rename(target)
            remember_choice()
            return result
        except Exception:
            # Preserve verified packages and partial downloads for Cancel/Retry.
            # The staging directory is never activated as a training runtime.
            raise


_dll_directories = []


def activate(path=None):
    """Run before importing torch, in the isolated training/probe process only."""
    if "torch" in sys.modules:
        raise RuntimeError(
            "GPU support must be selected before the training engine starts"
        )
    manifest = load_manifest()
    if not manifest:
        raise RuntimeError("No GPU component is available")
    if path is None:
        path = installed_runtime(manifest)
        if path is None:
            raise RuntimeError("Install NVIDIA support from Training settings first")
    path = Path(path).resolve()
    if not path.is_relative_to(runtime_root().resolve()):
        raise ValueError("GPU engine must be inside the application's runtime folder")
    site = path / "site-packages"
    if not (site / "torch" / "__init__.py").is_file():
        raise RuntimeError("Incomplete NVIDIA component")
    sys.path.insert(0, str(site))
    importlib.invalidate_caches()
    if os.name == "nt":
        libraries = [
            site / "torch" / "lib",
            *site.glob("nvidia/*/bin"),
            *site.glob("nvidia/*/lib"),
        ]
        for directory in libraries:
            if directory.is_dir():
                _dll_directories.append(os.add_dll_directory(str(directory)))
        os.environ["PATH"] = (
            os.pathsep.join(str(p) for p in libraries)
            + os.pathsep
            + os.environ.get("PATH", "")
        )
    return manifest, site


def write_probe(report):
    data = {}
    try:
        path = Path(os.environ["PARANAM_GPU_PROBE_PATH"])
        manifest, site = activate(path)
        if manifest["id"] != os.environ["PARANAM_GPU_PROBE_ID"]:
            raise ValueError("GPU verification manifest changed")
        import torch

        if not Path(torch.__file__).resolve().is_relative_to(site.resolve()):
            raise RuntimeError("The optional GPU engine was not loaded")
        available, hardware_error = can_compute()
        data = dict(
            ok=True,
            torch=torch.__version__,
            cuda=torch.version.cuda,
            available=available,
            hardware_error=hardware_error,
            source=str(torch.__file__),
        )
    except Exception as error:
        import traceback

        data = dict(ok=False, error=str(error), traceback=traceback.format_exc())
    Path(report).write_text(json.dumps(data), encoding="utf-8")
    return 0 if data.get("ok") else 1


def can_compute():
    import torch

    try:
        if not torch.cuda.is_available():
            return False, "No compatible NVIDIA device/driver was detected"
        if torch.ones(8, device="cuda").sum().item() != 8:
            return False, "The NVIDIA device did not pass verification"
        return True, ""
    except Exception as error:
        return False, str(error)
