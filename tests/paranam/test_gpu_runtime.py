import hashlib
import json
from pathlib import Path
import zipfile

import pytest

from paranam import gpu_runtime as gpu


@pytest.mark.parametrize(
    "url",
    [
        "http://download.pytorch.org/a",
        "https://evil.test/a",
        "https://download.pytorch.org.evil.test/a",
        "https://user:pass@download.pytorch.org/a",
    ],
)
def test_gpu_download_requires_official_https(url):
    with pytest.raises(ValueError):
        gpu.validate_url(url)


@pytest.mark.parametrize(
    "name", ["../escape", "/absolute", "x/../../escape", "C:/escape", "x\\escape"]
)
def test_gpu_archive_cannot_escape_runtime(tmp_path, name):
    wheel = tmp_path / "unsafe.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        info = zipfile.ZipInfo()
        info.filename = name
        archive.writestr(info, b"bad")
    with pytest.raises(ValueError):
        gpu._extract(wheel, tmp_path / "runtime", lambda: False)
    assert not (tmp_path / "escape").exists()


def test_cancel_retry_install_is_atomic_and_reuses_existing_engine(
    tmp_path, monkeypatch
):
    wheel = tmp_path / "torch.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("torch/__init__.py", "# diagnostic engine")
        archive.writestr("torch-2.dist-info/LICENSE", "license")
    sha = hashlib.sha256(wheel.read_bytes()).hexdigest()
    manifest = {
        "torch": "2.10.0+cu128",
        "cuda": "12.8",
        "wheels": [{"name": "torch", "size": wheel.stat().st_size, "sha256": sha}],
    }
    manifest["id"] = gpu.manifest_id(manifest)
    monkeypatch.setenv("PARANAM_RUNTIME_ROOT", str(tmp_path / "managed"))
    monkeypatch.setattr(gpu, "load_manifest", lambda: manifest)
    downloads = []

    def download(*args):
        downloads.append(True)
        copy = tmp_path / "download.whl"
        copy.write_bytes(wheel.read_bytes())
        return copy

    monkeypatch.setattr(gpu, "_download", download)

    def bad_probe(*args):
        raise RuntimeError("interrupted verification")

    monkeypatch.setattr(gpu, "probe", bad_probe)
    with pytest.raises(RuntimeError, match="interrupted"):
        gpu.install()
    assert not gpu.ready()
    result = {"torch": manifest["torch"], "cuda": "12.8", "available": False}
    monkeypatch.setattr(gpu, "probe", lambda *a: result)
    assert gpu.install() == result
    assert gpu.ready() and len(downloads) == 1
    assert gpu.install() == result and len(downloads) == 1
    assert (
        gpu.runtime_path(manifest) / "site-packages/torch-2.dist-info/LICENSE"
    ).is_file()
    assert gpu.choice_made()


def test_cancel_never_marks_gpu_component_ready(tmp_path, monkeypatch):
    manifest = {"id": "a" * 64, "wheels": [{"sha256": "b" * 64, "size": 1}]}
    monkeypatch.setenv("PARANAM_RUNTIME_ROOT", str(tmp_path))
    monkeypatch.setattr(gpu, "load_manifest", lambda: manifest)
    with pytest.raises(gpu.InstallCancelled):
        gpu.install(cancelled=lambda: True)
    assert not gpu.ready()


def installed_engine(tmp_path, monkeypatch):
    manifest = {
        "platform": "windows-x86_64",
        "python": "3.11",
        "torch": "2.10.0+cu128",
        "cuda": "12.8",
        "wheels": [
            {
                "name": "torch",
                "sha256": "b" * 64,
                "url": "https://download.pytorch.org/old.whl",
                "size": 100,
            }
        ],
    }
    manifest["id"] = gpu.manifest_id(manifest)
    monkeypatch.setenv("PARANAM_RUNTIME_ROOT", str(tmp_path))
    target = gpu.runtime_path(manifest)
    package = target / "site-packages/torch"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("# installed GPU engine")
    (target / "ready.json").write_text(
        json.dumps(
            {"id": manifest["id"], "torch": manifest["torch"], "cuda": manifest["cuda"]}
        )
    )
    (target / "installed-wheels.json").write_text(json.dumps(["b" * 64]))
    return manifest, target


def test_app_update_reuses_020_engine_without_download_or_reinstallation(
    tmp_path, monkeypatch
):
    manifest, target = installed_engine(tmp_path, monkeypatch)
    original = (target / "site-packages/torch/__init__.py").read_bytes()
    manifest["wheels"][0].update(
        url="https://download-r2.pytorch.org/new.whl", size=101
    )
    manifest["id"] = gpu.manifest_id(manifest)
    monkeypatch.setattr(gpu, "load_manifest", lambda: manifest)

    def forbidden(*args):
        pytest.fail(
            "Updating the app must not download or reinstall an unchanged GPU engine"
        )

    monkeypatch.setattr(gpu, "_download", forbidden)
    monkeypatch.setattr(gpu, "_extract", forbidden)
    checks = []
    result = dict(torch=manifest["torch"], cuda="12.8", available=True)

    def probe(path, current):
        checks.append(path)
        assert current == manifest
        return result

    monkeypatch.setattr(gpu, "probe", probe)
    assert gpu.ready()
    assert gpu.install() == result
    assert checks == [target]
    assert gpu.installed_runtime() == target
    assert not gpu.runtime_path(manifest).exists()
    assert (target / "site-packages/torch/__init__.py").read_bytes() == original


@pytest.mark.parametrize("change", ["torch", "cuda", "wheel", "incomplete"])
def test_update_does_not_reuse_different_or_incomplete_engines(
    tmp_path, monkeypatch, change
):
    manifest, target = installed_engine(tmp_path, monkeypatch)
    if change == "wheel":
        manifest["wheels"][0]["sha256"] = "c" * 64
    elif change == "incomplete":
        (target / "ready.json").unlink()
    else:
        manifest[change] = "different"
    manifest["id"] = gpu.manifest_id(manifest)
    assert gpu.installed_runtime(manifest) is None


def test_cpu_choice_does_not_start_download(qapp, tmp_path, monkeypatch):
    from paranam.gpu_setup import GPUSetupDialog

    monkeypatch.setenv("PARANAM_RUNTIME_ROOT", str(tmp_path))
    monkeypatch.setattr(gpu, "load_manifest", lambda: None)
    dialog = GPUSetupDialog()
    dialog.start_or_finish()
    assert dialog.worker is None
    assert gpu.choice_made()


def test_escape_requests_cancellation_before_closing(qapp, tmp_path, monkeypatch):
    import threading
    from paranam.gpu_setup import GPUSetupDialog

    monkeypatch.setenv("PARANAM_RUNTIME_ROOT", str(tmp_path))
    monkeypatch.setattr(gpu, "load_manifest", lambda: None)
    dialog = GPUSetupDialog()

    class ActiveWorker:
        cancel_event = threading.Event()

        def isRunning(self):
            return True

    dialog.worker = ActiveWorker()
    dialog.reject()
    assert dialog.worker.cancel_event.is_set()
    assert not gpu.choice_made()
    dialog.worker = None


def test_download_resume_and_checksum(tmp_path, monkeypatch):
    import io

    content = b"verified official package"
    sha = hashlib.sha256(content).hexdigest()
    wheel = dict(
        name="torch",
        sha256=sha,
        size=len(content),
        url="https://download.pytorch.org/package.whl",
    )
    partial = tmp_path / (sha + ".partial")
    partial.write_bytes(content[:8])

    class Response(io.BytesIO):
        status = 206
        headers = {"Content-Range": f"bytes 8-{len(content)-1}/{len(content)}"}

    def open_request(request):
        assert request.get_header("Range") == "bytes=8-"
        return Response(content[8:])

    monkeypatch.setattr(gpu, "_open", open_request)
    result = gpu._download(
        wheel, tmp_path, lambda *a: None, lambda: False, 0, len(content)
    )
    assert result.read_bytes() == content
    partial.write_bytes(b"x" * len(content))
    with pytest.raises(RuntimeError, match="Checksum"):
        gpu._download(wheel, tmp_path, lambda *a: None, lambda: False, 0, len(content))
    assert not partial.exists()



def test_runtime_cannot_reuse_different_python_abi(tmp_path, monkeypatch):
    manifest, target = installed_engine(tmp_path, monkeypatch)
    marker = json.loads((target / "ready.json").read_text(encoding="utf-8"))
    marker["python"] = "3.11"
    (target / "ready.json").write_text(json.dumps(marker))
    new = {**manifest, "python": "3.12"}
    new["id"] = gpu.manifest_id(new)
    assert gpu.installed_runtime(new) is None



def test_cleanup_removes_old_abi_preserves_current_cache_and_unrelated_paths(tmp_path, monkeypatch):
    old, old_path = installed_engine(tmp_path, monkeypatch)
    current = {**old, "python": "3.12", "wheels": [{"name": "torch", "sha256": "c" * 64, "size": 100}]}
    current["id"] = gpu.manifest_id(current)
    root = gpu.runtime_root()
    cache = root / "downloads"
    cache.mkdir()
    obsolete_download = cache / ("b" * 64 + ".partial")
    obsolete_download.write_bytes(b"old")
    current_download = cache / ("c" * 64 + ".partial")
    current_download.write_bytes(b"current")
    current_stage = root / ("install-" + current["id"])
    current_stage.mkdir()
    obsolete_stage = root / ("install-" + old["id"])
    obsolete_stage.mkdir()
    (obsolete_stage / "installed-wheels.json").write_text("[]")
    unrelated = root / ("d" * 64)
    unrelated.mkdir()
    (unrelated / "notes.txt").write_text("keep")
    monkeypatch.setattr(gpu, "load_manifest", lambda: current)
    monkeypatch.setattr(gpu, "_gpu_worker_running", lambda: False)
    gpu.cleanup_obsolete()
    assert not old_path.exists()
    assert not obsolete_download.exists()
    assert not obsolete_stage.exists()
    assert current_download.read_bytes() == b"current"
    assert current_stage.is_dir()
    assert (unrelated / "notes.txt").read_text() == "keep"


def test_cleanup_preserves_compatible_legacy_runtime_and_active_worker(tmp_path, monkeypatch):
    old, old_path = installed_engine(tmp_path, monkeypatch)
    current = {**old, "wheels": [{**old["wheels"][0], "size": 101, "unpacked_size": 500}]}
    current["id"] = gpu.manifest_id(current)
    monkeypatch.setattr(gpu, "load_manifest", lambda: current)
    monkeypatch.setattr(gpu, "_gpu_worker_running", lambda: False)
    gpu.cleanup_obsolete()
    assert old_path.is_dir()
    current["wheels"] = [{**old["wheels"][0], "sha256": "c" * 64}]
    current["id"] = gpu.manifest_id(current)
    monkeypatch.setattr(gpu, "_gpu_worker_running", lambda: True)
    gpu.cleanup_obsolete()
    assert old_path.is_dir()


def test_peak_space_accounts_for_sequential_archives_and_cached_bytes(tmp_path):
    wheels = [
        {"sha256": "a" * 64, "size": 100, "unpacked_size": 220},
        {"sha256": "b" * 64, "size": 80, "unpacked_size": 140},
    ]
    (tmp_path / ("a" * 64 + ".partial")).write_bytes(b"x" * 60)
    (tmp_path / ("b" * 64 + ".partial")).write_bytes(b"x" * 20)
    # First peak 40 + 220 = 260; after deleting first archive,
    # net 220 - 60 = 160. Second peak 160 + 60 + 140 = 360.
    assert gpu._peak_additional_space(wheels, tmp_path) == 360
    assert gpu._peak_additional_space([{"size": 100}], tmp_path) is None


def test_extraction_counts_actual_growth_and_not_entire_download(tmp_path):
    archive = tmp_path / "engine.whl"
    stage = tmp_path / "stage"
    (stage / "torch").mkdir(parents=True)
    (stage / "torch" / "already.bin").write_bytes(b"x" * 8192)
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("torch/already.bin", b"x" * 8192)
        z.writestr("torch/new.bin", b"x" * 9000)
    assert gpu._zip_extra_bytes(archive, stage) == 12288


def test_space_guard_reports_only_additional_missing_space(tmp_path, monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setattr(gpu, "SPACE_MARGIN", 100)
    monkeypatch.setattr(gpu.shutil, "disk_usage", lambda _: SimpleNamespace(free=500))
    gpu._require_space(tmp_path, 400, "extraction")
    with pytest.raises(RuntimeError, match="free another"):
        gpu._require_space(tmp_path, 401, "extraction")
