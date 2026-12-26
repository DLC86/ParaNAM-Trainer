import json

from paranam import gpu_runtime, legacy_gpu_cleanup


def make_runtime(root, name, receipt):
    path = root / name
    path.mkdir()
    (path / "ready.json").write_text(json.dumps(receipt), encoding="utf-8")
    (path / "payload").write_bytes(b"old runtime")
    return path


def test_removes_only_managed_legacy_gpu_runtimes(tmp_path, monkeypatch):
    monkeypatch.setenv("PARANAM_RUNTIME_ROOT", str(tmp_path))
    monkeypatch.setattr(gpu_runtime, "_gpu_worker_running", lambda: False)
    identifier = "a" * 64
    old = make_runtime(tmp_path, identifier, {"id": identifier, "torch": "2.10", "cuda": "12.8"})
    unrecognized = make_runtime(tmp_path, "b" * 64, {"id": "b" * 64, "torch": "2.10", "cuda": None})
    unrelated = make_runtime(tmp_path, "my-data", {"id": identifier, "torch": "2.10", "cuda": "12.8"})
    stage = tmp_path / ("install-" + "c" * 64)
    stage.mkdir()
    (stage / "installed-wheels.json").write_text(json.dumps(["d" * 64]), encoding="utf-8")
    legacy_gpu_cleanup.remove_legacy_gpu_runtime()
    assert not old.exists() and not stage.exists()
    assert unrecognized.exists() and unrelated.exists()


def test_preserves_runtime_while_training(tmp_path, monkeypatch):
    monkeypatch.setenv("PARANAM_RUNTIME_ROOT", str(tmp_path))
    monkeypatch.setattr(gpu_runtime, "_gpu_worker_running", lambda: True)
    identifier = "a" * 64
    old = make_runtime(tmp_path, identifier, {"id": identifier, "torch": "2.10", "cuda": "12.8"})
    legacy_gpu_cleanup.remove_legacy_gpu_runtime()
    assert old.exists()


def test_installer_requests_cleanup(monkeypatch):
    from paranam.installer_gpu import configure

    calls = []
    monkeypatch.setattr(legacy_gpu_cleanup, "remove_legacy_gpu_runtime", lambda: calls.append(True))
    assert configure(False) == 0
    assert calls == [True]
