import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from paranam import colab_backend as colab


def test_chunk_upload_is_bounded_checksummed_and_reuses_uploaded_parts(tmp_path, monkeypatch):
    bundle = tmp_path / "input.zip"
    payload = b"abcdefghij"
    bundle.write_bytes(payload)
    first = "chunk-00000000-" + hashlib.sha256(payload[:4]).hexdigest()
    uploaded = []
    class Contents:
        def list_dir(self, prefix):
            return {"content": [{"name": first}]}
        def upload(self, path, target):
            uploaded.append((target, Path(path).read_bytes()))
    monkeypatch.setattr(colab, "_progress", lambda *_a, **_kw: None)
    names, checksum = colab._upload_chunks(Contents(), bundle, "content/test", tmp_path, chunk_bytes=4)
    assert names[0] == first
    assert [data for _, data in uploaded] == [b"efgh", b"ij"]
    assert checksum == hashlib.sha256(payload).hexdigest()
    compile(colab._launch_code("/content/test", names, checksum), "<colab-launch>", "exec")


def test_stop_prevents_additional_upload(tmp_path):
    (tmp_path / "command.json").write_text('{"action":"stop"}')
    with pytest.raises(colab._StopRequested):
        colab._check_stop(tmp_path)


def test_integrated_cloud_dependencies():
    import sys
    if sys.version_info < (3, 12):
        pytest.skip("Cloud desktop dependencies require Python 3.12")
    from paranam.cloud_accounts import verify_cloud_clients
    verify_cloud_clients()


def test_remote_json_does_not_log_credentials():
    class Contents:
        def _request(self, *args, **kwargs):
            return {"type": "file", "format": "text", "content": '{"epoch":3}'}
    assert colab._get_json(Contents(), "content/test/progress.json") == {"epoch": 3}


def test_colab_constructs_pinned_client_without_unsupported_arguments(monkeypatch):
    import sys
    if sys.version_info < (3, 12):
        pytest.skip("Cloud dependencies require Python 3.12")
    from requests import Session
    from paranam import cloud_accounts
    from colab_cli.client import Client
    monkeypatch.setattr(cloud_accounts, "google_session", Session)
    assert isinstance(colab._new_client(), Client)


def test_colab_execute_checks_kernel_reply_without_leaking_credentials():
    class Runtime:
        def execute_code(self, code, timeout):
            assert code == "pass" and timeout == 300
            return [{"output_type": "error", "ename": "ValueError", "evalue": "SECRET"}]
    with pytest.raises(colab.ColabJobError, match="ValueError") as error:
        colab._execute(Runtime(), "pass")
    assert "SECRET" not in str(error.value)


def test_colab_automatic_full_workflow_through_official_client_interfaces(tmp_path, monkeypatch):
    # No account or GPU is necessary: exercise every orchestration stage,
    # including the previously missing kernel execution helper.
    pytest.importorskip("colab_cli.client")
    import colab_cli.contents
    import colab_cli.runtime
    from datetime import datetime, timezone
    from paranam import remote_training as remote
    identifier = "a" * 32
    remote._write(tmp_path / "instance.json", {"id": identifier})
    remote._write(tmp_path / "spec.json", {"preferences": {"colab_accelerator": "T4"}})
    calls = []
    proxy = SimpleNamespace(url="https://test.invalid", token="private",
                            expires_at=lambda: datetime.now(timezone.utc))
    assignment = SimpleNamespace(endpoint="test-runtime", runtime_proxy_info=proxy)
    class Client:
        def assign(self, *args, **kwargs):
            calls.append("allocate")
            return assignment
        def unassign(self, endpoint):
            assert endpoint == assignment.endpoint
            calls.append("release")
        def list_assignments(self):
            return [assignment]
    class Runtime:
        def __init__(self, url, token):
            assert url == proxy.url and token == proxy.token
        def execute_code(self, code, timeout):
            compile(code, "<remote>", "exec")
            if "process.wait()" in code:
                assert timeout is None
            calls.append("execute")
            return []
        def stop(self, shutdown_kernel=False):
            calls.append("close")
    class Contents:
        def __init__(self, session):
            assert session.endpoint == assignment.endpoint
        def _request(self, method, path, **kwargs):
            if path.endswith("/location.json"):
                return {"format": "text", "content": "{}"}
            if path.endswith("/launched.json"):
                raise FileNotFoundError()
            if path.endswith("/progress.json"):
                return {"content": '{"epoch":1,"epochs":1}'}
            if path.endswith("/exit.json"):
                return {"content": '{"code":0}'}
            raise FileNotFoundError()
        def list_dir(self, prefix):
            return {"content": []}
        def upload(self, path, target):
            assert Path(path).read_bytes() == b"bundle"
            calls.append("upload")
        def download(self, source, destination):
            assert source.endswith(remote.RESULT)
            Path(destination).write_bytes(b"result")
            calls.append("download")
    def prepare(job):
        path = job / "remote" / remote.INPUT
        path.write_bytes(b"bundle")
        return path
    def imported(job, result):
        assert result.read_bytes() == b"result"
        calls.append("import")
    monkeypatch.setattr(colab, "_new_client", Client)
    monkeypatch.setattr(colab_cli.contents, "ContentsClient", Contents)
    monkeypatch.setattr(colab_cli.runtime, "ColabRuntime", Runtime)
    monkeypatch.setattr(colab, "prepare", prepare)
    monkeypatch.setattr(colab, "import_result", imported)
    colab.run_colab(tmp_path)
    assert calls == ["allocate", "execute", "execute", "upload", "execute", "close",
                     "download", "release", "import"]
    assert remote._read(tmp_path / "colab.json")["released"]



def test_colab_checkpoint_overlay_is_opaque_and_bound_to_instance(tmp_path):
    import json
    import zipfile
    identifier = "a" * 32
    base = tmp_path / "input.zip"
    saved = tmp_path / colab.CHECKPOINT
    target = tmp_path / "resumed.zip"
    with zipfile.ZipFile(base, "w") as archive:
        archive.writestr("source/nam/__init__.py", "")
        archive.writestr("instance-id.txt", identifier)
    with zipfile.ZipFile(saved, "w") as archive:
        archive.writestr("instance-id.txt", identifier)
        archive.writestr("progress.json", json.dumps({"status": "paused", "completed_epoch": 3}))
        archive.writestr("resume-0.ckpt", b"opaque checkpoint")
        archive.writestr("member-0/size-checkpoints/full.ckpt", b"best")
    colab._resume_bundle(base, saved, target, identifier)
    with zipfile.ZipFile(target) as archive:
        assert archive.read("resume-0.ckpt") == b"opaque checkpoint"
        assert archive.read("member-0/size-checkpoints/full.ckpt") == b"best"
        assert archive.read("instance-id.txt").decode() == identifier
    with pytest.raises(colab.ColabJobError):
        colab._resume_bundle(base, saved, target, "b" * 32)
    assert not colab._checkpoint_member("member-0/../source/evil.py")
    assert not colab._checkpoint_member("source/nam/__init__.py")
    compile(colab._pause_command_code("/content/test"), "<pause>", "exec")
    compile(colab._checkpoint_code("/content/test"), "<checkpoint>", "exec")


def test_pause_before_colab_launch(tmp_path):
    (tmp_path / "command.json").write_text('{"action":"pause"}')
    with pytest.raises(colab._PauseRequested):
        colab._check_stop(tmp_path)



def test_colab_pause_downloads_before_releasing_runtime(tmp_path, monkeypatch):
    import json
    import shutil
    import zipfile
    pytest.importorskip("colab_cli.client")
    import colab_cli.contents
    import colab_cli.runtime
    from datetime import datetime, timezone
    from paranam import remote_training as remote

    identifier = "a" * 32
    remote._write(tmp_path / "instance.json", {"id": identifier})
    remote._write(tmp_path / "spec.json", {"preferences": {"colab_accelerator": "T4"}})
    remote._write(tmp_path / "colab.json", {"endpoint": "runtime", "contents_prefix": "test", "released": False})
    remote._write(tmp_path / "command.json", {"action": "pause"})
    work = tmp_path / "fake-runtime" / "work"
    work.mkdir(parents=True)
    (work / "instance-id.txt").write_text(identifier)
    (work / "resume-0.ckpt").write_bytes(b"checkpoint")
    (work / "progress.json").write_text(json.dumps({"status": "running", "epoch": 3}))
    calls = []
    proxy = SimpleNamespace(url="https://test.invalid", token="private",
                            expires_at=lambda: datetime.now(timezone.utc))
    assignment = SimpleNamespace(endpoint="runtime", runtime_proxy_info=proxy)
    class Client:
        def list_assignments(self):
            return [assignment]
        def unassign(self, endpoint):
            assert (tmp_path / "remote" / colab.CHECKPOINT).is_file()
            calls.append("release")
    pause_code = colab._pause_command_code
    checkpoint_code = colab._checkpoint_code
    monkeypatch.setattr(colab, "_pause_command_code", lambda _: pause_code(str(work.parent)))
    monkeypatch.setattr(colab, "_checkpoint_code", lambda _: checkpoint_code(str(work.parent)))
    class Runtime:
        def __init__(self, *_):
            pass
        def execute_code(self, code, timeout):
            exec(compile(code, "<fake-runtime>", "exec"), {})
            if "command.json" in code:
                assert json.loads((work / "command.json").read_text()) == {"action": "pause"}
                (work / "progress.json").write_text(json.dumps({"status": "paused", "epoch": 3}))
                calls.append("pause")
            else:
                calls.append("archive")
            return []
        def stop(self, shutdown_kernel=False):
            pass
    class Contents:
        def __init__(self, *_):
            pass
        def _request(self, method, path, **kwargs):
            if path.endswith("launched.json"):
                return {"content": {"pid": 1}}
            if path.endswith("progress.json"):
                return {"content": json.loads((work / "progress.json").read_text())}
            if path.endswith("exit.json") and "pause" in calls:
                return {"content": {"code": 0}}
            raise FileNotFoundError()
        def download(self, source, destination):
            assert source.endswith(colab.CHECKPOINT)
            shutil.copyfile(work.parent / colab.CHECKPOINT, destination)
            calls.append("download")
    monkeypatch.setattr(colab, "_new_client", Client)
    monkeypatch.setattr(colab_cli.contents, "ContentsClient", Contents)
    monkeypatch.setattr(colab_cli.runtime, "ColabRuntime", Runtime)
    monkeypatch.setattr(colab.time, "sleep", lambda _: None)
    colab.run_colab(tmp_path)
    assert calls == ["pause", "archive", "download", "release"]
    assert remote._read(tmp_path / "progress.json")["status"] == "paused"
    assert remote._read(tmp_path / "colab.json")["released"]
    with zipfile.ZipFile(tmp_path / "remote" / colab.CHECKPOINT) as archive:
        assert archive.read("resume-0.ckpt") == b"checkpoint"


def test_colab_recovers_assignment_by_notebook_id_when_listing_omits_it():
    pytest.importorskip("colab_cli.client")
    from datetime import datetime, timezone
    import uuid

    allocation = uuid.uuid4()
    proxy = SimpleNamespace(url="https://test.invalid", token="private",
                            expires_at=lambda: datetime.now(timezone.utc))
    assignment = SimpleNamespace(endpoint="existing-runtime", runtime_proxy_info=proxy)

    class Client:
        def list_assignments(self):
            return []

        def _get_assignment(self, notebook, variant, accelerator, shape):
            assert notebook == allocation
            assert variant.value == "GPU"
            return assignment

    state = {"endpoint": assignment.endpoint, "allocation_id": str(allocation)}
    assert colab._connection(Client(), state, "job", None).endpoint == assignment.endpoint


@pytest.mark.parametrize("proxy_alive", [True, False])
def test_colab_does_not_replace_a_runtime_after_a_missed_refresh(tmp_path, monkeypatch, proxy_alive):
    pytest.importorskip("colab_cli.client")
    import colab_cli.contents
    from datetime import datetime, timezone
    from paranam import remote_training as remote

    identifier = "a" * 32
    remote._write(tmp_path / "instance.json", {"id": identifier})
    remote._write(tmp_path / "spec.json", {"preferences": {"device": "colab_auto", "cloud_training_engine": "vulkan",
                                                        "colab_accelerator": "T4"}})
    remote._write(tmp_path / "colab.json", {"endpoint": "existing-runtime", "contents_prefix": "training"})
    proxy = SimpleNamespace(url="https://test.invalid", token="private",
                            expires_at=lambda: datetime.now(timezone.utc))
    assignment = SimpleNamespace(endpoint="existing-runtime", runtime_proxy_info=proxy)
    ticks = [1]
    listings = []
    released = []

    class Client:
        def list_assignments(self):
            listings.append(True)
            return [assignment] if len(listings) == 1 else []

        def assign(self, *args, **kwargs):
            pytest.fail("A poll must not allocate a replacement runtime")

        def unassign(self, endpoint):
            released.append(endpoint)

    class Contents:
        def __init__(self, connection):
            assert connection.endpoint == assignment.endpoint

        def _request(self, method, path, **kwargs):
            if ticks[0] == 1 and path.endswith("/launched.json"):
                return {"content": {"pid": 100}}
            if proxy_alive and path.endswith("/progress.json"):
                return {"content": {"status": "running", "epoch": 4, "epochs": 4,
                                    "completed_epoch": 3}}
            if proxy_alive and ticks[0] > colab.RECONNECT_GRACE and path.endswith("/exit.json"):
                return {"content": {"code": 0}}
            raise FileNotFoundError()

        def download(self, source, destination):
            if source.endswith(colab.LIVE_CHECKPOINT):
                import json
                import zipfile
                with zipfile.ZipFile(destination, "w") as archive:
                    archive.writestr("instance-id.txt", identifier)
                    archive.writestr("progress.json", json.dumps({"status": "paused", "completed_epoch": 3}))
                    archive.writestr("resume-0.ckpt", b"checkpoint")
            else:
                assert source.endswith(remote.RESULT)
                Path(destination).write_bytes(b"result")

    monkeypatch.setattr(colab, "_new_client", Client)
    monkeypatch.setattr(colab_cli.contents, "ContentsClient", Contents)
    monkeypatch.setattr(colab, "_proxy_refresh_at", lambda _: 0)
    monkeypatch.setattr(colab.time, "monotonic", lambda: ticks[0])
    monkeypatch.setattr(colab.time, "sleep", lambda duration: ticks.__setitem__(0, ticks[0] + duration))
    monkeypatch.setattr(colab, "import_result", lambda job, result: None)

    if proxy_alive:
        colab.run_colab(tmp_path)
        assert released == [assignment.endpoint]
        import zipfile
        with zipfile.ZipFile(tmp_path / "remote" / colab.CHECKPOINT) as archive:
            assert archive.read("resume-0.ckpt") == b"checkpoint"
    else:
        with pytest.raises(colab._RuntimeExpired, match="training files are unreachable"):
            colab.run_colab(tmp_path)
        assert not released
        assert remote._read(tmp_path / "colab.json")["endpoint"] == assignment.endpoint
    assert len(listings) > 2


@pytest.mark.parametrize("static", [False, True])
def test_bolt_cloud_checkpoint_round_trip(tmp_path, static):
    from paranam import colab_backend as colab
    import zipfile
    import json
    work = tmp_path / "work"
    work.mkdir()
    (work / "instance-id.txt").write_text("bolt-job")
    (work / "progress.json").write_text(json.dumps({"status": "paused", "completed_epoch": 2}))
    part = work / "bolt-0" if static else work
    part.mkdir(exist_ok=True)
    (part / "pnam-resume.bin").write_bytes(b"opaque Bolt state")
    (part / "resume-0.json").write_text('{"completed_epoch": 2}')
    (part / "member-0").mkdir()
    (part / "member-0" / "model_parametric.pnam").write_bytes(b"best model")
    exec(compile(colab._checkpoint_code(str(tmp_path)), "<checkpoint>", "exec"), {})
    source = tmp_path / colab.CHECKPOINT
    prefix = "bolt-0/" if static else ""
    with zipfile.ZipFile(source) as archive:
        names = colab._checkpoint_entries(archive, "bolt-job")
        assert prefix + "pnam-resume.bin" in names
        assert archive.read(prefix + "pnam-resume.bin") == b"opaque Bolt state"
    bundle = tmp_path / "original.zip"
    with zipfile.ZipFile(bundle, "w") as archive:
        archive.writestr("spec.json", '{"remote_engine": "bolt"}')
    restored = colab._resume_bundle(bundle, source, tmp_path / "restored.zip", "bolt-job")
    with zipfile.ZipFile(restored) as archive:
        assert archive.read(prefix + "pnam-resume.bin") == b"opaque Bolt state"
        assert archive.read(prefix + "member-0/model_parametric.pnam") == b"best model"
    with zipfile.ZipFile(source, "a") as archive:
        archive.writestr("resume-0.ckpt", b"legacy state")
    with zipfile.ZipFile(source) as archive:
        with pytest.raises(colab.ColabJobError, match="incomplete"):
            colab._checkpoint_entries(archive, "bolt-job")
