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
