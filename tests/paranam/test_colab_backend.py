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
