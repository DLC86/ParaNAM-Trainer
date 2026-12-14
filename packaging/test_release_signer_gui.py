"""Standalone signer tests: no network or production private key required."""
import base64
import json
from pathlib import Path
import sys

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "paranam"))
import release_signer_gui as gui


def fixture_key(tmp_path, monkeypatch):
    key = Ed25519PrivateKey.generate()
    public = base64.b64encode(key.public_key().public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw)).decode()
    monkeypatch.setattr(gui, "PUBLIC_KEY", public)
    monkeypatch.setattr(gui.auth, "PUBLIC_KEY", public)
    path = tmp_path / "key.pem"
    path.write_bytes(key.private_bytes(serialization.Encoding.PEM,
                                      serialization.PrivateFormat.PKCS8,
                                      serialization.BestAvailableEncryption(b"test-passphrase")))
    return path, public


def records():
    return {f"ParaNAM-Trainer-0.9.7-{s}": {
        "id": i + 1, "name": f"ParaNAM-Trainer-0.9.7-{s}",
        "state": "uploaded", "size": i + 1, "digest": "sha256:" + f"{i:064x}",
    } for i, s in enumerate(gui.core.INSTALLER_SUFFIXES)}


def test_local_signature_and_wrong_password(tmp_path, monkeypatch):
    key, _ = fixture_key(tmp_path, monkeypatch)
    output = tmp_path / "release-manifest.json"
    with pytest.raises(ValueError):
        gui.sign_manifest(key, "wrong", "0.9.7", records(), output)
    assert not output.exists()
    gui.sign_manifest(key, "test-passphrase", "0.9.7", records(), output)
    gui.core.verify_manifest(output, "0.9.7", records(), gui.AUTH)
    monkeypatch.setattr(gui, "PUBLIC_KEY", base64.b64encode(b"x" * 32).decode())
    with pytest.raises(ValueError, match="does not match"):
        gui.sign_manifest(key, "test-passphrase", "0.9.7", records(), output)


def test_remote_key_is_parsed_not_executed(monkeypatch, tmp_path):
    p = tmp_path / "unexpected"
    source = f"PUBLIC_KEY = {gui.PUBLIC_KEY!r}\nopen({str(p)!r}, 'w').write('unsafe')"
    def api(_):
        return {"encoding": "base64", "size": len(source),
                "content": base64.b64encode(source.encode()).decode()}
    monkeypatch.setattr(gui.core, "api", api)
    gui.verify_source_key("a" * 40)
    assert not p.exists()
    source = "PUBLIC_KEY = 'different'"
    with pytest.raises(ValueError, match="does not contain"):
        gui.verify_source_key("a" * 40)


def test_workflow_validation_and_environment(monkeypatch):
    assert gui.workflow_for("v0.9.7") == ".github/workflows/release-v097-draft.yml"
    assert gui.workflow_for("v0.10.0") == ".github/workflows/release-v0100-draft.yml"
    with pytest.raises(ValueError):
        gui.workflow_for("v0.9.7", "../evil.yml")
    monkeypatch.setenv("GH_TOKEN", "do-not-inherit")
    monkeypatch.setenv("GH_CONFIG_DIR", "untrusted")
    env = gui.gh_environment()
    assert "GH_TOKEN" not in env
    assert env["GH_CONFIG_DIR"] != "untrusted"


def test_full_signing_flow_and_abort_on_changed_assets(tmp_path, monkeypatch):
    key, _ = fixture_key(tmp_path, monkeypatch)
    assets = records()
    manifest = None
    uploaded_bytes = None
    commit = "a" * 40
    tag = "v0.9.7"
    release = {"id": 19, "tag_name": tag, "draft": True, "prerelease": False,
               "target_commitish": commit}
    monkeypatch.setattr(gui, "account", lambda: "maintainer")
    monkeypatch.setattr(gui, "verify_source_key", lambda _: None)
    monkeypatch.setattr(gui.core, "api", lambda *a: [[release]])
    monkeypatch.setattr(gui.core, "check_build", lambda *a: ("release-branch", 21))
    monkeypatch.setattr(gui.core, "snapshot", lambda *a: (assets, manifest))
    def download(asset, path):
        if asset["name"] == gui.core.MANIFEST:
            path.write_bytes(uploaded_bytes)
        else:
            path.write_bytes(b"fake installer")
    monkeypatch.setattr(gui.core, "download_asset", download)
    calls = []
    def gh(*args):
        nonlocal manifest, uploaded_bytes
        calls.append(args[0])
        if args[:2] == ("release", "upload"):
            output = Path(args[3])
            uploaded_bytes = output.read_bytes()
            manifest = {"id": 99, "name": gui.core.MANIFEST, "state": "uploaded",
                        "size": len(uploaded_bytes), "digest": gui.core.local_digest(output)}
    monkeypatch.setattr(gui, "gh", gh)
    result = gui.process("", key, "", False, lambda _: None, lambda *a: True,
                         lambda: "test-passphrase")
    assert "uploaded and verified" in result
    assert calls.count("attestation") == 5 and calls.count("release") == 1
    assert gui.process("", key, "", False, lambda _: None, lambda *a: pytest.fail("approve"),
                       lambda: pytest.fail("password")).startswith(tag + ": existing signature")
    # Change the manifest snapshot immediately after download, before approval.
    original = manifest
    def unstable(*a):
        nonlocal manifest
        current = manifest
        manifest = None if current else original
        return assets, current
    monkeypatch.setattr(gui.core, "snapshot", unstable)
    with pytest.raises(ValueError, match="changed"):
        gui.process("", key, "", False, lambda _: None, lambda *a: pytest.fail("approve"),
                    lambda: pytest.fail("password"))
