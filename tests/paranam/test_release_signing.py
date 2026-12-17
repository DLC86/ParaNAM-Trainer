"""Regression tests for the local draft signer; no network or private publisher key."""
import base64
import importlib.util
import json
from pathlib import Path

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from paranam import release_auth


def _load():
    path = Path(__file__).resolve().parents[2] / "packaging" / "sign_draft_release.py"
    spec = importlib.util.spec_from_file_location("sign_draft_release", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


signer = _load()
COMMIT = "a" * 40


def _draft(tag="v0.9.7", **changes):
    return {"id": 19, "tag_name": tag, "draft": True, "prerelease": False,
            "target_commitish": COMMIT, **changes}


def _assets():
    return [{"id": i + 1, "name": f"ParaNAM-Trainer-0.9.7-{suffix}",
             "state": "uploaded", "size": 20 + i, "digest": "sha256:" + f"{i:064x}"}
            for i, suffix in enumerate(signer.INSTALLER_SUFFIXES)]


def test_selects_highest_stable_draft_and_explicit_version():
    old, new = _draft(), _draft("v0.10.0")
    published = dict(_draft("v1.0.0"), draft=False)
    assert signer.select_draft([old, new, published]) == new
    assert signer.select_draft([old, new], "v0.9.7") == old
    with pytest.raises(ValueError, match="Multiple"):
        signer.select_draft([old, old])


def test_rejects_stale_incomplete_or_changing_draft():
    assets = _assets()
    records, manifest = signer.installer_records(_draft(), assets, COMMIT)
    assert len(records) == 5 and manifest is None
    with pytest.raises(ValueError, match="source differs"):
        signer.installer_records(_draft(), assets, "b" * 40)
    with pytest.raises(ValueError, match="Missing"):
        signer.installer_records(_draft(), assets[:-1], COMMIT)
    with pytest.raises(ValueError, match="replacement"):
        signer.installer_records(_draft(), assets + [
            dict(assets[0], name=assets[0]["name"] + ".staged-12-1")], COMMIT)
    with pytest.raises(ValueError, match="Incomplete"):
        signer.installer_records(_draft(), [dict(assets[0], digest=None), *assets[1:]], COMMIT)
    with pytest.raises(ValueError, match="no longer a draft"):
        signer.installer_records(dict(_draft(), draft=False), assets, COMMIT)


def test_verifies_manifest_for_exact_asset_set(tmp_path, monkeypatch):
    records, _ = signer.installer_records(_draft(), _assets(), COMMIT)
    key = Ed25519PrivateKey.generate()
    public = key.public_key().public_bytes(serialization.Encoding.Raw,
                                           serialization.PublicFormat.Raw)
    monkeypatch.setattr(release_auth, "PUBLIC_KEY", base64.b64encode(public).decode())
    auth = {"verify_asset": release_auth.verify_asset}
    document = {"schema": 1, "repository": signer.REPO, "version": "0.9.7",
                "assets": {n: {"size": a["size"], "digest": a["digest"]}
                           for n, a in records.items()}}
    path = tmp_path / signer.MANIFEST

    def write(doc):
        payload = json.dumps(doc).encode()
        path.write_text(json.dumps({"payload": base64.b64encode(payload).decode(),
                                    "signature": base64.b64encode(key.sign(payload)).decode()}))

    write(document)
    signer.verify_manifest(path, "0.9.7", records, auth)
    with pytest.raises(ValueError, match="exactly"):
        signer.verify_manifest(path, "0.9.8", records, auth)
    document["assets"].pop(next(iter(records)))
    write(document)
    with pytest.raises(ValueError, match="exactly"):
        signer.verify_manifest(path, "0.9.7", records, auth)


def test_requires_successful_latest_runs_and_current_branch(monkeypatch):
    workflow = ".github/workflows/release-v097-draft.yml"
    tests = ".github/workflows/paranam-tests.yml"
    branch = "feature/0.9.7-capture-recheck"
    base = dict(head_sha=COMMIT, head_branch=branch, status="completed",
                conclusion="success", run_number=1, run_attempt=1)
    runs = [dict(base, id=1, path=workflow), dict(base, id=2, path=tests)]
    live = {"object": {"sha": COMMIT}}
    monkeypatch.setattr(signer, "api", lambda endpoint: (
        {"workflow_runs": runs} if "actions/runs" in endpoint else live))
    assert signer.check_build(COMMIT, workflow) == (branch, 1)
    runs.append(dict(base, id=3, path=workflow, run_number=2, status="in_progress",
                     conclusion=None))
    with pytest.raises(ValueError, match="not successful"):
        signer.check_build(COMMIT, workflow)
    runs.pop()
    live["object"]["sha"] = "b" * 40
    with pytest.raises(ValueError, match="advanced"):
        signer.check_build(COMMIT, workflow)
