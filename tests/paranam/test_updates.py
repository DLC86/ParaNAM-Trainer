import hashlib
import io
import json
from pathlib import Path

import pytest

from paranam import updates


def published_release(version="99.0.0", payload=b"verified installer"):
    # Mock release must be newer than the installed app, including v1.0.0.
    tag = "v" + version + "-preview"
    name = f"ParaNAM-Trainer-{version}-{updates.asset_suffix()}"
    return dict(
        tag_name=tag,
        html_url=f"https://github.com/{updates.REPOSITORY}/releases/tag/{tag}",
        body="Changes",
        draft=False,
        prerelease=False,
        assets=[
            dict(
                name=name,
                state="uploaded",
                size=len(payload),
                digest="sha256:" + hashlib.sha256(payload).hexdigest(),
                browser_download_url=f"https://github.com/{updates.REPOSITORY}/releases/download/{tag}/{name}",
            )
        ],
    )



def test_update_cleanup_removes_all_old_staged_installers_without_touching_user_files(
    tmp_path,
):
    import tempfile

    root = tmp_path / "updates"
    root.mkdir()
    old = [
        Path(tempfile.mkdtemp(prefix="installer-", dir=root))
        for _ in range(4)
    ]
    names = [
        "ParaNAM-Trainer-0.7.1-Windows-x64-Setup.exe",
        "ParaNAM-Trainer-0.7.2-macOS-arm64.dmg",
        "ParaNAM-Trainer-0.7.3-Linux-amd64.deb",
        "ParaNAM-Trainer-0.7.4-Linux-x86_64.tar.gz",
    ]
    for folder, name in zip(old, names):
        (folder / name).write_bytes(b"old installer")
        (folder / "install.json").write_text("{}")
        (folder / "installer.log").write_text("log")
        (folder / "update-result.json").write_text('{"ok": true}')
        (folder / "nested").mkdir()
        (folder / "nested" / "temporary.part").write_bytes(b"part")

    user_data = root / "my-captures"
    user_data.mkdir()
    (user_data / "keep.wav").write_bytes(b"recording")
    unrelated = root / "installer-not-a-temp-folder"
    unrelated.mkdir()
    (unrelated / "keep.txt").write_text("keep")

    assert updates.cleanup_staged_installers(root) == len(old)
    assert all(not folder.exists() for folder in old)
    assert (user_data / "keep.wav").read_bytes() == b"recording"
    assert (unrelated / "keep.txt").read_text() == "keep"
    assert updates.cleanup_staged_installers(root) == 0


def test_update_cleanup_protects_incomplete_install_and_retries_locked_files(
    tmp_path, monkeypatch,
):
    import tempfile

    root = tmp_path / "updates"
    root.mkdir()
    protected = Path(tempfile.mkdtemp(prefix="installer-", dir=root))
    stale = Path(tempfile.mkdtemp(prefix="installer-", dir=root))
    (protected / "update-result.json.part").write_text("in progress")
    (stale / "installer.exe").write_bytes(b"stale")

    real_rmtree = updates.shutil.rmtree

    def locked_once(path):
        if Path(path) == stale:
            raise PermissionError("Installer still in use")
        return real_rmtree(path)

    monkeypatch.setattr(updates.shutil, "rmtree", locked_once)
    assert updates.cleanup_staged_installers(root, preserve=protected) == 0
    assert stale.exists() and protected.exists()
    monkeypatch.setattr(updates.shutil, "rmtree", real_rmtree)
    assert updates.cleanup_staged_installers(root, preserve=protected) == 1
    assert not stale.exists() and protected.exists()
    assert updates.cleanup_staged_installers(root) == 1
    assert not protected.exists()


def test_update_startup_consumes_result_before_removing_old_installers(
    window, monkeypatch, tmp_path,
):
    import tempfile

    root = tmp_path / "updates"
    root.mkdir()
    stale = Path(tempfile.mkdtemp(prefix="installer-", dir=root))
    current = Path(tempfile.mkdtemp(prefix="installer-", dir=root))
    (stale / "old.exe").write_bytes(b"old")
    monkeypatch.setattr(updates, "update_download_root", lambda: root)
    # If a helper has not completed, its downloaded installer remains in place.
    window.settings.setValue(
        "update_result_path", str(current / "update-result.json")
    )
    window.setup_updates()
    assert not stale.exists() and current.exists()

    # Next launch consumes the saved result and removes this installer too.
    (current / "update-result.json").write_text('{"ok": true}')
    window.setup_updates()
    assert not current.exists()
    assert not window.settings.value("update_result_path", "")


def test_platform_selection_and_numeric_version_order():
    assert updates.version_number("v0.6.0-preview") == updates.version_number("0.6.0")
    assert updates.version_number("0.5.10") > updates.version_number("0.5.9")
    assert updates.asset_suffix("Windows", "AMD64") == "Windows-x64-Setup.exe"
    assert updates.asset_suffix("Darwin", "arm64") == "macOS-arm64.dmg"
    assert updates.asset_suffix("Darwin", "x86_64") == "macOS-x86_64.dmg"
    assert (
        updates.asset_suffix("Linux", "x86_64", "/opt/paranam-trainer/ParaNAM Trainer")
        == "Linux-amd64.deb"
    )
    assert (
        updates.asset_suffix(
            "Linux", "x86_64", "/home/me/ParaNAM Trainer/ParaNAM Trainer"
        )
        == "Linux-x86_64.tar.gz"
    )
    with pytest.raises(ValueError):
        updates.version_number("1.0.0;run")


def test_metadata_requires_own_published_release_and_verified_asset():
    document = published_release()
    assert updates.release_info(document)["asset"] is not None
    document["assets"][0].pop("digest")
    assert updates.release_info(document)["asset"] is None
    document = published_release()
    document["assets"][0]["browser_download_url"] = "https://example.com/update.exe"
    with pytest.raises(ValueError, match="URL mismatch"):
        updates.release_info(document)
    document = published_release()
    document["prerelease"] = True
    with pytest.raises(ValueError):
        updates.release_info(document)


@pytest.mark.parametrize(
    "damage,cancel", [(False, False), (True, False), (False, True)]
)
def test_download_checks_hash_size_and_cancellation(
    tmp_path, monkeypatch, qapp, damage, cancel
):
    payload = b"verified installer"
    info = updates.release_info(published_release(payload=payload))
    worker = updates.UpdateWorker(info, tmp_path)
    files, failures = [], []
    worker.downloaded.connect(files.append)
    worker.failed.connect(failures.append)
    monkeypatch.setattr(
        updates,
        "open_url",
        lambda _: io.BytesIO(b"X" * len(payload) if damage else payload),
    )
    if cancel:
        worker.cancelled.set()
    worker.run()
    assert not list(tmp_path.rglob("*.part"))
    if damage:
        assert failures and not files
    elif cancel:
        assert not files and not failures
    else:
        assert Path(files[0]).read_bytes() == payload and not failures


def test_check_failure_is_nonfatal_and_emits_no_update(monkeypatch, qapp):
    worker = updates.UpdateWorker()
    available, failures = [], []
    worker.checked.connect(available.append)
    worker.failed.connect(failures.append)
    monkeypatch.setattr(
        updates, "open_url", lambda _: (_ for _ in ()).throw(OSError("Offline"))
    )
    worker.run()
    assert not available and failures == ["Offline"]


def test_dismiss_persists_for_that_release_but_led_and_new_release_remain(window, qapp):
    info = updates.release_info(published_release())
    window._update_checked(info)
    assert window._update_dialog is not None and window.update_blink.isActive()
    style = window.update_led.styleSheet()
    window._blink_update_led()
    assert window.update_led.styleSheet() != style
    window._update_blink_on = False
    window._blink_update_led()
    led = window.update_led.grab().toImage()
    assert any(
        led.pixelColor(x, y).red() > 150 and led.pixelColor(x, y).green() < 100
        for x in range(led.width())
        for y in range(led.height())
    )
    window._update_dialog.reject()
    assert window.settings.value("dismissed_update_tag") == info["tag"]
    window._update_checked(info)
    assert window._update_dialog is None and not window.update_led.isHidden()
    window.show_update_notice()  # LED reopens the notification after Dismiss.
    assert window._update_dialog is not None
    window._update_dialog.reject()
    window._update_checked(updates.release_info(published_release("99.1.0")))
    assert window._update_dialog is not None
    window._update_dialog.reject()


def test_release_notes_render_github_markdown_and_expand_on_resize(window, qapp):
    from PySide6.QtGui import QFont
    from PySide6.QtWidgets import QTextBrowser, QSizePolicy

    info = updates.release_info(published_release())
    info["notes"] = """# Release heading

## Improvements

**Bold text**, *italic text*, and ~~removed~~.

- First item
- Second item

[Release link](https://github.com/DLC86/ParaNAM-Trainer)

| Change | Status |
| --- | --- |
| Installer | Visible |
"""
    window._update_checked(info)
    notes = window._update_notes
    assert isinstance(notes, QTextBrowser)
    assert notes.isReadOnly() and notes.openExternalLinks()
    assert notes.sizePolicy().verticalPolicy() == QSizePolicy.Policy.Expanding
    assert window._update_message.sizePolicy().verticalPolicy() == QSizePolicy.Policy.Fixed
    assert notes.document().firstBlock().blockFormat().headingLevel() == 1
    bold = notes.document().find("Bold text")
    assert not bold.isNull() and bold.charFormat().fontWeight() >= QFont.Weight.Bold
    assert "**Bold text**" not in notes.toPlainText()
    assert "<table" in notes.toHtml()
    assert "https://github.com/DLC86/ParaNAM-Trainer" in notes.toHtml()

    dialog = window._update_dialog
    dialog.show()
    qapp.processEvents()
    top_height = window._update_message.height()
    notes_height = notes.height()
    dialog.resize(dialog.width(), dialog.height() + 170)
    qapp.processEvents()
    assert notes.height() > notes_height
    assert window._update_message.height() == top_height

    changed = dict(info, notes="""## Fixed

A **new** update.""")
    window._update_checked(changed)
    assert notes.document().firstBlock().blockFormat().headingLevel() == 2
    assert "A new update." in notes.toPlainText()
    window._update_dialog.reject()


def test_download_installs_only_after_safe_app_shutdown(window, monkeypatch, tmp_path):
    from paranam import update_install

    window._update_checked(updates.release_info(published_release()))
    manifest = tmp_path / "install.json"
    monkeypatch.setattr(update_install, "installation_manifest", lambda *_: manifest)
    closes = []
    monkeypatch.setattr(window, "close", lambda: closes.append(True))
    window._update_downloaded(str(tmp_path / "installer.exe"))
    assert closes == [True] and window._close_after_pause
    assert window._pending_update == manifest
    window._update_dialog.reject()


def test_portable_update_replaces_only_app_and_keeps_previous(tmp_path, monkeypatch):
    import tarfile
    import psutil
    from paranam import update_install

    target = tmp_path / "installed" / "ParaNAM Trainer"
    target.mkdir(parents=True)
    (target / "ParaNAM Trainer").write_bytes(b"old application")
    recordings = tmp_path / "project.wav"
    recordings.write_bytes(b"recording")
    asset = tmp_path / "ParaNAM-Trainer-1.0.0-Linux-x86_64.tar.gz"
    with tarfile.open(asset, "w:gz") as archive:
        item = tarfile.TarInfo("ParaNAM Trainer/ParaNAM Trainer")
        item.size = 15
        item.mode = 0o755
        archive.addfile(item, io.BytesIO(b"new application"))
    manifest = tmp_path / "install.json"
    manifest.write_text(
        json.dumps(
            dict(
                asset=str(asset),
                target=str(target),
                executable=str(target / "ParaNAM Trainer"),
                system="Linux",
                pid=1234567,
                pid_started=0,
                size=asset.stat().st_size,
                digest="sha256:" + hashlib.sha256(asset.read_bytes()).hexdigest(),
            )
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        psutil,
        "Process",
        lambda *_: (_ for _ in ()).throw(psutil.NoSuchProcess(1234567)),
    )
    commands = []
    monkeypatch.setattr(
        update_install.subprocess,
        "Popen",
        lambda command, **kwargs: commands.append(command),
    )
    monkeypatch.setattr(update_install.release_auth, "verify_asset", lambda *a: None)
    assert update_install.apply_update(manifest) == 0
    assert (target / "ParaNAM Trainer").read_bytes() == b"new application"
    previous = next(target.parent.glob("ParaNAM Trainer.previous-*"))
    assert (previous / "ParaNAM Trainer").read_bytes() == b"old application"
    assert recordings.read_bytes() == b"recording"
    assert commands == [[str(target / "ParaNAM Trainer")]]
    assert json.loads(manifest.with_name("update-result.json").read_text())["ok"]


def test_windows_helper_waits_checks_hash_and_uses_exact_install_path(tmp_path):
    from paranam.update_install import windows_script

    data = dict(
        pid=123,
        asset="C:/User's folder/Setup.exe",
        target="C:/User's folder/ParaNAM Trainer",
        executable="C:/User's folder/ParaNAM Trainer/ParaNAM Trainer.exe",
        digest="sha256:" + "a" * 64,
    )
    script = windows_script(data, tmp_path / "update-result.json")
    assert "Wait-Process -Timeout" in script and "Get-FileHash -LiteralPath" in script
    assert "User''s folder" in script
    assert "/VERYSILENT" not in script and "/SUPPRESSMSGBOXES" not in script
    assert "-WindowStyle Hidden" not in script
    assert "Start-Process -FilePath" in script
    assert "-Wait -PassThru" in script
    assert "/NORESTART" in script and "/CLOSEAPPLICATIONS" in script


def test_cumulative_notes_include_all_newer_published_versions_in_numeric_order():
    latest = updates.release_info(published_release("1.0.3"))
    latest["notes"] = "Latest changes"
    intermediate = published_release("1.0.2")
    intermediate["body"] = "**Intermediate changes**"
    older = published_release("0.9.0")
    older["body"] = "Older changes"
    installed = published_release("0.8.1")
    draft = published_release("1.0.1")
    draft["draft"] = True
    prerelease = published_release("1.0.0")
    prerelease["prerelease"] = True
    invalid = published_release("0.9.9")
    invalid["html_url"] = "https://example.com/untrusted"
    duplicate = published_release("1.0.2")
    duplicate["body"] = "Duplicate notes should not appear"

    notes = updates.cumulative_release_notes(
        latest,
        [installed, older, intermediate, duplicate, draft, prerelease, invalid],
        installed_version="0.8.1",
    )
    assert notes.index("## Version 1.0.3") < notes.index("## Version 1.0.2")
    assert notes.index("## Version 1.0.2") < notes.index("## Version 0.9.0")
    for expected in ("Latest changes", "**Intermediate changes**", "Older changes"):
        assert expected in notes
    assert "## Version 0.8.1" not in notes
    assert "## Version 1.0.1" not in notes
    assert "## Version 1.0.0" not in notes
    assert "## Version 0.9.9" not in notes
    assert notes.count("## Version 1.0.2") == 1
    assert "Duplicate notes" not in notes


def test_check_worker_uses_paginated_history_but_only_latest_verified_installer(
    monkeypatch, qapp
):
    newest = published_release("99.2.0")
    newest["body"] = "Newest notes"
    earlier = published_release("99.1.0")
    earlier["body"] = "Earlier notes"
    previous = published_release("99.0.0")
    previous["body"] = "First notes"
    seen = []
    import base64
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    # Exercise the actual publisher authentication path regardless of the
    # production key configured in this checkout. Only a test key signs fixtures.
    key = Ed25519PrivateKey.generate()
    public = key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    monkeypatch.setattr(updates.release_auth, "PUBLIC_KEY", base64.b64encode(public).decode())
    latest = updates.release_info(newest)
    asset = latest["asset"]
    manifest_url = (
        f"https://github.com/{updates.REPOSITORY}/releases/download/"
        f"{newest['tag_name']}/{updates.release_auth.MANIFEST_NAME}"
    )
    payload = json.dumps({
        "schema": 1, "repository": updates.REPOSITORY, "version": latest["version"],
        "assets": {asset["name"]: {"size": asset["size"], "digest": asset["digest"]}},
    }).encode()
    envelope = json.dumps({"payload": base64.b64encode(payload).decode(),
                           "signature": base64.b64encode(key.sign(payload)).decode()})

    def fake_open(url):
        seen.append(url)
        if url == updates.API_URL:
            payload = newest
        elif url == manifest_url:
            return io.BytesIO(envelope.encode("utf-8"))
        elif url.endswith("page=1"):
            payload = [newest, earlier]
        elif url.endswith("page=2"):
            payload = [previous]
        else:
            raise AssertionError(f"Unexpected URL {url}")
        return io.BytesIO(json.dumps(payload).encode("utf-8"))

    monkeypatch.setattr(updates, "RELEASES_PER_PAGE", 2)
    monkeypatch.setattr(updates, "open_url", fake_open)
    worker = updates.UpdateWorker()
    reported = []
    worker.checked.connect(reported.append)
    worker.run()
    assert len(reported) == 1
    info = reported[0]
    assert info["tag"] == newest["tag_name"]
    assert info["asset"]["name"] == newest["assets"][0]["name"]
    assert all(key in info["notes"] for key in ("Newest notes", "Earlier notes", "First notes"))
    assert info["signed_manifest"] == envelope
    assert seen == [
        updates.API_URL, manifest_url,
        f"{updates.API_RELEASES_URL}?per_page=2&page=1",
        f"{updates.API_RELEASES_URL}?per_page=2&page=2",
    ]


def test_missing_history_shows_latest_notes_and_clearly_marks_missing_versions(
    monkeypatch, qapp
):
    newest = published_release("99.3.0")
    newest["body"] = "Most recent release fixes"
    attempts = []
    # A configured key must not turn a missing manifest into a failed update
    # notification. Automatic installation must remain unavailable.
    monkeypatch.setattr(updates.release_auth, "PUBLIC_KEY", "configured-test-key")
    manifest_url = (
        f"https://github.com/{updates.REPOSITORY}/releases/download/"
        f"{newest['tag_name']}/{updates.release_auth.MANIFEST_NAME}"
    )

    def fake_open(url):
        attempts.append(url)
        if url == updates.API_URL:
            return io.BytesIO(json.dumps(newest).encode("utf-8"))
        raise OSError("GitHub history temporarily unavailable")

    monkeypatch.setattr(updates, "open_url", fake_open)
    worker = updates.UpdateWorker()
    reported, failures = [], []
    worker.checked.connect(reported.append)
    worker.failed.connect(failures.append)
    worker.run()
    assert not failures and len(reported) == 1
    assert reported[0]["asset"]["name"] == newest["assets"][0]["name"]
    assert "Most recent release fixes" in reported[0]["notes"]
    assert "full release history could not be loaded" in reported[0]["notes"]
    assert not reported[0].get("signed_manifest")
    assert attempts == [
        updates.API_URL, manifest_url,
        f"{updates.API_RELEASES_URL}?per_page=100&page=1",
    ]


def test_update_notes_render_each_version_in_single_scrollable_browser(window, qapp):
    latest = updates.release_info(published_release("99.5.0"))
    latest["notes"] = "**Latest**"
    older = published_release("99.4.0")
    older["body"] = "*Older*"
    latest["notes"] = updates.cumulative_release_notes(
        latest, [older], installed_version="0.8.1"
    )
    window._update_checked(latest)
    text = window._update_notes.toPlainText()
    assert text.index("Version 99.5.0") < text.index("Version 99.4.0")
    assert "Latest" in text and "Older" in text
    assert window._update_notes.verticalScrollBar() is not None
    window._update_dialog.reject()


def test_independent_release_signature_binds_asset_and_version(monkeypatch):
    import base64
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from paranam import release_auth

    key = Ed25519PrivateKey.generate()
    public = key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    monkeypatch.setattr(release_auth, "PUBLIC_KEY", base64.b64encode(public).decode())
    entry = {"size": 123, "digest": "sha256:" + "a" * 64}
    name = "installer.dmg"
    payload = json.dumps({"schema": 1, "repository": release_auth.REPOSITORY,
                          "version": "1.0.0", "assets": {name: entry}}).encode()
    envelope = json.dumps({"payload": base64.b64encode(payload).decode(),
                           "signature": base64.b64encode(key.sign(payload)).decode()})
    release_auth.verify_asset(envelope, "1.0.0", name, entry["size"], entry["digest"])
    with pytest.raises(ValueError):
        release_auth.verify_asset(envelope, "1.0.1", name, entry["size"], entry["digest"])
    with pytest.raises(ValueError):
        release_auth.verify_asset(envelope, "1.0.0", name, entry["size"], "sha256:" + "b" * 64)
    with pytest.raises(ValueError):
        release_auth.verify_asset(None, "1.0.0", name, entry["size"], entry["digest"])


def test_unsigned_update_helper_never_runs_installer(tmp_path, monkeypatch):
    from paranam import update_install
    monkeypatch.setattr(update_install.release_auth, "PUBLIC_KEY", "")
    manifest = tmp_path / "install.json"
    asset = tmp_path / "installer.dmg"
    asset.write_bytes(b"unsigned")
    manifest.write_text(json.dumps({"asset": str(asset), "target": str(tmp_path / "app"),
                                    "executable": "app", "system": "Darwin",
                                    "size": asset.stat().st_size,
                                    "digest": "sha256:" + hashlib.sha256(asset.read_bytes()).hexdigest()}))
    monkeypatch.setattr(update_install.subprocess, "run", lambda *a, **k: pytest.fail("installer ran"))
    monkeypatch.setattr(update_install.subprocess, "Popen", lambda *a, **k: pytest.fail("installer ran"))
    assert update_install.apply_update(manifest) != 0
