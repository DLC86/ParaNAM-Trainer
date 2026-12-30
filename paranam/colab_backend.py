"""Automatic Colab provider using the official google-colab-cli Python backend.

Client, ContentsClient and ColabRuntime are imported from the pinned upstream
Apache-2.0 distribution. No terminal, shell CLI or browser scraping is needed.
"""
from __future__ import annotations

from datetime import datetime, timezone
from concurrent.futures import Future
import hashlib
import json
from pathlib import Path
import re
import shutil
import tempfile
from threading import Thread
import zipfile
import time
import uuid

from .remote_training import BOOTSTRAP, INPUT, RESULT, _progress, _read, _write, import_result, prepare, report_remote_metrics, sync_remote_log

CHUNK_BYTES = 8 * 1024 * 1024
RECONNECT_GRACE = 45


class ColabJobError(RuntimeError):
    """Safe, credential-free message suitable for queue logs."""


class _StopRequested(Exception):
    pass


class _PauseRequested(Exception):
    pass


def _stop_requested(job):
    try:
        return _read(job / "command.json").get("action") == "stop"
    except (OSError, ValueError):
        return False


def _pause_requested(job):
    try:
        return _read(job / "command.json").get("action") in ("pause", "switch_device")
    except (OSError, ValueError):
        return False


def _check_stop(job):
    if _stop_requested(job):
        raise _StopRequested()
    if _pause_requested(job):
        raise _PauseRequested()


def _execute(runtime, code, timeout=300):
    """Execute a preparation cell with the official v0.8.0 runtime API."""
    outputs = runtime.execute_code(code, timeout=timeout)
    for output in outputs:
        if output.get("output_type") == "error":
            name = output.get("ename", "")
            # Error values and tracebacks may contain runtime proxy credentials.
            name = name if isinstance(name, str) and name.isidentifier() else "Error"
            raise ColabJobError(f"Colab preparation cell failed ({name}). Check the runtime and use Retry.")
    return outputs


class _RuntimeExpired(ColabJobError):
    pass


def _get_json(contents, path):
    try:
        data = contents._request("GET", path, params={"content": "1"})
    except FileNotFoundError:
        return None
    content = data.get("content")
    if isinstance(content, str):
        if data.get("format") == "base64":
            import base64
            content = base64.b64decode(content).decode("utf-8")
        return json.loads(content)
    return content if isinstance(content, dict) else None


def _upload_chunks(contents, bundle, prefix, job, chunk_bytes=CHUNK_BYTES):
    """Send independently checksummed, bounded-size files; retry missing chunks.

    Each name contains the complete SHA256 of its content. The kernel checks
    actual chunk bytes and the reconstructed archive before training.
    """
    existing = {item["name"] for item in contents.list_dir(prefix).get("content", [])}
    names = []
    digest = hashlib.sha256()
    size = bundle.stat().st_size
    transferred = 0
    with bundle.open("rb") as source, tempfile.TemporaryDirectory() as folder:
        while True:
            _check_stop(job)
            data = source.read(chunk_bytes)
            if not data:
                break
            digest.update(data)
            name = f"chunk-{len(names):08d}-{hashlib.sha256(data).hexdigest()}"
            names.append(name)
            if name not in existing:
                path = Path(folder) / name
                path.write_bytes(data)
                contents.upload(str(path), f"{prefix}/{name}")
                path.unlink()
            transferred += len(data)
            _progress(job, status="running",
                      message=f"Colab upload: {transferred / 1048576:.1f} / {size / 1048576:.1f} MiB")
    return names, digest.hexdigest()


def _launch_code(directory, names, expected):
    # Colab's Jupyter Contents root exposes content/...; the runtime itself
    # uses /content. No client credentials are embedded in remote code.
    bootstrap = BOOTSTRAP + f'''
import json
from pathlib import Path
root = Path({directory!r})
os.environ["PARANAM_COLAB_LIVE_CHECKPOINT"] = "1"
try:
    run_paranam(root / {INPUT!r}, root / "work")
except BaseException:
    import traceback
    traceback.print_exc()
    status = 1
else:
    status = 0
temp = root / "exit.tmp"
temp.write_text(json.dumps({{"code": status}}))
temp.replace(root / "exit.json")
'''
    return f'''
import hashlib, json, os, subprocess, sys
from pathlib import Path
root = Path({directory!r})
root.mkdir(parents=True, exist_ok=True)
marker = root / "launched.json"
if not marker.exists():
    names = {names!r}
    destination = root / {INPUT!r}
    with destination.open("wb") as target:
        for name in names:
            part = root / name
            with part.open("rb") as source:
                if hashlib.file_digest(source, "sha256").hexdigest() != name.rsplit("-", 1)[-1]:
                    part.unlink()
                    raise RuntimeError("Corrupt upload chunk")
                source.seek(0)
                while block := source.read(1024 * 1024):
                    target.write(block)
    with destination.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != {expected!r}:
            raise RuntimeError("Upload checksum mismatch")
    (root / "runner.py").write_text({bootstrap!r}, encoding="utf-8")
    # Claim the launch before spawning so a reconnect cannot start a second
    # training process on the same runtime.
    try:
        with marker.open("x") as handle:
            handle.write(json.dumps({{"starting": True}}))
    except FileExistsError:
        pass
    else:
        try:
            with (root / "training.log").open("ab") as log:
                process = subprocess.Popen([sys.executable, str(root / "runner.py")],
                    cwd=str(root), stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            temporary = root / "launched.tmp"
            temporary.write_text(json.dumps({{"pid": process.pid}}))
            temporary.replace(marker)
        except BaseException:
            (root / "exit.json").write_text(json.dumps({{"code": 1}}))
            raise
        for name in names:
            (root / name).unlink(missing_ok=True)
        # Keep the actual training execution in this notebook cell. The
        # desktop continues polling the Contents API on its own connection.
        process.wait()
'''


def _submit_training(runtime, contents, prefix, job, code):
    result = Future()

    def execute():
        try:
            try:
                _execute(runtime, code, timeout=None)
            finally:
                runtime.stop(shutdown_kernel=False)
        except Exception as error:
            result.set_exception(error)
        else:
            result.set_result(None)

    Thread(target=execute, daemon=True, name="colab-training-cell").start()
    deadline = time.monotonic() + 300
    while True:
        if result.done():
            # Propagate preparation errors if the cell failed before launch.
            result.result()
            return
        _check_stop(job)
        launched = _get_json(contents, prefix + "/launched.json")
        if launched and launched.get("pid"):
            return
        if time.monotonic() >= deadline:
            raise ColabJobError("Colab did not confirm the launch. Retry to reconnect to the saved runtime.")
        time.sleep(0.5)


CHECKPOINT = "colab-checkpoint.zip"
LIVE_CHECKPOINT = "colab-live-checkpoint.zip"


def _checkpoint_member(name):
    parts = name.split("/")
    if any(part in ("", ".", "..") or "\\" in part or ":" in part for part in parts):
        return False
    return (name in ("progress.json", "transfer-paths.json", "pnam-resume.bin") or
            re.fullmatch(r"bolt-\d+/(?:pnam-resume\.bin|resume-0\.json|progress\.json|member-0/.+)", name) is not None or
            re.fullmatch(r"resume-\d+\.(?:ckpt|json)", name) is not None or
            (len(parts) > 1 and (re.fullmatch(r"member-\d+", parts[0]) is not None
                                 or parts[0] == "models")))


def _checkpoint_entries(archive, identifier):
    names = archive.namelist()
    legacy = any(re.fullmatch(r"resume-\d+\.ckpt", name) for name in names)
    bolt = any(re.fullmatch(r"(?:bolt-\d+/)?pnam-resume\.bin", name) for name in names)
    if (len(set(names)) != len(names) or "instance-id.txt" not in names
            or archive.getinfo("instance-id.txt").file_size > 128
            or archive.read("instance-id.txt").decode() != identifier
            or "progress.json" not in names
            or legacy == bolt  # require exactly one checkpoint format
            or any(archive.getinfo(name).file_size == 0 for name in names
                   if re.fullmatch(r"(?:bolt-\d+/)?pnam-resume\.bin|resume-\d+\.ckpt", name))
            or any(not _checkpoint_member(name) for name in names if name != "instance-id.txt")):
        raise ColabJobError("Colab checkpoint is incomplete or belongs to a different training instance.")
    if archive.getinfo("progress.json").file_size > 64 * 1024**2:
        raise ColabJobError("Colab checkpoint progress is oversized.")
    progress = json.loads(archive.read("progress.json"))
    if progress.get("status") != "paused":
        raise ColabJobError("Colab checkpoint was not saved at a paused training boundary.")
    return [name for name in names if name != "instance-id.txt"]


def _resume_bundle(bundle, checkpoint, target, identifier):
    # Checkpoints are opaque on the desktop: never torch.load remote pickle data.
    # Preserve the frozen source and captures and overlay only training artifacts.
    with zipfile.ZipFile(checkpoint) as saved:
        names = _checkpoint_entries(saved, identifier)
        shutil.copyfile(bundle, target)
        try:
            with zipfile.ZipFile(target, "a", zipfile.ZIP_DEFLATED) as merged:
                if set(names) & set(merged.namelist()):
                    raise ColabJobError("Colab resume archive would overwrite frozen training files.")
                for name in names:
                    with saved.open(name) as src, merged.open(name, "w", force_zip64=True) as dst:
                        shutil.copyfileobj(src, dst, length=1024**2)
        except BaseException:
            target.unlink(missing_ok=True)
            raise
    return target


def _pause_command_code(directory, action="pause"):
    if action not in ("pause", "switch_device"):
        raise ValueError("Invalid pause command")
    return f"""from pathlib import Path
p = Path({directory!r}) / "work" / "command.json"
p.parent.mkdir(parents=True, exist_ok=True)
tmp = p.with_suffix(".pause.tmp")
tmp.write_text({json.dumps({"action": action}, separators=(",", ":"))!r})
tmp.replace(p)
"""


def _checkpoint_code(directory):
    # Execute only after the training process has exited. The same absolute
    # work path is used on every replacement Colab runtime.
    return f"""from pathlib import Path
import json, zipfile
root = Path({directory!r})
work = root / "work"
progress = json.loads((work / "progress.json").read_text())
assert progress["status"] in ("paused", "completed")
assert list(work.glob("resume-*.ckpt")) or (work / "pnam-resume.bin").is_file() or list(work.glob("bolt-*/pnam-resume.bin")), "No durable checkpoint was saved"
source_status = progress["status"]
progress["status"] = "paused"
progress["source_status"] = source_status
target = root / {CHECKPOINT!r}
temporary = target.with_suffix(".tmp")
with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as z:
    z.writestr("progress.json", json.dumps(progress))
    z.writestr("transfer-paths.json", json.dumps({{"job": str(work), "models": str(work / "models")}}))
    paths = [work / "instance-id.txt"]
    paths += list(work.glob("resume-*.ckpt")) + list(work.glob("resume-*.json"))
    if (work / "pnam-resume.bin").is_file():
        paths.append(work / "pnam-resume.bin")
    for part in work.glob("bolt-*"):
        if (part / "pnam-resume.bin").is_file():
            paths += [p for p in (part / "pnam-resume.bin", part / "resume-0.json", part / "progress.json") if p.is_file()]
            paths += [p for p in (part / "member-0").rglob("*") if p.is_file() and not p.is_symlink()]
    for folder in list(work.glob("member-*")) + [work / "models"]:
        if folder.is_dir():
            paths += [p for p in folder.rglob("*") if p.is_file() and not p.is_symlink()]
    for path in paths:
        z.write(path, path.relative_to(work).as_posix())
temporary.replace(target)
"""


def _receive_checkpoint(contents, source, target, identifier, *, minimum_boundary=None):
    partial = target.with_suffix(".partial")
    try:
        contents.download(source, str(partial))
        with zipfile.ZipFile(partial) as saved:
            _checkpoint_entries(saved, identifier)
            if minimum_boundary is not None:
                progress = json.loads(saved.read("progress.json"))
                member, epoch = progress.get("member", 0), progress.get("completed_epoch")
                if type(member) is not int or type(epoch) is not int or (member, epoch) < minimum_boundary:
                    raise ColabJobError("Colab has not published the current epoch checkpoint yet.")
            if saved.testzip() is not None:
                raise ColabJobError("Colab checkpoint transfer is corrupt.")
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)
    return target


def _download_checkpoint(runtime, contents, prefix, directory, remote, identifier):
    _execute(runtime, _checkpoint_code(directory))
    return _receive_checkpoint(contents, prefix + "/" + CHECKPOINT, remote / CHECKPOINT, identifier)


def _bundled_source_contains(bundle, path, marker=None):
    def contains(archive, member):
        return member in archive.namelist() and (marker is None or marker in archive.read(member))

    try:
        with zipfile.ZipFile(bundle) as archive:
            if "source.zip" not in archive.namelist():
                return contains(archive, "source/" + path)
            from io import BytesIO

            with zipfile.ZipFile(BytesIO(archive.read("source.zip"))) as source:
                return contains(source, path)
    except (OSError, zipfile.BadZipFile):
        return False


def _new_client():
    from colab_cli.client import Client, Prod
    from .cloud_accounts import google_session

    try:
        session = google_session()
    except Exception:
        raise ColabJobError("Sign in to Google Colab in Train and check your system credential store.") from None
    return Client(Prod(), session)


def _connection(client, state, job_id, accelerator):
    from colab_cli.client import Shape, Variant
    from colab_cli.state import SessionState

    endpoint = state["endpoint"]
    assignment = next((a for a in client.list_assignments() if a.endpoint == endpoint), None)
    if assignment is None and state.get("allocation_id"):
        # The pinned SDK's GET by notebook hash is a read-only lookup.
        # Its public assign() also creates a runtime on a miss, so don't use it here.
        candidate = client._get_assignment(uuid.UUID(state["allocation_id"]),
                                           Variant.GPU, accelerator, Shape.STANDARD)
        if getattr(candidate, "endpoint", None) == endpoint:
            assignment = candidate
    if assignment is None:
        raise _RuntimeExpired("Colab no longer reports the saved runtime.")
    proxy = assignment.runtime_proxy_info
    return SessionState(name=job_id, endpoint=assignment.endpoint, url=proxy.url,
                        token=proxy.token, token_expires_at=proxy.expires_at())


def _proxy_refresh_at(connection):
    remaining = (connection.token_expires_at - datetime.now(timezone.utc)).total_seconds()
    return time.monotonic() + min(180, max(3, remaining - 30))


def _transient_connection_failure(error):
    from requests.exceptions import ConnectionError, Timeout
    from .cloud_accounts import http_status

    return isinstance(error, (ConnectionError, Timeout)) or http_status(error) in {
        401, 403, 408, 429, 500, 502, 503, 504,
    }


def _reconnect_saved_runtime(client, state, identifier, accelerator, job):
    for attempt in range(3):
        try:
            return _connection(client, state, identifier, accelerator)
        except _RuntimeExpired:
            if attempt == 2:
                raise
            _check_stop(job)
            time.sleep(3)




def run_colab(job):
    from colab_cli.client import Accelerator, Variant, Shape
    from colab_cli.contents import ContentsClient
    from colab_cli.runtime import ColabRuntime
    from colab_cli.state import SessionState
    from .fast_cpu_options import uses_cloud_vulkan

    job = Path(job)
    instance = _read(job / "instance.json")
    identifier = instance["id"]
    if not re.fullmatch(r"[a-f0-9]{32}", identifier):
        raise ColabJobError("Invalid training instance identifier.")
    spec = _read(job / "spec.json")
    live_backups = uses_cloud_vulkan(spec.get("preferences", {})) and spec.get("remote_engine") != "bolt"
    remote = job / "remote"
    remote.mkdir(exist_ok=True)
    metadata = job / "colab.json"
    state = _read(metadata) if metadata.is_file() else {}
    result = remote / RESULT
    directory = f"/content/paranam-{identifier}"
    # Resolve the real Contents API root instead of assuming it is /.
    # Older saved jobs used content/...; the marker survives reconnects.
    prefix = state.get("contents_prefix")
    client = _new_client()
    runtime = None

    def release():
        if state.get("endpoint") and not state.get("released"):
            try:
                client.unassign(state["endpoint"])
            except Exception:
                # The release may have succeeded despite a lost response.
                if any(a.endpoint == state["endpoint"] for a in client.list_assignments()):
                    raise ColabJobError("Could not release the Colab runtime. Retry or disconnect it in Colab Manage sessions.") from None
            state["released"] = True
            _write(metadata, state)

    try:
        if spec.get("transfer_local_state"):
            from .device_transfer import write_local_checkpoint
            write_local_checkpoint(job, spec, remote / CHECKPOINT)
            spec.pop("transfer_local_state", None)
            _write(job / "spec.json", spec)
        if spec.get("restore_colab_checkpoint"):
            # The existing portable archive is uploaded to this runtime.
            # Do not ask the remote worker to restore from a local PC path.
            if not (remote / CHECKPOINT).is_file():
                raise ColabJobError("The saved training checkpoint is unavailable.")
            spec.pop("restore_colab_checkpoint", None)
            _write(job / "spec.json", spec)
        if result.is_file() and state.get("result_downloaded"):
            release()
            import_result(job, result)
            return
        if _stop_requested(job):
            raise _StopRequested()
        if _pause_requested(job) and (not state.get("endpoint") or state.get("released")):
            raise _PauseRequested()
        if state.get("pause_downloaded") and not state.get("released"):
            release()
        if state.get("released"):
            state = {}
            prefix = None
        gpu = spec.get("preferences", {}).get("colab_accelerator", "T4")
        accelerator = None if gpu == "Automatic" else Accelerator(gpu)
        if state.get("endpoint"):
            try:
                connection = _reconnect_saved_runtime(client, state, identifier, accelerator, job)
            except _RuntimeExpired:
                # The service confirmed this endpoint is gone. A user Retry
                # can safely allocate a new runtime without duplicating one.
                state = {}
                prefix = None
                _write(metadata, state)
                _progress(job, status="running", message="Previous Colab runtime expired; allocating a replacement")
        if not state.get("endpoint"):
            if not state.get("allocation_id"):
                state["allocation_id"] = str(uuid.uuid4())
                _write(metadata, state)
            # Stable notebook hash across retries reconciles uncertain assignments.
            _progress(job, status="running", message="Allocating Colab GPU")
            assignment = client.assign(uuid.UUID(state["allocation_id"]), variant=Variant.GPU,
                                       accelerator=accelerator, shape=Shape.STANDARD)
            state["endpoint"] = assignment.endpoint
            state["released"] = False
            _write(metadata, state)
            proxy = assignment.runtime_proxy_info
            connection = SessionState(name=identifier, endpoint=assignment.endpoint,
                                      url=proxy.url, token=proxy.token, token_expires_at=proxy.expires_at())
        if _stop_requested(job):
            raise _StopRequested()
        _progress(job, status="running", message="Connecting to Colab kernel and file API")
        contents = ContentsClient(connection)
        if not prefix:
            runtime = ColabRuntime(connection.url, connection.token)
            _execute(runtime, f"from pathlib import Path; p=Path({directory!r}); p.mkdir(parents=True, exist_ok=True); (p/'location.json').write_text('{{}}')")
            for possible in (f"content/paranam-{identifier}", f"paranam-{identifier}"):
                if _get_json(contents, possible + "/location.json") is not None:
                    prefix = possible
                    state["contents_prefix"] = prefix
                    _write(metadata, state)
                    break
            if not prefix:
                raise ColabJobError("Colab runtime allocated, but the file API cannot locate its working directory.")
        if not _get_json(contents, prefix + "/launched.json"):
            _check_stop(job)
            bundle = remote / INPUT
            if (not bundle.is_file() or
                    (live_backups and not _bundled_source_contains(
                        bundle, "paranam/fast_cpu_training.py", b"PARANAM_COLAB_LIVE_CHECKPOINT"))):
                bundle = prepare(job)
            # Bolt portable archives are taken at a stopped/paused boundary;
            # the previous engine's live backup mechanism does not apply.
            if _read(job / "spec.json").get("remote_engine") == "bolt":
                live_backups = False
            _check_stop(job)
            if runtime is None:
                runtime = ColabRuntime(connection.url, connection.token)
            _execute(runtime, f"from pathlib import Path; Path({directory!r}).mkdir(parents=True, exist_ok=True)")
            checkpoint = remote / CHECKPOINT
            if checkpoint.is_file():
                _progress(job, status="running", message="Restoring saved Colab checkpoint")
                with tempfile.TemporaryDirectory(dir=remote) as folder:
                    resumed = _resume_bundle(bundle, checkpoint, Path(folder) / INPUT, identifier)
                    names, expected = _upload_chunks(contents, resumed, prefix, job)
            else:
                names, expected = _upload_chunks(contents, bundle, prefix, job)
            _check_stop(job)
            training_runtime, runtime = runtime, None
            _submit_training(training_runtime, contents, prefix, job, _launch_code(directory, names, expected))
            state["supports_device_switch"] = _bundled_source_contains(bundle, "paranam/device_transfer.py")
            _write(metadata, state)
        if runtime is not None:
            runtime.stop(shutdown_kernel=False)
            runtime = None
        _progress(job, status="running", message="Colab training")
        refresh_at = _proxy_refresh_at(connection)
        last_contact = time.monotonic()
        missing_assignment = False
        log_at = 0.
        def fetch_log():
            try:
                info = contents._request("GET", prefix + "/training.log", params={"content": "0"})
                if info.get("size", 0) > 4 * 1024**2:
                    return
                with tempfile.TemporaryDirectory() as folder:
                    log_file = Path(folder) / "training.log"
                    contents.download(prefix + "/training.log", str(log_file))
                    sync_remote_log(job, log_file.read_bytes().decode("utf-8", errors="replace"))
            except Exception:
                # Log polling must not interrupt GPU training.
                pass
        pause_sent = False
        last_backup = None
        backup_retry_at = 0.
        while True:
            if _stop_requested(job):
                raise _StopRequested()
            now = time.monotonic()
            if now >= refresh_at:
                try:
                    refreshed = _connection(client, state, identifier, accelerator)
                except _RuntimeExpired:
                    missing_assignment = True
                    refresh_at = now + 9
                except Exception as error:
                    if not _transient_connection_failure(error):
                        raise
                    refresh_at = now + 9
                else:
                    connection = refreshed
                    contents = ContentsClient(connection)
                    refresh_at = _proxy_refresh_at(connection)
                    missing_assignment = False
            try:
                progress = _get_json(contents, prefix + "/work/progress.json")
                ended = _get_json(contents, prefix + "/exit.json")
                if progress is not None or ended is not None:
                    last_contact = time.monotonic()
                elif missing_assignment and _get_json(contents, prefix + "/launched.json") is not None:
                    # An existing launch marker proves that the original
                    # proxy can still reach this job, even while provisioning.
                    last_contact = time.monotonic()
            except Exception as error:
                if not _transient_connection_failure(error):
                    raise
                progress = ended = None
                refresh_at = min(refresh_at, now + 3)
                if time.monotonic() - last_contact >= RECONNECT_GRACE and not missing_assignment:
                    raise ColabJobError("Colab stopped responding. Retry to reconnect to the saved runtime.") from None
            if missing_assignment and time.monotonic() - last_contact >= RECONNECT_GRACE:
                note = ("Retry to resume from the local checkpoint."
                        if (remote / CHECKPOINT).is_file()
                        else "Retry to allocate a replacement and re-upload the training package.")
                raise _RuntimeExpired("Colab no longer reports the runtime and its training files are unreachable. " + note)
            if time.monotonic() >= log_at:
                fetch_log()
                log_at = time.monotonic() + 12
            if progress:
                report_remote_metrics(job, progress, "Colab")
                epoch = progress.get("completed_epoch")
                member = progress.get("member", 0)
                if (live_backups and ended is None and not _pause_requested(job) and progress.get("status") == "running"
                        and type(epoch) is int and epoch > 0 and type(member) is int
                        and (member, epoch) != last_backup and time.monotonic() >= backup_retry_at):
                    try:
                        _receive_checkpoint(contents, prefix + "/" + LIVE_CHECKPOINT,
                                            remote / CHECKPOINT, identifier, minimum_boundary=(member, epoch))
                    except (OSError, ValueError, zipfile.BadZipFile, ColabJobError):
                        backup_retry_at = time.monotonic() + 12
                    else:
                        last_backup = (member, epoch)
                        _progress(job, resume_available=True)
            if ended is not None:
                if progress and progress.get("status") == "paused":
                    fetch_log()
                    _progress(job, status="running", message="Downloading Colab checkpoint before releasing GPU")
                    runtime = ColabRuntime(connection.url, connection.token)
                    _download_checkpoint(runtime, contents, prefix, directory, remote, identifier)
                    runtime.stop(shutdown_kernel=False)
                    runtime = None
                    state["pause_downloaded"] = True
                    _write(metadata, state)
                    release()
                    _progress(job, status="paused", message="Colab checkpoint saved locally; GPU released",
                              resume_available=True)
                    return
                if ended.get("code") != 0:
                    # Fetch worker logs before releasing the runtime.
                    fetch_log()
                    release()
                    raise ColabJobError("Colab training failed on the remote GPU. Use Retry or Colab (Manual).")
                fetch_log()
                _progress(job, status="running", message="Downloading Colab models")
                partial = result.with_suffix(".partial")
                contents.download(prefix + "/work/" + RESULT, str(partial))
                partial.replace(result)
                if state.get("supports_device_switch") and progress and progress.get("status") == "completed":
                    _progress(job, status="running", message="Downloading final Colab checkpoint")
                    runtime = ColabRuntime(connection.url, connection.token)
                    try:
                        _download_checkpoint(runtime, contents, prefix, directory, remote, identifier)
                        state["completed_checkpoint_downloaded"] = True
                    except Exception:
                        # Keep the exported models usable, but never let a
                        # stale earlier pause archive represent the final run.
                        (remote / CHECKPOINT).unlink(missing_ok=True)
                        state["completed_checkpoint_downloaded"] = False
                        if _pause_requested(job):
                            raise
                        _progress(job, status="running", message="Final Colab checkpoint unavailable; downloading models only")
                    finally:
                        runtime.stop(shutdown_kernel=False)
                        runtime = None
                state["result_downloaded"] = True
                _write(metadata, state)
                release()
                import_result(job, result)
                return
            if _pause_requested(job) and not pause_sent:
                action = _read(job / "command.json").get("action", "pause")
                _progress(job, status="running", message=("Waiting for Colab to finish the current epoch" if action == "switch_device" else "Pausing Colab at the last durable epoch boundary"))
                runtime = ColabRuntime(connection.url, connection.token)
                code = _pause_command_code(directory, action) if action == "switch_device" else _pause_command_code(directory)
                _execute(runtime, code)
                runtime.stop(shutdown_kernel=False)
                runtime = None
                pause_sent = True
            time.sleep(3)
    except _PauseRequested:
        # No worker has been launched on this runtime yet. Preserve local
        # capture bundle and any previous checkpoint, then release the GPU.
        release()
        _progress(job, status="paused", message="Colab paused before launch; GPU released",
                  resume_available=(remote / CHECKPOINT).is_file())
    except _StopRequested:
        release()
        _progress(job, status="stopped", message="Colab runtime released")
    finally:
        if runtime is not None:
            runtime.stop(shutdown_kernel=False)
