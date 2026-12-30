"""Migrate a frozen training instance without altering the capture dataset."""
from pathlib import Path
import json
import os
import shutil
import tempfile
import zipfile

from nam.capture.project import atomic_write_json
from .fast_cpu_options import (NATIVE_TRAINING_DEVICES, VULKAN_TRAINING_DEVICES,
                               MAC_VULKAN_DEVICES, uses_cloud_vulkan, uses_native_training)
from .workspace import Workspace, read_json
from . import bolt_training, training

DEVICES = ("auto", "gpu", "cpu", "kaggle", "colab_auto")
LOCAL_DEVICES = ("auto", "gpu", "cpu")
ACTIVE_STATES = {"starting", "running", "scoring", "pausing", "stopping"}
INACTIVE_STATES = {"queued", "paused", "stopped", "failed", "interrupted", "completed", "needs_captures", "awaiting_colab"}
CLOUD = {"colab_auto", "kaggle", "colab"}


def _has_training_state(job, spec):
    progress = training.job_progress(job)
    return bool(
        progress.get("status") == "completed" or progress.get("completed_epoch") or progress.get("completed_members")
        or any(job.glob("resume-*.ckpt")) or any(job.glob("resume-*.ckpt.bak"))
        or any(job.glob("member-*/*.ckpt"))
        or spec.get("restore_colab_checkpoint")
        or bolt_training.has_state(job)
    )


def _has_legacy_checkpoint(job):
    """A resume checkpoint that still needs PyTorch->native conversion."""
    from .checkpoint_format import native_file as _native_file

    for path in sorted(Path(job).glob("resume-*.ckpt")):
        try:
            if not _native_file(path):
                return True
        except Exception:
            return True
    return False


def _destination_preferences(preferences, device):
    # Cloud always runs the cpugrad GPU backend.
    return {**preferences, "device": device, "cloud_training_engine": "vulkan"}


def switch_options(entry):
    if not entry or entry["state"] not in ACTIVE_STATES | INACTIVE_STATES:
        return []
    job = Path(entry["job"])
    old = entry.get("device", "auto")
    spec = read_json(job / "spec.json", {})
    if not spec:
        return []
    active = entry["state"] in ACTIVE_STATES
    trained = _has_training_state(job, spec)
    # Remote Bolt state stays with its provider for now; local Bolt checkpoints
    # can be resumed on either GPU or CPU (B4), not transferred to the cloud yet.
    if spec.get("remote_engine") == "bolt" and (active or trained):
        return []
    if bolt_training.has_state(job) or (active and bolt_training.trains(job, spec)):
        return [device for device in LOCAL_DEVICES if device != (old if old == "auto" else _canonical_target(old))]
    # GPU/CPU/Kaggle/Colab are always offered, exactly as in the device
    # menu.  Gating the switch on the local cpugrad library being present
    # in this checkout made GPU unswitchable in source/dev builds while
    # queueing a GPU job stayed allowed; the worker (and the queue UI's
    # availability check) hard-fails with a clear message if the engine
    # is truly missing, and checkpoint conversion itself needs no engine.
    options = list(DEVICES)
    if old == "colab_auto":
        state = read_json(job / "colab.json", {})
        if active and state.get("endpoint") and not state.get("released") and not state.get("supports_device_switch"):
            return []
        if not active and state.get("endpoint") and not state.get("released"):
            return []
        # Completed/failed remote jobs can only migrate if a durable archive
        # actually exists. Never treat a completed exported model as a checkpoint.
        if not active and trained and not (spec.get("transfer_local_state") or spec.get("restore_colab_checkpoint")):
            if not (job / "remote" / "colab-checkpoint.zip").is_file():
                return []
            if entry["state"] == "completed" and not state.get("completed_checkpoint_downloaded"):
                return []
    elif old == "kaggle":
        state = read_json(job / "remote.json", {})
        if state.get("interactive"):
            if not active and state.get("session_requested") and not state.get("released"):
                return []
            if not active and state.get("launched"):
                if not state.get("checkpoint_downloaded") or not (job / "remote" / "paranam-checkpoint.zip").is_file():
                    return []
                trained = True
        elif state.get("kernel_requested") or state.get("submitted"):
            # Old batch versions do not have a cooperative command channel.
            if active or not state.get("completed_checkpoint_downloaded") or not (job / "remote" / "paranam-checkpoint.zip").is_file():
                return []
            trained = True
    elif old == "colab":
        # Manual notebooks run outside this app. An unlaunched local package
        # is safe to change; an awaiting result may still be running.
        if active or entry["state"] == "awaiting_colab" or trained:
            return []
    # Native migration supports the packed training architecture.  Every
    # destination is cpugrad now, so a trained single-width job whose
    # checkpoint is not already native cannot switch at all (convert_job
    # would refuse after the switch was offered); an already-native
    # single-width checkpoint switches freely.
    prefs = spec["preferences"]
    if (trained or active) and prefs.get("advanced_training", {}).get("a2_flavor", "packed") != "packed":
        if _has_legacy_checkpoint(job):
            options = []
    # Kaggle/Colab are always offered, exactly as in the device menu:
    # cloud jobs always run cpugrad now, so gating the switch on the
    # bundled Linux library being present in this checkout made them
    # unswitchable in source/dev builds while directly queueing a cloud
    # job stayed allowed.  Preparing the cloud bundle hard-fails with a
    # clear message if the library is truly missing.
    if spec["preferences"].get("mode") == "active_learning":
        options = []
    from .fast_cpu_options import canonical_device
    try:
        old_canonical, _ = canonical_device(old) if old != "auto" else ("auto", None)
    except ValueError:
        old_canonical = old
    return [d for d in options if d != old_canonical]


def _canonical_target(device):
    from .fast_cpu_options import canonical_device
    return canonical_device(device)[0]


def validate_switch(entry, device):
    device = _canonical_target(device)
    # A legacy alias of the current device (fast_cpu -> cpu, vulkan -> gpu)
    # is a migration to the cpugrad backend, not a switch: change_device
    # converts a legacy checkpoint to the native format and re-freezes.
    old = entry.get("device", "auto") if entry else None
    try:
        same = old not in (None, "auto") and _canonical_target(old) == device
    except ValueError:
        same = False
    if not same and device not in switch_options(entry):
        raise ValueError("This device switch cannot safely preserve the current training. "
                         "The previous backend must provide a compatible durable checkpoint.")
    spec = read_json(Path(entry["job"]) / "spec.json", {}) if entry else {}
    if (spec.get("preferences", {}).get("advanced_training", {})
            .get("a2_flavor", "packed") != "packed"
            and _has_legacy_checkpoint(entry["job"])):
        raise ValueError(
            "Native migration currently requires the Full + Lite training "
            "architecture; this single-width checkpoint cannot be converted "
            "to the cpugrad backend.")
    from .evaluation import PROTOCOL
    if not spec.get("queue_snapshot") or spec.get("evaluation_protocol") != PROTOCOL:
        raise ValueError("Only current frozen training instances can change device.")


def change_device(store, identifier, device, *, resume=False, colab_accelerator=None,
                  kaggle_username=None):
    device = _canonical_target(device)
    entry = store.get(identifier)
    validate_switch({**entry, "switch_device": None} if entry else None, device)
    if entry["state"] in ACTIVE_STATES:
        raise ValueError("The previous worker has not exited.")
    job = Path(entry["job"])
    from filelock import FileLock
    from .recovery import require_resolved
    from .colab_backend import CHECKPOINT
    spec = read_json(job / "spec.json")
    old = entry.get("device", "auto")
    with FileLock(str(Path(spec["project"]) / "training" / "worker.lock"), timeout=0):
        require_resolved(job / "spec.json")
        require_resolved(job / "progress.json")
        progress = training.job_progress(job, worker_lock_held=True)
        workspace = Workspace(Path(spec["project"]))
        if training.job_fingerprint(workspace, spec) != spec["fingerprint"]:
            raise ValueError("The frozen training project does not match the saved job.")
        if old == "colab_auto":
            state = read_json(job / "colab.json", {})
            if state.get("endpoint") and not state.get("released"):
                raise ValueError("Release the previous Colab runtime before changing device.")
            checkpoint = job / "remote" / CHECKPOINT
            if spec.pop("transfer_local_state", False):
                # The destination was selected but never launched.
                pass
            elif checkpoint.is_file():
                if entry["state"] not in ("paused", "completed") and not state.get("pause_downloaded") and state.get("endpoint"):
                    raise ValueError("Pause on Colab and download its current checkpoint before switching.")
                spec["restore_colab_checkpoint"] = True
            elif _has_training_state(job, spec):
                raise ValueError("No downloaded Colab checkpoint is available.")
        elif old == "kaggle":
            state = read_json(job / "remote.json", {})
            interactive = state.get("interactive")
            if interactive and state.get("session_requested") and not state.get("released"):
                raise ValueError("Release the previous Kaggle session before changing device.")
            if (interactive and (state.get("launched") or (job / "remote" / "paranam-checkpoint.zip").is_file())) or state.get("submitted") or state.get("kernel_requested"):
                # Use only the portable checkpoint from the confirmed boundary.
                from .remote_training import KAGGLE_CHECKPOINT
                from .colab_backend import _checkpoint_entries
                source = job / "remote" / KAGGLE_CHECKPOINT
                if not (state.get("checkpoint_downloaded") or state.get("completed_checkpoint_downloaded") or (interactive and state.get("released") and source.is_file() and not state.get("launched"))) or not source.is_file():
                    raise ValueError("The submitted Kaggle job has no portable checkpoint.")
                with zipfile.ZipFile(source) as archive:
                    _checkpoint_entries(archive, read_json(job / "instance.json")["id"])
                target = job / "remote" / CHECKPOINT
                temporary = target.with_suffix(".kaggle-transfer.tmp")
                try:
                    shutil.copyfile(source, temporary)
                    os.replace(temporary, target)
                finally:
                    temporary.unlink(missing_ok=True)
                spec["restore_colab_checkpoint"] = True
            spec.pop("transfer_local_state", None)

        if device in ("colab_auto", "kaggle"):
            if not spec.get("restore_colab_checkpoint"):
                spec["transfer_local_state"] = True
            # A new destination must not reuse a completed result or an old
            # dataset whose embedded training settings differ.
            remote = job / "remote"
            remote.mkdir(exist_ok=True)
            (remote / "paranam-input.zip").unlink(missing_ok=True)
            if device == "colab_auto":
                metadata = job / "colab.json"
                previous = read_json(metadata, {})
                if previous.get("endpoint") and not previous.get("released"):
                    raise ValueError("Release the previous Colab runtime first.")
                if metadata.is_file():
                    atomic_write_json(job / "colab-previous.json", previous)
                    atomic_write_json(metadata, {})
                (remote / "paranam-result.zip").unlink(missing_ok=True)
            else:
                metadata = job / "remote.json"
                previous = read_json(metadata, {})
                if ((previous.get("submitted") or previous.get("kernel_requested")) and not previous.get("completed_checkpoint_downloaded")) or (previous.get("interactive") and previous.get("session_requested") and not previous.get("released")):
                    raise ValueError("Previous Kaggle run still owns this instance.")
                if previous:
                    atomic_write_json(job / "remote-previous.json", previous)
                    atomic_write_json(metadata, {})
                # Never attach a different checkpoint/spec to an old dataset
                # or silently reconnect to its previous completed version.
                import uuid
                spec["kaggle_transfer_generation"] = uuid.uuid4().hex[:8]
                (remote / "paranam-checkpoint.zip").unlink(missing_ok=True)
        destination = _destination_preferences(spec["preferences"], device)
        # A pending cloud checkpoint archive is imported by the worker that
        # next runs the job (locally or in the destination notebook), which
        # rebases its paths and converts a legacy PyTorch checkpoint then.
        # The local resume-*.ckpt is stale until that import, so converting
        # it here would either fail on a placeholder or, worse, bless the
        # wrong optimizer state.  Keep the restore flag for the worker.
        restore_pending = bool(spec.get("restore_colab_checkpoint"))
        workspace.preferences["device"] = device
        workspace.preferences["cloud_training_engine"] = destination["cloud_training_engine"]
        if colab_accelerator is not None:
            workspace.preferences["colab_accelerator"] = colab_accelerator
            spec["preferences"]["colab_accelerator"] = colab_accelerator
        if device == "kaggle" and kaggle_username:
            import re
            if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,49}", kaggle_username, re.I):
                raise ValueError("Invalid Kaggle username")
            instance = read_json(job / "instance.json")
            instance["kaggle_username"] = kaggle_username
            atomic_write_json(job / "instance.json", instance)
            workspace.preferences["kaggle_username"] = kaggle_username
            spec["preferences"]["kaggle_username"] = kaggle_username
        # Every destination (GPU/CPU/Kaggle/Colab) runs cpugrad, so the
        # checkpoint must be in native format. convert_job is a no-op when
        # it already is; a legacy PyTorch checkpoint converts here, also
        # on a same-device legacy-alias migration (fast_cpu -> cpu).
        from .native_transfer import convert_job
        if not (job / "fast-cpu-template.json").is_file():
            from .fast_cpu_prepare import prepare_switch_template
            # Template freezing and checkpoint conversion are
            # platform-independent; the worker probes the engine itself.
            prepare_switch_template(job, spec, workspace,
                                    require_local_engine=False)
        if not restore_pending:
            convert_job(job, spec, native=True)
        if device == "cpu":
            spec["preferences"].get("advanced_training", {}).pop("fast_cpu_vulkan", None)
        workspace.save()
        spec["preferences"]["device"] = device
        spec["preferences"]["cloud_training_engine"] = destination["cloud_training_engine"]
        spec["fingerprint"] = training.job_fingerprint(workspace, spec)
        spec["learning"]["trainer"]["accelerator"] = "gpu" if device in ("colab_auto", "kaggle") else device
        # cuDNN benchmark is retired: every destination runs cpugrad.
        spec["learning"]["trainer"]["benchmark"] = False
        atomic_write_json(job / "spec.json", spec)
        atomic_write_json(job / "command.json", {})
        state = "queued" if resume and entry["state"] == "paused" else entry["state"]
        progress.update(status=state, message="Training device changed",
                        device="", device_name="")
        if state != "completed":
            progress.pop("completed_at", None)
        atomic_write_json(job / "progress.json", progress)
        return store.update(identifier, device=device, state=state, pid=None, pid_started=None,
                            local_slot=None, switch_device=None, switch_colab_accelerator=None,
                            switch_kaggle_username=None, automatic_gpu_unavailable=False,
                            automatic_vulkan_selected=False, automatic_vulkan_unavailable=False, error=None)




def automatic_vulkan_fallback(store, entry):
    """Try the GPU (cpugrad) backend without losing a frozen optimizer state."""
    if entry.get("device") != "auto" or entry.get("state") != "queued":
        return entry
    job = Path(entry["job"])
    if not bolt_training.available() or "gpu" not in switch_options(entry):
        return store.update(entry["id"], automatic_vulkan_unavailable=True)
    try:
        updated = store.switch_device(entry["id"], "gpu")
    except (ValueError, NotImplementedError) as error:
        with (job / "worker.log").open("a", encoding="utf-8") as log:
            log.write("Automatic: Vulkan unavailable for this recipe: " + str(error) + "\n")
        return store.update(entry["id"], automatic_vulkan_unavailable=True)
    with (job / "worker.log").open("a", encoding="utf-8") as log:
        log.write("Automatic: resolved to GPU first.\n")
    return store.update(updated["id"], automatic_vulkan_selected=True)


def automatic_cpu_fallback(store, entry):
    """Select CPU (cpugrad) for compatible fresh or resumable Automatic jobs.

    Unsupported/corrupt checkpoints are left untouched; never discard an
    existing optimizer state merely to use the native engine.
    """
    if entry.get("device") != "auto" or entry.get("state") != "queued":
        return entry
    job = Path(entry["job"])
    spec = read_json(job / "spec.json", {})
    if not spec or "cpu" not in switch_options(entry):
        return entry
    from . import gpugrad_model
    from .fast_cpu_model import available
    if not (bolt_training.available() or gpugrad_model.cpu_available() or available()):
        return entry
    try:
        updated = store.switch_device(entry["id"], "cpu")
    except (ValueError, NotImplementedError) as error:
        # Unsupported recipes fail explicitly rather than changing backend silently.
        with (job / "worker.log").open("a", encoding="utf-8") as log:
            log.write("Automatic: Fast CPU unavailable for this recipe: " + str(error) + "\n")
        return store.get(entry["id"])
    with (job / "worker.log").open("a", encoding="utf-8") as log:
        log.write("Automatic: no usable GPU; resolved to CPU.\n")
    return updated


def _paths(job, spec):
    return {"job": str(job.resolve()), "models": str(Path(spec["models_directory"]).resolve())}


def _rebase(value, old, new):
    # Rebase only paths rooted in this instance's two known directories.
    # Lightning callback dictionaries also contain checkpoint paths as keys.
    if isinstance(value, Path):
        return Path(_rebase(str(value), old, new))
    if isinstance(value, str):
        norm = value.replace("\\", "/")
        for key in ("models", "job"):
            root = old[key].replace("\\", "/").rstrip("/")
            if norm == root or norm.startswith(root + "/"):
                relative = norm[len(root):].lstrip("/")
                parts = relative.split("/") if relative else []
                if any(part in ("", ".", "..") or ":" in part for part in parts):
                    raise ValueError("Invalid checkpoint path")
                return str(Path(new[key]).joinpath(*parts))
        return value
    if isinstance(value, dict):
        from collections import OrderedDict
        result = OrderedDict() if isinstance(value, OrderedDict) else {}
        result.update((_rebase(k, old, new), _rebase(v, old, new)) for k, v in value.items())
        if hasattr(value, "_metadata") and isinstance(result, OrderedDict):
            result._metadata = _rebase(value._metadata, old, new)
        return result
    if isinstance(value, list):
        return [_rebase(item, old, new) for item in value]
    if isinstance(value, tuple):
        return tuple(_rebase(item, old, new) for item in value)
    return value


def _rebase_files(root, old, new, *, native=False):
    from .safe_checkpoint import load_checkpoint, save_checkpoint
    paths = list(root.glob("resume-*.json")) + list(root.glob("resume-*.ckpt"))
    paths += [p for folder in root.glob("member-*") for p in folder.rglob("*")
              if p.is_file() and p.suffix in (".json", ".ckpt")]
    paths += [p for folder in root.glob("bolt-*") for p in (folder / "progress.json", folder / "resume-0.json") if p.is_file()]
    paths.append(root / "progress.json")
    for path in paths:
        if not path.is_file():
            continue
        if path.suffix == ".ckpt":
            # Format is a property of the file, not of the selected device:
            # every device runs cpugrad now, but an archive restored from a
            # pre-cpugrad cloud run still holds a PyTorch checkpoint whose
            # embedded best-checkpoint paths must be rebased, while a
            # cpugrad checkpoint must be left byte-for-byte unchanged.
            from .checkpoint_format import native_file
            try:
                is_native = native_file(path)
            except Exception as error:
                raise ValueError(f"Checkpoint cannot be migrated safely: {path.name}. Resume on the original device.") from error
            if is_native:
                if path.parent != root or not path.name.startswith("resume-"):
                    raise ValueError(f"Unexpected native checkpoint format: {path.name}")
                # Native checkpoints are NumPy archives with no embedded file paths.
                # Leave the optimizer arrays byte-for-byte unchanged on transfer.
                with zipfile.ZipFile(path) as archive:
                    names = archive.namelist()
                    required = {"epoch.npy", "step.npy", "w0.npy", "m0.npy", "v0.npy"}
                    import re
                    indices = {prefix: sorted(int(m.group(1)) for name in names
                                               if (m := re.fullmatch(prefix + r"(\d+)\.npy", name)))
                               for prefix in "wmv"}
                    if (not required.issubset(names) or len(set(names)) != len(names)
                            or not (indices["w"] == indices["m"] == indices["v"]
                                    == list(range(len(indices["w"]))))
                            or any(not re.fullmatch(
                                r"(?:[wmv]\d+|epoch|step|best|lite_best|history|normalization|"
                                r"frontier|schedule_step|inactive_adam_steps)\.npy", name) for name in names)):
                        raise ValueError(f"Unexpected native checkpoint format: {path.name}")
                continue
            # Only tensor/primitive checkpoint payloads may cross the cloud boundary.
            # Never fall back to unrestricted pickle deserialization here.
            try:
                if not zipfile.is_zipfile(path):
                    raise ValueError("Only modern PyTorch ZIP checkpoints are supported")
                state = load_checkpoint(path)
            except Exception as error:
                raise ValueError(f"Checkpoint cannot be migrated safely: {path.name}. Resume on the original device.") from error
            temporary = path.with_suffix(".transfer.tmp")
            try:
                save_checkpoint(_rebase(state, old, new), temporary)
                os.replace(temporary, path)
            finally:
                temporary.unlink(missing_ok=True)
        else:
            atomic_write_json(path, _rebase(read_json(path), old, new))


def write_local_checkpoint(job, spec, target):
    """Package the exact same instance's durable artifacts for automatic Colab."""
    job = Path(job)
    target = Path(target)
    progress = training.job_progress(job)
    checkpoints = sorted(job.glob("resume-*.ckpt"))
    bolt = list(job.glob("pnam-resume.bin")) + sorted(job.glob("bolt-*/pnam-resume.bin"))
    if checkpoints and bolt:
        raise ValueError("Mixed training-engine checkpoints cannot be transferred.")
    checkpoints += bolt
    if not checkpoints:
        if progress.get("completed_epoch") or progress.get("completed_members"):
            raise ValueError("No local checkpoint is available for this device switch.")
        target.unlink(missing_ok=True)
        return
    temp = target.with_suffix(".local-transfer.tmp")
    try:
        with zipfile.ZipFile(temp, "w", zipfile.ZIP_DEFLATED) as archive:
            instance = job / "instance.json"
            identifier = (read_json(instance)["id"] if instance.is_file() else
                          (job / "instance-id.txt").read_text(encoding="utf-8").strip())
            archive.writestr("instance-id.txt", identifier)
            archive.writestr("progress.json", json.dumps({**progress, "status": "paused",
                                                           "source_status": progress.get("status")}))
            archive.writestr("transfer-paths.json", json.dumps(_paths(job, spec)))
            for path in checkpoints + sorted(job.glob("resume-*.json")):
                archive.write(path, path.relative_to(job).as_posix())
            for checkpoint in bolt:
                if checkpoint.parent != job:
                    for name in ("resume-0.json", "progress.json"):
                        path = checkpoint.parent / name
                        if path.is_file():
                            archive.write(path, path.relative_to(job).as_posix())
                    for path in (checkpoint.parent / "member-0").rglob("*"):
                        if path.is_file() and not path.is_symlink():
                            archive.write(path, path.relative_to(job).as_posix())
            for folder in job.glob("member-*"):
                for path in folder.rglob("*"):
                    if path.is_file() and not path.is_symlink():
                        archive.write(path, path.relative_to(job).as_posix())
            models = Path(spec["models_directory"])
            if models.is_dir():
                for path in models.rglob("*"):
                    if path.is_file() and not path.is_symlink():
                        archive.write(path, "models/" + path.relative_to(models).as_posix())
        os.replace(temp, target)
    finally:
        temp.unlink(missing_ok=True)


def rebase_incoming_state(job, spec):
    marker = Path(job) / "transfer-paths.json"
    if marker.is_file():
        _rebase_files(Path(job), read_json(marker), _paths(Path(job), spec),
                      native=uses_native_training(spec.get("preferences", {})))
        marker.unlink()


def restore_colab_checkpoint(job, spec):
    """Restore a checkpoint from the same verified automatic Colab session."""
    from .colab_backend import CHECKPOINT, _checkpoint_entries
    job = Path(job)
    identifier = read_json(job / "instance.json")["id"]
    source = job / "remote" / CHECKPOINT
    target_paths = _paths(job, spec)
    with tempfile.TemporaryDirectory(dir=job, prefix="device-transfer-") as directory:
        root = Path(directory)
        with zipfile.ZipFile(source) as archive:
            names = _checkpoint_entries(archive, identifier)
            for name in names:
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(name) as reader, path.open("wb") as writer:
                    shutil.copyfileobj(reader, writer, length=1024**2)
        old_root = f"/content/paranam-{identifier}/work"
        old = read_json(root / "transfer-paths.json", {"job": old_root, "models": old_root + "/models"})
        _rebase_files(root, old, target_paths, native=uses_native_training(spec.get("preferences", {})))
        # Keep the validated source archive intact until every file is installed.
        # Retry can repeat the import if interrupted. Never remove the old checkpoint
        # before the new complete, validated archive is available.
        for name in names:
            if name in ("progress.json", "transfer-paths.json"):
                continue
            path = root / name
            destination = (Path(target_paths["models"]) / name[len("models/"):]
                           if name.startswith("models/") else job / name)
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_suffix(destination.suffix + ".transfer.tmp")
            try:
                shutil.copy2(path, temporary)
                os.replace(temporary, destination)
            finally:
                temporary.unlink(missing_ok=True)
        progress = read_json(root / "progress.json")
        atomic_write_json(job / "progress.json", {**progress, "status": "queued"})
        spec.pop("restore_colab_checkpoint", None)
        atomic_write_json(job / "spec.json", spec)

