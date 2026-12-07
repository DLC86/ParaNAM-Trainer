"""Migrate a frozen PyTorch instance without altering the capture dataset."""
from pathlib import Path
import json
import os
import shutil
import tempfile
import zipfile

from nam.capture.project import atomic_write_json
from .workspace import Workspace, read_json
from . import training

DEVICES = ("auto", "cpu", "gpu", "colab_auto")


def switch_options(entry):
    if not entry or entry.get("device", "auto") not in DEVICES:
        return []
    if entry.get("switch_device") or entry["state"] not in (
        "queued", "starting", "running", "scoring", "paused", "stopped", "failed", "interrupted"
    ):
        return []
    if entry.get("device") == "colab_auto" and entry["state"] in ("starting", "running", "scoring"):
        state = read_json(Path(entry["job"]) / "colab.json", {})
        if state.get("endpoint") and not state.get("released") and not state.get("supports_device_switch"):
            # A runtime launched by an older trainer cannot interpret the new
            # epoch-boundary command. It must first be paused normally.
            return []
    return [device for device in DEVICES if device != entry.get("device", "auto")]


def validate_switch(entry, device):
    if device not in switch_options(entry):
        raise ValueError("This job cannot switch to that device. Fast CPU and uncontrolled remote runs cannot migrate checkpoints.")
    spec = read_json(Path(entry["job"]) / "spec.json", {})
    from .evaluation import PROTOCOL
    if not spec.get("queue_snapshot") or spec.get("evaluation_protocol") != PROTOCOL:
        raise ValueError("Only current frozen PyTorch training instances can change device.")
    if spec["preferences"].get("mode") == "active_learning" and device == "colab_auto":
        raise ValueError("Colab supports Normal capture planning only.")


def change_device(store, identifier, device, *, resume=False, colab_accelerator=None):
    entry = store.get(identifier)
    # A pending switch is consumed only after the old worker has exited.
    validate_switch({**entry, "switch_device": None} if entry else None, device)
    if entry["state"] in ("starting", "running", "scoring", "pausing", "stopping"):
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
        progress = training.job_progress(job)
        workspace = Workspace(Path(spec["project"]))
        if workspace.fingerprint() != spec["fingerprint"]:
            raise ValueError("The frozen training project does not match the saved job.")
        if old == "colab_auto":
            state = read_json(job / "colab.json", {})
            if state.get("endpoint") and not state.get("released"):
                raise ValueError("Release the previous Colab runtime before changing device.")
            checkpoint = job / "remote" / CHECKPOINT
            if spec.pop("transfer_local_state", False):
                # The selected cloud device was never launched: the local
                # checkpoint is still authoritative, not an earlier ZIP.
                pass
            elif checkpoint.is_file():
                if entry["state"] != "paused" and not state.get("pause_downloaded") and state.get("endpoint"):
                    raise ValueError("Pause on Colab and download its current checkpoint before switching.")
                spec["restore_colab_checkpoint"] = True
            elif int(progress.get("completed_epoch") or 0) > 0 or progress.get("completed_members"):
                raise ValueError("No downloaded Colab checkpoint is available. Resume on Colab or restore the checkpoint.")
        elif device == "colab_auto":
            if spec.get("restore_colab_checkpoint"):
                # No local worker has consumed the downloaded checkpoint yet.
                spec.pop("restore_colab_checkpoint", None)
            else:
                spec["transfer_local_state"] = True
            (job / "remote" / "paranam-input.zip").unlink(missing_ok=True)
        workspace.preferences["device"] = device
        if colab_accelerator is not None:
            workspace.preferences["colab_accelerator"] = colab_accelerator
            spec["preferences"]["colab_accelerator"] = colab_accelerator
        workspace.save()
        spec["preferences"]["device"] = device
        spec["learning"]["trainer"]["accelerator"] = "gpu" if device == "colab_auto" else device
        atomic_write_json(job / "spec.json", spec)
        atomic_write_json(job / "command.json", {})
        state = "queued" if resume or entry["state"] == "queued" else "paused"
        progress.update(status=state, message="Device changed; resume from the last complete epoch",
                        device="", device_name="")
        progress.pop("completed_at", None)
        atomic_write_json(job / "progress.json", progress)
        return store.update(identifier, device=device, state=state, pid=None, pid_started=None,
                            local_slot=None, switch_device=None, switch_colab_accelerator=None, error=None)


def _paths(job, spec):
    return {"job": str(job.resolve()), "models": str(Path(spec["models_directory"]).resolve())}


def _rebase(value, old, new):
    # Rebase only paths rooted in this instance's two known directories.
    # Lightning callback dictionaries also contain checkpoint paths as keys.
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


def _rebase_files(root, old, new):
    import torch
    paths = list(root.glob("resume-*.json")) + list(root.glob("resume-*.ckpt"))
    paths += [p for folder in root.glob("member-*") for p in folder.rglob("*")
              if p.is_file() and p.suffix in (".json", ".ckpt")]
    paths.append(root / "progress.json")
    for path in paths:
        if not path.is_file():
            continue
        if path.suffix == ".ckpt":
            # Only tensor/primitive checkpoint payloads may cross the cloud boundary.
            # Never fall back to unrestricted pickle deserialization here.
            try:
                if not zipfile.is_zipfile(path):
                    raise ValueError("Only modern PyTorch ZIP checkpoints are supported")
                state = torch.load(path, map_location="cpu", weights_only=True)
            except Exception as error:
                raise ValueError(f"Checkpoint cannot be migrated safely: {path.name}. Resume on the original device.") from error
            temporary = path.with_suffix(".transfer.tmp")
            try:
                torch.save(_rebase(state, old, new), temporary)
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
    if not checkpoints:
        if progress.get("completed_epoch") or progress.get("completed_members"):
            raise ValueError("No local checkpoint is available for this device switch.")
        target.unlink(missing_ok=True)
        return
    temp = target.with_suffix(".local-transfer.tmp")
    try:
        with zipfile.ZipFile(temp, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("instance-id.txt", read_json(job / "instance.json")["id"])
            archive.writestr("progress.json", json.dumps({**progress, "status": "paused"}))
            archive.writestr("transfer-paths.json", json.dumps(_paths(job, spec)))
            for path in checkpoints + sorted(job.glob("resume-*.json")):
                archive.write(path, path.name)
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
        _rebase_files(Path(job), read_json(marker), _paths(Path(job), spec))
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
        _rebase_files(root, old, target_paths)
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
