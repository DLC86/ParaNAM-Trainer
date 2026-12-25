"""Transfer a frozen training job and import its models without running remote code locally."""
from __future__ import annotations

import json
import uuid
import os
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
import time
import zipfile


REMOTE_DEVICES = {"kaggle": "Kaggle", "colab": "Colab", "colab_auto": "Colab"}
INPUT = "paranam-input.zip"
RESULT = "paranam-result.zip"
KAGGLE_CHECKPOINT = "paranam-checkpoint.zip"
REMOTE_METADATA = "remote.json"
COLAB_URL = "https://colab.research.google.com/#create=true"
PROGRESS_LINE = "PARANAM_PROGRESS "
KAGGLE_DATASET_LAYOUT = "flat-source-v1"


def preferred_device(entry, spec):
    return spec.get("preferences", {}).get("device") or entry.get("device") or "auto"


def device_label(device, progress):
    from .fast_cpu_options import MAC_VULKAN_DEVICES, VULKAN_TRAINING_DEVICES
    name = str(progress.get("device_name") or "")
    if device in REMOTE_DEVICES:
        vulkan = name.startswith("Vulkan GPU")
        return REMOTE_DEVICES[device] + (" · Vulkan GPU" if vulkan else "")
    if device == "bolt":
        return "Bolt"
    if device in VULKAN_TRAINING_DEVICES or name.startswith("Vulkan GPU"):
        if progress.get("device") == "cpu":
            return "Fast CPU"
        if name.startswith("Vulkan GPU"):
            for driver, label in MAC_VULKAN_DEVICES.items():
                if driver in name.lower():
                    return label
        return MAC_VULKAN_DEVICES.get(device, "Vulkan GPU")
    if device == "fast_cpu" or str(progress.get("device_name") or "").lower().startswith("fast cpu"):
        return "Fast CPU"
    actual = (progress.get("device") or "").split(":")[0]
    if actual == "cpu" or device == "cpu":
        return "CPU"
    if actual in ("cuda", "mps", "xpu") or device in ("gpu", "cuda", "mps", "xpu"):
        return "GPU"
    return "Automatic"


def source_bundle(root, destination):
    """Make the exact installed trainer source available outside the desktop bundle."""
    root = Path(root)
    with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED) as archive:
        for package in ("nam", "paranam"):
            for path in sorted((root / package).rglob("*")):
                relative = path.relative_to(root)
                if path.is_file() and "__pycache__" not in relative.parts and (
                    path.suffix in (".py", ".json")
                    or (package == "nam" and path.suffix in (".wav", ".txt"))
                ):
                    archive.write(path, relative.as_posix())
        from paranam.cloud_vulkan import library_files
        for library in library_files(root):
            archive.write(library, f"paranam/{library.name}")
        for license in sorted((root / "build" / "cloud-vulkan").glob("LICENSE-*.txt")):
            archive.write(license, f"licenses/{license.name}")
        for name in ("pyproject.toml", "README.md", "LICENSE"):
            archive.write(root / name, name)
        for name in ("LICENSE-MIT", "THIRD_PARTY_NOTICES.md", "CREDITS.md"):
            if (root / name).is_file():
                archive.write(root / name, name)


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path, payload):
    from nam.capture.project import atomic_write_json

    atomic_write_json(path, payload)


_active_reporter = None


def _append_log(job, line):
    try:
        with (Path(job) / "worker.log").open("a", encoding="utf-8", newline="") as log:
            log.write(line)
    except PermissionError:
        # Logs are telemetry, not a reason to fail a remote GPU job.
        pass


def remote_progress(job):
    from contextlib import contextmanager
    from .progress_reporter import ProgressReporter

    @contextmanager
    def scope():
        global _active_reporter
        with ProgressReporter(job, _read, _write, lambda msg: _append_log(job, msg+"\n")) as reporter:
            _active_reporter = reporter
            try:
                from .training_log import member_marker
                _append_log(job, member_marker(-1))
                _progress(job, status="running", message="Preparing remote training")
                yield reporter
            finally:
                _active_reporter = None
    return scope()


def _progress(job, **changes):
    job = Path(job)
    path = job / "progress.json"
    reporter = _active_reporter
    if reporter is not None and reporter.path == path:
        old_message = reporter.data.get("message")
        if "elapsed" in changes:
            changes["remote_elapsed"] = changes.pop("elapsed")
        reporter.write(**changes)
    else:
        progress = _read(path) if path.exists() else {}
        old_message = progress.get("message")
        progress.update(changes)
        _write(path, progress)
    if "message" in changes and changes["message"] != old_message:
        _append_log(job, "\n" + str(changes["message"]) + "\n")


def report_remote_metrics(job, data, provider):
    from .training_log import epoch_line
    metrics = public_progress(data)
    _progress(job, **metrics, status="running", message=f"{provider} training")
    if metrics.get("epoch") and metrics.get("epochs") and not (Path(job) / "remote-output.log").exists():
        fraction = metrics.get("batch_fraction", 0)
        _append_log(job, "\r" + epoch_line(metrics["epoch"], metrics["epochs"], provider, fraction,
                                            "Training", metrics.get("iterations_per_second")))


def sync_remote_log(job, content):
    """Keep cloud output separate from local stage messages; append new text."""
    snapshot = Path(job) / "remote-output.log"
    try:
        previous = snapshot.read_bytes().decode("utf-8", errors="replace") if snapshot.exists() else ""
        if content == previous:
            return
        def visible(text):
            return re.sub(r"PARANAM_PROGRESS [^\r\n]*(?:\r?\n|$)", "", text)
        old, new = visible(previous), visible(content)
        tail = new[len(old):] if new.startswith(old) else "\n" + new
        if tail:
            _append_log(job, tail)
        snapshot.write_bytes(content.encode("utf-8"))
    except OSError:
        pass


def _relative_capture(project, value):
    path = (project / value).resolve(strict=True)
    relative = path.relative_to(project)
    if not path.is_file() or path.suffix.lower() != ".wav":
        raise ValueError(f"Expected a frozen project WAV: {relative}")
    return relative


def prepare(job, *, flat_source=False):
    job = Path(job)
    spec = _read(job / "spec.json")
    if spec["preferences"].get("mode") == "active_learning":
        raise ValueError("Remote training supports Normal capture planning")
    # The source package always refers to its own portable workspace.
    # A validated checkpoint is overlaid separately, never used to overwrite
    # the frozen spec or captured audio.
    transfer = bool(spec.pop("transfer_local_state", False))
    restore = bool(spec.pop("restore_colab_checkpoint", False))
    project = Path(spec["project"]).resolve()
    instance = _read(job / "instance.json")
    remote = job / "remote"
    remote.mkdir(exist_ok=True)
    destination = remote / INPUT
    with TemporaryDirectory(dir=remote) as folder:
        folder = Path(folder)
        bundled = Path(__file__).with_name("paranam-source.zip")
        source = bundled if bundled.is_file() else folder / "paranam-source.zip"
        if source != bundled:
            source_bundle(Path(__file__).resolve().parents[1], source)
        from .fast_cpu_options import uses_cloud_vulkan
        native = uses_cloud_vulkan(spec["preferences"])
        if native:
            from .cloud_vulkan import bundle_has_libraries
            if not bundle_has_libraries(source):
                raise ValueError("This installation does not include the Linux Vulkan training libraries.")
        entries = [spec["data"].get("common", {})]
        for split in ("train", "validation", "train_evaluation"):
            entries.extend(spec["data"].get(split, []))
        paths = {
            _relative_capture(project, row[key])
            for row in entries for key in ("x_path", "y_path") if key in row
        }
        project_file = _read(project / "capture_project.json")
        for key in ("train_input", "validation_input"):
            paths.add(_relative_capture(project, project_file[key]))
        for entry in project_file["entries"]:
            if entry.get("status") == "captured" and entry.get("y_path"):
                paths.add(_relative_capture(project, entry["y_path"]))
        spec["project"] = "project"
        spec["original_project"] = "project"
        spec["models_directory"] = "models"
        spec["preferences"].pop("kaggle_username", None)
        spec["preferences"].pop("_queue_source_project", None)
        preferences = _read(project / "paranam.json")
        for key in ("_queue_source_project", "_retrain_source_job", "kaggle_username"):
            preferences.pop(key, None)
        with zipfile.ZipFile(folder / INPUT, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("spec.json", json.dumps(spec))
            archive.writestr("instance-id.txt", instance["id"])
            if native:
                archive.write(job / "fast-cpu-template.json", "fast-cpu-template.json")
            archive.writestr("project/paranam.json", json.dumps(preferences))
            archive.write(project / "capture_project.json", "project/capture_project.json")
            for path in sorted(paths):
                archive.write(project / path, ("project" / path).as_posix())
            if flat_source:
                # Kaggle extracts archives during dataset ingestion, including
                # nested ZIPs. Keep the actual source tree under source/ so
                # neither the mount nor bootstrap depends on a nested ZIP.
                with zipfile.ZipFile(source) as code:
                    for member in code.infolist():
                        if member.is_dir():
                            continue
                        with code.open(member) as reader, archive.open(
                                "source/" + member.filename, "w", force_zip64=True) as writer:
                            shutil.copyfileobj(reader, writer, length=1024**2)
            else:
                archive.write(source, "source.zip")
        if flat_source and (transfer or restore):
            from .colab_backend import CHECKPOINT, _resume_bundle
            from .device_transfer import write_local_checkpoint
            checkpoint = remote / CHECKPOINT
            if transfer:
                write_local_checkpoint(job, _read(job / "spec.json"), checkpoint)
            if checkpoint.is_file():
                merged = _resume_bundle(folder / INPUT, checkpoint, folder / "resume-input.zip", instance["id"])
                os.replace(merged, folder / INPUT)
            elif restore:
                raise ValueError("No validated checkpoint is available for Kaggle.")
        os.replace(folder / INPUT, destination)
    return destination


BOOTSTRAP = '''
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

def stage_paranam(bundle, work):
    work.mkdir(parents=True, exist_ok=True)
    if bundle.is_file():
        with zipfile.ZipFile(bundle) as archive:
            archive.extractall(work)
    else:
        shutil.copytree(bundle, work, dirs_exist_ok=True)

    def is_source(root):
        return ((root / "paranam" / "remote_worker.py").is_file()
                and (root / "nam" / "__init__.py").is_file())

    source = work / "source"
    if not is_source(source):
        nested = work / "source.zip"
        if nested.is_file():
            with zipfile.ZipFile(nested) as archive:
                archive.extractall(source)
        elif is_source(work):
            source = work
        else:
            # Previously uploaded Kaggle datasets may have unpacked the
            # nested source archive into a different subdirectory.
            roots = {worker.parent.parent for worker in work.rglob("remote_worker.py")
                     if worker.parent.name == "paranam"
                     and is_source(worker.parent.parent)}
            if len(roots) == 1:
                source = roots.pop()
    if not is_source(source):
        raise RuntimeError("ParaNAM source tree missing from the training package. Retry with an updated dataset.")
    for required in ("spec.json", "instance-id.txt", "project/capture_project.json", "project/paranam.json"):
        if not (work / required).is_file():
            raise RuntimeError("ParaNAM training package missing " + required)
    print("ParaNAM training package verified; starting Python " + sys.version.split()[0], flush=True)
    return source

def check_cuda_runtime(environment, source):
    # Probe in the same interpreter and environment as the training worker.
    # This also diagnoses retries that reuse an older uploaded source tree.
    probe = """
import os
import shutil
import subprocess
import torch

print("Cloud GPU diagnostic: PyTorch=" + str(torch.__version__)
      + ", compiled CUDA=" + str(torch.version.cuda)
      + ", CUDA_VISIBLE_DEVICES=" + repr(os.environ.get("CUDA_VISIBLE_DEVICES")), flush=True)
smi = shutil.which("nvidia-smi")
if smi:
    try:
        result = subprocess.run([smi, "-L"], capture_output=True, text=True, timeout=15)
        print("nvidia-smi (exit " + str(result.returncode) + "): "
              + (result.stdout + result.stderr).strip(), flush=True)
    except (OSError, subprocess.TimeoutExpired) as error:
        print("nvidia-smi failed: " + str(error), flush=True)
else:
    print("nvidia-smi not found", flush=True)

available = torch.cuda.is_available()
print("CUDA available=" + str(available) + ", device count="
      + str(torch.cuda.device_count()), flush=True)
if torch.version.cuda is None:
    raise RuntimeError("The cloud image contains a CPU-only PyTorch build. Select a GPU runtime with a CUDA-enabled image.")
if not available:
    try:
        torch.cuda.init()
    except Exception as error:
        raise RuntimeError("CUDA initialization failed: " + str(error)) from error
    raise RuntimeError("No CUDA GPU is available after requesting a GPU runtime.")
for index in range(torch.cuda.device_count()):
    print("CUDA device " + str(index) + ": " + torch.cuda.get_device_name(index), flush=True)
# Verify a real CUDA operation, not just device enumeration.
x = torch.ones(8, device="cuda:0", requires_grad=True)
x.square().sum().backward()
torch.cuda.synchronize(0)
print("CUDA forward/backward probe passed", flush=True)
"""
    subprocess.run([sys.executable, "-c", probe], cwd=str(source), env=environment, check=True)


def run_paranam(bundle, work, checkpoint=None, expected_id=None, epoch_target=None):
    source = stage_paranam(bundle, work)
    if expected_id is not None and (work / "instance-id.txt").read_text().strip() != expected_id:
        raise RuntimeError("Training package belongs to a different instance")
    if checkpoint is not None:
        import re
        with zipfile.ZipFile(checkpoint) as saved:
            if saved.read("instance-id.txt").decode().strip() != expected_id:
                raise RuntimeError("Checkpoint belongs to a different instance")
            for name in saved.namelist():
                if name == "instance-id.txt":
                    continue
                parts = name.split("/")
                if any(part in ("", ".", "..") or chr(92) in part or ":" in part for part in parts):
                    raise RuntimeError("Invalid checkpoint path")
                if not (name in ("progress.json", "transfer-paths.json") or re.fullmatch(r"resume-\\d+\\.(?:ckpt|json)", name) or (len(parts)>1 and (re.fullmatch(r"member-\\d+", parts[0]) or parts[0]=="models"))):
                    raise RuntimeError("Unexpected checkpoint file")
                saved.extract(name, work)
    if epoch_target is not None:
        import json
        (work / "epoch-target.json").write_text(json.dumps({"epochs": int(epoch_target)}))
    # Training consumes existing WAVs, not audio devices. The capture backend
    # imports sounddevice lazily; never install desktop audio drivers in the cloud.
    dependencies = {
        "pytorch_lightning": "pytorch-lightning<=2.6.1", "wavio": "wavio>=0.0.5",
        "tensorboard": "tensorboard", "tqdm": "tqdm",
        "filelock": "filelock", "psutil": "psutil", "librosa": "librosa", "requests": "requests",
        "pydantic": "pydantic>=2.0.0", "matplotlib": "matplotlib",
        "soundfile": "soundfile", "scipy": "scipy", "numpy": "numpy",
        "safetensors": "safetensors>=0.5",
    }
    missing = [requirement for module, requirement in dependencies.items()
               if importlib.util.find_spec(module) is None]
    if missing:
        print("Missing training dependencies: " + ", ".join(missing), flush=True)
        try:
            subprocess.run([sys.executable, "-m", "pip", "install", "--retries", "1", "--timeout", "15", *missing], check=True)
        except subprocess.CalledProcessError as error:
            raise RuntimeError(
                "Could not install required training dependencies: " + ", ".join(missing)
                + ". Check the notebook Internet setting and PyPI connectivity, then retry."
            ) from error
    environment = dict(os.environ, PYTHONPATH=str(source), PYTHONUNBUFFERED="1", MPLBACKEND="Agg")
    import json
    preferences = json.loads((work / "spec.json").read_text(encoding="utf-8"))["preferences"]
    vulkan = preferences.get("device") in ("kaggle", "colab", "colab_auto") and preferences.get("cloud_training_engine") == "vulkan"
    if not vulkan:
        check_cuda_runtime(environment, source)
    worker = "paranam.cloud_vulkan" if vulkan else "paranam.remote_worker"
    subprocess.run([sys.executable, "-m", worker, str(work.resolve())],
                   cwd=str(source), env=environment, check=True)
'''


def colab_notebook(path):
    code = BOOTSTRAP + f'''
from google.colab import files
from tempfile import mkdtemp
print("Upload {INPUT} from the ParaNAM job folder.")
files.upload()
work = Path(mkdtemp(prefix="paranam-", dir="/content"))
run_paranam(Path({INPUT!r}).resolve(), work)
files.download(str(work / {RESULT!r}))
'''
    _write(path, {
        "nbformat": 4, "nbformat_minor": 0, "metadata": {
            "accelerator": "GPU", "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
        },
        "cells": [
            {"cell_type": "markdown", "metadata": {}, "source": [
                "# ParaNAM training\n",
                "Choose a GPU runtime, run the cell, and upload the job ZIP from ParaNAM. "
                "Import the downloaded result ZIP from the same row in the ParaNAM queue.",
            ]},
            {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
             "source": code.splitlines(keepends=True)},
        ],
    })


def import_result(job, result):
    """Validate a result ZIP from this exact job and copy model JSON only."""
    job = Path(job)
    spec = _read(job / "spec.json")
    instance = _read(job / "instance.json")
    root = Path(spec["models_directory"])
    captures = spec.get("static_captures")
    extension = ".nam" if captures is not None else ".pnam"
    expected = len(captures) if captures is not None else 1
    with zipfile.ZipFile(result) as archive:
        def json_member(name, limit):
            member = archive.getinfo(name)
            if member.file_size > limit:
                raise ValueError(f"Oversized remote result: {name}")
            return json.loads(archive.read(member))

        manifest = json_member("manifest.json", 4_000_000)
        names = manifest.get("models")
        if manifest.get("id") != instance["id"] or not isinstance(names, list) or len(names) != expected:
            raise ValueError("This result does not belong to the selected training job")
        models = []
        from .model_names import model_basename

        for index, name in enumerate(names):
            if not isinstance(name, str) or name != f"models/{index}{extension}":
                raise ValueError("Unexpected filename in remote result")
            model = json_member(name, 100_000_000)
            from .a2_flavors import flavor_for
            packed = flavor_for(spec) == "packed"
            if captures is not None:
                permitted = {"SlimmableContainer"} if packed else {"WaveNet"}
            else:
                permitted = {"ParametricSlimmableContainer"} if packed else {"HyperA2", "FiLMA2"}
            if model.get("architecture") not in permitted or not isinstance(model.get("config"), dict):
                raise ValueError("Unexpected model architecture in remote result")
            metadata = model.setdefault("metadata", {})
            # New remote workers use the same PyTorch final exporter, including
            # float32 weight compaction. Preserve all weight decimals verbatim
            # at the value level. Old prepared packages may predate provenance.
            from .export_metadata import training_provenance
            provenance = training_provenance(spec)
            targets = [model]
            if captures is not None and packed:
                targets += [child["model"] for child in model["config"].get("submodels", [])
                            if isinstance(child.get("model"), dict)]
            for item in targets:
                md = item.get("metadata", {})
                summary = md.get("training")
                if isinstance(summary, dict) and "validation_esr_full" in summary:
                    for key, value in provenance.items():
                        summary.setdefault(key, value)
            override = captures[index].get("name") if captures is not None else spec["model"].get("metadata", {}).get("name")
            if override:
                from .model_names import set_model_metadata_name
                set_model_metadata_name(model, override)
            filename = model_basename(metadata.get("name"), f"ParaNAM-{index+1}") + extension
            target = root / filename
            if any(previous == target for previous, _ in models):
                target = root / str(index+1) / filename
            models.append((target, model))
        for target, model in models:
            target.parent.mkdir(parents=True, exist_ok=True)
            _write(target, model)
        progress = public_progress(manifest.get("progress", {}))
    progress.update(status="completed", completed_at=progress.get("completed_at") or time.time(), eta=0, message="Remote training completed",
                    exports=[str(path) for path, _ in models], export=str(models[-1][0]))
    _progress(job, **progress)


def public_progress(progress):
    # Remote paths and worker control flags never become local queue state.
    keys = ("epoch", "epochs", "member", "members", "elapsed", "eta", "best_esr",
            "best_train_esr", "best_validation", "esr_history", "esr_history_member",
            "batch_fraction", "batches_completed", "iterations_per_second", "batch_size",
            "train_batches", "completed_epoch", "device_name", "completed_at",
            "completed_members", "member_results")
    return {key: progress[key] for key in keys if key in progress}


class KaggleRequestError(RuntimeError):
    def __init__(self, message, status=None):
        super().__init__(message)
        self.status = status


def _cli(*args, timeout=90, cwd=None):
    import importlib.util
    import sys

    override = os.environ.get("PARANAM_KAGGLE_CLI")
    if not override and importlib.util.find_spec("kaggle") is not None:
        # Windows GUI executables have no usable stdout/stderr. Pass output
        # through a temporary file rather than needing a separate CLI.
        with TemporaryDirectory() as folder:
            response = Path(folder) / "response.json"
            command = [sys.executable]
            if not getattr(sys, "frozen", False):
                command += ["-m", "paranam"]
            command += ["--kaggle-cli", str(response), *map(str, args)]
            result = subprocess.run(command, timeout=timeout, cwd=cwd,
                                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            if not response.is_file():
                raise RuntimeError("The bundled Kaggle client did not return a response.")
            data = _read(response)
            if result.returncode or not data.get("ok"):
                raise KaggleRequestError((data.get("error") or "Kaggle request failed")[-1600:], data.get("http_status"))
            return data.get("output", "").strip()
    executable = shutil.which(override or "kaggle")
    if not executable:
        raise ValueError("Kaggle client unavailable. Use the official client or reinstall ParaNAM Trainer.")
    result = subprocess.run([executable, *map(str, args)], capture_output=True, text=True,
                            encoding="utf-8", errors="replace", timeout=timeout, cwd=cwd,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if result.returncode:
        raise RuntimeError((result.stderr or result.stdout).strip()[-1600:])
    return result.stdout.strip()


def kaggle_username():
    username = os.environ.get("KAGGLE_USERNAME", "")
    if not username:
        folder = Path(os.environ.get("KAGGLE_CONFIG_DIR", Path.home() / ".kaggle"))
        legacy = folder / "kaggle.json"
        if legacy.is_file():
            try:
                username = _read(legacy).get("username", "")
            except (OSError, ValueError):
                pass
    return username


def _poll_status(noun, reference):
    output = _cli(noun, "status", reference)
    if noun == "kernels":
        match = re.search(r'has status "(?:\w+\.)?(\w+)"', output, re.I)
    else:
        match = re.fullmatch(r"\w+", output.splitlines()[-1]) if output else None
    if not match:
        raise ValueError(f"Unrecognized Kaggle {noun} status: {output}")
    return (match[1] if noun == "kernels" else match[0]).lower()


def _missing_dataset(error):
    detail = str(error).lower()
    return "404" in detail or "not found" in detail


def _kernel_status_if_present(reference):
    # The canonical per-job notebook has a unique slug. The list API is
    # eventually consistent; use direct status to reconcile a lost response.
    try:
        return _poll_status("kernels", reference)
    except RuntimeError as error:
        if getattr(error, "status", None) == 404 or _missing_dataset(error):
            return None
        raise


def _owned_kernel_metadata(job, reference, dataset_reference):
    """Fetch exact notebook metadata, never infer ownership from a name alone."""
    with TemporaryDirectory(dir=Path(job) / "remote") as folder:
        try:
            _cli("kernels", "pull", reference, "-p", folder, "-m")
        except RuntimeError as error:
            if getattr(error, "status", None) in (403, 404) or _missing_dataset(error):
                return None
            raise
        path = Path(folder) / "kernel-metadata.json"
        if not path.exists():
            return None
        metadata = _read(path)
        if (str(metadata.get("id", "")).casefold() != reference.casefold()
                or metadata.get("is_private") is not True
                or metadata.get("dataset_sources") != [dataset_reference]
                or type(metadata.get("id_no")) is not int
                or metadata["id_no"] <= 0):
            return None
        code_name = metadata.get("code_file", "")
        if not isinstance(code_name, str) or Path(code_name).name != code_name:
            return None
        code_path = Path(folder) / code_name
        if not code_path.is_file():
            return None
        code = code_path.read_text(encoding="utf-8")
        if "run_paranam(bundles[0], work)" not in code or RESULT not in code:
            return None
        return metadata


def _reconnectable_kernel(status):
    return status in ("queued", "pending", "running", "initializing", "starting",
                      "complete", "completed", "committing", "cancel_requested")


def _reconcile_kernel_conflict(job, reference, error):
    # Never blindly push again on 409: the first request may have started
    # a session. Do not create another notebook to bypass service limits.
    for attempt in range(3):
        try:
            status = _kernel_status_if_present(reference)
        except RuntimeError:
            status = None
        if _reconnectable_kernel(status):
            _progress(job, status="running", message=f"Kaggle notebook already exists ({status}); reconnecting")
            return True
        if attempt < 2:
            time.sleep(3)
    raise KaggleRequestError(
        str(error) + " No matching active/completed notebook could be confirmed. "
        "Check Kaggle Notebooks and active sessions, then Retry.", 409
    ) from None


def _kaggle_dataset_info(reference):
    data = json.loads(_cli("datasets", "status", reference, "--format", "json"))
    version = data.get("current_version_number")
    if type(version) is not int or version < 1:
        raise RuntimeError("Kaggle did not return a valid dataset version")
    return str(data.get("status", "")).lower(), version


def _upload_kaggle_package(job, state, *, upgrade=False):
    """Upload the flat package, leaving previous private dataset versions intact."""
    state_path = job / REMOTE_METADATA
    remote_dir = job / "remote"
    bundle = prepare(job, flat_source=True)
    with TemporaryDirectory(dir=remote_dir) as folder:
        folder = Path(folder)
        try:
            os.link(bundle, folder / INPUT)
        except OSError:
            shutil.copyfile(bundle, folder / INPUT)
        _write(folder / "dataset-metadata.json", {
            "id": state["reference"], "title": state["title"], "licenses": [{"name": "other"}],
        })
        if upgrade:
            _, old_version = _kaggle_dataset_info(state["reference"])
            state["dataset_upgrade_from"] = old_version
            _write(state_path, state)
            _cli("datasets", "version", "-p", str(folder), "-m",
                 "ParaNAM flat source package", "--keep-tabular", "--quiet", timeout=7200)
        else:
            state["dataset_requested"] = True
            state["dataset_layout"] = KAGGLE_DATASET_LAYOUT
            _write(state_path, state)
            _cli("datasets", "create", "-p", str(folder), "--keep-tabular", "--quiet", timeout=7200)
            state["dataset_upload_accepted"] = True
            _write(state_path, state)


def _finish_dataset_upgrade(job, state):
    deadline = time.monotonic() + 1800
    while True:
        status, version = _kaggle_dataset_info(state["reference"])
        if status in ("ready", "complete", "completed") and version > state["dataset_upgrade_from"]:
            state["dataset_layout"] = KAGGLE_DATASET_LAYOUT
            state.pop("dataset_upgrade_from", None)
            _write(job / REMOTE_METADATA, state)
            return
        if status in ("error", "failed", "cancelled", "canceled") or time.monotonic() >= deadline:
            raise RuntimeError("Kaggle updated dataset did not become ready; inspect its version before retrying.")
        time.sleep(8)


def _prepare_failed_kaggle_retry(job, state, reference):
    # Retry must not reattach to a terminal failed version forever. Verify the
    # exact submitted version first, and never submit while it is active.
    previous = reference + ("/" + state["version"] if state.get("version") else "")
    status = _poll_status("kernels", previous)
    if status not in ("error", "failed", "cancelled", "canceled", "cancel_acknowledged"):
        return
    existing = _owned_kernel_metadata(job, reference, state["reference"])
    if existing is None:
        raise KaggleRequestError(
            f"Kaggle could not verify the failed notebook {reference} belongs to this job; "
            "no new version was submitted.")
    state.update(submitted=False, retry_kernel_id=existing["id_no"],
                 retry_kernel_title=existing["title"])
    state.pop("version", None)
    state.pop("id_recovery_attempted", None)
    _write(job / REMOTE_METADATA, state)
    # Do not replay old logs or display the previous version's progress.
    (job / "remote-output.log").unlink(missing_ok=True)
    _progress(job, status="running", epoch=0, completed_epoch=0, batch_fraction=0,
              iterations_per_second=None, best_esr=None, best_train_esr=None,
              esr_history=[], eta=None, message="Restarting failed Kaggle notebook with updated training code")


def _kaggle_stop_before_submit(job, state):
    # Never claim a remote run was stopped when a submission may have succeeded.
    if state.get("submitted") or state.get("kernel_requested"):
        return False
    try:
        action = _read(job / "command.json").get("action")
        requested = action in ("stop", "switch_device")
    except (OSError, ValueError):
        requested = False
    if requested:
        _progress(job, status="paused" if action == "switch_device" else "stopped",
                  message="Kaggle stopped before notebook submission; private captures retained")
    return requested


def run_kaggle(job):
    job = Path(job)
    remote_dir = job / "remote"
    remote_dir.mkdir(exist_ok=True)
    state_path = job / REMOTE_METADATA
    state = _read(state_path) if state_path.exists() else {}
    if state.get("interactive"):
        from .kaggle_interactive import run
        return run(job, state)
    if _kaggle_stop_before_submit(job, state):
        return
    if not state:
        from .kaggle_interactive import supported, run
        if supported():
            return run(job, state)
        instance = _read(job / "instance.json")
        user = instance.get("kaggle_username") or kaggle_username()
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,49}", user, re.I):
            raise ValueError("Enter your Kaggle username before adding the job")
        generation = _read(job / "spec.json").get("kaggle_transfer_generation", "")
        suffix = "-" + generation if re.fullmatch(r"[a-f0-9]{8}", generation) else ""
        title = "paranam-" + instance["id"][:16] + suffix
        reference = f"{user}/{title}"
        kernel_title = "paranam-train-" + instance["id"][:24] + suffix
        state = dict(reference=reference, title=title,
                     kernel_reference=f"{user}/{kernel_title}", kernel_title=kernel_title)
        _write(state_path, state)
    dataset_reference = state["reference"]
    dataset_title = state["title"]
    reference = state.get("kernel_reference", dataset_reference)
    title = state.get("kernel_title", dataset_title)
    if _kaggle_stop_before_submit(job, state):
        return
    _progress(job, status="running", message="Checking private Kaggle dataset")
    if state.get("submitted"):
        _prepare_failed_kaggle_retry(job, state, reference)
    if not state.get("submitted"):
        # A failed legacy run used the nested source ZIP. Update its private
        # dataset once before pushing the corrected notebook version.
        if "dataset_upgrade_from" in state:
            _finish_dataset_upgrade(job, state)
        elif state.get("retry_kernel_id") and state.get("dataset_layout") != KAGGLE_DATASET_LAYOUT:
            _progress(job, status="running", message="Uploading corrected training package to existing private Kaggle dataset")
            _upload_kaggle_package(job, state, upgrade=True)
            _finish_dataset_upgrade(job, state)
        status = None
        if state.get("dataset_requested"):
            try:
                status = _poll_status("datasets", dataset_reference)
            except RuntimeError as error:
                if not _missing_dataset(error):
                    raise
        if status in (None, "not_found") and not state.get("dataset_upload_accepted"):
            _progress(job, status="running", message="Uploading captures to a private Kaggle dataset")
            _upload_kaggle_package(job, state)
        status = status or "pending"
        deadline = time.monotonic() + 1800
        while status not in ("ready", "complete", "completed"):
            if _kaggle_stop_before_submit(job, state):
                return
            if status in ("error", "failed", "cancelled", "canceled") or time.monotonic() >= deadline:
                raise RuntimeError(f"Kaggle dataset did not become ready: {status}")
            time.sleep(8)
            try:
                status = _poll_status("datasets", dataset_reference)
            except RuntimeError as error:
                if not _missing_dataset(error):
                    raise
        exists = False
        if state.get("kernel_requested"):
            try:
                previous_status = _kernel_status_if_present(reference)
            except RuntimeError as error:
                # Some Kaggle responses use 403 for a nonexistent notebook.
                # Preserve the old listing fallback, but do not assume a
                # failed status request proves a new submission is safe.
                import csv

                listing = _cli("kernels", "list", "--mine", "--search", title, "--csv")
                if any(reference.casefold() == field.strip().casefold()
                       for row in csv.reader(listing.splitlines()) for field in row):
                    existing = _owned_kernel_metadata(job, reference, dataset_reference)
                    if existing is None:
                        raise error
                previous_status = None
            exists = _reconnectable_kernel(previous_status)
            if exists:
                _progress(job, status="running", message=f"Reconnecting to Kaggle notebook ({previous_status})")
        if not exists:
            if _kaggle_stop_before_submit(job, state):
                return
            with TemporaryDirectory(dir=remote_dir) as folder:
                folder = Path(folder)
                code = BOOTSTRAP + f'''
inputs = Path("/kaggle/input")
bundles = list(inputs.rglob({INPUT!r}))
if not bundles:
    bundles = [path.parent for path in inputs.rglob("instance-id.txt")]
if len(bundles) != 1:
    raise RuntimeError("The private ParaNAM training package is missing")
work = Path("/tmp/paranam-job")
os.environ["PARANAM_KAGGLE_PORTABLE_CHECKPOINT"] = "1"
run_paranam(bundles[0], work)
shutil.copyfile(work / {RESULT!r}, Path("/kaggle/working") / {RESULT!r})
if (work / {KAGGLE_CHECKPOINT!r}).is_file():
    shutil.copyfile(work / {KAGGLE_CHECKPOINT!r}, Path("/kaggle/working") / {KAGGLE_CHECKPOINT!r})
'''
                (folder / "train.py").write_text(code, encoding="utf-8")
                metadata = {
                    "id": reference, "code_file": "train.py", "title": title, "language": "python",
                    "kernel_type": "script", "is_private": True, "enable_internet": True,
                    "enable_gpu": True, "enable_tpu": False,
                    "machine_shape": "NvidiaTeslaT4", "docker_image_pinning_type": "latest",
                    "dataset_sources": [dataset_reference],
                }
                if state.get("retry_kernel_id"):
                    metadata.update(id_no=state["retry_kernel_id"],
                                    title=state["retry_kernel_title"])
                _write(folder / "kernel-metadata.json", metadata)
                if _kaggle_stop_before_submit(job, state):
                    return
                already_requested = bool(state.get("kernel_requested"))
                state["kernel_requested"] = True
                _write(state_path, state)
                # Close the race between the GUI accepting Stop and publishing
                # the durable submission intent. No API call has occurred yet.
                if not already_requested:
                    before = dict(state, kernel_requested=False)
                    if _kaggle_stop_before_submit(job, before):
                        state["kernel_requested"] = False
                        _write(state_path, state)
                        return
                _progress(job, status="running", message=f"Submitting private Kaggle notebook ({reference})")
                try:
                    pushed = _cli("kernels", "push", "-p", str(folder), "--accelerator", "NvidiaTeslaT4")
                except RuntimeError as error:
                    if getattr(error, "status", None) != 409 and "409" not in str(error):
                        raise
                    try:
                        _reconcile_kernel_conflict(job, reference, error)
                    except KaggleRequestError:
                        # Only recover a reported name/slug conflict, not a GPU
                        # quota, permission, or unknown service conflict.
                        if "notebook name or identifier conflict" not in str(error):
                            raise
                        import csv
                        listing = _cli("kernels", "list", "--mine", "--search", title, "--csv")
                        present = any(reference.casefold() == field.strip().casefold()
                                      for row in csv.reader(listing.splitlines()) for field in row)
                        metadata = _read(folder / "kernel-metadata.json")
                        if present:
                            # A private notebook may exist without a runnable
                            # version. Recover its actual numeric identifier
                            # only after verifying the exact job's data source.
                            existing = _owned_kernel_metadata(job, reference, dataset_reference)
                            if existing is None:
                                raise KaggleRequestError(
                                    "Kaggle HTTP 409: a notebook with this name exists, but its ownership by this job could not be verified. "
                                    f"Inspect https://www.kaggle.com/code/{reference} before retrying.", 409)
                            if state.get("id_recovery_attempted"):
                                raise KaggleRequestError(
                                    f"Kaggle HTTP 409 persists for verified notebook {reference} (numeric ID {existing['id_no']}). "
                                    "Check the notebook in Kaggle; no further versions were submitted.", 409)
                            metadata["id_no"] = existing["id_no"]
                            metadata["title"] = existing["title"]
                            state["id_recovery_attempted"] = True
                            message = f"Recovering existing private Kaggle notebook by numeric ID {existing['id_no']}"
                        else:
                            if state.get("name_recovery_attempted"):
                                raise KaggleRequestError(
                                    f"Kaggle HTTP 409 persists after changing notebook name ({reference}). "
                                    "No active notebook was confirmed; no further names will be generated.", 409)
                            title = "paranam-train-" + uuid.uuid4().hex[:16]
                            reference = dataset_reference.split("/", 1)[0] + "/" + title
                            state.update(kernel_reference=reference, kernel_title=title,
                                         name_recovery_attempted=True)
                            metadata.update(id=reference, title=title)
                            message = f"Recovering Kaggle notebook name conflict ({reference})"
                        state.pop("version", None)
                        _write(state_path, state)
                        _write(folder / "kernel-metadata.json", metadata)
                        _progress(job, status="running", message=message)
                        pushed = _cli("kernels", "push", "-p", str(folder), "--accelerator", "NvidiaTeslaT4")
                        match = re.search(r"Kernel version (\d+) successfully pushed", pushed)
                        if match is None:
                            raise RuntimeError("Kaggle did not confirm the replacement notebook version")
                        state["version"] = match[1]
                else:
                    match = re.search(r"Kernel version (\d+) successfully pushed", pushed)
                    if match is None:
                        raise RuntimeError("Kaggle did not confirm the notebook version")
                    state["version"] = match[1]
        state["submitted"] = True
        state.pop("retry_kernel_id", None)
        state.pop("retry_kernel_title", None)
        _write(state_path, state)
    if state.get("version"):
        reference += "/" + state["version"]
    monitor_kaggle(job, reference, remote_dir)


def _read_kaggle_metrics(job, logs):
    for line in reversed(logs.splitlines()):
        _, separator, payload = line.partition(PROGRESS_LINE)
        if separator:
            try:
                report_remote_metrics(job, json.loads(payload), "Kaggle")
            except (TypeError, ValueError):
                continue
            break


def _poll_kaggle_log(job, reference):
    try:
        logs = _cli("kernels", "logs", reference)
    except (RuntimeError, subprocess.TimeoutExpired):
        return
    from .kaggle_stream import decode_log_blob
    logs = decode_log_blob(logs)
    sync_remote_log(job, logs)
    _read_kaggle_metrics(job, logs)


def monitor_kaggle(job, reference, remote_dir):
    """Stream log events independently of notebook status/output polling."""
    from .kaggle_stream import KaggleLogStream

    stream = None
    status_at = log_at = 0.
    status = ""
    polling = bool(os.environ.get("PARANAM_KAGGLE_CLI"))
    try:
        while True:
            now = time.monotonic()
            if now >= status_at:
                status = _poll_status("kernels", reference)
                status_at = time.monotonic() + 12
                if status in ("complete", "completed"):
                    if stream is not None:
                        stream.drain(job)
                        stream.close()
                    _poll_kaggle_log(job, reference)
                    _progress(job, status="running", message="Downloading Kaggle models")
                    with TemporaryDirectory(dir=remote_dir) as folder:
                        _cli("kernels", "output", reference, "-p", folder,
                             "--file-pattern", r"paranam-(?:result|checkpoint)\.zip$", timeout=1800)
                        import_result(job, Path(folder) / RESULT)
                        checkpoint = Path(folder) / KAGGLE_CHECKPOINT
                        if checkpoint.is_file():
                            from .colab_backend import _checkpoint_entries
                            try:
                                with zipfile.ZipFile(checkpoint) as saved:
                                    _checkpoint_entries(saved, _read(job / "instance.json")["id"])
                                    if saved.testzip() is not None:
                                        raise ValueError("Checkpoint ZIP checksum failed")
                                os.replace(checkpoint, Path(remote_dir) / KAGGLE_CHECKPOINT)
                                state_path = job / REMOTE_METADATA
                                state = _read(state_path) if state_path.is_file() else {}
                                state["completed_checkpoint_downloaded"] = True
                                _write(state_path, state)
                            except (OSError, ValueError, RuntimeError, zipfile.BadZipFile) as error:
                                _append_log(job, "\nPortable checkpoint unavailable: " + type(error).__name__ + "\n")
                    return
                if status in ("error", "failed", "cancelled", "canceled", "cancel_acknowledged"):
                    if stream is not None:
                        stream.drain(job)
                        stream.close()
                    _poll_kaggle_log(job, reference)
                    if status in ("cancelled", "canceled", "cancel_acknowledged"):
                        _progress(job, status="stopped", message="Kaggle confirmed cancellation; private captures retained. Resume restarts training.",
                                  resume_available=False)
                        return
                    raise RuntimeError(f"Kaggle run {status}. Open the Kaggle notebook for details.")
                if status != "running":
                    _progress(job, status="running", message=f"Kaggle: {status}")
                elif stream is None and not polling:
                    stream = KaggleLogStream(reference)
                    stream.start()
                    _progress(job, status="running", message="Kaggle: connecting live log stream")
            if status == "running":
                if stream is not None and not polling:
                    stream.drain(job)
                    if stream.unavailable():
                        stream.close()
                        polling = True
                        _progress(job, status="running", message="Kaggle log stream unavailable; using periodic log updates")
                if polling and now >= log_at:
                    _poll_kaggle_log(job, reference)
                    log_at = time.monotonic() + 12
            time.sleep(.25 if stream is not None and not polling else 1.)
    finally:
        if stream is not None:
            stream.close()
