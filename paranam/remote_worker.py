"""Entrypoint for the private Kaggle notebook and the interactive Colab notebook."""
import json
import os
from pathlib import Path
import sys
from threading import Event, Thread
import zipfile

from .remote_training import PROGRESS_LINE, RESULT, _read, _write, public_progress


def main(job):
    from .fast_cpu_options import uses_cloud_vulkan
    from .workspace import Workspace

    job = Path(job).resolve()
    project = job / "project"
    (project / "training").mkdir(exist_ok=True)
    spec_path = job / "spec.json"
    spec = _read(spec_path)
    spec.update(project=str(project), original_project=str(project), models_directory=str(job / "models"))
    from .fast_cpu_options import migrate_preferences
    for note in migrate_preferences(spec["preferences"]):
        print(f"Device migration: {note}", flush=True)
    if uses_cloud_vulkan(spec["preferences"]):
        if spec.get("remote_engine") == "bolt":
            from .bolt_training import run as run_job, available
            if not available():
                raise RuntimeError("The Linux Bolt executable is missing from the training package.")
            if any(job.glob("resume-*.ckpt*")):
                raise RuntimeError("Bolt cannot resume a previous engine's checkpoint.")
            print("Remote training engine: Bolt", flush=True)
        else:
            from .cloud_vulkan import probe_compute
            from .fast_cpu_training import run as run_job
            probe_compute()
    else:
        raise RuntimeError(
            "Remote training now runs only on Kaggle/Colab with the cpugrad "
            f"GPU backend; this job's device is {spec['preferences'].get('device')!r}. "
            "Requeue it as Kaggle or Colab.")
    spec["fingerprint"] = Workspace(project).fingerprint()
    _write(spec_path, spec)
    from .device_transfer import rebase_incoming_state
    rebase_incoming_state(job, spec)
    progress_path = job / "progress.json"
    stop = Event()

    def report_progress():
        previous = None
        while not stop.wait(3.0):
            try:
                # Keep the cloud log small. The final archive carries full ESR history.
                data = public_progress(_read(progress_path))
                data.pop("esr_history", None)
                line = json.dumps(data)
            except (OSError, ValueError):
                continue
            if line != previous:
                print(PROGRESS_LINE + line, flush=True)
                previous = line

    observer = Thread(target=report_progress, daemon=True)
    observer.start()
    try:
        run_job(job)
    finally:
        stop.set()
        observer.join()
    progress = _read(progress_path)
    if progress["status"] == "paused":
        # The automatic Colab controller downloads the durable checkpoints
        # before releasing the runtime. A pause is not a training failure.
        return
    if progress["status"] != "completed":
        raise RuntimeError(progress.get("message", "The remote training did not complete"))
    if os.environ.get("PARANAM_KAGGLE_PORTABLE_CHECKPOINT") == "1":
        from .device_transfer import write_local_checkpoint
        from .remote_training import KAGGLE_CHECKPOINT
        try:
            write_local_checkpoint(job, spec, job / KAGGLE_CHECKPOINT)
        except (OSError, ValueError, RuntimeError) as error:
            print("Portable checkpoint unavailable: " + type(error).__name__, flush=True)
    files = progress.get("exports") or [progress["export"]]
    with zipfile.ZipFile(job / RESULT, "w", zipfile.ZIP_DEFLATED) as archive:
        names = []
        for i, path in enumerate(map(Path, files)):
            name = f"models/{i}{path.suffix}"
            archive.write(path, name)
            names.append(name)
        archive.writestr("manifest.json", json.dumps({
            "id": (job / "instance-id.txt").read_text(encoding="utf-8").strip(),
            "models": names, "progress": public_progress(progress),
        }))


if __name__ == "__main__":
    main(sys.argv[1])
