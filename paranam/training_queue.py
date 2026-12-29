"""Persistent training instances backed by immutable, deduplicated capture copies."""

from __future__ import annotations

import copy
import filecmp
import hashlib
import os
import re
import shutil
from pathlib import Path
import time
import uuid
from contextlib import contextmanager

from filelock import FileLock, Timeout

from nam.capture.project import atomic_write_json, load_project, save_project
from .workspace import Workspace, read_json
from . import training

ACTIVE = {"starting", "running", "scoring", "pausing", "stopping"}
FINISHED = {"completed", "needs_captures", "paused", "stopped", "failed", "interrupted"}



def _canonical_entry_device(device):
    """Existing jobs point at the matching cpugrad device; Automatic is
    resolved by the queue controller into GPU/CPU, never shown as a choice."""
    if device == "auto":
        return device
    from .fast_cpu_options import canonical_device
    try:
        return canonical_device(device)[0]
    except ValueError:
        return device

def immutable_audio(source, cache):
    """Never hardlink a mutable project recording into a running training job."""
    source = Path(source).resolve(strict=True)
    cache.mkdir(parents=True, exist_ok=True)
    temporary = cache / (uuid.uuid4().hex + ".pending")
    before = source.stat()
    digest = hashlib.sha256()
    try:
        with source.open("rb") as src, temporary.open("wb") as dst:
            while block := src.read(1024 * 1024):
                digest.update(block)
                dst.write(block)
        after = source.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError(
                "A recording changed while preparing training. Add the job again after recording finishes."
            )
        target = cache / (digest.hexdigest() + ".wav")
        # The cache is append-only. Existing instances keep referencing the same bytes.
        with FileLock(str(cache / "store.lock")):
            if not target.exists():
                temporary.replace(target)
        return str(target)
    finally:
        temporary.unlink(missing_ok=True)


def snapshot_workspace(workspace, root, *, editable=False):
    """Freeze audio when queueing and use read references while editing Retrain.

    Queue jobs use content-addressed hardlinked immutable audio for storage
    efficiency. Retrain keeps project metadata only until a new job is queued.
    """
    root = Path(root).resolve()
    if editable:
        return _snapshot_workspace(workspace, root, editable=True)
    root.mkdir(parents=True, exist_ok=True)
    # A published cache object must remain reachable until the snapshot links it.
    with FileLock(str(root / "cache-usage.lock")):
        return _snapshot_workspace(workspace, root, editable=False)


def _snapshot_workspace(workspace, root, *, editable):
    identifier = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8]
    destination = root / "instances" / identifier / "project"
    destination.mkdir(parents=True)
    project = workspace.project.model_copy(deep=True)
    preferences = copy.deepcopy(workspace.preferences)
    preferences.setdefault("advanced_parametric", {}).setdefault(
        "rms_loss_normalization",
        workspace.training_options("parametric")["rms_loss_normalization"],
    )
    preferences["draft_controls"] = copy.deepcopy(workspace.draft_controls)
    preferences["_queue_source_project"] = preferences.get(
        "_queue_source_project", str(workspace.directory)
    )
    paths = {}

    def freeze(path, relative):
        original = (workspace.directory / path).resolve()
        if editable:
            return str(original)
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if original not in paths:
            paths[original] = immutable_audio(original, root / "audio")
        try:
            os.link(paths[original], target)
        except OSError:
            shutil.copy2(original, target)
        return relative

    from .chunk_signals import chunks_enabled, input_signature, source_for_chunks
    chunked = chunks_enabled(preferences)
    chunk_source = source_for_chunks(workspace.directory, preferences) if chunked else None
    # input_signature can migrate a legacy signature in place.
    signature = input_signature(workspace.directory, preferences) if chunked else None
    applied_signature = preferences.get("chunk_applied_settings") if chunked else None
    current_chunk_plan = applied_signature is not None and applied_signature == signature
    if editable and chunked and not current_chunk_plan and applied_signature:
        # Frozen legacy jobs have content-addressed WAVs but no chunk manifest.
        # A filesystem copy can change the old mtime without changing the audio.
        cache_manifest = read_json(workspace.directory / ".audio-cache.json", {})
        old_stat = applied_signature.get("custom_input_stat")
        ignored = {"custom_input_stat", "source_sha256", "strategy_version"}
        same_config = all(applied_signature.get(k) == v for k, v in signature.items()
                          if k not in ignored)
        current_chunk_plan = bool(
            old_stat and "source_sha256" not in applied_signature
            and same_config
            and applied_signature.get("strategy_version") in (4, 5, signature["strategy_version"])
            and old_stat[0] == (workspace.directory / chunk_source).stat().st_size
            and signature["source_sha256"] + ".wav" in cache_manifest.get("wavs", [])
        )
    if preferences["input_mode"] == "chunks":
        preferences.update(input_mode="custom", parametric_input_mode="custom", signal_strategy="chunks")
    project.train_input = freeze(project.train_input, "signals/anchor-chunks.wav" if chunked else {
        "standard": "input_standard.wav", "tts": "input_tts_v11.wav",
        "trunc": "input_trunc.wav", "faverooo": "input_faverooo.wav",
    }.get(preferences["input_mode"], "input_custom.wav"))
    if chunked:
        frozen_source = freeze(chunk_source, "signals/chunk-source.wav")
        mode = preferences["input_mode"]
        if mode == "custom":
            preferences["custom_input"] = frozen_source
        else:
            preferences["chunk_source_overrides"] = {mode: frozen_source}
        # Do not relabel an already captured legacy plan as the new strategy.
        # Frozen jobs retain their exact recorded dry WAVs even after migration.
        if current_chunk_plan:
            preferences["chunk_applied_settings"] = input_signature(
                destination, preferences, version=applied_signature["strategy_version"]
            )
        preferences.pop("chunk_anchor", None)
        preferences["chunk_applied_input"] = project.train_input
    else:
        if preferences["input_mode"] == "faverooo":
            preferences["faverooo_input"] = project.train_input
        preferences["custom_input"] = (
            project.train_input
            if preferences["input_mode"] != "standard"
            else preferences.get("custom_input", "")
        )
    project.validation_input = freeze(project.validation_input, "input_validation.wav")
    synthetic_refs = {}
    input_refs = {}
    for index, entry in enumerate(project.entries):
        if entry.input_path:
            source = entry.input_path
            if source not in input_refs:
                input_refs[source] = freeze(source, f"signals/chunk-{len(input_refs):05d}.wav")
            entry.input_path = input_refs[source]
        if entry.y_path and entry.status == "captured":
            if entry.synthetic_mute:
                source = entry.y_path
                if source not in synthetic_refs:
                    synthetic_refs[source] = freeze(
                        source, f"captures/synthetic-mute-{entry.split}.wav"
                    )
                entry.y_path = synthetic_refs[source]
            else:
                entry.y_path = freeze(
                    entry.y_path, f"captures/entry-{index:05d}-{entry.split}.wav"
                )
    save_project(project, destination)
    atomic_write_json(destination / "paranam.json", preferences)
    if paths:
        atomic_write_json(destination / ".audio-cache.json", {
            "wavs": sorted({Path(value).name for value in paths.values()})
        })
    previous = training.current_job(workspace.directory)
    if (
        not editable
        and preferences["mode"] == "active_learning"
        and previous
        and training.job_progress(previous).get("status") == "needs_captures"
    ):
        (destination / "training").mkdir()
        atomic_write_json(
            destination / "training" / "current.json", {"directory": str(previous)}
        )
    return Workspace(destination)


def _prune_audio_cache(root):
    """Remove cache-only inodes, including after a previous queue-only removal."""
    cache = root / "audio"
    if not cache.is_dir() or cache.resolve() != cache:
        return 0
    with FileLock(str(root / "cache-usage.lock")):
        retained = {
            name
            for manifest in (root / "instances").glob("*/project/.audio-cache.json")
            if not manifest.parent.parent.name.startswith(".queue-delete-")
            for name in read_json(manifest, {"wavs": []}).get("wavs", [])
        }
        removed = 0
        for wav in cache.glob("*.wav"):
            if (wav.name in retained or wav.is_symlink()
                    or not re.fullmatch(r"[0-9a-f]{64}\.wav", wav.name)):
                continue
            try:
                if wav.is_file() and wav.stat().st_nlink == 1:
                    wav.unlink()
                    removed += 1
            except FileNotFoundError:
                pass
        return removed


def _managed_job(entry):
    project = Path(entry["project"]).resolve()
    job = Path(entry["job"])
    training_root = project / "training"
    instances = training_root / "queue-data" / "instances"
    if (job.parent not in (training_root, instances)
            or job == training_root / "queue-data" or job.resolve() != job):
        raise ValueError("Training data is outside the project's managed job folders.")
    return project, job, job.parent == instances


def _retained_exports(job, spec):
    progress = training.job_progress(job)
    candidates = [spec.get("models_directory"), progress.get("export"),
                  *(progress.get("exports") or ())]
    if spec.get("project"):
        candidates.append(Path(spec["project"]) / "models")
    retained = []
    for name in candidates:
        if name:
            path = Path(name)
            if not path.is_absolute():
                path = job / path
            if path.exists() and path.resolve().is_relative_to(job):
                retained.append(path.resolve().relative_to(job))
    roots = sorted(set(retained), key=lambda p: (len(p.parts), str(p)))
    if Path(".") in roots:
        raise ValueError("The export folder and training job share the same directory.")
    return [p for p in roots if not any(parent in roots for parent in p.parents)]


def _instance_files(job):
    """List files in the generated instance without following links or junctions."""
    for directory, folders, files in os.walk(job):
        parent = Path(directory)
        folders[:] = [name for name in folders if (parent / name).resolve() == parent / name]
        for name in files:
            yield parent / name


def _unused_instance_cleanup(job):
    progress = training.job_progress(job)
    exports = [progress.get("export"), *(progress.get("exports") or ())]
    published = {(job / name).resolve() for name in exports if name}
    retained = []
    removed = 0
    for path in _instance_files(job):
        relative = path.relative_to(job)
        worker_model = (
            len(relative.parts) == 2
            and re.fullmatch(r"member-\d+", relative.parts[0])
            and path.name in {"model.nam", "model_parametric.pnam"}
        )
        if path.resolve() == path and (
            path in published or (path.suffix.lower() in {".nam", ".pnam"} and not worker_model)
        ):
            retained.append(relative)
        else:
            removed += 1
    return retained, removed


def _queue_instance_references(entries, instances):
    protected = set()
    for entry in entries:
        job = Path(entry["job"]).resolve()
        paths = {job, Path(entry["project"])}
        spec = read_json(job / "spec.json", {}, tolerate_corrupt=True)
        if spec.get("project"):
            workspace = job / spec["project"]
            paths.add(workspace)
            dataset = spec.get("data") or {}
            paths.update(
                workspace / row[key]
                for split in ("train", "validation")
                for row in dataset.get(split, ())
                for key in ("x_path", "y_path")
                if row.get(key)
            )
        for path in paths:
            candidate = path.resolve()
            if candidate != instances and candidate.is_relative_to(instances):
                protected.add(candidate.relative_to(instances).parts[0])
    return protected


@contextmanager
def _discard_instance_files(job, retained):
    staged = job.with_name(".queue-delete-" + uuid.uuid4().hex)
    restored = []
    job.rename(staged)
    try:
        for relative in retained:
            path = job / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            (staged / relative).rename(path)
            restored.append(relative)
        yield
    except BaseException:
        for relative in reversed(restored):
            (job / relative).rename(staged / relative)
        if job.exists():
            # Only empty parent directories created for retained exports remain.
            for path in sorted(job.rglob("*"), key=lambda p: len(p.parts), reverse=True):
                path.rmdir()
            job.rmdir()
        staged.rename(job)
        raise
    shutil.rmtree(staged)


def complete_old_snapshot(job, spec):
    """Give a job queued by an older version what the training engines now expect in its recipe."""
    learning = spec.setdefault("learning", {})
    before = dict(learning)
    if (spec.get("queue_snapshot") and learning.get("snr_weighted_loss_normalization")
            and "snr_noise_powers" not in learning):
        # Older queue snapshots renamed recordings without keeping the noise measurement, and the frozen paths no
        # longer match the original captures_raw manifest. Recover it only from matching source WAVs, as the PyTorch
        # worker did; recomputing from the frozen path cannot match.
        learning["snr_noise_powers"] = freeze_snr_noise(spec["original_project"], Workspace(Path(spec["project"])))
    if (spec.get("static_captures") is None and "rms_loss_normalization" not in learning
            and learning.get("waveform_loss", "mse") == "mse"):
        # Legacy parametric specs predate the RMS toggle; the PyTorch worker defaulted it on for MSE.
        learning["rms_loss_normalization"] = True
    if learning != before:
        atomic_write_json(Path(job) / "spec.json", spec)


def freeze_snr_noise(source, snapshot, source_project=None):
    """Bind raw pre-blip noise to the frozen training WAVs in a queue instance."""
    import soundfile as sf
    from nam.capture.session import pre_blip_noise_power

    source = Path(source)
    if source_project is None:
        source_project = load_project(source)
    powers = {}
    for index, frozen in enumerate(snapshot.project.entries):
        if frozen.split != "train" or frozen.status != "captured":
            continue
        if frozen.synthetic_mute:
            # There is no real pre-blip noise recording for a synthetic target.
            powers[Path(frozen.y_path).as_posix()] = None
            continue
        original = (
            source_project.entries[index] if index < len(source_project.entries) else None
        )
        frozen_path = snapshot.directory / frozen.y_path
        if (
            original is None
            or original.split != frozen.split
            or original.index != frozen.index
            or original.params != frozen.params
            or original.captured_at != frozen.captured_at
            or not (source / original.y_path).is_file()
            or not filecmp.cmp(source / original.y_path, frozen_path, shallow=False)
        ):
            raise ValueError(
                f"Cannot match the original capture for {frozen.y_path}. "
                "Add a new training instance using the current recordings."
            )
        original_path = source / original.y_path
        has_manifest = any(
            (parent / "captures_raw" / "manifest.json").is_file()
            for parent in original_path.parents
        )
        if has_manifest:
            noise_power = pre_blip_noise_power(
                original_path, sf.info(frozen_path).samplerate
            )
        else:
            # Imported and legacy captures have no preserved pre-blip return.
            # Store an explicit "unavailable" value so default-on SNR can
            # safely use unity weights, without inventing a noise measurement.
            import warnings
            warnings.warn(
                f"SNR unavailable for {original.y_path}: no raw preamble. "
                "Using unity SNR weights for this take."
            )
            noise_power = None
        powers[Path(frozen.y_path).as_posix()] = noise_power
    return powers


class TrainingQueue:
    def __init__(self, directory):
        self.directory = Path(directory).resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path = self.directory / "queue.json"
        self.lock = FileLock(str(self.directory / "queue.lock"))

    def entries(self):
        return read_json(self.path, {"entries": []})["entries"]

    def clear_cache(self, project):
        from .recovery import require_resolved

        project = Path(project).resolve()
        root = project / "training" / "queue-data"
        instances = root / "instances"
        if not root.is_dir() or root.resolve() != root:
            return 0
        removed = 0
        with self.lock:
            entries = self.entries()
            require_resolved(self.path)
            if instances.is_dir() and instances.resolve() == instances:
                protected = _queue_instance_references(entries, instances)
                with FileLock(str(root / "cache-usage.lock")):
                    for job in instances.iterdir():
                        if (
                            job.name in protected
                            or not re.fullmatch(r"\d{8}-\d{6}-[0-9a-f]{8}", job.name)
                            or not job.is_dir()
                            or job.resolve() != job
                        ):
                            continue
                        guard = job / "project" / "training" / "worker.lock"
                        if guard.is_file():
                            try:
                                with FileLock(str(guard), timeout=0):
                                    pass
                            except Timeout:
                                continue
                        retained, count = _unused_instance_cleanup(job)
                        if count or not retained:
                            with _discard_instance_files(job, retained):
                                removed += count
            return removed + _prune_audio_cache(root)

    @staticmethod
    def snapshot_root(workspace):
        # Keep large audio copies on the project's drive; only the small queue index
        # belongs in application data. Projects remain self-contained for backups.
        source = Path(
            workspace.preferences.get("_queue_source_project", workspace.directory)
        )
        return source / "training" / "queue-data"

    def _edit(self, operation):
        from .recovery import require_resolved

        with self.lock:
            data = read_json(self.path, {"version": 1, "entries": []})
            require_resolved(self.path)
            result = operation(data["entries"])
            atomic_write_json(self.path, data)
            return result

    def add(self, workspace):
        # Clear cache must see either a fully published job or no new snapshot.
        with self.lock:
            return self._add(workspace)

    def _add(self, workspace):
        if not workspace.training_ready():
            raise ValueError(workspace.capture_setup_problem() or "Complete every planned capture before adding training.")
        frozen = snapshot_workspace(workspace, self.snapshot_root(workspace))
        from .cadences import editable_cadences

        frozen.preferences["advanced_" + frozen.project.capture_type] = (
            editable_cadences(frozen, frozen.training_options())
        )
        frozen.save()
        job = training.make_job(frozen, job_directory=frozen.directory.parent)
        spec = read_json(job / "spec.json")
        if spec["learning"].get("snr_weighted_loss_normalization"):
            # Retraining from a historical frozen job must not depend on the
            # source rig still having its pre-blip raw recordings. The old job
            # has already frozen the exact noise values for these same takes.
            previous_job = workspace.preferences.get("_retrain_source_job")
            if previous_job:
                previous_spec = read_json(Path(previous_job) / "spec.json")
                previous_noise = previous_spec.get("learning", {}).get("snr_noise_powers")
                if not isinstance(previous_noise, dict):
                    # Jobs made before default-on SNR have no frozen noise.
                    # Their audio is valid; do not pretend noise was measured.
                    previous_noise = {}
                from nam.capture.project import load_project

                original_project = load_project(Path(previous_spec["project"]))
                powers = {}
                capture_id = workspace.preferences.get("_retrain_source_capture")
                if capture_id:
                    original_project.entries = [e for e in original_project.entries if e.capture_id == capture_id]
                if len(original_project.entries) != len(frozen.project.entries):
                    raise ValueError("Retrain captures no longer match the original plan")
                for old, new in zip(original_project.entries, frozen.project.entries):
                    if old.split != new.split or old.params != new.params:
                        raise ValueError("Retrain captures no longer match the original plan")
                    if old.split == "train" and old.status == "captured":
                        # None explicitly records unavailable pre-blip noise.
                        # Older jobs with no SNR data are still retrainable.
                        powers[new.y_path] = previous_noise.get(old.y_path)
                spec["learning"]["snr_noise_powers"] = powers
            else:
                spec["learning"]["snr_noise_powers"] = freeze_snr_noise(
                    workspace.directory, frozen, workspace.project
                )
        source = frozen.preferences["_queue_source_project"]
        spec.update(
            original_project=source,
            queue_snapshot=True,
            models_directory=str(
                Path(source) / "models" / frozen.directory.parent.name
            ),
        )
        atomic_write_json(job / "spec.json", spec)
        progress = training.job_progress(job)
        progress.update(status="queued", message="Waiting in the training queue")
        atomic_write_json(job / "progress.json", progress)
        entry = dict(
            id=uuid.uuid4().hex,
            job=str(job),
            project=source,
            name=workspace.project.name or workspace.directory.name,
            kind=workspace.project.capture_type,
            created_at=time.time(),
            state="queued",
            device=spec["preferences"]["device"],
        )
        if entry["device"] == "kaggle":
            entry["kaggle_username"] = spec["preferences"].get("kaggle_username", "")
        atomic_write_json(job / "instance.json", entry)
        self._edit(lambda entries: entries.append(entry))
        return entry

    def retrain(self, identifier, member=None):
        """Open an independent editable copy of this job's exact original plan.

        Never derive the retrain dataset from the currently open project or
        regenerate it using newer LHS/Sobol settings. Frozen audio belongs to
        the old instance; a fresh editable copy keeps it immutable.
        """
        with self.lock:
            return self._retrain(identifier, member=member)

    def _retrain(self, identifier, member=None):
        entry = self.get(identifier)
        if not entry or entry["state"] not in FINISHED | {"queued", "starting", "running"}:
            raise ValueError(
                "Select a queued, running, stopped, paused or finished training instance."
            )
        spec = read_json(Path(entry["job"]) / "spec.json")
        if not spec or not Path(spec.get("project", "")).is_dir():
            raise ValueError("The original training snapshot is unavailable.")
        source_directory = Path(spec["project"])
        read_json(source_directory / "capture_project.json")
        original = load_project(source_directory)
        missing = [e.y_path for e in original.entries
                   if e.status == "captured" and not (source_directory / e.y_path).is_file()]
        if missing:
            raise ValueError(f"Original training recording is missing: {missing[0]}. "
                             "Restore the training snapshot before retraining.")
        snapshot = Workspace(source_directory)
        # A later active-learning round may have appended *pending* proposals
        # to the same frozen project. They were not part of this job's training
        # dataset and must never be imported into Retrain.
        snapshot.project.entries = [
            capture for capture in snapshot.project.entries
            if capture.status == "captured"
        ]
        if member is not None:
            captures = spec.get("static_captures") or []
            if not 0 <= member < len(captures):
                raise ValueError("Unknown static batch member.")
            capture = copy.deepcopy(captures[member])
            snapshot.project.entries = [e for e in snapshot.project.entries if e.capture_id == capture["id"]]
            for item in snapshot.project.entries:
                if item.take_group:
                    item.take_group = capture["id"]
            snapshot.project.n_train_lhs = 1
            snapshot.preferences["static_captures"] = [capture]
            snapshot.preferences["_retrain_source_capture"] = capture["id"]
        workspace = snapshot_workspace(
            snapshot, self.snapshot_root(snapshot), editable=True
        )
        saved = copy.deepcopy(spec.get("preferences", {}))
        # Capture settings and relocated input references belong to the editable
        # snapshot, never to the historical job's preferences. Only restore
        # training choices from spec.json, not stale plan or signal settings.
        capture_keys = {
            "capture_type", "capture_level_dbfs", "pending_calibration",
            "input_mode", "parametric_input_mode", "static_input_mode",
            "custom_input", "faverooo_input", "signal_strategy",
            "anchor_seconds", "chunk_seconds", "chunk_anchor",
            "static_captures", "n_train", "n_validation", "seed", "lhs_method",
            "validation_method", "corners", "include_default_as_additional_capture",
            "_include_default_capture_touched", "draft_controls", "draft_plan_rules",
            "repeat_capture_reference", "capture_order", "capture_passes",
        }
        for key in tuple(saved):
            if (key in capture_keys or key.startswith("chunk_")
                    or key in ("rate_schedule", "_queue_source_project")):
                saved.pop(key)
        effective = saved.pop("advanced_training", None)
        if isinstance(effective, dict):
            saved["advanced_" + saved.get("capture_type", entry["kind"])] = (
                copy.deepcopy(effective)
            )
        workspace.preferences.update(saved)
        # The source project's plan may have been changed after this job was
        # queued; never import that plan or its current recording paths.
        workspace.preferences["_queue_source_project"] = entry["project"]
        workspace.preferences["_retrain_source_job"] = str(Path(entry["job"]).resolve())
        # Start the editor from the plan that supplied the frozen recordings.
        # Old spec preferences may predate migration of knob limits into rules.
        workspace.draft_controls = [c.to_dict() for c in workspace.project.control_specs()]
        workspace.preferences["draft_plan_rules"] = [
            rule.model_dump(mode="json") for rule in workspace.project.plan_rules
        ]
        workspace.project.user_metadata = copy.deepcopy(snapshot.project.user_metadata)
        if isinstance(effective, dict):
            from .cadences import editable_cadences, stored_schedules
            workspace.preferences[
                "advanced_" + saved.get("capture_type", entry["kind"])
            ] = editable_cadences(
                snapshot, workspace.training_options(), stored_schedules(spec)
            )
        workspace.save()
        # Retrain is editable: reopen after recording _retrain_source_job so
        # legacy per-knob Avoid thresholds migrate into Rules. Its source job
        # remains frozen and the original recordings are never modified.
        return Workspace(workspace.directory)

    def capture_round(self, identifier):
        """Editable active-learning branch; never record over frozen hardlinks."""
        entry = self.get(identifier)
        spec = read_json(Path(entry["job"]) / "spec.json")
        original = Workspace(Path(spec["project"]))
        target = (
            Path(entry["project"])
            / "active-learning"
            / f"{entry['id'][:8]}-round-{spec['round'] + 2}"
        )
        if (target / "capture_project.json").exists():
            return Workspace(target)
        target.mkdir(parents=True, exist_ok=True)
        for relative in {
            original.project.train_input,
            original.project.validation_input,
            *(e.y_path for e in original.project.entries),
        }:
            source = original.directory / relative
            if source.is_file():
                destination = target / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, destination)
        save_project(original.project, target)
        atomic_write_json(target / "paranam.json", original.preferences)
        (target / "training").mkdir()
        atomic_write_json(
            target / "training" / "current.json", {"directory": entry["job"]}
        )
        return Workspace(target)

    def register_legacy(self, workspace):
        """List existing jobs without changing their checkpoints or recordings."""
        known = {e["job"] for e in self.entries()} | set(
            read_json(self.path, {}).get("removed", [])
        )
        root = workspace.directory / "training"
        specfiles = [
            *root.glob("*/spec.json"),
            *root.glob("queue-data/instances/*/spec.json"),
        ]
        for specfile in sorted(specfiles):
            job = specfile.parent.resolve()
            if (job.name.startswith(".queue-delete-") or str(job) in known
                    or (job / "queue-removed.json").exists()):
                continue
            progress = training.job_progress(job)
            state = progress.get("status", "interrupted")
            if state not in FINISHED:
                state = "interrupted"
            spec = read_json(specfile, {}, tolerate_corrupt=True)
            manifest = read_json(job / "instance.json", {})
            if not spec:
                state = "failed"
            entry = dict(
                id=uuid.uuid4().hex,
                job=str(job),
                project=str(workspace.directory),
                name=manifest.get(
                    "name", workspace.project.name or workspace.directory.name
                ),
                kind=manifest.get("kind", workspace.project.capture_type),
                created_at=manifest.get("created_at", specfile.stat().st_mtime),
                state=state,
                legacy=not spec.get("queue_snapshot"),
                device=_canonical_entry_device(
                    manifest.get("device") or spec.get("preferences", {}).get("device", "auto")),
            )
            if entry["device"] == "kaggle":
                entry["kaggle_username"] = manifest.get("kaggle_username", "")
            self._edit(
                lambda entries, entry=entry: (
                    entries.append(entry)
                    if not any(e["job"] == entry["job"] for e in entries)
                    else None
                )
            )
        _prune_audio_cache(self.snapshot_root(workspace).resolve())

    def get(self, identifier):
        return next((e for e in self.entries() if e["id"] == identifier), None)

    def update(self, identifier, **values):
        def edit(entries):
            entry = next(e for e in entries if e["id"] == identifier)
            if "state" in values:
                if values["state"] == "completed" and not entry.get("completed_at"):
                    progress = training.job_progress(entry["job"])
                    entry["completed_at"] = progress.get("completed_at") or time.time()
                elif values["state"] != "completed":
                    entry.pop("completed_at", None)
            entry.update(values)
            return dict(entry)

        return self._edit(edit)

    def rename(self, identifier, name):
        """Rename the frozen model's Name metadata, not a queue-only label.

        Training weights, checkpoints, input audio, the source project and
        existing export file paths are never renamed or altered.
        """
        from .model_names import set_model_metadata_name
        from .recovery import require_resolved

        if not isinstance(name, str):
            raise ValueError("The model name must be text.")
        name = name.strip()
        if not name:
            raise ValueError("The model name cannot be empty.")
        if len(name) > 200 or any(ord(char) < 32 or ord(char) == 127 for char in name):
            raise ValueError("The model name must be one line of at most 200 characters.")

        with self.lock:
            data = read_json(self.path, {"version": 1, "entries": []})
            require_resolved(self.path)
            entry = next(
                (e for e in data["entries"] if e["id"] == identifier), None
            )
            if entry is None:
                raise ValueError("The selected training job no longer exists.")
            job = Path(entry["job"])
            spec_path = job / "spec.json"
            require_resolved(spec_path)
            spec = read_json(spec_path, {})
            if not spec:
                raise ValueError("The training specifications are unavailable.")
            captures = spec.get("static_captures") or []
            if captures:
                # A static queue row represents a batch; its Name column shows
                # the first capture, which has its own independently named model.
                captures[0]["name"] = name
                captures[0].setdefault("metadata", {})["name"] = name
            else:
                spec.setdefault("model", {}).setdefault("metadata", {})["name"] = name
            atomic_write_json(spec_path, spec)

            # An active worker will pick up the new name during final export.
            # Avoid writing files concurrently with that worker.
            if entry["state"] not in ACTIVE:
                progress = read_json(job / "progress.json", {})
                filenames = set()
                if captures:
                    exports = progress.get("exports") or []
                    if exports:
                        filenames.add(str(exports[0]))
                    filenames.add(str(job / "member-0" / "model.nam"))
                else:
                    filenames.update(
                        str(p) for pattern in ("model_parametric.pnam", "model.nam")
                        for p in job.glob(f"member-*/{pattern}")
                    )
                    if progress.get("export"):
                        filenames.add(str(progress["export"]))
                for filename in sorted(filenames):
                    path = Path(filename)
                    if not path.is_file():
                        continue
                    model = read_json(path, {})
                    if not isinstance(model, dict) or not model:
                        raise ValueError(f"Cannot update model metadata in {path}")
                    set_model_metadata_name(model, name)
                    atomic_write_json(path, model)

            entry.pop("display_name", None)
            atomic_write_json(self.path, data)
            return dict(entry)

    def move(self, identifier, offset):
        def edit(entries):
            a = next(
                (i for i, entry in enumerate(entries) if entry["id"] == identifier),
                None,
            )
            if a is None or not 0 <= a + offset < len(entries):
                return
            b = a + offset
            entries[a], entries[b] = entries[b], entries[a]

        self._edit(edit)

    def move_many(self, identifiers, offset):
        """Move a contiguous selection by one row without changing its order."""
        identifiers = set(identifiers)
        if not identifiers or offset not in (-1, 1):
            return False

        def edit(entries):
            rows = [i for i, entry in enumerate(entries) if entry["id"] in identifiers]
            if len(rows) != len(identifiers) or rows[-1] - rows[0] + 1 != len(rows):
                return False
            first, last = rows[0], rows[-1]
            if offset == -1 and first > 0:
                entries[first - 1:last + 1] = entries[first:last + 1] + entries[first - 1:first]
            elif offset == 1 and last + 1 < len(entries):
                entries[first:last + 2] = entries[last + 1:last + 2] + entries[first:last + 1]
            else:
                return False
            return True

        return self._edit(edit)

    def prioritize(self, identifier):
        """Resume a paused queue's current instance before its waiting successors."""

        def edit(entries):
            entry = next(
                (
                    e
                    for e in entries
                    if e["id"] == identifier and e["state"] == "queued"
                ),
                None,
            )
            if entry is None:
                return
            entries.remove(entry)
            position = next(
                (i for i, e in enumerate(entries) if e["state"] == "queued"),
                len(entries),
            )
            entries.insert(position, entry)

        self._edit(edit)

    def remove(self, identifier, *, delete_training_data=False):
        from .recovery import require_resolved

        with self.lock:
            data = read_json(self.path, {"version": 1, "entries": []})
            require_resolved(self.path)
            entries = data["entries"]
            entry = next((e for e in entries if e["id"] == identifier), None)
            if entry is None:
                raise ValueError("The selected training job no longer exists.")
            if entry["state"] in ACTIVE:
                raise ValueError("Stop or pause this training before removing it.")
            project = Path(entry["project"]).resolve()
            if delete_training_data:
                project, job, snapshot = _managed_job(entry)
                if any(e is not entry and Path(e["job"]).resolve() == job for e in entries):
                    raise ValueError("Another queue entry still uses this training job.")
                if job.is_dir():
                    self._discard_job_data(job, snapshot, data, entry)
                else:
                    entries.remove(entry)
                    atomic_write_json(self.path, data)
                _prune_audio_cache(project / "training" / "queue-data")
                return
            if Path(entry["job"]).is_dir():
                try:
                    atomic_write_json(
                        Path(entry["job"]) / "queue-removed.json",
                        {"removed_at": time.time()},
                    )
                except OSError:
                    pass  # The durable index also remembers removals on offline drives.
            entries.remove(entry)  # Keep models, captures and checkpoints on disk.
            data.setdefault("removed", []).append(entry["job"])
            atomic_write_json(self.path, data)
            _prune_audio_cache(project / "training" / "queue-data")

    def _discard_job_data(self, job, snapshot, data, entry):
        spec = read_json(job / "spec.json")
        if not isinstance(spec, dict) or not spec:
            raise ValueError("The training specifications are unavailable.")
        expected_project = job / "project" if snapshot else job.parent.parent
        if Path(spec.get("project", "")).resolve() != expected_project:
            raise ValueError("The training job belongs to a different project.")
        retained = _retained_exports(job, spec)
        guard = expected_project / "training" / "worker.lock"
        if guard.parent.is_dir():
            try:
                with FileLock(str(guard), timeout=0):
                    pass
            except Timeout as error:
                raise ValueError("Wait for the training worker to stop before deleting data.") from error

        with _discard_instance_files(job, retained):
            data["entries"].remove(entry)
            data.setdefault("removed", []).append(entry["job"])
            atomic_write_json(self.path, data)

    def set_total_epochs(self, identifier, epochs):
        """Change a dormant instance's epoch target without touching checkpoints.

        A completed run may be extended. Previously completed members must then
        train their additional epochs too, with their own saved optimizer state.
        """
        entry = self.get(identifier)
        if not entry:
            raise ValueError("Select a training instance.")
        if type(epochs) is not int or not 1 <= epochs <= 1000000:
            raise ValueError("Total epochs must be between 1 and 1000000.")
        if entry["state"] in ACTIVE:
            # The worker owns worker.lock throughout training; this live edit
            # must NOT wait for that lock. A dedicated atomic target file lets
            # the running Lightning callback adopt the new limit at a batch
            # boundary, without touching optimizer state or checkpoint files.
            from .recovery import require_resolved

            with self.lock:
                data = read_json(self.path, {"version": 1, "entries": []})
                require_resolved(self.path)
                active = next(
                    (item for item in data["entries"] if item["id"] == identifier),
                    None,
                )
                if active is None:
                    raise ValueError("The selected training job no longer exists.")
                if active["state"] not in ACTIVE:
                    # Status changed while the menu was open; use the dormant
                    # path rather than writing a request to a stopped worker.
                    entry = active
                else:
                    job = Path(active["job"])
                    require_resolved(job / "spec.json")
                    require_resolved(job / "progress.json")
                    spec = read_json(job / "spec.json", {})
                    progress = training.job_progress(job)
                    if not spec or not Path(spec.get("project", "")).is_dir():
                        raise ValueError("The training snapshot is unavailable.")
                    completed = max(
                        [int(progress.get("completed_epoch") or 0),
                         int(progress.get("epoch") or 0)]
                        + [
                            int(read_json(job / f"resume-{member}.json", {}).get(
                                "completed_epoch"
                            ) or 0)
                            for member in range(int(spec["members"]))
                        ]
                    )
                    if epochs < completed:
                        raise ValueError(
                            f"Total epochs cannot be lower than the {completed} "
                            "already reached or started."
                        )
                    if epochs == int(spec["preferences"]["epochs"]):
                        return
                    workspace = Workspace(Path(spec["project"]))
                    workspace.preferences["epochs"] = epochs
                    workspace.preferences[
                        "static_epochs" if active["kind"] == "static"
                        else "parametric_epochs"
                    ] = epochs
                    workspace.save()
                    spec["preferences"]["epochs"] = epochs
                    spec["learning"]["trainer"]["max_epochs"] = epochs
                    spec["fingerprint"] = training.job_fingerprint(workspace, spec)
                    atomic_write_json(job / "spec.json", spec)
                    # Do not update progress.json here: the worker writes it
                    # frequently. It will acknowledge the target and refresh
                    # the visible epochs counter at the next batch boundary.
                    atomic_write_json(job / "epoch-target.json", {"epochs": epochs})
                    return
        job = Path(entry["job"])
        spec = read_json(job / "spec.json")
        if not spec or not Path(spec.get("project", "")).is_dir():
            raise ValueError("The training snapshot is unavailable.")
        progress = training.job_progress(job)
        completed = int(progress.get("completed_epoch") or 0)
        for member in range(int(spec["members"])):
            checkpoint = read_json(job / f"resume-{member}.json", {})
            completed = max(completed, int(checkpoint.get("completed_epoch") or 0))
        if entry["state"] == "completed":
            # An increased epoch target is not an executed epoch.
            completed = max(completed, int(progress.get("epoch") or 0))
        if epochs < completed:
            raise ValueError(
                f"Total epochs cannot be lower than the {completed} already completed."
            )
        previous = int(spec["preferences"]["epochs"])
        if epochs == previous:
            return
        from filelock import FileLock, Timeout
        from .recovery import require_resolved
        try:
            with FileLock(
                str(Path(spec["project"]) / "training" / "worker.lock"),
                timeout=0,
            ):
                require_resolved(job / "spec.json")
                require_resolved(job / "progress.json")
                workspace = Workspace(Path(spec["project"]))
                workspace.preferences["epochs"] = epochs
                workspace.preferences[
                    "static_epochs" if entry["kind"] == "static" else "parametric_epochs"
                ] = epochs
                workspace.save()
                spec["preferences"]["epochs"] = epochs
                spec["learning"]["trainer"]["max_epochs"] = epochs
                spec["fingerprint"] = training.job_fingerprint(workspace, spec)
                atomic_write_json(job / "spec.json", spec)
                # Replace any live-worker override as well. Otherwise an
                # earlier target could take precedence after pause/resume.
                atomic_write_json(job / "epoch-target.json", {"epochs": epochs})
                progress["epochs"] = epochs
                if epochs > previous:
                    # Every member needs the extra epochs, including members
                    # already marked complete in multi-model jobs.
                    progress["completed_members"] = []
                    progress.pop("member_results", None)
                    progress.pop("completed_at", None)
                    progress["member"] = 0
                    # The next run starts from member 0 and its checkpoint.
                    # Display its actual completed epoch instead of 0 / total.
                    first = read_json(job / "resume-0.json", {})
                    first_epoch = first.get("completed_epoch")
                    if first_epoch is None:
                        first_epoch = (
                            max(int(progress.get("completed_epoch") or 0),
                                int(progress.get("epoch") or 0))
                            if int(spec["members"]) == 1 else 0
                        )
                    progress["epoch"] = int(first_epoch)
                    progress["completed_epoch"] = int(first_epoch)
                    if entry["kind"] == "static":
                        progress["exports"] = []
                progress["message"] = f"Total epochs changed to {epochs}"
                atomic_write_json(job / "progress.json", progress)
        except Timeout as error:
            raise ValueError("Wait for the training worker to stop.") from error

    def switch_device(self, identifier, device, *, resume=False, colab_accelerator=None,
                      kaggle_username=None):
        """Change only the device of a stopped/queued frozen training instance."""
        from .device_transfer import change_device
        return change_device(self, identifier, device, resume=resume,
                             colab_accelerator=colab_accelerator, kaggle_username=kaggle_username)

    def prepare_resume(self, identifier, batch_size=None, device=None):
        entry = self.get(identifier)
        if not entry or entry["state"] not in FINISHED - {"needs_captures"}:
            raise ValueError(
                "Select a paused, stopped, interrupted or extendable completed instance."
            )
        job = Path(entry["job"])
        spec_pending = read_json(job / "spec.json", {})
        if spec_pending.get("restore_colab_checkpoint"):
            if entry["state"] == "completed" and int(spec_pending["preferences"]["epochs"]) <= int(training.job_progress(job).get("completed_epoch") or 0):
                raise ValueError("Increase total epochs before resuming a completed run.")
            # The cloud checkpoint is imported by the isolated training worker.
            # Do not accidentally resume an older local copy of this instance.
            atomic_write_json(job / "command.json", {})
            progress = training.job_progress(job)
            progress.update(status="queued", message="Waiting to restore the saved Colab checkpoint")
            atomic_write_json(job / "progress.json", progress)
            return self.update(identifier, state="queued", pid=None, pid_started=None, error=None)
        if entry.get("device") in ("kaggle", "colab", "colab_auto"):
            if entry["state"] == "completed":
                remote_state = read_json(job / "remote.json", {})
                interactive = entry.get("device") == "kaggle" and remote_state.get("interactive") and remote_state.get("completed_checkpoint_downloaded")
                if not spec_pending.get("transfer_local_state") and not interactive:
                    raise ValueError("Switch to a different device with a portable checkpoint, or use Retrain.")
                if int(spec_pending["preferences"]["epochs"]) <= int(training.job_progress(job).get("completed_epoch") or 0):
                    raise ValueError("Increase total epochs before resuming a completed run.")
            from .recovery import require_resolved

            for path in (job / "spec.json", job / "progress.json"):
                require_resolved(path)
            atomic_write_json(job / "command.json", {})
            progress = training.job_progress(job)
            progress.update(status="queued", message="Waiting to reconnect to remote training")
            atomic_write_json(job / "progress.json", progress)
            self.update(identifier, state="queued", pid=None, pid_started=None, error=None)
            return self.get(identifier)
        spec = read_json(job / "spec.json")
        if not spec or not Path(spec.get("project", "")).is_dir():
            raise ValueError(
                "This instance's files are unavailable. Reconnect its project drive before resuming."
            )
        if entry["state"] == "completed":
            completed = max(
                [int(read_json(job / f"resume-{m}.json", {}).get("completed_epoch") or 0)
                 for m in range(int(spec["members"]))]
                + [int(training.job_progress(job).get("completed_epoch") or 0)]
            )
            if spec["preferences"]["epochs"] <= completed:
                raise ValueError("Increase total epochs before resuming a completed run.")
        workspace = Workspace(Path(spec["project"]))
        from .evaluation import PROTOCOL

        if spec.get("evaluation_protocol") != PROTOCOL:
            raise ValueError(
                "Retrain this instance to reserve the initial and final validation audio. "
                "Existing captures can be reused."
            )
        if not spec.get("queue_snapshot"):
            if not training.job_can_resume(workspace, job):
                raise ValueError(
                    "This legacy training no longer matches its original project. Its files have been kept."
                )
            workspace = snapshot_workspace(workspace, self.snapshot_root(workspace))
            spec.update(
                project=str(workspace.directory),
                fingerprint=training.job_fingerprint(workspace, spec),
                original_project=entry["project"],
                queue_snapshot=True,
            )
            atomic_write_json(job / "spec.json", spec)
        # Every local device (GPU/CPU, and every legacy alias of them) now
        # resumes on the cpugrad backend.  NATIVE_TRAINING_DEVICES used to
        # mean only fast_cpu/vulkan, so this branch must not short-circuit
        # past the batch/device overrides or the legacy-job conversion:
        # a pre-cpugrad job has no fast-cpu-template.json and may hold a
        # PyTorch checkpoint, and the worker refuses both.
        if batch_size is not None and not 1 <= batch_size <= 128:
            raise ValueError("Batch size must be between 1 and 128")
        if device is not None and device not in ("auto", "gpu", "cpu"):
            raise ValueError("Choose Auto, GPU or CPU for this instance")
        from .device_transfer import _canonical_target

        target_device = device or _canonical_target(
            spec["preferences"].get("device", "gpu"))
        if target_device not in ("auto", "gpu", "cpu"):
            raise ValueError("Choose Auto, GPU or CPU for this instance")
        from . import bolt_training

        on_bolt = bolt_training.has_state(job)
        from .recovery import ensure_resume_checkpoint

        ensure_resume_checkpoint(job)
        saved_progress = training.job_progress(job)
        checkpoint = (bolt_training.checkpoint_path(job, saved_progress.get("member", 0)) if on_bolt
                      else job / f"resume-{saved_progress.get('member', 0)}.ckpt")
        if not checkpoint.exists() and (
                saved_progress.get("completed_epoch",
                                   saved_progress.get("epoch", 0)) > 0):
            raise ValueError(
                "No resumable checkpoint is available. The instance and recordings have been kept; restore a checkpoint backup or use Retrain explicitly."
            )
        # A saved checkpoint only resumes against the captures/settings it
        # was trained on.  Validate before mutating the snapshot, blessing
        # a new fingerprint, or converting the checkpoint: a rejected
        # Resume must leave spec, project and checkpoint bytes untouched.
        if checkpoint.exists() and not training.job_can_resume(workspace, job):
            raise ValueError(
                "The saved checkpoint does not match this project's current captures/settings."
            )
        batch_key = ("static_batch_size"
                     if workspace.project.capture_type == "static"
                     else "batch_size")
        workspace.preferences[batch_key] = (
            batch_size if batch_size is not None
            else spec["preferences"].get("batch_size",
                                         workspace.training_batch_size()))
        workspace.preferences["device"] = target_device
        # The job belongs to its own snapshot, never the currently open UI project.
        (workspace.directory / "training").mkdir(exist_ok=True)
        atomic_write_json(
            workspace.directory / "training" / "current.json", {"directory": str(job)}
        )
        # Convert a legacy job in place, exactly as a device switch does:
        # freeze the cpugrad template and rewrite a PyTorch checkpoint in
        # native format.  Building the template needs no native library;
        # the worker reports a missing engine itself, so queueing must not
        # fail here.  A job that already has a template is a cpugrad job:
        # its checkpoint is native (conversion would be a no-op) or, if a
        # legacy archive was restored into it, the worker converts it
        # after import -- either way queueing must not rewrite it here.
        if not (job / "fast-cpu-template.json").is_file():
            from .fast_cpu_prepare import prepare_switch_template
            from .native_transfer import convert_job

            prepare_switch_template(job, spec, workspace,
                                    require_local_engine=False)
            convert_job(job, spec, native=True)
        spec["learning"]["train_dataloader"]["batch_size"] = (
            workspace.training_batch_size())
        spec["learning"]["val_dataloader"]["batch_size"] = 1
        spec["learning"]["trainer"]["accelerator"] = target_device
        # cuDNN benchmark is retired: cpugrad jobs freeze it off.
        spec["learning"]["trainer"]["benchmark"] = False
        spec["preferences"]["batch_size"] = workspace.training_batch_size()
        spec["preferences"]["device"] = target_device
        spec["preferences"]["cloud_training_engine"] = "vulkan"
        spec["fingerprint"] = training.job_fingerprint(workspace, spec)
        atomic_write_json(job / "spec.json", spec)
        atomic_write_json(job / "command.json", {})
        # A rejected Resume must not persist edits to the frozen capture plan.
        workspace.save()
        self.update(identifier, state="queued", pid=None, pid_started=None, error=None,
                    device=target_device, automatic_gpu_unavailable=False,
                    automatic_vulkan_unavailable=False)
        progress = training.job_progress(job)
        progress.pop("completed_at", None)
        progress.update(
            status="queued", message="Queued to resume from the last complete epoch"
        )
        atomic_write_json(job / "progress.json", progress)
        return self.get(identifier)


def process_alive(entry):
    if not entry.get("pid"):
        return False
    import psutil

    try:
        process = psutil.Process(entry["pid"])
        return (
            process.is_running()
            and process.status() != psutil.STATUS_ZOMBIE
            and abs(process.create_time() - entry.get("pid_started", 0)) < 0.1
        )
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return False

