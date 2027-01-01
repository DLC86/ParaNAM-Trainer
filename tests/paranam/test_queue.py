import time
from pathlib import Path

import numpy as np
import pytest

from nam.capture.project import atomic_write_json
from nam.data import np_to_wav
from paranam.training_queue import TrainingQueue
from paranam.workspace import Workspace, read_json
from paranam import training


def small_ready(workspace, kind="parametric", *, samples=7000):
    workspace.preferences.update(
        capture_type=kind, epochs=2, batch_size=1, static_batch_size=1, device="cpu"
    )
    workspace.preferences["advanced_parametric"] = dict(ny=32, fit_mrstft=False)
    workspace.preferences["advanced_static"] = dict(ny=32, fit_mrstft=False)
    workspace.generate_plan()
    x = (0.05 * np.sin(np.arange(samples) * 0.03)).astype(np.float32)
    for path in (workspace.project.train_input,):
        np_to_wav(x, workspace.directory / path, rate=48000)
    for entry in workspace.project.entries:
        target = workspace.directory / entry.y_path
        target.parent.mkdir(parents=True, exist_ok=True)
        np_to_wav(np.tanh(2 * x), target, rate=48000)
        entry.status, entry.delay = "captured", 0
    workspace.project.train_window.ny = workspace.project.validation_window.ny = 32
    workspace.save()
    return workspace


def enable_snr(workspace):
    workspace.preferences["advanced_parametric"]["rms_loss_normalization"] = True
    workspace.preferences["advanced_parametric"]["snr_weighted_loss_normalization"] = True
    raw_dir = workspace.directory / "captures_raw"
    raw_dir.mkdir()
    playback = np.zeros(64)
    playback[16] = 0.5
    np_to_wav(playback, raw_dir / "playback.wav", rate=48000)
    records = []
    for index, entry in enumerate(
        entry for entry in workspace.project.entries if entry.split == "train"
    ):
        noise = 0.03125 * (index + 1)
        raw_name = f"raw-{index}.wav"
        np_to_wav(np.full(64, noise), raw_dir / raw_name, rate=48000)
        records.append(
            {
                "y_path": entry.y_path,
                "main_playback": "playback.wav",
                "raw": raw_name,
                "preamble_samples": 24,
            }
        )
    atomic_write_json(raw_dir / "manifest.json", {"captures": records})
    workspace.save()
    return raw_dir


def test_snr_only_queue_freezes_raw_noise_without_rms(workspace, tmp_path):
    small_ready(workspace)
    enable_snr(workspace)
    workspace.preferences["advanced_parametric"]["rms_loss_normalization"] = False
    workspace.save()
    queue = TrainingQueue(tmp_path / "queue")
    entry = queue.add(workspace)
    spec = read_json(Path(entry["job"]) / "spec.json")
    assert spec["learning"]["rms_loss_normalization"] is False
    assert spec["learning"]["snr_weighted_loss_normalization"] is True
    powers = spec["learning"]["snr_noise_powers"]
    assert len(powers) == len(spec["data"]["train"])
    assert all(power >= 0.0 for power in powers.values())


def test_failed_queue_job_reuses_resume_as_retry(window, workspace, monkeypatch):
    small_ready(workspace)
    window._attach(workspace)
    controller = window.queue_controller
    entry = controller.store.add(workspace)
    window.selected_job_id = entry["id"]
    controller.store.update(entry["id"], state="failed", error="Temporary error")
    window.refresh_training()
    assert window.resume_button.text() == "Retry"
    assert window.resume_button.isEnabled()
    starts = []
    monkeypatch.setattr(controller, "start", lambda: starts.append(True))
    window.resume_button.click()
    assert starts == [True]
    assert controller.store.get(entry["id"])["state"] == "queued"
    assert window.resume_button.text() == "Resume"


@pytest.mark.parametrize("kind", ["static", "parametric"])
def test_instances_freeze_audio_metadata_and_recipe_independently(
    workspace, tmp_path, kind
):
    small_ready(workspace, kind)
    workspace.project.user_metadata = {"modeled_by": "Original", "custom": {"value": 1}}
    workspace.save()
    queue = TrainingQueue(tmp_path / "queue")
    first = queue.add(workspace)
    spec = read_json(Path(first["job"]) / "spec.json")
    frozen = Workspace(Path(spec["project"]))
    recorded = frozen.directory / frozen.project.entries[0].y_path
    old_audio = recorded.read_bytes()
    source = workspace.directory / workspace.project.entries[0].y_path
    source.write_bytes(b"a later re-recording")
    workspace.preferences["epochs"] = 99
    workspace.project.user_metadata["custom"]["value"] = 2
    workspace.save()
    assert recorded.read_bytes() == old_audio
    assert frozen.preferences["epochs"] == 2
    assert frozen.project.user_metadata["custom"]["value"] == 1
    second = queue.add(workspace)
    second_spec = read_json(Path(second["job"]) / "spec.json")
    assert second["job"] != first["job"]
    assert second_spec["models_directory"] != spec["models_directory"]
    assert spec["model"]["net"]["name"] == (
        "PackedWaveNet" if kind == "static" else "HyperA2"
    )
    assert TrainingQueue(queue.directory).entries() == queue.entries()


def test_reorder_remove_and_resume_belong_to_instances(workspace, tmp_path):
    small_ready(workspace)
    queue = TrainingQueue(tmp_path / "queue")
    entries = [queue.add(workspace) for _ in range(3)]
    cached = list((queue.snapshot_root(workspace) / "audio").glob("*.wav"))
    assert len(cached) <= 3  # Inputs and duplicate capture content are deduplicated.
    queue.move(entries[2]["id"], -1)
    assert [e["id"] for e in queue.entries()] == [
        entries[0]["id"],
        entries[2]["id"],
        entries[1]["id"],
    ]
    queue.update(entries[0]["id"], state="paused")
    workspace.preferences["epochs"] = 777
    workspace.draft_controls = []
    workspace.save()
    queue.prepare_resume(entries[0]["id"])
    spec = read_json(Path(entries[0]["job"]) / "spec.json")
    assert spec["preferences"]["epochs"] == 2
    assert queue.get(entries[0]["id"])["state"] == "queued"
    queue.update(entries[1]["id"], state="running")
    with pytest.raises(ValueError, match="Stop or pause"):
        queue.remove(entries[1]["id"])
    queue.remove(entries[2]["id"])
    assert Path(entries[2]["job"]).is_dir()
    assert len(queue.entries()) == 2
    queue.register_legacy(workspace)
    assert not any(e["job"] == entries[2]["job"] for e in queue.entries())


@pytest.mark.parametrize("kind", ["static", "parametric"])
def test_retrain_restores_original_job_plan_into_independent_editable_copy(
    window, workspace, tmp_path, kind
):
    small_ready(workspace, kind)
    workspace.project.user_metadata = {"modeled_by": "Original job"}
    workspace.save()
    window._attach(workspace)
    queue = window.queue_controller.store
    entry = queue.add(workspace)
    queue.update(entry["id"], state="completed")
    job = Path(entry["job"])
    spec_before = (job / "spec.json").read_bytes()
    frozen = Workspace(Path(read_json(job / "spec.json")["project"]))
    old_audio = frozen.directory / frozen.project.entries[0].y_path
    audio_before = old_audio.read_bytes()
    workspace.preferences["epochs"] = 999
    workspace.project.user_metadata = {"modeled_by": "Later project edits"}
    workspace.save()
    window.selected_job_id = entry["id"]
    window.navigate(4)
    window.refresh_training()
    assert window.retrain_button.isEnabled()
    window.retrain_button.click()
    editable = window.workspace
    assert window.pages.currentIndex() == 3
    assert window.epochs.value() == 2
    assert editable.project.user_metadata == {"modeled_by": "Original job"}
    assert editable.training_ready() and not editable.plan_changed()
    assert editable.directory != workspace.directory
    assert editable.directory != frozen.directory
    assert editable.directory.exists()
    assert [(e.split, e.params) for e in editable.project.entries] == [
        (e.split, e.params) for e in frozen.project.entries
    ]
    assert editable.preferences["_retrain_source_job"] == str(job.resolve())
    assert training.current_job(editable.directory) is None
    assert len(queue.entries()) == 1
    window.epochs.setValue(5)
    assert not list(editable.directory.rglob("*.wav"))
    assert Path(editable.project.entries[0].y_path) == old_audio.resolve()
    assert old_audio.read_bytes() == audio_before
    new = queue.add(editable)
    new_spec = read_json(Path(new["job"]) / "spec.json")
    new_snapshot = Workspace(Path(new_spec["project"]))
    assert (new_snapshot.directory / new_snapshot.project.entries[0].y_path).is_file()
    assert new_spec["preferences"]["epochs"] == 5
    assert new_spec["round"] == 0
    assert (
        new_spec["models_directory"] != read_json(job / "spec.json")["models_directory"]
    )
    assert (job / "spec.json").read_bytes() == spec_before
    assert workspace.project.user_metadata == {"modeled_by": "Later project edits"}
    assert queue.get(entry["id"])["state"] == "completed"
    another = queue.retrain(new["id"])
    assert another.directory != editable.directory
    assert queue.get(new["id"])["state"] == "queued"


@pytest.mark.parametrize("state", ["queued", "running"])
def test_retrain_queued_or_running_job_keeps_original_instance(window, workspace, state, monkeypatch):
    small_ready(workspace)
    queue = window.queue_controller.store
    entry = queue.add(workspace)
    queue.update(entry["id"], state=state)
    original_spec = (Path(entry["job"]) / "spec.json").read_bytes()
    window._attach(workspace)
    window.selected_job_id = entry["id"]
    window.navigate(4)
    window.refresh_training()
    assert window.retrain_button.isEnabled()
    window.retrain_button.click()
    assert window.pages.currentIndex() == 3
    assert window.workspace.directory != workspace.directory
    assert window.workspace.training_ready()
    assert queue.get(entry["id"])["state"] == state
    assert (Path(entry["job"]) / "spec.json").read_bytes() == original_spec


def test_retrain_uses_original_captures_after_source_plan_changes(
    workspace, tmp_path
):
    small_ready(workspace)
    queue = TrainingQueue(tmp_path / "queue")
    entry = queue.add(workspace)
    queue.update(entry["id"], state="completed")
    frozen = Workspace(Path(read_json(Path(entry["job"]) / "spec.json")["project"]))
    original_plan = [(e.split, dict(e.params)) for e in frozen.project.entries]

    # Regenerate the SOURCE project with fewer and different captures.
    workspace.preferences.update(n_train=2, n_validation=0, seed=437)
    workspace.generate_plan()
    assert [(e.split, e.params) for e in workspace.project.entries] != original_plan

    editable = queue.retrain(entry["id"])
    assert editable.directory != workspace.directory
    assert [(e.split, e.params) for e in editable.project.entries] == original_plan
    assert editable.training_ready()
    assert not editable.plan_changed()
    assert workspace.project.n_train_lhs == 2
    assert [(e.split, dict(e.params)) for e in frozen.project.entries] == original_plan


def test_delete_training_data_preserves_models_and_prunes_only_unused_audio(workspace, tmp_path):
    small_ready(workspace)
    queue = TrainingQueue(tmp_path / "queue")
    first = queue.add(workspace)
    second = queue.add(workspace)
    job = Path(first["job"])
    spec = read_json(job / "spec.json")
    model = Path(spec["models_directory"]) / "export.pnam"
    model.parent.mkdir(parents=True)
    model.write_bytes(b"external model")
    nested_export = job / "final" / "legacy.nam"
    nested_export.parent.mkdir()
    nested_export.write_bytes(b"embedded export")
    atomic_write_json(job / "progress.json", {"exports": [str(nested_export)]})
    (job / "resume-0.ckpt").write_bytes(b"checkpoint")
    cache = queue.snapshot_root(workspace) / "audio"
    original = workspace.directory / workspace.project.entries[0].y_path
    payload = original.read_bytes()
    queue.remove(first["id"], delete_training_data=True)
    assert not (job / "project").exists()
    assert not (job / "resume-0.ckpt").exists()
    assert nested_export.read_bytes() == b"embedded export"
    assert model.read_bytes() == b"external model"
    assert list(cache.glob("*.wav"))
    queue.remove(second["id"], delete_training_data=True)
    assert not list(cache.glob("*.wav"))
    assert original.read_bytes() == payload


def test_clear_cache_removes_unused_retrain_and_removed_jobs(workspace, tmp_path):
    small_ready(workspace)
    queue = TrainingQueue(tmp_path / "queue")
    keep = queue.add(workspace)
    queue.update(keep["id"], state="completed")
    removed = queue.add(workspace)
    removed_job = Path(removed["job"])
    export = removed_job / "final" / "model.pnam"
    export.parent.mkdir()
    export.write_bytes(b"exported model")
    intermediate = removed_job / "member-0" / "model_parametric.pnam"
    intermediate.parent.mkdir()
    intermediate.write_bytes(b"temporary model")
    (removed_job / "resume-0.ckpt").write_bytes(b"checkpoint")
    queue.remove(removed["id"])
    assert intermediate.is_file()

    retrain = queue.retrain(keep["id"])
    duplicate = retrain.directory / "input_custom.wav"
    duplicate.write_bytes(b"legacy retrain copy")
    referenced = queue.retrain(keep["id"])
    referenced_audio = referenced.directory / "input_custom.wav"
    referenced_audio.write_bytes(b"referenced by a queued job")
    keep_job = Path(keep["job"])
    spec = read_json(keep_job / "spec.json")
    spec["data"]["train"][0]["x_path"] = str(referenced_audio)
    atomic_write_json(keep_job / "spec.json", spec)

    cache = queue.snapshot_root(workspace) / "audio"
    cache_wavs = set(cache.glob("*.wav"))
    unused = cache / ("0" * 64 + ".wav")
    unused.write_bytes(b"unused")
    original = workspace.directory / workspace.project.train_input
    original_bytes = original.read_bytes()
    count = queue.clear_cache(workspace.directory)
    assert count > 2
    assert not retrain.directory.parent.exists()
    assert not (removed_job / "project").exists()
    assert not (removed_job / "resume-0.ckpt").exists()
    assert not intermediate.exists()
    assert export.read_bytes() == b"exported model"
    assert queue.get(keep["id"]) is not None
    assert (keep_job / "project" / "capture_project.json").is_file()
    assert referenced_audio.is_file()
    assert set(cache.glob("*.wav")) == cache_wavs
    assert original.read_bytes() == original_bytes
    assert queue.clear_cache(workspace.directory) == 0


def test_queue_view_and_project_editing_are_independent(
    window, workspace, tmp_path, monkeypatch
):
    small_ready(workspace)
    window._attach(workspace)
    entry = window.queue_controller.store.add(workspace)
    window.selected_job_id = entry["id"]
    window.queue_controller.active_id = entry["id"]
    monkeypatch.setattr("paranam.queue_controller.process_alive", lambda entry: True)
    try:
        window.refresh_training()
        assert window.queue_controller.active_id == entry["id"]
        assert window.training_settings.isEnabled()
        assert window.metadata_card.isEnabled()
        assert window.control_card.isEnabled()
        assert window.train_button.isEnabled()
        window.epochs.setValue(8)
        assert read_json(Path(entry["job"]) / "spec.json")["preferences"]["epochs"] == 2
        assert window.metadata_card.parent() == window.page_contents[3]
        window.navigate(4)
        assert window.queue_table.rowCount() == 1
    finally:
        window.queue_controller.active_id = None


def test_queue_columns_show_model_type_and_full_validation_train_esr(
    window, workspace, tmp_path
):
    from PySide6.QtCore import Qt

    small_ready(workspace)
    entry = window.queue_controller.store.add(workspace)
    window._attach(workspace)
    window.selected_job_id = entry["id"]
    window.navigate(4)
    table = window.queue_table
    assert [
        table.horizontalHeaderItem(column).text()
        for column in range(table.columnCount())
    ] == [
        "Name", "Project", "Type", "Device", "Status", "Epoch",
        "ESR (Validation/Train)", "Created", "Completed",
    ]

    progress_path = Path(entry["job"]) / "progress.json"
    progress = read_json(progress_path)
    progress.update(
        epoch=3,
        epochs=8,
        best_esr=0.123456,
        best_train_esr=0.234567,
        best_validation={"full": 0.123456, "lite": 0.9, "train_full": 0.234567},
    )
    atomic_write_json(progress_path, progress)
    window._queue_json_cache.clear()
    window.refresh_queue()
    assert table.item(0, 2).text() == "Parametric"
    assert table.item(0, 5).text() == "3 / 8"
    assert table.item(0, 6).text() == "0.12346 / 0.23457"

    static_workspace = Workspace.create(tmp_path / "static", "Static project")
    small_ready(static_workspace, kind="static")
    static_entry = window.queue_controller.store.add(static_workspace)
    window._queue_json_cache.clear()
    window.refresh_queue()
    static_row = next(
        row
        for row in range(table.rowCount())
        if table.item(row, 0).data(Qt.ItemDataRole.UserRole) == static_entry["id"]
    )
    assert table.item(static_row, 2).text() == "A2 static"


def test_interrupted_process_is_recoverable_without_opening_its_project(
    workspace, tmp_path, qapp
):
    from paranam.queue_controller import QueueController

    small_ready(workspace)
    queue = TrainingQueue(tmp_path / "queue")
    entry = queue.add(workspace)
    queue.update(entry["id"], state="running", pid=99999999, pid_started=1)
    controller = QueueController(queue.directory)
    assert controller.store.get(entry["id"])["state"] == "interrupted"
    controller.store.prepare_resume(entry["id"])
    assert controller.store.get(entry["id"])["state"] == "queued"


def test_active_learning_capture_branch_never_writes_frozen_audio(workspace, tmp_path):
    small_ready(workspace)
    queue = TrainingQueue(tmp_path / "queue")
    entry = queue.add(workspace)
    job = Path(entry["job"])
    spec = read_json(job / "spec.json")
    frozen = Workspace(Path(spec["project"]))
    audio = frozen.directory / frozen.project.entries[0].y_path
    before = audio.read_bytes()
    editable = queue.capture_round(entry["id"])
    (editable.directory / editable.project.entries[0].y_path).write_bytes(
        b"recaptured for the next round"
    )
    assert audio.read_bytes() == before
    assert editable.directory != frozen.directory
    assert training.current_job(editable.directory) == job


def test_paused_instance_runtime_options_do_not_change_the_project(workspace, tmp_path):
    small_ready(workspace)
    queue = TrainingQueue(tmp_path / "queue")
    entry = queue.add(workspace)
    queue.update(entry["id"], state="paused")
    queue.prepare_resume(entry["id"], batch_size=4, device="cpu")
    spec = read_json(Path(entry["job"]) / "spec.json")
    assert spec["learning"]["train_dataloader"]["batch_size"] == 4
    assert spec["learning"]["val_dataloader"]["batch_size"] == 1
    assert workspace.training_batch_size() == 1


def test_capture_another_project_while_training_queue_runs(
    window, workspace, tmp_path, monkeypatch
):
    small_ready(workspace)
    window._attach(workspace)
    entry = window.queue_controller.store.add(workspace)
    window.queue_controller.store.update(entry["id"], state="running")
    window.queue_controller.active_id = entry["id"]
    monkeypatch.setattr("paranam.queue_controller.process_alive", lambda entry: True)
    other = Workspace.create(tmp_path / "Other rig", "Other rig")
    other.preferences.update(n_train=2, n_validation=1, corners=False)
    other.generate_plan()
    try:
        window.open_project(other.directory)
        window.navigate(2)
        window.rig_ready.setChecked(True)
        assert window.workspace.directory == other.directory
        assert window.record_button.isEnabled()
        assert window.queue_controller.active_id == entry["id"]
        assert read_json(Path(entry["job"]) / "spec.json")["original_project"] == str(
            workspace.directory
        )
    finally:
        window.queue_controller.active_id = None


def test_checkpoint_resume_after_first_epoch_survives_project_edits(
    workspace, tmp_path, qapp
):
    from paranam.queue_controller import QueueController

    small_ready(workspace)
    workspace.preferences["epochs"] = 8
    workspace.save()
    controller = QueueController(tmp_path / "queue")
    entry = controller.store.add(workspace)
    job = Path(entry["job"])
    spec = read_json(job / "spec.json")
    spec["learning"]["trainer"].update(limit_train_batches=8, limit_val_batches=1)
    spec["data"]["common"]["require_input_pre_silence"] = None
    for split in ("train", "train_evaluation"):
        for item in spec["data"][split]:
            item.update(start_seconds=0, stop_seconds=None)
    spec["model"]["net"]["config"]["hypernet"]["hidden_sizes"] = [4]
    frozen = Workspace(Path(spec["project"]))
    for item in spec["data"]["validation"]:
        item.update(
            x_path=frozen.project.train_input, y_path=frozen.project.entries[0].y_path
        )
    atomic_write_json(job / "spec.json", spec)

    def wait_until(predicate, timeout=100):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            qapp.processEvents()
            controller.tick()
            if predicate():
                return
            time.sleep(0.01)
        if controller.process:
            controller.process.kill()
            controller.process.waitForFinished(10000)
        pytest.fail(f"Worker timed out: {training.job_progress(job)}")

    controller.start()
    wait_until(
        lambda: read_json(job / "resume-0.json", {}).get("completed_epoch", 0) >= 1
    )
    assert controller.active_id == entry["id"]
    controller.enabled = False
    controller.pause(entry["id"])
    wait_until(lambda: controller.active_id is None)
    assert training.job_progress(job)["status"] == "paused"
    assert (job / "resume-0.ckpt").is_file()
    workspace.preferences["epochs"] = 91
    workspace.project.user_metadata = {"modeled_by": "A different training"}
    workspace.save()
    controller.store.prepare_resume(entry["id"], batch_size=2, device="cpu")
    controller.start()
    wait_until(lambda: controller.active_id is None)
    progress = training.job_progress(job)
    assert progress["status"] == "completed", progress
    assert read_json(job / "spec.json")["preferences"]["epochs"] == 8
    assert read_json(job / "spec.json")["learning"]["val_dataloader"]["batch_size"] == 1


@pytest.mark.parametrize(
    "kind,snr_mode",
    [("static", None), ("parametric", None), ("parametric", "frozen"), ("parametric", "legacy")],
)
def test_actual_queue_worker_finishes_and_resumes_its_frozen_instance(
    workspace, tmp_path, qapp, kind, snr_mode
):
    from paranam.queue_controller import QueueController

    small_ready(workspace, kind)
    raw_dir = enable_snr(workspace) if snr_mode else None
    workspace.project.user_metadata["name"] = "Named Capture"
    workspace.save()
    controller = QueueController(tmp_path / "queue")
    entry = controller.store.add(workspace)
    job = Path(entry["job"])
    spec = read_json(job / "spec.json")
    if snr_mode:
        powers = spec["learning"]["snr_noise_powers"]
        assert list(powers) == [entry["y_path"] for entry in spec["data"]["train"]]
        assert list(powers.values()) == pytest.approx([
            (0.03125 * (index + 1)) ** 2
            for index in range(len(spec["data"]["train"]))
        ])
        if snr_mode == "legacy":
            del spec["learning"]["snr_noise_powers"]
            del spec["learning"]["rms_loss_normalization"]
        else:
            (raw_dir / "manifest.json").unlink()
    spec["learning"]["trainer"].update(limit_train_batches=1, limit_val_batches=1)
    spec["data"].setdefault("common", {})["require_input_pre_silence"] = None
    for split in ("train", "train_evaluation"):
        for item in spec["data"][split]:
            item.update(start_seconds=0, stop_seconds=None)
    frozen = Workspace(Path(spec["project"]))
    if snr_mode == "legacy":
        del frozen.preferences["advanced_parametric"]["rms_loss_normalization"]
        del spec["preferences"]["advanced_training"]["rms_loss_normalization"]
        frozen.save()
        assert frozen.fingerprint() == spec["fingerprint"]
    for item in spec["data"]["validation"]:
        if kind == "static":
            # The production spec must use the held-out head of the same take.
            assert (item["start_seconds"], item["stop_seconds"]) == (0.0, 9.0)
            assert item["x_path"] == spec["data"]["train"][0]["x_path"]
            assert item["y_path"] == spec["data"]["train"][0]["y_path"]
            # small_ready replaces the actual sweep with 7000 samples. As with
            # train and train_evaluation above, adapt the window to the fixture.
            item.update(start_seconds=0, stop_seconds=None)
        item["x_path"] = frozen.project.train_input
        item["y_path"] = frozen.project.entries[0].y_path
    if kind == "parametric":
        spec["model"]["net"]["config"]["hypernet"]["hidden_sizes"] = [4]
    atomic_write_json(job / "spec.json", spec)
    # A paused-before-start instance is still resumable without a completed epoch.
    controller.store.update(entry["id"], state="paused")
    workspace.project.user_metadata = {"modeled_by": "Changed after enqueue"}
    workspace.preferences["epochs"] = 99
    workspace.save()
    controller.store.prepare_resume(entry["id"])
    controller.start()
    deadline = time.monotonic() + 100
    while controller.active_id and time.monotonic() < deadline:
        qapp.processEvents()
        controller.tick()
        time.sleep(0.02)
    if controller.active_id:
        controller.process.kill()
        controller.process.waitForFinished(10000)
        pytest.fail("Queue worker timed out")
    progress = training.job_progress(job)
    assert progress["status"] == "completed", progress
    assert Path(progress["export"]).is_file()
    assert str(workspace.directory / "models") in progress["export"]
    assert read_json(job / "spec.json")["preferences"]["epochs"] == 2
    if snr_mode:
        assert read_json(job / "spec.json")["learning"]["snr_noise_powers"] == powers
    exported = read_json(Path(progress["export"]))
    assert exported["metadata"].get("modeled_by") != "Changed after enqueue"
    assert Path(progress["export"]).stem == exported["metadata"]["name"]


def test_queue_idle_refresh_keeps_interactive_column_widths(window):
    """Queue polling must not auto-size the entire table on the GUI thread."""
    from PySide6.QtWidgets import QHeaderView

    table = window.queue_table
    header = table.horizontalHeader()
    assert all(
        header.sectionResizeMode(column) == QHeaderView.ResizeMode.Interactive
        for column in range(table.columnCount())
    )
    # The initial visit auto-fits after the rows are populated, exactly once.
    window.navigate(4)
    assert window._queue_columns_autosized
    widths = [table.columnWidth(column) for column in range(table.columnCount())]
    table.resizeColumnsToContents()
    padding = table.fontMetrics().horizontalAdvance("    ")
    assert widths == [
        table.columnWidth(column) + padding for column in range(table.columnCount())
    ]
    assert header.sectionsMovable()
    header.moveSection(header.visualIndex(3), 1)
    assert header.logicalIndex(1) == 3
    table.setColumnWidth(0, 237)
    for _ in range(5):
        window.refresh_training()
    assert table.columnWidth(0) == 237

    # Revisiting Queue cannot undo a manually chosen width.
    window.navigate(0)
    window.navigate(4)
    assert table.columnWidth(0) == 237

    # Refreshing again, including another navigation cycle, never auto-fits.
    table.setColumnWidth(1, 181)
    window.refresh_training()
    window.navigate(0)
    window.navigate(4)
    assert table.columnWidth(1) == 181
    assert header.logicalIndex(1) == 3


def _queue_entries(window, tmp_path, states):
    entries = [dict(
        id=str(index), job=str(tmp_path / f"job-{index}"), project=str(tmp_path),
        name=f"Job {index}", kind="parametric", created_at=0.0, state=state,
    ) for index, state in enumerate(states)]
    window.queue_controller.store._edit(lambda saved: saved.extend(entries))
    return entries


def test_static_batch_folder_selection_and_member_charts(window, tmp_path, monkeypatch, qapp):
    from PySide6.QtCore import Qt, QItemSelectionModel
    from PySide6.QtTest import QTest

    batch, _ = _queue_entries(window, tmp_path, ("queued", "queued"))
    store = window.queue_controller.store
    store.update(batch["id"], kind="static")
    job = Path(batch["job"])
    atomic_write_json(job / "spec.json", {
        "members": 3, "preferences": {"epochs": 4},
        "static_captures": [{"name": f"Capture {i}"} for i in range(3)],
    })
    first_history = [{"epoch": 1, "full": .3}, {"epoch": 4, "full": .1}]
    next_history = [{"epoch": 1, "full": .6}]
    progress = {"member": 0, "members": 3, "epoch": 0, "epochs": 4}
    atomic_write_json(job / "progress.json", progress)
    monkeypatch.setattr(window.queue_controller, "tick", lambda: None)
    window.show()
    window.navigate(4)
    table = window.queue_table
    window.selected_job_id = batch["id"]
    window.refresh_training()

    def click(row, double=False):
        table.scrollToItem(table.item(row, 0))
        action = QTest.mouseDClick if double else QTest.mouseClick
        action(table.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
               table.visualItemRect(table.item(row, 0)).center())
        qapp.processEvents()

    assert table.item(0, 5).text() == table.item(0, 6).text() == ""
    assert table.item(0, 8).text() == "0/3"
    assert window.training_tabs.isHidden()
    click(0)
    assert table.rowCount() == 2
    click(0, double=True)
    assert table.rowCount() == 5
    assert window.training_tabs.isHidden()

    progress.update(member=1, epoch=1, completed_members=[0], esr_history_member=1,
                    esr_history=next_history, best_esr=.6,
                    member_results={"0": {"completed_epoch": 4, "best_esr": .1,
                                          "esr_history": first_history}})
    atomic_write_json(job / "progress.json", progress)
    window.refresh_training()
    assert table.item(0, 8).text() == "1/3"
    click(1)
    assert window.selected_job_id == batch["id"]
    assert window._selected_static_member() == 0
    assert not window.training_tabs.isHidden()
    assert window.esr_chart.charts["full"].history == first_history
    assert window.metrics["esr"].text() == "0.10000"
    click(2)
    assert window.esr_chart.charts["full"].history == next_history
    click(3)
    assert window.esr_chart.charts["full"].history == []
    # An inactive member may have a checkpoint from an earlier training run.
    saved_history = [{"epoch": 1, "full": .9}]
    atomic_write_json(job / "resume-2.json", {"completed_epoch": 1, "esr_history": saved_history})
    window.refresh_training()
    assert window.esr_chart.charts["full"].history == saved_history
    assert window._selected_queue_ids() == (batch["id"],)
    # Actions continue to target the entire batch, not a member.
    assert window.job_down.isEnabled()
    window.job_down.click()
    assert store.entries()[1]["id"] == batch["id"]
    assert window._selected_static_member() == 2
    assert window._selected_queue_ids() == (batch["id"],)
    window.refresh_training()
    assert window._selected_static_member() == 2
    window.job_up.click()
    # Selecting several rows from one batch must still act once.
    table.selectionModel().select(table.model().index(1, 0),
        QItemSelectionModel.SelectionFlag.Select | QItemSelectionModel.SelectionFlag.Rows)
    assert window._selected_queue_ids() == (batch["id"],)
    assert window.training_tabs.isHidden()
    click(0)
    click(0, double=True)
    assert table.rowCount() == 2
    assert window.training_tabs.isHidden()
    finished_at = time.time() - 120
    progress.update(completed_members=[0, 1, 2],
                    member_results={str(i): {"completed_epoch": 4, "completed_at": finished_at - (2 - i) * 60}
                                    for i in range(3)})
    atomic_write_json(job / "progress.json", progress)
    window.refresh_training()
    assert table.item(0, 8).text() == window._queue_date(finished_at)
    store.update(batch["id"], state="completed")
    window.refresh_training()
    assert table.item(0, 8).text() == window._queue_date(store.get(batch["id"])["completed_at"])
    assert table.item(0, 5).text() == table.item(0, 6).text() == ""


def test_queue_multiselection_actions_and_epoch_menu(window, tmp_path, monkeypatch, request, qapp):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    import paranam.queue_ui as ui

    entries = _queue_entries(window, tmp_path, ("queued", "paused", "completed", "running", "failed"))
    for index, entry in enumerate(entries):
        path = Path(entry["job"])
        atomic_write_json(path / "spec.json", {"members": 1, "preferences": {"epochs": 10}})
        atomic_write_json(path / "resume-0.json", {"completed_epoch": (0, 3, 10, 11, 4)[index]})
    controller = window.queue_controller
    controller.active_id = "3"
    request.addfinalizer(lambda: setattr(controller, "active_id", None))
    monkeypatch.setattr(controller, "tick", lambda: None)
    window.show()
    window.navigate(4)
    table = window.queue_table

    def click(row, modifier=Qt.KeyboardModifier.NoModifier):
        table.scrollToItem(table.item(row, 0))
        QTest.mouseClick(table.viewport(), Qt.MouseButton.LeftButton, modifier,
                         table.visualItemRect(table.item(row, 0)).center())

    click(0)
    qapp.processEvents()
    stable_widgets = (
        table, window.queue_start_button, window.pause_button, window.stop_button,
        window.resume_button, window.retrain_button, window.export_best_button,
        window.job_up, window.job_down, window.remove_job_button, window.models_button,
    )
    original_geometry = [widget.geometry() for widget in stable_widgets]
    assert window.export_best_button.isEnabled()
    click(2, Qt.KeyboardModifier.ShiftModifier)
    qapp.processEvents()
    assert [widget.geometry() for widget in stable_widgets] == original_geometry
    assert window._selected_queue_ids() == ("0", "1", "2")
    assert not window.job_up.isEnabled()
    assert window.job_down.isEnabled()
    window.job_down.click()
    qapp.processEvents()
    assert [e["id"] for e in controller.store.entries()] == ["3", "0", "1", "2", "4"]
    assert window._selected_queue_ids() == ("0", "1", "2")
    assert window.job_up.isEnabled() and window.job_down.isEnabled()
    window.job_up.click()
    qapp.processEvents()
    assert [e["id"] for e in controller.store.entries()] == ["0", "1", "2", "3", "4"]
    assert window._selected_queue_ids() == ("0", "1", "2")
    assert [widget.geometry() for widget in stable_widgets] == original_geometry
    assert not window.job_up.isEnabled()
    click(4, Qt.KeyboardModifier.ControlModifier)
    assert window._selected_queue_ids() == ("0", "1", "2", "4")
    assert window.training_status.isHidden() and window.training_tabs.isHidden()
    assert all(card.isHidden() for card in window.queue_metric_cards)
    assert window.train_progress.isHidden() and window.export_status.isHidden()
    assert not any(button.isEnabled() for button in (
        window.stop_button, window.retrain_button, window.export_best_button,
        window.models_button, window.job_up, window.job_down,
    ))
    assert all(button.isEnabled() for button in (
        window.queue_start_button, window.pause_button, window.resume_button, window.remove_job_button,
    ))

    paused, resumed, started, epochs = [], [], [], []
    monkeypatch.setattr(controller, "pause", paused.append)
    monkeypatch.setattr(controller.store, "prepare_resume", resumed.append)
    monkeypatch.setattr(controller, "start", lambda **options: started.append(options))
    monkeypatch.setattr(controller.store, "set_total_epochs", lambda *args: epochs.append(args))
    window.pause_training()
    window.resume_training()
    assert paused == ["0"]
    assert resumed == ["1", "4"]
    assert started == [{"resume_paused": False}]

    class Menu:
        def __init__(self, parent):
            self.actions = []

        def addAction(self, label):
            action = type("Action", (), {"label": label, "setEnabled": lambda *args: None})()
            self.actions.append(action)
            return action

        def exec(self, point):
            assert [action.label for action in self.actions] == ["Change total epochs…"]
            return self.actions[0]

    monkeypatch.setattr(ui, "QMenu", Menu)
    monkeypatch.setattr(ui.QInputDialog, "getInt", lambda *args: (4, True))
    window.show_queue_context_menu(table.visualItemRect(table.item(4, 0)).center())
    assert epochs == [("0", 4), ("1", 4), ("4", 4)]
    assert window._selected_queue_ids() == ("0", "1", "2", "4")


def test_queue_contiguous_block_move_boundaries(tmp_path):
    queue = TrainingQueue(tmp_path / "queue")
    queue._edit(lambda entries: entries.extend(
        dict(id=str(i), job=str(tmp_path / f"job-{i}"),
             project=str(tmp_path), name=f"Job {i}", kind="parametric",
             state="queued", created_at=0.0)
        for i in range(5)
    ))

    def order():
        return [entry["id"] for entry in queue.entries()]

    assert not queue.move_many(("0", "1"), -1)
    assert not queue.move_many(("3", "4"), 1)
    assert not queue.move_many(("1", "3"), 1)
    assert not queue.move_many(("1", "missing"), -1)
    assert order() == ["0", "1", "2", "3", "4"]
    assert queue.move_many(("2", "1"), 1)
    assert order() == ["0", "3", "1", "2", "4"]
    assert queue.move_many(("1", "2"), 1)
    assert order() == ["0", "3", "4", "1", "2"]
    assert not queue.move_many(("1", "2"), 1)
    assert queue.move_many(("1", "2"), -1)
    assert order() == ["0", "3", "1", "2", "4"]


@pytest.mark.parametrize("rows", [(32,), (32, 33)])
def test_queue_removal_keeps_scroll_position(window, tmp_path, monkeypatch, rows, request):
    from PySide6.QtCore import QItemSelectionModel
    from PySide6.QtWidgets import QMessageBox
    import paranam.queue_ui as ui

    _queue_entries(window, tmp_path, ["running", *(["queued"] * 49)])
    controller = window.queue_controller
    controller.active_id = "0"
    request.addfinalizer(lambda: setattr(controller, "active_id", None))
    monkeypatch.setattr(controller, "tick", lambda: None)
    window.show()
    window.navigate(4)
    table = window.queue_table
    table.clearSelection()
    for row in rows:
        table.selectionModel().select(table.model().index(row, 0),
            QItemSelectionModel.SelectionFlag.Select | QItemSelectionModel.SelectionFlag.Rows)
    table.scrollToItem(table.item(rows[0], 0))
    before = table.verticalScrollBar().value()
    assert before > 0

    class Confirm(QMessageBox):
        def exec(self):
            self._choose = next(b for b in self.buttons() if b.text() == "Remove from queue only")

        def clickedButton(self):
            return self._choose

    monkeypatch.setattr(ui, "QMessageBox", Confirm)
    window.remove_job()
    assert all(controller.store.get(str(row)) is None for row in rows)
    assert controller.store.get("0")["state"] == "running"
    assert table.verticalScrollBar().value() == before


def test_completed_training_can_extend_epoch_target_without_new_instance(workspace, tmp_path):
    """The existing frozen job, its checkpoint path, and its queue ID survive."""
    small_ready(workspace)
    queue = TrainingQueue(tmp_path / "queue")
    entry = queue.add(workspace)
    job = Path(entry["job"])
    atomic_write_json(job / "resume-0.json", {"completed_epoch": 2})
    queue.update(entry["id"], state="completed")
    with pytest.raises(ValueError, match="already completed"):
        queue.set_total_epochs(entry["id"], 1)
    queue.set_total_epochs(entry["id"], 5)
    spec = read_json(job / "spec.json")
    assert spec["preferences"]["epochs"] == 5
    assert spec["learning"]["trainer"]["max_epochs"] == 5
    assert Workspace(Path(spec["project"])).preferences["epochs"] == 5
    assert read_json(job / "progress.json")["completed_members"] == []
    assert len(queue.entries()) == 1
    assert queue.get(entry["id"])["state"] == "completed"
    queue.set_total_epochs(entry["id"], 2)
    assert read_json(job / "spec.json")["preferences"]["epochs"] == 2


@pytest.mark.parametrize("kind", ["static", "parametric"])
def test_active_training_can_change_epoch_target_without_resetting_progress(
    workspace, tmp_path, kind,
):
    small_ready(workspace, kind)
    queue = TrainingQueue(tmp_path / "queue")
    entry = queue.add(workspace)
    job = Path(entry["job"])
    queue.update(entry["id"], state="running")
    atomic_write_json(
        job / "progress.json",
        {"status": "running", "epoch": 2, "completed_epoch": 1,
         "completed_members": [], "global_step": 42, "epochs": 2},
    )
    with pytest.raises(ValueError, match="already reached or started"):
        queue.set_total_epochs(entry["id"], 1)
    queue.set_total_epochs(entry["id"], 8)
    assert read_json(job / "spec.json")["preferences"]["epochs"] == 8
    assert read_json(job / "spec.json")["learning"]["trainer"]["max_epochs"] == 8
    assert read_json(job / "epoch-target.json") == {"epochs": 8}
    # The active worker owns progress.json. Queue edits must not rewrite or
    # reset its current epoch, optimizer global step, or completed-members data.
    progress = read_json(job / "progress.json")
    assert progress["completed_epoch"] == 1
    assert progress["epoch"] == 2
    assert progress["global_step"] == 42
    assert progress["epochs"] == 2
    assert queue.get(entry["id"])["state"] == "running"
    assert len(queue.entries()) == 1
    updated = Workspace(Path(read_json(job / "spec.json")["project"]))
    assert updated.preferences["epochs"] == 8
    assert updated.preferences[
        "static_epochs" if kind == "static" else "parametric_epochs"
    ] == 8
    # Reducing an active target is also supported as long as the current
    # epoch and all completed checkpoints remain within the target.
    queue.set_total_epochs(entry["id"], 2)
    assert read_json(job / "epoch-target.json") == {"epochs": 2}


def test_queue_job_rename_changes_model_metadata_not_just_label(workspace, tmp_path):
    small_ready(workspace)
    store = TrainingQueue(tmp_path / "queue")
    entry = store.add(workspace)
    original = entry["name"]
    spec_path = Path(entry["job"]) / "spec.json"
    before = read_json(spec_path)
    store.rename(entry["id"], "  Better model name  ")
    stored = TrainingQueue(store.directory).get(entry["id"])
    renamed = read_json(spec_path)
    assert renamed["model"]["metadata"]["name"] == "Better model name"
    assert stored["name"] == original
    assert "display_name" not in stored
    assert renamed["fingerprint"] == before["fingerprint"]
    assert renamed["data"] == before["data"]
    assert Workspace(Path(entry["project"])).project.name == workspace.project.name

    store.update(entry["id"], state="running")
    store.rename(entry["id"], "Training in progress")
    assert read_json(spec_path)["model"]["metadata"]["name"] == "Training in progress"
    for invalid in ("", "  ", "bad\nname", "x" * 201):
        with pytest.raises(ValueError, match="name"):
            store.rename(entry["id"], invalid)
    assert read_json(spec_path)["model"]["metadata"]["name"] == "Training in progress"
    with pytest.raises(ValueError, match="no longer exists"):
        store.rename("unknown-id", "A model")


def test_rename_updates_existing_parametric_export_and_nested_metadata(workspace, tmp_path):
    small_ready(workspace)
    store = TrainingQueue(tmp_path / "queue")
    entry = store.add(workspace)
    job = Path(entry["job"])
    member_file = job / "member-0" / "model_parametric.pnam"
    member_file.parent.mkdir(parents=True, exist_ok=True)
    export_file = tmp_path / "final.pnam"
    sample = {
        "architecture": "ParametricSlimmableContainer",
        "metadata": {"name": "Before"},
        "config": {"submodels": [
            {"model": {"metadata": {"name": "Before"}, "config": {}}},
            {"model": {"metadata": {"name": "Before"}, "config": {}}},
        ]},
    }
    atomic_write_json(member_file, sample)
    atomic_write_json(export_file, sample)
    atomic_write_json(job / "progress.json", {"export": str(export_file)})
    store.update(entry["id"], state="completed")
    store.rename(entry["id"], "After rename")
    for path in (member_file, export_file):
        data = read_json(path)
        assert data["metadata"]["name"] == "After rename"
        assert [c["model"]["metadata"]["name"]
                for c in data["config"]["submodels"]] == [
            "After rename", "After rename"
        ]
    assert read_json(job / "progress.json")["export"] == str(export_file)


def test_rename_static_queue_job_updates_first_capture_only(workspace, tmp_path):
    small_ready(workspace, "static")
    store = TrainingQueue(tmp_path / "queue")
    entry = store.add(workspace)
    path = Path(entry["job"]) / "spec.json"
    before = read_json(path)["static_captures"]
    assert before
    store.rename(entry["id"], "Static renamed")
    captures = read_json(path)["static_captures"]
    assert captures[0]["name"] == "Static renamed"
    assert captures[0]["metadata"]["name"] == "Static renamed"
    assert [c["name"] for c in captures[1:]] == [
        c["name"] for c in before[1:]
    ]


def test_queue_rename_context_targets_right_clicked_job(window, workspace, monkeypatch):
    from PySide6.QtCore import QPoint, Qt
    from paranam import queue_ui

    small_ready(workspace)
    window._attach(workspace)
    store = window.queue_controller.store
    first = store.add(workspace)
    second = store.add(workspace)
    window.refresh_training()

    class Action:
        def __init__(self, label):
            self.label = label

        def setEnabled(self, value):
            self.enabled = value

    class ContextMenu:
        def __init__(self, parent):
            self.actions = []

        def addAction(self, label):
            action = Action(label)
            self.actions.append(action)
            return action

        def exec(self, point):
            assert [action.label for action in self.actions] == [
                "Rename…", "Change total epochs…",
                "Best checkpoint ESR by controls…", "Switch training device"
            ]
            return self.actions[0]

    class TextInput:
        @staticmethod
        def getText(parent, title, label, **kwargs):
            assert title == "Rename training job"
            return "Renamed from context menu", True

    monkeypatch.setattr(queue_ui, "QMenu", ContextMenu)
    monkeypatch.setattr(queue_ui, "QInputDialog", TextInput)
    table = window.queue_table
    # The job on which the user right-clicks can differ from the selected row.
    assert table.item(0, 0).data(Qt.ItemDataRole.UserRole) == first["id"]
    monkeypatch.setattr(table, "itemAt", lambda _: table.item(0, 0))
    table.selectRow(1)
    window.show_queue_context_menu(QPoint(0, 0))
    assert read_json(Path(first["job"]) / "spec.json")["model"]["metadata"]["name"] == (
        "Renamed from context menu"
    )
    assert read_json(Path(second["job"]) / "spec.json")["model"].get(
        "metadata", {}
    ).get("name") != "Renamed from context menu"
    assert table.item(0, 0).text() == "Renamed from context menu"
    assert table.item(0, 1).text() == first["name"]
    assert window.selected_job_id == first["id"]


def legacy_volume_job(workspace, tmp_path, previous_retrain):
    from nam.capture.params import KnobSpec
    from nam.capture.plan_rules import PlanRule

    volume = KnobSpec("Volume", 0, 10, 1, 5)
    tone = KnobSpec("Tone", 0, 10, 1, 5)
    limit = PlanRule(controls=("Volume",), operator="<", value=1, kind="avoid")
    other = PlanRule(controls=("Tone",), operator=">", value=8, kind="avoid")
    workspace.draft_controls = [volume.to_dict(), tone.to_dict()]
    workspace.preferences["draft_plan_rules"] = [
        r.model_dump(mode="json") for r in (other, limit)
    ]
    small_ready(workspace)
    queue = TrainingQueue(tmp_path / "queue")
    entry = queue.add(workspace)
    queue.update(entry["id"], state="paused")

    # Recreate the legacy on-disk representation for these recorded settings.
    job = Path(entry["job"])
    spec = read_json(job / "spec.json")
    project = Path(spec["project"])
    plan = read_json(project / "capture_project.json")
    prefs = read_json(project / "paranam.json")
    plan["knobs"][0].update(avoid_below=1.0, mute_at_min=True)
    plan["plan_rules"] = [other.model_dump(mode="json")]
    for settings in (prefs, spec["preferences"]):
        settings["draft_controls"][0].update(avoid_below=1.0, mute_at_min=True)
        settings["draft_plan_rules"] = list(plan["plan_rules"])
        if previous_retrain:
            settings["_retrain_source_job"] = str(tmp_path / "earlier-job")
    atomic_write_json(project / "capture_project.json", plan)
    atomic_write_json(project / "paranam.json", prefs)
    # Calculate the historical fingerprint from the original on-disk controls.
    from nam.capture.project import load_project

    frozen = Workspace(project)
    frozen.project = load_project(project)
    spec["fingerprint"] = frozen.fingerprint()
    atomic_write_json(job / "spec.json", spec)
    return queue, entry, spec, plan, [other, limit]


@pytest.mark.parametrize("previous_retrain", [False, True])
def test_retrain_keeps_legacy_volume_limit_and_recorded_dataset(
    workspace, tmp_path, previous_retrain
):
    queue, entry, spec, plan, rules = legacy_volume_job(workspace, tmp_path, previous_retrain)
    project = Path(spec["project"])
    editable = queue.retrain(entry["id"])
    assert editable.plan_rules() == editable.project.plan_rules == rules
    assert not editable.plan_changed()
    retrained = queue.add(editable)
    result = read_json(Path(retrained["job"]) / "spec.json")
    assert result["data"] == spec["data"]
    assert result["learning"]["synthetic_mute_train_indices"] == []
    assert result["learning"]["synthetic_mute_validation_indices"] == []
    assert read_json(project / "capture_project.json") == plan


@pytest.mark.parametrize("state", ["original", "migrated", "changed_audio", "changed_rule"])
def test_resume_legacy_retrained_job(workspace, tmp_path, state):
    from zipfile import ZipFile

    queue, entry, spec, plan, rules = legacy_volume_job(workspace, tmp_path, True)
    job = Path(entry["job"])
    project = Path(spec["project"])
    if state != "original":
        # 0.8.1 saved the converted controls before checking the fingerprint.
        plan["knobs"][0]["avoid_below"] = None
        plan["plan_rules"] = [r.model_dump(mode="json") for r in rules]
        if state == "changed_rule":
            plan["plan_rules"][-1]["value"] = 2.0
        atomic_write_json(project / "capture_project.json", plan)
        prefs = read_json(project / "paranam.json")
        prefs["draft_controls"][0].pop("avoid_below")
        prefs["draft_plan_rules"] = list(plan["plan_rules"])
        atomic_write_json(project / "paranam.json", prefs)
    if state == "changed_audio":
        path = project / spec["data"]["train"][0]["y_path"]
        # This test's frozen WAV is hardlinked to the fixture cache.
        replacement = tmp_path / "changed.wav"
        replacement.write_bytes(path.read_bytes() + b"changed")
        replacement.replace(path)
    with ZipFile(job / "resume-0.ckpt", "w") as archive:
        archive.writestr("checkpoint", b"existing epoch")
    before = (job / "resume-0.ckpt").read_bytes()
    if state.startswith("changed"):
        with pytest.raises(ValueError, match="does not match"):
            queue.prepare_resume(entry["id"])
        assert read_json(job / "spec.json") == spec
        assert read_json(project / "capture_project.json") == plan
        assert queue.get(entry["id"])["state"] == "paused"
    else:
        queue.prepare_resume(entry["id"])
        after = read_json(job / "spec.json")
        assert queue.get(entry["id"])["state"] == "queued"
        assert after["data"] == spec["data"]
        assert Workspace(project).fingerprint() == after["fingerprint"]
    assert (job / "resume-0.ckpt").read_bytes() == before


def test_independent_cpu_gpu_queue_slots(tmp_path, monkeypatch):
    from paranam import fast_cpu_options
    from paranam.queue_controller import QueueController
    from paranam.workspace import read_json

    controller = QueueController(tmp_path / "queue")
    entries = [
        dict(id="cpu1", device="fast_cpu", state="queued"),
        dict(id="cpu2", device="cpu", state="queued"),
        dict(id="gpu1", device="auto", state="queued"),
        dict(id="gpu2", device="auto", state="queued"),
    ]
    monkeypatch.setattr(controller.store, "entries", lambda: entries)
    monkeypatch.setattr(controller, "_auto_has_gpu", lambda: True)
    monkeypatch.setattr(fast_cpu_options, "_automatic_gpu_name", lambda: "Test GPU")
    started = []

    def launch(slot, entry):
        started.append((slot, entry["id"]))
        entry["state"] = "running"
        controller.local_ids[slot] = entry["id"]
        controller.local_processes[slot] = object()

    monkeypatch.setattr(controller, "_start_local", launch)
    controller.enabled = True
    controller.tick()
    assert started == [("cpu", "cpu1"), ("gpu", "gpu1")]
    assert controller.is_local_active("cpu1") and controller.is_local_active("gpu1")
    assert controller.process_for("gpu1") is controller.local_processes["gpu"]
    controller.local_ids["cpu"] = None
    controller.local_processes["cpu"] = None
    controller.tick()
    assert started[-1] == ("cpu", "cpu2")
    assert controller.local_ids["gpu"] == "gpu1"
    paused = []
    monkeypatch.setattr(controller, "pause", paused.append)
    controller.pause_queue()
    assert paused == ["cpu2", "gpu1"]
    assert read_json(controller.control_path)["paused_jobs"] == paused
    controller.tick()
    assert not controller.enabled
    assert started == [("cpu", "cpu1"), ("gpu", "gpu1"), ("cpu", "cpu2")]


def test_automatic_without_gpu_uses_cpu_slot(tmp_path, monkeypatch):
    from paranam import fast_cpu_options
    from paranam.queue_controller import QueueController

    controller = QueueController(tmp_path / "queue")
    monkeypatch.setattr(controller, "_auto_has_gpu", lambda: False)
    monkeypatch.setattr(fast_cpu_options, "_automatic_gpu_name", lambda: None)
    monkeypatch.setattr(controller, "_auto_can_try_vulkan", lambda entry: False)
    assert controller._local_slot({"device": "auto"}) == "cpu"
    assert controller._local_slot({"device": "fast_cpu"}) == "cpu"
    monkeypatch.setattr(controller, "_auto_has_gpu", lambda: True)
    monkeypatch.setattr(fast_cpu_options, "_automatic_gpu_name", lambda: "Test GPU")
    assert controller._local_slot({"device": "auto"}) == "gpu"


def test_local_process_signals_are_routed_to_the_correct_slot(qapp, tmp_path, monkeypatch):
    import sys
    from PySide6.QtCore import QProcess, QCoreApplication, QEvent
    from paranam.queue_controller import QueueController

    controller = QueueController(tmp_path / "queue")
    finished = []
    started = []
    monkeypatch.setattr(controller, "_started_local",
                        lambda slot, identifier: started.append((slot, identifier)))

    def finish(slot, code, identifier):
        finished.append((slot, code, identifier))
        process = controller.local_processes[slot]
        controller.local_processes[slot] = None
        controller.local_ids[slot] = None
        process.blockSignals(True)
        process.deleteLater()

    monkeypatch.setattr(controller, "_finish_local", finish)
    for slot in ("cpu", "gpu"):
        process = QProcess(controller)
        controller.local_ids[slot] = slot + "-job"
        controller.local_processes[slot] = process
        process.started.connect(controller._local_started_signal)
        process.readyReadStandardOutput.connect(controller._local_output_signal)
        process.finished.connect(controller._local_finished_signal)
        process.errorOccurred.connect(controller._local_error_signal)
        process.start(sys.executable, ["-c", "print('worker')"])
    deadline = time.monotonic() + 15
    while controller.active_id and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(0.01)
    assert sorted(started) == [("cpu", "cpu-job"), ("gpu", "gpu-job")]
    assert sorted(finished) == [("cpu", 0, "cpu-job"), ("gpu", 0, "gpu-job")]
    assert controller.active_id is None
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


@pytest.mark.parametrize("legacy_timestamp", [False, True])
def test_retrain_chunk_snapshot_preserves_relocated_input_references(workspace, tmp_path, legacy_timestamp):
    from paranam.chunk_signals import input_signature
    small_ready(workspace)
    source = workspace.directory / "custom-chunks.wav"
    np_to_wav(np.zeros(48000 * 3, np.float32), source, rate=48000)
    workspace.preferences.update(input_mode="custom", parametric_input_mode="custom",
                                 custom_input=source.name, signal_strategy="chunks",
                                 anchor_seconds=1., chunk_seconds=1.)
    workspace.generate_plan()
    for entry in workspace.project.entries:
        target = workspace.directory / entry.y_path
        target.parent.mkdir(parents=True, exist_ok=True)
        np_to_wav(np.zeros(48000 * 3, np.float32), target, rate=48000)
        entry.status, entry.delay = "captured", 0
    workspace.save()
    queue = TrainingQueue(tmp_path / "queue")
    entry = queue.add(workspace)
    job = Path(entry["job"])
    spec = read_json(job / "spec.json")
    frozen = Workspace(Path(spec["project"]))
    if legacy_timestamp:
        signature = input_signature(frozen.directory, frozen.preferences)
        frozen_source = frozen.directory / frozen.preferences["custom_input"]
        stat = frozen_source.stat()
        signature.pop("source_sha256")
        signature["custom_input_stat"] = [stat.st_size, stat.st_mtime_ns - 1000000000]
        frozen.preferences["chunk_applied_settings"] = signature
        frozen.save()
        spec["preferences"]["chunk_applied_settings"] = signature
        atomic_write_json(job / "spec.json", spec)
    queue.update(entry["id"], state="completed")
    editable = queue.retrain(entry["id"])
    assert not editable.plan_changed()
    assert editable.training_ready()
    assert editable.preferences["chunk_applied_input"] == editable.project.train_input
    assert editable.preferences["chunk_applied_settings"] == input_signature(editable.directory, editable.preferences)
    assert all(e.status == "captured" for e in editable.project.entries)
    assert [e.params for e in editable.project.entries] == [e.params for e in frozen.project.entries]


def test_individual_static_batch_holds(window, tmp_path, monkeypatch):
    from paranam import member_control
    controller = window.queue_controller
    batch, = _queue_entries(window, tmp_path, ("queued",))
    job = Path(batch["job"])
    controller.store.update(batch["id"], kind="static")
    spec = {"members": 3, "preferences": {"epochs": 4},
            "static_captures": [{"name": str(i)} for i in range(3)]}
    atomic_write_json(job / "spec.json", spec)
    monkeypatch.setattr(controller, "tick", lambda: None)
    controller.control_members(batch["id"], [1], "pause")
    assert member_control.action(job, 0) is None
    assert member_control.action(job, 1) == "pause"
    assert controller.store.get(batch["id"])["state"] == "queued"
    controller.control_members(batch["id"], [2], "stop")
    assert member_control.action(job, 2) == "stop"
    controller.control_members(batch["id"], [1], "resume")
    assert member_control.action(job, 1) is None
    assert member_control.action(job, 2) == "stop"
    controller.control_members(batch["id"], None, "resume")
    assert not member_control.holds(job)
    controller.pause(batch["id"])
    assert all(member_control.action(job, i) == "pause" for i in range(3))


def test_partial_capture_testing_freezes_only_completed_rows(workspace, tmp_path):
    small_ready(workspace)
    enable_snr(workspace)
    pending = next(e for e in workspace.project.entries if e.split == "train")
    pending.status = "pending"
    # Even though the old WAV happens to exist, it has no captured provenance.
    stale_path = workspace.directory / pending.y_path
    assert stale_path.is_file()
    workspace.save()
    source_project = (workspace.directory / "capture_project.json").read_bytes()
    source_preferences = (workspace.directory / "paranam.json").read_bytes()
    original_count = len(workspace.project.entries)
    queue = TrainingQueue(tmp_path / "queue")
    assert not workspace.training_ready()
    with pytest.raises(ValueError, match="Complete every planned capture"):
        queue.add(workspace)

    subset = workspace._partial_training_workspace()
    assert subset.training_ready()
    assert not subset.plan_changed()
    assert len(subset.project.entries) == original_count - 1
    assert all(e.status == "captured" for e in subset.project.entries)
    assert all(e.y_path != pending.y_path for e in subset.project.entries)
    assert subset.preferences["_partial_capture_test"]["skipped"] == 1
    entry = queue.add(subset)
    spec = read_json(Path(entry["job"]) / "spec.json")
    frozen = Workspace(Path(spec["project"]))
    assert frozen.training_ready()
    assert frozen.fingerprint() == spec["fingerprint"]
    assert len(spec["data"]["train"]) == sum(e.split == "train" for e in subset.project.entries)
    assert len(spec["data"]["validation"]) == sum(e.split == "validation" for e in subset.project.entries)
    assert len(spec["learning"]["snr_noise_powers"]) == len(spec["data"]["train"])
    assert all(value is not None and value >= 0 for value in spec["learning"]["snr_noise_powers"].values())
    assert len(workspace.project.entries) == original_count and pending.status == "pending"
    assert (workspace.directory / "capture_project.json").read_bytes() == source_project
    assert (workspace.directory / "paranam.json").read_bytes() == source_preferences
    assert stale_path.is_file()


def test_partial_capture_testing_preserves_safety_checks(workspace):
    from nam.capture.project import QAModel

    small_ready(workspace)
    train = [e for e in workspace.project.entries if e.split == "train"]
    validation = [e for e in workspace.project.entries if e.split == "validation"]
    train[0].status = "pending"
    train[1].qa = QAModel(clipping=True)
    with pytest.raises(ValueError, match="clipped"):
        workspace._partial_training_workspace()
    train[1].qa = None
    for e in validation:
        e.status = "pending"
    with pytest.raises(ValueError, match="one training and one validation"):
        workspace._partial_training_workspace()


def test_partial_capture_testing_rejects_static(workspace):
    small_ready(workspace, "static")
    workspace.project.entries[0].status = "pending"
    with pytest.raises(ValueError, match="parametric"):
        workspace._partial_training_workspace()


def test_partial_capture_click_filter_is_local_and_follows_parent(qapp):
    from PySide6.QtCore import QEvent
    from PySide6.QtWidgets import QApplication, QPushButton, QWidget
    from paranam.ui_widgets import _DisabledButtonTestClick

    class Probe(_DisabledButtonTestClick):
        def eventFilter(self, receiver, event):
            if event.type() == QEvent.Type.User:
                seen.append(receiver)
            return super().eventFilter(receiver, event)

    seen = []
    first, second, unrelated = QWidget(), QWidget(), QWidget()
    button = QPushButton("Add to queue", first)
    guard = Probe(button, lambda: None)
    try:
        for widget in (button, first, unrelated):
            QApplication.sendEvent(widget, QEvent(QEvent.Type.User))
        assert seen == [button, first]
        seen.clear()
        button.setParent(second)
        for widget in (button, first, second, unrelated):
            QApplication.sendEvent(widget, QEvent(QEvent.Type.User))
        assert seen == [button, second]
    finally:
        button.removeEventFilter(guard)
        second.removeEventFilter(guard)
        first.removeEventFilter(guard)


@pytest.mark.parametrize("forwarded", [False, True])
def test_hidden_partial_capture_click(window, workspace, monkeypatch, qapp, forwarded):
    from PySide6.QtCore import QObject, Signal, Qt
    from PySide6.QtTest import QTest
    from types import SimpleNamespace

    small_ready(workspace)
    pending = next(e for e in workspace.project.entries if e.split == "train")
    pending.status = "pending"
    workspace.save()
    window._attach(workspace)
    window.navigate(3)
    window.show()
    qapp.processEvents()
    assert window.train_button.isVisible() and not window.train_button.isEnabled()

    class Preparation(QObject):
        ready = Signal(dict)

    preparation = Preparation()
    queued = []
    errors = []

    def enqueue(current):
        queued.append(current)
        window.queue_controller.preparing = SimpleNamespace(ready=preparation.ready, workspace=current)

    monkeypatch.setattr(window.queue_controller, "enqueue", enqueue)
    monkeypatch.setattr(window, "notify_error", lambda error: errors.append(str(error)))
    button = window.train_button
    for modifiers in (Qt.KeyboardModifier.NoModifier, Qt.KeyboardModifier.ControlModifier,
                      Qt.KeyboardModifier.ShiftModifier):
        QTest.mouseClick(button, Qt.MouseButton.LeftButton, modifiers)
        assert not queued and not errors
    assert not button.isEnabled()

    try:
        # Simulate Qt forwarding a disabled widget's click to its footer parent.
        receiver = button.parentWidget() if forwarded else button
        point = button.mapTo(receiver, button.rect().center()) if forwarded else button.rect().center()
        QTest.mouseClick(receiver, Qt.MouseButton.LeftButton,
                         Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier,
                         pos=point)
        assert not errors
        assert len(queued) == 1 and queued[0] is not workspace
        assert queued[0].training_ready() and not workspace.training_ready()
        assert queued[0].preferences["_partial_capture_test"]["skipped"] == 1
        assert not button.isEnabled()
    finally:
        window.queue_controller.preparing = None


def test_retrain_uses_effective_frozen_recipe_and_preserves_edited_options(window, workspace, tmp_path):
    # The A2 update cadence counts complete batches after reserving the
    # official 10-second prefix and final 9-second evaluation segment.
    # A short UI-only capture cannot exercise this recipe.
    small_ready(workspace, samples=21 * 48000)
    workspace.preferences["batch_size"] = 4
    workspace.preferences["advanced_parametric"].update(
        waveform_loss="dual_file_esr", dual_pre_emphasis=.85,
        synthetic_mute_loss_weight=.008, synthetic_mute_loss_normalized=True,
        rate_preset="a2_updates", hypernetwork_rate_preset="follow",
        learning_rate=.001, hypernetwork_learning_rate=.0003,
        gradient_clipping=True, gradient_clip_val=.75,
        deterministic_training=True, training_seed=938,
        capture_combinations_per_batch=4, hypernetwork_activation="Softplus",
    )
    queue = TrainingQueue(tmp_path / "queue-settings")
    entry = queue.add(workspace)
    source_path = Path(entry["job"]) / "spec.json"
    old = read_json(source_path)
    # Simulate the inconsistent preference copy in an old spec. The worker
    # actually consumes the loss, clipping and weight decay fields below.
    old["preferences"]["advanced_training"].update(
        waveform_loss="mse", gradient_clip_val=1., synthetic_mute_loss_weight=1.,
        synthetic_mute_loss_normalized=False, weight_decay=.00004,
    )
    old["learning"].pop("synthetic_mute_loss_normalized", None)
    old["model"]["optimizer"]["weight_decay"] = .0000123
    atomic_write_json(source_path, old)
    original_bytes = source_path.read_bytes()
    queue.update(entry["id"], state="completed")
    editable = queue.retrain(entry["id"])
    window._attach(editable)
    fields = window.advanced_fields
    assert fields["waveform_loss"].currentData() == "dual_file_esr"
    assert fields["synthetic_mute_loss_normalized"].currentData() is True
    assert fields["synthetic_mute_loss_weight"].value() == pytest.approx(.008)
    assert fields["gradient_clip_val"].value() == pytest.approx(.75)
    assert fields["hypernetwork_activation"].currentData() == "Softplus"
    assert fields["capture_combinations_per_batch"].currentData() == 4
    assert fields["weight_decay"].value() == pytest.approx(.0000123)
    # A user change after opening the historical job must win, not be
    # overwritten by the historical preferences when the new job is queued.
    fields["synthetic_mute_loss_weight"].setValue(.02)
    fields["synthetic_mute_loss_normalized"].setCurrentIndex(0)
    fields["gradient_clip_val"].setValue(.5)
    new = queue.add(editable)
    spec = read_json(Path(new["job"]) / "spec.json")
    assert spec["learning"]["waveform_loss"] == "dual_file_esr"
    assert spec["learning"]["synthetic_mute_loss_weight"] == .02
    assert spec["learning"]["synthetic_mute_loss_normalized"] is False
    assert spec["learning"]["trainer"]["gradient_clip_val"] == .5
    assert spec["model"]["optimizer"]["weight_decay"] == pytest.approx(.0000123)
    assert spec["model"]["lr_scheduler"] == old["model"]["lr_scheduler"]
    assert spec["learning"]["seed"] == 938
    assert spec["preferences"]["advanced_training"]["capture_combinations_per_batch"] == 4
    assert source_path.read_bytes() == original_bytes
