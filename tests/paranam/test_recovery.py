import hashlib
import json
from pathlib import Path

import pytest
import torch
from paranam.safe_checkpoint import load_checkpoint
from PySide6.QtWidgets import QMessageBox, QApplication

from nam.capture.project import atomic_write_json, replace_file
from paranam import recovery, training
from paranam.queue_controller import QueueController
from paranam.training_queue import TrainingQueue
from paranam.workspace import Workspace, read_json
from tests.paranam.test_training import ready


def saved_checkpoint(path, completed=4):
    history = [
        dict(
            epoch=i,
            full=0.1 / i,
            lite=0.2 / i,
            mean=0.15 / i,
            train_full=0.05 / i,
            train_lite=0.1 / i,
        )
        for i in range(1, completed + 1)
    ]
    checkpoint = dict(
        epoch=max(0, completed - 1),
        global_step=completed * 10,
        state_dict={"weight": torch.tensor([float(completed)])},
        optimizer_states=[{"state": {}}],
        lr_schedulers=[{"last_epoch": completed * 10}],
        callbacks={
            "quality": dict(
                esr_history=history,
                epoch_times=[1.0] * completed,
                best_esr=history[-1]["full"] if history else None,
                best_train_esr=history[-1]["train_full"] if history else None,
                last_validation=history[-1] if history else None,
            )
        },
    )
    from paranam.safe_checkpoint import save_checkpoint
    save_checkpoint(checkpoint, path)
    return checkpoint


def test_json_backup_preserves_last_valid_state_and_corrupt_bytes(tmp_path):
    path = tmp_path / "current.json"
    atomic_write_json(path, {"directory": "first"})
    atomic_write_json(path, {"directory": "second"})
    assert read_json(tmp_path / "current.json.bak") == {"directory": "first"}
    path.write_bytes(b"\0" * 100)
    assert read_json(path, {}) == {"directory": "first"}
    assert next(tmp_path.glob("current.json.corrupt-*")).read_bytes() == b"\0" * 100
    assert read_json(tmp_path / "current.json.bak") == {"directory": "first"}
    assert not recovery.issues()[0]["blocking"]


def test_corrupt_current_without_backup_is_reset_but_not_erased(tmp_path):
    path = tmp_path / "queue-control.json"
    path.write_bytes(b'"unfinished')
    assert read_json(path, {}) == {}
    assert path.is_file()
    assert (
        next(tmp_path.glob("queue-control.json.corrupt-*")).read_bytes()
        == b'"unfinished'
    )


def test_essential_configuration_is_never_silently_defaulted(tmp_path):
    path = tmp_path / "paranam.json"
    raw = b"\0" * 20
    path.write_bytes(raw)
    with pytest.raises(recovery.RecoveryRequired, match="Review recovery"):
        read_json(path, {})
    assert path.read_bytes() == raw
    assert read_json(path, {}, tolerate_corrupt=True) == {}
    assert recovery.is_blocked(path)
    backup = tmp_path / "manual.bak"
    backup.write_text('{"epochs": 50}', encoding="utf-8")
    recovery.restore_backup(path, backup)
    assert read_json(path)["epochs"] == 50
    assert not recovery.is_blocked(path)


def test_corrupt_progress_recovers_checkpoint_and_queue_order(
    workspace, tmp_path, qapp
):
    workspace.preferences["epochs"] = 8
    ready(workspace)
    store = TrainingQueue(tmp_path / "queue")
    first, second = store.add(workspace), store.add(workspace)
    job = Path(first["job"])
    saved_checkpoint(job / "resume-0.ckpt")
    digest = hashlib.sha256((job / "resume-0.ckpt").read_bytes()).digest()
    store.update(first["id"], state="running", pid=999999999, pid_started=0)
    (job / "progress.json").write_bytes(b"\0" * 15098)
    controller = QueueController(store.directory)
    try:
        assert [entry["id"] for entry in controller.store.entries()] == [
            first["id"],
            second["id"],
        ]
        assert controller.store.get(first["id"])["state"] == "interrupted"
        assert controller.store.get(second["id"])["state"] == "queued"
        assert training.job_progress(job)["recovery_required"]
        recovery.retry(job / "progress.json")
        progress = training.job_progress(job)
        assert progress["completed_epoch"] == 4 and progress["restart_epoch"] == 5
        assert len(progress["esr_history"]) == 4
        assert progress["best_esr"] == 0.025
        assert not controller.enabled and controller.process is None
        assert hashlib.sha256((job / "resume-0.ckpt").read_bytes()).digest() == digest
        assert training.job_can_resume(
            Workspace(Path(read_json(job / "spec.json")["project"])), job
        )
    finally:
        controller.deleteLater()


def test_checkpoint_backup_is_durable_and_recovers_damaged_latest(workspace):
    workspace.preferences["epochs"] = 8
    ready(workspace)
    job = training.make_job(workspace)
    target = job / "resume-0.ckpt"
    pending = job / "resume-0.pending.ckpt"
    saved_checkpoint(pending, completed=3)
    replace_file(pending, target)
    saved_checkpoint(pending, completed=4)
    replace_file(pending, target)
    backup = target.with_name(target.name + ".bak")
    assert load_checkpoint(backup, weights_only=True)["global_step"] == 30
    target.write_bytes(b"\0" * 10)
    (job / "progress.json").write_bytes(b"\0" * 100)
    assert training.job_progress(job)["recovery_required"]
    recovery.retry(job / "progress.json")
    progress = training.job_progress(job)
    assert progress["completed_epoch"] == 3 and progress["restart_epoch"] == 4
    assert load_checkpoint(target, weights_only=True)["global_step"] == 30
    assert load_checkpoint(backup, weights_only=True)["global_step"] == 30
    assert next(job.glob("resume-0.ckpt.corrupt-*")).read_bytes() == b"\0" * 10
    assert read_json(job / "resume-0.json")["global_step"] == 30


def test_unrecoverable_progress_is_held_and_never_retrained_automatically(workspace):
    ready(workspace)
    job = training.make_job(workspace)
    raw = b"broken JSON"
    (job / "progress.json").write_bytes(raw)
    assert training.job_progress(job)["recovery_required"]
    assert (job / "progress.json").read_bytes() == raw
    assert not training.job_can_resume(workspace, job)


def test_corrupt_queue_opens_ui_and_requires_choice_before_rebuilding(
    window, workspace, monkeypatch, qapp
):
    ready(workspace)
    window._attach(workspace)
    store = window.queue_controller.store
    first, second = store.add(workspace), store.add(workspace)
    source = b"\0" * 100
    store.path.with_name("queue.json.bak").unlink(missing_ok=True)
    store.path.write_bytes(source)
    window.refresh_training()
    qapp.processEvents()
    assert not window.recovery_notice.isHidden()
    assert window._recovery_dialog is not None
    assert QApplication.activeModalWidget() is None
    assert store.path.read_bytes() == source
    with pytest.raises(recovery.RecoveryRequired):
        store.update(first["id"], state="failed")
    monkeypatch.setattr(
        QMessageBox, "question", lambda *args: QMessageBox.StandardButton.No
    )
    window.rebuild_recovered_queue(store.path)
    assert store.path.read_bytes() == source
    monkeypatch.setattr(
        QMessageBox, "question", lambda *args: QMessageBox.StandardButton.Yes
    )
    window.rebuild_recovered_queue(store.path)
    assert {entry["job"] for entry in store.entries()} == {first["job"], second["job"]}
    assert all(entry["state"] == "interrupted" for entry in store.entries())
    assert not window.queue_controller.enabled
    assert next(store.directory.glob("queue.json.corrupt-*")).read_bytes() == source


def test_corrupt_recent_project_does_not_block_startup(window, tmp_path):
    project = tmp_path / "Damaged recent project"
    project.mkdir()
    (project / "capture_project.json").write_bytes(b"\0")
    window.settings.setValue("recent", [str(project)])
    window._refresh_recent()
    window.refresh_training()
    assert window.recent.count() == 1
    assert recovery.is_blocked(project / "capture_project.json")


def test_failed_flush_does_not_replace_good_state(tmp_path, monkeypatch):
    from nam.capture import project

    path = tmp_path / "state.json"
    atomic_write_json(path, {"epoch": 1})

    def failed_sync(descriptor):
        raise OSError("simulated storage failure")

    monkeypatch.setattr(project._os, "fsync", failed_sync)
    with pytest.raises(OSError, match="simulated storage failure"):
        atomic_write_json(path, {"epoch": 2})
    assert read_json(path) == {"epoch": 1}
    assert not list(tmp_path.glob("*.tmp"))


def test_read_only_recovery_opens_in_memory_and_keeps_original(tmp_path, monkeypatch):
    path = tmp_path / "paranam.json"
    atomic_write_json(path, {"epochs": 50})
    atomic_write_json(path, {"epochs": 100})
    path.write_bytes(b"\0")

    def denied(current):
        raise PermissionError("read only")

    monkeypatch.setattr(recovery, "_preserve", denied)
    assert read_json(path, {}) == {"epochs": 50}
    assert read_json(path, {}) == {"epochs": 50}
    assert path.read_bytes() == b"\0"
    assert recovery.is_blocked(path)


def test_live_progress_stays_lightweight_but_boundaries_are_flushed(
    tmp_path, monkeypatch
):
    from nam.capture import project

    path = tmp_path / "progress.json"
    payload = dict(
        status="running", completed_epoch=1, member=0, epoch=2, batch_fraction=0.1
    )
    atomic_write_json(path, payload)
    original_sync = project._os.fsync
    flushes = []

    def sync(descriptor):
        flushes.append(True)
        original_sync(descriptor)

    monkeypatch.setattr(project._os, "fsync", sync)
    atomic_write_json(path, {**payload, "batch_fraction": 0.5})
    assert not flushes
    atomic_write_json(path, {**payload, "completed_epoch": 2})
    assert len(flushes) >= 2
    assert read_json(path)["completed_epoch"] == 2
    assert read_json(path.with_name("progress.json.bak"))["completed_epoch"] == 1


def test_missing_progress_is_rebuilt_without_changing_checkpoint(workspace):
    workspace.preferences["epochs"] = 8
    ready(workspace)
    job = training.make_job(workspace)
    saved_checkpoint(job / "resume-0.ckpt")
    (job / "progress.json").unlink()
    assert training.job_progress(job)["recovery_required"]
    recovery.retry(job / "progress.json")
    assert training.job_progress(job)["completed_epoch"] == 4


def test_active_worker_prevents_checkpoint_replacement(workspace):
    from filelock import FileLock

    workspace.preferences["epochs"] = 8
    ready(workspace)
    job = training.make_job(workspace)
    target = job / "resume-0.ckpt"
    saved_checkpoint(target)
    before = target.read_bytes()
    (job / "progress.json").write_bytes(b"\0" * 50)
    with FileLock(str(workspace.directory / "training" / "worker.lock")):
        result = recovery.retry(job / "progress.json")
        assert result["status"] == "running"
        assert result["recovery_required"]
        assert target.read_bytes() == before
        assert (job / "progress.json").read_bytes() == b"\0" * 50
    recovery.retry(job / "progress.json")
    assert training.job_progress(job)["completed_epoch"] == 4


def test_resume_checks_backup_even_if_progress_json_is_valid(workspace):
    workspace.preferences["epochs"] = 8
    ready(workspace)
    job = training.make_job(workspace)
    target = job / "resume-0.ckpt"
    saved_checkpoint(target.with_name(target.name + ".bak"), completed=3)
    target.write_bytes(b"\0" * 50)
    recovery.ensure_resume_checkpoint(job)
    assert training.job_progress(job)["completed_epoch"] == 3
    assert load_checkpoint(target, weights_only=True)["global_step"] == 30


def test_corrupt_boundary_uses_checkpoint_epoch_instead_of_old_json(tmp_path):
    saved_checkpoint(tmp_path / "resume-0.ckpt", completed=4)
    boundary = tmp_path / "resume-0.json"
    boundary.write_bytes(b"\0" * 20)
    with pytest.raises(recovery.RecoveryRequired):
        read_json(boundary)
    recovery.retry(boundary)
    assert read_json(boundary)["completed_epoch"] == 4
    assert read_json(boundary)["restart_epoch"] == 5
    assert next(tmp_path.glob("resume-0.json.corrupt-*")).read_bytes() == b"\0" * 20


def test_recovery_does_not_overwrite_a_newer_writer_update(tmp_path, monkeypatch):
    path = tmp_path / "progress.json"
    path.write_bytes(b"\0" * 20)

    def recovered(job, base):
        atomic_write_json(path, {"status": "completed", "epoch": 5, "member": 0})
        return {"status": "interrupted", "epoch": 4, "member": 0, "message": "old"}

    monkeypatch.setattr(recovery, "checkpoint_progress", recovered)
    recovery.retry(path)
    assert read_json(path)["status"] == "completed"
    assert read_json(path)["epoch"] == 5


def test_all_checkpoint_saves_keep_previous_good_file_on_write_failure(tmp_path):
    from paranam.checkpoints import install_durable_checkpoint_io

    class Trainer:
        fail = False

        def save_checkpoint(self, path, **kwargs):
            if self.fail:
                Path(path).write_bytes(b"partial checkpoint")
                raise OSError("simulated interrupted best-checkpoint write")
            saved_checkpoint(path, completed=2)

    trainer = Trainer()
    install_durable_checkpoint_io(trainer)
    target = tmp_path / "best-full.ckpt"
    trainer.save_checkpoint(target)
    previous = target.read_bytes()
    trainer.fail = True
    with pytest.raises(OSError, match="interrupted"):
        trainer.save_checkpoint(target)
    assert target.read_bytes() == previous
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.parametrize("global_zero", [True, False])
@pytest.mark.parametrize(
    "args, kwargs, expected",
    [
        ((), {}, False),
        ((), {"weights_only": None}, False),
        ((None,), {}, False),
        ((), {"weights_only": False}, False),
        ((False,), {}, False),
        ((), {"weights_only": True}, True),
        ((True,), {}, True),
    ],
)
def test_durable_checkpoint_save_explicitly_defaults_to_full_state(
    tmp_path, global_zero, args, kwargs, expected
):
    from paranam.checkpoints import install_durable_checkpoint_io

    calls = []

    class Trainer:
        is_global_zero = global_zero

        def save_checkpoint(self, path, weights_only=None, storage_options=None):
            calls.append((weights_only, storage_options))
            if self.is_global_zero:
                saved_checkpoint(path, completed=2)

    trainer = Trainer()
    install_durable_checkpoint_io(trainer)
    target = tmp_path / "resume.ckpt"
    storage_options = {"example": "forwarded"}
    trainer.save_checkpoint(target, *args, **kwargs, storage_options=storage_options)
    assert calls == [(expected, storage_options)]
    assert target.exists() == global_zero
    if global_zero:
        checkpoint = load_checkpoint(target)
        assert checkpoint["optimizer_states"]
        assert checkpoint["global_step"] == 20


def test_project_can_be_opened_to_rebuild_a_damaged_queue(window, workspace):
    ready(workspace)
    store = window.queue_controller.store
    store.add(workspace)
    store.path.with_name("queue.json.bak").unlink(missing_ok=True)
    store.path.write_bytes(b"\0")
    window._attach(workspace)
    window.update_enabled()
    assert window.workspace.directory == workspace.directory
    assert str(workspace.directory) in window.settings.value("recent")
    assert recovery.is_blocked(store.path)
    assert not window.train_button.isEnabled()


def test_worker_recovers_damaged_progress_while_holding_its_own_lock(workspace):
    from filelock import FileLock

    workspace.preferences["epochs"] = 8
    ready(workspace)
    job = training.make_job(workspace)
    target = job / "resume-0.ckpt"
    saved_checkpoint(target)
    raw = b"\0" * 15098
    (job / "progress.json").write_bytes(raw)
    checkpoint_before = target.read_bytes()
    with FileLock(str(workspace.directory / "training" / "worker.lock")):
        # External readers are blocked; the owner can recover the same file.
        assert training.job_progress(job)["recovery_required"]
        progress = training.job_progress(job, worker_lock_held=True)
        assert not progress["recovery_required"]
        assert progress["completed_epoch"] == 4
        assert progress["restart_epoch"] == 5
        assert next(job.glob("progress.json.corrupt-*")).read_bytes() == raw
        assert target.read_bytes() == checkpoint_before
        assert not recovery.is_blocked(job / "progress.json")


def saved_native_checkpoint(path, completed=4):
    """A cpugrad/native resume checkpoint, as the current worker writes it."""
    import numpy as np

    history = [
        dict(
            epoch=i,
            full=0.1 / i,
            lite=0.2 / i,
            mean=0.15 / i,
            train_full=0.05 / i,
            train_lite=0.1 / i,
        )
        for i in range(1, completed + 1)
    ]
    state = dict(
        epoch=completed,
        step=completed * 10,
        schedule_step=completed * 10,
        best=min((row["full"] for row in history), default=float("inf")),
        lite_best=min((row["lite"] for row in history), default=float("inf")),
        history=json.dumps(history),
        frontier=json.dumps({"full": [], "lite": []}),
        w0=np.ones(3, dtype=np.float32),
        m0=np.zeros(3, dtype=np.float32),
        v0=np.zeros(3, dtype=np.float32),
    )
    with Path(path).open("wb") as stream:
        np.savez(stream, **state)
    return history


def test_worker_recovers_damaged_progress_from_native_checkpoint(workspace):
    from filelock import FileLock

    workspace.preferences["epochs"] = 8
    ready(workspace)
    job = training.make_job(workspace)
    target = job / "resume-0.ckpt"
    saved_native_checkpoint(target)
    atomic_write_json(
        job / "resume-0.json",
        dict(completed_epoch=4, restart_epoch=5, global_step=40,
             adam_step=40, best_esr=0.025),
    )
    raw = b"\0" * 15098
    (job / "progress.json").write_bytes(raw)
    (job / "progress.json.bak").unlink(missing_ok=True)
    checkpoint_before = target.read_bytes()
    with FileLock(str(workspace.directory / "training" / "worker.lock")):
        assert training.job_progress(job)["recovery_required"]
        progress = training.job_progress(job, worker_lock_held=True)
        assert not progress["recovery_required"]
        assert progress["completed_epoch"] == 4
        assert progress["restart_epoch"] == 5
        assert progress["global_step"] == 40
        assert progress["best_esr"] == 0.025
        assert progress["best_train_esr"] == 0.0125
        assert len(progress["esr_history"]) == 4
        assert next(job.glob("progress.json.corrupt-*")).read_bytes() == raw
        assert target.read_bytes() == checkpoint_before
        assert not recovery.is_blocked(job / "progress.json")
    # The boundary keeps the native adam_step recovery does not own.
    assert read_json(job / "resume-0.json")["adam_step"] == 40


def test_native_worker_recovers_blackout_progress_before_training(
    workspace, monkeypatch, capsys
):
    """Installer bundle check: pause pre-epoch, NUL progress, resume.

    The frozen validator corrupts progress.json after a paused native
    worker wrote its epoch-0 checkpoint and expects the next worker to
    recover and complete, preserving the damaged bytes.
    """
    from paranam import fast_cpu_training

    ready(workspace)
    job = training.make_job(workspace)
    saved_native_checkpoint(job / "resume-0.ckpt", completed=0)
    atomic_write_json(
        job / "resume-0.json",
        dict(completed_epoch=0, restart_epoch=1, global_step=0,
             adam_step=0, best_esr=None),
    )
    raw = b"\0" * 15098
    (job / "progress.json").write_bytes(raw)
    (job / "progress.json.bak").unlink(missing_ok=True)
    seen = {}

    def fake_run(job_arg, spec, project, reporter, *, require_vulkan=False):
        seen.update(reporter.data)
        reporter.write(status="completed", completed_epoch=0)

    monkeypatch.setattr(fast_cpu_training, "_run", fake_run)
    fast_cpu_training.run(job)
    assert seen["completed_epoch"] == 0
    assert not seen.get("recovery_required")
    assert next(job.glob("progress.json.corrupt-*")).read_bytes() == raw
    assert "State recovery:" in capsys.readouterr().out
    assert training.job_progress(job)["status"] == "completed"


def test_native_worker_refuses_unrecoverable_progress(workspace, monkeypatch):
    from paranam import fast_cpu_training

    ready(workspace)
    job = training.make_job(workspace)
    raw = b"unrecoverable progress"
    (job / "progress.json").write_bytes(raw)
    (job / "progress.json.bak").unlink(missing_ok=True)
    monkeypatch.setattr(
        fast_cpu_training, "_run",
        lambda *args, **kwargs: pytest.fail("training started"),
    )
    with pytest.raises(recovery.RecoveryRequired):
        fast_cpu_training.run(job)
    assert (job / "progress.json").read_bytes() == raw


def test_corrupt_boundary_recovers_from_native_checkpoint(tmp_path):
    saved_native_checkpoint(tmp_path / "resume-0.ckpt", completed=4)
    boundary = tmp_path / "resume-0.json"
    boundary.write_bytes(b"\0" * 20)
    with pytest.raises(recovery.RecoveryRequired):
        read_json(boundary)
    recovery.retry(boundary)
    assert read_json(boundary)["completed_epoch"] == 4
    assert read_json(boundary)["restart_epoch"] == 5
    assert read_json(boundary)["adam_step"] == 40
    assert next(tmp_path.glob("resume-0.json.corrupt-*")).read_bytes() == b"\0" * 20


def test_worker_entrypoint_does_not_overwrite_unrecoverable_progress(workspace, monkeypatch):
    from paranam import __main__

    ready(workspace)
    job = training.make_job(workspace)
    raw = b"unrecoverable progress"
    (job / "progress.json").write_bytes(raw)
    (job / "progress.json.bak").unlink(missing_ok=True)
    monkeypatch.setattr("sys.argv", ["paranam", "--train-worker", str(job)])
    assert __main__.main() == 1
    assert (job / "progress.json").read_bytes() == raw
    assert not (job / "resume-0.ckpt").exists()


def test_registration_does_not_deserialize_checkpoints(workspace, tmp_path, monkeypatch):
    ready(workspace)
    job = training.make_job(workspace)
    saved_checkpoint(job / "resume-0.ckpt")
    (job / "progress.json").unlink()

    def forbidden(*args, **kwargs):
        pytest.fail("Passive metadata read attempted to deserialize a checkpoint")

    monkeypatch.setattr(torch, "load", forbidden)
    monkeypatch.setattr(recovery, "load_recovery_checkpoint", forbidden)
    store = TrainingQueue(tmp_path / "security-queue")
    store.register_legacy(workspace)
    assert store.entries()
    assert store.entries()[0]["state"] == "interrupted"
    assert training.job_progress(job)["recovery_required"]
    assert not (job / "progress.json").exists()


def test_recovery_loader_rejects_legacy_torch(tmp_path, monkeypatch):
    path = tmp_path / "resume.ckpt"
    torch.save({"weight": torch.ones(1)}, path)
    monkeypatch.setattr(torch, "__version__", "2.2.2")
    monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("Unsafe runtime used"))
    with pytest.raises(recovery.RecoveryRequired, match="2.10"):
        recovery.load_recovery_checkpoint(tmp_path / "resume.ckpt")


def test_recovery_loader_never_falls_back_to_unrestricted_pickle(tmp_path, monkeypatch):
    path = tmp_path / "resume.ckpt"
    torch.save({"weight": torch.ones(1)}, path)
    monkeypatch.setattr(torch, "__version__", "2.10.0")
    calls = []

    def reject(*args, **kwargs):
        calls.append(kwargs)
        raise ValueError("unsupported checkpoint")

    monkeypatch.setattr(torch, "load", reject)
    with pytest.raises(ValueError):
        recovery.load_recovery_checkpoint(tmp_path / "resume.ckpt")
    assert calls == [{"map_location": "cpu", "weights_only": True}]
