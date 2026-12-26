from pathlib import Path
import time
import zipfile

import pytest
import torch
from paranam.safe_checkpoint import load_checkpoint, save_checkpoint

from nam.capture.project import atomic_write_json
from paranam import training
from paranam.device_transfer import write_local_checkpoint, restore_colab_checkpoint
from paranam.queue_controller import QueueController
from paranam.workspace import Workspace, read_json
from tests.paranam.test_queue import small_ready


def native_checkpoint(path, epoch=1):
    """A cpugrad resume checkpoint, as every device writes now."""
    import json

    import numpy as np

    state = dict(epoch=epoch, step=10, schedule_step=10, best=0.1, lite_best=0.2,
                 history=json.dumps([dict(epoch=epoch, full=0.1, lite=0.2,
                                          train_full=0.05, train_lite=0.1)]),
                 frontier=json.dumps({"full": [], "lite": []}), normalization=1.0,
                 w0=np.ones(3, np.float32), m0=np.zeros(3, np.float32),
                 v0=np.zeros(3, np.float32))
    with open(path, "wb") as stream:
        np.savez(stream, **state)


def test_switch_running_job_waits_for_worker_exit(workspace, tmp_path, qapp, monkeypatch):
    small_ready(workspace)
    controller = QueueController(tmp_path / "queue")
    entry = controller.store.add(workspace)
    identifier = entry["id"]
    job = Path(entry["job"])
    old = read_json(job / "spec.json")
    controller.local_ids["cpu"] = identifier
    controller.store.update(identifier, state="running")
    controller.enabled = True
    monkeypatch.setattr(controller, "tick", lambda: None)
    controller.switch_device(identifier, "cpu")
    assert controller.store.get(identifier)["state"] == "pausing"
    assert read_json(job / "command.json") == {"action": "switch_device"}
    assert read_json(job / "spec.json") == old
    atomic_write_json(job / "progress.json", {"status": "paused", "completed_epoch": 1})
    controller._finish_local("cpu", 0, identifier)
    updated = controller.store.get(identifier)
    assert updated["state"] == "queued" and updated["device"] == "cpu"
    assert not updated["switch_device"]
    assert controller.active_id is None
    assert read_json(job / "spec.json")["preferences"]["device"] == "cpu"
    assert read_json(job / "spec.json")["data"] == old["data"]
    assert read_json(job / "spec.json")["model"] == old["model"]
    assert training.job_progress(job)["completed_epoch"] == 1
    assert read_json(job / "command.json") == {}


def test_paused_switch_stays_paused_and_preserves_checkpoint(workspace, tmp_path):
    small_ready(workspace)
    controller = QueueController(tmp_path / "queue")
    entry = controller.store.add(workspace)
    job = Path(entry["job"])
    checkpoint = job / "resume-0.ckpt"
    native_checkpoint(checkpoint)
    old = checkpoint.read_bytes()
    controller.store.update(entry["id"], state="paused")
    controller.store.switch_device(entry["id"], "gpu")
    assert controller.store.get(entry["id"])["state"] == "paused"
    assert read_json(job / "spec.json")["learning"]["trainer"]["accelerator"] == "gpu"
    assert checkpoint.read_bytes() == old
    controller.store.switch_device(entry["id"], "cpu")
    assert checkpoint.read_bytes() == old
    assert controller.store.get(entry["id"])["device"] == "cpu"


def test_portable_checkpoint_rebases_best_paths_and_keeps_optimizer(tmp_path):
    from paranam.colab_backend import CHECKPOINT, _checkpoint_entries
    original = tmp_path / "original"
    original.mkdir()
    models = tmp_path / "original-models"
    models.mkdir()
    identifier = "a" * 32
    atomic_write_json(original / "instance.json", {"id": identifier})
    atomic_write_json(original / "progress.json", {"status": "paused", "completed_epoch": 3,
                     "exports": [str(models / "first.nam")]})
    atomic_write_json(original / "resume-0.json", {"completed_epoch": 3})
    (original / "member-0").mkdir()
    best = original / "member-0" / "best.ckpt"
    state = {"epoch": 2, "state_dict": {"weight": torch.arange(5.)},
             "optimizer_states": [{"state": {0: {"exp_avg": torch.ones(5)}}}],
             "callbacks": {"best": {"dirpath": str(best.parent), "best_model_path": str(best),
                                   "best_k_models": {str(best): torch.tensor(.01)}}}}
    save_checkpoint(state, original / "resume-0.ckpt")
    save_checkpoint(state, best)
    atomic_write_json(models / "first.nam", {"test": 1})
    target = tmp_path / "replacement"
    (target / "remote").mkdir(parents=True)
    spec = {"models_directory": str(tmp_path / "replacement-models"), "restore_colab_checkpoint": True}
    atomic_write_json(target / "instance.json", {"id": identifier})
    write_local_checkpoint(original, {"models_directory": str(models)}, target / "remote" / CHECKPOINT)
    restore_colab_checkpoint(target, spec)
    migrated = load_checkpoint(target / "resume-0.ckpt", map_location="cpu", weights_only=True)
    assert migrated["epoch"] == 2
    assert torch.equal(migrated["state_dict"]["weight"], state["state_dict"]["weight"])
    assert torch.equal(migrated["optimizer_states"][0]["state"][0]["exp_avg"], torch.ones(5))
    new_best = str(target / "member-0" / "best.ckpt")
    assert migrated["callbacks"]["best"]["best_model_path"] == new_best
    assert new_best in migrated["callbacks"]["best"]["best_k_models"]
    assert Path(new_best).is_file()
    assert read_json(target / "resume-0.json")["completed_epoch"] == 3
    assert training.job_progress(target)["exports"] == [str(tmp_path / "replacement-models" / "first.nam")]
    assert read_json(tmp_path / "replacement-models" / "first.nam") == {"test": 1}
    assert not read_json(target / "spec.json").get("restore_colab_checkpoint")
    with zipfile.ZipFile(target / "remote" / CHECKPOINT) as archive:
        assert "resume-0.ckpt" in _checkpoint_entries(archive, identifier)


def test_real_epoch_switch_checkpoint_and_resume(workspace, tmp_path, monkeypatch):
    from nam.train.parametric import _ParametricLightningModule
    small_ready(workspace)
    workspace.preferences["epochs"] = 3
    workspace.save()
    controller = QueueController(tmp_path / "queue")
    entry = controller.store.add(workspace)
    job = Path(entry["job"])
    spec = read_json(job / "spec.json")
    spec["learning"]["trainer"].update(limit_train_batches=2, limit_val_batches=1)
    spec["data"]["common"]["require_input_pre_silence"] = None
    frozen = Workspace(Path(spec["project"]))
    for split in ("train", "train_evaluation", "validation"):
        for item in spec["data"][split]:
            item.update(start_seconds=0, stop_seconds=None,
                        x_path=frozen.project.train_input,
                        y_path=frozen.project.entries[0].y_path)
    spec["model"]["net"]["config"]["hypernet"]["hidden_sizes"] = [4]
    atomic_write_json(job / "spec.json", spec)
    original = _ParametricLightningModule.training_step
    requested = []

    def step(module, batch, batch_idx):
        output = original(module, batch, batch_idx)
        if not requested:
            requested.append(True)
            training.command(job, "switch_device")
        return output

    monkeypatch.setattr(_ParametricLightningModule, "training_step", step)
    monkeypatch.chdir(frozen.directory)
    training.run_job(job)
    assert requested
    assert training.job_progress(job)["status"] == "paused"
    assert read_json(job / "resume-0.json")["completed_epoch"] == 1
    controller.store.update(entry["id"], state="paused")
    controller.store.switch_device(entry["id"], "auto")
    # Exercise a real Lightning checkpoint's portability, not a fake pickle.
    from paranam.colab_backend import CHECKPOINT
    remote = job / "remote"
    remote.mkdir(exist_ok=True)
    spec = read_json(job / "spec.json")
    write_local_checkpoint(job, spec, remote / CHECKPOINT)
    spec["restore_colab_checkpoint"] = True
    atomic_write_json(job / "spec.json", spec)
    monkeypatch.setenv("PARANAM_FORCE_CPU", "1")
    training.run_job(job)
    assert training.job_progress(job)["status"] == "completed"
    assert read_json(job / "resume-0.json")["completed_epoch"] == 3


def test_expand_static_batch_and_completion_columns(window, workspace):
    workspace.preferences["capture_type"] = "static"
    workspace.generate_plan()
    workspace.add_static_capture("Lead")
    small_ready(workspace, "static")
    window._attach(workspace)
    store = window.queue_controller.store
    entry = store.add(workspace)
    job = Path(entry["job"])
    stamp = time.time() - 10
    progress = training.job_progress(job)
    progress.update(status="running", member=1, epoch=1, completed_members=[0],
                    member_results={"0": {"completed_at": stamp, "completed_epoch": 2,
                                          "best_esr": .12345}})
    atomic_write_json(job / "progress.json", progress)
    store.update(entry["id"], state="running")
    window.refresh_queue()
    table = window.queue_table
    assert table.rowCount() == 1
    assert table.horizontalHeaderItem(7).text() == "Created"
    assert table.horizontalHeaderItem(8).text() == "Completed"
    assert table.item(0, 8).text() == "1/2"
    assert table.item(0, 5).text() == table.item(0, 6).text() == ""
    window.toggle_static_queue_batch(table.item(0, 0))
    assert table.rowCount() == 3
    assert table.item(1, 4).text() == "Completed"
    assert table.item(1, 8).text() == window._queue_date(stamp)
    assert "Lead" in table.item(2, 0).text()
    assert table.item(2, 8).text() == "-"
    window.toggle_static_queue_batch(table.item(0, 0))
    assert table.rowCount() == 1
    progress.update(status="completed", completed_at=stamp, completed_members=[0, 1])
    atomic_write_json(job / "progress.json", progress)
    store.update(entry["id"], state="completed")
    window.refresh_queue()
    assert table.item(0, 8).text() == window._queue_date(stamp)
    assert store.get(entry["id"])["completed_at"] == stamp
    # Extending the batch clears its previous completion records.
    progress.update(status="queued", completed_members=[], member_results={},
                    completed_at=None, member=0, epoch=0)
    atomic_write_json(job / "progress.json", progress)
    store.update(entry["id"], state="queued")
    window.refresh_queue()
    assert table.item(0, 8).text() == "0/2"


@pytest.mark.parametrize("state", ["queued", "paused", "stopped", "failed", "interrupted"])
def test_unstarted_switch_to_kaggle_and_back(workspace, tmp_path, state):
    small_ready(workspace)
    controller = QueueController(tmp_path / "queue")
    entry = controller.store.add(workspace)
    job = Path(entry["job"])
    controller.store.update(entry["id"], state=state)
    controller.store.switch_device(entry["id"], "kaggle", kaggle_username="test-user")
    assert controller.store.get(entry["id"])["state"] == state
    assert read_json(job / "spec.json")["preferences"]["device"] == "kaggle"
    assert read_json(job / "instance.json")["kaggle_username"] == "test-user"
    controller.store.switch_device(entry["id"], "cpu")
    assert controller.store.get(entry["id"])["state"] == state
    assert read_json(job / "spec.json")["preferences"]["device"] == "cpu"


def test_completed_switch_keeps_state_and_timestamp(workspace, tmp_path):
    small_ready(workspace)
    store = QueueController(tmp_path / "queue").store
    entry = store.add(workspace)
    job = Path(entry["job"])
    stamp = time.time() - 10
    atomic_write_json(job / "progress.json", {"status": "completed", "epoch": 1,
                                             "member": 0, "completed_epoch": 1, "completed_at": stamp})
    store.update(entry["id"], state="completed")
    store.switch_device(entry["id"], "auto")
    assert store.get(entry["id"])["state"] == "completed"
    assert store.get(entry["id"])["completed_at"] == stamp
    assert training.job_progress(job)["completed_at"] == stamp


def test_native_template_switch_before_training(workspace, tmp_path, monkeypatch):
    from paranam import fast_cpu_prepare, fast_cpu_model
    small_ready(workspace)
    store = QueueController(tmp_path / "queue").store
    entry = store.add(workspace)
    job = Path(entry["job"])
    monkeypatch.setattr(fast_cpu_model, "available", lambda: True)
    monkeypatch.setattr(fast_cpu_prepare, "build_template", lambda *a, **k: {
        "model": {}, "shapes": [], "layout": []
    })
    # The preparation also applies control display indices; use a stub template
    # here to test routing independently of the platform's native library.
    monkeypatch.setattr("nam.capture.export.apply_model_display_indices", lambda *a, **k: None)
    store.switch_device(entry["id"], "cpu")
    assert read_json(job / "fast-cpu-template.json")["native_recipe_version"] == 2
    assert store.get(entry["id"])["state"] == "queued"
    assert read_json(job / "spec.json")["preferences"]["device"] == "cpu"
    store.switch_device(entry["id"], "cpu")
    assert read_json(job / "spec.json")["preferences"]["device"] == "cpu"


def test_kaggle_bundle_contains_local_checkpoint(workspace, tmp_path):
    from paranam.remote_training import prepare
    small_ready(workspace)
    store = QueueController(tmp_path / "queue").store
    entry = store.add(workspace)
    job = Path(entry["job"])
    native_checkpoint(job / "resume-0.ckpt")
    atomic_write_json(job / "resume-0.json", {"completed_epoch": 1})
    atomic_write_json(job / "progress.json", {"status": "paused", "epoch": 1,
                                             "member": 0, "completed_epoch": 1})
    store.update(entry["id"], state="paused")
    store.switch_device(entry["id"], "kaggle", kaggle_username="test-user")
    with zipfile.ZipFile(prepare(job, flat_source=True)) as bundle:
        import json
        assert "resume-0.ckpt" in bundle.namelist()
        assert "transfer-paths.json" in bundle.namelist()
        spec = json.loads(bundle.read("spec.json"))
        assert not spec.get("transfer_local_state")
        assert not spec.get("restore_colab_checkpoint")


def test_kaggle_completed_checkpoint_switches_back_to_cpu(workspace, tmp_path):
    from paranam.remote_training import KAGGLE_CHECKPOINT
    from paranam.device_transfer import switch_options
    small_ready(workspace)
    store = QueueController(tmp_path / "queue").store
    entry = store.add(workspace)
    job = Path(entry["job"])
    store.switch_device(entry["id"], "kaggle", kaggle_username="test-user")
    spec = read_json(job / "spec.json")
    stamp = time.time() - 10
    atomic_write_json(job / "progress.json", {"status": "completed", "member": 0,
                      "epoch": 1, "completed_epoch": 1, "completed_at": stamp})
    native_checkpoint(job / "resume-0.ckpt")
    atomic_write_json(job / "resume-0.json", {"completed_epoch": 1})
    write_local_checkpoint(job, spec, job / "remote" / KAGGLE_CHECKPOINT)
    atomic_write_json(job / "remote.json", {"submitted": True, "kernel_requested": True,
                                           "completed_checkpoint_downloaded": True})
    store.update(entry["id"], state="completed")
    assert "cpu" in switch_options(store.get(entry["id"]))
    store.switch_device(entry["id"], "cpu")
    assert store.get(entry["id"])["state"] == "completed"
    assert store.get(entry["id"])["completed_at"] == stamp
    assert read_json(job / "spec.json")["restore_colab_checkpoint"]
    assert (job / "remote" / "colab-checkpoint.zip").is_file()


def test_automatic_selects_native_for_fresh_job(workspace, tmp_path, monkeypatch):
    from paranam import fast_cpu_prepare, fast_cpu_model
    from paranam.device_transfer import automatic_cpu_fallback
    small_ready(workspace)
    workspace.preferences["device"] = "auto"
    workspace.save()
    store = QueueController(tmp_path / "queue").store
    entry = store.add(workspace)
    monkeypatch.setattr(fast_cpu_model, "available", lambda: True)
    monkeypatch.setattr(fast_cpu_prepare, "prepare_switch_template", lambda *args, **kwargs: None)
    selected = automatic_cpu_fallback(store, entry)
    assert selected["device"] == "cpu"
    assert selected["state"] == "queued"
    assert selected["id"] == entry["id"]
    assert workspace.preferences["device"] == "auto"


def test_automatic_preserves_existing_torch_checkpoint(workspace, tmp_path, monkeypatch):
    from paranam import fast_cpu_model, fast_cpu_prepare
    from paranam.device_transfer import automatic_cpu_fallback
    small_ready(workspace)
    workspace.preferences["device"] = "auto"
    workspace.save()
    store = QueueController(tmp_path / "queue").store
    entry = store.add(workspace)
    job = Path(entry["job"])
    save_checkpoint({"epoch": 0, "state_dict": {"weight": torch.ones(3)}}, job / "resume-0.ckpt")
    before = (job / "resume-0.ckpt").read_bytes()
    monkeypatch.setattr(fast_cpu_model, "available", lambda: True)
    monkeypatch.setattr(fast_cpu_prepare, "prepare_switch_template", lambda *args, **kwargs: None)
    assert automatic_cpu_fallback(store, entry)["device"] == "auto"
    assert (job / "resume-0.ckpt").read_bytes() == before


def test_gpu_startup_failure_requeues_automatic_on_cpu(workspace, tmp_path, monkeypatch):
    small_ready(workspace)
    workspace.preferences["device"] = "auto"
    workspace.save()
    controller = QueueController(tmp_path / "queue")
    entry = controller.store.add(workspace)
    controller.store.update(entry["id"], state="starting")
    controller.local_ids["gpu"] = entry["id"]
    controller.enabled = True
    monkeypatch.setattr(controller, "_auto_has_gpu", lambda: True)
    controller._finish_local("gpu", 75, entry["id"])
    updated = controller.store.get(entry["id"])
    assert updated["state"] == "queued"
    assert updated["automatic_gpu_unavailable"]
    assert controller.local_ids["gpu"] is None
    assert controller._local_slot(updated) == "cpu"



def test_queue_state_colors_match_batch_and_parent(window):
    expected = {"running": "#00ff00", "queued": "#f0f0f0", "paused": "#92979d",
                "failed": "#ff0000", "stopped": "#ffa500", "completed": "#00ffff"}
    for state, color in expected.items():
        assert window._queue_state_color(state).name() == color



def test_automatic_gpu_is_first_and_falls_back_to_cpu(workspace, tmp_path, monkeypatch):
    from paranam import fast_cpu_options
    from paranam import fast_cpu_model, fast_cpu_prepare, vulkan_model
    from paranam.device_transfer import automatic_vulkan_fallback
    small_ready(workspace)
    workspace.preferences["device"] = "auto"
    workspace.save()
    controller = QueueController(tmp_path / "queue")
    entry = controller.store.add(workspace)
    identifier = entry["id"]
    monkeypatch.setattr(vulkan_model, "training_device_available", lambda: True)
    monkeypatch.setattr(fast_cpu_model, "available", lambda: True)
    monkeypatch.setattr(fast_cpu_prepare, "prepare_switch_template", lambda *args, **kwargs: None)
    monkeypatch.setattr(controller, "_auto_has_gpu", lambda: True)
    monkeypatch.setattr(fast_cpu_options, "_automatic_gpu_name", lambda: "Test GPU")
    assert controller._local_slot(entry) == "gpu"
    selected = automatic_vulkan_fallback(controller.store, entry)
    assert selected["device"] == "gpu" and selected["automatic_vulkan_selected"]
    controller.store.update(identifier, state="starting")
    controller.local_ids["gpu"] = identifier
    controller.enabled = True
    controller._finish_local("gpu", 76, identifier)
    updated = controller.store.get(identifier)
    assert updated["device"] == "cpu" and updated["state"] == "queued"
    assert updated["automatic_vulkan_unavailable"] and not updated["automatic_vulkan_selected"]
    assert controller._local_slot(updated) == "cpu"
    assert not controller._auto_can_try_vulkan(updated)
    monkeypatch.setattr(controller, "_auto_has_gpu", lambda: False)
    assert controller._local_slot(updated) == "cpu"
    assert workspace.preferences["device"] == "auto"


def test_automatic_vulkan_skips_incompatible_checkpoint(workspace, tmp_path, monkeypatch):
    from paranam import fast_cpu_model, fast_cpu_prepare, vulkan_model
    from paranam.device_transfer import automatic_vulkan_fallback
    small_ready(workspace)
    workspace.preferences["device"] = "auto"
    workspace.save()
    controller = QueueController(tmp_path / "queue")
    entry = controller.store.add(workspace)
    monkeypatch.setattr(vulkan_model, "training_device_available", lambda: True)
    monkeypatch.setattr(fast_cpu_model, "available", lambda: True)
    def incompatible(*args, **kwargs):
        raise ValueError("Incompatible checkpoint")
    monkeypatch.setattr(fast_cpu_prepare, "prepare_switch_template", incompatible)
    # A queued cpugrad job already carries its template, so preparation is
    # only attempted for a legacy job without one; simulate that job.
    (Path(entry["job"]) / "fast-cpu-template.json").unlink()
    selected = automatic_vulkan_fallback(controller.store, entry)
    assert selected["device"] == "auto" and selected["automatic_vulkan_unavailable"]
