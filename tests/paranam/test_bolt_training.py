"""Bolt is an external program: most tests use a small stand-in, the last one the real one when it is installed."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from paranam import bolt_training
from paranam.fast_cpu_prepare import build_template
from paranam.fast_cpu_training import read, save

STAND_IN = '''
import json, sys
from pathlib import Path
command, job = sys.argv[1], Path(sys.argv[2])
plan = json.loads((job / "plan.json").read_text())
if command == "check":
    print(json.dumps(dict(ok=not plan["problems"], problems=plan["problems"])))
    sys.exit(3 if plan["problems"] else 0)
(job / "arguments.json").write_text(json.dumps(sys.argv[1:]))
print("epoch 1: trained", flush=True)
progress = json.loads((job / "progress.json").read_text())
progress.update(status=plan["status"], completed_epoch=1, best_esr=.02, esr_history=[dict(epoch=1, full=.02, lite=.03)])
if plan["status"] == "failed":
    progress["error"] = "out of memory"
else:
    model = json.loads((job / "fast-cpu-template.json").read_text())["model"]
    model["metadata"] = dict(name="Fuzz", training=dict(epoch=1, validation_esr_full=.02, validation_esr_lite=.03))
    (job / "member-0").mkdir(exist_ok=True)
    (job / "member-0" / "model_parametric.pnam").write_text(json.dumps(model))
(job / "progress.json").write_text(json.dumps(progress))
sys.exit(1 if plan["status"] == "failed" else 0)
'''


def make_job(root, **learning):
    import soundfile as sf
    from paranam.recipes import training_preset

    x = np.random.default_rng(1).normal(0, .1, 6346 + 4 * 8192).astype("float32")
    sf.write(root / "x.wav", x, 48000, subtype="FLOAT")
    sf.write(root / "y.wav", np.tanh(3 * x), 48000, subtype="FLOAT")
    config = dict(params=[dict(name="Drive", min=0, max=10, default=5)], head_scale=.01,
                  hypernet=dict(hidden_sizes=[8], mode="low_rank", rank=2))
    options = dict(training_preset("HyperA2"), ny=8192, checkpoint_method="validation", snr_weighted_loss_normalization=False)
    model = dict(net=dict(name="HyperA2", config=config), optimizer={"class": "Adam"}, metadata=dict(name="Fuzz"),
                 loss=dict(mrstft_weight=.0005, training_recipe="a2"))
    template = build_template(model, {}, 48000)
    template.update(parametric_recipe_version=1, native_recipe_version=2)
    row = dict(x_path="x.wav", y_path="y.wav", params=dict(Drive=2.5))
    job = root / "job"
    save(job / "spec.json", dict(
        project=str(root), model=model, learning=dict(waveform_loss="mse", trainer=dict(gradient_clip_val=1), **learning),
        data={key: [row] for key in ("train", "validation", "train_evaluation")},
        preferences=dict(device="bolt", batch_size=2, epochs=2, advanced_training=options)))
    save(job / "fast-cpu-template.json", template)
    return job


@pytest.fixture
def stand_in(tmp_path, monkeypatch):
    script = tmp_path / "bolt.py"
    script.write_text(STAND_IN, encoding="utf-8")
    if sys.platform == "win32":
        program = tmp_path / "bolt.cmd"
        program.write_text(f'@"{sys.executable}" "{script}" %*\n@exit /b %ERRORLEVEL%\n', encoding="utf-8")
    else:
        program = tmp_path / "bolt"
        program.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{script}" "$@"\n', encoding="utf-8")
        program.chmod(0o755)
    monkeypatch.setenv("PARANAM_BOLT", str(program))

    def prepare(status="completed", problems=()):
        job = make_job(tmp_path)
        save(job / "plan.json", dict(status=status, problems=list(problems)))
        return job
    return prepare


def test_completed_run_is_published_like_the_native_engines(stand_in, capsys):
    job = stand_in()
    save(job / "epoch-target.json", dict(epochs=7))  # changed from the queue before the start
    bolt_training.run(job)
    progress = read(job / "progress.json")
    export = read(Path(progress["export"]))
    assert progress["status"] == "completed" and progress["exports"] == [progress["export"]]
    assert Path(progress["export"]).name == "Fuzz.pnam"
    assert {"date", "loudness", "gain"} <= export["metadata"].keys()
    assert export["metadata"]["training"]["backend"] == "Bolt"
    assert read(job / "arguments.json")[-2:] == ["--epochs", "7"]
    assert "epoch 1: trained" in capsys.readouterr().out


def test_pause_keeps_the_state_and_exports_nothing(stand_in):
    job = stand_in("paused")
    bolt_training.run(job)
    progress = read(job / "progress.json")
    assert progress["status"] == "paused" and "export" not in progress


def test_errors_reach_the_user(stand_in):
    with pytest.raises(RuntimeError, match="out of memory"):
        bolt_training.run(stand_in("failed"))
    job = stand_in(problems=["only Adam", "snr"])
    (job / "arguments.json").unlink()
    with pytest.raises(ValueError, match="cannot train this job: only Adam; snr"):
        bolt_training.run(job)
    assert not (job / "arguments.json").exists()  # never started


def test_settings_bolt_would_ignore_are_refused(stand_in):
    job = stand_in()
    spec = read(job / "spec.json")
    assert bolt_training.unsupported(spec) == []
    spec["model"]["loss"].update(mrstft_weight=None, mrstft_floor_dbfs=-90.0, training_recipe="legacy")
    spec["preferences"]["advanced_training"].update(a2_activation="SiLU", deterministic_training=True)
    save(job / "spec.json", spec)
    with pytest.raises(ValueError, match="does not support training without MRSTFT, the MRSTFT soft floor, .*deterministic"):
        bolt_training.run(job)
    assert not (job / "arguments.json").exists()


def test_static_models_are_refused_when_queued(workspace, stand_in, tmp_path):
    from paranam.queue_controller import QueueController
    from tests.paranam.test_queue import small_ready
    small_ready(workspace, "static")
    workspace.preferences["device"] = "bolt"
    workspace.save()
    with pytest.raises(ValueError, match="does not support static models"):
        QueueController(tmp_path / "queue").store.add(workspace)


def test_missing_program(tmp_path, monkeypatch):
    monkeypatch.setenv("PARANAM_BOLT", str(tmp_path / "nowhere"))
    assert not bolt_training.available()
    with pytest.raises(RuntimeError, match="PARANAM_BOLT"):
        bolt_training.run(make_job(tmp_path))


def test_switching_is_offered_only_before_training(stand_in, tmp_path):
    from paranam.device_transfer import switch_options
    job = stand_in()
    entry = dict(id="a", job=str(job), device="cpu", state="queued")
    assert "bolt" in switch_options(entry)
    assert "bolt" not in switch_options(dict(entry, state="running"))
    assert switch_options(dict(entry, device="bolt"))
    (job / bolt_training.CHECKPOINT).write_bytes(b"state")
    assert switch_options(dict(entry, device="bolt", state="paused")) == []


def test_menu_lists_bolt_and_explains_when_it_is_missing(window, workspace, tmp_path, monkeypatch):
    index = window.accelerator.findData("bolt")
    item = window.accelerator.model().item(index)
    monkeypatch.setenv("PARANAM_BOLT", str(tmp_path / "nowhere"))
    window._refresh_local_training_devices()
    assert not item.isEnabled() and "PARANAM_BOLT" in item.toolTip()
    monkeypatch.setenv("PARANAM_BOLT", sys.executable)
    window._refresh_local_training_devices()
    assert item.isEnabled()


@pytest.mark.skipif(not os.environ.get("PARANAM_TEST_BOLT"), reason="PARANAM_TEST_BOLT = path of the real Bolt; needs Vulkan")
def test_real_program_trains_resumes_and_exports(tmp_path, monkeypatch):
    from nam.models._from_nam import init_from_nam
    monkeypatch.setenv("PARANAM_BOLT", os.environ["PARANAM_TEST_BOLT"])
    job = make_job(tmp_path)
    bolt_training.run(job)
    first = read(job / "progress.json")
    assert first["status"] == "completed" and first["completed_epoch"] == 2
    save(job / "epoch-target.json", dict(epochs=4))
    bolt_training.run(job)
    progress = read(job / "progress.json")
    assert progress["completed_epoch"] == 4 and len(progress["esr_history"]) == 4
    export = json.loads(Path(progress["export"]).read_text(encoding="utf-8"))
    assert export["metadata"]["training"]["backend"] == "Bolt"
    assert {"loudness", "gain"} <= export["metadata"].keys()
    init_from_nam(export)


@pytest.mark.skipif(not os.environ.get("PARANAM_TEST_BOLT"), reason="PARANAM_TEST_BOLT = path of the real Bolt; needs Vulkan")
def test_real_program_from_the_queue_pauses_and_resumes(workspace, tmp_path, qapp, monkeypatch):
    """The whole path: queued instance, separate worker process, pause from the queue, resume, export."""
    import time
    from paranam.queue_controller import QueueController
    from paranam.workspace import Workspace
    import soundfile as sf
    from nam.data import np_to_wav
    from paranam.workspace import new_project_training_defaults
    from tests.paranam.test_queue import small_ready

    monkeypatch.setenv("PARANAM_BOLT", os.environ["PARANAM_TEST_BOLT"])
    small_ready(workspace)
    x = np.random.default_rng(1).normal(0, .1, 48000 * 60).astype("float32")
    np_to_wav(x, workspace.directory / workspace.project.train_input, rate=48000)
    for capture in workspace.project.entries:  # validations have their own input signal, already written with the plan
        signal = sf.read(workspace.directory / workspace.project.input_for_split(capture.split), dtype="float32")[0]
        np_to_wav(np.tanh(3 * signal), workspace.directory / capture.y_path, rate=48000)
    for window in (workspace.project.train_window, workspace.project.validation_window):
        window.start_seconds, window.stop_seconds, window.ny = 0, None, 8192
    workspace.preferences.update(device="bolt", epochs=400, batch_size=2,
                                 advanced_parametric=new_project_training_defaults("parametric")[1])
    workspace.save()
    controller = QueueController(tmp_path / "queue")
    entry = controller.store.add(workspace)
    job = Path(entry["job"])

    def wait(condition, seconds=60):
        limit = time.monotonic() + seconds
        while not condition():
            assert time.monotonic() < limit, (job / "worker.log").read_text(encoding="utf-8")[-2000:]
            qapp.processEvents()
            time.sleep(.02)

    def state():
        return controller.store.get(entry["id"])["state"]

    controller.start()
    wait(lambda: (read(job / "progress.json", {}).get("completed_epoch") or 0) >= 1 or state() == "failed")
    assert state() == "running", (job / "worker.log").read_text(encoding="utf-8")[-1500:]
    assert controller.is_local_active(entry["id"])
    controller.pause(entry["id"])
    wait(lambda: not controller.is_active(entry["id"]))
    done = read(job / "progress.json")["completed_epoch"]
    assert state() == "paused" and 1 <= done < 400
    save(job / "epoch-target.json", dict(epochs=done + 2))
    controller.store.prepare_resume(entry["id"])
    controller.start()
    wait(lambda: state() in ("completed", "failed"))
    progress = read(job / "progress.json")
    assert state() == "completed" and progress["completed_epoch"] == done + 2
    assert Path(progress["export"]).is_file()
