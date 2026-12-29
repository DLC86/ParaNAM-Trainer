"""Bolt is a separate program: most tests use a small stand-in, the last ones the real one (PARANAM_TEST_BOLT)."""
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
import json, os, sys
from pathlib import Path
command, job = sys.argv[1], Path(sys.argv[2])
plan = json.loads(next(p for p in (job / "plan.json", job.parent / "plan.json") if p.exists()).read_text())
if command == "check":
    print(json.dumps(dict(ok=not plan["problems"], problems=plan["problems"])))
    sys.exit(3 if plan["problems"] else 0)
(job / "arguments.json").write_text(json.dumps(sys.argv[1:]))
if plan["status"] == "no card" and "cpu" not in sys.argv:
    print("no usable graphics card", flush=True)
    sys.exit(4)
if plan["status"] == "no card":
    (job / "threads").write_text(os.environ.get("BOLT_THREADS", ""))
    plan["status"] = "completed"
print("epoch 1: trained", flush=True)
saved = job / "progress.json"
progress = json.loads(saved.read_text()) if saved.exists() else {}
progress.update(status=plan["status"], completed_epoch=int(sys.argv[-1]), best_esr=.02, esr_history=[dict(epoch=1, full=.02, lite=.03)])
if plan["status"] == "failed":
    progress["error"] = "out of memory"
else:
    model = json.loads((job / "fast-cpu-template.json").read_text())["model"]
    model["metadata"].update(name="Fuzz", training=dict(epoch=1, validation_esr_full=.02, validation_esr_lite=.03))
    (job / "member-0").mkdir(exist_ok=True)
    static = model["architecture"] == "SlimmableContainer"
    (job / "member-0" / ("model.nam" if static else "model_parametric.pnam")).write_text(json.dumps(model))
    (job / "resume-0.json").write_text(json.dumps(dict(completed_epoch=int(sys.argv[-1]))))
    (job / "pnam-resume.bin").write_bytes(b"opaque checkpoint")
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
        data={"type": "parametric", **{key: [row] for key in ("train", "validation", "train_evaluation")}},
        preferences=dict(device="gpu", batch_size=2, epochs=2, advanced_training=options)))
    save(job / "fast-cpu-template.json", template)
    return job


def make_static_job(root, names=("Clean", "Crunch"), ny=8192, epochs=2):
    import soundfile as sf
    from nam.train.core import _get_packed_model_config

    x = np.random.default_rng(1).normal(0, .1, 6346 + 4 * ny).astype("float32")
    sf.write(root / "x.wav", x, 48000, subtype="FLOAT")
    captures, rows = [], []
    for i, name in enumerate(names):
        sf.write(root / f"y{i}.wav", np.tanh((2 + 3 * i) * x) * (.2 + .3 * i), 48000, subtype="FLOAT")
        captures.append(dict(id=f"c{i}", name=name, metadata=dict(gear_model=f"Amp {i}")))
        rows.append(dict(x_path="x.wav", y_path=f"y{i}.wav"))
    model = _get_packed_model_config()
    model["net"]["config"]["sample_rate"] = 48000
    template = build_template(model, dict(modeled_by="me"), 48000, seed=0)
    template.update(native_recipe_version=2, capture_paths={f"c{i}": [f"y{i}.wav"] for i in range(len(names))})
    job = root / "job"
    save(job / "spec.json", dict(
        project=str(root), model=model, static_captures=captures, data=dict(train=rows, validation=rows),
        learning=dict(seed=0, trainer={}, waveform_loss="segment_esr"),
        preferences=dict(device="gpu", batch_size=2, epochs=epochs, advanced_training=dict(ny=ny, learning_rate=.004))))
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

    def prepare(status="completed", problems=(), make=make_job):
        job = make(tmp_path)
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
    spec["preferences"].update(mode="active_learning")
    spec["preferences"]["advanced_training"].update(a2_activation="SiLU")
    save(job / "spec.json", spec)
    with pytest.raises(ValueError, match=r"does not support active learning outside a local Full \+ Lite ensemble, .*this A2 activation"):
        bolt_training.run(job)
    assert not (job / "arguments.json").exists()


def test_static_batch_trains_one_model_for_each_capture(stand_in):
    job = stand_in(make=lambda root: make_static_job(root, ("Clean", "Clean", "Crunch")))
    bolt_training.run(job)
    progress = read(job / "progress.json")
    assert progress["status"] == "completed" and progress["completed_members"] == [0, 1, 2]
    exports = [Path(path) for path in progress["exports"]]
    assert [path.name for path in exports] == ["Clean.nam", "Clean.nam", "Crunch.nam"] and len(set(exports)) == 3
    for i, path in enumerate(exports):
        metadata = read(path)["metadata"]
        assert metadata["gear_model"] == f"Amp {i}" and metadata["modeled_by"] == "me"
        assert metadata["training"]["backend"] == "Bolt" and {"loudness", "gain"} <= metadata.keys()
        part = read(job / f"bolt-{i}" / "spec.json")
        assert [row["y_path"] for row in part["data"]["train"]] == [f"y{i}.wav"]
        assert part["learning"]["waveform_loss"] == "mse"
        assert progress["member_results"][str(i)]["completed_epoch"] == 2

    save(job / "bolt-0" / "arguments.json", [])
    bolt_training.run(job)  # nothing left to do
    assert read(job / "bolt-0" / "arguments.json") == []
    save(job / "epoch-target.json", dict(epochs=5))
    bolt_training.run(job)
    assert read(job / "bolt-0" / "arguments.json")[-1] == "5"
    assert read(job / "progress.json")["status"] == "completed"


def test_static_batch_pauses_as_a_whole_or_one_capture(stand_in):
    from paranam import member_control
    job = stand_in("paused", make=make_static_job)
    save(job / "command.json", dict(action="pause"))
    bolt_training.run(job)
    assert read(job / "progress.json")["status"] == "paused"
    assert not (job / "bolt-1").exists()  # the next one does not start

    save(job / "command.json", {})
    save(job / "plan.json", dict(status="completed", problems=[]))
    member_control.write_holds(job, {"0": "paused"})
    bolt_training.run(job)
    progress = read(job / "progress.json")
    assert progress["status"] == "paused" and progress["member"] == 0 and progress["completed_members"] == [1]
    member_control.write_holds(job, {})
    bolt_training.run(job)
    assert read(job / "progress.json")["status"] == "completed"


def test_static_settings_bolt_does_not_have_are_refused(tmp_path):
    spec = read(make_static_job(tmp_path) / "spec.json")
    assert bolt_training.unsupported(spec) == []
    spec["model"]["net"]["config"]["trainable_ir_taps"] = 16
    assert bolt_training.unsupported(spec) == ["the trainable IR"]


def test_bundled_program_is_used_unless_another_is_chosen(tmp_path, monkeypatch):
    bundled, other = tmp_path / "bolt.exe", tmp_path / "other.exe"
    bundled.touch(), other.touch()
    monkeypatch.delenv("PARANAM_BOLT", raising=False)
    monkeypatch.setattr(bolt_training, "BUNDLED", bundled)
    assert bolt_training.program() == bundled
    monkeypatch.setenv("PARANAM_BOLT", str(other))
    assert bolt_training.program() == other.resolve()


def test_missing_program(tmp_path, monkeypatch):
    monkeypatch.setenv("PARANAM_BOLT", str(tmp_path / "nowhere"))
    assert not bolt_training.available()
    with pytest.raises(RuntimeError, match="PARANAM_BOLT"):
        bolt_training.run(make_job(tmp_path))


def test_what_bolt_started_can_change_device_only_on_this_computer(stand_in):
    from paranam.device_transfer import switch_options
    job = stand_in()
    entry = dict(id="a", job=str(job), device="gpu", state="queued")
    assert {"cpu", "kaggle"} <= set(switch_options(entry))
    assert switch_options(dict(entry, state="running")) == ["auto", "cpu"]
    (job / bolt_training.CHECKPOINT).write_bytes(b"state")
    assert switch_options(dict(entry, state="paused")) == ["auto", "cpu"]
    assert switch_options(dict(entry, state="paused", device="fast_cpu")) == ["auto", "gpu"]


def set_device(job, device, **options):
    spec = read(job / "spec.json")
    spec["preferences"]["device"] = device
    spec["preferences"]["advanced_training"].update(options)
    save(job / "spec.json", spec)
    return spec


@pytest.mark.parametrize("arguments, code", [([], 1), (["--automatic-vulkan"], 76)])
def test_without_a_graphics_card(stand_in, monkeypatch, arguments, code):
    from paranam.__main__ import main
    job = stand_in("no card")
    monkeypatch.setattr(sys, "argv", ["paranam", "--train-worker", str(job), *arguments])
    assert main() == code
    progress = read(job / "progress.json")
    if code == 1:
        assert progress["status"] == "failed" and "Choose the CPU device" in progress["message"]
    else:
        assert progress["status"] != "failed"  # the queue moves it to the CPU


def test_the_worker_starts_bolt_for_the_cpu(stand_in, monkeypatch):
    from paranam.__main__ import main
    job = stand_in("no card")
    set_device(job, "cpu", fast_cpu_threads=3)
    monkeypatch.setattr(sys, "argv", ["paranam", "--train-worker", str(job)])
    assert main() == 0, (job / "worker.log").read_text(encoding="utf-8")
    arguments = read(job / "arguments.json")
    assert arguments[2:4] == ["--device", "cpu"] and (job / "threads").read_text() == "3"
    assert read(job / "progress.json")["device"] == "cpu"


def test_auto_in_the_queue_goes_to_the_cpu_when_no_card_can_train(stand_in, workspace, tmp_path, qapp):
    stand_in()
    controller, entry, job, wait = queued(workspace, tmp_path, qapp, "parametric", device="auto")
    save(job / "plan.json", dict(status="no card", problems=[]))
    controller.start()
    wait(lambda: controller.store.get(entry["id"])["state"] in ("completed", "failed"))
    log = (job / "worker.log").read_text(encoding="utf-8")
    assert controller.store.get(entry["id"])["state"] == "completed", log
    assert controller.store.get(entry["id"])["device"] == "cpu" and "no usable graphics card" in log
    assert read(job / "arguments.json")[2:4] == ["--device", "cpu"]


def test_a_last_update_that_bolt_could_not_write_is_not_lost(tmp_path):
    save(tmp_path / "progress.json", dict(status="running"))
    (tmp_path / "progress.json.tmp").write_text('{"status": "completed"}')
    (tmp_path / "resume-0.json.tmp").write_text('{"completed_ep')  # killed while writing
    bolt_training.finish_writing(tmp_path)
    assert read(tmp_path / "progress.json") == dict(status="completed")
    assert not (tmp_path / "progress.json.tmp").exists() and not (tmp_path / "resume-0.json").exists()


def test_auto_is_the_gpu_unless_the_queue_gave_the_cpu(stand_in, monkeypatch, tmp_path):
    from paranam.fast_cpu_options import resolve_automatic_device
    stand_in()
    assert resolve_automatic_device() == "gpu"
    monkeypatch.setenv("PARANAM_FORCE_CPU", "1")
    assert resolve_automatic_device() == "cpu"
    monkeypatch.delenv("PARANAM_FORCE_CPU")
    monkeypatch.setenv("PARANAM_BOLT", str(tmp_path / "nowhere"))
    assert resolve_automatic_device() == "cpu"


def test_a_job_of_the_previous_engine_goes_on_with_it(stand_in):
    job = stand_in()
    spec = read(job / "spec.json")
    assert bolt_training.trains(job, spec)
    assert bolt_training.trains(job, dict(spec, preferences=dict(spec["preferences"], device="cpu")))
    assert not bolt_training.trains(job, dict(spec, preferences=dict(spec["preferences"], device="kaggle")))
    assert not bolt_training.trains(job, dict(spec, restore_colab_checkpoint=True))
    (job / "resume-0.ckpt").write_bytes(b"state")
    assert not bolt_training.trains(job, spec)


def test_the_worker_starts_bolt_for_the_gpu(stand_in, monkeypatch):
    from paranam.__main__ import main
    job = stand_in()
    monkeypatch.setattr(sys, "argv", ["paranam", "--train-worker", str(job)])
    assert main() == 0, (job / "worker.log").read_text(encoding="utf-8")
    assert read(job / "arguments.json")[0] == "train" and read(job / "progress.json")["status"] == "completed"


def test_the_best_model_is_exported_during_and_after_a_pause(stand_in, tmp_path):
    from paranam.training import export_saved_best
    job = stand_in("paused")
    spec = read(job / "spec.json")
    save(job / "export-request.json", dict(id="1", path=str(tmp_path / "now.pnam")))
    bolt_training.answer_export_request(job, spec)
    assert not (job / "export-result.json").exists()  # no model yet
    bolt_training.run(job)
    (job / bolt_training.CHECKPOINT).write_bytes(b"state")
    bolt_training.answer_export_request(job, spec)
    assert read(job / "export-result.json") == dict(id="1", ok=True, path=str(tmp_path / "now.pnam"))
    assert "loudness" in read(tmp_path / "now.pnam")["metadata"]
    export_saved_best(job, tmp_path / "later.pnam")
    assert read(tmp_path / "later.pnam")["metadata"]["training"]["intermediate"] is True


def test_menu_explains_when_bolt_is_missing(window, tmp_path, monkeypatch):
    assert window.accelerator.findData("bolt") == -1  # no engine to choose, only devices
    item = window.accelerator.model().item(window.accelerator.findData("gpu"))
    monkeypatch.setenv("PARANAM_BOLT", str(tmp_path / "nowhere"))
    window._refresh_local_training_devices()
    assert not item.isEnabled() and "PARANAM_BOLT" in item.toolTip()
    monkeypatch.setenv("PARANAM_BOLT", sys.executable)
    window._refresh_local_training_devices()
    assert item.isEnabled()


def queued(workspace, tmp_path, qapp, kind, device="gpu"):
    """A job in the queue, long enough to be interrupted."""
    import time
    from paranam.queue_controller import QueueController
    from paranam.workspace import Workspace
    import soundfile as sf
    from nam.data import np_to_wav
    from paranam.workspace import new_project_training_defaults
    from tests.paranam.test_queue import small_ready

    small_ready(workspace, kind)
    x = np.random.default_rng(1).normal(0, .1, 48000 * 60).astype("float32")
    np_to_wav(x, workspace.directory / workspace.project.train_input, rate=48000)
    for capture in workspace.project.entries:  # validations have their own input signal, already written with the plan
        signal = sf.read(workspace.directory / workspace.project.input_for_split(capture.split), dtype="float32")[0]
        np_to_wav(np.tanh(3 * signal), workspace.directory / capture.y_path, rate=48000)
    for window in (workspace.project.train_window, workspace.project.validation_window):
        window.start_seconds, window.stop_seconds, window.ny = 0, None, 8192
    workspace.preferences.update(device=device, epochs=400, batch_size=2, static_batch_size=2, static_epochs=400,
                                 **{"advanced_" + kind: new_project_training_defaults(kind)[1]})
    workspace.save()
    controller = QueueController(tmp_path / "queue")
    entry = controller.store.add(workspace)
    job = Path(entry["job"])

    def wait(condition, seconds=60):
        limit = time.monotonic() + seconds
        while not condition():
            assert time.monotonic() < limit, (job / "worker.log").read_text(encoding="utf-8")[-2000:]
            qapp.processEvents()
            controller.tick()  # in the app, a timer of the window
            time.sleep(.02)

    return controller, entry, job, wait


@pytest.mark.skipif(not os.environ.get("PARANAM_TEST_BOLT"), reason="PARANAM_TEST_BOLT = path of the real Bolt; needs Vulkan")
@pytest.mark.parametrize("make", [make_job, make_static_job])
@pytest.mark.parametrize("flavor", ["full", "lite"])
def test_real_program_trains_a_single_width(tmp_path, monkeypatch, make, flavor):
    monkeypatch.setenv("PARANAM_BOLT", os.environ["PARANAM_TEST_BOLT"])
    job = make(tmp_path)
    spec = read(job / "spec.json")
    spec["preferences"]["advanced_training"]["a2_flavor"] = flavor
    if make is make_job:
        spec["model"]["net"]["config"]["sizes"] = [flavor]
    save(job / "spec.json", spec)
    bolt_training.run(job)
    progress = read(job / "progress.json")
    for path in progress["exports"]:
        model = read(Path(path))
        training = model["metadata"].get("paranam_training") or model["metadata"]["training"]
        assert model["architecture"] in ("WaveNet", "HyperWaveNet") and "loudness" in model["metadata"]
        other = "lite" if flavor == "full" else "full"
        assert "validation_esr_" + flavor in training and "validation_esr_" + other not in training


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
def test_real_program_trains_a_static_batch(tmp_path, monkeypatch):
    import soundfile as sf
    import torch
    from nam.models._from_nam import init_from_nam
    monkeypatch.setenv("PARANAM_BOLT", os.environ["PARANAM_TEST_BOLT"])
    job = make_static_job(tmp_path, ny=2048, epochs=4)
    bolt_training.run(job)
    save(job / "epoch-target.json", dict(epochs=6))
    bolt_training.run(job)
    progress = read(job / "progress.json")
    assert progress["status"] == "completed" and progress["completed_members"] == [0, 1]
    x = torch.from_numpy(sf.read(tmp_path / "x.wav", dtype="float32")[0])
    for i, path in enumerate(progress["exports"]):
        result = progress["member_results"][str(i)]
        assert len(result["esr_history"]) == 6
        # The published file, at the level of the capture, must give the ESR that Bolt declared.
        full = read(Path(path))["config"]["submodels"][1]["model"]
        net = init_from_nam(full).eval()
        with torch.no_grad():
            y = net(x, pad_start=False).numpy()
        target = sf.read(tmp_path / f"y{i}.wav", dtype="float32")[0][-len(y):]
        assert np.sum((y - target) ** 2) / np.sum(target ** 2) == pytest.approx(result["best_esr"], rel=.01)


@pytest.mark.skipif(not os.environ.get("PARANAM_TEST_BOLT"), reason="PARANAM_TEST_BOLT = path of the real Bolt; needs Vulkan")
@pytest.mark.parametrize("make", [make_job, make_static_job])
def test_real_program_goes_from_cpu_to_gpu_and_back(tmp_path, monkeypatch, make):
    monkeypatch.setenv("PARANAM_BOLT", os.environ["PARANAM_TEST_BOLT"])
    job = make(tmp_path)
    for epochs, device in enumerate(("cpu", "gpu", "cpu"), 1):
        set_device(job, device)
        save(job / "epoch-target.json", dict(epochs=epochs))
        bolt_training.run(job)
        progress = read(job / "progress.json")
        assert progress["status"] == "completed" and progress["completed_epoch"] == epochs
        assert [row["epoch"] for row in progress["esr_history"]] == list(range(1, epochs + 1))
        assert Path(progress["export"]).is_file()


@pytest.mark.skipif(not os.environ.get("PARANAM_TEST_BOLT"), reason="PARANAM_TEST_BOLT = path of the real Bolt; needs Vulkan")
def test_real_program_changes_device_from_the_queue(workspace, tmp_path, qapp, monkeypatch):
    """Running on the GPU, the user picks the CPU: Bolt saves its state, leaves, and goes on there."""
    monkeypatch.setenv("PARANAM_BOLT", os.environ["PARANAM_TEST_BOLT"])
    controller, entry, job, wait = queued(workspace, tmp_path, qapp, "parametric")
    controller.start()
    wait(lambda: (read(job / "progress.json", {}).get("completed_epoch") or 0) >= 1)
    controller.switch_device(entry["id"], "cpu")
    current = lambda: controller.store.get(entry["id"])
    wait(lambda: current()["device"] == "cpu")
    done = read(job / "resume-0.json")["completed_epoch"]
    save(job / "epoch-target.json", dict(epochs=done + 1))
    wait(lambda: current()["state"] in ("completed", "failed"), 120)
    log = (job / "worker.log").read_text(encoding="utf-8")
    progress = read(job / "progress.json")
    assert current()["state"] == "completed", log[-2000:]
    assert progress["completed_epoch"] == done + 1 and len(progress["esr_history"]) == done + 1


@pytest.mark.skipif(not os.environ.get("PARANAM_TEST_BOLT"), reason="PARANAM_TEST_BOLT = path of the real Bolt; needs Vulkan")
@pytest.mark.parametrize("kind", ["parametric", "static"])
def test_real_program_from_the_queue_pauses_and_resumes(workspace, tmp_path, qapp, monkeypatch, kind):
    """The whole path: queued instance, separate worker process, pause from the queue, resume, export."""
    monkeypatch.setenv("PARANAM_BOLT", os.environ["PARANAM_TEST_BOLT"])
    controller, entry, job, wait = queued(workspace, tmp_path, qapp, kind)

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


def frozen_job(workspace, tmp_path, options, kind="parametric", device="gpu"):
    """A job as the queue freezes it, so also with the noise of each capture."""
    import soundfile as sf
    from nam.data import np_to_wav
    from paranam.training_queue import TrainingQueue
    from paranam.workspace import new_project_training_defaults
    from tests.paranam.test_queue import enable_snr, small_ready

    small_ready(workspace, kind)
    x = np.random.default_rng(1).normal(0, .1, 48000 * 40).astype("float32")
    np_to_wav(x, workspace.directory / workspace.project.train_input, rate=48000)
    for capture in workspace.project.entries:
        signal = sf.read(workspace.directory / workspace.project.input_for_split(capture.split), dtype="float32")[0]
        np_to_wav(np.tanh(3 * signal), workspace.directory / capture.y_path, rate=48000)
    for window in (workspace.project.train_window, workspace.project.validation_window):
        window.start_seconds, window.stop_seconds, window.ny = 0, None, 8192
    if options.get("snr_weighted_loss_normalization"):
        enable_snr(workspace)
    workspace.preferences.update(device=device, epochs=2, static_epochs=2, batch_size=4, static_batch_size=4,
                                 **{"advanced_" + kind: {**new_project_training_defaults(kind)[1], **options}})
    workspace.save()
    return Path(TrainingQueue(tmp_path / "queue").add(workspace)["job"])


@pytest.mark.skipif(not os.environ.get("PARANAM_TEST_BOLT"), reason="PARANAM_TEST_BOLT = path of the real Bolt; needs Vulkan")
@pytest.mark.parametrize("options", [dict(optimizer="AdamW"), dict(branch_loss_reduction="mean"), dict(snr_weighted_loss_normalization=True),
                                     dict(rate_preset="manual", hypernetwork_rate_preset="manual"), dict(mrstft_floor_dbfs=-90.0),
                                     dict(mrstft_spectral_convergence=False), dict(deterministic_training=True)], ids=lambda o: next(iter(o)))
def test_real_program_trains_queued_jobs_with_other_options(workspace, tmp_path, monkeypatch, options):
    monkeypatch.setenv("PARANAM_BOLT", os.environ["PARANAM_TEST_BOLT"])
    job = frozen_job(workspace, tmp_path, options)
    if options.get("snr_weighted_loss_normalization"):
        assert any(read(job / "spec.json")["learning"]["snr_noise_powers"].values())
    bolt_training.run(job)
    progress = read(job / "progress.json")
    assert progress["status"] == "completed" and progress["completed_epoch"] == 2 and np.isfinite(progress["best_esr"])


@pytest.mark.skipif(not os.environ.get("PARANAM_TEST_BOLT"), reason="PARANAM_TEST_BOLT = path of the real Bolt; needs Vulkan")
@pytest.mark.parametrize("device", ["gpu", "cpu"])
@pytest.mark.parametrize("kind", ["parametric", "static"])
def test_real_program_trains_fasttanh(workspace, tmp_path, monkeypatch, kind, device):
    from nam._a2_options import acoustic_activation
    monkeypatch.setenv("PARANAM_BOLT", os.environ["PARANAM_TEST_BOLT"])
    job = frozen_job(workspace, tmp_path, dict(a2_activation="Fasttanh"), kind, device)
    bolt_training.run(job)
    progress = read(job / "progress.json")
    assert progress["status"] == "completed" and np.isfinite(progress["best_esr"])
    for path in progress["exports"]:
        branches = [branch.get("model", branch)["config"] for branch in read(Path(path))["config"]["submodels"]]
        # Only the acoustic networks: the hypernetwork stays with LeakyReLU.
        assert [acoustic_activation(config) for config in branches] == ["Fasttanh"] * 2


@pytest.mark.parametrize("count", ["1", "2"])
def test_bolt_cloud_gpu_count_does_not_override_local_cpu(stand_in, monkeypatch, count):
    job = stand_in()
    spec = read(job / "spec.json")
    spec["remote_engine"] = "bolt"
    spec["preferences"]["device"] = "kaggle"
    monkeypatch.setenv("PARANAM_BOLT_CLOUD_GPUS", count)
    save(job / "spec.json", spec)
    bolt_training.run(job)
    assert read(job / "arguments.json")[2:4] == ["--gpus", count]
    spec.pop("remote_engine")
    spec["preferences"]["device"] = "cpu"
    save(job / "spec.json", spec)
    bolt_training.run(job)
    assert read(job / "arguments.json")[2:4] == ["--device", "cpu"]


def test_active_learning_ensemble_uses_member_templates_and_resumes(stand_in, monkeypatch):
    from paranam import training, workspace
    from types import SimpleNamespace
    job = stand_in("paused")
    spec = read(job / "spec.json")
    spec.update(members=2, round=0)
    spec["preferences"].update(mode="active_learning", rounds=2, additions=1)
    spec["learning"]["seed"] = 100
    save(job / "spec.json", spec)
    first = read(job / "fast-cpu-template.json")
    second = build_template(spec["model"], {}, 48000, seed=101)
    second.update(parametric_recipe_version=1, native_recipe_version=2)
    save(job / "member-1" / "native-template.json", second)
    proposals = []
    monkeypatch.setattr(workspace, "Workspace", lambda project: SimpleNamespace(directory=project))

    def propose(project, parent, frozen, progress):
        assert parent == job and frozen["round"] == 0
        assert progress["completed_members"] == [0, 1]
        assert all((job / f"bolt-{i}" / "member-0" / "model_parametric.pnam").is_file() for i in range(2))
        proposals.append(frozen["round"])
        return [object()]

    monkeypatch.setattr(training, "_propose_captures", propose)
    assert bolt_training.unsupported(spec) == []
    bolt_training.run(job)
    assert read(job / "progress.json")["status"] == "paused"
    assert (job / "bolt-0" / "pnam-resume.bin").is_file()
    assert not (job / "bolt-1").exists()
    save(job / "plan.json", dict(status="completed", problems=[]))
    bolt_training.run(job)
    result = read(job / "progress.json")
    assert result["status"] == "needs_captures" and result["additions"] == 1
    assert proposals == [0]
    assert len(set(result["exports"])) == 2
    assert read(job / "bolt-0" / "fast-cpu-template.json") == first
    assert read(job / "bolt-1" / "fast-cpu-template.json") == second
    for i in range(2):
        part = read(job / f"bolt-{i}" / "spec.json")
        assert part["members"] == 1 and part["preferences"]["mode"] == "normal"
        assert part["learning"]["seed"] == 100 + i
    bolt_training.run(job)
    assert proposals == [0]  # wait for captures; do not score or train the old round again


def test_active_learning_requires_both_widths_and_local_device(tmp_path):
    job = make_job(tmp_path)
    spec = read(job / "spec.json")
    spec["members"] = 2
    spec["preferences"].update(mode="active_learning")
    assert not bolt_training.unsupported(spec)
    spec["preferences"]["advanced_training"]["a2_flavor"] = "lite"
    assert "active learning outside a local Full + Lite ensemble" in bolt_training.unsupported(spec)
    spec["preferences"]["advanced_training"]["a2_flavor"] = "packed"
    spec["preferences"]["device"] = "cpu"
    assert not bolt_training.unsupported(spec)
    spec["preferences"]["device"] = "kaggle"
    assert "active learning outside a local Full + Lite ensemble" in bolt_training.unsupported(spec)


@pytest.mark.skipif(not os.environ.get("PARANAM_TEST_BOLT_CHECK"), reason="requires the bundled Bolt build")
def test_built_program_checks_paranam_job(tmp_path, monkeypatch):
    """The staged, real Bolt accepts a ParaNAM-generated job without a GPU."""
    monkeypatch.delenv("PARANAM_BOLT", raising=False)
    executable = bolt_training.BUNDLED
    assert executable.is_file(), f"missing built Bolt: {executable}"
    assert (executable.parent / "loudness_input.wav").is_file()
    assert bolt_training.program() == executable
    job = make_job(tmp_path)
    assert bolt_training.check(executable, job, tmp_path) is None
