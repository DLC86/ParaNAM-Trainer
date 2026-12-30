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
    # The stand-in does not train optimizer state. Preserve any P9 checkpoint
    # it was given so the migration tests can inspect its exact binary layout.
    checkpoint = job / "pnam-resume.bin"
    if not checkpoint.exists():
        checkpoint.write_bytes(b"opaque checkpoint")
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


def test_static_trainable_ir_supported(tmp_path):
    spec = read(make_static_job(tmp_path) / "spec.json")
    assert bolt_training.unsupported(spec) == []
    spec["model"]["net"]["config"]["trainable_ir_taps"] = 16
    assert bolt_training.unsupported(spec) == []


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


def test_bolt_goes_on_with_what_it_can_train(stand_in):
    job = stand_in()
    spec = read(job / "spec.json")
    assert bolt_training.trains(job, spec)
    assert bolt_training.trains(job, dict(spec, preferences=dict(spec["preferences"], device="cpu")))
    assert not bolt_training.trains(job, dict(spec, preferences=dict(spec["preferences"], device="kaggle")))
    (job / "resume-0.ckpt").write_bytes(b"state")
    assert bolt_training.trains(job, spec) and bolt_training.trains(job, dict(spec, restore_colab_checkpoint=True))
    net = spec["model"]["net"]
    assert bolt_training.trains(job, dict(spec, model=dict(spec["model"], net=dict(net, name="FiLMA2"))))
    for other in (dict(net, config=dict(net["config"], trainable_ir_taps=64)),):  # unsupported parametric IR
        old = dict(spec, model=dict(spec["model"], net=other))
        assert not bolt_training.trains(job, old)
        (job / "pnam-resume.bin").write_bytes(b"state")
        assert bolt_training.trains(job, old)
        (job / "pnam-resume.bin").unlink()


def old_checkpoint(job, member=0, epoch=3, **changes):
    """What the engine before Bolt leaves of a member: its checkpoint and its best model."""
    from paranam.bolt_convert import _shapes
    static = bool(read(job / "spec.json").get("static_captures"))
    template = read(job / "fast-cpu-template.json")
    random = np.random.default_rng(member)
    shapes = [shape for side in _shapes(template) for shape in side]
    state = {f"{kind}{i}": random.random(shape).astype(np.float32) for i, shape in enumerate(shapes) for kind in "wmv"}
    history = [dict(epoch=e, full=.1 / e, lite=.2 / e, mean=.15 / e) for e in range(1, epoch + 1)]
    entry = lambda size, value: dict(epoch=epoch, val=value / epoch, train=None)
    state.update(epoch=epoch, step=10 * epoch - 1, schedule_step=10 * epoch, best=.1 / epoch, lite_best=.2 / epoch,
                 history=json.dumps(history), normalization=1.,
                 frontier=json.dumps(dict(full=[entry("full", .1)], lite=[entry("lite", .2)])), **changes)
    np.savez(job / "resume.npz", **state)
    (job / "resume.npz").replace(job / f"resume-{member}.ckpt")
    save(job / f"resume-{member}.json", dict(completed_epoch=epoch, restart_epoch=epoch + 1, best_esr=.1 / epoch))
    save(job / "progress.json", dict(status="paused", completed_epoch=epoch, esr_history=history))
    model = template["model"]
    model["metadata"]["training"] = dict(epoch=epoch, epoch_full=epoch, epoch_lite=epoch)
    save(job / f"member-{member}" / ("model.nam" if static else "model_parametric.pnam"), model)
    return state


def test_an_old_training_goes_on_and_its_files_are_kept(stand_in):
    import struct
    job = stand_in()
    state = old_checkpoint(job)
    original = (job / "resume-0.ckpt").read_bytes()
    bolt_training.run(job)
    data = (job / "pnam-resume.bin").read_bytes()
    assert struct.unpack_from("<6Q", data) == (0x32304D414E50, 0, 0, 3, 30, 29)
    count, = struct.unpack_from("<Q", data, 48)
    assert np.array_equal(np.frombuffer(data, "<f4", count, 56), state["w0"])
    assert np.array_equal(np.frombuffer(data[-4 * state["v9"].size:], "<f4"), state["v9"].ravel())
    assert not list(job.glob("resume-*.ckpt*")) and (job / "before-bolt" / "resume-0.ckpt").read_bytes() == original
    assert (job / "before-bolt" / "member-0" / "model_parametric.pnam").is_file()
    bolt_training.run(job)  # once only
    assert (job / "pnam-resume.bin").read_bytes() == data


def test_a_model_that_comes_from_pytorch_is_exported(tmp_path):
    """Its head scale went through float32 and its controls have no display index: neither changes the network."""
    from paranam.export_metadata import finalize_native_export
    job = make_job(tmp_path)
    model = read(job / "fast-cpu-template.json")["model"]
    for sub in model["config"]["submodels"]:
        sub["config"]["head_scale"] = float(np.float32(.01))
        sub["config"]["params"][0].pop("index", None)
    exported = finalize_native_export(json.loads(json.dumps(model)), read(job / "spec.json"))
    assert np.array_equal(np.float32(exported["weights"]), np.float32(model["weights"]))


def test_an_old_static_batch_goes_on_capture_by_capture(stand_in):
    job = stand_in(make=make_static_job)
    old_checkpoint(job, 0, epoch=2)  # finished: the job has 2 epochs
    old_checkpoint(job, 1, epoch=1)
    save(job / "progress.json", dict(status="paused", completed_members=[0], member=1))
    bolt_training.run(job)
    assert all((job / f"bolt-{i}" / "pnam-resume.bin").is_file() for i in range(2))
    assert not (job / "bolt-0" / "arguments.json").exists() and (job / "bolt-1" / "arguments.json").is_file()
    assert (job / "bolt-0" / "member-0" / "model.nam").is_file()
    assert [row["epoch"] for row in read(job / "bolt-0" / "progress.json")["esr_history"]] == [1, 2]
    assert sorted(path.name for path in (job / "before-bolt").glob("*.ckpt")) == ["resume-0.ckpt", "resume-1.ckpt"]


@pytest.mark.parametrize("damage", ["shape", "nan", "refused by bolt"])
def test_an_old_training_that_cannot_go_on_is_left_as_it_was(stand_in, damage):
    job = stand_in(problems=["unknown option"] if damage == "refused by bolt" else ())
    old_checkpoint(job, **{"shape": dict(w0=np.zeros(3, np.float32)), "nan": dict(w4=np.full(16, np.nan, np.float32))}.get(damage, {}))
    original = (job / "resume-0.ckpt").read_bytes()
    with pytest.raises(ValueError, match="cannot go on with Bolt.*use Retrain"):
        bolt_training.run(job)
    assert (job / "resume-0.ckpt").read_bytes() == original
    assert not bolt_training.has_state(job) and not (job / "before-bolt").exists()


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


@pytest.mark.skipif(not os.environ.get("PARANAM_TEST_BOLT"), reason="PARANAM_TEST_BOLT = path of the real Bolt; needs Vulkan")
@pytest.mark.parametrize("method, device", [("validation", "gpu"), ("tolerance", "gpu"), ("combined", "gpu"), ("combined", "cpu")])
def test_real_program_chooses_the_epochs_like_paranam(workspace, tmp_path, monkeypatch, method, device):
    from paranam.checkpoint_selection import select_candidate
    monkeypatch.setenv("PARANAM_BOLT", os.environ["PARANAM_TEST_BOLT"])
    job = frozen_job(workspace, tmp_path, dict(checkpoint_method=method, checkpoint_alpha=.4, train_esr_every=1), device=device)
    save(job / "epoch-target.json", dict(epochs=6))
    bolt_training.run(job)
    progress = read(job / "progress.json")
    history = progress["esr_history"]
    assert [row["epoch"] for row in history] == list(range(1, 7))
    assert progress["best_train_esr"] == pytest.approx(min(row["train_full"] for row in history))
    assert progress["member_results"]["0"]["best_train_esr"] == progress["best_train_esr"]
    training = read(Path(progress["export"]))["metadata"]["training"]
    assert training["checkpoint_method"] == method
    for size in ("full", "lite"):
        entries = [dict(epoch=row["epoch"], val=row[size], train=row["train_" + size]) for row in history]
        assert training["epoch_" + size] == select_candidate(entries, method, .4)["epoch"]


@pytest.mark.skipif(not os.environ.get("PARANAM_TEST_BOLT"), reason="PARANAM_TEST_BOLT = path of the real Bolt; needs Vulkan")
@pytest.mark.parametrize("kind, options", [("parametric", {}), ("parametric", dict(checkpoint_method="tolerance", train_esr_every=1)),
                                           ("parametric", dict(checkpoint_method="combined", train_esr_every=1)), ("static", {}),
                                           ("static", dict(a2_flavor="lite")), ("parametric", dict(a2_flavor="full"))],
                         ids=["parametric", "tolerance", "combined", "static", "static-lite", "parametric-full"])
def test_real_program_goes_on_with_a_training_of_the_earlier_engine(workspace, tmp_path, monkeypatch, kind, options):
    from paranam import fast_cpu_training
    from paranam.checkpoint_selection import select_candidate
    from paranam.gpugrad_model import cpu_available
    if not cpu_available():
        pytest.skip("the earlier engine is not built")
    monkeypatch.setenv("PARANAM_BOLT", os.environ["PARANAM_TEST_BOLT"])
    job = frozen_job(workspace, tmp_path, options, kind, "cpu")
    save(job / "epoch-target.json", dict(epochs=3))
    fast_cpu_training.run(job)
    before = read(job / "progress.json")["esr_history"]
    old = read(next((job / "member-0").glob("model*.*nam")))["metadata"]["training"]
    set_device(job, "gpu")
    bolt_training.run(job)  # nothing to train: the best models must be the same
    progress = read(job / "progress.json")
    training = read(Path(progress["export"]))["metadata"]["training"]
    flavor = options.get("a2_flavor", "packed")
    sizes = ["full", "lite"] if flavor == "packed" else [flavor]
    assert progress["completed_epoch"] == 3 and progress["esr_history"] == before
    assert [training["epoch_" + size] for size in sizes] == [old["epoch_" + size] for size in sizes]
    spec = read(job / "spec.json")
    still = json.loads(json.dumps(spec))
    still["preferences"]["advanced_training"].update(learning_rate=1e-12, hypernetwork_learning_rate=1e-12)
    for epochs, changed in ((4, still), (5, spec)):  # an epoch that changes nothing, then a real one
        save(job / "spec.json", changed)
        save(job / "epoch-target.json", dict(epochs=epochs))
        bolt_training.run(job)
    progress = read(job / "progress.json")
    history = progress["esr_history"]
    assert [row["epoch"] for row in history] == [1, 2, 3, 4, 5] and history[:3] == before
    training = read(Path(progress["export"]))["metadata"]["training"]
    for size in sizes:
        assert history[3][size] == pytest.approx(before[2][size], rel=.02)  # the weights are those of the old checkpoint
        entries = [dict(epoch=row["epoch"], val=row[size], train=row.get("train_" + size)) for row in history]
        assert training["epoch_" + size] == select_candidate(entries, options.get("checkpoint_method", "validation"))["epoch"]


@pytest.mark.skipif(not os.environ.get("PARANAM_TEST_BOLT"), reason="PARANAM_TEST_BOLT = path of the real Bolt; needs Vulkan")
@pytest.mark.parametrize("make", [make_job, make_static_job])
def test_real_program_goes_on_with_a_training_paused_before_its_first_epoch(tmp_path, monkeypatch, make):
    monkeypatch.setenv("PARANAM_BOLT", os.environ["PARANAM_TEST_BOLT"])
    job = make(tmp_path)
    template = read(job / "fast-cpu-template.json")
    weights = []
    for side, sub in enumerate(template["model"]["config"]["submodels"]):
        if make is make_static_job:
            weights.append(sub["model"]["weights"][:-1])
            continue
        at = sub["weight_offset"]
        weights.append(template["model"]["weights"][at:at + sub["base_weight_count"] - 1])
        at += sub["base_weight_count"]
        for shape in template["shapes"][side]:
            weights.append(np.reshape(template["model"]["weights"][at:at + np.prod(shape)], shape))
            at += np.prod(shape)
    state = dict(epoch=0, step=0, schedule_step=0, best=np.inf, lite_best=np.inf, history="[]", frontier='{"full": [], "lite": []}')
    for i, values in enumerate(weights):
        values = np.asarray(values, np.float32)
        state.update({f"w{i}": values, f"m{i}": np.zeros_like(values), f"v{i}": np.zeros_like(values)})
    np.savez(job / "resume.npz", **state)
    (job / "resume.npz").replace(job / "resume-0.ckpt")
    save(job / "resume-0.json", dict(completed_epoch=0, restart_epoch=1))
    save(job / "progress.json", dict(status="paused"))
    bolt_training.run(job)
    progress = read(job / "progress.json")
    assert progress["status"] == "completed" and progress["completed_epoch"] == 2
    assert [row["epoch"] for row in progress["esr_history"]] == [1, 2]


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


from paranam.bolt_convert import _shapes as _ir_shapes, _weights as _ir_weights, only_old_engine as _ir_only_old_engine
from paranam.trainable_ir import wrap_nam as _ir_wrap_nam, split_nam as _ir_split_nam

def ir_job(root):
    job = make_static_job(root, names=("Clean",), ny=2048, epochs=1)
    spec = read(job / "spec.json")
    spec["model"]["net"]["config"]["trainable_ir_taps"] = 8
    spec["preferences"]["advanced_training"]["trainable_ir_taps"] = 8
    save(job / "spec.json", spec)
    template = read(job / "fast-cpu-template.json")
    for child in template["model"]["config"]["submodels"]:
        child["model"] = _ir_wrap_nam(child["model"], np.zeros(7, np.float32))
    save(job / "fast-cpu-template.json", template)
    return job


def test_ir_checkpoint_layout_and_static_part(tmp_path):
    job = ir_job(tmp_path)
    spec = read(job / "spec.json")
    assert not _ir_only_old_engine(spec)
    part = bolt_training.static_part(job, spec, 0)
    assert read(part / "spec.json")["learning"]["bolt_modules"] == {"trainable_ir": {}}
    template = read(job / "fast-cpu-template.json")
    for side, child in enumerate(template["model"]["config"]["submodels"]):
        wave, ir = _ir_split_nam(child["model"])
        assert _ir_shapes(template)[side] == [(len(wave["weights"]) - 1 + 7,)]
        model = read(job / "fast-cpu-template.json")["model"]
        mw, mi = _ir_split_nam(model["config"]["submodels"][side]["model"])
        mw["weights"][-1] *= .5
        mi["weights"][1] = .125
        weights, _, _ = _ir_weights(model, template, side)
        assert weights == [*mw["weights"][:-1], *mi["weights"][1:], wave["weights"][-1]]


@pytest.mark.skipif(not os.environ.get("PARANAM_TEST_BOLT_CHECK"), reason="requires built Bolt")
@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_real_bolt_ir(tmp_path, monkeypatch, device):
    monkeypatch.delenv("PARANAM_BOLT", raising=False)
    job = ir_job(tmp_path)
    spec = read(job / "spec.json")
    spec["preferences"]["device"] = device
    spec["preferences"]["advanced_training"]["fast_cpu_vulkan"] = False
    save(job / "spec.json", spec)
    bolt_training.run(job)
    progress = read(job / "progress.json")
    assert progress["status"] == "completed"
    model = read(Path(progress["export"]))
    from nam.models._from_nam import init_from_nam
    import torch
    for child in model["config"]["submodels"]:
        wave, ir = _ir_split_nam(child["model"])
        assert ir["weights"][0] == 1 and len(ir["weights"]) == 8
        assert np.isfinite(ir["weights"]).all()
        assert any(abs(v) > 0 for v in ir["weights"][1:])
        net = init_from_nam(child["model"]).eval()
        with torch.no_grad():
            output = net(torch.zeros(1, net.receptive_field + 16))
        assert torch.isfinite(output).all()


@pytest.mark.parametrize("conditioning", ["linear", "neural"])
def test_film_checkpoint_arrays(tmp_path, conditioning):
    import struct
    from paranam.bolt_convert import encode, only_old_engine
    job = make_job(tmp_path)
    spec = read(job / "spec.json")
    config = spec["model"]["net"]["config"]
    config.pop("hypernet")
    config["conditioning"] = conditioning
    spec["model"]["net"]["name"] = "FiLMA2"
    assert not only_old_engine(spec)
    template = build_template(spec["model"], {}, 48000, seed=3)
    sub = template["model"]["config"]["submodels"][1]
    full = np.asarray(template["model"]["weights"][sub["weight_offset"]:], np.float32)
    count = sub["base_weight_count"] - 1
    arrays = [full[:count]]
    pos = count + 1
    for shape in template["shapes"][0]:
        n = int(np.prod(shape))
        arrays.append(full[pos:pos+n].reshape(shape))
        pos += n
    state = dict(epoch=0, step=0, best=np.inf, lite_best=np.inf)
    for i, a in enumerate(arrays):
        state.update({f"w{i}": a, f"m{i}": np.zeros_like(a), f"v{i}": np.zeros_like(a)})
    data = encode(state, template, job, job / "missing.pnam")
    cursor = 48
    for a in arrays:
        n, = struct.unpack_from("<Q", data, cursor)
        cursor += 8
        assert n == a.size
        np.testing.assert_array_equal(np.frombuffer(data, "<f4", n, cursor), a.ravel())
        cursor += 4*n
    # With a shared conditioner the following fields are the empty best records,
    # not a second copy of the trainable arrays.
    assert struct.unpack_from("<dQddQ", data, cursor) == (np.inf, 0, -np.inf, 0, 0)


@pytest.mark.skipif(not os.environ.get("PARANAM_TEST_BOLT_CHECK"), reason="requires built Bolt")
@pytest.mark.parametrize("conditioning,device", [("linear", "cpu"), ("neural", "cpu"), ("linear", "gpu"), ("neural", "gpu")])
def test_real_bolt_film(tmp_path, monkeypatch, conditioning, device):
    monkeypatch.delenv("PARANAM_BOLT", raising=False)
    job = make_job(tmp_path)
    spec = read(job / "spec.json")
    config = spec["model"]["net"]["config"]
    config.pop("hypernet")
    config["conditioning"] = conditioning
    spec["model"]["net"]["name"] = "FiLMA2"
    spec["preferences"]["device"] = device
    spec["preferences"]["epochs"] = 1
    spec["preferences"]["advanced_training"]["fast_cpu_vulkan"] = False
    template = build_template(spec["model"], {}, 48000, seed=3)
    template.update(parametric_recipe_version=1, native_recipe_version=2)
    save(job / "spec.json", spec)
    save(job / "fast-cpu-template.json", template)
    bolt_training.run(job)
    assert read(job / "spec.json")["learning"]["bolt_modules"]["film"] == {}
    progress = read(job / "progress.json")
    assert progress["status"] == "completed"
    payload = read(Path(progress["export"]))
    from nam.models._from_nam import init_from_nam
    model = init_from_nam(payload)
    # Loading a joint FiLMA2 validates all the serialized shared prefixes.
    assert model.sizes == ("lite", "full")
    assert np.isfinite(payload["weights"]).all()
