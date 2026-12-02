import json

import numpy as np
import pytest

from nam.capture.input_routes import display_takes, simultaneous_entries
from nam.capture.params import KnobSpec, SwitchSpec
from nam.capture.planner import plan_captures
from nam.capture.project import KnobModel, load_project, save_project
from nam.capture.session import CaptureSession
from nam.data import wav_to_np
from paranam.workspace import control_from_dict


def selector():
    return SwitchSpec("Source", ("Direct", "SM57"), input_channels=(1, 3))


def test_input_selector_shares_physical_settings_and_keeps_export_schema():
    controls = [KnobSpec("Gain", 0, 10), selector()]
    for method in ("standard", "sobol"):
        train, validation = plan_captures(controls, n_train=6, n_validation=4,
                                          lhs_method=method, include_default_as_additional_capture=True)
        for entries in (train, validation):
            by_source = {name: {e.params["Gain"] for e in entries if e.params["Source"] == name}
                         for name in selector().enum_names}
            assert by_source["Direct"] == by_source["SM57"]
        assert {e.params["Gain"] for e in train}.isdisjoint(e.params["Gain"] for e in validation)
    assert control_from_dict(selector().to_dict()) == selector()
    assert KnobModel.from_knob_spec(selector()).to_knob_spec() == selector()
    model_spec = selector().to_param_spec().to_dict()
    assert model_spec["type"] == "switch"
    assert "input_channels" not in model_spec


@pytest.mark.parametrize("channels,mode", [((1, 1), "complex"), ((0, 3), "complex"), ((1,), "complex"), ((1, 3), "simple")])
def test_invalid_input_assignments_rejected(channels, mode):
    with pytest.raises(ValueError):
        SwitchSpec("Source", ("A", "B"), input_channels=channels, planning_mode=mode)


def test_one_visible_take_and_partial_resume(workspace):
    workspace.draft_controls = [KnobSpec("Gain", 0, 10).to_dict(), selector().to_dict()]
    workspace.preferences.update(n_train=4, n_validation=2)
    workspace.generate_plan()
    entries = workspace.project.entries
    rows = display_takes(workspace.project, entries)
    assert len(rows) * 2 == len(entries)
    batch = simultaneous_entries(workspace.project, rows[0])
    assert len(batch) == 2
    batch[0].status = "captured"
    assert display_takes(workspace.project, entries)[0] is batch[1]
    assert not workspace.plan_changed()
    save_project(workspace.project, workspace.directory)
    assert load_project(workspace.directory).control_specs()[-1].input_channels == (1, 3)


class MultiRecorder:
    def __init__(self):
        self.calls = []

    def playrec(self, playback, sample_rate, **kwargs):
        self.calls.append(kwargs)
        def shifted(signal, gain):
            result = np.zeros_like(signal)
            result[480:] = signal[:-480] * gain
            return result
        returns = np.column_stack([shifted(playback, c / 10) for c in kwargs["input_channels"]])
        return returns, shifted(kwargs["loopback_playback"], 1)


def test_simultaneous_capture_plays_once_and_saves_each_return_and_raw(tmp_path):
    from tests.capture.test_session import _make_project_dir
    directory = _make_project_dir(tmp_path)
    project = load_project(directory)
    project.knobs.append(KnobModel.from_knob_spec(selector()))
    from nam.capture.project import CaptureInputModel
    project.output_level_dbu = 15
    project.audio.capture_inputs = [CaptureInputModel(channel=3, name="SM57", output_level_dbu=17)]
    first = project.entries[0]
    first.params["Source"] = "Direct"
    second = first.model_copy(deep=True)
    second.params["Source"] = "SM57"
    second.y_path = "captures/second.wav"
    project.entries = [first, second]
    recorder = MultiRecorder()
    reports = CaptureSession(project, directory, recorder=recorder).capture_entries([first, second])
    assert len(recorder.calls) == 1
    assert recorder.calls[0]["input_channels"] == (1, 3)
    assert all(e.status == "captured" for e in project.entries)
    assert all(q.impulse_detected for q in reports)
    x, y = [np.asarray(wav_to_np(directory / e.y_path)).squeeze() for e in project.entries]
    np.testing.assert_allclose(y, x * 3, atol=2e-6)
    from nam.capture.session import raw_paths
    for entry in project.entries:
        assert raw_paths(directory, entry.y_path)[0].is_file()
    data = json.loads((directory / "data.json").read_text())
    assert len(data["train"]) == 2
    assert data["train"][0]["y_scale"] == pytest.approx(10 ** (-2 / 20))
    assert data["train"][1].get("y_scale", 1) == 1
    assert [e.return_calibration["output_level_dbu"] for e in project.entries] == [15, 17]
    assert "|in1|" in first.stream_config
    assert "|in3|" in second.stream_config


def test_static_inputs_generate_independent_models_and_remain_removed(workspace):
    workspace.preferences["capture_type"] = "static"
    workspace.generate_plan()
    capture = workspace.preferences["static_captures"][0]
    sources = [{"channel": 1, "name": "Direct"}, {"channel": 3, "name": "SM57"}]
    workspace.set_static_inputs(capture["id"], sources)
    groups = workspace.static_groups()
    assert len(groups) == 2
    assert [g[0].capture_name for g in groups] == [capture["name"] + " - Direct", capture["name"] + " - SM57"]
    assert not workspace.plan_changed()
    workspace.rename_static_capture(groups[0][0].capture_id, "Amp - Direct")
    assert [g[0].capture_name for g in groups] == ["Amp - Direct", "Amp - SM57"]
    workspace.remove_static_capture(groups[0][0].capture_id)
    workspace.generate_plan()
    assert len(workspace.static_groups()) == 1
    assert workspace.static_groups()[0][0].input_channel == 3


def test_switch_mapping_ui_and_collapsed_capture_rows(window, workspace):
    window._attach(workspace)
    window._capture_inputs = [{"channel": 1, "name": "Direct"}, {"channel": 3, "name": "SM57"}]
    workspace.draft_controls.append(selector().to_dict())
    window.selected_control_index = 1
    window.refresh_controls()
    assert window.switch_mode.currentData() == "inputs"
    assert not hasattr(window, "switch_simultaneous")
    assert not hasattr(window, "switch_input_map")
    direct = window.switch_positions.itemWidget(window.switch_positions.item(0)).input_combo
    microphone = window.switch_positions.itemWidget(window.switch_positions.item(1)).input_combo
    direct_option = microphone.model().item(microphone.findData(1))
    assert (direct.currentData(), microphone.currentData()) == (1, 3)
    assert not direct.model().item(direct.findData(3)).isEnabled()
    direct.setCurrentIndex(direct.findData(3))  # Even programmatic duplicates are rejected.
    assert direct.currentData() == 1
    microphone.setCurrentIndex(0)  # Free the input first to swap positions.
    direct.setCurrentIndex(direct.findData(3))
    microphone.setCurrentIndex(microphone.findData(1))
    assert window.switch_positions.itemWidget(window.switch_positions.item(0)).input_combo is direct
    assert window.switch_positions.itemWidget(window.switch_positions.item(1)).input_combo is microphone
    assert microphone.model().item(microphone.findData(1)) is direct_option
    assert workspace.draft_controls[1]["input_channels"] == [3, 1]
    window.navigate(6)
    window._capture_inputs.append({"channel": 4, "name": "Return 3"})
    window.navigate(1)
    assert direct.findData(4) >= 0 and microphone.findData(4) >= 0
    assert (direct.currentData(), microphone.currentData()) == (3, 1)
    workspace.preferences.update(n_train=4, n_validation=2)
    workspace.generate_plan()
    window.refresh_captures()
    assert window.capture_table.rowCount() * 2 == len(workspace.project.entries)
    assert "Direct" in window.capture_table.item(0, 1).text()
    workspace.draft_controls.append(SwitchSpec("Mode", ("A", "B")).to_dict())
    window.selected_control_index = 2
    window.refresh_controls()
    index = window.switch_mode.findData("inputs")
    assert not window.switch_mode.model().item(index).isEnabled()
    assert window.switch_mode.itemText(index).endswith(" (already in use)")
    window.switch_mode.setCurrentIndex(index)
    assert window.switch_mode.currentData() == "complex"
    assert not workspace.draft_controls[2].get("input_channels")


def test_only_one_selector_allowed():
    from nam.capture.params import validate_knobs
    with pytest.raises(ValueError, match="one simultaneous-input"):
        validate_knobs([selector(), SwitchSpec("Other", ("A", "B"), input_channels=(4, 5))])


@pytest.mark.parametrize("secondary_reference", [17, None])
def test_multi_input_static_training_exports_one_named_model_per_input(workspace, monkeypatch, secondary_reference):
    from paranam import training
    from paranam.workspace import read_json
    from nam.capture.project import atomic_write_json
    from nam.data import np_to_wav
    from pathlib import Path

    workspace.preferences.update(capture_type="static", epochs=1, static_batch_size=1)
    workspace.generate_plan()
    capture = workspace.preferences["static_captures"][0]
    workspace.set_static_inputs(capture["id"], [{"channel": 1, "name": "Direct"}, {"channel": 3, "name": "SM57"}])
    from nam.capture.project import CaptureInputModel
    workspace.project.output_level_dbu = 15
    workspace.project.audio.capture_inputs = [CaptureInputModel(channel=3, name="SM57", output_level_dbu=secondary_reference)]
    x = (0.1 * np.sin(np.arange(6500) * 0.03)).astype(np.float32)
    np_to_wav(x, workspace.directory / "test-input.wav", rate=48000)
    for entry in workspace.project.entries:
        path = workspace.directory / entry.y_path
        path.parent.mkdir(exist_ok=True)
        np_to_wav(x * entry.input_channel / 4, path, rate=48000)
        entry.status, entry.delay = "captured", 0
    workspace.save()
    job = training.make_job(workspace)
    spec = read_json(job / "spec.json")
    assert [c["name"] for c in spec["static_captures"]] == ["Capture 1 - Direct", "Capture 1 - SM57"]
    assert spec["members"] == 2
    assert all(row.get("y_scale", 1) == 1 for row in spec["data"]["train"])
    spec["data"]["common"].update(x_path="test-input.wav", ny=32, require_input_pre_silence=None)
    for split in ("train", "validation", "train_evaluation"):
        for entry in spec["data"][split]:
            entry.update(x_path="test-input.wav", ny=32, start_seconds=0, stop_seconds=None)
    spec["model"]["loss"] = {"val_loss": "esr"}
    spec["learning"]["trainer"].update(limit_train_batches=1, limit_val_batches=1)
    atomic_write_json(job / "spec.json", spec)
    monkeypatch.setattr("nam.models.base._Base._metadata_loudness", lambda *a, **k: -20.)
    monkeypatch.setattr("nam.models.base._Base._metadata_gain", lambda *a, **k: 0.5)
    monkeypatch.chdir(workspace.directory)
    training.run_job(job)
    progress = training.job_progress(job)
    assert progress["status"] == "completed", progress
    assert [Path(p).name for p in progress["exports"]] == ["Capture 1 - Direct.nam", "Capture 1 - SM57.nam"]
    models = [read_json(Path(p)) for p in progress["exports"]]
    assert [model["metadata"].get("output_level_dbu") for model in models] == [15, secondary_reference]
    if secondary_reference is None:
        assert "output_level_dbu" not in models[1]["metadata"]
        assert all("output_level_dbu" not in child["model"]["metadata"]
                   for child in models[1]["config"]["submodels"])


def test_invalid_secondary_recording_saves_no_targets(tmp_path):
    from tests.capture.test_session import _make_project_dir
    from nam.capture.audio import AudioDropoutError
    directory = _make_project_dir(tmp_path)
    project = load_project(directory)
    project.knobs.append(KnobModel.from_knob_spec(selector()))
    first = project.entries[0]
    first.params["Source"] = "Direct"
    second = first.model_copy(deep=True)
    second.params["Source"] = "SM57"
    second.y_path = "captures/second.wav"
    project.entries = [first, second]

    class InvalidRecorder(MultiRecorder):
        def playrec(self, *args, **kwargs):
            main, loop = super().playrec(*args, **kwargs)
            main[100, 1] = np.nan
            return main, loop

    with pytest.raises(AudioDropoutError, match="NaN"):
        CaptureSession(project, directory, recorder=InvalidRecorder()).capture_entries([first, second])
    assert all(e.status == "pending" for e in project.entries)
    assert all(not (directory / e.y_path).exists() for e in project.entries)


def test_alternating_levels_and_resume():
    from nam.capture.project import CaptureEntryModel
    from paranam.capture_order import order_captures
    controls = [KnobSpec("Gain", 0, 10, is_gain=True)]
    entries = [CaptureEntryModel(index=i, params={"Gain": i}, split="train", y_path=f"{i}.wav") for i in range(5)]
    assert [e.params["Gain"] for e in order_captures(entries, controls, "alternate")] == [4, 0, 3, 1, 2]
    entries[-1].status = "captured"
    assert [e.params["Gain"] for e in order_captures(entries, controls, "alternate")] == [4, 0, 3, 1, 2]
