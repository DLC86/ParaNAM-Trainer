import math

import numpy as np
import pytest
import torch

from nam.capture.export import build_data_config, build_hyper_a2_model_config
from nam.capture.input_calibration import common_reference, dataset_gain, entry_reference
from nam.capture.params import SwitchSpec
from nam.capture.project import AudioSettingsModel, CaptureEntryModel, CaptureProject, KnobModel


def calibrated_project():
    switch = SwitchSpec("Source", ("Direct", "Mic", "Ribbon"), input_channels=(1, 3, 4))
    project = CaptureProject(
        knobs=[KnobModel.from_knob_spec(switch)], output_level_dbu=15,
        audio=AudioSettingsModel(input_channel=1, capture_inputs=[
            {"channel": 3, "name": "Mic", "output_level_dbu": 17},
            {"channel": 4, "name": "Ribbon", "output_level_dbu": None},
        ]),
        entries=[CaptureEntryModel(index=i, split="train", status="captured",
                                  params={"Source": name}, y_path=f"{i}.wav")
                 for i, name in enumerate(switch.enum_names)],
    )
    return project


def test_highest_return_reference_only_attenuates_and_blank_inherits_primary():
    project = calibrated_project()
    assert [entry_reference(project, e) for e in project.entries] == [15, 17, 15]
    assert common_reference(project) == 17
    data = build_data_config(project)
    expected = 10 ** (-2 / 20)
    assert [row.get("y_scale", 1) for row in data["train"]] == pytest.approx([expected, 1, expected])
    assert all(row.get("y_scale", 1) <= 1 for row in data["train"])
    assert data["train"][0]["require_unclipped_raw_output"]
    assert build_hyper_a2_model_config(project)["metadata"]["output_level_dbu"] == 17
    # The physical primary reference remains distinct from the exported convention.
    assert project.output_level_dbu == 15


def test_capture_snapshots_survive_settings_changes_and_project_roundtrip():
    project = calibrated_project()
    for entry in project.entries:
        entry.return_calibration = {"output_level_dbu": entry_reference(project, entry)}
    project.audio.capture_inputs[0].output_level_dbu = 25
    project.output_level_dbu = 20
    restored = CaptureProject.model_validate_json(project.model_dump_json())
    assert [entry_reference(restored, e) for e in restored.entries] == [15, 17, 15]
    assert common_reference(restored) == 17


def test_unset_primary_calibration_and_legacy_single_input_keep_original_gain():
    project = calibrated_project()
    project.output_level_dbu = None
    assert common_reference(project) is None
    assert dataset_gain(project, project.entries[0], None) == 1
    project.knobs = []
    project.output_level_dbu = 15
    assert common_reference(project) == 15
    assert all(dataset_gain(project, e, 15) == 1 for e in project.entries)


def test_static_blank_secondary_stays_uncalibrated_without_level_offsets():
    project = calibrated_project()
    project.capture_type = "static"
    assert [entry_reference(project, e) for e in project.entries] == [15, 17, None]
    assert all(row.get("y_scale", 1) == 1 for row in build_data_config(project)["train"])


def test_calibration_dataset_keeps_original_files_and_clipping_checks(tmp_path):
    from nam.data import Dataset, np_to_wav
    from nam.models.parametric import ParametricDataset

    project = calibrated_project()
    x = np.linspace(-0.99, 0.99, 64).astype(np.float32)
    x_path, y_path = tmp_path / "x.wav", tmp_path / "y.wav"
    np_to_wav(x, x_path, rate=48000)
    np_to_wav(x, y_path, rate=48000)
    original = y_path.read_bytes()
    row = build_data_config(project)["train"][0]
    dataset = ParametricDataset.init_from_config({
        **row, "x_path": str(x_path), "y_path": str(y_path),
        "param_specs": [project.control_specs()[0].to_param_spec().to_dict()],
        "nx": 1, "ny": 64, "require_input_pre_silence": None,
    })
    _, _, target = dataset[0]
    torch.testing.assert_close(target, torch.from_numpy(x) * 10 ** (-2 / 20), atol=2e-7, rtol=1e-5)
    assert y_path.read_bytes() == original
    dataset.teardown()
    with pytest.raises(ValueError, match="before calibration"):
        Dataset(torch.zeros(8), torch.full((8,), 1.01), nx=1, ny=8,
                y_scale=0.5, require_unclipped_raw_output=True, require_input_pre_silence=None)


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_nonfinite_return_calibration_rejected(value):
    from nam.capture.project import CaptureInputModel
    with pytest.raises(ValueError):
        CaptureInputModel(channel=3, name="Mic", output_level_dbu=value)


def test_inline_returns_and_optional_calibration_persist_without_dialog(window, monkeypatch):
    from tests.paranam.test_settings_audio import select_device
    select_device(window, monkeypatch)
    window.add_input_button.click()
    window.add_input_button.click()
    assert [s["name"] for s in window._capture_inputs] == ["Return 2", "Return 3"]
    assert len(window._return_rows) == 2
    row = window._return_rows[0]
    from PySide6.QtWidgets import QLabel
    assert isinstance(row["name"], QLabel)
    assert window._audio_routing_form.labelForField(window.input_channel).text() == "Return 1 (Main)"
    assert window._audio_routing_form.getWidgetPosition(row["name"])[0] == 1
    assert window._return_calibration_form.getWidgetPosition(row["check"])[0] == 1
    assert not row["check"].isChecked()
    row["field"].setValue(17)
    assert window.audio_settings().capture_inputs[0].output_level_dbu is None
    row["check"].setChecked(True)
    assert window.audio_settings().capture_inputs[0].output_level_dbu == 17
    row["check"].setChecked(False)
    window.restore_startup_setup()
    row = window._return_rows[0]
    assert not row["check"].isChecked() and row["field"].value() == 17
    assert window.audio_settings().capture_inputs[0].output_level_dbu is None
    window._apply_measurement_calibration("return", row["channel"].currentData(), 19.5)
    assert row["check"].isChecked() and row["field"].value() == 19.5


def test_test_connection_shows_only_configured_input_peaks(window, monkeypatch, qapp):
    from tests.paranam.test_settings_audio import select_device
    select_device(window, monkeypatch)
    window._capture_inputs = [{"channel": 4, "name": "Ribbon"}]
    window.save_audio()
    window.show()
    window.navigate(6)
    qapp.processEvents()
    assert set(window._extra_input_meters) == {4}
    worker = window.settings_audio_worker
    worker.input_metered.emit({1: 0.25, 4: 0.5})
    assert window._extra_input_meters[4][1].text() == "-6.0 dBFS"
    window._stop_settings_audio()
    assert window._extra_input_meters[4][1].text() == "−∞ dBFS"


@pytest.mark.parametrize("override", [
    {"input_level_dbu": -4.5, "output_level_dbu": 2.75},
    {"input_level_dbu": 0.0, "output_level_dbu": 0.0},
    {"output_level_dbu": -8.0},
    {},
])
def test_parametric_train_metadata_overrides_export_only(override):
    project = calibrated_project()
    project.input_level_dbu = 10
    original = build_data_config(project)
    project.user_metadata = {"name": "Explicit calibration", **override}
    metadata = build_hyper_a2_model_config(project)["metadata"]
    assert metadata == {
        "name": "Explicit calibration",
        "input_level_dbu": 10,
        "output_level_dbu": 17,
        **override,
    }
    assert build_data_config(project) == original
    assert project.input_level_dbu == 10
    assert project.output_level_dbu == 15
    assert common_reference(project) == 17


def test_parametric_switch_template_preserves_frozen_metadata(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from paranam.fast_cpu_prepare import prepare_switch_template

    project = calibrated_project()
    project.input_level_dbu = 10
    project.sample_rate = 48000
    project.user_metadata = {"input_level_dbu": -4.5, "output_level_dbu": 2.75}
    model = build_hyper_a2_model_config(project)
    spec = {
        "model": model,
        "preferences": {"advanced_training": {"ny": 8192}, "mode": "normal"},
        "learning": {},
        "static_captures": None,
    }
    project.user_metadata = {"input_level_dbu": 20, "output_level_dbu": 30}
    project.input_level_dbu = 40
    observed = {}
    def fake_template(model, metadata, sample_rate, seed):
        observed.update(metadata)
        return {"model": {}}
    monkeypatch.setattr("paranam.fast_cpu_prepare.build_template", fake_template)
    monkeypatch.setattr("nam.capture.export.apply_model_display_indices", lambda *a, **k: None)
    prepare_switch_template(tmp_path, spec, SimpleNamespace(project=project),
                            require_local_engine=False)
    assert observed == {"input_level_dbu": -4.5, "output_level_dbu": 2.75}
