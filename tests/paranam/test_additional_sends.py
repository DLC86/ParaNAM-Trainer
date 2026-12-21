import json
from types import SimpleNamespace

import numpy as np
import pytest

from nam.capture.audio import AudioDeviceError, DeviceInfo, SounddeviceRecorder
from nam.capture.project import AudioSettingsModel, atomic_write_json
from paranam.calibration import LevelCalibrationDialog
from paranam.settings_audio import SettingsAudioWorker


def test_sends_add_inline_calibrate_scale_and_restore(window, monkeypatch):
    from tests.paranam.test_settings_audio import select_device
    select_device(window, monkeypatch)
    window.add_output_button.click()
    window.add_output_button.click()
    assert [s["name"] for s in window._send_outputs] == ["Send 2", "Send 3"]
    assert [s["channel"] for s in window._send_outputs] == [2, 4]
    assert window._send_routing_form.labelForField(window.output_channel).text() == "Send 1 (Main)"
    window._set_capture_level(-12)
    window._apply_send_calibration(15, 0.775)
    window._apply_selected_send_calibration(2, 17, 1.0)
    window._apply_selected_send_calibration(4, 13, 0.5)
    assert [s.level_offset_db for s in window.audio_settings().send_outputs] == [-2, 2]
    window._set_capture_level(-18)
    assert window.input_dbu.value() == 9
    assert [row["field"].value() for row in window._send_rows] == [11, 7]
    assert [s.level_offset_db for s in window.audio_settings().send_outputs] == [-2, 2]
    window._send_rows[1]["check"].setChecked(False)
    assert window.audio_settings().send_outputs[1].level_offset_db == 0
    window.restore_startup_setup()
    assert window._send_rows[0]["field"].value() == 11
    assert window._send_rows[0]["check"].isChecked()
    assert window._send_rows[1]["field"].value() == 7
    assert not window._send_rows[1]["check"].isChecked()


def test_settings_columns_and_meter_names_follow_routing_order(window, monkeypatch, qapp):
    from tests.paranam.test_settings_audio import select_device
    select_device(window, monkeypatch)
    window.add_output_button.click()
    window.add_input_button.click()
    window.show()
    window.navigate(6)
    qapp.processEvents()
    grid = window._additional_audio_grid
    assert grid.getItemPosition(grid.indexOf(window.instrument_input))[:2] == (0, 1)
    assert grid.getItemPosition(grid.indexOf(window.buffer))[:2] == (1, 1)
    assert grid.getItemPosition(grid.indexOf(window.monitor_left))[:2] == (0, 3)
    assert grid.getItemPosition(grid.indexOf(window.monitor_right))[:2] == (1, 3)
    assert grid.getItemPosition(grid.indexOf(window.loop_output))[:2] == (3, 1)
    assert grid.getItemPosition(grid.indexOf(window.loop_input))[:2] == (3, 3)
    meter_grid = window._route_meter_grid
    assert [meter_grid.itemAtPosition(row, 0).widget().text() for row in range(6)] == [
        "Send 1", "Send 2", "Return 1", "Return 2", "Loopback Send", "Loopback Return"]
    worker = window.settings_audio_worker
    worker.output_metered.emit({2: 0.5})
    assert window._extra_output_meters[2][1].text() == "-6.0 dBFS"
    window._stop_settings_audio()
    assert window._extra_output_meters[2][1].text() == "−∞ dBFS"


def test_extra_send_calibration_is_remembered_per_interface(window, monkeypatch):
    from paranam import wizard
    from paranam.audio_devices import Capabilities
    interfaces = [DeviceInfo(i, name, "Test", 4, 6, 48000)
                  for i, name in enumerate(("A", "B"), 1)]
    monkeypatch.setattr(wizard, "list_devices", lambda **kw: interfaces)
    monkeypatch.setattr(wizard, "capabilities", lambda _: Capabilities(
        tuple(f"Input {i}" for i in range(4)), tuple(f"Output {i}" for i in range(6)), (128,)))
    window.refresh_devices()
    window.add_output_button.click()
    window._apply_selected_send_calibration(3, 17, 1)
    window.device.setCurrentIndex(2)
    assert not window._send_rows
    window.add_output_button.click()
    window._apply_selected_send_calibration(3, 11, 0.5)
    window.device.setCurrentIndex(1)
    assert window._send_rows[0]["field"].value() == 17
    assert window._send_rows[0]["source"]["voltage_reference"] == [0, 1]
    window.device.setCurrentIndex(2)
    assert window._send_rows[0]["field"].value() == 11


def test_interface_change_restores_its_own_output_ceiling(window, monkeypatch):
    from paranam import wizard
    from paranam.audio_devices import Capabilities
    interfaces = [DeviceInfo(i, name, "Test", 4, 6, 48000)
                  for i, name in enumerate(("A", "B"), 1)]
    monkeypatch.setattr(wizard, "list_devices", lambda **kw: interfaces)
    monkeypatch.setattr(wizard, "capabilities", lambda _: Capabilities(
        tuple(f"Input {i}" for i in range(4)), tuple(f"Output {i}" for i in range(6)), (128,)))
    window.refresh_devices()
    window.add_output_button.click()
    window._apply_send_calibration(15, 0.775)
    window._apply_selected_send_calibration(3, 13, 0.5)
    assert window.capture_level.maximum() == window.capture_level.level() == -2
    window.device.setCurrentIndex(2)
    assert window.capture_level.maximum() == 0
    window._set_capture_level(0)
    window._apply_send_calibration(10, 0.25)
    window.device.setCurrentIndex(1)
    assert window.capture_level.maximum() == window.capture_level.level() == -2
    window.device.setCurrentIndex(2)
    assert window.capture_level.maximum() == window.capture_level.level() == 0
    assert window.input_dbu.value() == 10


def test_dialog_selects_physical_send_and_invalidates_other_send_measurement(qapp, monkeypatch):
    from paranam import calibration
    device = DeviceInfo(9, "Test", "Test", 4, 6, 48000)
    dialog = LevelCalibrationDialog(device, 1, 2, 128, level=-12,
        send_voltage_reference=(-12, 0.775), additional_outputs=[
            {"channel": 4, "name": "Send 2", "voltage_reference": (-12, 1.0)}])
    results = []
    dialog.send_output_calibrated.connect(lambda *args: results.append(args))
    dialog.apply_send()
    assert results == [(2, 0)]
    dialog.direct.setChecked(True)
    dialog.measure_send.setCurrentIndex(1)
    assert not dialog.direct.isChecked() and dialog.send_measurement is None
    assert dialog.volts.value() == 1
    assert dialog.use_send.text() == "Apply Send 2 calibration"
    dialog.apply_send()
    assert results[-1][0] == 4
    assert results[-1][1] == pytest.approx(2.214, abs=0.001)
    calls = []

    class Tone:
        def __init__(self, device, input_channel, output_channel, *args, **kw):
            calls.append((input_channel, output_channel))
            self.measured = self.failed = self.finished = SimpleNamespace(connect=lambda fn: None)
        def start(self):
            pass
        def deleteLater(self):
            pass

    monkeypatch.setattr(calibration, "ToneWorker", Tone)
    dialog.start_tone()
    assert calls == [(1, 4)]
    assert not dialog.measure_send.isEnabled()
    dialog.finished_tone()
    assert dialog.measure_send.isEnabled()
    dialog.measure_send.setCurrentIndex(0)
    assert dialog.volts.value() == 0.775
    assert not dialog.use_input.isEnabled()
    dialog.reject()


def test_test_tone_compensates_sends_and_keeps_unused_outputs_silent(qapp):
    device = DeviceInfo(9, "Test", "Test", 4, 6, 48000)
    audio = AudioSettingsModel(send_outputs=[
        {"channel": 3, "name": "Send 2", "level_offset_db": -2},
        {"channel": 4, "name": "Send 3", "level_offset_db": 2},
    ])
    worker = SettingsAudioWorker(device, audio)
    values = []
    worker.output_metered.connect(values.append)
    callback, errors = worker.idle_callback()
    worker.set_test_signal(True, -12)
    outgoing = np.empty((4800, 6), np.float32)
    callback(np.zeros((4800, 4), np.float32), outgoing, 4800, None, None)
    assert not errors
    np.testing.assert_allclose(outgoing[:, 2], outgoing[:, 0] * 10 ** (-2 / 20), atol=1e-7)
    np.testing.assert_allclose(outgoing[:, 3], outgoing[:, 0] * 10 ** (2 / 20), atol=1e-7)
    assert not outgoing[:, 4:].any()
    assert values[-1][4] > values[-1][1] > values[-1][3]
    worker.set_test_signal(False, 0)
    with pytest.raises(AudioDeviceError, match="Lower Output level"):
        worker.set_test_signal(True, 0)
    assert not worker.test_signal[0]


def test_capture_headroom_checked_before_device_access():
    recorder = SounddeviceRecorder()
    with pytest.raises(AudioDeviceError, match="Send 2.*clip"):
        recorder.playrec(np.ones(32, np.float32), 48000,
            send_outputs=[{"channel": 3, "name": "Send 2", "level_offset_db": 2}])


def test_training_field_width_custom_order_and_capture_heading(window, workspace, qapp):
    window._attach(workspace)
    assert window.signal_mode.itemData(window.signal_mode.count() - 1) == "custom"
    assert window.advanced_fields["hypernetwork_hidden_layers"].minimumWidth() >= 120
    window.show()
    window.navigate(2)
    qapp.processEvents()
    assert window.capture_progress.y() < window.capture_order.y() < window.capture_table.y()
    # Capture status now sits alongside the progress bar; the toolbar is
    # reserved for filters, passes and order.
    assert window.capture_status.text() == ""
    toolbar = (*window._capture_filters, window.capture_passes, window.capture_order)
    assert len({field.height() for field in toolbar}) == 1
    assert len({field.geometry().center().y() for field in toolbar}) == 1
    assert all(left.geometry().right() < right.geometry().left()
               for left, right in zip(toolbar, toolbar[1:]))


def test_output_level_maximum_tracks_compensated_sends_without_warnings(window, monkeypatch, qapp):
    from tests.paranam.test_settings_audio import select_device
    select_device(window, monkeypatch)
    errors = []
    monkeypatch.setattr(window, "notify_error", errors.append)
    window.add_output_button.click()
    window.add_output_button.click()
    window._apply_send_calibration(15, 0.775)
    window._apply_selected_send_calibration(2, 13, 0.5)
    assert window.capture_level.maximum() == -2
    assert window.capture_level.level() == -2
    assert window.input_dbu.value() == 13
    assert window._send_rows[0]["field"].value() == 11
    window._apply_selected_send_calibration(4, 9, 0.25)
    assert window.capture_level.maximum() == -4
    assert window.capture_level.level() == -4
    for _ in range(10):
        window.capture_level.stepUp()
    window._set_capture_level(0)
    assert window.capture_level.level() == -4
    assert window.input_dbu.value() == 11
    window._send_rows[1]["check"].setChecked(False)
    assert window.capture_level.maximum() == -2
    assert window.capture_level.level() == -4  # Raising the ceiling never raises audio automatically.
    window._send_rows[0]["check"].setChecked(False)
    assert window.capture_level.maximum() == 0
    assert not errors


def test_calibration_dialog_level_ceiling_updates_after_applying_a_send(window, monkeypatch, qapp):
    from tests.paranam.test_settings_audio import select_device
    select_device(window, monkeypatch)
    window.add_output_button.click()
    window._apply_send_calibration(15, 0.775)
    dialog = LevelCalibrationDialog(window.device.currentData(), 2, 1, 128,
        additional_outputs=window._send_outputs, output_level_max=window.capture_level.maximum())
    window._level_calibration_dialog = dialog
    dialog.level_changed.connect(window._set_capture_level)
    dialog.send_output_calibrated.connect(
        lambda channel, value: window._apply_selected_send_calibration(channel, value, dialog.volts.value()))
    try:
        dialog.measure_send.setCurrentIndex(1)
        dialog.volts.setValue(0.775)  # 0 dBu versus Main's 15 dBu requires 15 dB of boost.
        dialog.apply_send()
        assert window.capture_level.maximum() == -15
        assert dialog.level.maximum() == -15
        assert window.capture_level.level() == dialog.level.level() == -15
        dialog.level.stepUp()
        assert dialog.level.level() == -15
    finally:
        window._level_calibration_dialog = None
        dialog.reject()


def test_scaling_calibrations_keeps_live_compensated_test_running(window, monkeypatch, qapp):
    from tests.paranam.test_settings_audio import select_device
    select_device(window, monkeypatch)
    window.add_output_button.click()
    window._set_capture_level(-12)
    window._apply_send_calibration(15, 0.775)
    window._apply_selected_send_calibration(2, 17, 1)
    window.show()
    window.navigate(6)
    qapp.processEvents()
    window.test_route()
    worker = window.settings_audio_worker
    window._set_capture_level(-18)
    window.update_enabled()
    assert window.settings_audio_worker is worker
    assert worker.test_signal[0]
    assert worker.audio.send_outputs[0].level_offset_db == -2


def test_send_labels_show_calibration_reference_instead_of_compensated_level(window, monkeypatch):
    from tests.paranam.test_settings_audio import select_device
    select_device(window, monkeypatch)
    window.add_output_button.click()
    window._set_capture_level(-12)
    window._apply_send_calibration(15, 0.775)
    window._apply_selected_send_calibration(2, 17, 1)
    row = window._send_rows[0]
    assert window.input_calibration.text() == "Send 1 level at −12 dBFS"
    assert row["check"].text() == "Send 2 level at −12 dBFS"  # Audio itself is sent at -14.
    window._set_capture_level(-18)
    assert row["check"].text() == "Send 2 level at −18 dBFS"
    row["check"].setChecked(False)
    window._set_capture_level(-24)
    assert row["field"].value() == 11
    assert row["check"].text() == "Send 2 level at −18 dBFS"
    assert window.input_calibration.text() == "Send 1 level at −24 dBFS"
    window._set_capture_level(None)
    assert window.input_calibration.text() == "Send 1 level at −24 dBFS"
    window.restore_startup_setup()
    assert window._send_rows[0]["check"].text() == "Send 2 level at −18 dBFS"
    assert window.input_calibration.text() == "Send 1 level at −24 dBFS"


def test_send_correction_is_gray_and_not_part_of_the_editable_calibration(window, monkeypatch, qapp):
    from tests.paranam.test_settings_audio import select_device
    select_device(window, monkeypatch)
    window.add_output_button.click()
    window._set_capture_level(-12)
    window._apply_send_calibration(15, 0.775)
    window._apply_selected_send_calibration(2, 17, 1)
    window.show()
    window.navigate(6)
    qapp.processEvents()
    field = window._send_rows[0]["field"]
    annotation = field.correction_label
    assert annotation.text() == "(-2)"
    assert "color: #969696" in annotation.styleSheet()
    assert field.value() == 17 and "(-2)" not in field.text()
    assert annotation.geometry().right() < field.lineEdit().width()
    field.lineEdit().setText("10 dBu")
    field.interpretText()
    assert field.value() == 10
    assert annotation.text() == "(+5)"
    assert window.audio_settings().send_outputs[0].input_level_dbu == 10
    window._send_rows[0]["check"].setChecked(False)
    assert annotation.text() == "" and annotation.isHidden()


@pytest.mark.parametrize("suffix", [".nam", ".pnam"])
def test_job_export_writer_minifies_models_but_keeps_metadata(tmp_path, suffix):
    path = tmp_path / ("model" + suffix)
    model = {"metadata": {"name": "Name with spaces", "output_level_dbu": 17},
             "config": {"submodels": [{"weights": [0.1, 0.2]}]}}
    atomic_write_json(path, model)
    assert path.read_text(encoding="utf-8") == json.dumps(model, ensure_ascii=False, separators=(",", ":"))
