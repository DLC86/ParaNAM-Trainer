import json

import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QLineEdit

from nam.capture.params import SwitchSpec
from tests.paranam.test_settings_audio import select_device


@pytest.mark.parametrize("kind", ["return", "send"])
def test_restored_rows_edit_and_remove_current_sources(window, monkeypatch, qapp, kind):
    select_device(window, monkeypatch)
    add = window.add_input_button if kind == "return" else window.add_output_button
    add.click()
    add.click()
    window.restore_startup_setup()
    rows = window._return_rows if kind == "return" else window._send_rows
    sources = window._capture_inputs if kind == "return" else window._send_outputs
    assert rows[0]["source"] is sources[0]
    rows[0]["field"].setValue(17)
    rows[0]["check"].setChecked(True)
    key = "output_level_dbu" if kind == "return" else "input_level_dbu"
    assert sources[0][key] == 17
    rows[0]["remove"].click()
    qapp.processEvents()
    qapp.processEvents()
    rows = window._return_rows if kind == "return" else window._send_rows
    assert len(rows) == 1 and rows[0]["source"]["name"].endswith("3")
    saved = json.loads(window.settings.value("last_audio_setup"))["audio"]
    assert len(saved["capture_inputs" if kind == "return" else "send_outputs"]) == 1


def test_settings_selectors_buttons_and_calibration_align(window, monkeypatch, qapp):
    select_device(window, monkeypatch)
    window.add_input_button.click()
    window.add_output_button.click()
    window.resize(1280, 1000)
    window.show()
    window.navigate(6)
    qapp.processEvents()
    qapp.processEvents()
    combos = [window.device, window.output_channel, window.input_channel, window.instrument_input,
              window.buffer, window.monitor_left, window.monitor_right, window.loop_output, window.loop_input,
              window._return_rows[0]["channel"], window._send_rows[0]["channel"]]
    assert len({(combo.width(), combo.height()) for combo in combos}) == 1
    left = [window.device, window.output_channel, window.input_channel, window.instrument_input,
            window.buffer, window.loop_output, window._return_rows[0]["channel"], window._send_rows[0]["channel"]]
    assert len({field.mapTo(window.audio_card, QPoint()).x() for field in left}) == 1, (
        [field.mapTo(window.audio_card, QPoint()).x() for field in left],
        [(lab.text(), lab.width(), lab.sizeHint().width()) for lab in window._routing_left_labels],
        [window._additional_audio_grid.cellRect(0, i).width() for i in range(5)])
    buttons = [window.asio_settings_button, window.refresh_audio_button,
               window._return_rows[0]["remove"], window._send_rows[0]["remove"]]
    assert len({(button.width(), button.height()) for button in buttons}) == 1
    assert buttons[0].width() < 100 and buttons[0].height() < combos[0].height()
    center = lambda field, panel: field.mapTo(panel, QPoint(0, field.height() // 2)).y()
    assert center(window.device, window.audio_card) == center(window.asio_settings_button, window.audio_card)
    interface_label = window._form_labels((window._interface_form,))[0]
    assert center(interface_label, window.audio_card) == center(window.device, window.audio_card)
    left = [window.capture_level, window.input_dbu, window._send_rows[0]["field"]]
    right = [window.instrument_dbu, window.output_dbu, window._return_rows[0]["field"]]
    assert len({(field.width(), field.height()) for field in left + right}) == 1
    for fields in (left, right):
        assert len({field.mapTo(window.calibration_card, QPoint()).x() for field in fields}) == 1
    for check, field in ((window.input_calibration, window.input_dbu),
                         (window.instrument_calibration, window.instrument_dbu),
                         (window.output_calibration, window.output_dbu)):
        assert center(check, window.calibration_card) == center(field, window.calibration_card)


@pytest.mark.parametrize("mode", ["simple", "complex", "inputs"])
def test_switch_row_click_selects_and_double_click_renames(window, workspace, monkeypatch, qapp, mode):
    select_device(window, monkeypatch)
    window.add_input_button.click()
    workspace.draft_controls.append(SwitchSpec("Mode", ("A", "B")).to_dict())
    window._attach(workspace)
    window.selected_control_index = 1
    window.refresh_controls()
    window.switch_mode.setCurrentIndex(window.switch_mode.findData(mode))
    window.show()
    window.navigate(1)
    window.pages.widget(1).ensureWidgetVisible(window.switch_positions)
    qapp.processEvents()
    view = window.switch_positions
    view.scrollToItem(view.item(1))
    qapp.processEvents()
    point = view.visualItemRect(view.item(1)).topLeft() + QPoint(30, 20)
    target = view.viewport().childAt(point) or view.viewport()
    assert target is view.viewport()
    QTest.mouseClick(target, Qt.MouseButton.LeftButton, pos=point)
    QTest.mouseClick(target, Qt.MouseButton.LeftButton, pos=point)
    assert view.currentRow() == 1
    assert not view.findChildren(QLineEdit)
    QTest.mouseDClick(target, Qt.MouseButton.LeftButton, pos=point)
    qapp.processEvents()
    editors = view.findChildren(QLineEdit)
    assert len(editors) == 1
    editors[0].setText("Renamed")
    QTest.keyClick(editors[0], Qt.Key.Key_Return)
    for _ in range(10):
        QTest.qWait(10)
        if workspace.draft_controls[1]["enum_names"][1] == "Renamed":
            break
    assert view.item(1).text() == "Renamed"
    assert workspace.draft_controls[1]["enum_names"][1] == "Renamed", (
        window._switch_edit_timer.isActive(), window.busy(), window.control_kind.currentData(),
        window.control_error.text(), window.selected_control_index, view.state())


def test_rank_defaults_and_film_weight_mode_visibility(window, workspace):
    window._attach(workspace)
    fields = window.advanced_fields
    recipe = fields["hypernetwork_recipe"]
    form = window.advanced_panel.layout()
    for architecture in ("HyperA2", "FiLMA2 Neural", "FiLMA2 Linear", "HyperA2"):
        recipe.setCurrentIndex(recipe.findData(architecture))
        window.apply_training_preset()
        assert fields["hypernetwork_rank"].value() == (4 if architecture == "HyperA2" else 2)
        assert form.isRowVisible(fields["hypernetwork_mode"]) == (architecture == "HyperA2")
    fields["hypernetwork_rank"].setValue(2)
    window.save_preferences()
    from paranam.workspace import Workspace
    assert Workspace(workspace.directory).training_options()["hypernetwork_rank"] == 2


def test_steady_meter_holds_sine_peaks_across_telemetry_ticks_and_short_gaps(qapp, monkeypatch):
    from paranam import play_ui
    clock = [0.0]
    monkeypatch.setattr(play_ui.time, "monotonic", lambda: clock[0])
    meter = play_ui.HorizontalLevelMeter()
    meter.timer.stop()
    meter.set_levels([0.5])
    for tick in range(1, 41):
        clock[0] = tick * 0.025
        if tick % 2 == 0:
            meter.set_levels([0.5 if tick % 4 == 0 else 0.0])
        meter.decay()
        assert meter.levels[0] == pytest.approx(-6.020599913)
        assert meter.peak_text() == "-6.0 dBFS"
    for tick in range(41, 81):
        clock[0] = tick * 0.025
        meter.set_levels([0.25])
        meter.decay()
    assert meter.levels[0] == pytest.approx(-12.041199827)
    clock[0] += 3
    meter.decay()
    assert meter.levels[0] == -60
    meter.clear_levels()
    assert meter.peak_text() == "−∞ dBFS"


def test_route_meter_text_and_stop_match_stable_bar(window, monkeypatch, qapp):
    select_device(window, monkeypatch)
    window.show()
    window.navigate(6)
    qapp.processEvents()
    window._route_metered(0.5, 0.25)
    window._route_metered(0, 0)
    assert window.route_send_peak.text() == "-6.0 dBFS"
    assert window.route_return_peak.text() == "-12.0 dBFS"
    window._stop_settings_audio()
    assert window.route_send_peak.text() == "−∞ dBFS"
    assert window.route_send_meter.levels == [-60]
