import pytest

from nam.capture.audio import DeviceInfo
from paranam.audio_devices import Capabilities


def test_interface_calibration_restores_values_and_unknown_interface_keeps_fields(window, monkeypatch):
    from paranam import wizard

    interfaces = [DeviceInfo(i, name, "Test", 4, 4, 48000)
                  for i, name in enumerate(("Interface A", "Interface B", "Interface C"), 1)]
    monkeypatch.setattr(wizard, "list_devices", lambda **kwargs: interfaces)
    monkeypatch.setattr(wizard, "capabilities", lambda _: Capabilities(
        tuple(f"Input {i}" for i in range(1, 5)),
        tuple(f"Output {i}" for i in range(1, 5)), (128, 512)))
    window.refresh_devices()

    def fields():
        return (window.input_dbu.value(), window.output_dbu.value(), window.instrument_dbu.value(),
                window.capture_level.level(), window.input_calibration.isChecked(),
                window.output_calibration.isChecked(), window.instrument_calibration.isChecked())

    window.capture_level.set_level(-12)
    window._apply_send_calibration(5, 0.3)
    window._apply_level_calibration(window.output_calibration, window.output_dbu, 7)
    window.apply_instrument_calibration(9)
    a = fields()
    window.device.setCurrentIndex(2)
    assert fields() == a  # B has no saved calibration.
    window.capture_level.set_level(-18)
    window._apply_send_calibration(-2, 0.2)
    window._apply_level_calibration(window.output_calibration, window.output_dbu, 11)
    window.apply_instrument_calibration(13)
    window.instrument_calibration.setChecked(False)
    window.output_calibration.setChecked(False)
    b = fields()
    window.device.setCurrentIndex(1)
    assert fields() == a
    assert window._send_voltage_reference == pytest.approx((-12, 0.3))
    window.device.setCurrentIndex(3)
    assert fields() == a  # C also leaves the currently displayed fields unchanged.
    window.device.setCurrentIndex(2)
    assert fields() == b
    assert window._send_voltage_reference == pytest.approx((-18, 0.2))

    window.settings.sync()
    restarted = wizard.WizardWindow()
    try:
        assert restarted.output_dbu.value() == 11
        assert not restarted.output_calibration.isChecked()
        assert restarted.instrument_dbu.value() == 13
        assert not restarted.instrument_calibration.isChecked()
        restarted.device.setCurrentIndex(1)
        assert restarted.input_dbu.value() == 5
        assert restarted.output_dbu.value() == 7
        assert restarted.instrument_dbu.value() == 9
        assert restarted.capture_level.level() == -12
        assert restarted._send_voltage_reference == pytest.approx((-12, 0.3))
    finally:
        restarted.close()
