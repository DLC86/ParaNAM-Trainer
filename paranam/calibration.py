"""Guided RMS-voltage calibration and continuous, explicitly started sine output."""

import math
import queue
import threading
from collections import deque

import numpy as np
from nam.capture.mono_audio import MonoGuard, mono_message
from .numeric import DecimalSpinBox as QDoubleSpinBox

from PySide6.QtCore import QSignalBlocker, QThread, Signal, Qt
from PySide6.QtGui import QValidator
from PySide6.QtWidgets import (
    QDialog,
    QVBoxLayout,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QCheckBox,
    QComboBox,
    QScrollArea,
    QWidget,
)


def gain_from_dbfs(level):
    if level is None:
        return 0.0
    if not math.isfinite(level) or level > 0:
        raise ValueError(
            "Choose an output level of 0 dBFS or lower, or -inf for silence."
        )
    return 10 ** (level / 20)


def volts_to_dbu(volts):
    if not math.isfinite(volts) or volts <= 0:
        raise ValueError("Enter a measured RMS voltage greater than zero.")
    return 20 * math.log10(volts / 0.775)


def voltage_at_output(reference, level):
    if reference is None:
        return None
    if level is None:
        return 0.0
    measured_level, volts = reference
    try:
        voltage = volts * 10 ** ((level - measured_level) / 20)
    except OverflowError:
        return None
    return voltage if math.isfinite(voltage) else None


def measure_sine(samples, rate, frequency):
    peak = float(np.max(np.abs(samples)))
    # Callback block lengths need not contain an integer number of cycles. Trim
    # to whole periods so low-frequency RMS is not biased by the window's phase.
    periods = int(len(samples) * frequency / rate)
    length = (
        min(len(samples), round(periods * rate / frequency))
        if periods
        else len(samples)
    )
    y = np.asarray(samples[:length], dtype=np.float64)
    y = y - y.mean()
    phase = np.arange(len(y)) * (2 * np.pi * frequency / rate)
    basis = np.column_stack((np.sin(phase), np.cos(phase)))
    fit = np.linalg.lstsq(basis, y, rcond=None)[0]
    energy = float(y @ y)
    # Match the voltmeter's RMS measurement. sqrt(2) expresses a sine RMS level
    # using the peak dBFS convention (a full-scale sine reads 0 dBFS).
    amplitude = math.sqrt(2 * energy / len(y))
    residual = y - basis @ fit
    purity = max(0.0, 1 - float(residual @ residual) / energy) if energy else 0.0
    return dict(
        dbfs=20 * math.log10(max(amplitude, 1e-12)),
        clipping=peak >= 0.9999,
        valid=amplitude > 1e-5 and purity > 0.9,
        purity=purity,
    )


class OutputLevelEdit(QDoubleSpinBox):
    _MUTE = -1000.0  # Below the representable gain of the float32 audio path.

    def __init__(self, level=0.0, parent=None):
        super().__init__(parent)
        self.setDecimals(3)
        self.setRange(self._MUTE, 0.0)
        self.setSingleStep(1.0)
        self.setSuffix(" dBFS")
        self.setSpecialValueText("-inf dBFS")
        self.setKeyboardTracking(False)
        self.set_level(level)
        self.valueChanged.connect(self._commit_level)
        self.setToolTip(
            "Peak output level in dBFS: 0 or a negative value; -inf mutes the output."
        )

    def set_level(self, level):
        gain_from_dbfs(level)
        # Loading older settings can have more precision than the displayed value.
        self._level = None if level is None else min(level, self.maximum())
        with QSignalBlocker(self):
            self.setValue(self._MUTE if self._level is None else self._level)

    def set_level_limit(self, maximum):
        # Round down so Qt's three decimal places cannot exceed available headroom.
        maximum = min(0.0, math.floor((maximum + 1e-10) * 1000) / 1000)
        previous = self.level()
        with QSignalBlocker(self):
            self.setMaximum(maximum)
            self.set_level(previous)
        return self.level() != previous

    def level(self):
        return self._level

    def _commit_level(self, value):
        self._level = None if value == self._MUTE else value

    def validate(self, text, position):
        value = text.strip().lower().removesuffix("dbfs").strip().replace("−", "-")
        if value in ("-inf", "-infinity", "-∞"):
            return QValidator.State.Acceptable, text, position
        if value.startswith("-i") and "-infinity".startswith(value):
            return QValidator.State.Intermediate, text, position
        return super().validate(text.replace("−", "-"), position)

    def valueFromText(self, text):
        value = text.strip().lower().removesuffix("dbfs").strip().replace("−", "-")
        if value in ("-inf", "-infinity", "-∞"):
            return self._MUTE
        return super().valueFromText(text.replace("−", "-"))


class ToneWorker(QThread):
    measured = Signal(dict)
    failed = Signal(str)

    def __init__(
        self, device, input_channel, output_channel, blocksize, frequency, level,
        parent=None, *, recorder=None, rate=48000,
    ):
        super().__init__(parent)
        self.device = device
        self.input_channel, self.output_channel = input_channel, output_channel
        self.blocksize = blocksize
        self.parameters = (frequency, level)
        self.recorder, self.rate = recorder, rate
        self.mono_guard = MonoGuard(getattr(device, "host_api", None))
        self.stopping = threading.Event()
        self.audio_stopped = threading.Event()
        self.audio_failed = threading.Event()
        self.packets = queue.Queue(maxsize=64)
        self.lost_packets = threading.Event()
        self.phase, self.current_gain = 0.0, 0.0

    def receive(self, samples, bad, frequency, level):
        # Native polling and the Python fallback both deliver owned PCM chunks.
        try:
            self.packets.put_nowait((samples.copy(), bad, frequency, level))
        except queue.Full:
            self.lost_packets.set()

    def process(self, incoming, outgoing, frames, status):
        """Python fallback on the already-open duplex callback."""
        frequency, level = self.parameters
        stopping = self.stopping.is_set()
        target = 0.0 if stopping else gain_from_dbfs(level)
        if not frames:
            return
        step = 1 / (self.rate * 0.02)
        ramp = step * np.arange(1, frames + 1)
        gains = self.current_gain + np.clip(
            target - self.current_gain, -ramp, ramp
        )
        self.current_gain = float(gains[-1])
        angles = self.phase + 2 * np.pi * frequency / self.rate * np.arange(frames)
        self.phase = (self.phase + 2 * np.pi * frequency / self.rate * frames) % (2 * np.pi)
        outgoing.fill(0)
        outgoing[:, self.output_channel - 1] = gains * np.sin(angles)
        if stopping:
            if self.current_gain == 0:
                self.audio_stopped.set()
        else:
            self.receive(incoming[:, self.input_channel - 1], bool(status),
                         frequency, level)

    def run(self):
        attached = False
        try:
            if self.recorder is None:
                raise RuntimeError("Calibration requires the persistent audio stream.")
            self.mono_guard.require()
            self.recorder.set_calibration(self)
            attached = True
            chunks, count, previous = deque(), 0, None
            settle = 0
            while not self.stopping.is_set():
                if self.mono_guard.check():
                    raise ValueError(self.mono_guard.message)
                if self.audio_failed.is_set():
                    raise RuntimeError("The persistent calibration stream is unavailable.")
                try:
                    block, bad, frequency, level = self.packets.get(timeout=0.5)
                except queue.Empty:
                    if self.stopping.is_set():
                        break
                    raise RuntimeError("No audio received from the calibration stream.")
                if self.lost_packets.is_set():
                    self.lost_packets.clear()
                    bad = True
                    # Do not fit a sine across an unknown PCM discontinuity.
                    while True:
                        try:
                            self.packets.get_nowait()
                        except queue.Empty:
                            break
                if (frequency, level) != previous or bad:
                    chunks.clear()
                    count = 0
                    previous = (frequency, level)
                    settle = self.rate // 10
                if bad:
                    self.measured.emit(dict(valid=False, clipping=False,
                                            dbfs=-240.0, stream_error=True))
                    continue
                if settle:
                    skip = min(settle, len(block))
                    settle -= skip
                    block = block[skip:]
                if not len(block):
                    continue
                chunks.append(block)
                count += len(block)
                if count >= self.rate // 2:
                    result = measure_sine(np.concatenate(chunks), self.rate, frequency)
                    result.update(frequency=frequency, level=level)
                    self.measured.emit(result)
                    chunks.clear()
                    count = 0
        except Exception as error:
            self.failed.emit(str(error))
        finally:
            self.stopping.set()
            if attached:
                # The stream stays open. Release the calibration mode only
                # after its output ramp has actually reached zero.
                if not self.audio_stopped.wait(1.0) and not self.audio_failed.is_set():
                    self.failed.emit("Calibration stream did not acknowledge the stop ramp.")
                self.recorder.set_calibration(None)


class LevelCalibrationDialog(QDialog):
    level_changed = Signal(object)
    send_calibrated = Signal(float)
    send_output_calibrated = Signal(int, float)
    return_calibrated = Signal(float)
    instrument_calibrated = Signal(float)
    measurement_calibrated = Signal(str, int, float)

    def __init__(
        self,
        device,
        input_channel,
        output_channel,
        blocksize,
        level=0.0,
        frequency=1000.0,
        parent=None,
        channel_names=None,
        instrument_channel=None,
        instrument_name=None,
        send_voltage_reference=None,
        recorder=None,
        rate=48000,
        additional_inputs=(),
        additional_outputs=(),
        output_level_max=0.0,
    ):
        super().__init__(parent)
        self.setWindowTitle("Send, return and instrument level calibration")
        self.setMinimumSize(680, 500)
        self.resize(760, 760)
        self.device, self.channels, self.blocksize = (
            device,
            (input_channel, output_channel),
            blocksize,
        )
        self.recorder, self.rate = recorder, rate
        self.worker, self.send_measurement, self.last_measurement = None, None, None
        self._mono_invalidated = False
        self.send_voltage_reference = send_voltage_reference
        self._closing = False
        outer = QVBoxLayout(self)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        body = QWidget()
        layout = QVBoxLayout(body)
        scroll.setWidget(body)
        outer.addWidget(scroll)
        input_name, output_name = channel_names or (
            f"Input {input_channel}",
            f"Output {output_channel}",
        )
        layout.addWidget(
            QLabel(f"{device.name}\nSend: {output_name}\nReturn: {input_name}")
        )
        intro = QLabel(
            "1. Disconnect the gear and speakers. Connect an RMS voltmeter to the cable that will feed the gear, after any reamp box. Start the sine, measure its RMS voltage, then apply the send calibration. The same output level will be used for capture and validation playback."
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)
        form = QFormLayout()
        self.measure_send = QComboBox()
        self.measure_send.addItem(f"Send 1 (Main): {output_name}", output_channel)
        self.measure_send.setItemData(0, "Send 1", Qt.ItemDataRole.UserRole + 1)
        self._send_voltages = {output_channel: send_voltage_reference}
        for source in additional_outputs:
            if source.get("channel") is None:
                continue
            self.measure_send.addItem(f"{source['name']} · output {source['channel']}", source["channel"])
            self.measure_send.setItemData(self.measure_send.count() - 1, source["name"], Qt.ItemDataRole.UserRole + 1)
            self._send_voltages[source["channel"]] = source.get("voltage_reference")
        form.addRow("Send output", self.measure_send)
        self.frequency = QDoubleSpinBox()
        self.frequency.setRange(20, 20000)
        self.frequency.setDecimals(1)
        self.frequency.setValue(frequency)
        self.frequency.setSuffix(" Hz")
        self.level = OutputLevelEdit(level)
        self.level.set_level_limit(output_level_max)
        level = self.level.level()
        self.volts = QDoubleSpinBox()
        self.volts.setDecimals(6)
        self.volts.setRange(0, 1000)
        self.volts.setSuffix(" V RMS")
        self.volts.setValue(voltage_at_output(self.send_voltage_reference, level) or 0.0)
        form.addRow("Sine frequency", self.frequency)
        form.addRow("Output level", self.level)
        form.addRow("Measured voltage", self.volts)
        layout.addLayout(form)
        row = QHBoxLayout()
        self.start = QPushButton("Start sine")
        self.stop = QPushButton("Stop sine")
        self.stop.setEnabled(False)
        self.start.clicked.connect(self.start_tone)
        self.stop.clicked.connect(self.stop_tone)
        row.addWidget(self.start)
        row.addWidget(self.stop)
        layout.addLayout(row)
        self.use_send = QPushButton("Apply Send 1 calibration")
        self.use_send.clicked.connect(self.apply_send)
        layout.addWidget(self.use_send)
        instruction = QLabel(
            "2. Stop the sine before reconnecting. Move the same cable directly to the selected return input, bypassing the gear. Keep the output setting unchanged, restart the sine and adjust input gain. If clipping is detected, lower the input gain before applying return calibration."
        )
        instruction.setWordWrap(True)
        layout.addWidget(instruction)
        self.measure_input = QComboBox()
        self.measure_input.addItem(f"Return 1 (Main): {input_name}", input_channel)
        self.measure_input.setItemData(0, "return", Qt.ItemDataRole.UserRole + 1)
        self.measure_input.setItemData(0, "Return 1", Qt.ItemDataRole.UserRole + 2)
        for source in additional_inputs:
            self.measure_input.addItem(f"{source['name']} · input {source['channel']}", source["channel"])
            index = self.measure_input.count() - 1
            self.measure_input.setItemData(index, "return", Qt.ItemDataRole.UserRole + 1)
            self.measure_input.setItemData(index, source["name"], Qt.ItemDataRole.UserRole + 2)
        if instrument_channel is not None:
            self.measure_input.addItem(f"Instrument: {instrument_name or instrument_channel}", instrument_channel)
            index = self.measure_input.count() - 1
            self.measure_input.setItemData(index, "instrument", Qt.ItemDataRole.UserRole + 1)
            self.measure_input.setItemData(index, "instrument", Qt.ItemDataRole.UserRole + 2)
        layout.addWidget(self.measure_input)
        instrument_instruction = QLabel(
            "3. To calibrate Instrument, stop the sine and move the same measured cable directly to the instrument input. Select Instrument above, confirm the direct cable, restart the sine and apply instrument calibration. Keep its input gain unchanged afterwards. This reference is used by Play."
            if instrument_channel is not None
            else "Configure Instrument input in Project & routing to calibrate it here."
        )
        instrument_instruction.setWordWrap(True)
        layout.addWidget(instrument_instruction)
        self.direct = QCheckBox(
            "Cable connected directly from reamp output to the selected measurement input"
        )
        layout.addWidget(self.direct)
        self.meter = QLabel(
            "Sine stopped. No audio is sent until Start sine is pressed."
        )
        self.meter.setWordWrap(True)
        layout.addWidget(self.meter)
        self.use_input = QPushButton("Apply Return 1 calibration")
        self.use_input.setEnabled(False)
        self.use_input.clicked.connect(self.apply_selected_input)
        layout.addWidget(self.use_input)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        close = QPushButton("Done")
        close.clicked.connect(self.reject)
        outer.addWidget(close)
        self.frequency.valueChanged.connect(self.update_tone)
        self.level.valueChanged.connect(self.update_tone)
        self.volts.valueChanged.connect(self.invalidate_voltage)
        self.direct.toggled.connect(self.update_return)
        self.measure_input.currentIndexChanged.connect(self.change_measurement_input)
        self.measure_send.currentIndexChanged.connect(self.change_send_output)

    def change_send_output(self, *_):
        self.send_measurement = self.last_measurement = None
        self.direct.setChecked(False)
        self.send_voltage_reference = self._send_voltages.get(self.measure_send.currentData())
        with QSignalBlocker(self.volts):
            self.volts.setValue(voltage_at_output(self.send_voltage_reference, self.level.level()) or 0.0)
        name = self.measure_send.currentData(Qt.ItemDataRole.UserRole + 1)
        self.use_send.setText(f"Apply {name} calibration")
        self.status.clear()
        self.update_return()

    def set_output_level_limit(self, maximum):
        if self.level.set_level_limit(maximum):
            self.update_tone()

    def change_measurement_input(self, *_):
        self.last_measurement = None
        self.direct.setChecked(False)
        self.update_return()

    def update_tone(self, *_):
        try:
            level = self.level.level()
            self.level_changed.emit(level)
            scaled = voltage_at_output(self.send_voltage_reference, level)
            if scaled is not None:
                with QSignalBlocker(self.volts):
                    self.volts.setValue(scaled)
            self.last_measurement = None
            if self.worker:
                self.worker.parameters = (self.frequency.value(), level)
            self.update_return()
        except ValueError as error:
            self.status.setText(str(error))

    def invalidate_voltage(self, *_):
        self.send_measurement = None
        self.send_voltage_reference = None
        self._send_voltages[self.measure_send.currentData()] = None
        self.update_return()

    def start_tone(self):
        try:
            MonoGuard(getattr(self.device, "host_api", None)).require()
            level = self.level.level()
            if level is None:
                raise ValueError(
                    "The output is muted (-inf). Choose a finite level to calibrate."
                )
            if self.worker:
                return
            self.last_measurement = None
            self.status.clear()
            self.level_changed.emit(level)
            self.worker = ToneWorker(
                self.device,
                self.measure_input.currentData(),
                self.measure_send.currentData(),
                self.blocksize,
                self.frequency.value(),
                level,
                self,
                recorder=self.recorder,
                rate=self.rate,
            )
            self.worker.measured.connect(self.measured)
            self.worker.failed.connect(self._tone_failed)
            self.worker.finished.connect(self.finished_tone)
            self.start.setEnabled(False)
            self.stop.setEnabled(True)
            self.measure_input.setEnabled(False)
            self.measure_send.setEnabled(False)
            self.meter.setText("Starting sine…")
            self.worker.start()
        except ValueError as error:
            self.status.setText(str(error))

    def _tone_failed(self, error):
        guard = getattr(self.worker, "mono_guard", None)
        if guard and guard.message:
            self._mono_invalidated = True
            self.last_measurement = None
            self.invalidate_voltage()
        self.status.setText(error)

    def stop_tone(self):
        if self.worker:
            self.worker.stopping.set()
            self.stop.setEnabled(False)
            self.last_measurement = None
            self.update_return()

    def finished_tone(self):
        self.worker.deleteLater()
        self.worker = None
        self.last_measurement = None
        self.start.setEnabled(True)
        self.stop.setEnabled(False)
        self.measure_input.setEnabled(True)
        self.measure_send.setEnabled(True)
        self.meter.setText("Sine stopped.")
        self.update_return()
        if self._closing:
            super().reject()

    def measured(self, result):
        guard = getattr(self.worker, "mono_guard", None)
        if guard and not guard.message and result.get("valid") and not result.get("clipping"):
            self._mono_invalidated = False
        self.last_measurement = result
        self.meter.setText(
            "Clipping detected: lower the selected input gain."
            if result.get("clipping")
            else (
                "Audio stream lost samples. Increase the interface buffer."
                if result.get("stream_error")
                else (
                    f"Measured input sine: {result['dbfs']:.3f} dBFS peak"
                    if result["valid"]
                    else "No clean sine detected. Check the direct cable and selected measurement input."
                )
            )
        )
        self.update_return()

    def apply_send(self):
        try:
            MonoGuard(getattr(self.device, "host_api", None)).require()
            guard = getattr(self.worker, "mono_guard", None)
            if guard:
                guard.require()
            if self._mono_invalidated:
                raise ValueError("Restart the sine and remeasure the voltage after disabling system mono audio.")
            level = self.level.level()
            if level is None:
                raise ValueError("Choose a finite output level before calibrating.")
            dbu = volts_to_dbu(self.volts.value())
            self.level_changed.emit(level)
            self.send_measurement = (dbu, self.frequency.value(), level)
            self.send_voltage_reference = (level, self.volts.value())
            self.last_measurement = None
            channel = self.measure_send.currentData()
            self._send_voltages[channel] = self.send_voltage_reference
            self.send_output_calibrated.emit(channel, dbu)
            if channel == self.channels[1]:
                self.send_calibrated.emit(dbu)
            name = self.measure_send.currentData(Qt.ItemDataRole.UserRole + 1)
            self.status.setText(
                f"{name} calibrated: {volts_to_dbu(self.volts.value()):.3f} dBu at this capture output setting."
            )
            self.update_return()
        except ValueError as error:
            self.status.setText(str(error))

    def return_ready(self):
        try:
            parameters = (self.frequency.value(), self.level.level())
        except ValueError:
            return False
        result = self.last_measurement or {}
        return bool(
            self.worker
            and not self.worker.stopping.is_set()
            and not self._mono_invalidated
            and self.direct.isChecked()
            and self.send_measurement
            and self.send_measurement[1:] == parameters
            and result.get("valid")
            and not result.get("clipping")
            and (result.get("frequency"), result.get("level")) == parameters
        )

    def update_return(self, *_):
        self.use_input.setEnabled(self.return_ready())
        name = self.measure_input.currentData(Qt.ItemDataRole.UserRole + 2)
        self.use_input.setText(f"Apply {name} calibration")

    def apply_selected_input(self):
        message = mono_message(getattr(self.device, "host_api", None), blocking_only=True)
        guard = getattr(self.worker, "mono_guard", None)
        if message or (guard and guard.check(force=True)):
            self.status.setText(message or guard.message)
            self.last_measurement = None
            self.update_return()
            return
        if not self.return_ready():
            return
        reference = self.send_measurement[0] - self.last_measurement["dbfs"]
        kind = self.measure_input.currentData(Qt.ItemDataRole.UserRole + 1)
        channel = self.measure_input.currentData()
        name = self.measure_input.currentData(Qt.ItemDataRole.UserRole + 2)
        self.measurement_calibrated.emit(kind, channel, reference)
        if kind == "instrument":
            self.instrument_calibrated.emit(reference)
        elif channel == self.channels[0]:
            self.return_calibrated.emit(reference)
        self.status.setText(f"{name} calibrated: {reference:.3f} dBu at 0 dBFS.")

    def reject(self):
        if self.worker:
            self._closing = True
            self.stop_tone()
        else:
            super().reject()

    def closeEvent(self, event):
        if self.worker:
            self.reject()
            event.ignore()
        else:
            event.accept()
