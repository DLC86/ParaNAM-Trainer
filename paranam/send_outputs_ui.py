"""Additional physical sends and their independent calibration references."""

import re

from PySide6.QtCore import QSignalBlocker, QTimer, Qt
from PySide6.QtWidgets import QCheckBox, QComboBox, QHBoxLayout, QLabel

from .numeric import SendCalibrationSpinBox


class SendOutputsActions:
    def _send_channels(self):
        # These selectors already contain the selected interface's physical names.
        combo = self.output_channel
        return [(combo.itemData(i), combo.itemText(i)) for i in range(combo.count())
                if combo.itemData(i) is not None]

    def _refresh_send_rows(self):
        if not hasattr(self, "_send_calibration_form"):
            return
        channels = self._send_channels()
        sources = self._send_outputs
        key = (tuple(channels), repr(sources))
        if key == self._send_rows_key:
            for row, source in zip(self._send_rows, sources):
                row["source"] = source
            self._update_send_channel_choices()
            return
        for row in self._send_rows:
            self._send_routing_form.removeRow(row["name"])
            self._send_calibration_form.removeRow(row["check"])
        self._send_rows = []
        for index, source in enumerate(sources):
            name = QLabel(source["name"])
            layout = QHBoxLayout()
            layout.setContentsMargins(0, 0, 0, 0)
            combo = QComboBox()
            combo.setMaximumWidth(560)
            combo.addItem("None", None)
            for channel, caption in channels:
                combo.addItem(caption, channel)
            selected = source.get("channel")
            if selected is not None and combo.findData(selected) < 0:
                combo.addItem(f"Output {selected} (unavailable)", selected)
            combo.setCurrentIndex(max(0, combo.findData(selected)))
            remove = self._small_audio_button("Remove", lambda _, source=source: self.remove_send_output(source["name"]))
            layout.setSpacing(12)
            layout.addWidget(combo, 0, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
            layout.addWidget(remove, 0, Qt.AlignmentFlag.AlignVCenter)
            layout.addStretch(1)
            self._send_routing_form.insertRow(1 + index, name, layout)
            check = QCheckBox(f"{source['name']} level")
            field = SendCalibrationSpinBox()
            field.setMaximumWidth(260)
            field.setRange(-200, 200)
            field.setDecimals(3)
            field.setSuffix(" dBu")
            reference = source.get("input_level_dbu")
            value = reference if reference is not None else source.get("calibration_value_dbu")
            field.setValue(12 if value is None else value)
            check.setChecked(reference is not None)
            self._send_calibration_form.insertRow(1 + index, check, field)
            row = dict(source=source, name=name, channel=combo, check=check, field=field, remove=remove)
            self._send_rows.append(row)
            combo.currentIndexChanged.connect(lambda _, row=row: self._send_channel_changed(row))
            check.toggled.connect(lambda _, row=row: self._send_reference_changed(row))
            field.valueChanged.connect(lambda _, row=row: self._send_reference_changed(row))
        self._send_rows_key = key
        self._update_send_channel_choices()
        self._refresh_send_calibration_labels()
        self._schedule_settings_alignment()

    def _reserved_send_channels(self):
        return {self.output_channel.currentData(),
                self.loop_output.currentData() if self.loop_enabled.isChecked() else None,
                self.monitor_left.currentData(), self.monitor_right.currentData()}

    def _update_send_channel_choices(self):
        for row in self._send_rows:
            used = self._reserved_send_channels()
            used.update(r["source"].get("channel") for r in self._send_rows if r is not row)
            for index in range(row["channel"].count()):
                channel = row["channel"].itemData(index)
                row["channel"].model().item(index).setEnabled(channel is None or channel not in used)

    def add_send_output(self):
        if self.busy():
            return
        used = self._reserved_send_channels()
        used.update(s.get("channel") for s in self._send_outputs)
        numbers = [int(m[1]) for s in self._send_outputs if (m := re.fullmatch(r"Send (\d+)", s["name"]))]
        number = max([1, *numbers]) + 1
        channel = next((c for c, _ in self._send_channels() if c not in used), None)
        self._send_outputs.append(dict(channel=channel, name=f"Send {number}", input_level_dbu=None))
        self._refresh_send_rows()
        self.save_audio()

    def remove_send_output(self, name):
        if self.busy():
            return
        self._send_outputs = [s for s in self._send_outputs if s["name"] != name]
        QTimer.singleShot(0, self._finish_send_removal)

    def _finish_send_removal(self):
        self._refresh_send_rows()
        self.save_audio()

    def _send_channel_changed(self, row):
        channel = row["channel"].currentData()
        used = self._reserved_send_channels()
        used.update(r["source"].get("channel") for r in self._send_rows if r is not row)
        if channel is not None and channel in used:
            with QSignalBlocker(row["channel"]):
                row["channel"].setCurrentIndex(max(0, row["channel"].findData(row["source"].get("channel"))))
            return
        row["source"]["channel"] = channel
        self._update_send_channel_choices()
        self.save_audio()

    def _send_reference_changed(self, row):
        source = row["source"]
        source["calibration_value_dbu"] = row["field"].value()
        source["input_level_dbu"] = row["field"].value() if row["check"].isChecked() else None
        level = self.capture_level.level()
        if level is not None:
            source["dbu_reference"] = (level, row["field"].value())
        self._update_send_level_limit()
        self.save_calibration()
        self._sync_settings_audio()

    def _scale_send_references(self, level):
        if level is None:
            return
        for row in self._send_rows:
            source = row["source"]
            reference = source.get("dbu_reference")
            if reference is None or not row["check"].isChecked():
                continue
            measured_level, dbu = reference
            with QSignalBlocker(row["field"]):
                row["field"].setValue(dbu + level - measured_level)
            source["input_level_dbu"] = source["calibration_value_dbu"] = row["field"].value()

    def _effective_send_outputs(self):
        main = self.input_dbu.value() if self.input_calibration.isChecked() else None
        return [dict(source, level_offset_db=(main - source["input_level_dbu"]
                     if main is not None and source.get("input_level_dbu") is not None else 0.0))
                for source in self._send_outputs]

    def _update_send_level_limit(self):
        from nam.capture._send_outputs import maximum_output_level
        if getattr(self, "_updating_send_level_limit", False):
            return
        self._updating_send_level_limit = True
        try:
            maximum = maximum_output_level(self._effective_send_outputs())
            if self.capture_level.set_level_limit(maximum):
                self.save_capture_level()
            dialog = getattr(self, "_level_calibration_dialog", None)
            if dialog is not None:
                dialog.set_output_level_limit(maximum)
            self._refresh_send_calibration_labels()
        finally:
            self._updating_send_level_limit = False

    def _refresh_send_calibration_labels(self):
        if not hasattr(self, "capture_level"):
            return

        def caption(name, value, reference):
            # The field is the uncorrected calibration reference, even when
            # playback uses a different, compensated level on this Send.
            level = (reference[0] + value - reference[1] if reference is not None
                     else self.capture_level.level())
            text = f"{0.0 if level is None else level:.3f}".rstrip("0").rstrip(".")
            if text == "-0":
                text = "0"
            return f"{name} level at {text.replace('-', '−')} dBFS"

        self.input_calibration.setText(caption("Send 1", self.input_dbu.value(), self._send_dbu_reference))
        for row in self._send_rows:
            row["check"].setText(caption(row["source"]["name"], row["field"].value(), row["source"].get("dbu_reference")))
            source = row["source"]
            active = (self.input_calibration.isChecked() and source.get("input_level_dbu") is not None
                      and source.get("channel") is not None)
            row["field"].set_correction(self.input_dbu.value() - source["input_level_dbu"] if active else None)
        self._schedule_settings_alignment()

    def _apply_selected_send_calibration(self, channel, value, volts):
        if channel == self.output_channel.currentData():
            self._apply_send_calibration(value, volts)
            return
        row = next((r for r in self._send_rows if r["source"].get("channel") == channel), None)
        if row is not None:
            row["source"]["voltage_reference"] = (self.capture_level.level(), volts)
            with QSignalBlocker(row["field"]), QSignalBlocker(row["check"]):
                row["field"].setValue(value)
                row["check"].setChecked(True)
            self._send_reference_changed(row)
