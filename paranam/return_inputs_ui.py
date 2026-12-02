"""Inline Return routing and calibration controls shared with the guided dialog."""

import re
from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtWidgets import QCheckBox, QComboBox, QHBoxLayout, QLabel
from .numeric import DecimalSpinBox


class ReturnInputsActions:
    def _refresh_return_rows(self):
        if not hasattr(self, "_return_calibration_form"):
            return
        from .capture_inputs_ui import interface_channels
        channels = interface_channels(self)
        primary = self.input_channel.currentData()
        sources = [s for s in self._capture_inputs if s.get("channel") != primary or primary is None]
        key = (tuple(channels), primary, tuple((s.get("channel"), s["name"], s.get("output_level_dbu"),
                                               s.get("calibration_value_dbu")) for s in sources))
        if key == self._return_rows_key:
            self._capture_inputs = sources
            for row, source in zip(self._return_rows, sources):
                row["source"] = source
            self._update_return_channel_choices()
            return
        for row in self._return_rows:
            self._audio_routing_form.removeRow(row["name"])
            self._return_calibration_form.removeRow(row["check"])
        self._return_rows = []
        self._capture_inputs = sources
        for index, source in enumerate(sources):
            name = QLabel(source["name"])
            name.setAccessibleName("Return name")
            layout = QHBoxLayout()
            layout.setContentsMargins(0, 0, 0, 0)
            combo = QComboBox()
            combo.setMaximumWidth(560)
            combo.addItem("None", None)
            for channel, caption in channels:
                combo.addItem(caption, channel)
            selected = source.get("channel")
            if selected is not None and combo.findData(selected) < 0:
                combo.addItem(f"Input {selected} (unavailable)", selected)
            combo.setCurrentIndex(max(0, combo.findData(selected)))
            remove = self._small_audio_button("Remove", lambda _, source=source: self.remove_return_input(source["name"]))
            layout.setSpacing(12)
            layout.addWidget(combo, 0, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
            layout.addWidget(remove, 0, Qt.AlignmentFlag.AlignVCenter)
            layout.addStretch(1)
            self._audio_routing_form.insertRow(1 + index, name, layout)
            check = QCheckBox(f"{source['name']} level at 0 dBFS")
            field = DecimalSpinBox()
            field.setMaximumWidth(260)
            field.setRange(-200, 200)
            field.setDecimals(3)
            field.setSuffix(" dBu")
            reference = source.get("output_level_dbu")
            field.setValue(reference if reference is not None else (source.get("calibration_value_dbu") if source.get("calibration_value_dbu") is not None else 12))
            check.setChecked(reference is not None)
            self._return_calibration_form.insertRow(1 + index, check, field)
            row = dict(source=source, name=name, channel=combo, check=check, field=field, remove=remove)
            self._return_rows.append(row)
            combo.currentIndexChanged.connect(lambda _, row=row: self._return_channel_changed(row))
            check.toggled.connect(lambda _, row=row: self._return_reference_changed(row))
            field.valueChanged.connect(lambda _, row=row: self._return_reference_changed(row))
        self._return_rows_key = key
        self._update_return_channel_choices()
        self._schedule_settings_alignment()

    def _update_return_channel_choices(self):
        for row in self._return_rows:
            used = {self.input_channel.currentData(),
                    self.loop_input.currentData() if self.loop_enabled.isChecked() else None}
            used.update(r["source"].get("channel") for r in self._return_rows if r is not row)
            for index in range(row["channel"].count()):
                channel = row["channel"].itemData(index)
                row["channel"].model().item(index).setEnabled(channel is None or channel not in used)

    def add_return_input(self):
        if self.busy():
            return
        from .capture_inputs_ui import interface_channels
        used = {self.input_channel.currentData(), self.loop_input.currentData() if self.loop_enabled.isChecked() else None}
        used.update(s.get("channel") for s in self._capture_inputs)
        numbers = [int(m[1]) for s in self._capture_inputs if (m := re.fullmatch(r"Return (\d+)", s["name"]))]
        number = max([1, *numbers]) + 1
        names = {s["name"].casefold() for s in self._capture_inputs}
        while f"return {number}" in names:
            number += 1
        channel = next((c for c, _ in interface_channels(self) if c not in used), None)
        self._capture_inputs.append(dict(channel=channel, name=f"Return {number}", output_level_dbu=None))
        self._refresh_return_rows()
        self.save_audio()

    def remove_return_input(self, name):
        if self.busy():
            return
        self._capture_inputs = [s for s in self._capture_inputs if s["name"] != name]
        # The clicked button must survive its own Qt signal handler.
        from PySide6.QtCore import QTimer
        QTimer.singleShot(0, self._finish_return_removal)

    def _finish_return_removal(self):
        self._refresh_return_rows()
        self.save_audio()

    def _return_channel_changed(self, row):
        channel = row["channel"].currentData()
        used = {self.input_channel.currentData(), self.loop_input.currentData() if self.loop_enabled.isChecked() else None}
        used.update(r["source"].get("channel") for r in self._return_rows if r is not row)
        if channel is not None and channel in used:
            with QSignalBlocker(row["channel"]):
                row["channel"].setCurrentIndex(max(0, row["channel"].findData(row["source"].get("channel"))))
            return
        row["source"]["channel"] = channel
        self._update_return_channel_choices()
        self.save_audio()

    def _return_reference_changed(self, row):
        row["source"]["calibration_value_dbu"] = row["field"].value()
        row["source"]["output_level_dbu"] = row["field"].value() if row["check"].isChecked() else None
        self.save_calibration()

    def _apply_measurement_calibration(self, kind, channel, value):
        if kind == "instrument":
            self.apply_instrument_calibration(value)
        elif channel == self.input_channel.currentData():
            self._apply_level_calibration(self.output_calibration, self.output_dbu, value)
        else:
            row = next((r for r in self._return_rows if r["source"].get("channel") == channel), None)
            if row is not None:
                with QSignalBlocker(row["field"]), QSignalBlocker(row["check"]):
                    row["field"].setValue(value)
                    row["check"].setChecked(True)
                self._return_reference_changed(row)
