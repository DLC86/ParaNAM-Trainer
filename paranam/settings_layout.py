"""Shared sizing and alignment for routing and calibration rows."""

from PySide6.QtCore import QEvent, QObject, Qt, QTimer
from PySide6.QtWidgets import QFormLayout, QLabel, QPushButton


class _SettingsGeometry(QObject):
    def eventFilter(self, watched, event):
        if event.type() in (QEvent.Type.Resize, QEvent.Type.LayoutRequest):
            self.parent()._schedule_settings_alignment()
        return False


class SettingsLayoutActions:
    @staticmethod
    def _settings_form():
        form = QFormLayout()
        form.setHorizontalSpacing(12)
        form.setVerticalSpacing(8)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        return form

    @staticmethod
    def _small_audio_button(text, callback):
        widget = QPushButton(text)
        widget.setFixedSize(84, 28)
        widget.setStyleSheet("QPushButton { min-width: 84px; max-width: 84px; min-height: 28px; max-height: 28px; padding: 0; }")
        widget.clicked.connect(callback)
        return widget

    def _install_settings_alignment(self):
        grid = self._additional_audio_grid
        grid.setColumnStretch(1, 0)
        grid.setColumnStretch(3, 0)
        grid.setColumnStretch(4, 1)
        for index in range(grid.count()):
            grid.itemAt(index).setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self._settings_alignment_timer = QTimer(self, singleShot=True, interval=0)
        self._settings_alignment_timer.timeout.connect(self._align_settings_controls)
        self._settings_geometry = _SettingsGeometry(self)
        for panel in (self.audio_card, self.calibration_card):
            panel.installEventFilter(self._settings_geometry)
        self._schedule_settings_alignment()

    def _schedule_settings_alignment(self):
        timer = getattr(self, "_settings_alignment_timer", None)
        if timer is not None and not timer.isActive():
            timer.start()

    @staticmethod
    def _form_labels(forms):
        return [item.widget() for form in forms for row in range(form.rowCount())
                if (item := form.itemAt(row, QFormLayout.ItemRole.LabelRole)) is not None
                and item.widget() is not None]

    @staticmethod
    def _align_labels(labels):
        width = max((label.sizeHint().width() for label in labels), default=0)
        for label in labels:
            if label.width() != width or label.minimumWidth() != width:
                label.setFixedWidth(width)
            if label.minimumHeight() != 38:
                label.setFixedHeight(38)
            if isinstance(label, QLabel):
                label.setWordWrap(False)
                label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        return width

    @staticmethod
    def _size_fields(fields, width):
        for field in fields:
            if field.minimumWidth() != width or field.maximumWidth() != width:
                field.setFixedWidth(width)
            if field.minimumHeight() != 38 or field.maximumHeight() != 38:
                field.setFixedHeight(38)

    def _align_settings_controls(self):
        left = self._form_labels((self._interface_form, self._send_routing_form, self._audio_routing_form))
        left = [label for label in left if not label.isHidden()]
        left += self._routing_left_labels
        left_width = self._align_labels(left)
        right_width = self._align_labels(self._routing_right_labels)
        available = max(600, self.audio_card.width() - 44)
        width = max(180, min(560, (available - left_width - right_width - 36) // 2))
        fields = [self.device, self.output_channel, self.input_channel, self.instrument_input,
                  self.buffer, self.monitor_left, self.monitor_right, self.loop_output, self.loop_input]
        if not self.output_device.isHidden():
            fields.append(self.output_device)
        fields += [row["channel"] for row in (*self._send_rows, *self._return_rows)]
        self._size_fields(fields, width)
        for widget in (self.add_output_button, self.add_input_button):
            if widget.minimumWidth() != width or widget.maximumWidth() != width:
                widget.setFixedWidth(width)

        left_forms = (self._calibration_top_left, self._send_calibration_form)
        right_forms = (self._calibration_top_right, self._return_calibration_form)
        left_width = self._align_labels(self._form_labels(left_forms))
        right_width = self._align_labels(self._form_labels(right_forms))
        available = max(600, self.calibration_card.width() - 44)
        width = max(200, min(260, (available - left_width - right_width - 48) // 2))
        fields = [self.capture_level, self.input_dbu, self.output_dbu, self.instrument_dbu]
        fields += [row["field"] for row in (*self._send_rows, *self._return_rows)]
        self._size_fields(fields, width)
