"""Decimal entry accepts either separator, including paste, in every locale."""

from PySide6.QtCore import QEvent, Qt
from PySide6.QtWidgets import QDoubleSpinBox, QLabel


class DecimalSpinBox(QDoubleSpinBox):
    def _decimal_text(self, text):
        return text.replace(".", self.locale().decimalPoint()).replace(
            ",", self.locale().decimalPoint()
        )

    def validate(self, text, position):
        return super().validate(self._decimal_text(text), position)

    def valueFromText(self, text):
        return super().valueFromText(self._decimal_text(text))

    def fixup(self, text):
        return super().fixup(self._decimal_text(text))


class SendCalibrationSpinBox(DecimalSpinBox):
    """Editable dBu reference with a separate, muted compensation annotation."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumWidth(200)
        self.correction_label = QLabel(self.lineEdit())
        self.correction_label.setAccessibleName("Send compensation in dB")
        self.correction_label.setStyleSheet("QLabel { color: #969696; background: transparent; border: none; padding: 0; }")
        self.correction_label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.correction_label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.lineEdit().installEventFilter(self)
        self.lineEdit().textChanged.connect(self._layout_correction)
        self.set_correction(None)

    def set_correction(self, offset):
        value = ""
        if offset is not None:
            value = "0" if offset == 0 else f"{offset:+.3f}".rstrip("0").rstrip(".")
        text = f"({value})" if value else ""
        if self.correction_label.text() != text:
            self.correction_label.setText(text)
        self.correction_label.setVisible(bool(text))
        self._layout_correction()

    def _layout_correction(self, *_):
        edit = self.lineEdit()
        width = self.correction_label.sizeHint().width() if self.correction_label.text() else 0
        margins = edit.textMargins()
        reserved = width + 6 if width else 0
        if margins.right() != reserved:
            edit.setTextMargins(margins.left(), margins.top(), reserved, margins.bottom())
        left = margins.left() + edit.fontMetrics().horizontalAdvance(edit.text()) + 6
        left = min(left, edit.width() - width - 2)
        self.correction_label.setGeometry(max(0, left), 0, width, edit.height())

    def eventFilter(self, watched, event):
        if (hasattr(self, "correction_label") and watched is self.lineEdit()
                and event.type() in (QEvent.Type.Resize, QEvent.Type.FontChange, QEvent.Type.StyleChange)):
            self._layout_correction()
        return super().eventFilter(watched, event)
