"""Small native widgets for navigation, recent projects and capture selection."""

import math

from PySide6.QtCore import Qt, QSize, QRectF, QPointF, QObject, QEvent
from PySide6.QtGui import (
    QColor,
    QBrush,
    QFont,
    QFontMetrics,
    QIcon,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QPalette,
    QRegion,
)
from PySide6.QtWidgets import (
    QApplication,
    QTableWidget,
    QStyledItemDelegate,
    QStyle,
    QStyleOptionViewItem,
    QWidget,
    QComboBox,
    QListWidget,
)


class _DisabledButtonTestClick(QObject):
    """Private Ctrl+Shift+left click on a genuinely disabled button.

    Disabled Qt widgets may route mouse events to their parent. Filter only
    the button and its direct container, not every event in the application.
    Normal mouse/keyboard activation and the disabled appearance stay intact.
    """

    def __init__(self, button, callback):
        super().__init__(button)
        self.button = button
        self.callback = callback
        self._pressed = False
        self._container = None
        button.installEventFilter(self)
        self._sync_container()

    def _sync_container(self):
        # Qt can omit ParentAboutToChange (e.g. for an unshown widget).
        # Track the actual filter target and remove it on ParentChange.
        parent = self.button.parentWidget()
        if parent is self._container:
            return
        if self._container is not None:
            self._container.removeEventFilter(self)
        self._container = parent
        self._pressed = False
        if parent is not None:
            parent.installEventFilter(self)

    def eventFilter(self, receiver, event):
        kind = event.type()
        # The footer layout adopts the button after construction.
        if receiver is self.button:
            if kind == QEvent.Type.ParentChange:
                self._sync_container()
            elif kind == QEvent.Type.Hide:
                self._pressed = False
        if kind not in (QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonRelease):
            return False
        if event.button() != Qt.MouseButton.LeftButton:
            return False
        button = self.button
        inside = (
            isinstance(receiver, QWidget)
            and (receiver is button or receiver.isAncestorOf(button))
            and button.isVisible() and not button.isEnabled()
            and QApplication.activeModalWidget() is None
            and QApplication.activePopupWidget() is None
            and button.rect().contains(button.mapFromGlobal(event.globalPosition().toPoint()))
            and event.modifiers() == (Qt.KeyboardModifier.ControlModifier |
                                      Qt.KeyboardModifier.ShiftModifier)
        )
        if kind == QEvent.Type.MouseButtonPress:
            self._pressed = inside
            return inside
        pressed, self._pressed = self._pressed, False
        if pressed and inside:
            self.callback()
            return True
        return False


class SwitchInputOverlay(QWidget):
    """Only the input selector covers the native list item and receives clicks."""

    def __init__(self):
        super().__init__()
        self.setObjectName("switchInputOverlay")
        self.setStyleSheet("QWidget#switchInputOverlay { background: transparent; }")
        self.input_combo = QComboBox(self)
        self.input_combo.setFixedHeight(38)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        width = max(100, (self.width() - 12) // 2)
        self.input_combo.setGeometry(self.width() - width - 6, max(0, (self.height() - 38) // 2), width, 38)
        self.setMask(QRegion(self.input_combo.geometry()))


class SwitchPositionsList(QListWidget):
    """Keep selectors separate from Qt's own temporary rename editors."""

    def __init__(self):
        super().__init__()
        self._input_overlays = {}
        for signal in (self.model().dataChanged, self.model().layoutChanged, self.model().rowsInserted):
            signal.connect(self._position_input_overlays)

    def setItemWidget(self, item, widget):
        widget.setParent(self.viewport())
        self._input_overlays[id(item)] = item, widget
        self._position_input_overlays()

    def itemWidget(self, item):
        entry = self._input_overlays.get(id(item))
        return entry[1] if entry is not None else None

    def removeItemWidget(self, item):
        entry = self._input_overlays.pop(id(item), None)
        if entry is not None:
            entry[1].hide()

    def clear(self):
        for item, widget in self._input_overlays.values():
            widget.hide()
            widget.deleteLater()
        self._input_overlays.clear()
        super().clear()

    def takeItem(self, row):
        item = self.item(row)
        widget = self.itemWidget(item)
        self.removeItemWidget(item)
        if widget is not None:
            widget.deleteLater()
        return super().takeItem(row)

    def _position_input_overlays(self, *_):
        for item, widget in getattr(self, "_input_overlays", {}).values():
            bounds = self.visualItemRect(item)
            visible = bounds.isValid() and bounds.intersects(self.viewport().rect())
            if visible:
                widget.setGeometry(bounds)
            widget.setVisible(visible)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._position_input_overlays()

    def scrollContentsBy(self, dx, dy):
        super().scrollContentsBy(dx, dy)
        self._position_input_overlays()


class SwitchPositionDelegate(QStyledItemDelegate):
    """Use native item rendering/editing, reserving room for an optional input."""

    def paint(self, painter, option, index):
        view = self.parent()
        overlay = view.itemWidget(view.item(index.row()))
        if overlay is None:
            return super().paint(painter, option, index)
        styled = QStyleOptionViewItem(option)
        self.initStyleOption(styled, index)
        bounds = view.style().subElementRect(QStyle.SubElement.SE_ItemViewItemText, styled, view)
        right = overlay.geometry().x() + overlay.input_combo.x() - 6
        styled.text = styled.fontMetrics.elidedText(styled.text, Qt.TextElideMode.ElideRight,
                                                   max(0, right - bounds.left()))
        view.style().drawControl(QStyle.ControlElement.CE_ItemViewItem, styled, painter, view)

    def updateEditorGeometry(self, editor, option, index):
        super().updateEditorGeometry(editor, option, index)
        view = self.parent()
        overlay = view.itemWidget(view.item(index.row()))
        if overlay is not None:
            bounds = editor.geometry()
            bounds.setRight(overlay.geometry().x() + overlay.input_combo.x() - 6)
            editor.setGeometry(bounds)


class PreserveSelectionTextDelegate(QStyledItemDelegate):
    """Keep each table cell's original foreground color when its row is selected."""

    def initStyleOption(self, option, index):
        super().initStyleOption(option, index)
        brush = index.data(Qt.ItemDataRole.ForegroundRole)
        if brush is not None:
            for group in (
                QPalette.ColorGroup.Active,
                QPalette.ColorGroup.Inactive,
                QPalette.ColorGroup.Disabled,
            ):
                option.palette.setBrush(group, QPalette.ColorRole.HighlightedText, brush)


    def paint(self, painter, option, index):
        if not option.state & QStyle.StateFlag.State_Selected:
            return super().paint(painter, option, index)

        # Qt's native styles (and QStyleSheetStyle) can paint the OS selection
        # blue even when State_Selected is removed from a copied style option.
        # Capture and Queue cells contain plain text; paint BOTH the selected
        # background and the original ForegroundRole ourselves so the result
        # is identical on Windows, Linux, and macOS.
        foreground = index.data(Qt.ItemDataRole.ForegroundRole)
        brush = (
            foreground if isinstance(foreground, QBrush)
            else QBrush(foreground)
            if isinstance(foreground, QColor)
            else option.palette.brush(QPalette.ColorRole.Text)
        )
        painter.save()
        painter.setClipRect(option.rect)
        painter.fillRect(option.rect, QColor("#3f3f3f"))
        painter.setPen(brush.color())
        painter.setFont(option.font)
        text_rect = option.rect.adjusted(5, 0, -5, 0)
        alignment = index.data(Qt.ItemDataRole.TextAlignmentRole)
        if alignment is None:
            alignment = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        text = str(index.data(Qt.ItemDataRole.DisplayRole) or "")
        text = painter.fontMetrics().elidedText(
            text, Qt.TextElideMode.ElideRight, max(0, text_rect.width())
        )
        painter.drawText(text_rect, alignment, text)
        painter.restore()


class CaptureTable(QTableWidget):
    @property
    def selection_locked(self):
        return getattr(self, "_selection_locked", False)

    @selection_locked.setter
    def selection_locked(self, value):
        self._selection_locked = value
        self.verticalHeader().setSectionsClickable(not value)
        self.horizontalHeader().setSectionsClickable(not value)

    def mousePressEvent(self, event):
        if self.selection_locked:
            event.accept()
        else:
            super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event):
        if self.selection_locked:
            event.accept()
        else:
            super().mouseDoubleClickEvent(event)

    def mouseReleaseEvent(self, event):
        if self.selection_locked:
            event.accept()
        else:
            super().mouseReleaseEvent(event)

    def keyPressEvent(self, event):
        if self.selection_locked:
            scrollbar = self.verticalScrollBar()
            delta = {
                Qt.Key.Key_Down: scrollbar.singleStep(),
                Qt.Key.Key_Up: -scrollbar.singleStep(),
                Qt.Key.Key_PageDown: scrollbar.pageStep(),
                Qt.Key.Key_PageUp: -scrollbar.pageStep(),
            }.get(event.key())
            if delta is not None:
                scrollbar.setValue(scrollbar.value() + delta)
            event.accept()
        else:
            super().keyPressEvent(event)


class RecentProjectDelegate(QStyledItemDelegate):
    @staticmethod
    def fonts():
        title = QFont("Inter")
        title.setPixelSize(16)
        title.setWeight(QFont.Weight.Bold)
        path = QFont("Inter")
        path.setPixelSize(12)
        path.setWeight(QFont.Weight.Normal)
        return title, path

    def sizeHint(self, option, index):
        title, path = self.fonts()
        return QSize(
            200, QFontMetrics(title).height() + QFontMetrics(path).height() + 30
        )

    def paint(self, painter, option, index):
        title, _, path = str(index.data() or "").partition("\n")
        painter.save()
        # Avoid QStyleSheetStyle applying its item padding/font/clip a second time.
        painter.fillRect(
            option.rect,
            QColor(
                "#3f3f3f"
                if option.state & QStyle.StateFlag.State_Selected
                else "#171717"
            ),
        )
        painter.setPen(QColor("#2d2d2d"))
        painter.drawLine(option.rect.bottomLeft(), option.rect.bottomRight())
        title_font, path_font = self.fonts()
        bounds = option.rect.adjusted(16, 12, -16, -12)
        title_height = QFontMetrics(title_font).height()
        painter.setFont(title_font)
        painter.setPen(QColor("#f0f0f0"))
        painter.drawText(
            bounds.adjusted(0, 0, 0, -(bounds.height() - title_height)),
            Qt.AlignmentFlag.AlignVCenter,
            painter.fontMetrics().elidedText(
                title, Qt.TextElideMode.ElideRight, bounds.width()
            ),
        )
        painter.setFont(path_font)
        painter.setPen(QColor("#a0a0a0"))
        painter.drawText(
            bounds.adjusted(0, title_height + 6, 0, 0),
            Qt.AlignmentFlag.AlignVCenter,
            painter.fontMetrics().elidedText(
                path, Qt.TextElideMode.ElideMiddle, bounds.width()
            ),
        )
        painter.restore()


def navigation_icon(kind):
    icon = QIcon()
    # Dense network nodes and the guitar's overlapping outlines need a darker
    # optical tint to match the perceived gray of the lighter outline glyphs.
    inactive = "#808080" if kind in (3, 5) else "#b0b0b0"
    for state, color in ((QIcon.State.Off, inactive), (QIcon.State.On, "#ef3636")):
        pixmap = QPixmap(48, 48)
        pixmap.fill(Qt.GlobalColor.transparent)
        p = QPainter(pixmap)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.scale(2, 2)
        p.setPen(
            QPen(QColor(color), 1.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        )
        p.setBrush(Qt.BrushStyle.NoBrush)
        if kind == 0:  # Projects folder.
            p.drawRoundedRect(QRectF(2, 7, 20, 14), 2, 2)
            p.drawPolyline(
                [QPointF(3, 7), QPointF(3, 3), QPointF(10, 3), QPointF(13, 7)]
            )
        elif kind == 1:  # Knob.
            p.drawArc(QRectF(3, 3, 18, 18), 220 * 16, -260 * 16)
            p.drawEllipse(QRectF(6, 6, 12, 12))
            p.drawLine(12, 12, 15, 8)
        elif kind == 2:  # Capture waveform.
            for x, height in ((3, 3), (7, 7), (11, 10), (15, 5), (19, 8), (23, 2)):
                p.drawLine(x, 12 - height, x, 12 + height)
        elif kind == 3:  # Neural network.
            for a in (6, 18):
                for b in (4, 12, 20):
                    p.drawLine(3, a, 12, b)
                    p.drawLine(12, b, 21, a)
            # Keep nodes in the same icon layer as the links: the inactive icon
            # is grey and the complete neural-network glyph becomes red on Train.
            p.setBrush(QColor(color))
            for x, ys in ((3, (6, 18)), (12, (4, 12, 20)), (21, (6, 18))):
                for y in ys:
                    p.drawEllipse(QPointF(x, y), 2, 2)
        elif kind == 4:  # Queue.
            for y in (5, 12, 19):
                p.drawEllipse(QPointF(4, y), 1, 1)
                p.drawLine(9, y, 21, y)
        elif kind == 5:  # Guitar.
            p.save()
            p.translate(12, 12)
            p.rotate(38)
            p.drawRoundedRect(QRectF(-1, -9, 2, 11), 0.4, 0.4)
            p.drawRoundedRect(QRectF(-1, -12, 3, 4), 0.8, 0.8)
            body = QPainterPath(QPointF(-1, 1))
            body.cubicTo(-3, 1, -2, -5, -4, -3)
            body.cubicTo(-7, 0, -3, 1, -6, 5)
            body.cubicTo(-9, 12, 8, 13, 6, 5)
            body.cubicTo(5, 2, 3, 3, 4, 0)
            body.cubicTo(5, -4, 2, -3, 1, 1)
            body.closeSubpath()
            p.drawPath(body)
            p.drawLine(-2, 4, 2, 4)
            p.drawLine(-2, 7, 2, 7)
            p.restore()
        elif kind == 6:  # Settings cog, with eight solid teeth.
            outline = QPainterPath()
            for i in range(32):
                angle = math.radians(i * 360 / 32 - 5.625)
                radius = 10 if i % 4 in (0, 1) else 7.8
                point = QPointF(
                    12 + radius * math.cos(angle), 12 + radius * math.sin(angle)
                )
                if i == 0:
                    outline.moveTo(point)
                else:
                    outline.lineTo(point)
            outline.closeSubpath()
            p.drawPath(outline)
            p.drawEllipse(QPointF(12, 12), 3, 3)
        elif kind == 8:  # Editor: document with a diagonal pencil.
            p.drawRoundedRect(QRectF(3, 2, 15, 20), 1.5, 1.5)
            p.drawLine(6, 7, 14, 7)
            p.drawLine(6, 11, 12, 11)
            p.save()
            p.translate(15, 17)
            p.rotate(42)
            p.drawRoundedRect(QRectF(-2, -8, 4, 13), 0.5, 0.5)
            p.drawLine(-2, 2, 2, 2)
            nib = QPainterPath(QPointF(-2, 5))
            nib.lineTo(2, 5)
            nib.lineTo(0, 8)
            nib.closeSubpath()
            p.drawPath(nib)
            p.restore()
        elif kind == 7:  # Recorded-audio transport.
            path = QPainterPath(QPointF(7, 3))
            path.lineTo(21, 12)
            path.lineTo(7, 21)
            path.closeSubpath()
            p.setBrush(QColor(color))
            p.drawPath(path)
        p.end()
        # Supply every mode explicitly so Qt cannot brighten a glyph when
        # applying its automatic hover/disabled palette transformations.
        for mode in (QIcon.Mode.Normal, QIcon.Mode.Active, QIcon.Mode.Disabled, QIcon.Mode.Selected):
            icon.addPixmap(pixmap, mode, state)
    return icon
