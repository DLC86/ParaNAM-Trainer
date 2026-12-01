"""Animated feedback for foreground calculations."""

from contextlib import contextmanager

from PySide6.QtCore import QEventLoop, QObject, QRectF, Qt, QThread, QTimer, Signal
from PySide6.QtGui import (
    QCloseEvent, QColor, QContextMenuEvent, QKeyEvent, QMouseEvent,
    QPainter, QPen, QResizeEvent, QShortcut, QShortcutEvent, QTouchEvent, QWheelEvent,
)
from PySide6.QtWidgets import QApplication, QWidget


class _Calculation(QThread):
    completed = Signal()

    def __init__(self, calculate):
        super().__init__()
        self.calculate = calculate
        self.result = self.error = None

    def run(self):
        try:
            self.result = self.calculate()
        except Exception as error:
            self.error = error
        finally:
            self.completed.emit()


class _Overlay(QWidget):
    def __init__(self, parent):
        super().__init__(parent)
        self.setAccessibleName("Calculating")
        self.setCursor(Qt.CursorShape.WaitCursor)
        self.angle = 0
        self.timer = QTimer(self, interval=16)
        self.timer.timeout.connect(self._advance)

    def _advance(self):
        self.angle = (self.angle + 7) % 360
        center = self.rect().center()
        self.update(center.x() - 23, center.y() - 23, 46, 46)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(0, 0, 0, 95))
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        center = self.rect().center()
        ring = QRectF(center.x() - 19, center.y() - 19, 38, 38)
        painter.setPen(QPen(QColor(255, 255, 255, 65), 4))
        painter.drawEllipse(ring)
        painter.setPen(QPen(QColor("white"), 4, Qt.PenStyle.SolidLine,
                            Qt.PenCapStyle.RoundCap))
        painter.drawArc(ring, -self.angle * 16, 250 * 16)


class _InputGuard(QObject):
    def __init__(self, window, overlay):
        super().__init__(window)
        self.window = window
        self.overlay = overlay
        self.surface = overlay.parentWidget()

    def eventFilter(self, watched, event):
        if not self.window._foreground_calculation:
            return False
        target = watched.parent() if isinstance(watched, QShortcut) else watched
        if not isinstance(target, QWidget) or target.window() is not self.window:
            return False
        # Match concrete event classes without dereferencing unrelated native
        # event wrappers. Qt 6.8 on Windows can invalidate internal events while
        # the nested calculation loop processes another widget's destruction.
        if watched is self.surface and isinstance(event, QResizeEvent):
            self.overlay.setGeometry(watched.rect())
        if isinstance(event, QCloseEvent) and watched is self.window:
            event.ignore()
            return True
        return isinstance(event, (QKeyEvent, QShortcutEvent, QMouseEvent,
                                  QWheelEvent, QContextMenuEvent, QTouchEvent))


class _Feedback(QObject):
    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.overlay = _Overlay(window.centralWidget())
        self.overlay.hide()
        self.guard = _InputGuard(window, self.overlay)
        self.depth = 0
        self.reveal = QTimer(self, singleShot=True, interval=150)
        self.reveal.timeout.connect(self.show)
        self.dismiss = QTimer(self, singleShot=True, interval=250)
        self.dismiss.timeout.connect(self.hide)

    def show(self):
        self.overlay.setGeometry(self.overlay.parentWidget().rect())
        self.overlay.show()
        self.overlay.raise_()
        self.overlay.timer.start()

    def hide(self):
        self.overlay.hide()
        self.overlay.timer.stop()
        QApplication.instance().removeEventFilter(self.guard)


@contextmanager
def foreground_operation(window, *, immediate=False):
    feedback = getattr(window, "_calculation_feedback", None)
    if feedback is None:
        feedback = window._calculation_feedback = _Feedback(window)
    if feedback.depth == 0:
        feedback.dismiss.stop()
        QApplication.instance().installEventFilter(feedback.guard)
        window._foreground_calculation = True
        feedback.overlay.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, False)
        if feedback.overlay.isHidden() and not immediate:
            feedback.reveal.start()
    feedback.depth += 1
    try:
        if immediate and feedback.overlay.isHidden():
            feedback.reveal.stop()
            feedback.show()
            feedback.overlay.repaint()
        yield
    finally:
        feedback.depth -= 1
        if feedback.depth == 0:
            window._foreground_calculation = False
            # The fading overlay needs no application-wide filter. Release it
            # before Qt processes unrelated widget/layout destruction events.
            QApplication.instance().removeEventFilter(feedback.guard)
            feedback.overlay.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
            feedback.reveal.stop()
            if feedback.overlay.isHidden():
                feedback.hide()
            else:
                feedback.dismiss.start()


def run_calculation(window, calculate):
    """Run a widget-free calculation and let Qt paint while it completes."""
    worker = _Calculation(calculate)
    loop = QEventLoop()
    worker.completed.connect(loop.quit, Qt.ConnectionType.QueuedConnection)
    with foreground_operation(window):
        worker.start()
        try:
            loop.exec()
        finally:
            worker.wait()
    if worker.error is not None:
        raise worker.error
    return worker.result
