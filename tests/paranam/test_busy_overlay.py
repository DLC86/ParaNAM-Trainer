import time

import pytest
from PySide6.QtCore import QEvent, Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QMainWindow, QPushButton

from paranam.busy_overlay import _InputGuard, _Overlay, foreground_operation, run_calculation


def test_immediate_operation_shows_overlay_before_loading(qapp):
    window = QMainWindow()
    window.setCentralWidget(QPushButton())
    window.show()
    with foreground_operation(window, immediate=True):
        overlay = window.findChild(_Overlay)
        assert overlay.isVisible()
        assert run_calculation(window, lambda: 42) == 42
        assert overlay.isVisible()
    assert overlay.isVisible()
    QTest.qWait(350)
    assert not overlay.isVisible()
    window.close()


def test_calculation_animates_and_blocks_clicks(qapp):
    window = QMainWindow()
    button = QPushButton("Action")
    window.setCentralWidget(button)
    window.show()
    clicks = []
    button.clicked.connect(lambda: clicks.append(True))
    angles = []

    def probe():
        overlay = window.findChild(_Overlay)
        if overlay is not None and overlay.isVisible():
            angles.append(overlay.angle)
            QTest.mouseClick(button, Qt.MouseButton.LeftButton)
            QTest.keyClick(button, Qt.Key.Key_Space)
            assert not window.close()

    timer = QTimer(interval=40)
    timer.timeout.connect(probe)
    timer.start()
    try:
        assert run_calculation(window, lambda: (time.sleep(0.45), 42)[1]) == 42
    finally:
        timer.stop()
    assert len(set(angles)) > 1
    assert clicks == []
    assert window.findChild(_Overlay).isVisible()
    assert run_calculation(window, lambda: 7) == 7
    assert window.findChild(_Overlay).isVisible()
    QTest.mouseClick(button, Qt.MouseButton.LeftButton)
    assert clicks == [True]
    QTest.qWait(350)
    assert not window.findChild(_Overlay).isVisible()
    window.close()


def test_calculation_releases_input_on_error(qapp):
    window = QMainWindow()
    window.setCentralWidget(QPushButton())

    def fail():
        raise ValueError("calculation failed")

    with pytest.raises(ValueError, match="calculation failed"):
        run_calculation(window, fail)
    assert window.close()


def test_finished_calculation_removes_guard_before_overlay_fades(qapp, monkeypatch):
    calls = []
    original = _InputGuard.eventFilter
    def observe(guard, watched, event):
        if watched is guard.window or watched is button:
            calls.append(watched)
        return original(guard, watched, event)
    monkeypatch.setattr(_InputGuard, "eventFilter", observe)
    window = QMainWindow()
    button = QPushButton()
    window.setCentralWidget(button)
    window.show()
    try:
        with foreground_operation(window, immediate=True):
            feedback = window._calculation_feedback
            assert feedback.guard.parent() is window
            qapp.sendEvent(button, QEvent(QEvent.Type.User))
            assert button in calls
        assert feedback.overlay.isVisible()
        calls.clear()
        qapp.sendEvent(button, QEvent(QEvent.Type.User))
        assert calls == []
    finally:
        window.close()
