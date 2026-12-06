"""Native Qt GUI smoke check for the packaged desktop application.

The ordinary bundle self-test uses the offscreen plugin and cannot exercise
native platform plugins or accessibility lifetimes. Run in an isolated
process so a native crash fails the installer build.
"""
import json
import platform
import sys
import traceback


def run(report):
    result = {"ok": False}
    try:
        expected = {"darwin": "cocoa", "win32": "windows", "linux": "xcb"}.get(sys.platform)
        if expected is None:
            raise RuntimeError("Unsupported native GUI smoke-test platform")
        from PySide6 import __version__ as pyside_version
        from PySide6.QtCore import QCoreApplication, QEvent, QTimer, qVersion
        from PySide6.QtGui import QAccessible
        from PySide6.QtWidgets import (
            QApplication, QDialog, QTableWidget, QTableWidgetItem, QVBoxLayout,
            QAbstractItemView,
        )

        app = QApplication.instance() or QApplication([])
        app.setQuitOnLastWindowClosed(False)
        result.update(qt=qVersion(), pyside=pyside_version, platform=app.platformName())
        # The Intel macOS bundle deliberately retains Qt 6.8.3 for
        # Monterey. Keep the exact-version check and all native GUI exercises
        # on every platform; do not accept arbitrary older Qt builds.
        expected_qt = "6.8.3" if sys.platform == "darwin" and platform.machine() == "x86_64" else "6.12.1"
        assert qVersion() == pyside_version == expected_qt, (
            f"Expected Qt/PySide6 {expected_qt} for {sys.platform}/{platform.machine()}"
        )
        assert app.platformName() == expected, f"Test must load native {expected} plugin"
        QAccessible.setActive(True)
        # Repeated creation, selection, resizing and destruction of table-backed
        # widgets inside a nested event loop. This is a smoke check, not a full
        # external VoiceOver/AX client reproduction of the reported crash.
        for cycle in range(20):
            dialog = QDialog()
            layout = QVBoxLayout(dialog)
            table = QTableWidget(3, 2, dialog)
            layout.addWidget(table)
            table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
            for column_count in (2, 3, 2):
                table.setColumnCount(column_count)
                for row in range(3):
                    for column in range(column_count):
                        table.setItem(row, column, QTableWidgetItem(f"{row}:{column}"))
                table.selectRow(cycle % 3)
                interface = QAccessible.queryAccessibleInterface(table)
                assert interface is not None and interface.isValid()
                interface.childCount()
                del interface
                app.processEvents()
            QTimer.singleShot(20, dialog.accept)
            dialog.exec()
            dialog.deleteLater()
            QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
            app.processEvents()
        result.update(ok=True, cycles=20)
    except Exception as error:
        result.update(error=str(error), traceback=traceback.format_exc())
    report.write_text(json.dumps(result), encoding="utf-8")
    return 0 if result["ok"] else 1
