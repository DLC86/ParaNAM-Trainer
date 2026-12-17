"""Modal offline stability diagnostics; the native DSP runs in a child process."""
from pathlib import Path
import json
import shutil
import sys
import tempfile
import time

from PySide6.QtCore import QProcess, QTimer, QPointF, Qt
from PySide6.QtGui import QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QComboBox, QDialog, QDoubleSpinBox, QFileDialog, QFormLayout, QHBoxLayout,
    QLabel, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QVBoxLayout, QWidget,
)


class Waveforms(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.record = None
        self.setMinimumHeight(155)

    def set_record(self, record):
        self.record = record
        self.update()

    def paintEvent(self, event):
        if not self.record:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        color = self.palette().text().color()
        width = max(1, self.width()-18)
        height = self.height()/2
        for j,key in enumerate(("input_waveform", "output_waveform")):
            values = self.record.get(key, [])
            peak = max((abs(v) for v in values if v is not None), default=0) or 1
            top = j*height
            painter.setPen(color)
            painter.drawText(QPointF(8, top+14), f"{key.split('_')[0].title()}  (±{peak:.4g}, independent scale)")
            center = top+height*.62
            span = max(1, (height-23)/2)
            line = QPainterPath()
            started = False
            for i,v in enumerate(values):
                if v is None:
                    started = False
                    continue
                point = QPointF(9+width*i/max(1,len(values)-1), center-v/peak*span)
                if started:
                    line.lineTo(point)
                else:
                    line.moveTo(point)
                    started = True
            painter.setPen(QPen(color, 1))
            painter.drawPath(line)
        painter.end()


class StabilityDialog(QDialog):
    # A native hang must not leave the modal dialog waiting indefinitely.
    # Active workers publish progress at most every 250 ms, after each test.
    STALL_TIMEOUT_SECONDS = 300
    REPORT_EXIT_GRACE_SECONDS = 2

    def __init__(self, path, parent=None):
        super().__init__(parent)
        self.path = Path(path)
        self.setWindowTitle("Check model stability")
        self.resize(790, 710)
        self.process = None
        self.folder = None
        self.report = None
        self.records = []
        self.cancelled = False
        self.last_progress_at = 0.
        self.last_progress_stamp = None
        self.stall_message = None
        self.report_received_at = None
        self.exit_kill_requested = False
        layout = QVBoxLayout(self)
        intro = QLabel(f"{self.path.name}\nOffline test of the saved model. No signal is sent to audio outputs.")
        intro.setWordWrap(True)
        layout.addWidget(intro)
        form = QFormLayout()
        self.mode = QComboBox()
        self.mode.addItems(["Quick", "Standard", "Thorough"])
        self.mode.setCurrentText("Standard")
        form.addRow("Test depth", self.mode)
        self.warning = QDoubleSpinBox()
        self.warning.setRange(.1, 199.9)
        self.warning.setValue(6)
        self.warning.setSuffix(" dBFS")
        self.severe = QDoubleSpinBox()
        self.severe.setRange(.2, 200)
        self.severe.setValue(20)
        self.severe.setSuffix(" dBFS")
        form.addRow("Potential instability above", self.warning)
        form.addRow("Severe instability above", self.severe)
        layout.addLayout(form)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        layout.addWidget(self.progress)
        self.status = QLabel("Ready")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.details = QPlainTextEdit()
        self.details.setReadOnly(True)
        layout.addWidget(self.details, 1)
        self.cases = QComboBox()
        self.cases.setEnabled(False)
        self.cases.currentIndexChanged.connect(self.show_case)
        layout.addWidget(self.cases)
        self.case_text = QLabel("")
        self.case_text.setWordWrap(True)
        layout.addWidget(self.case_text)
        self.waveforms = Waveforms()
        layout.addWidget(self.waveforms)
        buttons = QHBoxLayout()
        self.start_button = QPushButton("Run check")
        self.start_button.clicked.connect(self.start)
        self.stop_button = QPushButton("Cancel check")
        self.stop_button.setEnabled(False)
        self.stop_button.clicked.connect(self.cancel)
        self.export_button = QPushButton("Export report…")
        self.export_button.setEnabled(False)
        self.export_button.clicked.connect(self.export)
        close_button = QPushButton("Close")
        close_button.clicked.connect(self.reject)
        for button in (self.start_button,self.stop_button,self.export_button,close_button):
            buttons.addWidget(button)
        layout.addLayout(buttons)
        self.timer = QTimer(self)
        self.timer.setInterval(250)
        self.timer.timeout.connect(self.poll)

    def start(self):
        if self.warning.value() >= self.severe.value():
            QMessageBox.warning(self, "Invalid thresholds", "The severe threshold must exceed the potential threshold.")
            return
        self.cleanup()
        self.cancelled = False
        self.last_progress_at = time.monotonic()
        self.last_progress_stamp = None
        self.stall_message = None
        self.report_received_at = None
        self.exit_kill_requested = False
        self.report = None
        self.records = []
        self.cases.clear()
        self.cases.setEnabled(False)
        self.case_text.clear()
        self.waveforms.set_record(None)
        self.details.clear()
        self.export_button.setEnabled(False)
        try:
            self.folder = tempfile.TemporaryDirectory(prefix="paranam-stability-")
            folder = Path(self.folder.name)
            snapshot = folder/self.path.name
            shutil.copyfile(self.path, snapshot)
            request = folder/"request.json"
            request.write_text(json.dumps(dict(path=str(snapshot), mode=self.mode.currentText(),
                warning=self.warning.value(), severe=self.severe.value())),encoding="utf-8")
        except OSError as error:
            self.cleanup()
            QMessageBox.warning(self,"Cannot start check",str(error))
            return
        self.process = QProcess(self)
        self.process.finished.connect(self.finished)
        self.process.errorOccurred.connect(self.process_error)
        args = ["--model-stability", str(request), str(folder)]
        if not getattr(sys,"frozen",False):
            args = ["-m","paranam"] + args
            self.process.setWorkingDirectory(str(Path(__file__).resolve().parent.parent))
        self.start_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        for field in (self.mode,self.warning,self.severe):
            field.setEnabled(False)
        self.progress.setRange(0,0)
        self.status.setText("Starting isolated native model check…")
        self.timer.start()
        self.process.start(sys.executable,args)

    def poll(self):
        if self.folder is None:
            return
        # The worker publishes report.json with an atomic rename, only after
        # the tests and native model.close() have completed. Do not wait for
        # Python/Qt/native library shutdown to display this terminal result.
        if not self.cancelled and self.stall_message is None:
            if self.report_received_at is None:
                self._consume_report()
            if self.report_received_at is not None:
                if self.process is not None:
                    if self.process.state() == QProcess.ProcessState.NotRunning:
                        # The exit signal can be delayed or missed. Once the
                        # child is stopped, release the controls independently.
                        self.finished(self.process.exitCode(), self.process.exitStatus())
                    elif (not self.exit_kill_requested
                          and time.monotonic()-self.report_received_at > self.REPORT_EXIT_GRACE_SECONDS):
                        self.exit_kill_requested = True
                        self.process.kill()
                return
        try:
            path = Path(self.folder.name)/"progress.json"
            stamp = path.stat().st_mtime_ns
            p = json.loads(path.read_text(encoding="utf-8"))
            if stamp != self.last_progress_stamp:
                self.last_progress_stamp = stamp
                self.last_progress_at = time.monotonic()
            self.progress.setRange(0,p["total"])
            self.progress.setValue(p["done"])
            self.status.setText(p["branch"])
        except (OSError, ValueError, KeyError, TypeError):
            pass
        if (self.process is not None
                and self.process.state() != QProcess.ProcessState.NotRunning
                and not self.cancelled and self.stall_message is None
                and time.monotonic()-self.last_progress_at > self.STALL_TIMEOUT_SECONDS):
            self.stall_message = ("The native stability worker stopped reporting progress "
                                  f"for five minutes. Last stage: {self.status.text()}")
            self.process.kill()

    def process_error(self,error):
        if error == QProcess.ProcessError.FailedToStart:
            self.finished(1,QProcess.ExitStatus.NormalExit)

    def _show_failure(self, error):
        self.report = None
        self.records.clear()
        self.cases.clear()
        self.cases.setEnabled(False)
        self.case_text.clear()
        self.waveforms.set_record(None)
        self.export_button.setEnabled(False)
        message = f"Check failed or worker stopped: {error}. No stability pass was issued."
        self.status.setText(message)
        self.details.setPlainText(message)

    def _consume_report(self):
        if self.report_received_at is not None:
            return True
        if self.folder is None:
            return False
        path = Path(self.folder.name)/"report.json"
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            # A transient sharing violation must not discard the result.
            # finished() diagnoses a missing/unreadable file if the worker exits.
            return False
        self.report_received_at = time.monotonic()
        try:
            if not isinstance(report, dict):
                raise ValueError("Invalid stability report")
            if report.get("ok") is not True:
                raise RuntimeError(report.get("error", "Worker reported a failure"))
            if not isinstance(report.get("branches"), list) or not report["branches"]:
                raise ValueError("Stability report contains no completed branches")
            self.report = report
            self.show_report()
        except Exception as error:
            self._show_failure(error)
        self.stop_button.setEnabled(False)
        self.progress.setRange(0,1)
        self.progress.setValue(int(self.report is not None))
        return True

    def finished(self,code,exit_status):
        self.timer.stop()
        try:
            if self.cancelled and self.report_received_at is None:
                self.status.setText("Check cancelled. No complete result.")
            elif self.report_received_at is not None:
                # A terminal report already delivered by poll() is authoritative.
                # A forced or abnormal shutdown must not erase completed tests.
                pass
            elif self.stall_message:
                raise RuntimeError(self.stall_message)
            elif not self._consume_report():
                diagnostic = bytes(self.process.readAllStandardError()).decode("utf-8", "replace").strip() if self.process else ""
                raise RuntimeError(f"Worker exited with code {code} ({exit_status.name}). "
                                   + (diagnostic[-1500:] or "No report was written or it could not be read"))
        except Exception as error:
            self._show_failure(error)
        finally:
            self.start_button.setEnabled(True)
            self.stop_button.setEnabled(False)
            for field in (self.mode,self.warning,self.severe):
                field.setEnabled(True)
            self.progress.setRange(0,1)
            self.progress.setValue(int(self.report is not None))

    def show_report(self):
        r = self.report
        lines = [f'{r["mode"]} | {r["sample_rate"]:g} Hz | {r["measured_samples"]} measured samples',
                 f'Preroll: {r["preroll_samples"]} samples; seed: {r["seed"]}',
                 f'SHA-256: {r["sha256"]}', ""]
        for branch in r["branches"]:
            c = branch["counts"]
            lines += [f'{branch["name"]}: {branch["status"]}',
                      f'Controls: {branch["control_points"]}; corner space: {branch["corner_space"]}',
                      f'Tests: {c["tests"]:,}; >0 dBFS: {c["above_zero"]}; '
                      f'>warning: {c["above_warning"]}; >severe: {c["above_severe"]}',
                      f'Non-finite samples: {c["nonfinite_samples"]:,}; numerical failures: {c["numerical_failures"]}']
            for name,value in branch["weight_statistics"].items():
                if isinstance(value, (int, float)):
                    lines.append(f'{name.replace("_"," ")}: {value:.6g}')
            for case in branch["by_signal"]:
                s = case["signal"]
                freq = f' {s["frequency_hz"]:g} Hz' if s["frequency_hz"] is not None else ""
                lines.append(f'  {s["kind"]}{freq} ({s["level_dbfs"]} dBFS): {self.peak(case)}')
            lines.append("")
            for case in branch["worst"]:
                self.records.append(case)
                s = case["signal"]
                self.cases.addItem(f'{branch["name"]} | {s["kind"]} | {self.peak(case)}')
        lines.extend(r["notes"])
        self.details.setPlainText("\n".join(lines))
        self.cases.setEnabled(bool(self.records))
        self.show_case(0)
        self.status.setText("Check complete — " + "; ".join(b["name"]+": "+b["status"] for b in r["branches"]))
        self.export_button.setEnabled(True)

    @staticmethod
    def peak(case):
        value = case["peak_dbfs"]
        return ("non-finite output" if case["nonfinite_samples"] else
                "n/a" if value is None else f"{value:+.2f} dBFS")

    def show_case(self,index):
        if not 0 <= index < len(self.records):
            return
        case = self.records[index]
        s = case["signal"]
        rms = case["rms_dbfs"]
        self.case_text.setText(f'{s["kind"]}, frequency: {s["frequency_hz"]}, input: {s["level_dbfs"]} dBFS; '
                              f'RMS: {rms:+.2f} dBFS; ' if rms is not None else "Non-finite output; ")
        self.case_text.setText(self.case_text.text()+"; ".join(f'{c["name"]}={c["value"]:.6g}' for c in case["controls"]))
        self.waveforms.set_record(case)

    def export(self):
        if self.report is None:
            return
        path,_ = QFileDialog.getSaveFileName(self,"Export stability report",
                    str(self.path.with_suffix(".stability.json")),"JSON report (*.json)")
        if path:
            destination = Path(path)
            if destination.resolve() == self.path.resolve():
                QMessageBox.warning(self,"Cannot export report","Choose a separate report file.")
                return
            try:
                destination.write_text(json.dumps(self.report,indent=2,allow_nan=False),encoding="utf-8")
            except OSError as error:
                QMessageBox.warning(self,"Cannot export report",str(error))

    def cancel(self):
        if self.report_received_at is not None:
            return
        self.cancelled = True
        if self.process is not None:
            self.process.kill()

    def cleanup(self):
        self.timer.stop()
        if self.process is not None:
            self.process.blockSignals(True)
            if self.process.state() != QProcess.ProcessState.NotRunning:
                self.process.kill()
                self.process.waitForFinished(3000)
            self.process.deleteLater()
            self.process = None
        if self.folder is not None:
            self.folder.cleanup()
            self.folder = None

    def done(self,result):
        self.cleanup()
        super().done(result)
