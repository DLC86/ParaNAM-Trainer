"""Nonmodal live scatter chart for the selected checkpoint's capture ESR."""
import math
from pathlib import Path
import sys
import tempfile

from PySide6.QtCore import QPointF, QRectF, Qt, QProcess, QTimer
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (QComboBox, QDialog, QHBoxLayout, QLabel,
                               QVBoxLayout, QWidget, QToolTip, QSizePolicy)

from .checkpoint_esr import checkpoint_stamp
from .workspace import read_json

COLORS = {"validation": "#7fc7ed", "train": "#ffbb77"}


class CaptureScatter(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.rows = []
        self.axes = (None, None)
        self.size = "full"
        self.points = []
        self.setMouseTracking(True)
        self.setMinimumSize(530, 380)
        self.setAccessibleName("Best checkpoint ESR by control settings")

    @staticmethod
    def axis(control):
        if control is None:
            return 0., 1., [(0.5, "—")]
        names = control.get("enum_names")
        if names:
            return 0., max(1., len(names)-1), [(i, name) for i, name in enumerate(names)]
        lo, hi = float(control.get("min", 0)), float(control.get("max", 1))
        if hi <= lo:
            hi = lo + 1
        # Standard knob ranges (e.g. 0–10) get a grid line at every integer.
        # Avoid thousands of overlapping labels for unusually broad ranges;
        # sub-unit ranges still need fractional ticks to remain meaningful.
        if hi - lo >= 1:
            step = max(1, math.ceil((hi - lo) / 20))
            first = math.ceil(lo / step) * step
            last = math.floor(hi)
            return lo, hi, [(value, str(value)) for value in range(first, last + 1, step)]
        return lo, hi, [(lo + (hi-lo)*i/4, f"{lo+(hi-lo)*i/4:g}") for i in range(5)]

    @staticmethod
    def coordinate(control, params):
        if control is None:
            return .5
        raw = params.get(control["name"])
        if raw is None:
            return None
        names = control.get("enum_names")
        if names:
            return names.index(raw) if raw in names else None
        try:
            return float(raw)
        except (ValueError, TypeError):
            return None

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor("#292929"))
        plot = QRectF(90, 58, max(1, self.width()-115), max(1, self.height()-125))
        xctrl, yctrl = self.axes
        xlo, xhi, xticks = self.axis(xctrl)
        ylo, yhi, yticks = self.axis(yctrl)
        def xpixel(v): return plot.left() + (v-xlo)/(xhi-xlo)*plot.width()
        def ypixel(v): return plot.bottom() - (v-ylo)/(yhi-ylo)*plot.height()
        for v, label in xticks:
            x = xpixel(v)
            p.setPen(QColor("#494949"))
            p.drawLine(QPointF(x, plot.top()), QPointF(x, plot.bottom()))
            p.setPen(QColor("#eeeeee"))
            p.drawText(QRectF(x-45, plot.bottom()+6, 90, 20), Qt.AlignmentFlag.AlignCenter, str(label))
        for v, label in yticks:
            y = ypixel(v)
            p.setPen(QColor("#494949"))
            p.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
            p.setPen(QColor("#eeeeee"))
            p.drawText(QRectF(0, y-10, 82, 20), Qt.AlignmentFlag.AlignRight|Qt.AlignmentFlag.AlignVCenter, str(label))
        p.drawText(QRectF(plot.left(), plot.bottom()+29, plot.width(), 22), Qt.AlignmentFlag.AlignCenter,
                   xctrl["name"] if xctrl else "Control")
        p.drawText(10, 46, yctrl["name"] if yctrl else "Single control")
        for i, (name, color) in enumerate(COLORS.items()):
            p.setPen(QColor(color))
            p.drawEllipse(QPointF(110+180*i, 20), 4, 4)
            p.drawText(122+180*i, 25, name.title()+" ESR")
        data = []
        for row in self.rows:
            val = row.get(self.size)
            if val is None or not math.isfinite(val) or val < 0:
                continue
            x, y = self.coordinate(xctrl, row["params"]), self.coordinate(yctrl, row["params"])
            if x is None or y is None:
                continue
            data.append((row, val, QPointF(xpixel(x), ypixel(y))))
        self.points = []
        if not data:
            p.setPen(QColor("#cccccc"))
            p.drawText(plot, Qt.AlignmentFlag.AlignCenter, "Waiting for a measured checkpoint")
            return
        logs = [math.log10(max(val, 1e-12)) for _, val, _ in data]
        low, high = min(logs), max(logs)
        p.setPen(QColor("#bcbcbc"))
        p.drawText(10, self.height()-8, f"Marker size (log ESR): {min(v for _,v,_ in data):.4g} – {max(v for _,v,_ in data):.4g}. Hover for exact ESR.")
        # Draw larger circles first, and use outlines so coincident points stay visible.
        for row, val, pos in sorted(data, key=lambda a: a[1], reverse=True):
            radius = 4+8*(math.log10(max(val,1e-12))-low)/max(high-low,1e-12)
            color = QColor(COLORS[row["split"]])
            p.setPen(QPen(color, 2))
            color.setAlpha(70)
            p.setBrush(color)
            p.drawEllipse(pos, radius, radius)
            self.points.append((pos, radius, row, val))

    def mouseMoveEvent(self, event):
        pos = event.position()
        near = [(row, val) for center, radius, row, val in self.points
                if math.hypot(center.x()-pos.x(), center.y()-pos.y()) <= radius+4]
        if not near:
            QToolTip.hideText()
            return
        text = []
        for row, val in near[:12]:
            controls = ", ".join(f"{k}={v}" for k,v in row["params"].items())
            text.append(f"{row['split'].title()} ESR: {val:.6g}\n{controls}")
        if len(near) > 12:
            text.append(f"… {len(near)-12} more overlapping points")
        QToolTip.showText(event.globalPosition().toPoint(), "\n\n".join(text), self)


class CheckpointESRDialog(QDialog):
    def __init__(self, job, name, parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowTitle(f"Best checkpoint ESR — {name}")
        self.resize(790, 560)
        self.job = Path(job)
        spec = read_json(self.job / "spec.json")
        from .fast_cpu_options import uses_native_training
        self.native = uses_native_training(spec["preferences"])
        self.directory = tempfile.TemporaryDirectory(prefix="paranam-esr-chart-")
        self.output = Path(self.directory.name) / "scores.json"
        self.process = None
        self.last_stamp = None
        self.chart = CaptureScatter()
        self.status = QLabel("Waiting for a locally available validated checkpoint…")
        self.status.setWordWrap(True)
        layout = QVBoxLayout(self)
        controls = QHBoxLayout()
        controls.setSpacing(6)
        self.x, self.y, self.width_choice = QComboBox(), QComboBox(), QComboBox()
        definitions = spec["model"]["net"]["config"].get("params", [])
        for control in definitions:
            self.x.addItem(control["name"], control)
            self.y.addItem(control["name"], control)
        if len(definitions) > 1:
            self.y.setCurrentIndex(1)
        else:
            self.y.clear()
            self.y.addItem("—", None)
        from .a2_flavors import flavor_for
        flavor = flavor_for(spec)
        for size in ("full", "lite"):
            if flavor in ("packed", size):
                self.width_choice.addItem(size.title(), size)
        for index, (name, widget) in enumerate(
            (("X axis", self.x), ("Y axis", self.y), ("Model", self.width_choice))
        ):
            if index:
                controls.addSpacing(12)
            caption = QLabel(name)
            caption.setBuddy(widget)
            caption.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred)
            controls.addWidget(caption)
            widget.setMinimumWidth(110)
            widget.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
            controls.addWidget(widget)
            widget.currentIndexChanged.connect(self.update_axes)
        controls.addStretch(1)
        layout.addLayout(controls)
        layout.addWidget(self.status)
        layout.addWidget(self.chart, 1)
        self.update_axes()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(2500)
        self.finished.connect(lambda *_: self.cleanup())
        self.refresh()

    def update_axes(self, *_):
        a,b = self.x.currentData(),self.y.currentData()
        if a is not None and b is not None and a["name"] == b["name"] and self.y.count()>1:
            other = self.y if self.sender() is not self.y else self.x
            other.setCurrentIndex((other.currentIndex()+1)%other.count())
            return
        self.chart.axes = (a,b)
        self.chart.size = self.width_choice.currentData() or "full"
        self.chart.update()

    def refresh(self):
        if self.process is not None:
            return
        stamp = checkpoint_stamp(self.job, self.native)
        if stamp is None:
            return
        if stamp == self.last_stamp:
            return
        self.last_stamp = stamp
        self.output.unlink(missing_ok=True)
        self.status.setText(self.status.text().split(" · Updating")[0] + " · Updating best checkpoint…")
        process = QProcess(self)
        self.process = process
        process.finished.connect(self.finished_measurement)
        process.errorOccurred.connect(self.process_error)
        args = ["--checkpoint-esr", str(self.job), str(self.output)]
        if not getattr(sys, "frozen", False):
            args = ["-m", "paranam", *args]
        process.start(sys.executable, args)

    def process_error(self, error):
        if error == QProcess.ProcessError.FailedToStart:
            self.finished_measurement(1)

    def finished_measurement(self, *_):
        process = self.process
        if process is None:
            return
        self.process = None
        process.deleteLater()
        result = read_json(self.output, {})
        if result.get("ok"):
            self.chart.rows = result["rows"]
            epochs = result.get("metrics", {})
            full = epochs.get("epoch_full", epochs.get("epoch", "—"))
            lite = epochs.get("epoch_lite", epochs.get("epoch", "—"))
            self.status.setText(f"Best checkpoint · Full epoch {full} · Lite epoch {lite} · {len(self.chart.rows)} measured captures")
            self.chart.update()
        else:
            self.status.setText("ESR measurement unavailable: " + result.get("error", "worker failed"))
            # A checkpoint may have been replaced during reading; retry once it changes.
        self.refresh()

    def cleanup(self):
        self.timer.stop()
        if self.process is not None:
            process, self.process = self.process, None
            process.blockSignals(True)
            process.kill()
            process.waitForFinished(1000)
        self.directory.cleanup()

    def closeEvent(self, event):
        self.cleanup()
        super().closeEvent(event)
