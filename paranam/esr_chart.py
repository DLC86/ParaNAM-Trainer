"""Dependency-free Qt chart of held-out ESR at completed epochs."""

import math

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QTabWidget, QWidget


class ESRCharts(QTabWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.charts = {}
        for size in ("full", "lite"):
            chart = ESRChart(size=size)
            self.charts[size] = chart
            self.addTab(chart, f"{size.title()} ESR chart")

    def set_history(self, history, total_epochs=None, flavor="packed"):
        for size, chart in self.charts.items():
            self.setTabVisible(self.indexOf(chart), flavor == "packed" or flavor == size)
            chart.set_history(history, total_epochs)


class ESRChart(QWidget):
    def __init__(self, parent=None, size="full"):
        super().__init__(parent)
        self.model_size = size
        self.history = []
        self.total_epochs = None
        self.hover_epoch = None
        self.setMouseTracking(True)
        self.setMinimumHeight(215)
        self.setMaximumHeight(265)
        self.setAccessibleName(f"{size.title()} Validation ESR and Train ESR by epoch")
        self.setToolTip(
            "Solid: validation captures. Dashed: held-out audio in training captures. "
            "Each score is an equal-weight mean over captures, evaluated at epoch end."
        )

    def set_history(self, history, total_epochs=None):
        history = [dict(entry) for entry in history]
        total_epochs = max(1, int(total_epochs)) if total_epochs is not None else None
        if history != self.history or total_epochs != self.total_epochs:
            self.history = history
            self.total_epochs = total_epochs
            if self.hover_epoch not in {entry["epoch"] for entry in history}:
                self.hover_epoch = None
            self.update()

    def plot_rect(self):
        return QRectF(65, 47, max(self.width() - 90, 1), max(self.height() - 78, 1))

    def epoch_limit(self):
        return self.total_epochs or max(
            2, max((entry["epoch"] for entry in self.history), default=1)
        )

    def epoch_x(self, epoch):
        plot = self.plot_rect()
        return plot.left() + (epoch - 1) / max(1, self.epoch_limit() - 1) * plot.width()

    def esr_limits(self):
        lower, upper = 0.005, 0.5
        values = [
            max(float(entry[key]), 1e-12)
            for entry in self.history
            for key in (self.model_size, f"train_{self.model_size}")
            if entry.get(key) is not None
            and math.isfinite(entry[key])
            and entry[key] >= 0
        ]
        if values:
            if min(values) < lower:
                lower *= 10 ** math.floor(math.log10(min(values) / lower))
            if max(values) > upper:
                upper *= 10 ** math.ceil(math.log10(max(values) / upper))
        return lower, upper

    def displayed_entry(self):
        if not self.history:
            return {}
        return next(
            (entry for entry in self.history if entry["epoch"] == self.hover_epoch),
            self.history[-1],
        )

    def mouseMoveEvent(self, event):
        plot = self.plot_rect()
        self.hover_epoch = None
        if self.history and plot.contains(event.position()):
            last_epoch = self.epoch_limit()
            epoch = 1 + (event.position().x() - plot.left()) / plot.width() * (
                last_epoch - 1
            )
            candidates = [
                entry
                for entry in self.history
                if any(
                    entry.get(key) is not None
                    and math.isfinite(entry[key])
                    and entry[key] >= 0
                    for key in (self.model_size, f"train_{self.model_size}")
                )
            ]
            if candidates:
                self.hover_epoch = min(
                    candidates, key=lambda entry: abs(entry["epoch"] - epoch)
                )["epoch"]
        self.update()

    def leaveEvent(self, event):
        self.hover_epoch = None
        self.update()
        super().leaveEvent(event)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor("#292929"))
        painter.setPen(QColor("#eeeeee"))
        painter.drawText(
            12,
            22,
            f"{self.model_size.title()} ESR · log scale · "
            + (
                f"epoch {self.hover_epoch}"
                if self.hover_epoch is not None
                else "completed epochs"
            ),
        )
        values = [
            max(float(entry[key]), 1e-12)
            for entry in self.history
            for key in (self.model_size, f"train_{self.model_size}")
            if entry.get(key) is not None
            and math.isfinite(entry[key])
            and entry[key] >= 0
        ]
        if not values:
            painter.setPen(QColor("#bcbcbc"))
            painter.drawText(
                self.rect(),
                Qt.AlignmentFlag.AlignCenter,
                "The curves appear after the first validation epoch.",
            )
        lower, upper = self.esr_limits()
        bottom, top = math.log10(lower), math.log10(upper)
        plot = self.plot_rect()
        last_epoch = self.epoch_limit()

        def point(epoch, value):
            return QPointF(
                self.epoch_x(epoch),
                plot.bottom()
                - (math.log10(max(value, 1e-12)) - bottom)
                / (top - bottom)
                * plot.height(),
            )

        if self.hover_epoch is not None:
            x = self.epoch_x(self.hover_epoch)
            painter.setPen(QPen(QColor("#cccccc"), 1, Qt.PenStyle.DashLine))
            painter.drawLine(QPointF(x, plot.top()), QPointF(x, plot.bottom()))

        for tick in range(4):
            exponent = bottom + (top - bottom) * tick / 3
            y = plot.bottom() - plot.height() * tick / 3
            painter.setPen(QPen(QColor("#494949"), 1))
            painter.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
            painter.setPen(QColor("#bcbcbc"))
            painter.drawText(
                QRectF(0, y - 9, 58, 18),
                Qt.AlignmentFlag.AlignRight,
                f"{10 ** exponent:.2g}",
            )
        painter.drawText(
            QRectF(plot.left() - 10, plot.bottom() + 5, 25, 20),
            Qt.AlignmentFlag.AlignCenter,
            "1",
        )
        painter.drawText(
            QRectF(plot.right() - 30, plot.bottom() + 5, 55, 20),
            Qt.AlignmentFlag.AlignRight,
            str(last_epoch),
        )
        painter.drawText(
            QRectF(plot.center().x() - 40, plot.bottom() + 5, 80, 20),
            Qt.AlignmentFlag.AlignCenter,
            "Epoch",
        )
        for index, (size, color, title) in enumerate(
            (
                (self.model_size, "#7fc7ed", "Validation ESR"),
                (f"train_{self.model_size}", "#ffbb77", "Train ESR"),
            )
        ):
            pen = QPen(QColor(color), 2)
            if size.startswith("train_"):
                pen.setStyle(Qt.PenStyle.DashLine)
            painter.setPen(pen)
            path = QPainterPath()
            connected = False
            for entry in self.history:
                value = entry.get(size)
                if value is None or not math.isfinite(value) or value < 0:
                    # Train ESR may be computed every few epochs: join its measured points.
                    connected = connected and size.startswith("train_")
                    continue
                pos = point(entry["epoch"], value)
                if connected:
                    path.lineTo(pos)
                else:
                    path.moveTo(pos)
                painter.drawEllipse(pos, 2, 2)
                connected = True
            painter.drawPath(path)
            selected = self.displayed_entry()
            last = selected.get(size)
            if (
                self.hover_epoch is not None
                and last is not None
                and math.isfinite(last)
                and last >= 0
            ):
                painter.drawEllipse(point(selected["epoch"], last), 4, 4)
            text = (
                f"{title}  {last:.6g}"
                if last is not None and math.isfinite(last)
                else title
            )
            painter.drawText(15 + index * max(220, self.width() // 2), 40, text)
