"""Compact terminal-style progress updates without discarding log history."""

import codecs
import re
from pathlib import Path


def epoch_line(epoch, total, label, fraction, phase, iterations_per_second=None):
    fraction = max(0.0, min(float(fraction), 1.0))
    filled = int(24 * fraction)
    bar = "#" * filled + "." * (24 - filled)
    speed = (
        f" | {iterations_per_second:.2f} it/s"
        if iterations_per_second is not None
        else ""
    )
    return f"Epoch {epoch}/{total} | {label} | [{bar}] {fraction:6.1%}{speed} | {phase}"


class TrainingLog:
    def __init__(self, path):
        self.path = Path(path)
        self.offset = 0
        self.decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self.lines = []
        self.current = ""
        self.carriage_return = False
        self.escape = ""
        self.epoch_key = None
        self.epoch_index = None
        self.epoch_final = False

    @staticmethod
    def _epoch_key(line):
        match = re.match(r"^Epoch (\d+)/\d+ \| (.*?) \| \[", line)
        return (match[1], match[2]) if match else None

    def _commit_line(self):
        key = self._epoch_key(self.current)
        if key is not None:
            final = " | Validation ESR | " in self.current
            if key == self.epoch_key and self.epoch_index is not None:
                if final or not self.epoch_final:
                    self.lines[self.epoch_index] = self.current
                    self.epoch_final = final
                return
            self.epoch_key, self.epoch_index, self.epoch_final = key, len(self.lines), final
        elif self.current.startswith("Preparing remote training"):
            self.epoch_key = self.epoch_index = None
            self.epoch_final = False
        self.lines.append(self.current)

    def feed(self, text):
        for char in text:
            if self.escape:
                self.escape += char
                if re.fullmatch(r"\x1b\[[0-?]*[ -/]*[@-~]", self.escape):
                    self.escape = ""
                elif len(self.escape) > 64 or (len(self.escape) == 2 and char != "["):
                    self.escape = ""
                continue
            if char == "\x1b":
                self.escape = char
                continue
            if char == "\n":
                self._commit_line()
                self.current = ""
                self.carriage_return = False
            elif char == "\r":
                self.carriage_return = True
            else:
                if self.carriage_return:
                    self.current = ""
                    self.carriage_return = False
                self.current += char

    def read(self):
        if not self.path.exists():
            return ""
        if self.path.stat().st_size < self.offset:
            self.__init__(self.path)
        with self.path.open("rb") as stream:
            stream.seek(self.offset)
            data = stream.read()
            self.offset = stream.tell()
        self.feed(self.decoder.decode(data))
        lines = list(self.lines)
        key = self._epoch_key(self.current)
        if key is not None and key == self.epoch_key and self.epoch_index is not None:
            if not self.epoch_final or " | Validation ESR | " in self.current:
                lines[self.epoch_index] = self.current
            return "\n".join(lines)
        return "\n".join([*lines, self.current])
