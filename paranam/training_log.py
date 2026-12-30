"""Compact terminal-style progress updates without discarding log history."""

import codecs
import re
from pathlib import Path


MEMBER_PREFIX = "PARANAM_MEMBER "


def member_marker(member):
    # The same stdout stream is persisted locally and transported by both
    # remote backends. Stable indices also survive renames and device switches.
    return "\n" + MEMBER_PREFIX + str(member) + "\n"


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
    def __init__(self, path, member=None, legacy_name=None, fallback_label=None):
        self.path = Path(path)
        self.member = member
        self.legacy_name = legacy_name
        self.fallback_label = fallback_label
        self.active_member = None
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
        marker = re.fullmatch(r"PARANAM_MEMBER (-?\d+)", self.current)
        if marker:
            self.active_member = int(marker[1])
            self.epoch_key = self.epoch_index = None
            self.epoch_final = False
            return
        # Old remote jobs may still be running a bundled release with the
        # compact native trainer format. Normalize only complete epoch lines;
        # keep the raw log unchanged and keep the original measured epoch rate.
        legacy = re.fullmatch(
            r"Epoch (\d+)/(\d+): \d+ steps, ([\d.]+) it/s, .*?\| ESR Full=(\S+) Lite=(\S+)(?: \(best\))?",
            self.current)
        if legacy and self.fallback_label:
            ep, total, rate, full, lite = legacy.groups()
            self.current = (epoch_line(int(ep), int(total), self.fallback_label, 1, "Validation ESR", float(rate))
                            + f" | Full={full} | Lite={lite}")
        train = re.fullmatch(r"\s*on the training captures: Full=(\S+) Lite=(\S+)\s*", self.current)
        if train and self.epoch_final and self.epoch_index is not None:
            self.lines[self.epoch_index] += f" | Train ESR Full={train[1]} | Lite={train[2]}"
            return
        key = self._epoch_key(self.current)
        if self.member is not None and self.active_member != self.member:
            # Logs predating the markers can safely recover only labelled
            # epoch lines, not unlabelled output from a different member.
            if not (self.active_member is None and self.legacy_name and key
                    and key[1].startswith("A2 ") and key[1].partition(": ")[2] == self.legacy_name):
                return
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
            self.__init__(self.path, self.member, self.legacy_name, self.fallback_label)
        with self.path.open("rb") as stream:
            stream.seek(self.offset)
            data = stream.read()
            self.offset = stream.tell()
        self.feed(self.decoder.decode(data))
        lines = list(self.lines)
        if (self.member is not None and self.active_member != self.member
                or self.current.startswith(MEMBER_PREFIX)):
            return "\n".join(lines)
        key = self._epoch_key(self.current)
        if key is not None and key == self.epoch_key and self.epoch_index is not None:
            if not self.epoch_final or " | Validation ESR | " in self.current:
                lines[self.epoch_index] = self.current
            return "\n".join(lines)
        return "\n".join([*lines, self.current])
