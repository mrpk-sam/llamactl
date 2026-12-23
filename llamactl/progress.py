"""
Download progress: percent, size, speed and time left.

A Meter measures; a report function shows. It is called with a Progress several times
a second, and with None when the bar should go away. There are three of them: a line
that redraws itself in a terminal, a log line now and then, and the TUI's own bar.
"""
from __future__ import annotations

import shutil
import sys
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass


@dataclass
class Progress:
    label: str
    done: int
    total: int | None = None
    rate: float | None = None           # bytes per second, over the last few seconds

    @property
    def share(self) -> float | None:
        return min(1.0, self.done / self.total) if self.total else None

    @property
    def seconds_left(self) -> float | None:
        return (self.total - self.done) / self.rate if self.total and self.rate else None


Report = Callable[["Progress | None"], None]


def format_file_size(size_bytes: float | None) -> str:
    if size_bytes is None:
        return "size unknown"
    size = float(size_bytes)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if size < 1024 or unit == "TiB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024
    return f"{size_bytes} B"


def format_time(seconds: float) -> str:
    minutes, rest = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02}:{rest:02}" if hours else f"{minutes}:{rest:02}"


class Meter:
    """Counts bytes for one file and reports at most five times a second."""
    EVERY, WINDOW = 0.2, 8.0

    def __init__(self, label: str, total: int | None, report: Report, done: int = 0):
        self.report = report
        self.state = Progress(label, done, total)
        self.samples = deque([(time.monotonic(), done)])
        self.shown = 0.0

    def update(self, done: int) -> None:
        now = time.monotonic()
        self.state.done = done
        if now - self.shown < self.EVERY:
            return
        self.shown = now
        self.samples.append((now, done))
        while len(self.samples) > 2 and now - self.samples[0][0] > self.WINDOW:
            self.samples.popleft()
        start, first = self.samples[0]
        if now - start >= 1:                 # the first moments say nothing about the speed
            self.state.rate = max(0.0, (done - first) / (now - start))
        self.report(self.state)

    def close(self) -> None:
        self.report(None)


def layout(p: Progress, width: int) -> tuple[str, str, str, str]:
    """(label, filled bar, empty bar, numbers) that together fit in one line of this width."""
    done, total = format_file_size(p.done), format_file_size(p.total)
    if p.total and done.split()[-1] == total.split()[-1]:
        done = done.split()[0]               # 1.2 of 6.6 GiB
    numbers = f"{done} of {total}" if p.total else done
    if p.share is not None:
        numbers = f"{int(p.share * 100):3}%  {numbers}"
    extra = []
    if p.rate is not None:
        extra.append(f"  {format_file_size(p.rate)}/s" if p.rate else "  waiting for data")
    if p.seconds_left is not None:
        extra.append(f"  {format_time(p.seconds_left)} left")
    for text in extra:
        if len(numbers) + len(text) + 8 <= width:
            numbers += text
    room = max(0, width - len(numbers) - 4)
    label = p.label
    limit = max(0, min(room - 10, max(14, width // 5)) if p.share is not None else room)
    if len(label) > limit:
        label = label[:limit - 1] + "…" if limit > 5 else ""
    if p.share is None:
        return label, "", "", numbers
    cells = min(40, room - len(label))
    filled = int(p.share * cells)
    return label, "━" * filled, "─" * (cells - filled), numbers


def terminal(stream=None) -> Report:
    """One line that redraws itself. Only for a real terminal."""
    out = stream or sys.stdout

    def show(p: Progress | None) -> None:
        text = ""
        if p:
            label, filled, empty, numbers = layout(p, shutil.get_terminal_size().columns - 1)
            text = f"{label}  {filled}{empty}  {numbers}"
        try:
            out.write("\r\x1b[K" + text)
            out.flush()
        except (OSError, ValueError):
            pass                             # the SSH session is gone; the download carries on
    return show


def log_lines(log: Callable[[str], None], every: float = 10.0) -> Report:
    """A line now and then, for log files and pipes."""
    shown = time.monotonic()

    def show(p: Progress | None) -> None:
        nonlocal shown
        if p and time.monotonic() - shown >= every:
            shown = time.monotonic()
            log("  " + layout(p, 200)[3].strip())
    return show
