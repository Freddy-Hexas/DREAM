from __future__ import annotations

import sys
import threading
import time
from typing import TextIO


def _one_line(value: object) -> str:
    return " ".join(str(value).splitlines()).strip()


def _elapsed(seconds: float) -> str:
    seconds = max(0, int(seconds))
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours:d}:{minutes:02d}:{seconds:02d}"
    return f"{minutes:02d}:{seconds:02d}"


class ProgressReporter:
    """Small, dependency-free, thread-safe terminal progress reporter.

    TTY output refreshes one line. Redirected output is deliberately sparse so
    batch logs do not receive one line per training step.
    """

    def __init__(
        self,
        enabled: bool = True,
        stream: TextIO | None = None,
        is_tty: bool | None = None,
        min_interval: float = 0.1,
        non_tty_updates: int = 0,
    ) -> None:
        self.enabled = bool(enabled)
        self.stream = stream if stream is not None else sys.stderr
        if is_tty is None:
            try:
                is_tty = bool(self.stream.isatty())
            except (AttributeError, OSError):
                is_tty = False
        self.is_tty = bool(is_tty)
        self.min_interval = max(0.0, float(min_interval))
        self.non_tty_updates = max(0, int(non_tty_updates))
        self._lock = threading.RLock()
        self._live_line = False

    def task(self, label: str, total: int, unit: str = "steps") -> "ProgressTask":
        return ProgressTask(self, label=label, total=total, unit=unit)

    def message(self, text: object) -> None:
        if not self.enabled:
            return
        with self._lock:
            self._clear_live_line()
            self.stream.write(f"[progress] {_one_line(text)}\n")
            self.stream.flush()

    def _clear_live_line(self) -> None:
        if self.is_tty and self._live_line:
            self.stream.write("\r\x1b[2K")
            self._live_line = False

    def _render(self, task: "ProgressTask", *, force: bool = False, final: bool = False) -> None:
        if not self.enabled:
            return
        now = time.monotonic()
        fraction = 1.0 if task.total == 0 else task.completed / task.total
        percent = min(100, max(0, int(round(100.0 * fraction))))
        if self.is_tty:
            if not force and now - task._last_render < self.min_interval:
                return
        else:
            bucket = (
                self.non_tty_updates
                if task.total == 0
                else int(fraction * self.non_tty_updates)
            )
            if not force and bucket <= task._last_bucket:
                return
            task._last_bucket = bucket
        detail = f" | {_one_line(task.detail)}" if task.detail else ""
        event = "done" if final else ("start" if task.completed == 0 else "update")
        line = (
            f"[progress:{event}] {task.label}: {task.completed}/{task.total} {task.unit} "
            f"({percent:3d}%) elapsed {_elapsed(now - task.started_at)}{detail}"
        )
        with self._lock:
            if self.is_tty:
                self.stream.write("\r\x1b[2K" + line)
                if final:
                    self.stream.write("\n")
                    self._live_line = False
                else:
                    self._live_line = True
            else:
                self.stream.write(line + "\n")
            self.stream.flush()
        task._last_render = now


class ProgressTask:
    def __init__(self, reporter: ProgressReporter, *, label: str, total: int, unit: str) -> None:
        if int(total) < 0:
            raise ValueError("progress total cannot be negative")
        self.reporter = reporter
        self.label = _one_line(label)
        self.total = int(total)
        self.unit = _one_line(unit) or "steps"
        self.completed = 0
        self.detail = ""
        self.started_at = time.monotonic()
        self._last_render = float("-inf")
        self._last_bucket = -1
        self._started = False
        self._closed = False
        self._lock = threading.RLock()

    def start(self) -> "ProgressTask":
        with self._lock:
            if not self._started:
                self._started = True
                self.reporter._render(self, force=True)
        return self

    def update(self, completed: int, detail: str | None = None) -> None:
        with self._lock:
            if self._closed:
                raise RuntimeError("cannot update a closed progress task")
            value = int(completed)
            if value < 0 or value > self.total:
                raise ValueError(f"progress value {value} is outside 0..{self.total}")
            self.start()
            self.completed = value
            if detail is not None:
                self.detail = _one_line(detail)
            self.reporter._render(self, force=value == self.total, final=value == self.total)
            if value == self.total:
                self._closed = True

    def advance(self, amount: int = 1, detail: str | None = None) -> None:
        with self._lock:
            self.update(self.completed + int(amount), detail=detail)

    def close(self, detail: str | None = None) -> None:
        with self._lock:
            if self._closed:
                return
            self.start()
            if detail is not None:
                self.detail = _one_line(detail)
            # A task may finish early (for example, neural early stopping).
            # Preserve the actual completed count instead of pretending every
            # scheduled epoch ran.
            self.reporter._render(self, force=True, final=True)
            self._closed = True

    def __enter__(self) -> "ProgressTask":
        return self.start()

    def __exit__(self, exc_type, exc, traceback) -> bool:
        with self._lock:
            if exc_type is None:
                self.close()
            elif not self._closed:
                if exc_type is not None:
                    self.detail = f"failed: {exc_type.__name__}"
                self.reporter._render(self, force=True, final=True)
                self._closed = True
        return False


__all__ = ["ProgressReporter", "ProgressTask"]
