"""The recorder of ``tools/message_snapshot.py``: what a run says before its first LP is built, as text.

A record is a text file with one entry per message, in the order the run gave them::

    [warning W-0318] Warning: ... [W-0318]
        names: ["battery"]
        solve: "y2020"
        value limit: "3"
        detail: "battery: no value in the scenario"
    [log INFO] FlexTool reads ...
    [print] a line written to stdout or stderr without the logging module
    [python UserWarning] ...
    [error flextool.engine.input._solve_state.FlexToolConfigError] first line
        | every other line of the text
    [end] the first LP build

* A coded warning or note is recorded where it is delivered (``run_warnings._deliver``): after the grouping that
  decides which line the user sees, with the names, the values that fill the text, the solve and the details of the
  debug log.  A delivery that prints no line (its names were named before) is recorded as ``(no line)``.
* A log record of INFO and above gives one entry, with its level; its logger's name is left out (a module may be
  renamed, and the user does not see it).
* :class:`Mask` replaces the paths of the run, and the figures of the phase progress rows (time and memory); every
  other character stays.

:class:`ReachedLines` notes which lines of the input stage's code ran, for the tally.
"""
from __future__ import annotations

import io
import json
import logging
import re
import sys
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

_SIG = r"\d+(?:\.\d+)?"
_CELL = rf" \| +(?:-|{_SIG} [kMGT]B \((?:-|[+-]{_SIG}(?: [kMGT]B)?)\))"
#: A row of the phase progress table (``engine/solve/_orchestration/_memory.py`` ``_fmt_row``): label, time, memory.
_PROGRESS_ROW = re.compile(rf"^(?P<label>\S.*?) +{_SIG}s \((?:-|[+-]{_SIG})\)(?P<cells>(?:{_CELL}){{3}})$")


class Mask:
    """Replaces the folders in *roots* (``{"<name>": path}``) and the figures of the progress rows."""

    def __init__(self, roots: dict[str, Path]) -> None:
        spellings: dict[str, str] = {}
        for name, path in roots.items():
            for p in {path, path.resolve()}:
                for text in (str(p), p.as_posix(), repr(str(p))[1:-1]):
                    spellings[text] = name
        self._spellings = sorted(spellings.items(), key=lambda item: -len(item[0]))

    def __call__(self, text: str) -> str:
        for spelling, name in self._spellings:
            text = text.replace(spelling, name)
        row = _PROGRESS_ROW.match(text)
        return f"{row['label']} <time> | <memory> | <memory> | <memory>" if row else text


class _Lines(io.TextIOBase):
    """A text stream whose complete lines go to *sink*."""

    encoding = "utf-8"

    def __init__(self, sink) -> None:
        self._sink, self._rest = sink, ""

    def writable(self) -> bool:
        return True

    def write(self, text: str) -> int:
        *lines, self._rest = (self._rest + text).split("\n")
        for line in lines:
            self._sink(line)
        return len(text)

    def finish(self) -> None:
        if self._rest:
            self._sink(self._rest)
            self._rest = ""


class _Handler(logging.Handler):
    def __init__(self, recorder: "Recorder") -> None:
        super().__init__(level=logging.INFO)
        self._recorder = recorder

    def emit(self, record: logging.LogRecord) -> None:
        self._recorder.log_record(record)


class Recorder:
    """The entries of one run (:meth:`recording`), and their text (:meth:`text`)."""

    def __init__(self, mask: Mask) -> None:
        self._mask = mask
        self.entries: list[str] = []
        self.codes: list[str] = []
        self._line: str | None = None       # the line that the coded delivery in progress printed

    def text(self) -> str:
        return "".join(entry + "\n" for entry in self.entries)

    def add(self, head: str, text: str, *rest: str) -> None:
        first, *more = self._mask(text).split("\n")
        self.entries.append("\n".join([f"[{head}] {first}".rstrip(" "), *(f"    | {line}" for line in more),
                                       *(f"    {self._mask(line)}" for line in rest)]))

    def error(self, exc: BaseException) -> None:
        self.add(f"error {type(exc).__module__}.{type(exc).__qualname__}", str(exc))

    def log_record(self, record: logging.LogRecord) -> None:
        from flextool.run_warnings import CODE_ATTR

        text = record.getMessage()
        if getattr(record, CODE_ATTR, None) is not None:
            self._line = text
            return
        rest = []
        if record.exc_info and record.exc_info[1] is not None:
            exc = record.exc_info[1]
            rest = [f"with {type(exc).__module__}.{type(exc).__qualname__}: {_quoted(exc)}"]
        self.add(f"log {record.levelname}", text, *rest)

    def _deliver(self, original, code, names, fmt, solve, details, per_run, *args, **kwargs):
        from flextool.run_warnings import NOTE, WARNINGS

        at = len(self.entries)
        self._line = None
        result = original(code, names, fmt, solve, details, per_run, *args, **kwargs)
        rest = [f"names: {_quoted(list(names))}"] if names else []
        rest += [f"solve: {_quoted(solve)}"] if solve is not None else []
        rest += [f"value {key}: {_quoted(value)}" for key, value in sorted(fmt.items())]
        rest += [f"detail: {_quoted(text)}" for _name, text in details]       # "<name>: <text>"
        rest += ["details go to _run.log"] if kwargs.get("run_log") and details else []
        later, self.entries[at:] = self.entries[at:], []        # what the delivery itself logged comes after it
        self.add(f"{'note' if WARNINGS[code].severity == NOTE else 'warning'} {code}", self._line or "(no line)", *rest)
        self.entries += later
        self.codes.append(code)
        self._line = None
        return result

    @contextmanager
    def recording(self) -> Iterator[None]:
        """Every message made inside is recorded; nothing of it reaches the console."""
        from flextool import run_warnings

        original = run_warnings._deliver
        handler = _Handler(self)
        root = logging.getLogger()
        old_level, old_streams = root.level, (sys.stdout, sys.stderr)
        out = _Lines(lambda line: self.add("print", line))
        root.setLevel(logging.INFO)
        root.addHandler(handler)
        run_warnings._deliver = lambda *args, **kwargs: self._deliver(original, *args, **kwargs)
        sys.stdout = sys.stderr = out
        try:
            with warnings.catch_warnings():
                # Python's own filters, whatever the caller (pytest) set: what a user of the command line sees
                warnings.resetwarnings()
                for unseen in (DeprecationWarning, PendingDeprecationWarning, ImportWarning, ResourceWarning):
                    warnings.simplefilter("ignore", unseen)
                warnings.showwarning = lambda message, category, *_a, **_k: self.add(
                    f"python {category.__name__}", str(message))
                yield
        finally:
            out.finish()
            sys.stdout, sys.stderr = old_streams
            run_warnings._deliver = original
            root.removeHandler(handler)
            root.setLevel(old_level)


def _quoted(value: Any) -> str:
    """*value* as the message shows it (its text; a list keeps its items apart), on one line."""
    if isinstance(value, list):
        return json.dumps([str(v) for v in value], ensure_ascii=False)
    return json.dumps(str(value), ensure_ascii=False)


class ReachedLines:
    """The lines that ran of the Python files under *folders*: ``{file: sorted line numbers}``, a file relative to
    *root* in POSIX form.  Each line costs one call the first time it runs (``sys.monitoring``, Python 3.12; an
    older Python notes nothing: :attr:`available` is False)."""

    available = hasattr(sys, "monitoring")

    def __init__(self, root: Path, folders: tuple[str, ...]) -> None:
        self._root = str(root.resolve())
        self._folders = tuple(str((root / f).resolve()) for f in folders)
        self._seen: set[tuple[str, int]] = set()

    def __enter__(self) -> "ReachedLines":
        if self.available:
            monitoring = sys.monitoring
            monitoring.use_tool_id(monitoring.COVERAGE_ID, "message_snapshot")
            monitoring.register_callback(monitoring.COVERAGE_ID, monitoring.events.LINE, self._line)
            monitoring.set_events(monitoring.COVERAGE_ID, monitoring.events.LINE)
        return self

    def _line(self, code, line: int):
        if code.co_filename.startswith(self._folders):
            self._seen.add((code.co_filename, line))
        return sys.monitoring.DISABLE

    def __exit__(self, *_exc) -> None:
        if self.available:
            sys.monitoring.set_events(sys.monitoring.COVERAGE_ID, 0)
            sys.monitoring.free_tool_id(sys.monitoring.COVERAGE_ID)

    def lines(self) -> dict[str, list[int]]:
        by_file: dict[str, list[int]] = {}
        for file, line in sorted(self._seen):
            by_file.setdefault(file, []).append(line)
        return {Path(file).relative_to(self._root).as_posix(): lines for file, lines in by_file.items()}
