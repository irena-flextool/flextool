"""What an import does when the database refuses some items of a workbook: the list of them (:func:`listing`), and the question
whether the rest is written (:class:`RestQuestion`).  Nothing is written before the answer; the default is to write nothing."""

from __future__ import annotations

import sys
import tempfile
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import TextIO

from flextool._atomic_write import write_text_atomic
from flextool.cli._console import ask
from flextool.input_writer import InputWriteError, Refusal
from flextool.process_inputs.read_self_describing_excel import Cell

#: The option of the import commands that writes the rest without asking.
SKIP_REFUSED = "--skip-refused"
SKIP_REFUSED_HELP = ("When the database refuses some items of the workbook (a parameter it does not have, say): leave them out and write "
                     "the rest. Without it the command asks in a terminal, and elsewhere writes nothing")
#: The exit status of an import that wrote nothing because the database refused some items.
EXIT_REFUSED = 3
#: How many lines of a kind, and how many cells on a line, a terminal shows.
MOST_LINES = 25
#: The first and the last line of the list, by which the window finds it in the output of the command.  The last one is not there
#: when nothing is left to write.
FIRST_LINE = "The database refuses "
LAST_LINE = "The rest that can be written: "


def listing(error: InputWriteError, most: int | None = None) -> tuple[str, bool]:
    """The list of the refused items of a workbook, of what is left out with them and of how much the rest is, and whether it is
    shortened: with *most* it has at most so many lines of each kind, and so many cells on a line.  Without it every item is
    there, by its cell or its name; those with the same fault on a sheet share a line."""
    refused, rest = error.refused, error.rest
    lines, shortened = _lines(refused, most)
    lines = [f"{FIRST_LINE}{_number(len(refused), 'item')} of the workbook:", *lines]
    if rest is not None:
        if rest.left_out:
            more, also = _lines(rest.left_out, most)
            lines += [f"Left out with them, because {'it needs' if len(rest.left_out) == 1 else 'they need'} something that is refused: "
                      f"{_number(len(rest.left_out), 'item')}:", *more]
            shortened |= also
        if _something_is_left(error):
            others = f"; and {_number(rest.others, 'change')} of what the database has" if rest.others else ""
            lines.append(f"{LAST_LINE}{_number(rest.values, 'value')}, {_number(rest.entities, 'entity', 'entities')}, "
                         f"{_number(rest.alternatives, 'alternative')} and {_number(rest.scenarios, 'scenario')}{others}.")
    return "\n".join(lines), shortened


def of_output(lines: Sequence[str]) -> list[str] | None:
    """The list in the output *lines* of an import command that ended with :data:`EXIT_REFUSED`; ``None`` when it has no rest
    that could be written."""
    first = next((at for at, line in enumerate(lines) if line.startswith(FIRST_LINE)), None)
    last = next((at for at, line in enumerate(lines) if line.startswith(LAST_LINE)), None)
    return None if first is None or last is None else list(lines[first:last + 1])


def _something_is_left(error: InputWriteError) -> bool:
    return error.rest is not None and any(error.rest[:5])


def _number(count: int, one: str, many: str | None = None) -> str:
    return f"{count} {one if count == 1 else many or one + 's'}"


def _lines(refused: Sequence[Refusal], most: int | None) -> tuple[list[str], bool]:
    """A line for the items with the same fault on a sheet, with every cell, and whether *most* shortened them."""
    alike: dict[tuple[str, str], list[Refusal]] = {}
    for refusal in refused:
        alike.setdefault((getattr(refusal.where, "sheet", ""), refusal.fault), []).append(refusal)
    lines: list[str] = []
    shortened = False
    for (sheet, fault), refusals in alike.items():
        cells = {refusal.where for refusal in refusals if isinstance(refusal.where, Cell)}
        if len(refusals) == 1 or len(cells) < len(refusals):        # (several of one cell: their names tell them apart)
            lines += [f"  - {refusal.where}: {refusal.what}: {fault}" if refusal.where else f"  - {refusal}" for refusal in refusals]
            continue
        ranges = _ranges(cells)
        named, left = ", ".join(name for name, _count in ranges[:most]), sum(count for _name, count in ranges[most:]) if most else 0
        shortened |= left > 0
        lines.append(f"  - sheet '{sheet}', cells {named}{f' and {left} more' if left else ''}: {fault} ({len(refusals)} items)")
    if most is not None and len(lines) > most:
        lines, shortened = [*lines[:most], f"  - ... and {_number(len(lines) - most, 'more line', 'more lines')}"], True
    return lines, shortened


def _ranges(cells: Iterable[Cell]) -> list[tuple[str, int]]:
    """The *cells* of a sheet, those on rows after each other in a column as one range (``D4 to D6``), each with its number."""
    runs: list[list[Cell]] = []
    for cell in sorted(cells, key=lambda cell: (cell.column, cell.row)):
        if runs and (cell.column, cell.row - 1) == (runs[-1][-1].column, runs[-1][-1].row):
            runs[-1].append(cell)
        else:
            runs.append([cell])
    return [(run[0].name if len(run) == 1 else f"{run[0].name} to {run[-1].name}", len(run)) for run in runs]


class RestQuestion:
    """Whether the rest of the *workbook* is to be written: yes with *skip_refused*, else the answer of the user in a terminal, else
    no.  A terminal shows a long list shortened, and the whole list goes to a file."""

    def __init__(self, workbook: Path | str, *, skip_refused: bool) -> None:
        self._workbook = Path(workbook)
        self._skip_refused = skip_refused
        self._answered: InputWriteError | None = None

    def __call__(self, error: InputWriteError) -> bool:
        if not _something_is_left(error):
            return False
        if self._skip_refused:
            print(f"{self._shown(error, sys.stdout)}\nThe refused items are left out ({SKIP_REFUSED}).")
            return True
        if not (_is_terminal(sys.stdin) and _is_terminal(sys.stdout)):
            return False
        self._answered = error
        print(self._shown(error, sys.stdout))
        try:
            answer = ask("Write the rest, without the refused items?  Otherwise nothing is written. [y/N] ")
        except (EOFError, KeyboardInterrupt):
            print()
            answer = ""
        return answer.strip().lower() in ("y", "yes")

    def nothing_written(self, error: InputWriteError) -> str:
        """The last words of a command that wrote nothing because of the refused items; the list, if the user has not seen it."""
        if error is self._answered:
            return "Nothing was written."
        or_the_rest = f", or give {SKIP_REFUSED} to write the rest without them" if _something_is_left(error) else ""
        return f"{self._shown(error, sys.stderr)}\nNothing was written. Correct the workbook and import it again{or_the_rest}."

    def _shown(self, error: InputWriteError, stream: TextIO) -> str:
        """The list for *stream*: the whole one where it goes to a log."""
        if not _is_terminal(stream):
            return listing(error)[0]
        text, shortened = listing(error, MOST_LINES)
        if not shortened:
            return text
        whole = listing(error)[0]
        file = self._in_a_file(whole)
        return whole if file is None else f"{text}\nThe whole list is in {file}"

    def _in_a_file(self, text: str) -> Path | None:
        name = f"{self._workbook.stem}.refused.txt"
        for folder in (self._workbook.parent, Path(tempfile.gettempdir())):     # (the workbook may be in a read-only folder)
            try:
                write_text_atomic(folder / name, text + "\n")
                return (folder / name).resolve()
            except OSError:
                continue
        return None


def _is_terminal(stream: TextIO | None) -> bool:
    return stream is not None and stream.isatty()
