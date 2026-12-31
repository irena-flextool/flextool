"""What an import does when the database refuses some items of a workbook: the list of them (:func:`listing`), and the question
whether the rest is written (:class:`RestQuestion`).  Nothing is written before the answer; the default is to write nothing."""

from __future__ import annotations

import sys
from collections.abc import Iterator, Sequence

from flextool.input_writer import InputWriteError, Refusal
from flextool.process_inputs.read_self_describing_excel import Cell

#: The option of the import commands that writes the rest without asking.
SKIP_REFUSED = "--skip-refused"
SKIP_REFUSED_HELP = ("When the database refuses some items of the workbook (a parameter it does not have, say): leave them out and write "
                     "the rest. Without it the command asks in a terminal, and elsewhere writes nothing")
#: The exit status of an import that wrote nothing because the database refused some items.
EXIT_REFUSED = 3
#: The first and the last line of the list, by which the window finds it in the output of the command.  The last one is not there
#: when nothing is left to write.
FIRST_LINE = "The database refuses "
LAST_LINE = "The rest that can be written: "


def listing(error: InputWriteError) -> str:
    """The refused items of a workbook, one line for all with the same fault on a sheet, and how much the rest is."""
    refused, rest = error.refused, error.rest
    lines = [f"{FIRST_LINE}{_number(len(refused), 'item')} of the workbook:", *(f"  - {line}" for line in _lines(refused))]
    if rest is not None:
        if rest.left_out:
            lines.append(f"Left out with them, because {'it needs' if rest.left_out == 1 else 'they need'} an entity that is refused: "
                         f"{_number(rest.left_out, 'item')}.")
        if _something_is_left(error):
            lines.append(f"{LAST_LINE}{_number(rest.values, 'value')}, {_number(rest.entities, 'entity', 'entities')}, "
                         f"{_number(rest.alternatives, 'alternative')} and {_number(rest.scenarios, 'scenario')}.")
    return "\n".join(lines)


def of_output(lines: Sequence[str]) -> list[str] | None:
    """The list in the output *lines* of an import command that ended with :data:`EXIT_REFUSED`; ``None`` when it has no rest
    that could be written."""
    first = next((at for at, line in enumerate(lines) if line.startswith(FIRST_LINE)), None)
    last = next((at for at, line in enumerate(lines) if line.startswith(LAST_LINE)), None)
    return None if first is None or last is None else list(lines[first:last + 1])


def _something_is_left(error: InputWriteError) -> bool:
    return error.rest is not None and any((error.rest.values, error.rest.entities, error.rest.alternatives, error.rest.scenarios))


def _number(count: int, one: str, many: str | None = None) -> str:
    return f"{count} {one if count == 1 else many or one + 's'}"


def _lines(refused: Sequence[Refusal]) -> Iterator[str]:
    alike: dict[tuple[str, str], list[Refusal]] = {}
    for refusal in refused:
        alike.setdefault((getattr(refusal.where, "sheet", ""), refusal.fault), []).append(refusal)
    for (sheet, fault), refusals in alike.items():
        first, last = refusals[0].where, refusals[-1].where
        if len(refusals) == 1 or not isinstance(first, Cell) or not isinstance(last, Cell):
            yield from (f"{refusal.where}: {refusal.what}: {fault}" if refusal.where else str(refusal) for refusal in refusals)
        elif all(isinstance(refusal.where, Cell) and refusal.where.column == first.column for refusal in refusals):
            yield f"sheet '{sheet}', cells {first.name} to {last.name}: {fault} ({len(refusals)} items)"
        else:
            yield f"{first} and {len(refusals) - 1} more: {fault}"


class RestQuestion:
    """Whether the rest is to be written: yes with *skip_refused*, else the answer of the user in a terminal, else no."""

    def __init__(self, *, skip_refused: bool) -> None:
        self._skip_refused = skip_refused
        self._answered: InputWriteError | None = None

    def __call__(self, error: InputWriteError) -> bool:
        if not _something_is_left(error):
            return False
        if self._skip_refused:
            print(f"{error}\nThe refused items are left out ({SKIP_REFUSED}).")
            return True
        if not (sys.stdin and sys.stdin.isatty() and sys.stdout.isatty()):
            return False
        self._answered = error
        print(error)
        try:
            answer = input("Write the rest, without the refused items?  Otherwise nothing is written. [y/N] ")
        except EOFError:
            answer = ""
        return answer.strip().lower() in ("y", "yes")

    def nothing_written(self, error: InputWriteError) -> str:
        """The last words of a command that wrote nothing because of the refused items; the list, if the user has not seen it."""
        if error is self._answered:
            return "Nothing was written."
        or_the_rest = f", or give {SKIP_REFUSED} to write the rest without them" if _something_is_left(error) else ""
        return f"{error}\nNothing was written. Correct the workbook and import it again{or_the_rest}."
