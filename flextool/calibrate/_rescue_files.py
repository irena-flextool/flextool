"""The files for what a long run found, or replaced, and could not leave in the database: the energy margins of the calibration
here, the iterations of the representative periods in :mod:`flextool.representative_periods.netload_iterate`."""

from __future__ import annotations

import csv
import io
from collections.abc import Iterable, Sequence
from pathlib import Path

from flextool._atomic_write import write_text_atomic
from flextool.calibrate._db_alt import Adder
from flextool.input_writer import KeptValues, numbers_of

#: The margins that the solves of a calibration gave, which did not finish.
MARGINS_FILENAME = "margins_not_written.csv"
MARGINS_COLUMNS = ("node", "period", "time", "energy_margin_adder")
#: The margins of the calibration before it, which could not be put back.
EARLIER_FILENAME = "margins_before.csv"
EARLIER_COLUMNS = ("node", "parameter", "period", "time", "value")


def save_margins(adders: dict[str, Adder], out_dir: Path) -> str:
    """Save the *adders* in :data:`MARGINS_FILENAME` of *out_dir*, a row for each node, or for each of its time steps, and say
    where they are (:func:`save_rows`)."""
    rows: list[tuple] = []
    for node, adder in sorted(adders.items()):
        cells = sorted(adder.items()) if isinstance(adder, dict) else [(("", ""), adder)]
        rows += [(node, period, time, value) for (period, time), value in cells]
    return save_rows(out_dir / MARGINS_FILENAME, MARGINS_COLUMNS, rows)


def save_earlier(kept: KeptValues, out_dir: Path) -> str:
    """Save the *kept* node values of the calibration alternative in :data:`EARLIER_FILENAME` of *out_dir*, all parameters, and
    say where they are."""
    rows = [("/".join(byname), parameter, *(*keys, "", "")[:max(2, len(keys))], value)
            for byname, parameter, keys, value in numbers_of(kept)]
    return save_rows(out_dir / EARLIER_FILENAME, EARLIER_COLUMNS, rows)


def save_rows(path: Path, columns: Sequence[str], rows: Iterable[Sequence]) -> str:
    """Save the *rows* in the CSV file *path* and say where they are, for a message.  When the file cannot be written either (a
    full disk), they are printed."""
    text = io.StringIO()
    writer = csv.writer(text, lineterminator="\n")
    writer.writerow(columns)
    writer.writerows(rows)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        write_text_atomic(path, text.getvalue())
    except OSError as exc:
        print(text.getvalue(), flush=True)
        return f"printed above, as {path} could not be written either ({exc.strerror or exc})"
    return f"in {path}"


def _previous(path: Path) -> Path:
    return path.with_name(f"{path.stem}_previous{path.suffix}")


def set_aside(*paths: Path) -> None:
    """Rename the files that an earlier run left at *paths* to ``<name>_previous``, so that none is taken for one of this run; what
    is in them may still be of use."""
    for path in paths:
        try:
            path.replace(_previous(path))
        except FileNotFoundError:
            pass
        except OSError as exc:          # (Windows, when Excel has it open)
            print(f"This file is of an earlier run and could not be renamed ({exc.strerror}): {path}", flush=True)


def remove_left(*paths: Path) -> None:
    """Remove the files at *paths* that earlier runs left, and those that were set aside: this run finished."""
    for path in (file for given in paths for file in (given, _previous(given))):
        try:
            path.unlink(missing_ok=True)
        except OSError as exc:
            print(f"The file of an earlier run that did not finish could not be deleted ({exc.strerror}): {path}", flush=True)
