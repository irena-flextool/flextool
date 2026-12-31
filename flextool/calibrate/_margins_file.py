"""The files for what a long run found and could not write to the database: the energy margins of the calibration here, the
iterations of the representative periods in :mod:`flextool.representative_periods.netload_iterate`."""

from __future__ import annotations

import csv
import io
from collections.abc import Iterable, Sequence
from pathlib import Path

from flextool._atomic_write import write_text_atomic
from flextool.calibrate._db_alt import Adder

MARGINS_FILENAME = "margins_not_written.csv"
MARGINS_COLUMNS = ("node", "period", "time", "energy_margin_adder")


def save_margins(adders: dict[str, Adder], out_dir: Path) -> str:
    """Save the *adders* in :data:`MARGINS_FILENAME` of *out_dir*, a row for each node, or for each of its time steps, and say
    where they are (:func:`save_rows`)."""
    rows: list[tuple] = []
    for node, adder in sorted(adders.items()):
        cells = sorted(adder.items()) if isinstance(adder, dict) else [(("", ""), adder)]
        rows += [(node, period, time, value) for (period, time), value in cells]
    return save_rows(out_dir / MARGINS_FILENAME, MARGINS_COLUMNS, rows)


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
