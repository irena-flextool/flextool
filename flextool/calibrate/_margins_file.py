"""The file for energy margins that the calibration could not write to the database."""

from __future__ import annotations

import csv
import io
from pathlib import Path

from flextool._atomic_write import write_text_atomic
from flextool.calibrate._db_alt import Adder

MARGINS_FILENAME = "margins_not_written.csv"
MARGINS_COLUMNS = ("node", "period", "time", "energy_margin_adder")


def save_margins(adders: dict[str, Adder], out_dir: Path) -> str:
    """Save the *adders* in :data:`MARGINS_FILENAME` of *out_dir*, a row for each node, or for each of its time steps, and say
    where they are, for a message.  When the file cannot be written either (a full disk), they are printed."""
    text = io.StringIO()
    writer = csv.writer(text, lineterminator="\n")
    writer.writerow(MARGINS_COLUMNS)
    for node, adder in sorted(adders.items()):
        cells = sorted(adder.items()) if isinstance(adder, dict) else [(("", ""), adder)]
        writer.writerows((node, period, time, value) for (period, time), value in cells)
    path = out_dir / MARGINS_FILENAME
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        write_text_atomic(path, text.getvalue())
    except OSError as exc:
        print(text.getvalue(), flush=True)
        return f"printed above, as {path} could not be written either ({exc.strerror or exc})"
    return f"in {path}"
