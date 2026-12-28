"""The CSV file of a result table: a header row per column level, then the row labels and the numbers with 8 significant digits."""
from __future__ import annotations

import csv
import io
import os
from collections.abc import Mapping

import polars as pl

from flextool.result_table import TOTAL, ResultTable

#: The header of the values of a table without column labels.
TOTAL_HEADER = "value"


def csv_header(table: ResultTable) -> list:
    """The header of each column of the file: its text, or with several column levels a tuple with the text of each header row
    (that of a row level stands in the first)."""
    names = [name or ("index" if table.rows.width == 1 else f"level_{i}") for i, name in enumerate(table.rows.columns)]
    if table.columns.width > 1:
        names = [(name, *[""] * (table.columns.width - 1)) for name in names]
    return names + value_headers(table)


def value_headers(table: ResultTable) -> list:
    """The labels of the columns of values, that of a total :data:`TOTAL_HEADER`."""
    return [TOTAL_HEADER] if table.is_total else list(table.column_labels)


def with_solves(table: ResultTable, steps: pl.DataFrame, periods: Mapping[str, str]) -> ResultTable:
    """*table* with the row level ``solve`` in front of ``period``: for a table per step the solve that *steps* (``period, time,
    solve``) has, else that of *periods*; "" for a row without one.  Unchanged with a solve level, without a period level, and
    for a set."""
    levels = table.rows.columns
    if table.is_set or "solve" in levels or "period" not in levels:
        return table
    if "time" in levels:
        solves = table.rows.join(steps, on=["period", "time"], how="left", maintain_order="left")["solve"].fill_null("")
    else:
        solves = table.rows["period"].replace_strict(dict(periods), default="", return_dtype=pl.String)
    place = levels.index("period")
    return ResultTable(table.rows.select(*levels[:place], solves.alias("solve"), *levels[place:]), table.columns, table.values, table.name)


def write_table_csv(table: ResultTable, path: str) -> None:
    """Write *table* to the file *path*: a whole number without a point, an empty cell as nothing."""
    header = csv_header(table)
    rows = [header] if table.columns.width < 2 else [[label[i] for label in header] for i in range(table.columns.width)]
    text = io.StringIO()
    csv.writer(text, lineterminator=os.linesep).writerows(rows)
    labels = table.rows.rename({TOTAL: "__level"} if TOTAL in table.rows.columns else {}).with_columns(pl.all().replace("", None))
    cells = pl.concat([labels, table.values if table.is_text else _number_texts(table.values)], how="horizontal")
    with open(path, "wb") as file:
        file.write(text.getvalue().encode("utf-8"))
        cells.write_csv(file, include_header=False, line_terminator=os.linesep)


def _number_texts(values: pl.DataFrame) -> pl.DataFrame:
    """The numbers of *values* as Python's ``%.8g`` writes them, but for the last digit of a half."""
    if not values.width:
        return values
    number = pl.all().round_sig_figs(8)
    rounded = values.select(number)
    text = rounded.select(pl.when(pl.all() == pl.all().round()).then(pl.all().cast(pl.Int64, strict=False).cast(pl.String))
                          .otherwise(pl.all().cast(pl.String)).name.keep())
    # %.8g writes very large and very small numbers with an exponent; they are few.
    size = rounded.select(pl.all().abs())
    exponent = size.select(((pl.all() >= 1e8) | ((pl.all() < 1e-4) & (pl.all() > 0))).fill_null(False))
    for name, some in exponent.select(pl.all().any()).row(0, named=True).items():
        if some:
            at = exponent[name].arg_true()
            text = text.with_columns(text[name].scatter(at, [f"{v:.8g}" for v in values[name].gather(at)]))
    return text
