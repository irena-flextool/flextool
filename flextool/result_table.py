"""The table of results: values on a grid, with the labels of its rows and columns beside it.

A :class:`ResultTable` is what a result file, a CSV file, a plot and the calculations between them hold::

    rows     period  time          one text column per row level, a row per row of values
    columns  unit    node          one text column per column level, a row per column of values
    values   c0  c1  c2 ...        numbers (Float64), or text in every column; null = empty

Labels are text, none is missing, and they stay in the order they are given; nothing here sorts by name unless it says so.  An
empty cell is null, never NaN and never 0: a NaN that comes in, or that a calculation gives (inf - inf), becomes null.  Kinds of tables: a *set* has rows only (``columns`` without a level); a *total* has one column of
values without a label (one column level named "" with the label ""); a *text table* has text values and is stored, written and
read as any other, but the functions that calculate refuse it.  *name* is only for messages.

**A new table** (an ``out_*`` function of ``process_outputs``).  The engine hands over a long polars frame
(``RollBlock.report``); the function returns ``[(table, "<table name>")]``::

    loading = ResultTable.from_long(report, rows=["period", "time"], columns=["connection", "parameter"], value="value",
                                    name="n_1_loading_dt_e")
    worst = ResultTable.from_long(report, rows=["period", "time"], columns=["group"], value="outage", name="n_1_worst_outage_dt_e")
    return [(loading, loading.name), (worst, worst.name)]

Rows and columns come in the order they first have in the frame, or in that of *all_rows* / *all_columns*, which also keep
labels without a value; a combination that the frame lacks is empty.  Nothing is lost without a word: a missing label (null) in
the frame, two values for one cell, and a value outside *all_rows* / *all_columns* are errors (the last unless
``outside="skip"``).  Numbers and text do not go into one table.
``write_outputs`` puts periods and steps in the order of the run, writes ``-0.0`` as ``0.0`` and adds the scenario.  Then the
places every table has: ``ALL_OUTPUTS`` (``write_outputs``), ``OUTPUT_DIMS`` and ``OUTPUT_TRANSFORM`` (``_output_meta``),
``_output_descriptions``, a field of ``TimeSeriesResults`` (``scenario_comparison/data_models.py``; without it the comparison leaves
the table out), and ``FEATURE_TABLES`` (``reduced_cells``) when a solve can leave its feature out.

**Calculating.**  Labels are matched by joins of the label frames, values by one polars query; the callers have no loop over
entities, periods or steps.  Functions return a new table and leave rows and columns in their order.

=====================  ===============================================================================================
``pick``               the columns that a frame of labels names, once per row of it (a node in two groups: twice), with its further
                       levels; the same column twice is refused unless ``repeated=True``
``times``, ``ratio``   each cell with the cell of a table that has some of the same levels: a price per commodity, a duration per step;
                       a ratio to 0 is empty, or 0 with ``by_zero=0``
``times_column``       each column with a number per label: a unit size per process (``factors`` of a total)
``plus``, ``minus``    cell by cell with a table of the same rows and the same column levels
``sum_columns``        over the columns with the same labels of the levels *by*
``sum_rows``           over the rows with the same labels: steps to periods
``column_sums``        over all rows: a total with the labels of the columns as its rows
``max_columns``, ``min_columns``, ``max_rows``  the largest (smallest) value of them
``first_rows``         the first value of them
``average_rows``       their weighted average, over the cells that have a value
``on_rows``            the same columns on other rows
``beside``             tables on the same rows side by side
``where``              the rows or columns that a condition on the labels keeps
``column_order``       the columns in the order of some of their labels
``with_levels``        other column levels: renamed, left out, or a new one with one label
``stacked``            a column level moved to the rows: periods x (entity, line) to (period, entity) x line
``scaled``, ``clipped``  each cell times a number; no cell below or above a number
``zero_within``        0 where a cell is within the floor of another table (solver noise)
``filled``, ``emptied``  a number in the empty cells; some cells made empty
``long``               the cells as a long frame, for joins that a table cannot do
``numbers``            the numbers as an array, for a calculation that is numpy; its rows and columns by :func:`places_of`
=====================  ===============================================================================================

**What a missing partner means** has to be said wherever one can be missing, with ``missing=``:

* ``"error"`` (the default): :class:`MissingLabels`, naming the table and the first label without a partner;
* ``"empty"``: the cells it would have had a part in are empty;
* ``0``: it counts as 0; in ``plus`` and ``minus`` an empty cell counts as 0 too, but a cell without a value on both sides is empty;
* ``"skip"`` (``pick`` only): a label that no column has is left out.

Any other value is an error, also where nothing is missing.  A table without columns misses no partner.

An *empty cell* of a partner that is there is not a missing partner: it makes the product, ratio, sum or difference empty.
Sums over rows or columns skip empty cells, and a sum of empty cells only is 0, or empty with ``nothing="empty"``.  Where values of
both signs cancel, a rest that is only the rounding of the sum (:func:`_limit` of the sizes of its terms: 1e-14 of them for 48) is 0.
"""
from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, replace
from functools import cached_property
from typing import Literal

import numpy as np
import polars as pl

Missing = Literal["error", "empty", 0]

#: The name of the one column level of a total.
TOTAL = ""
_LEFT, _RIGHT = "__left", "__right"

class MissingLabels(ValueError):
    """A row or column has no partner in the other table, and the caller did not say what that means."""


class TextTable(TypeError):
    """A calculation was asked of a table with text values."""


class AxisLabels:
    """The labels of one side of a table as ``_output_meta`` reads them: iterated, a tuple per row or column (the label itself
    with one level); ``names``; ``get_level_values(name)``."""

    def __init__(self, labels: pl.DataFrame) -> None:
        self._labels = labels
        self.names = [name or None for name in labels.columns]

    def __len__(self) -> int:
        return self._labels.height

    def __iter__(self) -> Iterator:
        if self._labels.width == 1:
            return iter(self._labels.to_series().to_list())
        return iter(self._labels.rows())

    def get_level_values(self, name: str) -> list[str]:
        return self._labels[name].to_list()


@dataclass(frozen=True)
class ResultTable:
    """See the module's description.  *rows* has at least one level."""

    rows: pl.DataFrame
    columns: pl.DataFrame
    values: pl.DataFrame
    name: str = ""

    def __post_init__(self) -> None:
        if not self.rows.width:
            raise ValueError(f"the table {self.name!r} has no row level")
        if self.values.width != self.columns.height or (self.values.width and self.values.height != self.rows.height):
            raise ValueError(f"the table {self.name!r} has {self.rows.height} rows and {self.columns.height} columns of labels, but "
                             f"values of {self.values.height} x {self.values.width}")
        if self.values.columns != _numbered(self.values.width):
            object.__setattr__(self, "values", _renamed(self.values))
        types = set(self.values.dtypes)
        if not types <= {pl.Float64} and types != {pl.String}:
            raise ValueError(f"the values of the table {self.name!r} are neither all numbers (Float64) nor all text: "
                             f"{', '.join(sorted(map(str, types)))}")
        for side in ("rows", "columns"):
            labels = getattr(self, side)
            if any(dtype != pl.String for dtype in labels.dtypes):
                labels = labels.select(map(label_texts, labels))
                object.__setattr__(self, side, labels)
            _refuse_missing(labels, self.name)
        if types == {pl.Float64} and self.values.select(pl.any_horizontal(pl.all().is_nan().any())).item():
            object.__setattr__(self, "values", self.values.select(pl.all().fill_nan(None)))

    # -- making one ------------------------------------------------------------------------------------------------

    @classmethod
    def from_long(cls, long: pl.DataFrame, *, rows: Sequence[str], columns: Sequence[str], value: str = "value",
                  all_rows: "pl.DataFrame | None" = None, all_columns: "pl.DataFrame | None" = None,
                  outside: 'Literal["error", "skip"]' = "error", name: str = "") -> ResultTable:
        """The table of the long frame *long*: *rows* and *columns* are its label columns (they become the levels), *value* its
        column of numbers or of text.  With *all_rows* / *all_columns* (frames with these columns) the table has just these, in
        their order; a row of *long* outside them is an error, or with *outside* ``"skip"`` left out.  A missing label and two
        values for one cell are errors."""
        _check("outside", outside, ("error", "skip"))
        if not columns:
            raise ValueError(f"the table {name!r} needs a column level (ResultTable.total: one number per row)")
        kind = long.schema[value]
        if kind in (pl.String, pl.Categorical, pl.Enum):
            values = long[value].cast(pl.String)
        elif kind.is_numeric() or kind in (pl.Boolean, pl.Null):
            values = long[value].cast(pl.Float64)
        else:
            raise ValueError(f"the values of the table {name!r} are neither numbers nor text: {kind}")
        cells = long.select(label_texts(long[level]) for level in (*rows, *columns))
        _refuse_missing(cells, name)

        def labels(levels: Sequence[str], given: "pl.DataFrame | None") -> pl.DataFrame:
            source = cells if given is None else given.select(label_texts(given[level]) for level in levels)
            return source.select(levels).unique(maintain_order=True)

        row_labels, column_labels = labels(rows, all_rows), labels(columns, all_columns)
        placed = (cells.lazy().join(row_labels.lazy().with_row_index("__row"), on=list(rows), how="left", maintain_order="left")
                  .join(column_labels.lazy().with_row_index("__column"), on=list(columns), how="left", maintain_order="left")
                  .select("__row", "__column", values.alias("__value")).collect())
        away = placed.select(pl.col("__row").is_null() | pl.col("__column").is_null()).to_series()
        if away.any():
            if outside == "error":
                raise MissingLabels(f"the table {name!r} has a value outside its rows and columns: {_shown(cells, away.arg_true()[0])}")
            placed = placed.filter(~away)
        if placed.select("__row", "__column").is_duplicated().any():
            twice = placed.filter(placed.select("__row", "__column").is_duplicated())[0]
            raise ValueError(f"the table {name!r} has two values for one cell: {_shown(row_labels, twice['__row'][0])}, "
                             f"{_shown(column_labels, twice['__column'][0])}")
        height, width = row_labels.height, column_labels.height
        cell = pl.DataFrame({"__cell": placed["__column"].cast(pl.Int64) * height + placed["__row"], "__value": placed["__value"]})
        whole = pl.DataFrame({"__cell": pl.int_range(height * width, eager=True)}).join(cell, on="__cell", how="left", maintain_order="left")
        values = [whole["__value"].slice(i * height, height).alias(f"c{i}") for i in range(width)]
        return cls(row_labels, column_labels, pl.DataFrame(values), name)

    @classmethod
    def of_matrix(cls, rows: pl.DataFrame, columns: pl.DataFrame, matrix: np.ndarray, name: str = "") -> ResultTable:
        """The table of the numbers ``matrix[column, row]``; NaN becomes empty."""
        return cls(rows, columns, pl.DataFrame([pl.Series(f"c{i}", line, dtype=pl.Float64) for i, line in enumerate(matrix)]), name)

    @classmethod
    def set_of(cls, members: pl.DataFrame, name: str = "") -> ResultTable:
        """The set of the rows *members*: a table without values."""
        return cls(members, pl.DataFrame(), pl.DataFrame(), name)

    @classmethod
    def total(cls, rows: pl.DataFrame, values: pl.Series, name: str = "") -> ResultTable:
        """One number per row, without a column label."""
        return cls(rows, pl.DataFrame({TOTAL: [""]}), pl.DataFrame([values.cast(pl.Float64).alias("c0")]), name)

    # -- what it is ------------------------------------------------------------------------------------------------

    @property
    def is_set(self) -> bool:
        return self.columns.width == 0

    @property
    def is_total(self) -> bool:
        return self.columns.columns == [TOTAL] and self.columns[TOTAL].to_list() == [""]

    @property
    def is_text(self) -> bool:
        return pl.String in self.values.dtypes

    @property
    def is_empty(self) -> bool:
        """Whether it has no cell."""
        return self.rows.height == 0 or self.values.width == 0

    @cached_property
    def row_labels(self) -> AxisLabels:
        return AxisLabels(self.rows)

    @cached_property
    def column_labels(self) -> AxisLabels:
        return AxisLabels(self.columns)

    def factors(self, **levels: str) -> pl.DataFrame:
        """The numbers of this total as :meth:`times_column` takes them: its row levels, those of *levels* under another name
        (``node="entity"``), and ``value``."""
        if not self.is_total:
            raise ValueError(f"{self._what()} has more than one number per row")
        return self.rows.rename({level: name for name, level in levels.items()}).with_columns(self.values["c0"].alias("value"))

    def numbers(self, rows: "pl.Series | None" = None, columns: "pl.Series | None" = None) -> np.ndarray:
        """The numbers as an array rows x columns (each column in one piece), an empty cell NaN.  *rows*, *columns*: only the places
        that :func:`places_of` found, in its order; NaN where it found none."""
        self._calculates()
        places = range(self.values.width) if columns is None else columns.to_list()
        height = self.rows.height if rows is None else len(rows)
        known = [i for i, place in enumerate(places) if place is not None]
        out = np.full((height, len(places)), np.nan, order="F")
        if known and height and self.rows.height:
            cells = self.values.select(pl.col(f"c{places[i]}").alias(f"c{i}") for i in known)
            out[:, known] = (cells if rows is None else cells.select(pl.all().gather(rows))).to_numpy()
        return out

    def long(self) -> pl.DataFrame:
        """The cells that have a value as a long frame: the row levels, the column levels and ``value``, a column of the table after the other
        (the reverse of :meth:`from_long`)."""
        cells = self.values.unpivot(variable_name="__column", value_name="value") if self.values.width else pl.DataFrame(schema={"value": pl.Float64})
        height, width = self.rows.height, self.values.width
        rows, columns = np.tile(np.arange(height), width), np.repeat(np.arange(width), height)
        there = cells["value"].is_not_null()
        return pl.concat([self.rows[rows].filter(there), self.columns[columns].filter(there), cells.select("value").filter(there)], how="horizontal")

    # -- choosing rows and columns ---------------------------------------------------------------------------------

    def at_rows(self, places: "pl.Series | np.ndarray | Sequence[int]", labels: "pl.DataFrame | None" = None) -> ResultTable:
        """The rows at *places*, in that order.  With *labels* they get these labels, and a null of *places* is an empty row: the value of
        another step (the one before) or of the period of each step, by :func:`places_of`."""
        places = pl.Series(places)
        places = places.cast(pl.UInt32) if places.dtype == pl.Null else places
        if labels is not None:
            values = self.values.select(pl.all().gather(places)) if self.values.width and self.rows.height else self.values.clear(labels.height)
            return ResultTable(labels, self.columns, values, self.name)
        return replace(self, rows=self.rows[places], values=self.values[places] if self.values.width else self.values)

    def at_columns(self, places: Iterable[int]) -> ResultTable:
        """The columns at *places*, in that order; one can be there more than once."""
        places = list(places)
        return replace(self, columns=self.columns[pl.Series(places, dtype=pl.UInt32)],
                       values=self.values.select(pl.col(f"c{p}").alias(f"c{i}") for i, p in enumerate(places)))

    def where(self, *, rows: "pl.Expr | None" = None, columns: "pl.Expr | None" = None) -> ResultTable:
        """The rows and the columns whose labels fulfil the expressions *rows* and *columns* on their levels (a condition that
        gives null is not fulfilled)."""
        out = self
        if rows is not None:
            keep = self.rows.select(rows.fill_null(False).alias("__keep"))["__keep"]
            out = out if keep.all() else out.at_rows(keep.arg_true())
        if columns is not None and self.columns.width:
            keep = self.columns.select(columns.fill_null(False).alias("__keep"))["__keep"]
            out = out if keep.all() else out.at_columns(keep.arg_true())
        return out

    def column_order(self, *by: "str | pl.Expr") -> ResultTable:
        """The columns sorted by the expressions (or levels) *by* on their labels; those that are equal stay in their order."""
        return self.at_columns(self.columns.select(pl.arg_sort_by(by, maintain_order=True)).to_series()) if self.columns.height else self

    def without_zero_columns(self) -> ResultTable:
        """The columns that have an empty cell or one that is not 0."""
        self._calculates()
        kept = self.values.select((pl.all().is_null() | (pl.all() != 0.0)).any())
        return self.at_columns([i for i, keep in enumerate(kept.row(0) if self.values.width else ()) if keep])

    def with_levels(self, **levels: "str | pl.Expr") -> ResultTable:
        """The same columns with the levels *levels*, in this order: each the name of a level of this table, or an expression on them."""
        made = {name: pl.col(level) if isinstance(level, str) else level for name, level in levels.items()}
        return replace(self, columns=self.columns.with_columns(**made).select(*made))

    def filled(self, value: float = 0.0) -> ResultTable:
        """This table with *value* in its empty cells."""
        self._calculates()
        return self._new(pl.all().fill_null(value))

    def emptied(self, rows: pl.Series, columns: "Iterable[int] | None" = None) -> ResultTable:
        """This table with the cells empty where *rows* (true or false per row) is true, in the columns at the places *columns* only
        (all without them)."""
        rows = rows.fill_null(False)
        chosen = self.values.columns if columns is None else [f"c{i}" for i in columns]
        if not chosen or not rows.any():
            return self
        return replace(self, values=self.values.with_columns(pl.when(pl.lit(~rows)).then(pl.col(chosen)).name.keep()))

    def pick(self, labels: pl.DataFrame, *, missing: 'Literal["error", "skip", "empty", 0]' = "error", repeated: bool = False) -> ResultTable:
        """The columns named by the rows of *labels*, in their order: a frame with some of the column levels, and maybe further levels,
        which are added behind the table's own (``group`` and ``node``: the columns of each node, once per group that has it).  A row
        of *labels* that no column has: *missing*; with ``"empty"`` or ``0`` *labels* must have all levels of the table.  Two
        columns with the same labels, which a sum would count twice, are an error unless *repeated*."""
        _check("missing", missing, ("error", "skip", "empty", 0))
        labels = labels.select(map(label_texts, labels))
        _refuse_missing(labels, self.name)
        shared = [level for level in labels.columns if level in self.columns.columns]
        if not shared:
            raise ValueError(f"{self._what()} has none of the column levels {labels.columns}")
        found = labels.with_row_index(_LEFT).join(self.columns.with_row_index(_RIGHT), on=shared, how="left", maintain_order="left_right")
        absent = found[_RIGHT].is_null()
        if absent.any() and missing != "skip":
            if missing == "error":
                raise MissingLabels(f"{self._what()} has no column {_shown(labels.select(shared), found.filter(absent)[_LEFT][0])}")
            if set(shared) != set(self.columns.columns):
                raise ValueError(f"{self._what()}: columns to add need all levels {self.columns.columns}, not only {shared}")
        found = found.filter(~absent) if missing == "skip" else found
        added = [level for level in labels.columns if level not in shared]
        kept = self.values.select(
            (pl.col(f"c{p}") if p is not None else self._filled(missing)).alias(f"c{i}") for i, p in enumerate(found[_RIGHT].to_list()))
        columns = found.select(*self.columns.columns, *added)
        if not repeated:
            self._refuse_repeated(columns, f"the choice from {self._what()}")
        return ResultTable(self.rows, columns, self._as_high(kept), self.name)

    def on_rows(self, rows: pl.DataFrame, *, missing: Missing = "error") -> ResultTable:
        """The same columns on the rows *rows* (the same row levels), in their order.  A row that the table lacks: *missing*.  Rows of
        the table that are not among *rows* are left out."""
        _check("missing", missing)
        if rows is self.rows or rows.equals(self.rows):
            return self
        if missing == 0:
            self._calculates()
        places = self._places(rows.select(self.rows.columns), self.rows, missing, "row")
        values = _gathered(self.values, places, missing) if self.values.width else self.values
        return ResultTable(rows.select(self.rows.columns), self.columns, values, self.name)

    # -- calculating -----------------------------------------------------------------------------------------------

    def times(self, other: ResultTable, *, missing: Missing = "error") -> ResultTable:
        """Each cell times the cell of *other* with the same labels.  *other* has some of the row levels (its rows are found by them:
        a price per period) and some of the column levels (a price per commodity), or is a total: one factor per row."""
        return self._with_partner(other, missing, lambda a, b: a * b)

    def ratio(self, other: ResultTable, *, missing: Missing = "error", by_zero: 'Literal["empty", 0]' = "empty") -> ResultTable:
        """Each cell divided by the cell of *other* with the same labels, found as in :meth:`times`.  Where the divisor is 0 there is no
        ratio: *by_zero*, empty or 0 (a share of nothing)."""
        _check("by_zero", by_zero, ("empty", 0))
        no_ratio = pl.lit(None if by_zero == "empty" else 0.0, dtype=pl.Float64)
        return self._with_partner(other, missing, lambda a, b: pl.when(b == 0.0).then(no_ratio).otherwise(a / b))

    def scaled(self, factor: float) -> ResultTable:
        """Each cell times the number *factor*."""
        self._calculates()
        return self._new(pl.all() * factor)

    def absolute(self) -> ResultTable:
        """Each cell without its sign."""
        self._calculates()
        return self._new(pl.all().abs())

    def clipped(self, *, lower: "float | None" = None, upper: "float | None" = None) -> ResultTable:
        """Each cell at least *lower* and at most *upper*; an empty one stays empty."""
        self._calculates()
        return self._new(pl.all().clip(lower, upper))

    def zero_within(self, floor: ResultTable, *, missing: Missing = "error") -> ResultTable:
        """0 where a cell is not larger than the cell of *floor* with the same labels (found as in :meth:`times`), the solver noise of
        what it was calculated from.  An empty floor is 0."""
        return self._with_partner(floor, missing, lambda a, b: pl.when(a.abs() <= b.fill_null(0.0)).then(0.0).otherwise(a))

    def times_column(self, factors: pl.DataFrame, *, value: str = "value", missing: Missing = "error") -> ResultTable:
        """Each column times the number *value* that *factors* has for its labels (the other columns of *factors*: some of the column
        levels, each combination once)."""
        _check("missing", missing)
        self._calculates()
        levels = [c for c in factors.columns if c != value]
        self._refuse_repeated(factors.select(levels), "the factors")
        places = self._places(self.columns.select(levels), factors.select(levels), missing, "column", other="the factors")
        by_column = factors[value].cast(pl.Float64)[places].to_list() if factors.height else [None] * len(places)
        return self._new(pl.col(f"c{i}") * (pl.lit(f, dtype=pl.Float64) if p is not None else self._filled(missing))
                         for i, (p, f) in enumerate(zip(places.to_list(), by_column, strict=True)))

    def plus(self, other: ResultTable, *, missing: Missing = "error") -> ResultTable:
        """Cell by cell with *other*, which has the same rows and column levels.  Columns that only *other* has come last."""
        return self._combined(other, missing, 1.0)

    def minus(self, other: ResultTable, *, missing: Missing = "error") -> ResultTable:
        """As :meth:`plus`, less *other*."""
        return self._combined(other, missing, -1.0)

    def sum_columns(self, by: Sequence[str], *, sort: bool = False, nothing: 'Literal["empty", 0]' = 0, spread: bool = False) -> ResultTable:
        """The sums of the columns with the same labels of the levels *by*, in the order first seen, or with *sort* by name (a level that
        holds only whole numbers, such as a tier: by number).  Without a level in *by*: a total, the sum over all columns.
        *nothing*: what the sum of empty cells only is.  With *spread* an empty cell is not skipped but makes its sum empty."""
        _check("nothing", nothing, ("empty", 0))

        def total(cells: list[pl.Expr]) -> pl.Expr:
            if spread:
                return pl.sum_horizontal(cells, ignore_nulls=False)
            return pl.sum_horizontal(cells) if nothing == 0 else pl.when(pl.any_horizontal(c.is_not_null() for c in cells)).then(pl.sum_horizontal(cells))

        sums = self._over_columns(by, total, 0.0 if nothing == 0 or spread else None, sort)
        if self.columns.height <= sums.columns.height:       # each its own sum
            return sums
        members = self._groups(by, sort)["__place"].to_list() if by else [range(self.columns.height)]

        def rounding(chosen: list[int]) -> pl.DataFrame:
            terms = {i: [pl.col(f"c{p}") for p in members[i]] for i in chosen}
            return self.values.select(_rounding(pl.sum_horizontal(c.is_not_null() for c in cells), pl.sum_horizontal(c.abs() for c in cells)).alias(f"c{i}")
                                      for i, cells in terms.items())

        return sums._without_rounding([sum(self._sizes[p] for p in places) for places in members], max(map(len, members)), rounding)

    def min_columns(self, by: Sequence[str]) -> ResultTable:
        """The smallest of the columns with the same labels of the levels *by*, as :meth:`max_columns`."""
        return self._over_columns(by, pl.min_horizontal, None, False)

    def max_columns(self, by: Sequence[str]) -> ResultTable:
        """The largest of the columns with the same labels of the levels *by*, in the order first seen; of empty cells only: empty."""
        return self._over_columns(by, pl.max_horizontal, None, False)

    def _over_columns(self, by: Sequence[str], over, of_no_column: "float | None", sort: bool) -> ResultTable:
        self._calculates()
        if not by:
            cells = [pl.col(c) for c in self.values.columns]
            return ResultTable.total(self.rows, self.values.select(over(cells)).to_series() if cells
                                     else pl.repeat(of_no_column, self.rows.height, dtype=pl.Float64, eager=True), self.name)
        groups = self._groups(by, sort)
        cells = self.values.select(over([pl.col(f"c{p}") for p in places]).alias(f"c{i}") for i, places in enumerate(groups["__place"].to_list()))
        return ResultTable(self.rows, groups.select(by), cells, self.name)

    def _groups(self, by: Sequence[str], sort: bool) -> pl.DataFrame:
        """The distinct labels *by* of the columns, and ``__place``: the places of the columns that have them."""
        groups = self.columns.with_row_index("__place").group_by(by, maintain_order=True).agg("__place")
        return groups.sort([_sort_key(groups[level]) for level in by]) if sort else groups

    def sum_rows(self, by: Sequence[str], *, nothing: 'Literal["empty", 0]' = 0, spread: bool = False) -> ResultTable:
        """The sums of the rows with the same labels of the levels *by* (at least one), in the order first seen.  *nothing*: what the sum of
        empty cells only is.  With *spread* an empty cell is not skipped but makes its sum empty."""
        _check("nothing", nothing, ("empty", 0))
        cells = pl.col(self.values.columns)
        if spread:
            sums = self._over_rows(by, pl.when(cells.is_not_null().all()).then(cells.sum()))
        else:
            sums = self._over_rows(by, cells.sum() if nothing == 0 else pl.when(cells.is_not_null().any()).then(cells.sum()))
        return sums._without_rounding(self._sizes, self.rows.height, lambda chosen: self.at_columns(chosen)._over_rows(
            by, _rounding(pl.col(f"c{i}" for i in range(len(chosen))).count(), pl.col(f"c{i}" for i in range(len(chosen))).abs().sum())).values)

    @cached_property
    def _sizes(self) -> tuple[float, ...]:
        """The sum of the sizes of the values of each column."""
        return self.values.select(pl.all().abs().sum()).row(0) if self.values.width else ()

    def _without_rounding(self, sizes: Sequence[float], n: int, rounding) -> ResultTable:
        """This table of sums with 0 for each that is only the rounding of its terms (:func:`_rounding`), where values of both signs cancel.  (pandas
        corrects the rounding within a sum, polars does not.)  *sizes*: per column at least the size of the terms of each of its sums, *n* at least
        their number; only the columns with a sum that these allow to be rounding are looked at.  *rounding* gives the limit of each sum in the
        columns at some places.

        This is arithmetic only: it depends on the terms of the same sum, not on units nor on the scaling of a solve, and it does not replace the
        noise of the solver (``process_outputs._solver_noise``: thresholds of each solve in model units, which are far larger)."""
        if not self.values.width or not self.rows.height:
            return self
        most = _limit(n)
        cells = np.abs(self.values.to_numpy())
        smallest = np.min(cells, axis=0, initial=np.inf, where=cells > 0.0)      # in numpy: many columns of a few periods
        chosen = [i for i, (least, size) in enumerate(zip(smallest.tolist(), sizes, strict=True)) if least <= most * size]
        if not chosen:
            return self
        limits = rounding(chosen)
        beside = pl.concat([self.values, limits.rename({c: f"__{i}" for c, i in zip(limits.columns, chosen, strict=True)})], how="horizontal")
        rest = (pl.when(pl.col(f"c{i}").is_finite() & (pl.col(f"c{i}").abs() <= pl.col(f"__{i}"))).then(0.0).otherwise(pl.col(f"c{i}")).alias(f"c{i}") for i in chosen)
        return replace(self, values=beside.with_columns(rest).select(self.values.columns))

    def max_rows(self, by: Sequence[str]) -> ResultTable:
        """The largest of the rows with the same labels of the levels *by*, in the order first seen; of empty cells only: empty."""
        return self._over_rows(by, pl.col(self.values.columns).max())

    def first_rows(self, by: Sequence[str]) -> ResultTable:
        """The first value that is not empty of the rows with the same labels of the levels *by*, in the order first seen."""
        return self._over_rows(by, pl.col(self.values.columns).drop_nulls().first())

    def _over_rows(self, by: Sequence[str], over: pl.Expr) -> ResultTable:
        self._calculates()
        if not by:
            raise ValueError(f"{self._what()}: a sum over all rows has no row level")
        labelled = pl.concat([self.rows.select(pl.col(level).alias(f"__{level}") for level in by), self._as_high(self.values)], how="horizontal")
        cells = labelled.group_by([f"__{level}" for level in by], maintain_order=True).agg(over)
        return ResultTable(cells.select(pl.col(f"__{level}").alias(level) for level in by), self.columns, cells.select(self.values.columns), self.name)

    def column_sums(self) -> ResultTable:
        """The sum of each column over all rows, as a total whose rows are the labels of the columns."""
        self._calculates()
        if not self.values.width:
            return ResultTable.total(self.columns, pl.Series([], dtype=pl.Float64), self.name)
        one_row = ResultTable(pl.DataFrame({"": [""]}), self.columns, self.values.sum(), self.name)
        sums = one_row._without_rounding(self._sizes, self.rows.height, lambda chosen: self.values.select(
            _rounding(pl.col(f"c{i}").count(), pl.col(f"c{i}").abs().sum()) for i in chosen)).values.row(0)
        return ResultTable.total(self.columns, pl.Series(sums, dtype=pl.Float64), self.name)

    def average_rows(self, by: Sequence[str], weight: ResultTable) -> ResultTable:
        """The averages of the rows with the same labels of the levels *by*, each row with its number in the total *weight* (same rows).
        An empty cell counts neither above nor below the line; without a value, or with weights of 0 only, empty."""
        self._calculates()
        if not weight.is_total or not weight.rows.equals(self.rows):
            raise ValueError(f"{self._what()}: the weights are one number for each of its rows")
        w = pl.col("__weight")
        labelled = pl.concat([self.rows.select(pl.col(level).alias(f"__{level}") for level in by), self._as_high(self.values),
                              weight.values.rename({"c0": "__weight"})], how="horizontal")
        groups = labelled.group_by([f"__{level}" for level in by], maintain_order=True)

        def of_values(cells: pl.Expr, c: str) -> pl.Expr:
            return (cells * w).sum() / w.filter(pl.col(c).is_not_null()).sum()

        means = groups.agg(of_values(pl.col(c), c) for c in self.values.columns)
        means = ResultTable(means.select(pl.col(f"__{level}").alias(level) for level in by), self.columns, means.select(self.values.columns), self.name)
        return means._without_rounding(self._sizes, self.rows.height, lambda chosen: groups.agg(
            _rounding(pl.col(f"c{i}").count(), of_values(pl.col(f"c{i}").abs(), f"c{i}")).alias(f"c{i}") for i in chosen).select(f"c{i}" for i in chosen))

    def stacked(self, level: str, *, first: bool = False) -> ResultTable:
        """The column level *level* as a level of the rows: the last one (each row becomes one row per label) or, with *first*, the
        first one (all rows of the first label, then those of the next).  Labels come in the order first seen; a combination
        without a column is empty."""
        self._calculates()
        rest = [name for name in self.columns.columns if name != level]
        moved = self.columns.select(level).unique(maintain_order=True)
        columns = self.columns.select(rest).unique(maintain_order=True) if rest else pl.DataFrame({TOTAL: [""]})
        self._refuse_repeated(self.columns, self._what())
        place = self.columns.select(pl.col(level).replace_strict(moved[level], pl.Series(range(moved.height)), return_dtype=pl.Int64)).to_series()
        beside = self.columns.select(rest).join(columns.with_row_index(_RIGHT), on=rest, how="left", maintain_order="left")[_RIGHT].to_numpy().astype(np.int64) if rest else 0
        height = self.rows.height
        cells = np.full((columns.height, moved.height, height), np.nan)
        cells[beside, place.to_numpy().astype(np.int64)] = self.values.to_numpy().T if self.values.width else np.empty((0, height))
        if first:
            rows = moved.join(self.rows, how="cross", maintain_order="left_right")
        else:
            rows = self.rows.join(moved, how="cross", maintain_order="left_right")
            cells = cells.transpose(0, 2, 1)
        return ResultTable.of_matrix(rows, columns, np.ascontiguousarray(cells).reshape(columns.height, rows.height), self.name)

    def beside(self, *others: ResultTable) -> ResultTable:
        """This table and *others*, which have the same rows and column levels, side by side."""
        for other in others:
            if not other.rows.equals(self.rows) or other.columns.columns != self.columns.columns:
                raise ValueError(f"{self._what()} and {other._what()} do not have the same rows and column levels")
        tables = [t for t in (self, *others) if t.values.width]
        values = (pl.concat([t.values.rename({c: f"{i}_{c}" for c in t.values.columns}) for i, t in enumerate(tables)], how="horizontal")
                  if tables else pl.DataFrame())
        return ResultTable(self.rows, pl.concat([self.columns, *(o.columns for o in others)]), _renamed(values), self.name)

    def without_negative_zero(self) -> ResultTable:
        """This table with every ``-0.0`` as ``0.0``."""
        if self.is_text or not self.values.width:
            return self
        # Not ``+ 0.0``: polars leaves that out as no change.
        return self._new(pl.when(pl.all() == 0.0).then(0.0).otherwise(pl.all()).name.keep())

    # -- levels ----------------------------------------------------------------------------------------------------

    def under(self, level: str, label: str) -> ResultTable:
        """This table with a first column level *level* that has the label *label* in every column (a set: a first row level).  It takes
        the place of the level of a total."""
        first = pl.lit(label, dtype=pl.String).alias(level)
        if self.is_set:
            return replace(self, rows=self.rows.select(first, pl.all()))
        columns = self.columns.drop(TOTAL) if self.is_total else self.columns
        return replace(self, columns=pl.DataFrame({level: [label]}) if self.is_total else columns.select(first, pl.all()))

    def without_first_level(self) -> ResultTable:
        """The table that :meth:`under` made this one of."""
        if self.is_set:
            return replace(self, rows=self.rows.drop(self.rows.columns[0]))
        if self.columns.width == 1:
            return replace(self, columns=pl.DataFrame({TOTAL: [""] * self.columns.height}))
        return replace(self, columns=self.columns.drop(self.columns.columns[0]))

    # -- the insides -----------------------------------------------------------------------------------------------

    def _what(self) -> str:
        return f"the table {self.name!r}" if self.name else f"a table of {self.rows.columns} x {self.columns.columns}"

    def _calculates(self) -> None:
        if self.is_text:
            raise TextTable(f"{self._what()} has text values: they cannot be calculated with")

    def _filled(self, missing: "Missing | str") -> pl.Expr:
        if missing == 0:
            self._calculates()
            return pl.lit(0.0)
        return pl.lit(None, dtype=pl.String if self.is_text else pl.Float64)

    def _as_high(self, values: pl.DataFrame) -> pl.DataFrame:
        """*values* with the height of the rows: a selection of constants only has one row."""
        if values.width and values.height != self.rows.height:
            return values.select(pl.all().first().repeat_by(self.rows.height).explode() if self.rows.height else pl.all().head(0))
        return values

    def _new(self, expressions) -> ResultTable:
        return replace(self, values=self._as_high(_renamed(self.values.select(expressions))))

    def _refuse_repeated(self, labels: pl.DataFrame, whose: str) -> None:
        twice = labels.is_duplicated() if labels.width else pl.Series([], dtype=pl.Boolean)
        if twice.any():
            raise ValueError(f"{whose} has the label {_shown(labels, twice.arg_true()[0])} more than once")

    def _places(self, wanted: pl.DataFrame, labels: pl.DataFrame, missing: "Missing | str", side: str, other: str = "") -> pl.Series:
        """For each row of *wanted* its place in *labels* (the same levels), null where it has none."""
        other = other or self._what()
        self._refuse_repeated(labels, other)
        places = places_of(wanted, labels)
        if missing == "error" and places.null_count():
            raise MissingLabels(f"{other} has no {side} {_shown(wanted, places.is_null().arg_true()[0])}")
        return places

    def _with_partner(self, other: ResultTable, missing: Missing, combine) -> ResultTable:
        _check("missing", missing)
        self._calculates()
        other._calculates()
        if not self.columns.height:         # no cell, so no partner is missing
            return self
        levels = other.rows.columns
        if other.rows is not self.rows and not other.rows.equals(self.rows):
            partner_rows = self.rows.select(levels)
            places = self._places(partner_rows, other.rows, missing, "row", other._what())
            other = replace(other, rows=partner_rows, values=_gathered(other.values, places, missing))
        if other.is_total:
            partners: list = [0] * self.columns.height
        else:
            wanted = self.columns.select(other.columns.columns)
            partners = self._places(wanted, other.columns, missing, "column", other._what()).to_list()
        both = pl.concat([self._as_high(self.values), other.values.rename({c: f"p{c}" for c in other.values.columns})], how="horizontal")
        return replace(self, values=both.select(
            combine(pl.col(f"c{i}"), pl.col(f"pc{p}") if p is not None else self._filled(missing)).alias(f"c{i}") for i, p in enumerate(partners)))

    def _combined(self, other: ResultTable, missing: Missing, sign: float) -> ResultTable:
        _check("missing", missing)
        self._calculates()
        other._calculates()
        if not other.rows.equals(self.rows):
            raise ValueError(f"{self._what()} and {other._what()} do not have the same rows (on_rows)")
        levels = self.columns.columns
        if set(other.columns.columns) != set(levels):
            raise ValueError(f"{self._what()} and {other._what()} do not have the same column levels: {levels} and {other.columns.columns}")
        columns = other.columns.select(levels)
        partners = self._places(self.columns, columns, missing, "column", other._what()).to_list()
        own = self._places(columns, self.columns, missing, "column", self._what())
        only_other = own.is_null().arg_true().to_list()
        both = pl.concat([self.values, other.values.rename({c: f"p{c}" for c in other.values.columns})], how="horizontal")
        nothing = pl.lit(None, dtype=pl.Float64)

        def cell(a: pl.Expr, b: pl.Expr) -> pl.Expr:
            if missing != 0:
                return a + sign * b
            return pl.when(a.is_null() & b.is_null()).then(None).otherwise(a.fill_null(0.0) + sign * b.fill_null(0.0))

        cells = [cell(pl.col(f"c{i}"), pl.col(f"pc{p}") if p is not None else nothing) for i, p in enumerate(partners)]
        cells += [cell(nothing, pl.col(f"pc{p}")) for p in only_other]
        return ResultTable(self.rows, pl.concat([self.columns, columns[only_other]]),
                           both.select(c.alias(f"c{i}") for i, c in enumerate(cells)), self.name)


def _limit(n):
    """The part of the size of its *n* terms that the rounding of a sum can reach: the bound of floating-point summation, with 8 more operations for
    the products (a weight, a duration, a unit size) that the terms were made with, and never more than 1e-12.  A number or an expression."""
    part = (n + 8) * 2.0 ** -52
    return part.clip(upper_bound=1e-12) if isinstance(part, pl.Expr) else min(part, 1e-12)


def _rounding(n: pl.Expr, size: pl.Expr) -> pl.Expr:
    """The most that the rounding of a sum of *n* terms can be, *size* the sum of their sizes."""
    return _limit(n) * size


def places_of(wanted: pl.DataFrame, labels: pl.DataFrame) -> pl.Series:
    """For each row of *wanted* its place in *labels* (the same levels, each row once), null where it has none."""
    places = wanted.join(labels.with_row_index(_RIGHT), on=wanted.columns, how="left", maintain_order="left")[_RIGHT]
    if len(places) != wanted.height:
        twice = labels.filter(labels.is_duplicated())
        raise ValueError(f"the label {_shown(twice, 0)} is there more than once")
    return places


def one_per(labels: pl.DataFrame, by: Sequence[str], *, keep: 'Literal["first", "last"]') -> pl.DataFrame:
    """The rows of *labels*, of those that are the same in the columns *by* the first or the last, in their order."""
    return labels[_one_per(labels.select(by), keep)]


def _one_per(labels: pl.DataFrame, keep: 'Literal["first", "last"]') -> pl.Series:
    """The place of the first or the last of each row of *labels*, in order."""
    return labels.with_row_index(_LEFT).unique(labels.columns, keep=keep)[_LEFT].sort()


def labels_of_both(first: pl.DataFrame, second: pl.DataFrame) -> pl.DataFrame:
    """The labels of two frames with the same levels, each once: in their order when one of them is empty or both are the same, else
    sorted by name."""
    if not second.height or first.equals(second):
        return first
    return second if not first.height else pl.concat([first, second]).unique().sort(first.columns)


def _numbered(width: int) -> list[str]:
    return [f"c{i}" for i in range(width)]


def _renamed(values: pl.DataFrame) -> pl.DataFrame:
    values = values.clone()
    values.columns = _numbered(values.width)
    return values


def _check(what: str, value, allowed: tuple = ("error", "empty", 0)) -> None:
    """Refuse a *value* that is none of *allowed* (``False`` is no 0)."""
    if not any(type(value) is type(a) and value == a for a in allowed):
        raise ValueError(f"{what}={value!r}: it is one of {', '.join(map(repr, allowed))}")


def label_texts(labels: pl.Series) -> pl.Series:
    """*labels* as text: ``str()`` of each distinct label (polars writes a small number in another way)."""
    if labels.dtype == pl.String:
        return labels
    if not labels.dtype.is_float():
        return labels.cast(pl.String)
    distinct = labels.unique().drop_nulls()
    return labels.replace_strict(distinct, [str(v) for v in distinct], default=None, return_dtype=pl.String)


def _sort_key(labels: pl.Series) -> pl.Series:
    """*labels* to sort by: numbers when each is the text of a whole number."""
    numbers = labels.cast(pl.Int64, strict=False)
    return numbers if not numbers.null_count() and numbers.cast(pl.String).equals(labels) else labels


def _refuse_missing(labels: pl.DataFrame, name: str) -> None:
    for level in labels.columns:
        if labels[level].null_count():
            raise ValueError(f"the table {name!r} has a missing label (null) of the level {level!r}, in row "
                             f"{labels[level].is_null().arg_true()[0]}: leave these rows out first, or name them")


def _shown(labels: pl.DataFrame, place: int) -> str:
    """The labels at *place*, for a message."""
    return ", ".join(f"{level} {label!r}" for level, label in zip(labels.columns, labels.row(place), strict=True))


def _gathered(values: pl.DataFrame, places: pl.Series, missing: Missing) -> pl.DataFrame:
    """The rows of *values* at *places*; a row without a place is empty, or 0 with *missing* 0."""
    out = pl.DataFrame({"__place": places}).join(values.with_row_index("__place"), on="__place", how="left", maintain_order="left").drop("__place")
    if missing == 0 and places.null_count():
        out = out.with_columns(pl.when(pl.lit(places.is_null())).then(0.0).otherwise(pl.all()).name.keep())
    return out


__all__ = ["AxisLabels", "MissingLabels", "Missing", "ResultTable", "TextTable", "TOTAL", "label_texts", "labels_of_both", "one_per", "places_of"]
