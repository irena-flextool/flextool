"""The table of results: values on a grid, with the labels of its rows and columns beside it.

A :class:`ResultTable` is what a result file, a CSV file, a plot and the calculations between them hold::

    rows     period  time          one text column per row level, a row per row of values
    columns  unit    node          one text column per column level, a row per column of values
    values   c0  c1  c2 ...        numbers (Float64), or text in every column; null = empty

Labels are text, none is missing, and they stay in the order they are given; nothing here sorts by name unless it says so.  An
empty cell is null, never NaN and never 0: a NaN that comes in, or that a calculation gives (0 / 0, inf - inf), becomes null.  Kinds of tables: a *set* has rows only (``columns`` without a level); a *total* has one column of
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
``times``, ``ratio``   each cell with the cell of a table that has some of the same levels: a price per commodity, a duration per step
``times_column``       each column with a number per label: a unit size per process
``plus``, ``minus``    cell by cell with a table of the same rows and the same column levels
``sum_columns``        over the columns with the same labels of the levels *by*
``sum_rows``           over the rows with the same labels: steps to periods
``on_rows``            the same columns on other rows
``beside``             tables on the same rows side by side
``where``              the rows or columns that a condition on the labels keeps
``emptied``            some cells made empty
=====================  ===============================================================================================

**What a missing partner means** has to be said wherever one can be missing, with ``missing=``:

* ``"error"`` (the default): :class:`MissingLabels`, naming the table and the first label without a partner;
* ``"empty"``: the cells it would have had a part in are empty;
* ``0``: it counts as 0; in ``plus`` and ``minus`` an empty cell counts as 0 too, but a cell without a value on both sides is empty;
* ``"skip"`` (``pick`` only): a label that no column has is left out.

Any other value is an error, also where nothing is missing.

An *empty cell* of a partner that is there is not a missing partner: it makes the product, ratio, sum or difference empty.
Sums over rows or columns skip empty cells, and a sum of empty cells only is 0.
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

    # -- choosing rows and columns ---------------------------------------------------------------------------------

    def at_rows(self, places: "pl.Series | np.ndarray") -> ResultTable:
        """The rows at *places*, in that order."""
        places = pl.Series(places)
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

    def ratio(self, other: ResultTable, *, missing: Missing = "error") -> ResultTable:
        """Each cell divided by the cell of *other* with the same labels, found as in :meth:`times`.  0 / 0 is empty."""
        return self._with_partner(other, missing, lambda a, b: a / b)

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

    def sum_columns(self, by: Sequence[str], *, sort: bool = False) -> ResultTable:
        """The sums of the columns with the same labels of the levels *by*, in the order first seen, or with *sort* by name (a level that
        holds only whole numbers, such as a tier: by number).  Without a level in *by*: a total, the sum over all columns."""
        self._calculates()
        if not by:
            cells = [f"c{i}" for i in range(self.values.width)]
            return ResultTable.total(self.rows, self.values.select(pl.sum_horizontal(cells)).to_series() if cells
                                     else pl.repeat(0.0, self.rows.height, eager=True), self.name)
        groups = (self.columns.with_row_index("__place").group_by(by, maintain_order=True).agg("__place"))
        groups = groups.sort([_sort_key(groups[level]) for level in by]) if sort else groups
        sums = self.values.select(pl.sum_horizontal(f"c{p}" for p in places).alias(f"c{i}")
                                  for i, places in enumerate(groups["__place"].to_list()))
        return ResultTable(self.rows, groups.select(by), sums, self.name)

    def sum_rows(self, by: Sequence[str]) -> ResultTable:
        """The sums of the rows with the same labels of the levels *by* (at least one), in the order first seen."""
        self._calculates()
        if not by:
            raise ValueError(f"{self._what()}: a sum over all rows has no row level")
        labelled = pl.concat([self.rows.select(pl.col(level).alias(f"__{level}") for level in by), self._as_high(self.values)], how="horizontal")
        sums = labelled.group_by([f"__{level}" for level in by], maintain_order=True).agg(pl.col(self.values.columns).sum())
        return ResultTable(sums.select(pl.col(f"__{level}").alias(level) for level in by), self.columns, sums.select(self.values.columns), self.name)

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
        places = wanted.join(labels.with_row_index(_RIGHT), on=wanted.columns, how="left", maintain_order="left")[_RIGHT]
        if missing == "error" and places.null_count():
            raise MissingLabels(f"{other} has no {side} {_shown(wanted, places.is_null().arg_true()[0])}")
        return places

    def _with_partner(self, other: ResultTable, missing: Missing, combine) -> ResultTable:
        _check("missing", missing)
        self._calculates()
        other._calculates()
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


__all__ = ["AxisLabels", "MissingLabels", "Missing", "ResultTable", "TextTable", "TOTAL", "label_texts"]
