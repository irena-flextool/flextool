"""The dimension rules of a plot (``map_dimensions_for_plots``) applied to a result table.

A rule letter says what a level becomes (``config.DIMENSION_RULES``): ``m`` summed, ``a`` averaged, ``y`` summed with the
years each period represents, ``z`` averaged with them; ``t`` / ``i`` the time axis, ``i`` averaged over chunks of steps;
``b`` the labels of the bars, ``e`` the outer part of those labels; ``u`` subplots, ``l`` lines, ``s`` stack parts, ``g``
bars side by side, ``f`` files.  A collapse gives one cell per label tuple of the levels that stay; where a level stood in
the result table (rows or columns) does not matter, only its letter.  Every step but the last works on a whole table: each
row label with each column label (:class:`~flextool.plot_outputs.long_table.PlotTable`).  The outcome is a
:class:`RuledTable`: a matrix with the time axis or the bar labels as rows and one series per column.
"""
from __future__ import annotations

import logging
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np
import polars as pl

from flextool.plot_outputs import ordering
from flextool.plot_outputs.config import PlotConfig
from flextool.plot_outputs.format_helpers import break_positions, gap_rows_before
from flextool.plot_outputs.long_table import PlotTable, distinct

logger = logging.getLogger(__name__)

#: The letters of the levels that tell series apart: files, subplots, lines, stack parts, bars side by side and the outer
#: bar labels.  The chart type draws nothing for some of them (:func:`_hidden_levels`).
_SERIES_RULES = frozenset("fulsge")
_SUM_RULES, _MEAN_RULE = frozenset("myz"), "a"
#: The names by which the rows of a period or a step are recognised.
_PERIOD_NAMES, _TIME_NAMES = frozenset({"period", "d"}), frozenset({"time", "t"})


@dataclass(frozen=True)
class RuledTable:
    """A result after the dimension rules: ``values[i, j]`` (NaN = empty) is the value of series *j* at row *i*.

    *rows* has one text column per level of the time axis, in time order, or of the bar labels, in the order they are
    drawn.  A series is a tuple of labels over *series_levels*, whose rule letters are *roles*; the series come in no
    particular order (see :meth:`ordered_keys`).  *orders* has the labels of each series level, and of the levels of the
    bar labels, in the order of the ordering rule, and *kinds* its kind.  *summed* and *averaged* are the levels the title
    names.

    *slots* (bar charts): the cells that have a slot; a bar label or a series without any is not drawn.  A slot can be
    empty: it shows that there is no value, which is not a zero."""

    rows: pl.DataFrame
    series_levels: tuple[str, ...]
    roles: str
    orders: dict[str, list[str]]
    kinds: dict[str, str]
    series: tuple[tuple[str, ...], ...]
    values: np.ndarray
    summed: tuple[str, ...] = ()
    averaged: tuple[str, ...] = ()
    slots: np.ndarray | None = None

    def levels_with(self, role: str) -> list[int]:
        """The positions of the series levels with rule letter *role*."""
        return [i for i, r in enumerate(self.roles) if r == role]

    def keys(self, positions: list[int]) -> list[tuple[str, ...]]:
        """The labels of the series levels at *positions*, per series."""
        return [tuple(s[i] for i in positions) for s in self.series]

    def ordered_keys(self, positions: list[int], first: Sequence[str] = ()) -> list[tuple[str, ...]]:
        """The distinct labels at *positions* in the order they are shown; on every level the labels in *first* (a plot's
        ``subplot_order``) go before the others."""
        levels = [self.series_levels[i] for i in positions]
        orders = {level: ordering.listed_first(self.orders[level], first) for level in levels}
        return ordering.ordered_keys(self.keys(positions), levels, orders)

    def taking(self, columns: list[int]) -> RuledTable:
        """This table with the series at *columns* only."""
        return replace(self, series=tuple(self.series[c] for c in columns), values=self.values[:, columns],
                       slots=None if self.slots is None else self.slots[:, columns])

    def with_rows(self, rows: np.ndarray) -> RuledTable:
        """This table with the *rows* that are true (or at these positions) only."""
        return replace(self, rows=self.rows.filter(pl.Series(rows)) if rows.dtype == bool else self.rows[rows],
                       values=self.values[rows], slots=None if self.slots is None else self.slots[rows])


def is_time_chart(cfg: PlotConfig) -> bool:
    """Whether the rules of *cfg* put a level on a time axis (else the plot is a bar chart)."""
    dims = cfg.map_dimensions_for_plots
    return bool(dims) and len(dims) >= 2 and any(c in "ti" for c in dims[1] or "")


def level_letters(cfg: PlotConfig, row_levels: Collection[str], column_levels: Collection[str], plot: str = "",
                  ) -> tuple[str, str] | None:
    """``(dimension letters, rule letters)`` of *cfg*, one per level (rows first); ``None``, with a warning, when the
    configuration names another number of column levels than the table has.  Raises ``ValueError`` for a configuration
    that cannot be read.  *plot* names the plot in the messages."""
    plot = plot or f"'{cfg.plot_name}'"
    dimensions, rules = cfg.map_dimensions_for_plots[:2]
    parts = dimensions.split("_")
    if len(parts) != 2:
        raise ValueError("map_dimensions_for_plots first element should contain one underscore to separate row and "
                         "column index indicators")
    rules = rules.replace("_", "")
    if len(rules) != len(row_levels) + len(column_levels):
        raise ValueError(f"Number of plot_type rules different from the number of index + column levels in the "
                         f"dataframe. Plot {plot}")
    if len(parts[1]) != len(column_levels):
        logger.warning("Plot %s: map_dimensions_for_plots column part has %d levels but the result table has "
                       "%d column levels — skipping", plot, len(parts[1]), len(column_levels))
        return None
    if len(parts[0]) != len(row_levels):
        raise ValueError(f"map_dimensions_for_plots names {len(parts[0])} row levels, the result table has "
                         f"{len(row_levels)}. Plot {plot}")
    return "".join(parts), rules


def apply_dimension_rules(
    table: PlotTable, cfg: PlotConfig, weights: pl.DataFrame | None = None,
    breaks: Collection[tuple[str, str]] = (), template: Mapping | None = None, plot: str = "",
) -> RuledTable | None:
    """*table* after the rules of the plot *cfg*, or ``None`` when the configuration does not fit it (with a
    warning) or no row is left.

    *weights*: the years each period represents (:func:`period_weights`) for 'y' and 'z'; without
    them every period is one year.  *breaks*: the ``(period, step)`` pairs at which a new time block starts, where the
    chunks of ``time_average_duration`` restart.  *template*: the plot settings, whose listed labels come first in the
    order of a level.  *plot* names the plot in the messages (default: the ``plot_name`` of *cfg*).  A sum or mean over cells that are all empty stays empty.  In a bar chart, a sum keeps its slot also
    when it is empty; without a sum, a bar label or series that is empty throughout has none.
    """
    if not cfg.map_dimensions_for_plots or len(cfg.map_dimensions_for_plots) < 2:
        return None
    plot = plot or f"'{cfg.plot_name}'"
    found = level_letters(cfg, table.row_levels, table.column_levels, plot)
    if found is None or table.is_empty:
        return None
    letters, rules = found
    levels = table.labels.levels
    rule = dict(zip(levels, rules, strict=True))
    kinds = {level: ordering.level_kind(level, letter) for level, letter in zip(levels, letters, strict=True)}

    bars = not is_time_chart(cfg)
    if hidden := _hidden_levels(table, rule, bars):
        logger.warning("Plot %s: a %s chart draws nothing for the rule of %s, so its values would be added up: "
                       "not plotted ('m' sums a level)", plot, "bar" if bars else "time",
                       ", ".join(f"'{h}' ('{rule[h]}')" for h in hidden))
        return None
    cells, summed = _summed(table, rule, weights)
    averaged = [level for level in levels if rule[level] == _MEAN_RULE]
    if averaged:
        cells = _collapsed(cells, averaged, _CELLS.mean())
    kept = [level for level in levels if level in cells.labels.levels]
    # The bar labels are the levels with 'b' and the row levels without a role.
    on_series = [level for level in kept if rule[level] in _SERIES_RULES
                 or bars and level in table.column_levels and rule[level] != "b"]
    # A level that the table has among its columns and the plot on its time axis makes rows for label pairs that the
    # table does not have; without one, every row is a row of the table, and an empty one is a step without results.
    # A bar label without any value is not drawn.
    column_on_axis = bars or any(level in table.column_levels and level not in on_series for level in kept)
    chunk_level = next((level for level in table.row_levels if level in kept and rule[level] == "i"), None)
    if chunk_level is not None and cfg.time_average_duration:
        groups = [level for level in table.row_levels if level in kept and level != chunk_level]
        cells = _chunk_averaged(cells, chunk_level, groups, int(cfg.time_average_duration), breaks)
    # The series levels in the order they are named in titles: the table's column levels, then its row levels.
    on_series.sort(key=lambda level: level in table.row_levels)
    on_axis = [level for level in kept if level not in on_series]
    rows, series, values, is_cell = _pivoted(cells, on_axis, on_series,
                                             [level for level in on_axis if level in table.row_levels], table.labels.rows)
    # In a bar chart every sum has a slot, also an empty one; the label pairs that the table does not have get none.
    summed_bars = bars and any(rule[level] in _SUM_RULES for level in levels)
    shown = is_cell if summed_bars else ~np.isnan(values)
    if column_on_axis:
        used = shown.any(axis=1)
        rows, values, shown = rows.filter(pl.Series(used)), values[used], shown[used]
    if not len(rows):
        return None
    # The steps of a time chart are in time order already.
    orders = {level: ordering.ordered_labels(_table_labels(table, level, kinds[level]), kinds[level],
                                             ordering.settings_labels(template, level))
              for level in ([*on_axis, *on_series] if bars else on_series)}
    ruled = RuledTable(rows, tuple(on_series), "".join(rule[level] for level in on_series), orders,
                       {level: kinds[level] for level in orders}, tuple(series), values, tuple(summed),
                       tuple(averaged), shown if bars else None)
    if bars and on_axis:
        place = {label: i for i, label in enumerate(ordering.ordered_keys(rows.rows(), on_axis, orders, scenario_first=False))}
        ruled = ruled.with_rows(np.argsort([place[label] for label in rows.iter_rows()]))
    return ruled.taking(np.flatnonzero(shown.any(axis=0)).tolist())


def _hidden_levels(table: PlotTable, rule: dict[str, str], bars: bool) -> list[str]:
    """The levels of *table* with several labels that the chart with the rules *rule* does not tell apart.  *bars*: lines, and
    stack parts beside bars side by side ('x' says that the values of a level are added up); a time chart: the two bar
    roles, and lines beside stack parts."""
    if bars:
        hidden = "ls" if "g" in rule.values() else "l"
    else:
        hidden = "gel" if "s" in rule.values() else "ge"
    return [level for level in table.labels.levels if rule[level] in hidden and len(table.labels.values_of(level)) > 1]


# ---------------------------------------------------------------------------
#  The collapses
# ---------------------------------------------------------------------------

#: The cells of one group.  With a slice, polars adds them up in one pass with corrected rounding; without, in parts that
#: depend on the threads and on the number of cells, and so does the last digit.
_CELLS = pl.col("value").slice(0)


def _places(labels: pl.DataFrame, levels: Collection[str]) -> tuple[pl.DataFrame, np.ndarray]:
    """The distinct labels of *labels* on those of its levels that are among *levels*, in first-seen order, and the place of
    each row of *labels* among them.  Without a level there is one place."""
    keep = [level for level in labels.columns if level in levels]
    if not keep:
        return pl.DataFrame(height=1), np.zeros(len(labels), dtype=np.int64)
    found = labels.select(keep).unique(maintain_order=True)
    if len(found) == len(labels):
        return found, np.arange(len(labels))
    places = labels.select(keep).join(found.with_row_index("__place"), on=keep, how="left", maintain_order="left")["__place"]
    return found, places.to_numpy().astype(np.int64)


def _collapsed(cells: PlotTable, over: Collection[str], value: pl.Expr, years: np.ndarray | float = 1.0) -> PlotTable:
    """*cells* times *years* (:func:`_years`) with one cell per label tuple of the levels that are not in *over*: *value* (of
    :data:`_CELLS`) over them.  An empty cell adds nothing; infinity times no years is no number, and empties the sum."""
    rows, at_row = _places(cells.rows, [level for level in cells.row_levels if level not in over])
    columns, at_column = _places(cells.columns, [level for level in cells.column_levels if level not in over])
    shape = len(columns), len(rows)
    if shape == cells.values.shape:
        return replace(cells, rows=rows, columns=columns, values=cells.values * years)
    frame = pl.DataFrame({"at": (at_column[:, None] * len(rows) + at_row).ravel(), "value": cells.values.ravel()},
                         nan_to_null=True)
    if isinstance(years, np.ndarray):
        years = pl.Series(np.broadcast_to(years, cells.values.shape).ravel(), nan_to_null=True)
        frame = frame.with_columns(pl.col("value") * years)
    values = frame.group_by("at", maintain_order=True).agg(value)["value"]      # the places in ascending order
    return replace(cells, rows=rows, columns=columns, values=values.fill_null(np.nan).to_numpy().reshape(shape))


def _sum_or_empty() -> pl.Expr:
    return pl.when(pl.col("value").is_not_null().any()).then(_CELLS.sum())


def period_weights(table: PlotTable | None) -> pl.DataFrame | None:
    """The years each period represents (the result ``years_represented__d``) as the 'y' and 'z' rules take them:
    ``period``, ``scenario`` (without a scenario level an empty label) and ``weight``; ``None`` without a table."""
    if table is None or table.is_empty:
        return None
    scenario = pl.col(ordering.SCENARIO_LEVEL) if ordering.SCENARIO_LEVEL in table.column_levels else pl.lit("")
    scenarios = table.columns.with_columns(scenario.alias("scenario")).select("scenario")
    if scenarios.is_duplicated().any():
        raise ValueError(f"the years of the periods need one column per scenario, not {len(scenarios)} columns")
    labels = scenarios.join(
        table.rows.select(pl.col(table.row_levels[-1]).alias("period")), how="cross", maintain_order="left_right")
    return labels.select("period", "scenario", pl.Series("weight", table.values.ravel(), nan_to_null=True)).unique(
        ["period", "scenario"], keep="first", maintain_order=True)


def uses_year_weights(cfg: PlotConfig) -> bool:
    """Whether a rule of *cfg* weights the periods with their years ('y', 'z')."""
    dims = cfg.map_dimensions_for_plots
    return bool(dims) and len(dims) >= 2 and any(c in "yz" for c in dims[1] or "")


def _summed(table: PlotTable, rule: dict[str, str], weights: pl.DataFrame | None) -> tuple[PlotTable, list[str]]:
    """The table after the 'm', 'y' and 'z' rules, and the summed levels a title names: every one but an 'm' row level with
    one member, whose sum changes nothing (a 'y' / 'z' level is weighted, so it is named)."""
    labels = table.labels
    over = [level for level in labels.levels if rule[level] in _SUM_RULES]
    if not over:
        return table, []
    named = [level for level in over if rule[level] in "yz" or level in table.column_levels
             or len(labels.values_of(level)) > 1]
    # 'y' and 'z' weight the periods; on another level (one that is a total already) they are a plain sum.
    weighted = "period" in table.row_levels and rule["period"] in "yz"
    years = _years(table, weights, mean=rule["period"] == "z") if weighted else 1.0
    return _collapsed(table, over, _sum_or_empty(), years), named


def _years(table: PlotTable, weights: pl.DataFrame | None, *, mean: bool) -> np.ndarray:
    """What the cells of the table are multiplied with, per column (or one line for all) and row: the years the period of the
    row represents (one year each without *weights*; NaN for a period that they do not have).  For a *mean* they are divided
    by the years of all periods of the table, each scenario by its own (a sum of zero years divides by one)."""
    periods = table.labels.values_of("period")
    by_scenario = weights is not None and ordering.SCENARIO_LEVEL in table.column_levels
    if weights is None:
        weights = pl.DataFrame({"period": periods, "weight": [1.0] * len(periods)})
    elif not by_scenario:
        weights = weights.filter(pl.col("scenario") == weights["scenario"].first()).drop("scenario")
    weights = weights.filter(pl.col("period").is_in(periods))
    if mean:
        years = pl.col("weight").sum().replace(0.0, 1.0)
        weights = weights.with_columns(pl.col("weight") / (years.over("scenario") if by_scenario else years))
    on = ["period", *(["scenario"] if by_scenario else [])]
    cells = table.rows.select("period")
    if by_scenario:
        cells = table.columns.select("scenario").join(cells, how="cross", maintain_order="left_right")
    of_cell = cells.join(weights, on=on, how="left", maintain_order="left")["weight"].fill_null(np.nan).to_numpy()
    return of_cell.reshape(-1, len(table.rows))


def _chunk_averaged(cells: PlotTable, level: str, groups: list[str], size: int, breaks: Collection[tuple[str, str]],
                    ) -> PlotTable:
    """*cells* with the steps of *level* averaged over chunks of *size* rows, each chunk named by its first step.

    The chunks restart for every label tuple of the row levels *groups* and at every time break, so the last chunk of a
    block may be shorter."""
    period_of = next((g for g in groups if g.lower() in _PERIOD_NAMES), None)
    shown = _shown_periods(cells.columns)
    steps = cells.rows.get_column(level)
    first = np.empty(len(steps), dtype=np.int64)            # per row, the first row of its chunk
    found, group = _places(cells.rows, groups)
    for i in range(len(found)):
        rows = np.flatnonzero(group == i)
        starts = break_positions(breaks, steps.gather(rows).to_list() if level.lower() in _TIME_NAMES else None,
                                 cells.rows.get_column(period_of).gather(rows).to_list() if period_of else None, shown)
        at = np.arange(len(rows))
        block = np.zeros(len(rows), dtype=np.int64)
        block[starts] = starts
        first[rows] = rows[at - (at - np.maximum.accumulate(block)) % size]
    return _collapsed(replace(cells, rows=cells.rows.with_columns(steps.gather(first))), [], _CELLS.mean())


def _shown_periods(columns: pl.DataFrame) -> list[str] | None:
    """The periods of a period level of the column labels *columns*, ``None`` without one."""
    name = next((level for level in columns.columns if level.lower() in _PERIOD_NAMES), None)
    return None if name is None else columns.get_column(name).unique(maintain_order=True).to_list()


# ---------------------------------------------------------------------------
#  Rows and series
# ---------------------------------------------------------------------------

def _table_order(rows: pl.DataFrame, levels: list[str]) -> list[tuple[str, ...]]:
    """The distinct labels of *levels* in the table rows *rows*, in one order that keeps the order they have for every
    label tuple of the other levels (the steps of every roll, period or group; :func:`ordering.merged_rows`)."""
    others = [level for level in rows.columns if level not in levels]
    labels = rows.select(levels).unique(maintain_order=True)
    if not others:
        return labels.rows()
    # The orders as lists of places in *labels*, each once: thousands of rolls or periods mostly have the same few.
    orders = (rows.lazy().join(labels.lazy().with_row_index("__place"), on=levels, how="left", maintain_order="left")
              .group_by(others, maintain_order=True).agg(pl.col("__place").unique(maintain_order=True))
              .select(pl.col("__place").unique(maintain_order=True)).collect()["__place"].to_list())
    labels = labels.rows()
    merged, contradicted = ordering.merged_rows([labels[place] for place in order] for order in orders)
    if contradicted:
        logger.info("The rows of a result have %s in different orders (%s ...): shown in the order first seen",
                    " | ".join(levels), ", ".join(" | ".join(label) for label in contradicted[:3]))
    return merged


def _table_labels(table: PlotTable, level: str, kind: str) -> list[str]:
    """The distinct labels of *level* in table order."""
    if kind == ordering.TIME and level in table.row_levels:
        return [label for label, in _table_order(table.labels.rows, [level])]
    return table.labels.values_of(level)


def _pivoted(cells: PlotTable, on_axis: list[str], on_series: list[str], row_levels: list[str], table_rows: pl.DataFrame,
             ) -> tuple[pl.DataFrame, list[tuple[str, ...]], np.ndarray, np.ndarray]:
    """``(rows, series, values, is a cell)`` of *cells*: the rows in the order the levels *row_levels* have in the table's
    rows *table_rows*, the series as they come.  Without a level on one side there is one row, or one series, without a
    label."""
    (rows_on_axis, row_i), (columns_on_axis, column_i) = _places(cells.rows, on_axis), _places(cells.columns, on_axis)
    (rows_on_series, row_j), (columns_on_series, column_j) = _places(cells.rows, on_series), _places(cells.columns, on_series)
    # A row of the plot is a label of the table's rows with one of its columns, and so is a series: here, by the table's
    # rows first, there by its columns.
    rows = pl.DataFrame({"sum": [""]}) if not on_axis else rows_on_axis.join(
        columns_on_axis, how="cross", maintain_order="left_right").select(on_axis)
    series = [()] if not on_series else columns_on_series.join(
        rows_on_series, how="cross", maintain_order="left_right").select(on_series).rows()
    shape = len(rows), len(series)
    if len(columns_on_axis) == len(rows_on_series) == 1 and shape == cells.values.T.shape:
        # The table's rows on the axis and its columns as the series, as in most time charts: the matrix as it is.
        values, is_cell = cells.values.T, np.ones(shape, dtype=bool)
    else:
        i = row_i * len(columns_on_axis) + column_i[:, None]
        j = column_j[:, None] * len(rows_on_series) + row_j
        values, is_cell = np.full(shape, np.nan), np.zeros(shape, dtype=bool)
        values[i, j], is_cell[i, j] = cells.values, True
    if row_levels and len(row_levels) < len(table_rows.columns):
        places = pl.DataFrame(_table_order(table_rows, row_levels), schema=dict.fromkeys(row_levels, pl.String),
                              orient="row").with_row_index("__place")
        order = rows.join(places, on=row_levels, how="left", maintain_order="left")["__place"].to_numpy().argsort(kind="stable")
        rows, values, is_cell = rows[order], values[order], is_cell[order]
    return rows, series, values, is_cell


def with_timeline_gaps(ruled: RuledTable, breaks: Collection[tuple[str, str]], gap_rows: int,
                       period: str | None = None) -> RuledTable:
    """*ruled* with *gap_rows* empty rows before every time break (each named as the row before it), so that a line does
    not join two time blocks.  *period*: the period of the file the table was cut to."""
    names = {level.lower(): level for level in ruled.rows.columns}
    time_level = next((names[n] for n in _TIME_NAMES if n in names), None)
    period_level = next((names[n] for n in _PERIOD_NAMES if n in names), None)
    shown = [period] if period is not None else next(
        (distinct(key[i] for key in ruled.series) for i, level in enumerate(ruled.series_levels)
         if level.lower() in _PERIOD_NAMES), None)
    at = break_positions(breaks, ruled.rows.get_column(time_level).to_list() if time_level else None,
                         ruled.rows.get_column(period_level).to_list() if period_level else None, shown)
    if not len(at):
        return ruled
    take, is_gap = gap_rows_before(at, gap_rows, len(ruled.rows))
    values = ruled.values[take]
    values[is_gap] = np.nan
    return replace(ruled, rows=ruled.rows[take], values=values)


def file_period(ruled: RuledTable, positions: list[int], member: tuple[str, ...]) -> str | None:
    """The period of the file *member* (its labels over the series levels at *positions*), ``None`` when the files are
    not split by period."""
    return next((label for i, label in zip(positions, member, strict=True)
                 if ruled.series_levels[i].lower() in _PERIOD_NAMES), None)
