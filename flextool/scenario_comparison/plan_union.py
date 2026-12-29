"""Comparison-mode helpers built on the merged ``default_plots.yaml``.

Each leaf config in ``default_plots.yaml`` carries optional comparison-mode
add-ons:

* ``scenario_rule`` — single character that says how the ``scenario`` dim is
  folded into the comparison view (``g``=grouped/coloured bars, ``l``=lines,
  ``u``=subplots, ``f``=files, ``s``=stacked, ``e``=expand-axis).
* ``comparison_overrides`` — optional dict of plot-setting overrides applied
  on top of the single config in comparison mode.  When it includes
  ``map_dimensions_for_plots``, that explicit value wins over the value
  auto-derived from ``single + scenario_rule``.

Two helpers live here:

* :func:`derive_comparison_config` — builds a comparison-mode ``PlotConfig``
  from a single-mode one by inserting ``s`` + ``scenario_rule`` into the
  column part of ``index_types``/``rules`` and merging in
  ``comparison_overrides``.
* :func:`union_raw_data` — reads each compared scenario's result parquet
  and puts them side by side with ``scenario`` as the outermost column
  level, so the derived config can be applied as to a single result.
"""
from __future__ import annotations

import dataclasses
import logging
from collections import Counter, deque
from collections.abc import Collection, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, NamedTuple

import polars as pl

from flextool.plot_outputs.long_table import PlotTable, plot_table, read_wide_table
from flextool.plot_outputs.ordering import SCENARIO_LEVEL, TIME_LEVELS, merged_rows
from flextool.result_table import ResultTable


logger = logging.getLogger(__name__)


def _cfg_get(cfg: Any, name: str) -> Any:
    """Read *name* from a config that may be a PlotConfig dataclass or dict."""
    if hasattr(cfg, name):
        return getattr(cfg, name)
    if isinstance(cfg, dict):
        return cfg.get(name)
    return None


def has_comparison_view(cfg: Any) -> bool:
    """Return ``True`` if *cfg* is renderable in comparison mode.

    A config has a comparison view when it sets ``scenario_rule`` (the
    ``scenario`` dim is auto-folded into the rules) **or** when its
    ``comparison_overrides`` supply ``map_dimensions_for_plots`` (the
    comparison layout is given explicitly, so ``scenario_rule`` is
    irrelevant).  Mirrors the gate in :func:`derive_comparison_config`.
    """
    if _cfg_get(cfg, "scenario_rule") is not None:
        return True
    overrides = _cfg_get(cfg, "comparison_overrides")
    if isinstance(overrides, dict):
        md = overrides.get("map_dimensions_for_plots")
        if isinstance(md, (list, tuple)) and len(md) >= 2:
            return True
    return False


def derive_comparison_config(single_cfg: Any) -> Any:
    """Build a comparison-mode PlotConfig from a single-mode one.

    The unioned **raw** comparison frame has shape::

        row = (single's row dims)
        col = ('scenario', *single's col dims)

    so we prepend ``s`` to ``index_types``'s column part and prepend
    ``scenario_rule`` to the rules string's column part.  The single-mode
    rules string is otherwise unchanged, which means
    ``dimension_rules.apply_dimension_rules`` will reshape the data exactly as it does in
    single mode, with one extra column dim representing scenario.

    ``comparison_overrides`` (also on the single config) provides per-mode
    overrides for layout knobs.  Overrides win — including
    ``map_dimensions_for_plots`` if explicitly given (used by the rare
    configs whose comparison view wants a different visual treatment than
    "single + scenario_rule prepended").

    ``scenario_rule`` is normally required to mark a config as
    comparison-renderable.  It may be omitted, however, when
    ``comparison_overrides`` supplies ``map_dimensions_for_plots`` — that
    fully specifies the comparison layout (including the scenario dim), so
    no auto-derivation is needed and ``scenario_rule`` is irrelevant.

    Raises ``ValueError`` when neither ``scenario_rule`` nor an override
    ``map_dimensions_for_plots`` is set, or when ``map_dimensions_for_plots``
    is malformed.
    """
    # Read overrides first: a comparison config may give
    # ``map_dimensions_for_plots`` directly here, which fully defines the
    # comparison layout and makes ``scenario_rule`` unnecessary.
    overrides = getattr(single_cfg, "comparison_overrides", None)
    if overrides is None and isinstance(single_cfg, dict):
        overrides = single_cfg.get("comparison_overrides")
    overrides = dict(overrides or {})
    override_md = overrides.get("map_dimensions_for_plots")
    has_override_md = isinstance(override_md, (list, tuple)) and len(override_md) >= 2

    scenario_rule = getattr(single_cfg, "scenario_rule", None)
    if scenario_rule is None and isinstance(single_cfg, dict):
        scenario_rule = single_cfg.get("scenario_rule")
    if scenario_rule is None and not has_override_md:
        raise ValueError(
            "derive_comparison_config: the single config has no "
            "scenario_rule — define one (e.g. 'g' for grouped bars, "
            "'l' for lines, 'u' for subplots), or supply "
            "map_dimensions_for_plots in comparison_overrides, to enable "
            "comparison view."
        )

    if scenario_rule is None:
        # ``comparison_overrides`` fully specifies the comparison layout via
        # ``map_dimensions_for_plots``; skip auto-derivation and apply the
        # override as-is below.
        new_md = None
    else:
        if hasattr(single_cfg, "map_dimensions_for_plots"):
            md = single_cfg.map_dimensions_for_plots
        else:
            md = single_cfg.get("map_dimensions_for_plots")
        if not isinstance(md, (list, tuple)) or len(md) < 2:
            raise ValueError(
                f"derive_comparison_config: map_dimensions_for_plots must be a "
                f"2-element [index_types, rules] list, got {md!r}"
            )
        idx, rules = md[0], md[1]
        if not isinstance(idx, str) or "_" not in idx:
            raise ValueError(
                f"derive_comparison_config: index_types must contain '_' "
                f"separating row and column parts, got {idx!r}"
            )
        if not isinstance(rules, str) or "_" not in rules:
            raise ValueError(
                f"derive_comparison_config: rules must contain '_' separating "
                f"row and column parts, got {rules!r}"
            )
        row_idx, col_idx = idx.split("_", 1)
        row_rules, col_rules = rules.split("_", 1)

        # If the single rules already name 'scenario' in the col part (e.g.
        # ``[p_s, s_b]`` for a costs-by-scenario chart that's the same shape
        # in both modes), don't auto-prepend another ``s`` — the existing rule
        # for scenario stands.  ``scenario_rule`` is required to mark the
        # config as comparison-renderable, but its value is unused on this
        # branch (and may be overridden via ``comparison_overrides``).
        if "s" in col_idx:
            new_idx, new_rules = idx, rules
        else:
            new_idx = f"{row_idx}_s{col_idx}"
            new_rules = f"{row_rules}_{scenario_rule}{col_rules}"
        new_md = [new_idx, new_rules]

    if hasattr(single_cfg, "__dataclass_fields__"):
        valid_fields = set(single_cfg.__dataclass_fields__.keys())
        replace_kwargs = {k: v for k, v in overrides.items() if k in valid_fields}
        # Two-step replace: derive first, then apply overrides — so a config
        # whose comparison rules differ beyond just adding scenario can carry
        # ``map_dimensions_for_plots`` in ``comparison_overrides`` and have it
        # take precedence over the derived value.
        derived = (
            single_cfg if new_md is None
            else dataclasses.replace(single_cfg, map_dimensions_for_plots=new_md)
        )
        return dataclasses.replace(derived, **replace_kwargs)

    if isinstance(single_cfg, dict):
        new_cfg = dict(single_cfg)
        if new_md is not None:
            new_cfg["map_dimensions_for_plots"] = new_md
        new_cfg.update(overrides)  # overrides win, including map_dimensions_for_plots
        return new_cfg

    raise TypeError(
        f"derive_comparison_config: unsupported config type {type(single_cfg)!r}"
    )


def union_raw_data(
    member_dirs: Mapping[str, Path],
    result_key: str,
    merges: RowMerges | None = None,
    shown: Collection[str] | None = None,
    required: bool = False,
) -> PlotTable | None:
    """The result *result_key* of the compared scenarios side by side, the scenario as the outermost column level.

    *member_dirs*: the result folder of each scenario.  The name of the folder is the scenario's label (``scenario_key``), not
    the scenario name in its files, so two folders with results of one scenario stay apart.  A scenario without the table
    is left out; ``None`` when none has it.  A scenario whose table cannot stand beside the others' (:func:`common_levels`) or
    cannot be read is left out too, and named in ``left_out`` of the table, which the plots show under their title.

    The rows are those of all scenarios in one order that keeps the order of every scenario (:class:`RowMerges`), and every
    scenario has a cell at every row: an empty one where it does not have the row.  *shown*: only the columns of these
    scenarios, on the rows of all.  *merges*: the row orders merged for other tables of the comparison, to reuse.
    *required*: a table that cannot be read or stand beside the others is an error.
    """
    read: dict[str, ResultTable] = {}
    unreadable = []
    for scenario, folder in member_dirs.items():
        path = Path(folder) / f"{result_key}.parquet"
        if not path.is_file():
            continue
        try:
            read[scenario] = read_wide_table(path)
        except Exception as exc:  # noqa: BLE001
            if required:
                raise
            logger.warning("union_raw_data: failed to read %s: %s", path, exc)
            unreadable.append(scenario)
    if not read:
        return None
    compared = side_by_side(read, result_key, merges, shown)
    if compared.left_out:
        message = f"{result_key}: {LEFT_OUT.format(', '.join(compared.left_out))}"
        if required:
            raise ValueError(message)
        logger.warning(message)
    if shown is not None and not set(shown) & set(compared.own_rows):
        return None
    return replace(plot_table(compared.table), left_out=tuple(
        (why, tuple(names)) for why, names in (("other dimensions", compared.left_out), ("cannot be read", unreadable)) if names))


class Compared(NamedTuple):
    """The tables of one result of several scenarios side by side (:func:`side_by_side`)."""

    table: ResultTable
    #: The rows that each scenario has itself, in its own order.
    own_rows: dict[str, pl.DataFrame]
    #: The scenarios whose table cannot stand beside the others' (:func:`common_levels`).
    left_out: list[str]


def side_by_side(tables: Mapping[str, ResultTable], name: str, merges: RowMerges | None = None,
                 shown: Collection[str] | None = None) -> Compared:
    """The *tables* of the result *name*, by scenario, as one table with the scenario as the first column level; it replaces a level
    ``scenario`` that a table has.

    The rows are those of all scenarios in one order that keeps the order of every scenario (:class:`RowMerges`), and every
    scenario has a cell at every row: an empty one where it does not have the row.  *shown*: only the columns of these
    scenarios, on the rows of all.  *merges*: the row orders merged for other tables of the comparison, to reuse."""
    tagged = {}
    for scenario, table in tables.items():
        levels = [level for level in table.columns.columns if level != SCENARIO_LEVEL]
        tagged[scenario] = replace(table, columns=table.columns.with_columns(pl.lit(scenario).alias(SCENARIO_LEVEL)).select(
            SCENARIO_LEVEL, *levels))
    (row_levels, column_levels), left_out = common_levels(
        {scenario: (table.rows.columns, table.columns.columns) for scenario, table in tagged.items()})
    # A scenario of another FlexTool version may name a level differently, or have the levels in another order.
    pieces: dict[str, ResultTable] = {}
    for scenario, table in tagged.items():
        if scenario not in left_out:
            rows, columns = (labels.rename(matched_levels(labels.columns, levels)).select(levels) for labels, levels in
                             ((table.rows, row_levels), (table.columns, column_levels)))
            pieces[scenario] = ResultTable(rows, columns, table.values, name)

    own_rows = {scenario: piece.rows for scenario, piece in pieces.items()}
    labels = list(own_rows.values())
    rows = labels[0]
    if not all(other.equals(rows) for other in labels[1:]):
        rows = (RowMerges() if merges is None else merges).merged(labels, name)
    first, *others = [piece.on_rows(rows, missing="empty") for scenario, piece in pieces.items()
                      if shown is None or scenario in shown] or [pieces[next(iter(pieces))].at_columns([])]
    return Compared(first.beside(*others), own_rows, left_out)


#: What is said of the scenarios (``{}``) whose table cannot stand beside the others'.
LEFT_OUT = "left out {}, whose table has another number of dimensions than that of the other scenarios"


def common_levels(levels: Mapping[str, tuple[Sequence, Sequence]]) -> tuple[tuple[tuple, tuple], list[str]]:
    """The levels ``(row levels, column levels)`` under which the scenarios' tables of one result stand side by side, and the
    scenarios that cannot, given the *levels* of each: those with another number of levels than most scenarios have.  The
    names and their order are the most frequent among the others.  Only a tie depends on the order of the scenarios: then
    the first counts."""
    levels = {scenario: (tuple(rows), tuple(columns)) for scenario, (rows, columns) in levels.items()}

    def size(of: tuple[tuple, tuple]) -> tuple[int, int]:
        return len(of[0]), len(of[1])

    usual = Counter(map(size, levels.values())).most_common(1)[0][0]
    left_out = [scenario for scenario, of in levels.items() if size(of) != usual]
    return Counter(of for of in levels.values() if size(of) == usual).most_common(1)[0][0], left_out


def matched_levels(own: Sequence, common: Sequence) -> dict:
    """For each of the levels *own* the one of the levels *common* (as many) that it is: the level of the same name, and of the
    remaining ones that in the same place among them."""
    left = iter([level for level in common if level not in own])
    return {level: level if level in common else next(left) for level in own}


class _Merge(NamedTuple):
    """The merged row order of the scenarios' row labels *pieces*: the *rows*, and those whose time-like labels the scenarios
    order differently."""

    pieces: list[pl.DataFrame]
    rows: pl.DataFrame
    contradicted: list[tuple]


class RowMerges:
    """The row orders merged last in one comparison, at most *keep*.  Its tables mostly have the same few (its steps, its
    periods), and the merge of long timelines takes much longer than telling that they are the same.  A merge holds the
    labels of all its rows, so the owner is the comparison run or the result viewer, not the module."""

    def __init__(self, keep: int = 8) -> None:
        self._last: deque[_Merge] = deque(maxlen=keep)
        self._logged: set[str] = set()

    def __len__(self) -> int:
        return len(self._last)

    def clear(self) -> None:
        self._last.clear()
        self._logged.clear()

    def merged(self, pieces: list[pl.DataFrame], name: str) -> pl.DataFrame:
        """The rows of the scenarios' tables of the result *name* (the row labels *pieces*, as text) in one order that keeps
        the order of every scenario: a common step stands at the same place for all, and a step that only some scenarios have
        at its place in the timeline (:func:`~flextool.plot_outputs.ordering.merged_rows`).  Rows that the scenarios order
        differently are in the order first seen, with a log line (one per result)."""
        merge = next((m for m in self._last if len(m.pieces) == len(pieces) and all(map(_same, m.pieces, pieces))), None)
        if merge is None:
            levels = pieces[0].columns
            rows, contradicted = merged_rows([piece.rows() for piece in pieces])
            # A row of n labels says where the orders part: at the level n.  Only time-like levels have an order to contradict.
            merge = _Merge(pieces, pl.DataFrame(rows, schema=dict.fromkeys(levels, pl.String), orient="row"),
                           [row for row in contradicted if levels[len(row) - 1].lower() in TIME_LEVELS])
            self._last.append(merge)
        if merge.contradicted and name not in self._logged:
            self._logged.add(name)
            logger.warning("%s: the compared scenarios have some rows in different orders (%s ...): they are shown in the "
                           "order first seen", name, ", ".join(" | ".join(row) for row in merge.contradicted[:3]))
        return merge.rows


def _same(a: pl.DataFrame, b: pl.DataFrame) -> bool:
    return a.columns == b.columns and a.equals(b)
