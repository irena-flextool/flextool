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
* :func:`union_raw_data` — reads each viewer scenario's raw result parquet
  and unions them with ``scenario`` as the outermost column-MultiIndex
  level, so the derived config can be applied via the standard
  ``compute_live_plan`` pipeline.
"""
from __future__ import annotations

import dataclasses
import logging
from collections import deque
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pandas as pd

from flextool import project_paths
from flextool.lean_parquet import read_lean_parquet
from flextool.plot_outputs.ordering import TIME_LEVELS, merged_rows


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
        # ``[d_s, s_b]`` for a costs-by-scenario chart that's the same shape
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
    project_path: Path,
    scenarios: list[str],
    result_key: str,
    merges: RowMerges | None = None,
) -> pd.DataFrame | None:
    """Read each scenario's raw result parquet and union them.

    Each per-scenario raw parquet at ``output_parquet/<scenario>/<rk>.parquet``
    already carries a ``scenario`` column-MultiIndex level (added at write
    time); we drop that local level and re-concat across scenarios with the
    **viewer-supplied** scenario name as the new outermost ``scenario``
    level.  This handles the case where a scenario folder name differs from
    the embedded scenario name (e.g. sensitivity replicas where the folder
    is ``scenario_test_6h_2`` but the embedded name is ``scenario_test_6h``).

    *merges*: the row orders merged for other tables of the comparison, to reuse.

    Returns ``None`` when no raw parquet exists for any of *scenarios*.
    Missing files for a subset are silently skipped — the union proceeds
    with whatever is present.
    """
    pieces: list[pd.DataFrame] = []
    found: list[str] = []
    for s in scenarios:
        path = project_paths.parquet_dir(project_path) / s / f"{result_key}.parquet"
        if not path.is_file():
            continue
        try:
            df = read_lean_parquet(path)
        except Exception as exc:  # noqa: BLE001
            logger.warning("union_raw_data: failed to read %s: %s", path, exc)
            continue
        # Strip the embedded scenario level so the keys=... we set below is
        # the only authoritative scenario label.  Two cases:
        #  * MultiIndex columns with a 'scenario' level → droplevel.
        #  * Single-level Index named 'scenario' (e.g. costs_discounted_p_,
        #    a category × scenario table) → squeeze to a Series so concat
        #    below adds 'scenario' as the only column level (otherwise the
        #    inner unnamed level lingers and breaks rules like ``s_b``).
        if isinstance(df.columns, pd.MultiIndex) and "scenario" in df.columns.names:
            df = df.droplevel("scenario", axis=1)
        elif (not isinstance(df.columns, pd.MultiIndex)
              and df.columns.name == "scenario"
              and len(df.columns) == 1):
            df = df.iloc[:, 0]  # Series with the row index preserved
        pieces.append(df)
        found.append(s)
    if not pieces:
        return None
    return in_merged_order(pd.concat(pieces, axis=1, keys=found, names=["scenario"]), pieces, result_key, merges)


def in_merged_order(union: pd.DataFrame, pieces: "list[pd.DataFrame | pd.Series]", name: str,
                    merges: RowMerges | None = None) -> pd.DataFrame:
    """*union* (the scenarios' tables *pieces* of the result *name* side by side) with its rows in one order that keeps the
    order of every scenario: a common step stands at the same place for all, and a step that only some scenarios have at its
    place in the timeline (:func:`~flextool.plot_outputs.ordering.merged_rows`).  Rows that the scenarios order differently
    are in the order first seen, with a log line.  *merges*: the merges of the comparison, which its tables share."""
    if all(piece.index.equals(union.index) for piece in pieces):
        return union
    merge = (RowMerges() if merges is None else merges).of(union.index, [piece.index for piece in pieces])
    if merge.contradicted:
        logger.warning("%s: the compared scenarios have some rows in different orders (%s ...): they are shown in the "
                       "order first seen", name, ", ".join(" | ".join(map(str, row)) for row in merge.contradicted[:3]))
    out = union.iloc[merge.take]
    out.index = merge.index
    return out


class _Merge(NamedTuple):
    """The merged row order of the scenarios' *pieces* and of their *union*: the *index*, the row of the union at each
    place, and the rows whose time-like labels the scenarios order differently."""

    union: pd.Index
    pieces: list[pd.Index]
    index: pd.Index
    take: np.ndarray
    contradicted: list[tuple]


class RowMerges:
    """The row orders merged last in one comparison, at most *keep*.  Its tables mostly have the same few (its steps, its
    periods), and the merge of long timelines takes much longer than telling that they are the same.  A merge holds the
    labels of all its rows, so the owner is the comparison run or the result viewer, not the module."""

    def __init__(self, keep: int = 8) -> None:
        self._last: deque[_Merge] = deque(maxlen=keep)

    def __len__(self) -> int:
        return len(self._last)

    def clear(self) -> None:
        self._last.clear()

    def of(self, union: pd.Index, pieces: list[pd.Index]) -> _Merge:
        """The merge of the rows *pieces* of the scenarios, whose side-by-side table has the rows *union*."""
        for merge in self._last:
            if len(merge.pieces) == len(pieces) and _same(merge.union, union) and all(map(_same, merge.pieces, pieces)):
                return merge
        multi = isinstance(union, pd.MultiIndex)
        rows, contradicted = merged_rows([list(p) if multi else [(label,) for label in p] for p in pieces])
        index = (pd.MultiIndex.from_tuples(rows, names=union.names) if multi
                 else pd.Index([label for label, in rows], name=union.name))
        # A row of n labels says where the orders part: at the level n.  Only time-like levels have an order to contradict.
        merge = _Merge(union, pieces, index, union.get_indexer(index),
                       [row for row in contradicted if str(union.names[len(row) - 1]).lower() in TIME_LEVELS])
        self._last.append(merge)
        return merge


def _same(a: pd.Index, b: pd.Index) -> bool:
    return len(a) == len(b) and a.names == b.names and a.equals(b)
