"""The solves of a 2-D period map: :class:`_SolveCopies` (a mixin of
:class:`~flextool.engine.input._solve_config.SolveConfig`) splits a database solve whose period parameters are 2-D
maps into one solve per row, and :func:`register_solve_copies` registers those solves with the database reader."""
from __future__ import annotations

import copy
from typing import Any

from flextool.engine.input._derived_solves import NO_ENTRY, SPLIT_PERIOD_PARAMS
from flextool.engine.input._input_steps import DerivedSolve
from flextool.period_order import PERIOD_ARRAYS, first_swap, row_order
from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.input_data import ArrayValue, MapValue


class _SolveCopies:
    """:class:`~flextool.engine.input._solve_config.SolveConfig` methods of the 2-D period map split."""

    def _split_2d_period_maps(self) -> None:
        """Make the solves that the 2-D period maps read by :meth:`periods_to_tuples` stand for.

        A database solve ``s`` whose ``invest_periods`` / ``realized_periods`` / ``realized_invest_periods`` /
        ``plans_to_lower_solve_periods`` is a 2-D map ``{outer: [period, ...]}`` runs as one solve ``s_<outer>`` per
        outer key (the docs: "the model will generate these solves, with the periods given").  Each is
        :meth:`derive_solve` of ``s`` (every per-solve parameter of ``s``) with:

        * each 2-D parameter: the solve's inner list, as ``(outer, period)`` tuples (no entry when the map has no
          such outer key);
        * the solve's periods: the inner lists of all its 2-D parameters, in the order of time (``flextool.period_order.row_order``);
        * ``timesets_used_by_solves``: the database solve's entries of those periods;
        * each 1-D period list of ``s``: its periods that the solve has (no entry when none);
        * ``years_represented``: the whole map (``_run_model`` keeps a solve's own periods), or the solve's own periods in
          its order where the map has another;
        * ``stochastic_branches``: the rows of the periods it realizes (:meth:`_split_fan_rows`), as the solve written
          by hand has them.  A row that no split solve keeps raises :class:`FlexToolConfigError`: it would be
          silently ignored;
        * ``map2d_duplicate_of`` / ``map2d_period_parents`` record the split, and the solves replace ``s`` in
          ``model_solve``, in its place.

        Only the solves the model runs are split (:meth:`solves_in_run`; a 2-D map on another solve adds no
        solves).  Raises :class:`FlexToolConfigError` when the split solve is not in ``model.solves`` (only a
        contained one) and when a split solve's name is already a ``solve`` of the database
        (:meth:`_check_split_realized_periods` checks the realized periods afterwards).
        """
        in_run = set(self.solves_in_run())
        top_level = {s for solves in self.model_solve.values() for s in solves}
        database_solves = set(getattr(self, "database_solves", []))
        for parent, by_par in self._split_records.items():
            if parent not in in_run:
                continue
            maps = ", ".join(sorted(by_par))
            if self.model_solve and parent not in top_level:
                raise FlexToolConfigError(
                    f"solve '{parent}': {maps} is a 2-D map, which splits a solve of model.solves into one solve "
                    f"per row, but '{parent}' is only contained in another solve (contains_solves). Give the "
                    "contained solve 1-D period lists, or split the solve that contains it."
                )
            outers = list(dict.fromkeys(o for entries in by_par.values() for o in entries))
            taken = sorted(parent + "_" + o for o in outers if parent + "_" + o in database_solves)
            if taken:
                raise FlexToolConfigError(
                    f"solve '{parent}': its 2-D map ({maps}) makes the solve(s) {taken}, but the database has a "
                    "solve of that name already. Rename that solve, or change the first column of the 2-D map."
                )
            new_names: list[str] = []
            parent_timesets = list(self.timesets_used_by_solves.get(parent, []))
            # The forecast fans (``stochastic_branches`` rows) of the database solve, the rows some split solve
            # keeps, and the periods of the split solves (for the message on the rows none keeps).
            fan_rows = list(self.stochastic_branches.get(parent) or [])
            kept_rows: set[int] = set()
            has_period: set[str] = set()
            timeline_order = list(dict.fromkeys(str(entry[0]) for entry in parent_timesets))
            for outer in outers:
                new = parent + "_" + outer
                row = {par: entries.get(outer, []) for par, entries in by_par.items()}
                arrays = {par: [p for _key, p in getattr(self, par).get(parent, [])] for par in PERIOD_ARRAYS if par not in by_par}
                years = self.solve_period_years_represented.get(parent)
                periods = row_order(f"solve '{parent}' (2-D map row '{outer}')", timeline_order, row, arrays,
                                    next(iter(self.periods_available.values()), []), [str(y[0]) for y in years or ()])
                own = set(periods)
                overrides: dict[str, Any] = {}
                for par, field_name in SPLIT_PERIOD_PARAMS.items():
                    if par in by_par:
                        inner = by_par[par].get(outer, [])
                        overrides[field_name] = [(outer, p) for p in inner] if inner else NO_ENTRY
                    elif parent in getattr(self, field_name):
                        kept = [t for t in getattr(self, field_name)[parent] if t[1] in own]
                        overrides[field_name] = kept if kept else NO_ENTRY
                timesets: list = []
                for p in periods:
                    for entry in parent_timesets:
                        if entry[0] == p and entry not in timesets:
                            timesets.append(entry)
                overrides["timesets_used_by_solves"] = timesets
                if years and first_swap(periods, [str(y[0]) for y in years]):
                    overrides["solve_period_years_represented"] = sorted(
                        (y for y in years if str(y[0]) in own), key=lambda y: periods.index(str(y[0])))
                if fan_rows:
                    kept = self._split_fan_rows(fan_rows, overrides, periods, timeline_order,
                                                stand_for_plans="plans_to_lower_solve_periods" in by_par)
                    overrides["stochastic_branches"] = [copy.deepcopy(fan_rows[i]) for i in kept]
                    kept_rows.update(kept)
                    has_period.update(periods)
                self.derive_solve(parent, new, overrides=overrides)
                self.map2d_duplicate_of[new] = (parent, str(outer))
                for par in by_par:
                    self.map2d_period_parents[par].add(parent)
                new_names.append(new)
            if fan_rows and len(kept_rows) < len(fan_rows):
                raise FlexToolConfigError(self._unused_fan_rows_message(
                    parent, [fan_rows[i] for i in range(len(fan_rows)) if i not in kept_rows], has_period,
                    new_names))
            # The split solves replace their solve in its place in model.solves (the later solves run after them).
            for model, solves in list(self.model_solve.items()):
                if parent in solves:
                    at = solves.index(parent)
                    self.model_solve[model] = solves[:at] + new_names + solves[at + 1:]

    @staticmethod
    def _split_fan_rows(fan_rows: list, overrides: dict[str, Any], periods: list[str], timeline_order: list[str],
                        *, stand_for_plans: bool) -> list[int]:
        """The indexes of the ``stochastic_branches`` rows ``(period, branch, analysis_time, realized, weight)`` of
        a database solve that one of its split solves keeps, as the solve written by hand has them (one fan per
        solve; a second fan in its horizon stops the run, item 229).  The split solve's periods are *periods*; its
        period lists are in *overrides* (``(row, period)`` tuples, or ``NO_ENTRY``).

        The split solve stands for the periods it realizes: ``realized_periods`` and ``realized_invest_periods``,
        and ``plans_to_lower_solve_periods`` only when that is a 2-D map (*stand_for_plans*; a 1-D list is kept over
        all periods of every split solve, so it would add the look-ahead periods).  With none of them, all of its
        periods.  It keeps

        1. the rows of the periods it stands for, when there are any;
        2. else the rows of its first period (in the database solve's ``period_timeset`` order) that has rows: a fan
           in its look-ahead, as in a solve written by hand whose first period is deterministic;
        3. else every row: then none of them reveals in the solve, and the run stops with the message that says so
           (``_stochastic.py``, with the advice for a 2-D map row).
        """
        fields = ["realized_periods", "realized_invest_periods"] + (["plans_to_lower_solve_periods"] if stand_for_plans
                                                                     else [])
        stand_for = {str(t[1]) for name in fields
                     for t in (overrides.get(name) if overrides.get(name) not in (None, NO_ENTRY) else [])}
        own = {str(p) for p in periods}
        stand_for = stand_for or own
        by_period: dict[str, list[int]] = {}
        for i, row in enumerate(fan_rows):
            by_period.setdefault(str(row[0]), []).append(i)
        kept = [i for p in sorted(stand_for & set(by_period)) for i in by_period[p]]
        if kept:
            return sorted(kept)
        order = [p for p in timeline_order if p in own] + [str(p) for p in periods if str(p) not in timeline_order]
        for p in order:
            if p in by_period:
                return by_period[p]
        return list(range(len(fan_rows)))

    @staticmethod
    def _unused_fan_rows_message(parent: str, rows: list, has_period: set[str], new_names: list[str]) -> str:
        """The error on ``stochastic_branches`` rows of a split database solve that none of its split solves
        keeps (:meth:`_split_fan_rows`): they would be silently ignored."""
        by_period: dict[str, list[str]] = {}
        for row in rows:
            by_period.setdefault(str(row[0]), []).append(f"{row[1]} at {row[2]}")
        parts = []
        for period, branches in by_period.items():
            if period in has_period:
                why = ("is a period of these solves, but each of them takes the forecasts of the periods it realizes "
                       "(realized_periods, realized_invest_periods) or, when it has none there, of its first period "
                       f"with forecasts: add '{period}' to realized_periods (or realized_invest_periods) in the row of "
                       f"the 2-D maps whose solve should realize it")
            else:
                why = (f"is a period of none of these solves: add '{period}' to the 2-D maps, in the row whose solve "
                       "should realize it (realized_periods or realized_invest_periods)")
            parts.append(f"period '{period}' ({', '.join(branches)}) {why}")
        periods = ", ".join(by_period)
        return (f"solve '{parent}': the stochastic_branches rows of period(s) {periods} are used by none of the "
                f"solves its 2-D period maps make ({', '.join(new_names)}): " + "; ".join(parts) + ". Or remove "
                "these rows.")

    def _check_split_realized_periods(self) -> None:
        """Raise when two split solves of one solve realize the same period (``realized_periods`` /
        ``realized_invest_periods``): the later one's results would overwrite the earlier ones.  Run
        after :meth:`_check_realized_invest_periods`, whose messages are more specific."""
        by_parent: dict[str, list[str]] = {}
        for new, (parent, _outer) in self.map2d_duplicate_of.items():
            by_parent.setdefault(parent, []).append(new)
        for parent, new_names in by_parent.items():
            for field_name in ("realized_periods", "realized_invest_periods"):
                realized = {new: list(dict.fromkeys(str(t[1]) for t in getattr(self, field_name).get(new, [])))
                            for new in new_names}
                seen: dict[str, str] = {}
                for new in new_names:
                    for period in realized[new]:
                        if period in seen:
                            raise FlexToolConfigError(
                                self._split_overlap_message(parent, field_name, seen[period], new, period, realized))
                        seen[period] = new

    def _split_overlap_message(self, parent: str, field_name: str, first: str, second: str, period: str,
                               realized: dict[str, list[str]]) -> str:
        """The overlap error: what overlaps, where it comes from, and the values that would run."""
        row = {new: self.map2d_duplicate_of[new][1] for new in realized}
        head = (f"solve '{parent}': the split solves '{first}' and '{second}' both realize period '{period}' "
                f"({field_name}), and each period can be realized by one solve only.")
        if parent in self.map2d_period_parents.get(field_name, set()):
            return (f"{head} {field_name} is a 2-D map whose rows '{row[first]}' and '{row[second]}' both list "
                    f"'{period}': remove '{period}' from one of the two rows.")
        # A 1-D list: each split solve realizes the periods of the list that it has.  Suggest the 2-D map that gives
        # each period to the last split solve that has it (the one that looks least far ahead).
        last: dict[str, str] = {}
        for new, periods in realized.items():
            for p in periods:
                last[p] = new
        rows = {row[new]: [p for p, owner in last.items() if owner == new] for new in realized}
        listed = "; ".join(f"'{new}' realizes {', '.join(periods)}" for new, periods in realized.items())
        suggestion = "{" + ", ".join(f"{r}: [{', '.join(ps)}]" for r, ps in rows.items() if ps) + "}"
        return (f"{head} {field_name} of '{parent}' is a 1-D list, and each split solve realizes the periods of the "
                f"list that its row of the 2-D maps has ({listed}). Make {field_name} a 2-D map with the same "
                f"first column and each period in one row only, for example {suggestion}.")

    def copy_reader_values(self, copy_name: str) -> dict[str, Any]:
        """The ``solve`` parameter values a solve of a 2-D period map (*copy_name*) has instead of its database
        solve's, as the values of a ``DerivedSolve(replace=...)`` (``None`` = no
        value): the period lists as arrays, ``period_timeset`` and ``years_represented`` (its own periods only;
        like every solve it discounts from the start of the run, the years before it coming from the run's
        period history) as maps with the index name
        ``period``, and ``stochastic_branches`` with its own rows (:meth:`_split_fan_rows`).  Every other parameter is
        its database solve's."""
        def as_array(tuples: "list | None") -> "ArrayValue | None":
            return ArrayValue("i", "str", [str(t[1]) for t in tuples]) if tuples else None

        out: dict[str, Any] = {par: as_array(getattr(self, field_name).get(copy_name))
                               for par, field_name in SPLIT_PERIOD_PARAMS.items()}
        timesets = self.timesets_used_by_solves.get(copy_name, [])
        out["period_timeset"] = period_map([(p, str(ts)) for p, ts in timesets])
        own = {str(p) for p, _ in timesets}
        years = [(str(p), float(y)) for p, y in self.solve_period_years_represented.get(copy_name, [])
                 if str(p) in own]
        out["years_represented"] = period_map(years)
        if copy_name in self.stochastic_branches:
            out["stochastic_branches"] = _fan_rows_to_map(self.stochastic_branches[copy_name])
        return out

    def database_solve_names(self) -> dict[str, str]:
        """Solve -> the database solve it was made from by a 2-D period map (``<solve>_<period>`` -> ``<solve>``),
        for messages that should name what the user wrote."""
        return {solve: parent for solve, (parent, _outer) in self.map2d_duplicate_of.items()}


def period_map(rows: "list[tuple[Any, Any]]") -> "MapValue | None":
    """The ``solve`` parameter value with a value per period; ``None`` without rows."""
    return MapValue("period", "str", [str(p) for p, _ in rows], [v for _, v in rows]) if rows else None


def _fan_rows_to_map(rows: list) -> "MapValue | None":
    """The ``stochastic_branches`` value of the rows ``(period, branch, analysis_time, realized, weight)``: a map
    period -> branch -> analysis_time -> realized -> weight, each level in the order of its first row."""
    if not rows:
        return None
    tree: dict = {}
    for period, branch, analysis_time, realized, weight in rows:
        tree.setdefault(str(period), {}).setdefault(str(branch), {}).setdefault(str(analysis_time), {})[
            str(realized)] = weight
    names = ("period", "branch", "analysis_time", "realized")

    def build(level: dict, depth: int) -> "MapValue":
        keys = list(level)
        values = [level[k] if depth == len(names) - 1 else build(level[k], depth + 1) for k in keys]
        return MapValue(names[depth], "str", keys, values)

    return build(tree, 0)


def register_solve_copies(solve_cfg, db_reader) -> None:
    """Register the solves of every 2-D period map (``SolveConfig.map2d_duplicate_of``) as ``solve`` entities of
    *db_reader*, so the reader-side lookups by the active solve's name find them like a solve written by hand.

    Each gets every ``solve`` parameter value of its database solve, with its own period lists, timesets and
    ``years_represented`` instead (``SolveConfig.copy_reader_values``: arrays of periods, maps with the index
    name ``period``); the 2-D rows of every solve are removed from the reader (a split solve does not run, nor does
    a solve outside the run, and the maps would sit next to the period arrays of other solves in one frame).  A no-op without 2-D period maps."""
    copies = getattr(solve_cfg, "map2d_duplicate_of", None) or {}
    db_reader.register_derived_solves(
        DerivedSolve(parent, copy_name, replace=solve_cfg.copy_reader_values(copy_name))
        for copy_name, (parent, _outer) in copies.items())
    split_params: dict[str, set] = {}
    for par, parents in getattr(solve_cfg, "map2d_period_parents", {}).items():
        for parent in parents:
            split_params.setdefault(parent, set()).add(par)
    # A 2-D map on a solve the model does not run is not split; its rows go too (no solve of the run reads them).
    for parent, by_par in getattr(solve_cfg, "_split_records", {}).items():
        split_params.setdefault(parent, set()).update(by_par)
    db_reader.remove_solve_values(split_params)
