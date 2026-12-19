"""Solves made from another solve: the per-solve field registry (:data:`PER_SOLVE_FIELDS` and the fields that are
not copied) and the one copy step :meth:`_DerivedSolves.derive_solve` with its check, a mixin of
:class:`~flextool.engine.input._solve_config.SolveConfig` (the public names are re-exported there)."""
from __future__ import annotations

import copy
from collections.abc import Iterable
from typing import Any


# ---------------------------------------------------------------------------
# Solves made from another solve: the per-solve field registry
# ---------------------------------------------------------------------------


class _NoEntry:
    """The type of :data:`NO_ENTRY`."""

    def __repr__(self) -> str:
        return "NO_ENTRY"


#: In the ``overrides`` of :meth:`SolveConfig.derive_solve`: the new solve gets no entry in that field.
NO_ENTRY = _NoEntry()

#: Every :class:`SolveConfig` attribute keyed by solve name.  :meth:`SolveConfig.derive_solve` gives a solve made
#: from another one (a solve of a 2-D period map, a nested solve renamed for its period, the realization solve) a
#: deep copy of the parent's entry in each of them, unless the path overrides or drops the field.  A field added
#: later is copied by default; an attribute keyed by solve name that is in none of the three lists below stops
#: the run (``_check_field_registry``).  Dotted names reach into the solver dataclasses.
PER_SOLVE_FIELDS: tuple[str, ...] = (
    "solve_modes",
    "roll_counter",
    "rolling_times",
    "contains_solves",
    "timesets_used_by_solves",
    "invest_periods",
    "realized_periods",
    "realized_invest_periods",
    "plans_to_lower_solve_periods",
    "solve_period_years_represented",
    "stochastic_branches",
    "invest_solve_branching_method",
    "dispatch_realization_method",
    "decomposition",
    "benders_max_iter",
    "benders_tolerance",
    "benders_in_out_weight",
    "scaling",
    "reduce_unit_detail_method",
    "reduce_system_detail_method",
    "rp_storage_window",
    "market_stages",
    "decision_offset",
    "lead_time",
    "fixing_duration",
    "fixes",
    "use_row_scaling",
    "scale_the_objective",
    "solver_configs",
    "solver_settings.solvers",
    "solver_settings.arguments",
    "highs.presolve",
    "highs.method",
    "highs.parallel",
)

#: Attributes keyed by solve name that a solve made from another one does not get, with the reason.
NOT_COPIED_FIELDS: dict[str, str] = {
    "solver_settings.precommand": "never run (item 236); FlexTool names it once per database solve in a warning",
    "deterministic_branches": "set after the solves are made (apply_deterministic_realization); a solve made from "
                              "a deterministic solve is never stochastic",
}

#: Dict attributes that are not keyed by solve name, with what they are keyed by.
OTHER_DICT_FIELDS: dict[str, str] = {
    "model_solve": "model",
    "periods_available": "model",
    "delay_durations": "unit",
    "map2d_period_parents": "period parameter (the solves split by a 2-D map of it)",
    "map2d_duplicate_of": "solve of a 2-D period map (set per copy: its database solve and outer key)",
    "realized_dispatch_parent": "realization solve (set per copy: its parent)",
    "roll_tail_plan": "sub-solve (a realization roll; set per run by native_run_model)",
    "roll_branch_rows": "sub-solve (a realization roll; set per run by native_run_model)",
    "market_rolls": "sub-solve (a roll of a market stage; set per run by the stage clock, _market_clock)",
    "derived_solves": "solve made from another solve (its parent and the fields it does not copy)",
    "_split_records": "database solve with a 2-D period map (read, not yet split)",
}

#: The period parameters a 2-D map splits into solves of their own, with their :class:`SolveConfig` field.
SPLIT_PERIOD_PARAMS: dict[str, str] = {
    "invest_periods": "invest_periods",
    "realized_periods": "realized_periods",
    "realized_invest_periods": "realized_invest_periods",
    "plans_to_lower_solve_periods": "plans_to_lower_solve_periods",
}

#: The fields the engine-automatic realization solve ``<solve>__realized_dispatch`` does not take from its parent:
#: it is a deterministic, fixed-capacity, monolithic dispatch (no investment, no forecasts, no decomposition, no
#: contained solves, no realization solve of its own).  The reader half is
#: ``SpineDbReader.REALIZATION_SOLVE_DROPPED_PARAMS`` (in schema names).
REALIZATION_SOLVE_DROPS: frozenset[str] = frozenset((
    "invest_periods",
    "realized_invest_periods",
    "plans_to_lower_solve_periods",
    "stochastic_branches",
    "invest_solve_branching_method",
    "decomposition",
    "benders_max_iter",
    "benders_tolerance",
    "benders_in_out_weight",
    "contains_solves",
    "dispatch_realization_method",
))


def _per_solve_field(cfg: object, name: str) -> "dict | None":
    """The dict of field *name* (dotted: through a dataclass) of *cfg*; ``None`` when *cfg* lacks it (a test's
    partly built config)."""
    obj = cfg
    for part in name.split("."):
        obj = getattr(obj, part, None)
        if obj is None:
            return None
    return obj if isinstance(obj, dict) else None


_ABSENT = object()


def _entry_of(values: dict, key: str) -> Any:
    """The entry of *key* in *values*; a missing key of a ``defaultdict`` is its empty default (a read through
    ``[]`` creates it), of a plain dict a marker of its own (an absent entry stays absent)."""
    if key in values:
        return values[key]
    factory = getattr(values, "default_factory", None)
    return factory() if factory is not None else _ABSENT


def _check_field_registry(cfg: object) -> None:
    """Raise when *cfg* has a dict attribute (also inside its solver dataclasses) that is in none of
    :data:`PER_SOLVE_FIELDS`, :data:`NOT_COPIED_FIELDS` and :data:`OTHER_DICT_FIELDS`: a per-solve field that a
    solve made from another one would silently lose."""
    known = set(PER_SOLVE_FIELDS) | set(NOT_COPIED_FIELDS) | set(OTHER_DICT_FIELDS)
    found: list[str] = []
    for attr, value in vars(cfg).items():
        if isinstance(value, dict):
            found.append(attr)
        elif attr in ("highs", "solver_settings") and value is not None:
            found += [f"{attr}.{sub}" for sub, inner in vars(value).items() if isinstance(inner, dict)]
    unknown = sorted(set(found) - known)
    if unknown:
        raise RuntimeError(
            f"SolveConfig attribute(s) {unknown} are not classified in _solve_config.PER_SOLVE_FIELDS / "
            "NOT_COPIED_FIELDS / OTHER_DICT_FIELDS, so a solve made from another one could lose them. This is a "
            "FlexTool bug; please report it.")


class _DerivedSolves:
    """:class:`~flextool.engine.input._solve_config.SolveConfig` methods that make a solve from another one."""

    def derive_solve(
        self,
        parent: str,
        new: str,
        *,
        overrides: "dict[str, Any] | None" = None,
        drops: "frozenset[str] | set[str]" = frozenset(),
    ) -> None:
        """Make the solve *new* from the solve *parent*: a deep copy of the parent's entry in every
        :data:`PER_SOLVE_FIELDS` field, except the fields in *overrides* (``{field: value}``;
        :data:`NO_ENTRY` = no entry) and in *drops* (no entry).  A field the parent has no entry in gives the new
        solve none either.

        The one copy step of every path that makes a solve from another one: a solve of a 2-D period map
        (:meth:`_split_2d_period_maps`), a nested solve renamed for its period
        (``RecursiveSolveBuilder.define_solve_recursive``) and the realization solve
        (:meth:`derive_realization_solve`).  ``model_solve`` is the caller's.  Raises ``RuntimeError`` (a FlexTool
        bug) when the config has a dict attribute that is not classified (``_check_field_registry``), and
        ``ValueError`` when *overrides* / *drops* name a field that is not per-solve.  Works on a test's partly
        built config (fields it lacks are skipped).
        """
        overrides = dict(overrides or {})
        drops = frozenset(drops)
        unknown = sorted((set(overrides) | drops) - set(PER_SOLVE_FIELDS))
        if unknown:
            raise ValueError(f"derive_solve: {unknown} are not per-solve fields")
        _check_field_registry(self)
        for name in PER_SOLVE_FIELDS:
            values = _per_solve_field(self, name)
            if values is None:
                continue
            if name in overrides:
                if overrides[name] is NO_ENTRY:
                    values.pop(new, None)
                else:
                    values[new] = overrides[name]
            elif name in drops or parent not in values:
                values.pop(new, None)
            else:
                values[new] = copy.deepcopy(values[parent])
        derived = getattr(self, "derived_solves", None)
        if derived is not None:
            derived[new] = (parent, frozenset(overrides) | drops)

    def check_derived_solves(self, names: "Iterable[str] | None" = None) -> None:
        """Raise when a solve made from another one (:attr:`derived_solves`; only *names* when given) differs from
        its parent in a :data:`PER_SOLVE_FIELDS` field other than the fields its path overrides or drops: a lost
        parameter is a FlexTool bug, never a silent default.  Run right after the solves are made (later passes,
        such as the defaults of ``TimelineConfig.create_assumptive_parts``, may change a solve on its own).  A
        missing key of a ``defaultdict`` field counts as its empty default."""
        _check_field_registry(self)
        derived = getattr(self, "derived_solves", {})
        problems: list[str] = []
        for new in (list(derived) if names is None else [n for n in names if n in derived]):
            parent, own = derived[new]
            for name in PER_SOLVE_FIELDS:
                if name in own:
                    continue
                values = _per_solve_field(self, name)
                if values is None:
                    continue
                if _entry_of(values, new) != _entry_of(values, parent):
                    problems.append(f"'{new}' (from '{parent}'): {name}")
        if problems:
            raise RuntimeError(
                "A solve made from another one has lost its parent's settings: " + "; ".join(problems)
                + ". This is a FlexTool bug; please report it.")
