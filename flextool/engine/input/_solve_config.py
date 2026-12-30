"""Solve-level configuration of a scenario, from the run's input (:class:`~flextool.input_data.InputData`).

Architecture notes
------------------

* Every downstream module reads ``state.solve.<dict>`` keys produced
  here; the keys must match the canonical names (including the
  stringified-float ``rolling_times`` entries).
* The factory takes the input as the loader made it, before FlexTool adds
  solves of its own (this configuration decides which ones).
* Reads the parameters :data:`SOLVE_CONFIG_PARAMETERS`.  One rule for a
  value that says nothing (a null, an empty map or array, a null inside a
  map): no value (``_input_steps.plain_values``).
  Every per-solve parameter is read under the database solve names; a
  2-D period map is split into solves of their own afterwards
  (:meth:`SolveConfig._split_2d_period_maps`).  A solve made from another
  one (a 2-D period map, a nested solve renamed for its period, the
  realization solve) gets every per-solve field of its parent through one
  step, :meth:`SolveConfig.derive_solve` (registry
  :data:`PER_SOLVE_FIELDS`), overriding or dropping only what its path
  lists.
* The DB schema is assumed to be v50+.  v50 moved
  ``new_stepduration`` from ``timeset`` to ``solve``;
  ``update_flextool/db_migration/`` handles upgrades for older DBs
  before this loader runs.

Modules
-------

* here: :class:`SolveConfig` (its fields, the factories, the checks run while loading,
  the period readers and the realization solve) and :func:`apply_deterministic_realization`;
* ``_solver_settings``: ``SolverSettings``, ``SolverConfig``;
* ``_derived_solves``: the per-solve field registry and the ``_DerivedSolves`` mixin (``derive_solve``);
* ``_solve_copies``: the ``_SolveCopies`` mixin (the 2-D period map split) and ``register_solve_copies``;
* ``_solve_accessors``: ``is_investment_solve``, the value lists the accessors accept, and the
  ``_SolveAccessors`` mixin (the per-solve parameter accessors).

The public names of these modules are re-exported here.
"""
from __future__ import annotations

import copy
import logging
from collections import defaultdict
from typing import Any

from flextool.engine.input._derived_solves import (
    NO_ENTRY as NO_ENTRY,
    NOT_COPIED_FIELDS as NOT_COPIED_FIELDS,
    OTHER_DICT_FIELDS as OTHER_DICT_FIELDS,
    PER_SOLVE_FIELDS as PER_SOLVE_FIELDS,
    REALIZATION_SOLVE_DROPS,
    SPLIT_PERIOD_PARAMS,
    _DerivedSolves,
)
from flextool.engine.input._input_steps import given_values, plain_values
from flextool.engine.input._market_config import (
    MARKET_DESIGN,
    check_market_designs,
    containers,
    read_market_parameters,
    resolve_stage_modes,
    stages_of_designs,
)
from flextool.engine.input._solve_accessors import (
    INVEST_SOLVE_BRANCHING_METHODS as INVEST_SOLVE_BRANCHING_METHODS,
    N_1_SOLVE_METHODS as N_1_SOLVE_METHODS,
    REDUCE_NETWORK_DETAIL_METHODS as REDUCE_NETWORK_DETAIL_METHODS,
    REDUCE_SYSTEM_DETAIL_METHODS as REDUCE_SYSTEM_DETAIL_METHODS,
    REDUCE_UNIT_DETAIL_METHODS as REDUCE_UNIT_DETAIL_METHODS,
    _SolveAccessors,
    is_investment_solve,
    solve_decides_investments as solve_decides_investments,
)
from flextool.engine.input._solve_copies import _SolveCopies, period_map, register_solve_copies
from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.engine.input._solver_settings import SolverConfig, SolverSettings
from flextool.input_data import ArrayValue, InputData, MapValue, load_input

#: The values that :meth:`SolveConfig.load` reads: classes and ``(class, parameter)``.
SOLVE_CONFIG_PARAMETERS: tuple = (
    "model", "solve", ("unit", "delay"), ("timeset", "representative_period_weights"))


# ---------------------------------------------------------------------------
# SolveConfig — main container
# ---------------------------------------------------------------------------


class SolveConfig(_DerivedSolves, _SolveCopies, _SolveAccessors):
    """All solve-level parameters and mutable tracking state.

    Downstream modules read these dicts directly so the
    container shape (``defaultdict(list)`` vs plain ``dict``), the
    keys, and the value types must match flextool exactly.
    """

    def __init__(
        self,
        model: list,
        model_solve: defaultdict,
        solve_modes: dict,
        rolling_times: defaultdict,
        solver_settings: SolverSettings,
        solve_period_years_represented: defaultdict,
        contains_solves: defaultdict,
        stochastic_branches: defaultdict,
        periods_available: dict,
        delay_durations: dict,
        logger: logging.Logger,
        scale_the_objective: dict | None = None,
        solver_configs: dict[str, "SolverConfig"] | None = None,
        decomposition: dict | None = None,
        benders_max_iter: dict | None = None,
        benders_tolerance: dict | None = None,
        benders_in_out_weight: dict | None = None,
        scaling: dict | None = None,
        invest_solve_branching_method: dict | None = None,
        dispatch_realization_method: dict | None = None,
        reduce_unit_detail_method: dict | None = None,
        reduce_system_detail_method: dict | None = None,
        reduce_network_detail_method: dict | None = None,
        n_1_solve_method: dict | None = None,
        rp_storage_window: dict | None = None,
    ) -> None:
        # Base fields (as :meth:`load` reads them).
        self.model = model
        self.model_solve = model_solve
        self.solve_modes = solve_modes
        self.rolling_times = rolling_times
        self.solver_settings = solver_settings
        self.solve_period_years_represented = solve_period_years_represented
        self.contains_solves = contains_solves
        self.stochastic_branches = stochastic_branches
        self.periods_available = periods_available
        self.delay_durations = delay_durations
        self.logger = logger
        self.scale_the_objective: dict = (
            scale_the_objective if scale_the_objective is not None else {}
        )
        # v52 multi-solver dispatch — solve-name → :class:`SolverConfig`.
        # Empty when no ``solver_*`` parameters are authored on any solve;
        # callers fall back to ``SolverConfig()`` defaults (HiGHS/direct).
        self.solver_configs: dict[str, SolverConfig] = (
            solver_configs if solver_configs is not None else {}
        )

        # v60/v62 per-solve decomposition.  ``decomposition`` maps
        # solve-name → "none"/"benders"; absent means the schema
        # default "none" (monolithic).  The two ``benders_*`` dicts carry
        # the per-solve Benders knobs (str(float) values, only present
        # when authored); absence falls back to the schema defaults via
        # :meth:`benders_config_for`.
        self.decomposition: dict = (
            decomposition if decomposition is not None else {}
        )
        self.benders_max_iter: dict = (
            benders_max_iter if benders_max_iter is not None else {}
        )
        self.benders_tolerance: dict = (
            benders_tolerance if benders_tolerance is not None else {}
        )
        self.benders_in_out_weight: dict = (
            benders_in_out_weight if benders_in_out_weight is not None else {}
        )
        # v64 per-solve autoscaler mode (solve-name -> "off"/"solver_only"/
        # "basic"/"full"); only authored solves appear.  Resolved at access
        # time via :meth:`scaling_for` (absent -> None -> CLI/env/default).
        self.scaling: dict = (
            scaling if scaling is not None else {}
        )

        # v84 per-solve branching of an investment solve (solve-name -> a member of
        # :data:`INVEST_SOLVE_BRANCHING_METHODS`); only authored solves appear.  Resolved at access time via
        # :meth:`invest_branching_method_for` (absent -> "operations_only").
        self.invest_solve_branching_method: dict = (
            invest_solve_branching_method if invest_solve_branching_method is not None else {}
        )

        # v75 per-solve dispatch-realization method (solve-name ->
        # "within_solve"/"deterministic"); only authored
        # solves appear.  Resolved at access time via
        # :meth:`dispatch_realization_method_for` (absent -> "deterministic").
        self.dispatch_realization_method: dict = (
            dispatch_realization_method
            if dispatch_realization_method is not None else {}
        )
        # The ``stochastic_branches`` rows of the solves that run
        # ``deterministic``, moved aside by ``_solve_config.apply_deterministic_realization``:
        # such a solve reads its ``realized: yes`` branch only.
        self.deterministic_branches: dict[str, list] = {}

        # Per-solve detail reductions (solve-name -> value-list string); only authored solves appear.  Resolved at
        # access time via :meth:`reduce_unit_detail_for` / :meth:`reduce_system_detail_for` /
        # :meth:`reduce_network_detail_for`.
        self.reduce_unit_detail_method: dict = (
            reduce_unit_detail_method if reduce_unit_detail_method is not None else {}
        )
        self.reduce_system_detail_method: dict = (
            reduce_system_detail_method if reduce_system_detail_method is not None else {}
        )
        self.reduce_network_detail_method: dict = (
            reduce_network_detail_method if reduce_network_detail_method is not None else {}
        )
        # How a solve with N-1 security finds the outages that matter, likewise (:meth:`n_1_solve_method_for`).
        self.n_1_solve_method: dict = n_1_solve_method if n_1_solve_method is not None else {}
        # solve-name → representative_period_storage_window (hours; the window of the representative-period
        # storage bounds), only the solves that author it; resolved by :meth:`rp_storage_window_for`.
        self.rp_storage_window: dict = rp_storage_window if rp_storage_window is not None else {}

        # The market-stage parameters (``_market_config.MARKET_FIELDS``), solve-name -> authored value, only the
        # solves that author them: ``market_stages`` of a market design, the timing and ``fixes`` of its stages.
        # Resolved with their defaults by ``_market_config.market_design``.
        self.market_stages: dict[str, list[str]] = {}
        self.decision_offset: dict[str, float] = {}
        self.lead_time: dict[str, float] = {}
        self.fixing_duration: dict[str, float] = {}
        self.fixes: dict[str, dict[str, str]] = {}

        # Computed fields — populated by :meth:`load` after construction.
        self.roll_counter: dict[str, int] = {}
        self.timesets_used_by_solves: defaultdict = defaultdict(list)
        self.invest_periods: defaultdict = defaultdict(list)
        self.realized_periods: defaultdict = defaultdict(list)
        self.realized_invest_periods: defaultdict = defaultdict(list)
        self.plans_to_lower_solve_periods: defaultdict = defaultdict(list)
        # Solve entities whose value of a period parameter is a 2D map
        # (``periods_to_tuples`` fans them out into ``<solve>_<outer>``
        # duplicates), keyed by parameter name.  Read by
        # ``_check_realized_invest_periods``.
        self.map2d_period_parents: defaultdict = defaultdict(set)
        # ``{<solve>_<outer>: (solve, outer)}`` of those duplicates, so an
        # error can name the database solve and its 2D-map entry.
        self.map2d_duplicate_of: dict[str, tuple[str, str]] = {}
        # ``{solve: (parent, fields)}`` of every solve made from another one (:meth:`derive_solve`): its parent
        # and the fields it does not copy from it (overridden or dropped); read by :meth:`check_derived_solves`.
        self.derived_solves: dict[str, tuple[str, frozenset[str]]] = {}
        # ``{database solve: {parameter: {outer key: [period, ...]}}}`` of the 2-D period maps read by
        # :meth:`periods_to_tuples`, split by :meth:`_split_2d_period_maps` once every parameter is read.
        self._split_records: dict[str, dict[str, dict[str, list]]] = {}
        # The ``solve`` entities of the database (:meth:`load`): a split solve's name must not be one of them.
        self.database_solves: list[str] = []

        # Realization registry: maps a realization solve to the stochastic
        # solve whose committed window it realizes.  Populated by
        # :meth:`spawn_realized_dispatch_sibling` (engine-spawned
        # ``<solve>__realized_dispatch``) and :meth:`register_realization_solve`
        # (an author-declared deterministic solve right after its parent, see
        # ``solve._realization.configured_realization_solve``).  Consumers:
        # roll interleaving, the handoff source (the solve it realizes), the realized
        # timeline siblings and the realized-branch projection in ``_run_model``, and
        # the silent last-wins pair.  The realization solve is
        # deterministic (no ``stochastic_branches``), so
        # ``create_stochastic_periods`` leaves its
        # ``solve_branch__time_branch`` scaffolding empty; the projection post-pass
        # reuses THIS explicit map (never name-parsing the suffix) to
        # re-populate it from the parent's realized-branch rows.  Empty when
        # no stochastic solve has a realization solve (the consumers then
        # no-op, preserving byte-parity on deterministic fixtures).
        self.realized_dispatch_parent: dict[str, str] = {}

        # The realization roll R_k of each roll of a rolling within_solve solve
        # (``solve._realization_tail``), keyed by sub-solve: its plan (``RollTail``) and the ``stochastic_branches``
        # rows it reads (a list in database order).  Set by ``native_run_model`` before the stochastic expansion;
        # empty without realization rolls (the readers then take the complete solve's rows).
        self.roll_tail_plan: dict[str, Any] = {}
        self.roll_branch_rows: dict[str, list] = {}
        # The rolls of the market stages (``_run_model._market_clock.StageRoll``: stage, rank, decision time, delivery
        # window), keyed by sub-solve; set by the stage clock during the solve-tree walk, empty without a market design.
        self.market_rolls: dict[str, Any] = {}


        # Mutable tracking — populated during the recursive solve loop.
        self.real_solves: list[str] = []
        self.first_of_complete_solve: list[str] = []
        self.last_of_solve: list[str] = []

    # ------------------------------------------------------------------
    # Factories
    # ------------------------------------------------------------------

    @classmethod
    def load(cls, data: InputData, logger: logging.Logger) -> "SolveConfig":
        """The solve configuration of the input *data*, as the loader made it (before the steps that add storages'
        nodes, hide start-up arcs and add solves).

        1. Basic params (model, solvers, rolling_times, …)
        2. ``make_roll_counter`` (needs ``solve_modes``).
        3. ``get_period_timesets`` (needs ``model_solve`` +
           ``contains_solves``).
        4. The period lists (``periods_to_tuples``; a 2-D map is only
           recorded), the shared periods.
        5. ``_split_2d_period_maps``: the solves of every 2-D period map,
           each with every per-solve parameter of its database solve.
        """
        model = [name for (name,) in data.entities("model")]
        model_solve: defaultdict = defaultdict(list, plain_values(data, "model", "solves"))
        # Auto-wire when no model:solves defined and only one solve exists.
        solves_temp = [name for (name,) in data.entities("solve")]
        if len(model_solve) == 0 and len(solves_temp) == 1:
            model_solve["flextool"] = [solves_temp[0]]

        solve_modes: dict = plain_values(data, "solve", "solve_mode")
        solve_period_years_represented: defaultdict = defaultdict(
            list, plain_values(data, "solve", "years_represented"))
        solvers: dict = plain_values(data, "solve", "solver")
        solver_precommand: dict = plain_values(data, "solve", "solver_precommand")
        # ``solver_arguments``: a 1-D map option name -> value (solve name → option-key → value), for the
        # effective-options resolver in ``_solver_dispatch``.  It also holds a time limit or thread count under the
        # solver's own name.
        solver_arguments: dict[str, dict[str, str]] = {}
        for solve, value in given_values(data, "solve", "solver_arguments").items():
            if isinstance(value, MapValue):
                given = {str(k): str(v) for k, v in zip(value.indexes, value.values, strict=True) if v is not None}
                if given:
                    solver_arguments[solve] = given
            else:
                logger.warning(
                    "solve.%s.solver_arguments is not a 1d-map (%r) — "
                    "ignoring; expected a Map of HiGHS option name -> value",
                    solve,
                    "Array" if isinstance(value, ArrayValue) else type(value).__name__,
                )
        # The per-solve solver parameters are rolled up into one :class:`SolverConfig` per solve below (``solver``
        # also stays in :class:`SolverSettings`).  A scalar number comes as its text.
        solver_mip_gap_raw: dict = plain_values(data, "solve", "solver_mip_gap")
        stochastic_branches: defaultdict = defaultdict(list, plain_values(data, "solve", "stochastic_branches"))
        contains_solves: defaultdict = defaultdict(
            list, plain_values(data, "solve", "contains_solves", text_as_list=True))
        delay_durations: dict = plain_values(data, "unit", "delay")
        periods_available: dict = plain_values(data, "model", "periods_available")
        # ``scale_the_objective`` is not a schema parameter (the objective scale is fixed); the per-solve dict
        # stays empty.
        scale_the_objective: dict = {}

        # v60/v62 per-solve decomposition scheme + Benders knobs.  Only
        # solves that explicitly author the parameter appear in each
        # dict; absent solves fall back to the schema defaults
        # (decomposition "none"; max_iter 50 / tol 1e-3) at access time
        # via ``decomposition_for`` / ``benders_config_for``.
        decomposition: dict = plain_values(data, "solve", "decomposition")
        benders_max_iter: dict = plain_values(data, "solve", "benders_max_iter")
        benders_tolerance: dict = plain_values(data, "solve", "benders_tolerance")
        benders_in_out_weight: dict = plain_values(data, "solve", "benders_in_out_weight")

        # v64 per-solve autoscaler mode.  Only solves that explicitly
        # author solve.scaling appear; absent solves resolve to None via
        # ``scaling_for`` (caller falls back to CLI/env/default "full").
        scaling: dict = plain_values(data, "solve", "scaling")

        # v84 per-solve branching of an investment solve.  Only solves that author
        # solve.invest_solve_branching_method appear; absent solves resolve to "operations_only" via
        # ``invest_branching_method_for``.
        invest_solve_branching_method: dict = plain_values(data, "solve", "invest_solve_branching_method")

        # v75 per-solve dispatch-realization method.  Only solves that
        # explicitly author solve.dispatch_realization_method appear; absent
        # solves resolve to "within_solve" via
        # ``dispatch_realization_method_for``.
        dispatch_realization_method: dict = plain_values(data, "solve", "dispatch_realization_method")

        # Per-solve detail reductions.  Only solves that author them appear; absent solves resolve to
        # "none" via ``reduce_unit_detail_for`` / ``reduce_system_detail_for`` / ``reduce_network_detail_for``.
        reduce_unit_detail_method: dict = plain_values(data, "solve", "reduce_unit_detail_method")
        reduce_system_detail_method: dict = plain_values(data, "solve", "reduce_system_detail_method")
        reduce_network_detail_method: dict = plain_values(data, "solve", "reduce_network_detail_method")
        n_1_solve_method: dict = plain_values(data, "solve", "n_1_solve_method")
        rp_storage_window: dict = plain_values(data, "solve", "representative_period_storage_window")

        # rolling_times: assemble per-solve [jump, horizon, duration]; a missing jump / horizon is None, which
        # _check_rolling_times refuses for a rolling_window solve.
        rolling_duration: dict = plain_values(data, "solve", "rolling_duration")
        rolling_solve_horizon: dict = plain_values(data, "solve", "rolling_solve_horizon")
        rolling_solve_jump: dict = plain_values(data, "solve", "rolling_solve_jump")
        all_keys = (
            set(rolling_duration)
            | set(rolling_solve_horizon)
            | set(rolling_solve_jump)
        )
        rolling_times: defaultdict = defaultdict(
            list,
            {
                key: [
                    rolling_solve_jump.get(key),
                    rolling_solve_horizon.get(key),
                    rolling_duration.get(key, -1),
                ]
                for key in all_keys
            },
        )

        solver_settings = SolverSettings(
            solvers=solvers,
            precommand=solver_precommand,
            arguments=solver_arguments,
        )

        # Roll the v52 per-solve param dicts into a single
        # ``solver_configs[solve_name] -> SolverConfig`` mapping.  Keys
        # are the union of solve names appearing across any of the
        # dicts — a solve that authors *any* solver_* param gets
        # an explicit entry; solves with no override remain absent and
        # callers fall back to ``SolverConfig()`` defaults.
        # Batch C.2 — ``solver_options`` removed; the per-solve free-form
        # option dict for the commercial-solver path is sourced from
        # ``solver_arguments`` (the same 1d-map the HiGHS-side resolver
        # consumes).
        solver_config_keys = (
            set(solvers)
            | set(solver_arguments)
            | set(solver_mip_gap_raw)
        )

        def _opt_float(raw: dict, key: str) -> float | None:
            v = raw.get(key)
            return float(v) if v is not None else None

        solver_configs: dict[str, SolverConfig] = {}
        for key in solver_config_keys:
            solver_configs[key] = SolverConfig(
                name=solvers.get(key, "highs"),
                options=dict(solver_arguments.get(key, {})),
                mip_gap=_opt_float(solver_mip_gap_raw, key),
            )

        obj = cls(
            model=model,
            model_solve=model_solve,
            solve_modes=solve_modes,
            rolling_times=rolling_times,
            solver_settings=solver_settings,
            solve_period_years_represented=solve_period_years_represented,
            contains_solves=contains_solves,
            stochastic_branches=stochastic_branches,
            periods_available=periods_available,
            delay_durations=delay_durations,
            logger=logger,
            scale_the_objective=scale_the_objective,
            solver_configs=solver_configs,
            decomposition=decomposition,
            benders_max_iter=benders_max_iter,
            benders_tolerance=benders_tolerance,
            benders_in_out_weight=benders_in_out_weight,
            scaling=scaling,
            invest_solve_branching_method=invest_solve_branching_method,
            dispatch_realization_method=dispatch_realization_method,
            reduce_unit_detail_method=reduce_unit_detail_method,
            reduce_system_detail_method=reduce_system_detail_method,
            reduce_network_detail_method=reduce_network_detail_method,
            n_1_solve_method=n_1_solve_method,
            rp_storage_window=rp_storage_window,
        )

        # Computed fields.  Every per-solve parameter is read under the database solve names first; a 2-D
        # period map is only recorded (``_split_records``) and split by ``_split_2d_period_maps`` after all of
        # them, so each solve it stands for gets every parameter of its database solve, whatever the order of
        # the reads.
        obj.database_solves = list(solves_temp)
        for name, values in read_market_parameters(data).items():
            setattr(obj, name, values)
        # A market stage rolls: one without solve_mode is a rolling_window solve, a single_solve one decides once
        # (check_market_designs refuses any other mode).
        resolve_stage_modes(obj)
        obj.roll_counter = obj.make_roll_counter()
        obj.timesets_used_by_solves = obj.get_period_timesets(data)
        for par, field_name in SPLIT_PERIOD_PARAMS.items():
            setattr(obj, field_name, obj.periods_to_tuples(data, par))
        # Before the 2-D map split, so the message names the solve of the database.
        obj._check_branches_named_like_their_fan_period()
        obj._check_rolling_times()
        check_market_designs(obj, data)
        obj._split_2d_period_maps()
        # After every period dict, so the 2D-map duplicate solves exist.
        obj._check_realized_invest_periods()
        obj._check_split_realized_periods()
        apply_deterministic_realization(obj)
        obj.check_invest_branching()
        obj.check_derived_solves()

        return obj

    @classmethod
    def load_from_db_url(
        cls,
        db_url: str,
        scenario: str,
        logger: logging.Logger | None = None,
    ) -> "SolveConfig":
        """The solve configuration of *scenario* in the database *db_url*, for a caller without the run's input: it
        reads the values that :meth:`load` needs."""
        if logger is None:
            logger = logging.getLogger(f"flextool.engine.solve_config[{scenario}]")
        return cls.load(load_input(db_url, scenario, parameters=SOLVE_CONFIG_PARAMETERS, logger=logger), logger)

    # ------------------------------------------------------------------
    # Methods
    # ------------------------------------------------------------------

    def _check_branches_named_like_their_fan_period(self) -> None:
        """Raise when a ``stochastic_branches`` branch has the name of the period where it fans out.

        Owner decision 2026-11-15: such a branch would not be a member of the fan (it gets no periods) while the
        fan check still counts it, so its weight would silently disappear.  Every row is checked (forecast,
        zero-weight or realized), over the solves the model runs (:meth:`solves_in_run`).  A branch named like
        some other period of the run only warns (``StochasticSolver._warn_branches_named_like_periods``).
        """
        problems: list[str] = []
        for s in self.solves_in_run():
            bad = list(dict.fromkeys(
                (str(row[1]), str(row[0])) for row in (self.stochastic_branches.get(s) or [])
                if str(row[1]) == str(row[0])
            ))
            for branch, period in bad:
                problems.append(
                    f"solve '{s}': stochastic_branches has a branch '{branch}' in period '{period}', the "
                    "period where the branch fans out. A branch cannot have the name of the period where it fans "
                    f"out: rename the branch '{branch}' (for example to a name that is not a period name)"
                )
        if problems:
            raise FlexToolConfigError("; ".join(problems))

    def _check_realized_invest_periods(self) -> None:
        """Raise when a solve realizes investments in a period it does not invest in (#319).

        A realized investment period must be one of the solve's
        ``invest_periods`` (the inner period ``p_in`` of each
        ``(p_from, p_in)`` tuple is compared).  Checked over the solves
        that run (``model_solve`` and ``contains_solves`` children, with
        the 2D-map duplicates already made); rolls are made later from a
        checked complete solve.  A 1D ``realized_invest_periods`` left on
        a solve whose ``invest_periods`` is a 2D map never runs (the
        duplicates replace it), so it gets its own message.
        """
        inv_2d = self.map2d_period_parents.get("invest_periods", set())
        rinv_2d = self.map2d_period_parents.get("realized_invest_periods", set())
        for parent in sorted(inv_2d - rinv_2d):
            if self.realized_invest_periods.get(parent):
                raise FlexToolConfigError(
                    f"solve '{parent}': invest_periods is a 2D map, so "
                    "realized_invest_periods must be a 2D map with the same "
                    "solve names (outer keys)"
                )
        running: list[str] = []
        for solves in (
            list(self.model_solve.values())
            + list(self.contains_solves.values())
        ):
            for s in solves:
                if s not in running:
                    running.append(s)
        problems: list[str] = []
        for s in running:
            realized = [t[1] for t in self.realized_invest_periods.get(s, [])]
            if not realized:
                continue
            invest = [t[1] for t in self.invest_periods.get(s, [])]
            # Plain ``str`` for the messages: numpy 2 shows a ``np.str_`` as ``np.str_('p1')`` in a list.
            bad = [str(p) for p in dict.fromkeys(realized) if p not in set(invest)]
            if not bad:
                continue
            if s in self.map2d_duplicate_of:
                parent, outer = self.map2d_duplicate_of[s]
                where = f"solve '{parent}' (2D-map entry '{outer}')"
            else:
                where = f"solve '{s}'"
            if not invest:
                problems.append(
                    f"{where} has realized_invest_periods {bad} but no "
                    "invest_periods: remove realized_invest_periods (or set "
                    "invest_periods if this solve should invest)"
                )
            else:
                problems.append(
                    f"{where}: realized_invest_periods lists period(s) "
                    f"{bad} that are not in its invest_periods "
                    f"{[str(p) for p in dict.fromkeys(invest)]}. A realized investment "
                    "period must also be an investment period: add it to "
                    "invest_periods, or remove it from realized_invest_periods"
                )
        if problems:
            raise FlexToolConfigError("; ".join(problems))

    def _check_rolling_times(self) -> None:
        """Raise when a running ``rolling_window`` solve lacks a positive horizon or jump, or its horizon is shorter,
        or when it or a running market design has a ``rolling_duration`` that is no positive number of hours.

        ``rolling_solve_horizon`` (how far a roll looks ahead) and ``rolling_solve_jump`` (the interval between
        roll starts) must both be given and > 0, and the horizon must be at least the jump: a shorter horizon
        leaves the hours between the end of one roll and the start of the next unsolved.  ``rolling_duration`` is
        optional: no value (read as -1) is the whole timeline.  It is checked where it is read (:meth:`_reads_duration`).
        """
        running = dict.fromkeys(
            s for solves in list(self.model_solve.values()) + list(self.contains_solves.values()) for s in solves)
        reads_duration = self._reads_duration()
        problems: list[str] = []
        for s in running:
            mode = self.solve_modes.get(s)
            if mode not in ("rolling_window", MARKET_DESIGN):
                continue
            jump, horizon, duration = self.rolling_times[s] if s in self.rolling_times else (None, None, -1)
            try:
                valid = duration is None or float(duration) == -1.0 or float(duration) > 0.0
            except (TypeError, ValueError):
                valid = False
            if not valid and s in reads_duration:
                problems.append(f"solve '{s}' has rolling_duration {duration}: give a positive number of hours, or no "
                                "value for the whole timeline of the solve")
            if mode == MARKET_DESIGN:
                continue
            values: dict[str, float] = {}
            for name, raw in (("rolling_solve_horizon", horizon), ("rolling_solve_jump", jump)):
                try:
                    value = float(raw) if raw is not None else None
                except (TypeError, ValueError):
                    value = None
                if value is None or not value > 0.0:
                    shown = "no value" if raw is None else f"{raw}"
                    problems.append(f"solve '{s}' has solve_mode rolling_window but {name} is {shown}: "
                                    f"give {name} a positive number of hours")
                else:
                    values[name] = value
            if len(values) == 2 and values["rolling_solve_horizon"] < values["rolling_solve_jump"]:
                problems.append(
                    f"solve '{s}': rolling_solve_horizon ({values['rolling_solve_horizon']:g} h) is shorter than "
                    f"rolling_solve_jump ({values['rolling_solve_jump']:g} h), so the hours between rolls are "
                    "never solved: make the horizon at least as long as the jump")
        if problems:
            raise FlexToolConfigError("; ".join(problems))

    def check_contained_solves_have_timesets(self) -> None:
        """Raise when a solve that the model runs inside another solve has no ``period_timeset``: FlexTool assumes the
        timeset of a solve of ``model.solves`` only (``TimelineConfig.create_assumptive_parts``, after which the run
        calls this).  The nested solves are not renamed yet and a split parent is
        named by the solve it is made from, so the message has the names the user gave."""
        if not self.model_solve:
            return
        top_level = {s for solves in self.model_solve.values() for s in solves}
        for s in self.solves_in_run(stages=False):
            if s not in top_level and s not in self.timesets_used_by_solves:
                parent = containers(self, s)[0]
                raise FlexToolConfigError(
                    f"solve '{s}' has no period_timeset. A solve inside another solve (contains_solves of "
                    f"'{self.map2d_duplicate_of.get(parent, (parent,))[0]}') needs its own: the periods it runs and the timeset of each. Check "
                    "that the solve and its period_timeset are in the scenario.")

    def _reads_duration(self) -> set[str]:
        """The solves whose own ``rolling_duration`` the run reads: those of ``model.solves`` and those inside a solve
        of the run that does not roll.  A solve inside a rolling solve covers one jump of it
        (``RecursiveSolveBuilder._process_rolling_solve``)."""
        out = {s for solves in self.model_solve.values() for s in solves}
        for parent in self.solves_in_run(stages=False) if self.model_solve else ():
            if self.solve_modes.get(parent) != "rolling_window":
                children = self.contains_solves.get(parent) or []
                out.update([children] if isinstance(children, str) else children)
        return out

    def make_roll_counter(self) -> dict[str, int]:
        """Return a roll counter initialised to 0 for every rolling-window
        solve.  Single-solve mode entries are intentionally absent from
        the returned dict (NOT zero) so callers can distinguish ``not in``
        from ``== 0`` semantics.
        """
        roll_counter_map: dict[str, int] = {}
        for key, mode in list(self.solve_modes.items()):
            if mode == "rolling_window":
                roll_counter_map[key] = 0
        return roll_counter_map

    def get_period_timesets(self, data: InputData) -> defaultdict:
        """Read ``period_timeset`` (period -> timeset) for every solve of the model.

        A 2-D ``period_timeset`` is refused: a solve is split into solves of their own by a 2-D map of the
        period parameters (:data:`SPLIT_PERIOD_PARAMS`), and each of those keeps the timesets of its periods.
        """
        timesets_used_by_solves: defaultdict = defaultdict(list)
        solves_in_model = [
            item
            for sublist in (
                list(self.model_solve.values())
                + list(self.contains_solves.values())
            )
            for item in sublist
        ] + stages_of_designs(self, list(self.market_stages))
        for solve, value in given_values(data, "solve", "period_timeset").items():
            if solve not in solves_in_model:
                continue
            if not isinstance(value, MapValue):
                raise FlexToolConfigError(f"solve '{solve}': period_timeset is no map. It takes one timeset per period "
                                          "(a 1-D map period -> timeset).")
            for period, timeset in zip(value.indexes, value.values, strict=True):
                if isinstance(timeset, MapValue):
                    raise FlexToolConfigError(
                        f"solve '{solve}': period_timeset is a 2-D map. It takes one timeset "
                        "per period (a 1-D map period -> timeset). To split the solve into one solve per "
                        "period group, give period_timeset all of its periods and make invest_periods, "
                        "realized_invest_periods, realized_periods or plans_to_lower_solve_periods a 2-D map."
                    )
                if timeset is not None:
                    timesets_used_by_solves[solve].append((period, timeset))
        return timesets_used_by_solves

    def solves_in_run(self, *, stages: bool = True) -> list[str]:
        """The solves the model runs, in order: ``model.solves`` and the solves they contain (transitively; a
        ``contains_solves`` entry may be one name or a list), and with *stages* the stage solves of a market design
        (``market_stages``) after it.  After :meth:`_split_2d_period_maps` a split solve appears as its
        ``<solve>_<outer>`` solves.  For a model without ``model.solves``, every database solve
        (``create_assumptive_parts`` picks the sole one later).  The realization solves FlexTool adds later are not
        listed: they take their parent's solver settings (:meth:`derive_realization_solve`)."""
        if not self.model_solve:
            return list(getattr(self, "database_solves", []))
        out: list[str] = []
        stack = [s for solves in self.model_solve.values() for s in solves]
        while stack:
            s = stack.pop(0)
            if s in out:
                continue
            out.append(s)
            children = self.contains_solves.get(s) or []
            stack.extend([children] if isinstance(children, str) else children)
            if stages and self.solve_modes.get(s) == MARKET_DESIGN:
                stack.extend(self.market_stages.get(s, []))
        return out

    def spawn_realized_dispatch_sibling(
        self, parent: str, sibling: str,
    ) -> None:
        """W4b — positionally insert *sibling* right after *parent* in
        ``model_solve`` and make it the deterministic, fixed-capacity,
        monolithic dispatch over the parent's REALIZED window
        (:meth:`derive_realization_solve`).

        The sibling is the engine-automatic counterpart of W8.1's
        author-declared ``*_realized_dispatch`` solve: it consumes the
        parent's committed capacity through the normal invest→dispatch
        handoff (hence the insert IMMEDIATELY after the parent, not an
        append) and last-wins hands it the realized window it then owns.

        Note on multi-period storage: dropping ``plans_to_lower_solve_periods`` is
        correct even when the realized window spans MULTIPLE periods.
        ``plans_to_lower_solve_periods`` pins storage at period boundaries for
        ROLLING / multi-solve handoff continuity; a single monolithic
        ``single_solve`` instead links storage across its periods through
        the ordinary storage-balance constraints and respects the
        node-level ``storage_binding_method`` (an entity parameter, read
        unchanged via the full override path).  So the sibling's storage
        trajectory over its realized periods is a correct free
        deterministic optimisation, not a re-floated gap.
        """
        # ►► The reader half of the sibling config is ``SpineDbReader.REALIZATION_SOLVE_DROPPED_PARAMS``
        # (feature map: ``_orchestration._guards._spawn_realized_dispatch_siblings``; pinned by
        # ``tests/engine/test_realized_dispatch_coherence.py``).
        # Positional insert right after the parent (NOT append + remove).
        for _model, solves in self.model_solve.items():
            if parent in solves and sibling not in solves:
                solves.insert(solves.index(parent) + 1, sibling)
        SolveConfig.derive_realization_solve(self, parent, sibling)
        # W4c — record the explicit sibling -> parent mapping so the
        # native-run post-pass can project each stochastic parameter onto
        # the parent's realized branch (see ``_run_model`` step 3.6).
        # Using this map (not a ``__realized_dispatch`` name-parse) keeps
        # the sibling identification robust.
        self.realized_dispatch_parent[sibling] = parent

    def derive_realization_solve(self, parent: str, sibling: str) -> None:
        """Give the realization solve *sibling* of the single solve *parent* its per-solve settings
        (:meth:`derive_solve`): every field of the parent except :data:`REALIZATION_SOLVE_DROPS`, a ``single_solve``
        with the parent's periods from its first to its last realized period (:meth:`realization_window`) and the
        parent's realized periods among them: it dispatches no look-ahead period with the realized data (item 255).
        The engine adds no realization solve to a rolling solve: each roll of a rolling ``within_solve`` solve is its
        own realization roll (``_realization_tail``).

        Applied through :meth:`spawn_realized_dispatch_sibling` to the run's one SolveConfig, where the ``run()``
        closure also reads each solve's solver and scaling: the sibling runs on its parent's solver,
        ``solver_arguments``, ``solver_mip_gap`` and ``scaling``."""
        # Only the committed periods: a look-ahead period dispatched with the realized data would let the committed
        # periods' operation (storage) use information the stochastic solve did not have (item 255).  The
        # realization of an investment solve starts at its reveal: the periods before it are the parent's.
        timesets, years = SolveConfig.realization_window(self, parent)
        window = {str(p) for p, _ts in timesets}
        overrides: dict[str, Any] = {
            "solve_modes": "single_solve",
            "realized_periods": [t for t in copy.deepcopy(self.realized_periods.get(parent, []))
                                 if str(t[1]) in window],
            "timesets_used_by_solves": timesets,
            "solve_period_years_represented": years,
        }
        SolveConfig.derive_solve(self, parent, sibling, overrides=overrides, drops=REALIZATION_SOLVE_DROPS)

    def realization_window(self, parent: str) -> "tuple[list, list]":
        """The ``timesets_used_by_solves`` and ``solve_period_years_represented`` entries of the realization solve
        of the single solve *parent*: the parent's entries from its first to its last realized period, in the
        parent's order (item 255: the realization dispatches the committed periods, not the look-ahead).  For an
        investment solve (:func:`is_investment_solve`) the window starts at the later of its first realized period
        and its reveal period (:meth:`reveal_period`): the investment solve realizes the operations before the
        reveal itself, so its realization does not dispatch them again, and starts from the storage they end with
        (``RealizedTimeline.state_at``).

        A period the parent does not realize between two it realizes is dispatched too, so storage runs through
        it as in the parent, but not reported: the realization solve's ``realized_periods`` are the parent's in the
        window.  It lies before the last committed period, so dispatching it with the realized data uses no later
        actuals.
        """
        realized = {str(t[1]) for t in (getattr(self, "realized_periods", None) or {}).get(parent, [])}
        timesets = (getattr(self, "timesets_used_by_solves", None) or {}).get(parent, [])
        order = list(dict.fromkeys(str(p) for p, _ts in timesets))
        positions = [i for i, p in enumerate(order) if p in realized]
        if positions and is_investment_solve(self, parent):
            reveal = SolveConfig.reveal_period(self, parent)
            if reveal in order:
                positions = [i for i in positions if i >= order.index(reveal)]
        span = set(order[positions[0]:positions[-1] + 1]) if positions else set()
        return ([copy.deepcopy(row) for row in timesets if str(row[0]) in span],
                [copy.deepcopy(row) for row in
                 (getattr(self, "solve_period_years_represented", None) or {}).get(parent, [])
                 if str(row[0]) in span])

    def realization_reader_values(self, parent: str) -> dict[str, Any]:
        """The ``solve`` parameter values the reader gives the realization solve of the single solve *parent*
        instead of the parent's, for ``SpineDbReader.register_derived_solve(replace=...)``: ``period_timeset`` and
        ``years_represented`` of its first to last realized period (:meth:`realization_window`), as maps with the
        index name ``period`` (as :meth:`copy_reader_values`)."""
        timesets, years = SolveConfig.realization_window(self, parent)
        return {
            "period_timeset": period_map([(p, str(ts)) for p, ts in timesets]),
            "years_represented": period_map([(p, float(y)) for p, y in years]),
        }

    def solver_config_for(self, solve_name: str) -> SolverConfig:
        """The solver configuration *solve_name* runs with (HiGHS defaults when the solve sets none).

        Raises when ``solver_configs`` and ``solver_settings.solvers`` name different solvers: a solve made from
        another one (a 2-D period map, a realization solve) that lost its solver configuration would otherwise
        run on HiGHS without a word, as before item 240."""
        config = self.solver_configs.get(solve_name, SolverConfig())
        named = self.solver_settings.solvers.get(solve_name, "highs")
        if named != config.name:
            raise RuntimeError(
                f"Solve {solve_name!r}: its solver is {named!r}, but its solver configuration says "
                f"{config.name!r}. This is a FlexTool bug (a solve made from another one lost its solver "
                "settings); please report it."
            )
        return config

    def register_realization_solve(self, realization_solve: str, parent: str) -> None:
        """Register the author-declared *realization_solve* as the realization solve of *parent*.

        The solve keeps its authored configuration; registering it gives it the same treatment as an
        engine-spawned sibling: it takes its parent's handoff (the investments), the stochastic parameters
        projected onto the parent's realized branch, and the parent's realized window through a silent last-wins.
        """
        self.realized_dispatch_parent[realization_solve] = parent

    def periods_to_tuples(self, data: InputData, par: str) -> defaultdict:
        """Read a period-list parameter of ``solve`` as ``{solve: [(p, p), ...]}`` (an Array of periods, in order).

        A 2-D map ``{outer: {period: ...}}`` is recorded in ``_split_records`` (``{outer: [period, ...]}``; the inner
        values do not matter) for :meth:`_split_2d_period_maps`, which runs after every parameter is read; the
        database solve gets no entry of its own.  An outer key without a period (null or an empty map) has no value.
        """
        result_dict: defaultdict = defaultdict(list)
        for solve, value in given_values(data, "solve", par).items():
            if isinstance(value, ArrayValue):
                result_dict[solve] = [(period, period) for period in value.values]
                continue
            if not isinstance(value, MapValue):
                raise FlexToolConfigError(f"solve '{solve}': {par} is a single value; it takes an array of periods.")
            entries: dict = {}
            for outer, inner in zip(value.indexes, value.values, strict=True):
                if inner is None:
                    continue
                if not isinstance(inner, MapValue):
                    raise FlexToolConfigError(
                        f"solve '{solve}': {par} mixes a 2-D map with plain values (entry "
                        f"'{outer}'). It takes an array of periods, or a 2-D map whose first column names "
                        "the solve and whose second column lists its periods."
                    )
                if inner.indexes:
                    entries[outer] = inner.indexes
            if entries:
                self._split_records.setdefault(solve, {})[par] = entries
        return result_dict


def apply_deterministic_realization(cfg) -> None:
    """Make each solve with ``stochastic_branches`` that runs ``deterministic`` a deterministic solve.

    The forecasts, ``invest_solve_branching_method`` and the realization solve are ignored: the solve's
    ``stochastic_branches`` rows move to ``SolveConfig.deterministic_branches`` (the solve then reads only its
    ``realized: yes`` branch, flattened into one timeline, ``native_run_model`` step 3.7), and
    ``SolveConfig.invest_branching_method_for`` reads it as ``operations_only``.  A dispatch solve runs
    ``deterministic`` when its method is blank, absent or ``deterministic``, with one warning W-0593 per database solve (a solve of a 2-D period map is named
    by the solve the user wrote).  An investment solve (:func:`is_investment_solve`) never does: it does not read
    the method and solves its forecasts.  Raises :class:`FlexToolConfigError` naming the solve when no
    row says ``realized: yes`` (the same exact match as the stochastic pass), or when the ``realized: yes``
    rows name more than one branch (one realized series per solve, as for ``within_solve``).  Only a blank,
    absent or ``deterministic`` value counts; an unknown value is left for ``_dispatch_realization_raw_guard``.
    A market design's own ``stochastic_branches`` are dropped (it is not solved; its stages read theirs).  Over
    the solves the model runs (``SolveConfig.solves_in_run``, after the 2-D map split)."""
    from flextool import run_warnings

    warned: set[str] = set()
    for s in cfg.solves_in_run():
        rows = cfg.stochastic_branches.get(s) or []
        raw = cfg.dispatch_realization_method.get(s)
        # A realization solve has no rows here (engine-spawned ones drop stochastic_branches, an author-declared
        # one is deterministic; a realization roll's forecasts come from its plan), so it is never made
        # deterministic.
        method = str("" if raw is None else raw).strip().lower()
        name = cfg.map2d_duplicate_of.get(s, (s,))[0]
        if cfg.solve_modes.get(s) == MARKET_DESIGN:
            # A market design is not solved itself: its stages read their own branches, so its own are not read
            # (an upgraded separate_dispatch solve keeps them).
            cfg.stochastic_branches.pop(s, None)
            continue
        if is_investment_solve(cfg, s):
            continue
        if not rows or method not in ("", "deterministic"):
            continue
        realized = list(dict.fromkeys(row[1] for row in rows if len(row) > 3 and row[3] == "yes"))
        if not realized:
            raise FlexToolConfigError(
                f"Solve '{name}' has stochastic_branches and dispatch_realization_method deterministic (the "
                "default of a dispatch solve since FlexTool 4.7.0), "
                "but no branch with realized: yes. Mark the branch that holds "
                "the realized data with realized: yes, or set dispatch_realization_method within_solve to "
                "solve the forecasts.")
        if len(realized) > 1:
            raise FlexToolConfigError(
                f"Solve '{name}' has stochastic_branches and dispatch_realization_method deterministic, and its "
                f"realized: yes rows name different branches: {', '.join(repr(str(b)) for b in realized)}. "
                "A deterministic solve reads one realized series: name the same branch in every realized: yes "
                "row. Check stochastic_branches.")
        cfg.deterministic_branches[s] = cfg.stochastic_branches.pop(s)
        if name not in warned:
            warned.add(name)
            run_warnings.warn("W-0593", solve=name)


__all__ = [
    "SolverConfig",
    "SolverSettings",
    "SolveConfig",
    "register_solve_copies",
]
