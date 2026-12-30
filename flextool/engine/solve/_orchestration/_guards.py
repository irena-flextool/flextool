"""Loud-and-early guards of the solve chain: the invest-branching and dispatch-realization methods, the rolling
stochastic nesting errors, the realization solves of stochastic solves, the Benders handoff guard and the storage
prices of whole-unit decisions."""
from __future__ import annotations

import re
from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.engine.preprocess.flex_data._handoff_storage import priced_storages


def _invest_branching_raw_guard(solve_cfg, base_name: str) -> None:
    """Refuse an unrecognised authored ``solve.invest_solve_branching_method``.

    Reads the RAW authored value: :meth:`SolveConfig.invest_branching_method_for` reads an unknown value (a typo)
    as ``operations_only``, so the check inspects the raw dict.  Blank / absent pass.  Where the value may be set
    (investment solves with ``stochastic_branches``) is checked by :meth:`SolveConfig.check_invest_branching`.
    """
    from flextool.engine.input._solve_config import INVEST_SOLVE_BRANCHING_METHODS

    raw = (getattr(solve_cfg, "invest_solve_branching_method", None) or {}).get(base_name)
    if raw is None:
        return
    val = str(raw).strip().lower()
    if val and val not in INVEST_SOLVE_BRANCHING_METHODS:
        raise FlexToolConfigError(
            f"Solve '{base_name}' sets invest_solve_branching_method='{raw}', an unrecognised value. Supported: "
            + ", ".join(f"'{m}'" for m in INVEST_SOLVE_BRANCHING_METHODS) + " (the first is the default).")


def refuse_prices_of_whole_units(data, solve_cfg, base_name: str) -> None:
    """Refuse a solve that hands storage prices to the solves it contains (``storage_nested_method`` *fix_price*) and decides
    the capacity of a connection in whole units: a MIP has no prices.  *data* is the FlexData of the solve."""
    from flextool.engine.model._whole_units import deciding
    from flextool.engine.model.core._storage_windows import _storage_names

    below = solve_cfg.contains_solves.get(base_name) or []
    below = [below] if isinstance(below, str) else list(below)
    if data.relax_whole_units or not below or not solve_cfg.plans_to_lower_solve_periods.get(base_name):
        return
    storages = _storage_names(data, priced_storages(data.node__storage_nested_method))
    connections = sorted(deciding(data))
    if storages and connections:
        raise FlexToolConfigError(
            f"The solve '{base_name}' hands the price of stored energy to {_quoted('solve', below)} (storage_nested_method "
            f"fix_price of {_quoted('storage', storages)}), but it decides the capacity of {_quoted('connection', connections)} in "
            "whole units (capacity_integrality_method integer), and an integer problem has no prices. Use the "
            f"storage_nested_method fix_quantity or fix_usage, or leave the whole units out of '{base_name}' "
            "(reduce_network_detail_method whole_units; it can then decide any size), or use capacity_integrality_method linear.")


def _quoted(what: str, names: list[str]) -> str:
    return f"{what}{'s' if len(names) > 1 else ''} " + ", ".join(f"'{name}'" for name in names)


def _rolling_containing_error(solve: str) -> FlexToolConfigError:
    """A rolling stochastic solve that contains other solves cannot have its jumps realized (4.7.0)."""
    return FlexToolConfigError(
        f"Solve '{solve}' is a rolling stochastic solve that contains other solves (contains_solves). FlexTool "
        "4.7.0 cannot yet realize the jumps of a rolling stochastic solve that contains other solves. Move the "
        "solves it contains out of its contains_solves, or remove its realized: yes branch."
    )


def _rolling_nested_error(solve: str) -> FlexToolConfigError:
    """A rolling stochastic solve nested in another solve cannot have its jumps realized (4.7.0)."""
    return FlexToolConfigError(
        f"Solve '{solve}' is a rolling stochastic solve nested inside another solve's contains_solves. FlexTool "
        "4.7.0 cannot yet realize the jumps of a nested rolling stochastic solve. Make it a top-level solve, or "
        "remove its realized: yes branch."
    )


def _dispatch_realization_raw_guard(solve_cfg, base_name: str) -> None:
    """Validate an authored ``dispatch_realization_method``: ``deterministic`` (the shipped default: a solve with
    ``stochastic_branches`` reads only its ``realized: yes`` branch, ``apply_deterministic_realization``)
    or ``within_solve``.  (``separate_dispatch`` is a two-stage market design since data version 88, which the
    upgrade writes.)

    The guard reads the RAW authored value rather than the resolver's output:
    :meth:`SolveConfig.dispatch_realization_method_for` silently collapses any UNRECOGNISED value (a typo) to
    ``'deterministic'``, so an authoring-time check must inspect the raw dict.  Blank / absent tolerate-as-default.
    """
    raw = solve_cfg.dispatch_realization_method.get(base_name)
    if raw is None:
        return
    if str(raw).strip().lower() in ("", "deterministic", "within_solve"):
        return
    raise FlexToolConfigError(
        f"Solve '{base_name}' sets dispatch_realization_method='{raw}' — "
        f"unrecognised value.  Supported: 'deterministic' (default) and 'within_solve'."
    )


def _spawn_realized_dispatch_siblings(
    solve_cfg, cascade_db_reader, logger, timeline_cfg=None,
) -> None:
    """Register the realization solve of every stochastic top-level solve
    that needs one (``solve._realization``).

    * a solve followed in ``model.solves`` by an author-declared
      realization solve (``configured_realization_solve``) has that solve
      registered (``SolveConfig.register_realization_solve``);
    * otherwise a single_solve whose ``realized: yes``
      designation reaches its committed window
      (``designation_reaches_committed_window``) gets the sibling too, unless
      every forecast invests on its own there (``invest_solve_branching_method``
      ``investments_at_reveal_period``): under ``operations_only`` and
      ``investments_after_reveal_period`` the realized investments are one
      decision of every forecast, which the sibling keeps.  A designated
      solve that contains solves, or is nested in another solve, raises.
      A rolling ``within_solve`` solve gets no realization solve: each of its
      rolls is a realization roll (``_realization_tail``).

    ════════════════════════════════════════════════════════════════════
    REALIZED-DISPATCH FEATURE MAP (the single anchor for all touch-points)
    ════════════════════════════════════════════════════════════════════
    The engine-added realization solve (spec ``stochastics_reassessment.md``
    §B/§H; slices W4a-W4d; its ``separate_dispatch`` trigger became a market
    design in data version 88) is split across these pieces — THIS function is
    the entry point that ties them together:

    * schema (W4a): ``solve.dispatch_realization_method`` {within_solve,
      deterministic (v83, no realization solve: the solve reads its realized
      branch, ``apply_deterministic_realization``)}, accessor
      ``SolveConfig.dispatch_realization_method_for``.
    * validation: ``_dispatch_realization_raw_guard`` (both wired sites).
    * registration (W4b): THIS function → for each eligible parent, a DUAL
      in-memory registration of the sibling ``<parent>__realized_dispatch``:
        - ``SpineDbReader.register_derived_solve`` — clones every RAW Spine
          param of the parent except
          ``SpineDbReader.REALIZATION_SOLVE_DROPPED_PARAMS``, so the sibling
          takes the full override path (``_solve_in_spine`` True);
        - ``SolveConfig.spawn_realized_dispatch_sibling`` — inserts the
          sibling after the parent in ``model_solve`` and derives its
          SolveConfig fields (``derive_realization_solve``: every field
          except ``_solve_config.REALIZATION_SOLVE_DROPS``); records the
          authoritative ``SolveConfig.realized_dispatch_parent[sibling] =
          parent``.
      ►► DUAL-DEFINITION INVARIANT: the reader's drop list and the
         SolveConfig drop list describe the SAME sibling config in two
         vocabularies. They MUST stay aligned — pinned by
         ``tests/engine/test_realized_dispatch_coherence.py``.
    * projection (W4c): ``_run_model`` step 3.6 reads
      ``realized_dispatch_parent`` and projects each stochastic param onto
      the parent's realized branch (``project_realized_branch_time_branch_rows``).
    * weighting (W4d): the parent's realized OPERATIONAL weight — keyed off
      the parent's ``dispatch_realization_method`` — is de-scenario'd in the
      ``pdt`` producers; reuse ``realized_dispatch_parent`` / the existing
      per-solve channel, do NOT add a parallel sibling-detection.
    ════════════════════════════════════════════════════════════════════

    Called ONCE from :func:`_drive_cascade` (after ``cascade_db_reader``
    is built, BEFORE ``native_run_model``).  For each eligible parent it
    performs a two-part in-memory registration so the sibling takes the FULL
    override path — indistinguishable from W8.1's author-declared
    dispatch solve:

    1. ``cascade_db_reader.register_derived_solve(parent, sibling)`` — so
       the per-solve override chain treats the sibling as a REAL Spine
       solve (``_solve_in_spine`` → ``True``).  Without this the loader
       falls back to the synthetic ``<base>_<anchor>`` path, which
       silently drops reserves and other entity-level LP structure the
       realized dispatch must carry.
    2. ``solve_cfg.spawn_realized_dispatch_sibling(parent, sibling)`` —
       insert the sibling RIGHT AFTER its parent in ``model_solve`` (so
       it consumes the parent's committed capacity through the normal
       invest→dispatch handoff and last-wins hands it the realized
       window) and populate its per-solve config as a deterministic,
       fixed-capacity, monolithic single_solve.

    *solve_cfg* is the run's one SolveConfig (``runner.state.solve``, also the cascade's ``state.solve``, where
    the ``run()`` closure looks up each solve's solver): the sibling gets its parent's solver, solver settings
    and scaling (``SolveConfig.derive_realization_solve``), so a sibling of a Gurobi solve runs on Gurobi, not
    on HiGHS.  It authors no ``dispatch_realization_method`` (``REALIZATION_SOLVE_DROPS``), so the run()-site
    guards pass it and it spawns no sibling of its own.

    The sibling name is ``f"{parent}__realized_dispatch"`` — the DOUBLE
    underscore keeps it NON-period-like so the synthetic resolver's
    ``<base>_<anchor>`` split can never mistake the ``__realized_dispatch``
    tail for a real period anchor (correctness of the synthetic-resolver
    no-op relies on the anchor never being a real period).  A collision
    with an existing solve — in ``model_solve`` values,
    ``contains_solves`` values, or the reader's ``solve`` entities —
    raises :class:`FlexToolConfigError` naming the colliding owner.
    """
    model_solve = getattr(solve_cfg, "model_solve", {}) or {}
    top_level: set = set()
    for _solves in model_solve.values():
        top_level.update(_solves)

    # Collision sources (name → owner category).
    contains_solves = getattr(solve_cfg, "contains_solves", {}) or {}
    contained: set = set()
    for _children in contains_solves.values():
        if isinstance(_children, (list, tuple, set)):
            contained.update(_children)
        elif _children is not None:
            contained.add(_children)
    reader_solves: set = set()
    if cascade_db_reader is not None:
        try:
            _ents = cascade_db_reader.entities("solve")
            _name_col = "name" if "name" in _ents.columns else _ents.columns[0]
            reader_solves = set(_ents[_name_col].to_list())
        except Exception:  # noqa: BLE001
            reader_solves = set()

    from flextool.engine.solve import _realization, _realization_tail

    def _is_rolling(solve: str) -> bool:
        return (getattr(solve_cfg, "solve_modes", None) or {}).get(solve) == "rolling_window"

    def _add(solve: str, why: str) -> None:
        eligible.append((solve, why))

    # Spawn list: every designated solve (a ``realized: yes`` branch) without a configured realization solve.  Each
    # entry carries the reason the error messages below name.
    eligible: list[tuple[str, str]] = []
    deterministic = getattr(solve_cfg, "deterministic_branches", None) or {}
    for p in sorted(top_level):
        if p in deterministic:
            # dispatch_realization_method deterministic: the solve reads its realized branch itself, no
            # realization solve (_solve_config.apply_deterministic_realization).
            continue
        roll_method = _realization_tail.realization_roll_method(solve_cfg, p)
        if roll_method == "within_solve":
            # Each roll of a rolling within_solve solve is its own realization roll (``_realization_tail``): it
            # realizes its jump and looks ahead after it, so no realization solve is added.  (W-0635:
            # native_run_model, once the plans have passed their checks.)
            continue
        configured = _realization.configured_realization_solve(solve_cfg, p)
        if configured is not None:
            if contains_solves.get(p):
                # The solves it contains would take its handoff (a nested sub-solve takes its parent's), and the
                # realization solve would continue from the last of them, not from it.
                raise FlexToolConfigError(
                    f"Solve '{configured}' right after solve '{p}' in model.solves would realize the committed "
                    f"window of '{p}' (it is taken as a realization solve because it is deterministic, contains "
                    f"no solves, has the same solve_mode and rolling_times as '{p}', and realizes every period "
                    f"'{p}' commits inside its stochastic fan), but '{p}' contains other solves "
                    f"(contains_solves), so no solve can realize it.  Move the solves it contains out of its "
                    f"contains_solves, end its committed window before the reveal, or make '{configured}' differ "
                    f"from that rule if it is not meant as a realization solve."
                )
            solve_cfg.register_realization_solve(configured, p)
            if logger is not None:
                logger.debug(
                    "registered author-declared realization solve '%s' for "
                    "stochastic solve '%s'", configured, p,
                )
            _line = _realization.lookahead_in_configured_realization(solve_cfg, configured, p)
            if _line is not None:
                # Printed only (solve-site console convention): the logger writes to the console too.
                print(f"Warning: {_line}", flush=True)
            # A realization solve takes its parent's detail levels (so that
            # its online variables and reserve rows match those of the solve
            # it realizes): name an authored
            # value that is overridden. Printed only (solve-site console
            # convention): the logger writes to the console too.
            for _line in solve_cfg.choices_overridden(configured):
                print(f"Warning: {_line}", flush=True)
            continue
        if not _realization.designation_reaches_committed_window(solve_cfg, p):
            continue
        if solve_cfg.invest_branching_method_for(p) == "investments_at_reveal_period":
            # Every forecast invests on its own from the reveal period on: no realized investment to fix (refusal 3
            # keeps the reveal period and later out of its realized periods, so a run never gets here).
            continue
        if contains_solves.get(p) and _is_rolling(p):
            raise _rolling_containing_error(p)
        if contains_solves.get(p):
            raise FlexToolConfigError(
                f"Solve '{p}' has a realized: yes designation in "
                f"stochastic_branches whose fan reaches its committed window, "
                f"but it contains other solves (contains_solves), so no "
                f"realization solve can realize it.  Move the solves it "
                f"contains out of its contains_solves, or remove the "
                f"designation."
            )
        _add(p, "a realized: yes designation in stochastic_branches")
    for c in sorted(contained):
        # A nested solve whose investments branch is refused later, with its own message.
        if (_realization.designation_reaches_committed_window(solve_cfg, c)
                and not solve_cfg.recourse_invest(c)):
            if _is_rolling(c):
                raise _rolling_nested_error(c)
            raise FlexToolConfigError(
                f"Solve '{c}' has a realized: yes designation in "
                f"stochastic_branches whose fan reaches its committed window, "
                f"but it is nested inside another solve's contains_solves, so "
                f"no realization solve can run right after it.  Make it a "
                f"top-level solve followed by a realization solve, or remove "
                f"the designation."
            )
    if eligible and cascade_db_reader is None:
        raise FlexToolConfigError(
            "A realization solve for "
            + ", ".join(f"'{p}' ({why})" for p, why in eligible)
            + " requires the DB-backed cascade reader (run via "
            "run_chain_from_db with db_url + scenario_name); none is "
            "available, so the realized-dispatch sibling cannot be registered."
        )

    for parent, why in eligible:
        # Positive storage-pinning guard (investigation outcome).
        # The sibling DROPS ``plans_to_lower_solve_periods`` — the ONLY solve-level
        # storage mechanism it sheds (the node-level
        # ``storage_binding_method`` / ``storage_state_*`` are entity
        # parameters, preserved via the full override path, so storage
        # continuity WITHIN the monolithic single_solve is intact).  Any
        # authored ``plans_to_lower_solve_periods`` would therefore be silently
        # re-floated by the sibling — giving a DIFFERENT storage trajectory
        # than the parent pinned.  Reject CONSERVATIVELY on ANY non-empty
        # ``plans_to_lower_solve_periods`` (independent of realized-period count):
        # even a single pinned boundary is dropped, and gating on period
        # count would UNDER-fire (a single realized period with a 2-period
        # fix_storage authored still drops the pin).  No
        # ``plans_to_lower_solve_periods`` → fine: the monolithic solve links storage
        # via its own balance constraints exactly as the parent would.
        _fix_storage = getattr(solve_cfg, "plans_to_lower_solve_periods", {}) or {}
        if _fix_storage.get(parent):
            raise FlexToolConfigError(
                f"Solve '{parent}' needs an engine-added realization solve "
                f"({why}) but also authors plans_to_lower_solve_periods: the "
                f"realization solve would re-float the pinned storage "
                f"boundaries.  Clear plans_to_lower_solve_periods, or configure a "
                f"realization solve right after it in model.solves."
            )
        sibling = f"{parent}__realized_dispatch"
        if sibling in top_level or sibling in contained:
            raise FlexToolConfigError(
                f"Cannot auto-register realized-dispatch sibling "
                f"'{sibling}' for solve '{parent}': a solve named "
                f"'{sibling}' already exists in model.solves / "
                f"contains_solves."
            )
        if sibling in reader_solves:
            raise FlexToolConfigError(
                f"Cannot auto-register realized-dispatch sibling "
                f"'{sibling}' for solve '{parent}': a 'solve' entity named "
                f"'{sibling}' already exists in the database."
            )
        from flextool.engine.input._spinedb_reader import SpineDbReader
        # A single solve's realization solve reads its realized periods only
        # (the SolveConfig half: ``derive_realization_solve``).
        cascade_db_reader.register_derived_solve(
            parent, sibling, drop=SpineDbReader.REALIZATION_SOLVE_DROPPED_PARAMS,
            replace=solve_cfg.realization_reader_values(parent))
        solve_cfg.spawn_realized_dispatch_sibling(parent, sibling)
        # The sibling reuses the parent's timesets, which a solve-level
        # new_stepduration has re-pointed to the aggregated timeline: it must
        # run at the same step (aggregated data, step lengths), not on the
        # aggregated steps with unaggregated data.  The reader half clones the
        # raw ``new_stepduration`` (it is not in the drop list).
        if timeline_cfg is not None:
            parent_step = timeline_cfg.new_step_durations.get(parent)
            if parent_step is not None:
                timeline_cfg.new_step_durations[sibling] = parent_step
        reader_solves.add(sibling)
        top_level.add(sibling)
        if logger is not None:
            logger.debug(
                "registered engine-automatic realization solve '%s' for "
                "solve '%s' (%s)", sibling, parent, why,
            )
    if eligible:
        from flextool.engine.input._solve_config import SolveConfig
        siblings = [f"{parent}__realized_dispatch" for parent, _why in eligible]
        SolveConfig.check_derived_solves(solve_cfg, siblings)


def _benders_consume_guard_message(
    base_solve_name: str,
    prev_captured: str | None,
    benders_solve_names: "set[str]",
    benders_invest_handoff_names: "set[str]",
) -> str | None:
    """Loud guard for the cross-scheme handoff (v60/v62, narrowed for TIER 1).

    A Benders *investment* solve now deposits a real ``SolveHandoff``
    (``realized_cohort`` / ``realized_retire`` / ``divest_cumulative``)
    so a downstream rolling-dispatch solve can consume its invested
    capacity — that path is SUPPORTED and must NOT fire the guard.

    The guard now fires only when *base_solve_name* would consume a
    Benders predecessor that deposited **no usable investment handoff**
    — i.e. the predecessor is in *benders_solve_names* but NOT in
    *benders_invest_handoff_names* (its handoff carries no
    ``realized_cohort`` / ``divest_cumulative`` to hand forward, so the
    downstream solve would silently load nothing investy from it).

    Returns ``None`` when the situation is safe:

    * no predecessor, or the predecessor was not a Benders solve;
    * the predecessor is a roll of the *same* base solve (rolls of one
      Benders solve share its base name — not a cross-scheme consume);
    * the predecessor deposited a usable invest handoff (TIER 1 path).
    """
    if prev_captured is None or prev_captured not in benders_solve_names:
        return None
    if base_solve_name == re.sub(r"_roll_\d+$", "", prev_captured):
        return None
    if prev_captured in benders_invest_handoff_names:
        return None
    return (
        f"Solve '{base_solve_name}' follows '{prev_captured}', which ran "
        f"under decomposition=benders but produced NO invested/divested "
        f"capacity to hand forward (its handoff carries no realized_cohort "
        f"/ divest_cumulative). Consuming it would silently load nothing "
        f"from that solve. Make the downstream solve benders too, order "
        f"the chain so the Benders solve is terminal, or ensure the "
        f"Benders solve actually invests."
    )
