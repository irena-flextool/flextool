"""Output writer adapter.

Bridges the polars-build :class:`polar_high.Solution` to the post-solve
writers in ``flextool.process_outputs``.  Feeds them the live
``highspy.Highs`` instance the polars LP just produced + the work
folder so they read the support CSVs (``p_step_duration.csv``,
``entity_block.csv``, …) emitted by ``FlexToolRunner.write_input`` /
``preprocessing_solve_time``.

Variable-name reconciliation: the polars LP carries
``v_invest_p[<entity>,<period>]`` / ``v_invest_n[…]`` /
``v_divest_p[…]`` / ``v_divest_n[…]`` whereas the extractor expects
unified ``v_invest[…]`` / ``v_divest[…]``.  We resolve in-place by
renaming the live HiGHS column names BEFORE delegating;
``passColName`` accepts a post-solve update.  The rename is a no-op
for variables already named correctly.

``v_ramp_up`` / ``v_ramp_down`` exist only with a ramp cost — without
one the extractor handles "no matching columns" gracefully by emitting an
empty-but-well-shaped parquet (see
``read_highs_solution.extract_variable``'s ``if not seen_cols``
fallback).

The carry-forward dependency is the support CSV cluster
(``p_step_duration.csv``, ``entity_block.csv``, …) read by
``handoff_writers._load_*``.  Δ.2-Δ.10 retire those one cluster at a
time; Δ.1's job is to consume them via the writers, not to replace.

``periods_already_emitted`` carrier
-----------------------------------
``handoff_writers._bump_period_capacity`` accumulates this set on disk
into ``solve_data/period_capacity.csv``.  Δ.1 removed the in-memory
mirror that previously lived on :class:`SolveHandoff` and put it
where it belongs — :class:`OutputWriterState`, this module's
per-cascade scratch carrier.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from polar_high import Solution

    from flextool.engine.solve._handoff import SolveHandoff
    from flextool.engine.preprocess.flex_data import FlexData

_logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Per-cascade writer state
# ---------------------------------------------------------------------------


@dataclass
class OutputWriterState:
    """Cross-solve carrier for the output writer.

    Δ.1 placement: ``periods_already_emitted`` was previously a field on
    :class:`SolveHandoff` (and is still populated there for backward
    compatibility — Δ.2-Δ.10 will retire that mirror).  The canonical
    in-memory location for new consumers is this writer-owned state.

    The set is bumped after each successful adapter call by reading
    back the file ``handoff_writers._bump_period_capacity`` just
    overwrote; that's the same source of truth flextool uses.

    Other writer-level scratch state (e.g. solve_progress.csv append
    pointers if ever ported) belongs here too.

    Item 163 (c24) added the fields below: the handoff-mirror
    writers in ``process_outputs/handoff_writers.py`` no longer read
    their own previous CSV back from disk (the sub-solve's work folder
    is never read on the output path) — when ``prior_handoff`` doesn't
    carry the value they need (typically the first solve), they fall
    back to what the PREVIOUS call of the same writer, within this same
    cascade, stashed here.

    * ``divested`` — :func:`handoff_writers.write_p_entity_divested`'s
      ``{entity: cumulative_divested}`` from its last call.
    * ``mirrors_written`` — basenames (``handoff_writers.MIRROR_FILES``)
      the "preserve prior content when this solve has nothing new"
      writers have already written at least once this cascade; replaces
      the old ``out_path.exists()`` disk check, which a reused work
      folder (or a leftover file from an earlier run) made unreliable.
    """

    # Per-period bare-set; periods accumulated by ``_bump_period_capacity``
    # across the cascade.  Empty initially; grows monotonically.
    periods_already_emitted: set[str] = field(default_factory=set)
    # Item 163 — handoff-mirror writer scratch (see the class docstring).
    divested: dict[str, float] = field(default_factory=dict)
    mirrors_written: set[str] = field(default_factory=set)


# ---------------------------------------------------------------------------
# LP names when the solve kept them out of HiGHS
# ---------------------------------------------------------------------------


class _NamedHighsView:
    """The live ``highspy.Highs`` with its LP names served from Python.

    The in-process solve keeps the column / row names out of HiGHS unless a
    HiGHS option writes a file that carries them (polar-high
    ``highs_names="auto"``; ``Solution.highs_names_passed`` is then
    ``False``).  HiGHS then reports no names, but the output extractors
    read them through ``allVariableNames()`` and ``getLp().row_names_``.
    This view answers those two from ``Solution.col_names`` /
    ``row_names`` (position-aligned with the LP) and forwards every other
    attribute to the instance.  ``getLp()`` returns only ``row_names_``,
    which also avoids HiGHS' full post-solve LP copy.

    Row names match what HiGHS holds when the names are passed: an unnamed
    row (``None`` / ``""``) is ``row_<i>``.  ``passColName`` /
    ``passRowName`` rename on the Solution lists, and on HiGHS too once the
    names are there.
    """

    class _LpNames:
        __slots__ = ("row_names_",)

        def __init__(self, row_names: list[str]):
            self.row_names_ = row_names

    def __init__(self, highs: object, sol: "Solution"):
        self._highs = highs
        self._sol = sol
        self._lp_names: _NamedHighsView._LpNames | None = None

    def __getattr__(self, name: str) -> object:
        return getattr(self._highs, name)

    def allVariableNames(self) -> list[str]:
        return self._sol.col_names

    def getLp(self) -> "_NamedHighsView._LpNames":
        if self._lp_names is None:
            self._lp_names = self._LpNames(
                [n if n else f"row_{i}" for i, n in enumerate(self._sol.row_names)]
            )
        return self._lp_names

    def passColName(self, col_id: int, name: str) -> None:
        self._sol.col_names[col_id] = name
        if getattr(self._sol, "highs_names_passed", True):
            self._highs.passColName(col_id, name)

    def passRowName(self, row_id: int, name: str) -> None:
        self._sol.row_names[row_id] = name
        if self._lp_names is not None:
            self._lp_names.row_names_[row_id] = name if name else f"row_{row_id}"
        if getattr(self._sol, "highs_names_passed", True):
            self._highs.passRowName(row_id, name)


def highs_with_names(sol: "Solution") -> object:
    """``sol.highs`` as the output extractors should see it: the instance
    itself when it holds the LP names (or is the cold-path shim), else a
    :class:`_NamedHighsView` over it."""
    h = getattr(sol, "highs", None)
    if h is None or getattr(sol, "highs_names_passed", True):
        return h
    return _NamedHighsView(h, sol)


# ---------------------------------------------------------------------------
# Variable-name reconciliation
# ---------------------------------------------------------------------------


# Map from polars-LP variable name (in ``Solution._vars``) to the
# flextool-writer variable name (the prefix the extractor's regex
# expects).  Entries with identical source/target are no-ops; we list
# them only for clarity.
_VAR_RENAME: dict[str, str] = {
    "v_invest_p": "v_invest",
    "v_invest_n": "v_invest",
    "v_divest_p": "v_divest",
    "v_divest_n": "v_divest",
}


def _rename_invest_columns(sol: "Solution", h: object | None = None) -> None:
    """Rename ``v_invest_p`` / ``v_invest_n`` / ``v_divest_*`` columns
    in-place on the live HiGHS instance to the unified flextool names.

    The polars LP splits each invest/divest decision into two
    non-negative columns (process-side and node-side); flextool's
    writers expect a single ``v_invest[<entity>,<period>]`` /
    ``v_divest[<entity>,<period>]`` family.  Since the entity sets for
    ``_p`` and ``_n`` are disjoint (one is process-only, the other
    node-only, by construction in
    ``flextool/engine/model/core/``), the union of the renamed
    columns is itself a well-formed ``v_invest`` family.

    ``passColName`` is invoked per column-id derived from the polars
    Var's ``frame["col_id"]``.  This is O(n_cols_to_rename) — typically
    < 1000 for realistic cases.  No-op if ``sol.highs is None``.  ``h`` is
    the instance to rename on (default ``sol.highs``; the writer passes its
    :class:`_NamedHighsView` when the names were kept out of HiGHS).
    """
    if h is None:
        h = getattr(sol, "highs", None)
    if h is None:
        return  # Solution synthesized outside a real solve — adapter
                # caller is responsible for ensuring this doesn't happen
                # on the cascade path.

    for src_name, dst_name in _VAR_RENAME.items():
        if src_name not in sol._vars:
            continue
        v = sol._vars[src_name]
        if not v.dims:
            continue
        # Build the destination col-name strings — same bracket payload,
        # just a different prefix.  We reuse the existing col_names list
        # we already computed at solve time (sol.col_names) to avoid
        # re-rendering them; the only diff is the prefix.
        ids = v.frame["col_id"].to_numpy().tolist()
        for cid in ids:
            old_name = sol.col_names[cid]
            # old_name is "v_invest_p[entity,period]" — replace the
            # prefix only, keep the bracketed payload verbatim.
            assert old_name is not None and old_name.startswith(src_name + "[")
            new_name = dst_name + old_name[len(src_name):]
            h.passColName(cid, new_name)
            # Mirror onto the Solution's name array so downstream
            # consumers that look at ``sol.col_names`` (e.g. tests) see
            # the unified name too.
            sol.col_names[cid] = new_name


def _restore_space_mangled_names(sol: "Solution") -> None:
    """Restore original entity names that HiGHS' solution-file writer
    mangled (spaces → underscores) on the live in-process LP.

    ``writeSolution`` (triggered by ``write_solution_to_file``) rewrites
    every space in the LP's column/row names to an underscore, in place,
    and the output extractors read those mutated names back via
    ``allVariableNames()`` / ``getLp().row_names_``.  :class:`Solution`
    keeps the un-mangled originals in ``col_names`` / ``row_names``
    (rendered from the polars Var frames, position-aligned with the LP),
    so we re-pass the ones that contain a space.

    HiGHS mangles *only* the space character — tabs, slashes, commas,
    quotes and brackets survive verbatim — so a ``' ' in name`` test
    covers exactly the affected names.  Models with no spaces do zero
    ``passColName`` / ``passRowName`` calls, keeping byte-parity for
    every existing fixture.  Gated on ``passRowName`` so it runs only for
    a real ``highspy.Highs`` (the cold-path ``_SolHighsShim`` never
    mangles names and exposes no such method).
    """
    h = getattr(sol, "highs", None)
    if h is None or not hasattr(h, "passRowName"):
        return  # cold/subprocess shim (immune) or no live solver
    if not getattr(sol, "highs_names_passed", True):
        return  # names never reached HiGHS, so nothing was mangled

    col_names = getattr(sol, "col_names", None)
    if col_names is not None:
        for cid, name in enumerate(col_names):
            if name is not None and " " in name:
                h.passColName(cid, name)

    row_names = getattr(sol, "row_names", None)
    if row_names is not None:
        for rid, name in enumerate(row_names):
            if name is not None and " " in name:
                h.passRowName(rid, name)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def _tiebreak_cost(sol: "Solution", flex_data) -> float:
    """The loss-of-load sharing tie-break in the objective of ``sol`` (``model._loss_of_load_share.tiebreak_cost``);
    0 without the data to compute it (a failure is logged: the objective written then includes it)."""
    if flex_data is None:
        return 0.0
    from flextool.engine.model._loss_of_load_share import tiebreak_cost

    try:
        return tiebreak_cost(sol, flex_data)
    except Exception as exc:  # noqa: BLE001
        _logger.error("loss-of-load sharing tie-break not computed: %s", exc)
        return 0.0


def write_outputs_for_solve(
    sol: "Solution",
    *,
    work_folder: Path | str,
    solve_name: str,
    prior_handoff: "SolveHandoff | None" = None,
    writer_state: "OutputWriterState | None" = None,
    flex_data: "FlexData | None" = None,
    is_first_solve: bool | None = None,
    scale_the_objective: float | None = None,
    provider: "object | None" = None,
    csv_dump: bool = False,
    horizon_cstr_keys: "list | None" = None,
) -> None:
    """Adapter — emit TIER A artefacts for one cascade sub-solve.

    Calls flextool's ``process_outputs.read_highs_solution.write_all_variables``
    (~30 variable parquets to ``output_raw/``) and
    ``process_outputs.handoff_writers.write_all_handoffs`` (handoff
    CSVs in ``output_raw/``) using the live HiGHS
    instance carried on :class:`Solution`.  The writers consume the
    support CSVs in ``solve_data/`` that flextool's preprocessing has
    already produced — Δ.1's carry-forward dependency.

    ``writer_state`` (optional) accumulates cross-solve scratch
    (``periods_already_emitted``).  When present, the set is updated
    from the freshly-bumped ``solve_data/period_capacity.csv``.

    No-ops gracefully when ``sol.highs is None`` (no live solver
    instance available — typically a synthesized Solution in a unit
    test); callers should pass solutions from a real
    :func:`polar_high.Problem.solve` call.  Post task #15 every cold
    solve (HiGHS and commercial) goes through
    :func:`flextool.engine.solve._subprocess_solve.solve_via_subprocess`,
    which always returns a Solution with a populated ``highs`` instance
    read back from the MPS — so the None branch is only hit by unit
    tests that synthesize Solutions by hand.

    ``horizon_cstr_keys`` is the build-time constraint-key snapshot
    (:func:`flextool.engine.output._horizon_dump.snapshot_cstr_keys`) the
    raw horizon dump needs; the dump runs only under
    ``model.output_horizon``.
    """
    h = getattr(sol, "highs", None)
    if h is None:
        _logger.warning(
            "write_outputs_for_solve: Solution carries no live HiGHS "
            "instance (sol.highs is None); skipping output emission for "
            "solve '%s'", solve_name,
        )
        return

    work_folder = Path(work_folder)
    output_dir = work_folder / "output_raw"
    output_dir.mkdir(parents=True, exist_ok=True)

    # LP names: from HiGHS when the solve passed them, else from the
    # Solution's Python lists through a view (see _NamedHighsView).
    h = highs_with_names(sol)

    # Variable-name shim — flextool's writers see ``v_invest[…]`` /
    # ``v_divest[…]`` after this call.  In-place mutation on the live
    # HiGHS (or the Solution's name list); safe because the Solution is
    # read-only post-solve and the adapter consumes it once.
    _rename_invest_columns(sol, h)

    # Undo HiGHS' space→underscore name mangling.  When the in-process
    # solve writes a solution file (``write_solution_to_file=true`` — no
    # longer in highs.opt, whose layer drops it, but still honoured when a
    # user requests it via the solve's ``solver_arguments`` (``solution_file``
    # a plain name there, in the solve's work folder) or the CLI;
    # see _solver_dispatch._drop_solution_file_options), HiGHS'
    # ``writeSolution`` permanently rewrites
    # spaces to underscores in the live LP's column/row names (it happens
    # for every solution style — the GLPSOL/pretty writers are whitespace-
    # delimited).  The output extractors below read ``h.allVariableNames()``
    # / ``h.getLp().row_names_`` from that same mutated LP, so any entity
    # whose name contains a space (e.g. a node "AY. ATHANASIOS") comes back
    # with an underscore and no longer joins against ``flex_data``'s
    # original names — a KeyError in calc_capacity_flows / silently-empty
    # dual columns.  ``Solution.col_names`` / ``.row_names`` are rendered
    # from the polars Var frames (never round-tripped through the mangling
    # writer), so they are the authoritative, position-aligned originals;
    # restore them onto the live HiGHS.  The cold/subprocess path is immune
    # by construction (generic MPS names, index-mapped back — see
    # _subprocess_solve) and its shim exposes no ``passRowName``, so gate
    # on that to run only for the real in-process ``highspy.Highs``.
    _restore_space_mangled_names(sol)

    # ``scale_the_objective`` — the polars LP now applies the resolved
    # per-solve ``scale_the_objective`` at LP construction (engine/
    # scaling.py auto-apply, commits 19aca81b / 2682cea1 / 4c3b49ca /
    # 8bac7d70).  ``_orchestration._steps._write_scale_csv`` already
    # writes ``solve_data/scale_the_objective.csv`` with the effective
    # value before this adapter runs; the downstream writers' multiplier
    # (``_resolve_inv_scale_the_objective``) then un-scales objective /
    # dual values back to user-facing units.  An earlier shim here
    # forced the CSV to ``value=1.0`` from the era when the polars LP
    # did NOT scale — that override is now destructive (it canceled
    # the un-scale, leaving ``v_obj`` at the LP-internal magnitude
    # ~1e6× too small).  Removed: trust the upstream CSV.

    # Late imports — keep the adapter's import surface narrow for the
    # 99% of callers that never instantiate it.
    from flextool.process_outputs.read_highs_solution import (
        _actual_solve_name,
        write_all_variables,
    )
    from flextool.process_outputs.handoff_writers import write_all_handoffs

    # Some scenarios use a "complete-solve" name distinct from the
    # roll/solve-current name written into solve_data/ CSVs.  Mirror
    # solver_runner._run_highs_or_cplex's resolution.
    roll_name = _actual_solve_name(solve_name, provider=provider)

    # Multi-solve output union — record this sub-solve in the creation-
    # order manifest (``output_raw/_solve_order.txt``).  The per-roll
    # variable / param / set parquet readers concat in this order so the
    # ``drop_levels`` ``keep='last'`` dedup picks the same realizing roll
    # the in-memory oracle does.  Authoritative on the default
    # ``keep_solutions=False`` flow, where ``solve__p_entity_pre_existing
    # .csv`` is absent (so ``load_solve_order`` would otherwise fall back
    # to filesystem glob order and mis-pick the realizing solve label).
    try:
        from flextool.process_outputs.solve_order import append_solve_order

        append_solve_order(output_dir, roll_name)
    except Exception as exc:  # noqa: BLE001
        _logger.warning(
            "append_solve_order failed for solve '%s': %s", solve_name, exc,
        )

    # The features this sub-solve left out (reduce_*_detail_method, set by the cascade on its reduced data), whole
    # or for some entities only: the outputs leave their cells empty in its steps (process_outputs.reduced_cells).
    _left_out = getattr(flex_data, "reduced_output_features", None)
    _left_out_of = getattr(flex_data, "reduced_output_entities", None)
    if _left_out or _left_out_of:
        from flextool.process_outputs.reduced_cells import write_reduced_marker

        write_reduced_marker(Path(output_dir), roll_name, list(_left_out or ()), _left_out_of)

    # Raw horizon dump (``model.output_horizon``, developer debug flag):
    # every LP variable and constraint over all rows, as raw solver values,
    # one part per family under ``output_raw/horizon/``.  After
    # ``append_solve_order`` so the part's sequence number is this
    # sub-solve's manifest position.  A failed dump is logged at ERROR and
    # does not stop the normal outputs.
    from flextool.engine.output._horizon_dump import (
        output_horizon_enabled,
        write_horizon_parts,
    )
    if output_horizon_enabled(work_folder, provider=provider):
        try:
            write_horizon_parts(
                sol, horizon_cstr_keys,
                work_folder=work_folder,
                solve_name=solve_name,
                roll_name=roll_name,
                scale_the_objective=scale_the_objective,
                provider=provider,
            )
        except Exception as exc:  # noqa: BLE001
            _logger.error(
                "raw horizon dump failed for solve '%s': %s", solve_name, exc,
            )

    sd = work_folder / "solve_data"
    realized_dispatch_csv = sd / "realized_dispatch.csv"
    realized_periods_csv = sd / "realized_invest_periods_of_current_solve.csv"

    # Provider-only existence check.  Post-Step-2 the cascade has one
    # data pathway; the on-disk CSVs are debug dumps, never an input.
    def _provider_has_frame(name: str) -> bool:
        return provider is not None and provider.has(name)
    try:
        write_all_variables(
            h,
            solve_name=roll_name,
            output_dir=output_dir,
            realized_dispatch_csv=(
                realized_dispatch_csv
                if _provider_has_frame(
                    "solve_data/realized_dispatch",
                ) else None
            ),
            realized_periods_csv=(
                realized_periods_csv
                if _provider_has_frame(
                    "solve_data/realized_invest_periods_of_current_solve",
                ) else None
            ),
            # Phase G — route in-memory carriers through to the
            # extractor + custom writers so per-iter file reads
            # (_load_canonical_*, _load_inflation_*, _load_row_scaler,
            # scale_the_objective.csv) can short-circuit.  CSV fallback
            # preserved.
            flex_data=flex_data,
            scale_the_objective=scale_the_objective,
            provider=provider,
            # The objective constant the solver's own objective leaves out
            # (absent on a polar-high whose HiGHS handle includes it).
            obj_offset=float(getattr(sol, "obj_offset", 0.0) or 0.0),
            # The loss-of-load sharing tie-break, left out of the objective written (it is no cost).
            obj_tiebreak=_tiebreak_cost(sol, flex_data),
        )
    except Exception as exc:  # noqa: BLE001
        _logger.warning(
            "write_all_variables failed for solve '%s': %s", solve_name, exc,
        )

    # The capacity margin of a solve with investment periods: its per-solve tables (kept under this solve's
    # name over all its investment periods, not realized-filtered) and the run-log line of a shortfall.
    try:
        from flextool.engine.output._capacity_margin import write_capacity_margin_report

        write_capacity_margin_report(sol, flex_data, output_dir=output_dir, solve_name=roll_name,
                                     scale_the_objective=scale_the_objective)
    except Exception as exc:  # noqa: BLE001
        _logger.error("capacity margin report failed for solve '%s': %s", solve_name, exc)

    # The CO2 plan of an upper solve and the limits of the rolls that follow it (co2_max_nested_method).
    try:
        from flextool.engine.output._co2_plan import write_co2_plan_report

        write_co2_plan_report(sol, flex_data, output_dir=output_dir, solve_name=roll_name, provider=provider,
                              work_folder=work_folder)
    except Exception as exc:  # noqa: BLE001
        _logger.error("CO2 plan report failed for solve '%s': %s", solve_name, exc)

    # The capacity of each cohort over the solve's periods (unioned with the last solve winning a period).
    from flextool.engine.output._cohort_capacity import write_cohort_capacity

    write_cohort_capacity(sol, flex_data, output_dir=output_dir, solve_name=roll_name, provider=provider)

    # The reserve requirement of each reserve group (#234): its per-solve tables over the realized steps (unioned
    # with the last solve winning a step, as the other per-step outputs) and the run-log line of a broken check.
    try:
        from flextool.engine.output._reserve_report import write_reserve_report

        write_reserve_report(sol, flex_data, output_dir=output_dir, solve_name=roll_name, provider=provider)
    except Exception as exc:  # noqa: BLE001
        _logger.error("reserve requirement report failed for solve '%s': %s", solve_name, exc)

    # The compliance fees of the priced limits: the deviations and their fees over the realized rows (unioned with
    # the last solve winning a row).
    try:
        from flextool.engine.output._priced_limits_report import write_priced_limits_report

        write_priced_limits_report(sol, flex_data, output_dir=output_dir, solve_name=roll_name, provider=provider,
                                   work_folder=work_folder)
    except Exception as exc:  # noqa: BLE001
        _logger.error("priced limits report failed for solve '%s': %s", solve_name, exc)

    try:
        write_all_handoffs(
            h, solve_name=roll_name, work_folder=work_folder,
            prior_handoff=prior_handoff,
            flex_data=flex_data,
            writer_state=writer_state,
            is_first_solve=is_first_solve,
            provider=provider,
            csv_dump=csv_dump,
        )
    except Exception as exc:  # noqa: BLE001
        _logger.warning(
            "write_all_handoffs failed for solve '%s': %s", solve_name, exc,
        )

    # Multi-solve output union (stage 2a) — persist this roll's realized
    # slice of every per-roll-VARYING parameter to ``output_raw/`` as
    # parquet, mirroring the variable convention
    # (``{attr}__{solve}.parquet``).  Runs HERE, while the Solution is
    # live, because ``entity_all_capacity`` needs ``solution.value(
    # "v_invest")`` (nulled on prior steps by memory slimming).  The
    # stage-3 reader unions these per-roll parquets into the full
    # output, fixing the last-roll-only collapse.  ``flex_data`` carries
    # the realized (period, time) dispatch slice; the realized-invest
    # periods come from the per-solve CSV / provider frame (same source
    # the variable writer's ``realized_periods_csv`` uses).
    if flex_data is not None:
        from flextool.process_outputs.persist_realized_slice import (
            write_all_params_realized_slice,
            write_all_sets_realized_slice,
        )
        from flextool.process_outputs.read_highs_solution import (
            _load_realized_periods,
        )
        try:
            invest_periods = _load_realized_periods(
                realized_periods_csv
                if _provider_has_frame(
                    "solve_data/realized_invest_periods_of_current_solve",
                ) else None,
                provider=provider,
            )
        except Exception as exc:  # noqa: BLE001
            _logger.warning(
                "loading realized invest periods failed for solve '%s': %s",
                solve_name, exc,
            )
            invest_periods = None
        try:
            write_all_params_realized_slice(
                flex_data,
                sol,
                solve_name=roll_name,
                output_dir=output_dir,
                realized_invest_periods=invest_periods,
            )
        except Exception as exc:  # noqa: BLE001
            _logger.warning(
                "write_all_params_realized_slice failed for solve '%s': %s",
                solve_name, exc,
            )

        # Multi-solve output union (stage 2b) — persist this roll's
        # realized slice of every per-roll-VARYING set (incl. the
        # storage-adjacency sets ``dtt`` / ``dtttdt``) to ``output_raw/``
        # as parquet, mirroring the variable / param convention.  Runs
        # HERE, while the Solution is live, alongside the param writer so
        # the per-roll realized window (``flex_data.realized_dispatch``)
        # is available.  The stage-3 reader unions these per-roll set
        # parquets, replacing the dead ``read_sets_multi`` source.
        try:
            write_all_sets_realized_slice(
                flex_data,
                sol,
                solve_name=roll_name,
                output_dir=output_dir,
                realized_invest_periods=invest_periods,
            )
        except Exception as exc:  # noqa: BLE001
            _logger.warning(
                "write_all_sets_realized_slice failed for solve '%s': %s",
                solve_name, exc,
            )

    # Phase G — ``writer_state.periods_already_emitted`` is updated
    # in-place by ``handoff_writers._bump_period_capacity`` when the
    # writer_state is threaded through (above).  The previous paranoia
    # re-read of ``solve_data/period_capacity.csv`` was redundant because
    # ``_bump_period_capacity`` is the sole producer and now updates
    # both sinks atomically.  No file re-read here.


__all__ = [
    "OutputWriterState",
    "write_outputs_for_solve",
]
