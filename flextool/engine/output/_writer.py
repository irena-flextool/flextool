"""Output writer adapter.

Hands the solve's :class:`polar_high.Solution` to the post-solve writers in
``flextool.process_outputs``.  They read the values by the variables' own
index columns (:mod:`flextool.engine.output._solution_frames`); what else
they need comes from the solve's FlexData and provider.

A variable the solve does not have (e.g. ``v_ramp_up`` without a ramp cost)
gives a parquet with its rows and no columns
(``read_highs_solution.extract_variable``).

:class:`OutputWriterState` is this module's per-cascade scratch carrier.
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

    Writer-level scratch state (e.g. solve_progress.csv append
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

    # Item 163 — handoff-mirror writer scratch (see the class docstring).
    divested: dict[str, float] = field(default_factory=dict)
    mirrors_written: set[str] = field(default_factory=set)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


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
    CSVs in ``output_raw/``) on *sol*.

    ``writer_state`` (optional) carries the handoff writers' cross-solve scratch.

    Raises when *sol* has no solver handle or no variables: every solve, in
    process or through
    :func:`flextool.engine.solve._subprocess_solve.solve_via_subprocess`,
    returns a Solution with both.  One without has been released after its
    solve (the cascade drops them to free memory), and its tables would be
    written empty.

    ``horizon_cstr_keys`` is the build-time constraint-key snapshot
    (:func:`flextool.engine.output._horizon_dump.snapshot_cstr_keys`) the
    raw horizon dump needs; the dump runs only under
    ``model.output_horizon``.
    """
    if getattr(sol, "highs", None) is None or not getattr(sol, "_vars", None):
        raise RuntimeError(
            f"The solution of solve '{solve_name}' has been released (no solver handle or no variables): its "
            "results cannot be written."
        )

    work_folder = Path(work_folder)
    output_dir = work_folder / "output_raw"
    output_dir.mkdir(parents=True, exist_ok=True)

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
    # the in-memory oracle does.  Without it ``load_solve_order`` would fall
    # back to filesystem glob order and mis-pick the realizing solve label.
    from flextool.process_outputs.solve_order import append_solve_order

    append_solve_order(output_dir, roll_name)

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
    # sub-solve's manifest position.  A failed dump stops the run, as every
    # output write does.
    from flextool.engine.output._horizon_dump import (
        output_horizon_enabled,
        write_horizon_parts,
    )
    if output_horizon_enabled(work_folder, provider=provider):
        write_horizon_parts(
            sol, horizon_cstr_keys,
            work_folder=work_folder,
            solve_name=solve_name,
            roll_name=roll_name,
            scale_the_objective=scale_the_objective,
            provider=provider,
        )

    sd = work_folder / "solve_data"
    realized_dispatch_csv = sd / "realized_dispatch.csv"
    realized_periods_csv = sd / "realized_invest_periods_of_current_solve.csv"

    # Provider-only existence check.  Post-Step-2 the cascade has one
    # data pathway; the on-disk CSVs are debug dumps, never an input.
    def _provider_has_frame(name: str) -> bool:
        return provider is not None and provider.has(name)
    from flextool.engine.preprocess.flex_data._handoff_commodity import ladder_realized_shares

    write_all_variables(
        sol,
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
        # Route in-memory carriers through to the
        # extractor + custom writers so per-iter file reads
        # (_load_canonical_*, _load_inflation_*,
        # scale_the_objective.csv) can short-circuit.  CSV fallback
        # preserved.
        flex_data=flex_data,
        scale_the_objective=scale_the_objective,
        provider=provider,
        # The floors of the values, which have the solver noise snapped (_solution_noise.snap_solution).
        noise_floors=getattr(sol, "flextool_noise_floors", None),
        # The part of each ladder purchase the solve realizes (the measure of the run's realized ladder total).
        realized_shares=ladder_realized_shares(sol, flex_data) if flex_data is not None else None,
    )

    # The capacity margin of a solve with investment periods: its per-solve tables (kept under this solve's
    # name over all its investment periods, not realized-filtered) and the run-log line of a shortfall.
    from flextool.engine.output._capacity_margin import write_capacity_margin_report

    write_capacity_margin_report(sol, flex_data, output_dir=output_dir, solve_name=roll_name,
                                 scale_the_objective=scale_the_objective)

    # The CO2 plan of an upper solve and the limits of the rolls that follow it (co2_max_nested_method).
    from flextool.engine.output._co2_plan import write_co2_plan_report

    write_co2_plan_report(sol, flex_data, output_dir=output_dir, solve_name=roll_name, provider=provider,
                          work_folder=work_folder)

    # The capacity of each cohort over the solve's periods (unioned with the last solve winning a period).
    from flextool.engine.output._cohort_capacity import write_cohort_capacity

    write_cohort_capacity(sol, flex_data, output_dir=output_dir, solve_name=roll_name, provider=provider)

    # The reserve requirement of each reserve group (#234): its per-solve tables over the realized steps (unioned
    # with the last solve winning a step, as the other per-step outputs) and the run-log line of a broken check.
    from flextool.engine.output._reserve_report import write_reserve_report

    write_reserve_report(sol, flex_data, output_dir=output_dir, solve_name=roll_name, provider=provider)

    # The compliance fees of the priced limits: the deviations and their fees over the realized rows (unioned with
    # the last solve winning a row).
    from flextool.engine.output._priced_limits_report import write_priced_limits_report

    write_priced_limits_report(sol, flex_data, output_dir=output_dir, solve_name=roll_name, provider=provider,
                               work_folder=work_folder)

    # The fixes of earlier market stages this roll's last-resort slacks broke, and their cost (the cost tables'
    # fix slack penalty lines; a roll without such a slack writes nothing).
    from flextool.engine.output._market_report import write_fix_slack_report

    write_fix_slack_report(sol, flex_data, output_dir=output_dir, solve_name=roll_name, provider=provider)

    write_all_handoffs(
        sol, solve_name=roll_name, work_folder=work_folder,
        prior_handoff=prior_handoff,
        flex_data=flex_data,
        writer_state=writer_state,
        is_first_solve=is_first_solve,
        provider=provider,
        csv_dump=csv_dump,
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
        invest_periods = _load_realized_periods(
            realized_periods_csv
            if _provider_has_frame(
                "solve_data/realized_invest_periods_of_current_solve",
            ) else None,
            provider=provider,
        )
        write_all_params_realized_slice(
            flex_data,
            sol,
            solve_name=roll_name,
            output_dir=output_dir,
            realized_invest_periods=invest_periods,
        )

        # Multi-solve output union (stage 2b) — persist this roll's
        # realized slice of every per-roll-VARYING set (incl. the
        # storage-adjacency sets ``dtt`` / ``dtttdt``) to ``output_raw/``
        # as parquet, mirroring the variable / param convention.  Runs
        # HERE, while the Solution is live, alongside the param writer so
        # the per-roll realized window (``flex_data.realized_dispatch``)
        # is available.  The stage-3 reader unions these per-roll set
        # parquets.
        write_all_sets_realized_slice(
            flex_data,
            sol,
            solve_name=roll_name,
            output_dir=output_dir,
            realized_invest_periods=invest_periods,
        )


__all__ = [
    "OutputWriterState",
    "write_outputs_for_solve",
]
