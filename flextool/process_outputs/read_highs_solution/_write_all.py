"""``write_all_variables``: every :class:`VariableSpec` and every custom writer of one solve.

Part of :mod:`flextool.process_outputs.read_highs_solution` (see the package docstring).
"""
from __future__ import annotations

from pathlib import Path
from typing import Collection, Mapping, Sequence, TYPE_CHECKING

if TYPE_CHECKING:
    from polar_high import Solution

    from flextool.engine.preprocess.flex_data import FlexData

from flextool.process_outputs.read_highs_solution._extract import (
    _logger,
    write_variable_parquet,
)
from flextool.process_outputs.read_highs_solution._specs import (
    VARIABLE_SPECS,
    VariableSpec,
)
from flextool.process_outputs.read_highs_solution._writers import (
    write_v_divest_built,
    write_v_dual_invest_by_class,
    write_v_dual_node_balance,
    write_v_dual_reserve_balance,
    write_v_extend,
    write_v_dual_co2_max_cumulative,
    write_v_invest_fan,
    write_v_obj,
    write_v_self_discharge,
    write_v_state_rp_level,
    write_v_storage_plan,
)


def write_all_variables(
    sol: "Solution",
    *,
    solve_name: str,
    output_dir: Path | str,
    realized_dispatch_csv: Path | str | None = None,
    realized_periods_csv: Path | str | None = None,
    specs: Sequence[VariableSpec] | None = None,
    flex_data: "FlexData | None" = None,
    scale_the_objective: float | None = None,
    provider: "object | None" = None,
    custom_writers: Collection[str] | None = None,
    noise_floors: "object | None" = None,
    realized_shares: "Mapping[tuple[str, str, str], float] | None" = None,
) -> list[Path]:
    """Iterate :data:`VARIABLE_SPECS` (or a custom list) and write parquets.

    Returns the list of paths written, one per variable.  A writer that
    fails stops the run: a missing variable would leave its solve's steps
    out of (or zero in) the unioned result tables.
    ``custom_writers``: the labels of the custom writers to run (``"v_obj"``, ``"v_divest_built"``, ...); ``None``
    runs them all.  The investment-only results of a Benders solve run a few (``_benders_slice``).
    ``noise_floors``: the :class:`~flextool.engine.output._solution_noise.NoiseFloors` that the values of ``sol`` were
    snapped with, written as ``v_noise_floor`` / ``v_noise_floor_d`` (:func:`.noise_floor_writer.write_v_noise_floor`)
    for the derived results.
    ``realized_shares``: the solve's realized part of each ladder purchase (``_handoff_commodity.ladder_realized_shares``)
    for the ``realized_part`` specs; None writes them whole.
    """
    specs = specs if specs is not None else VARIABLE_SPECS
    written: list[Path] = []
    for spec in specs:
        path = write_variable_parquet(
            sol, spec,
            solve_name=solve_name,
            output_dir=output_dir,
            realized_dispatch_csv=realized_dispatch_csv,
            realized_periods_csv=realized_periods_csv,
            flex_data=flex_data,
            scale_the_objective=scale_the_objective,
            provider=provider,
            realized_shares=realized_shares,
        )
        written.append(path)

    # Custom writers for outputs that don't fit a plain VariableSpec.  period_node_prices and noise_floor_writer
    # import this module's helpers, so they are imported here, not at the top.
    from flextool.process_outputs import noise_floor_writer, period_node_prices

    _custom_writers = (
        ("v_obj", lambda: write_v_obj(
            sol, solve_name=solve_name, output_dir=output_dir,
            flex_data=flex_data,
            scale_the_objective=scale_the_objective,
        )),
        ("v_dual_invest_{unit,connection,node}", lambda: write_v_dual_invest_by_class(
            sol, solve_name=solve_name, output_dir=output_dir,
            provider=provider,
            realized_periods_csv=realized_periods_csv,
            flex_data=flex_data,
            scale_the_objective=scale_the_objective,
        )),
        ("v_dual_co2_max_cumulative", lambda: write_v_dual_co2_max_cumulative(
            sol, solve_name=solve_name, output_dir=output_dir,
            flex_data=flex_data,
            scale_the_objective=scale_the_objective,
        )),
        ("v_dual_node_balance", lambda: write_v_dual_node_balance(
            sol, solve_name=solve_name, output_dir=output_dir,
            realized_dispatch_csv=realized_dispatch_csv,
            flex_data=flex_data,
            scale_the_objective=scale_the_objective,
            provider=provider,
        )),
        ("v_dual_node_balance_period", lambda: period_node_prices.write_v_dual_node_balance_period(
            sol, solve_name=solve_name, output_dir=output_dir,
            flex_data=flex_data,
            scale_the_objective=scale_the_objective,
        )),
        ("v_self_discharge", lambda: write_v_self_discharge(
            sol, solve_name=solve_name, output_dir=output_dir,
            flex_data=flex_data,
            realized_dispatch_csv=realized_dispatch_csv,
            realized_periods_csv=realized_periods_csv,
            provider=provider,
        )),
        ("v_state_rp_level", lambda: write_v_state_rp_level(
            sol, solve_name=solve_name, output_dir=output_dir,
            flex_data=flex_data,
            realized_dispatch_csv=realized_dispatch_csv,
            realized_periods_csv=realized_periods_csv,
            provider=provider,
        )),
        ("v_storage_plan", lambda: write_v_storage_plan(
            sol, solve_name=solve_name, output_dir=output_dir,
            flex_data=flex_data,
        )),
        ("v_invest_fan", lambda: write_v_invest_fan(
            sol, solve_name=solve_name, output_dir=output_dir,
            flex_data=flex_data,
            realized_periods_csv=realized_periods_csv,
            provider=provider,
        )),
        ("v_divest_built", lambda: write_v_divest_built(
            sol, solve_name=solve_name, output_dir=output_dir,
            flex_data=flex_data,
            realized_periods_csv=realized_periods_csv,
            provider=provider,
        )),
        ("v_extend", lambda: write_v_extend(
            sol, solve_name=solve_name, output_dir=output_dir,
            flex_data=flex_data,
            realized_periods_csv=realized_periods_csv,
            provider=provider,
        )),
        ("v_noise_floor", lambda: noise_floor_writer.write_v_noise_floor(
            noise_floors, solve_name=solve_name, output_dir=output_dir, flex_data=flex_data,
            realized_dispatch_csv=realized_dispatch_csv, realized_periods_csv=realized_periods_csv,
            provider=provider) if noise_floors is not None else None),
        ("v_dual_reserve_balance", lambda: write_v_dual_reserve_balance(
            sol, solve_name=solve_name, output_dir=output_dir,
            realized_dispatch_csv=realized_dispatch_csv,
            flex_data=flex_data,
            scale_the_objective=scale_the_objective,
            provider=provider,
        )),
        # ``entity_all_capacity`` moved to ``handoff_writers.py`` — it's
        # conceptually a solve-to-solve handoff (accumulates across
        # solves) and needs the handoff CSV layout, not a
        # per-solve parquet.
    )
    for label, fn in _custom_writers:
        if custom_writers is not None and label not in custom_writers:
            continue
        result = fn()
        if isinstance(result, list):
            written.extend(result)
        elif result is not None:
            written.append(result)
    _logger.info(
        "Wrote %d output variables for solve '%s' -> %s",
        len(written), solve_name, output_dir,
    )
    return written
