"""``write_all_variables``: every :class:`VariableSpec` and every custom writer of one solve.

Part of :mod:`flextool.process_outputs.read_highs_solution` (see the package docstring).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Collection, Sequence, TYPE_CHECKING

if TYPE_CHECKING:
    import highspy

    from flextool.engine.preprocess.flex_data import FlexData

from flextool.process_outputs.read_highs_solution._extract import (
    _logger,
    handle_col_dual,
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
    write_v_invest_fan,
    write_v_obj,
    write_v_self_discharge,
    write_v_state_rp_level,
    write_v_storage_plan,
)


def write_all_variables(
    h: "highspy.Highs",
    *,
    solve_name: str,
    output_dir: Path | str,
    realized_dispatch_csv: Path | str | None = None,
    realized_periods_csv: Path | str | None = None,
    specs: Sequence[VariableSpec] | None = None,
    flex_data: "FlexData | None" = None,
    scale_the_objective: float | None = None,
    provider: "object | None" = None,
    obj_offset: float = 0.0,
    custom_writers: Collection[str] | None = None,
    col_value: "object | None" = None,
    noise_floors: "object | None" = None,
) -> list[Path]:
    """Iterate :data:`VARIABLE_SPECS` (or a custom list) and write parquets.

    Returns the list of paths written, one per variable.  Each variable
    is independent — failure on one is logged and does not abort the
    remaining ones, so one bad variable can't lose the whole run.
    ``obj_offset``: the objective constant ``h.getObjectiveValue()`` leaves
    out (``Solution.obj_offset``; see :func:`write_v_obj`).
    ``custom_writers``: the labels of the custom writers to run (``"v_obj"``, ``"v_divest_built"``, ...); ``None``
    runs them all.  The investment-only results of a Benders solve run a few (``_benders_slice``).
    ``col_value``: the primal values to write (``Solution.col_value``, snapped by
    ``engine.output._solution_noise.snap_solution``), in place of the handle's; ``noise_floors``: that snap's
    :class:`~flextool.engine.output._solution_noise.NoiseFloors`, written as ``v_noise_floor`` /
    ``v_noise_floor_d`` (:func:`.noise_floor_writer.write_v_noise_floor`) for the derived results.
    """
    specs = specs if specs is not None else VARIABLE_SPECS
    written: list[Path] = []
    # Hoist the expensive HiGHS bulk fetches (``allVariableNames()``, ``getSolution()``, ``getLp().row_names_``: a
    # full copy each) out of the per-spec loop: one fetch per solve, shared by every spec.  Output content is
    # unchanged.  ``FLEXTOOL_DISABLE_OUTPUT_HOIST=1`` keeps the old per-spec fetch (A/B comparison / quick revert).
    col_names_cache: Sequence[str] | None = None
    row_names_cache: Sequence[str] | None = None
    snapped_value = col_value
    col_value = col_dual = row_dual = None
    if os.environ.get("FLEXTOOL_DISABLE_OUTPUT_HOIST") != "1":
        try:
            col_names_cache = h.allVariableNames()
            _sol = h.getSolution()
            col_value = _sol.col_value
            col_dual = handle_col_dual(h, _sol)
            row_dual = _sol.row_dual
            row_names_cache = h.getLp().row_names_
        except Exception as exc:  # pragma: no cover - defensive fallback
            _logger.warning(
                "output-hoist pre-fetch failed (solve '%s'): %s — "
                "falling back to per-spec fetch", solve_name, exc,
            )
            col_names_cache = row_names_cache = None
            col_value = col_dual = row_dual = None
    if snapped_value is not None:
        col_value = snapped_value

    for spec in specs:
        try:
            path = write_variable_parquet(
                h, spec,
                solve_name=solve_name,
                output_dir=output_dir,
                realized_dispatch_csv=realized_dispatch_csv,
                realized_periods_csv=realized_periods_csv,
                flex_data=flex_data,
                scale_the_objective=scale_the_objective,
                provider=provider,
                col_names_cache=col_names_cache,
                row_names_cache=row_names_cache,
                col_value=col_value,
                col_dual=col_dual,
                row_dual=row_dual,
            )
            written.append(path)
        except Exception as exc:
            _logger.warning(
                "parquet extraction failed for %s (solve '%s'): %s",
                spec.output_name or spec.name, solve_name, exc,
            )

    # Custom writers for outputs that don't fit a plain VariableSpec.  period_node_prices and noise_floor_writer
    # import this module's helpers, so they are imported here, not at the top.
    from flextool.process_outputs import noise_floor_writer, period_node_prices

    _custom_writers = (
        ("v_obj", lambda: write_v_obj(
            h, solve_name=solve_name, output_dir=output_dir,
            flex_data=flex_data,
            scale_the_objective=scale_the_objective,
            obj_offset=obj_offset,
        )),
        ("v_dual_invest_{unit,connection,node}", lambda: write_v_dual_invest_by_class(
            h, solve_name=solve_name, output_dir=output_dir,
            provider=provider,
            realized_periods_csv=realized_periods_csv,
            flex_data=flex_data,
            scale_the_objective=scale_the_objective,
        )),
        ("v_dual_node_balance", lambda: write_v_dual_node_balance(
            h, solve_name=solve_name, output_dir=output_dir,
            realized_dispatch_csv=realized_dispatch_csv,
            flex_data=flex_data,
            scale_the_objective=scale_the_objective,
            provider=provider,
        )),
        ("v_dual_node_balance_period", lambda: period_node_prices.write_v_dual_node_balance_period(
            h, solve_name=solve_name, output_dir=output_dir,
            flex_data=flex_data,
            scale_the_objective=scale_the_objective,
            row_names_cache=row_names_cache,
            row_dual=row_dual,
        )),
        ("v_self_discharge", lambda: write_v_self_discharge(
            h, solve_name=solve_name, output_dir=output_dir,
            flex_data=flex_data,
            realized_dispatch_csv=realized_dispatch_csv,
            realized_periods_csv=realized_periods_csv,
            provider=provider,
            col_names_cache=col_names_cache,
            col_value=col_value,
        )),
        ("v_state_rp_level", lambda: write_v_state_rp_level(
            h, solve_name=solve_name, output_dir=output_dir,
            flex_data=flex_data,
            realized_dispatch_csv=realized_dispatch_csv,
            realized_periods_csv=realized_periods_csv,
            provider=provider,
            col_names_cache=col_names_cache,
            col_value=col_value,
        )),
        ("v_storage_plan", lambda: write_v_storage_plan(
            h, solve_name=solve_name, output_dir=output_dir,
            flex_data=flex_data,
            col_names_cache=col_names_cache,
            col_value=col_value,
        )),
        ("v_invest_fan", lambda: write_v_invest_fan(
            h, solve_name=solve_name, output_dir=output_dir,
            flex_data=flex_data,
            realized_periods_csv=realized_periods_csv,
            provider=provider,
            col_names_cache=col_names_cache,
            col_value=col_value,
        )),
        ("v_divest_built", lambda: write_v_divest_built(
            h, solve_name=solve_name, output_dir=output_dir,
            flex_data=flex_data,
            realized_periods_csv=realized_periods_csv,
            provider=provider,
            col_names_cache=col_names_cache,
            col_value=col_value,
        )),
        ("v_extend", lambda: write_v_extend(
            h, solve_name=solve_name, output_dir=output_dir,
            flex_data=flex_data,
            realized_periods_csv=realized_periods_csv,
            provider=provider,
            col_names_cache=col_names_cache,
            col_value=col_value,
        )),
        ("v_noise_floor", lambda: noise_floor_writer.write_v_noise_floor(
            noise_floors, solve_name=solve_name, output_dir=output_dir, flex_data=flex_data,
            realized_dispatch_csv=realized_dispatch_csv, realized_periods_csv=realized_periods_csv,
            provider=provider) if noise_floors is not None else None),
        ("v_dual_reserve_balance", lambda: write_v_dual_reserve_balance(
            h, solve_name=solve_name, output_dir=output_dir,
            realized_dispatch_csv=realized_dispatch_csv,
            flex_data=flex_data,
            scale_the_objective=scale_the_objective,
            provider=provider,
        )),
        # ``entity_all_capacity`` moved to ``handoff_writers.py`` — it's
        # conceptually a solve-to-solve handoff (accumulates across
        # solves) and needs the same CSV layout phase 3 produces, not a
        # per-solve parquet.
    )
    for label, fn in _custom_writers:
        if custom_writers is not None and label not in custom_writers:
            continue
        try:
            result = fn()
            if isinstance(result, list):
                written.extend(result)
            elif result is not None:
                written.append(result)
        except Exception as exc:
            _logger.warning(
                "custom writer failed for %s (solve '%s'): %s",
                label, solve_name, exc,
            )
    _logger.info(
        "Wrote %d output variables for solve '%s' -> %s",
        len(written), solve_name, output_dir,
    )
    return written
