"""The ``f`` annualisation-divergence diagnostic (``inflow_scaling_diagnostics.csv``; never enters the LP)."""
from __future__ import annotations

from pathlib import Path

import polars as pl

from flextool.engine.preprocess._provider_io import _read_pairs
from flextool.engine.preprocess.emit._base_steps import (
    complete_steps_by_period,
)
from flextool.engine.preprocess.emit._inflow_scaling._readers import (
    _read_keyed2_float,
    _read_keyed3_float,
    _read_singles,
)


# Scaling inflow methods whose annualisation depends on the per-(d, t)
# representative weight ``w = p_timestep_weight``.  ``use_original`` /
# ``no_inflow`` do not annualise, so they carry no f diagnostic.
_SCALING_METHODS = (
    "scale_to_annual_flow",
    "scale_in_proportion",
    "scale_to_annual_and_peak_flow",
)


# ---------------------------------------------------------------------------
# Part B — the ``f`` annualisation-divergence diagnostic.
#
# For every scaling node ``n`` and period ``d`` report the factor by which an
# even-sample annualisation and the representative-weight annualisation
# disagree:
#
#     f[n, d] = ( Σ_{t in dt_complete[d]} I[n, t] )
#               / ( Σ_{t in dt_complete[d]} I[n, t]·w[d, t] )
#             = multiplier_new / multiplier_old
#
# ``f == 1.0`` exactly when the weights are uniform/absent (``w ≡ 1.0``).
# This is a PURE diagnostic: it never enters the LP and is NOT added to the
# scaling frames returned by ``_compute_inflow_scaling_frames*`` (the parity
# gate asserts those return EXACTLY the 6 consumed keys).  It is emitted as a
# standalone ``solve_data/inflow_scaling_diagnostics.csv`` frame on the
# Provider (surfaced by ``--csv-dump`` like the other solve_data artifacts),
# and a WARNING is logged for any (n, d) whose timeset carries non-uniform
# weights and whose ``|f - 1| > 0.01``.
# ---------------------------------------------------------------------------


def _compute_inflow_scaling_diagnostics(
    input_dir: Path, solve_data_dir: Path,
    *, provider: "object | None" = None,
) -> tuple[pl.DataFrame, list[tuple[str, str, float]]]:
    """Compute the per-(node, period) ``f`` diagnostic.

    Reads the same sources as the scaling compute (nodes, periods,
    inflow methods, the merged per-(n, t) inflow series, the
    representative weight ``w[(d, t)]`` and ``annual_flow``).  Returns a
    two-tuple ``(frame, warnings)`` where:

    * ``frame`` carries one row per scaling (node, period) with columns
      ``node, period, inflow_method, annual_flow, f, level_shift_pct``
      (``level_shift_pct = 100·(f - 1)``).  ``inflow_method`` is the set of
      scaling methods authored on the node joined by ``+`` (a node may
      legitimately carry more than one).
    * ``warnings`` is the subset of ``(node, period, f)`` for which the
      node's period carries NON-UNIFORM weights AND ``|f - 1| > 0.01`` —
      the rows the caller logs at WARNING level.

    Guards mirror the scaling code: a (node, period) whose weighted
    denominator is 0 (an all-zero / cancelling profile under the weights)
    is reported with ``f = 1.0`` (no divergence to flag) rather than
    dividing by zero; the same when the unweighted numerator is 0.
    """
    # ── Sources (subset of the scaling reader block) ───────────────────
    nodes = _read_singles(input_dir / "node.csv", provider=provider)
    period_in_use = _read_singles(solve_data_dir / "period_in_use_set.csv",
                                   provider=provider)
    time_set = _read_singles(solve_data_dir / "time.csv", provider=provider)
    p_node = _read_keyed2_float(input_dir / "p_node.csv", provider=provider)
    pt_node_inflow = _read_keyed2_float(
        solve_data_dir / "pt_node_inflow.csv", provider=provider,
    )
    node_time_inflow = frozenset(_read_pairs(
        solve_data_dir / "pt_node_inflow.csv", provider=provider,
    ))

    inflow_method = _read_pairs(solve_data_dir / "node__inflow_method.csv",
                                provider=provider)
    methods_for_node: dict[str, set[str]] = {}
    for n, m in inflow_method:
        methods_for_node.setdefault(n, set()).add(m)

    pdNode = _read_keyed3_float(solve_data_dir / "pdNode.csv", provider=provider)

    # Representative weight w[(d, t)] = p_timestep_weight[d, t]; DEFAULT 1.0
    # for any (d, t) absent → f == 1.0 when weights are uniform/absent.
    w_dt = _read_keyed2_float(
        solve_data_dir / "timestep_weight.csv", provider=provider,
    )

    # dt_complete from steps_complete_solve.csv — (period, step) pairs.
    # A stochastic branch period's complete steps are its parent's (the
    # mapping complete_hours_in_period uses).
    dt_complete_pairs = complete_steps_by_period(
        solve_data_dir, period_in_use, provider=provider,
    )
    dt_complete_for_d: dict[str, list[str]] = {}
    for d, t in dt_complete_pairs:
        dt_complete_for_d.setdefault(d, []).append(t)

    # Merged per-(n, t) inflow series (same rule as the scaling Stage 1):
    # explicit pt_node_inflow when (n, t) is set, else the per-node scalar
    # default p_node[(n, "inflow")].
    p_node_inflow_default = {
        n: p_node.get((n, "inflow"), 0.0) for n in nodes
    }
    pti: dict[tuple[str, str], float] = {}
    for n in nodes:
        default = p_node_inflow_default[n]
        for t in time_set:
            if (n, t) in node_time_inflow:
                pti[(n, t)] = pt_node_inflow.get((n, t), 0.0)
            else:
                pti[(n, t)] = default

    rows: list[tuple[str, str, str, float, float, float]] = []
    warnings: list[tuple[str, str, float]] = []
    for n in nodes:
        scaling = [m for m in _SCALING_METHODS
                   if m in methods_for_node.get(n, ())]
        if not scaling:
            continue
        method_label = "+".join(scaling)
        for d in period_in_use:
            af = pdNode.get((n, "annual_flow", d), 0.0)
            steps = dt_complete_for_d.get(d, ())
            # Unweighted numerator and weighted denominator over the
            # complete-period timesteps.
            num = sum(pti[(n, t)] for t in steps)
            den = sum(pti[(n, t)] * w_dt.get((d, t), 1.0) for t in steps)
            # Whether this period's timesteps carry a non-uniform weight
            # (a divergence is only meaningful — and only warned on — when
            # the representativeness actually varies across the sample).
            weights_here = [w_dt.get((d, t), 1.0) for t in steps]
            non_uniform = (
                len(weights_here) > 1
                and any(abs(wv - weights_here[0]) > 1e-12
                        for wv in weights_here)
            )
            if den == 0.0 or num == 0.0:
                # Degenerate profile under the weights — no meaningful
                # divergence; report f = 1.0 (no shift) and never warn.
                f_val = 1.0
            else:
                f_val = num / den
            level_shift_pct = 100.0 * (f_val - 1.0)
            rows.append((n, d, method_label, af, f_val, level_shift_pct))
            if non_uniform and abs(f_val - 1.0) > 0.01:
                warnings.append((n, d, f_val))

    frame = pl.DataFrame(
        {
            "node": [r[0] for r in rows],
            "period": [r[1] for r in rows],
            "inflow_method": [r[2] for r in rows],
            "annual_flow": [repr(r[3]) for r in rows],
            "f": [repr(r[4]) for r in rows],
            "level_shift_pct": [repr(r[5]) for r in rows],
        },
        schema={
            "node": pl.Utf8,
            "period": pl.Utf8,
            "inflow_method": pl.Utf8,
            "annual_flow": pl.Utf8,
            "f": pl.Utf8,
            "level_shift_pct": pl.Utf8,
        },
    )
    return frame, warnings
