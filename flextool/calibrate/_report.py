"""Pure rendering of a calibration run's outcome (C2).

This module turns an in-memory :class:`~flextool.calibrate._loop.CalibResult`
into (a) machine-readable CSV artifacts and (b) a compact human-readable
stdout summary.  It does **no** solving and re-reads **no** parquet — it
operates purely on the trajectory already carried by ``CalibResult`` — so it
is cheap, deterministic, and safe to call anywhere.

Two CSVs are written by :func:`write_report`:

* a per-``(iteration, node)`` **long** table — one row per node observed in
  each iteration, carrying that iteration's residual unserved energy, the
  adder snapshot that was solved, the per-sink curtailment, the monetised
  per-node slack, and whether the node ended the run flagged
  resource-capped;
* a per-iteration **summary** table — total unserved energy, total slack
  penalty, the count of shedding nodes, the run's flagged count, and the
  convergence flag.

Both are emitted in a fully deterministic order: iterations ascending,
nodes sorted lexicographically.

Units: the ``*_mwh`` energies (residual, curtailment) are MWh/a (each period
scaled to a full year) summed over the periods, so with one period they are
MWh per year.
"""

from __future__ import annotations

import contextlib
import csv
from pathlib import Path

from flextool.calibrate._loop import CalibResult, IterRecord
from flextool.calibrate._margins_file import MARGINS_FILENAME

# CSV column orders — pinned here so both the writer and any downstream
# consumer (and the tests) agree on the exact schema.
LONG_COLUMNS = [
    "iteration",
    "node",
    "residual_mwh",
    "adder_mwh",
    "curtailment_mwh",
    "penalty_meur",
    "flagged",
]
SUMMARY_COLUMNS = [
    "iteration",
    "total_unserved_mwh",
    "total_penalty_meur",
    "n_shedding",
    "n_flagged",
    "solve_seconds",
    "converged",
]

LONG_FILENAME = "calibration_by_iteration_node.csv"
SUMMARY_FILENAME = "calibration_summary.csv"


def _record_nodes(record: IterRecord) -> list[str]:
    """Sorted union of every node observed in one iteration's signals."""
    nodes: set[str] = set()
    nodes.update(record.residual)
    nodes.update(record.adders)
    nodes.update(record.curtailment)
    nodes.update(record.penalty_by_node)
    return sorted(nodes)


def _n_shedding(record: IterRecord) -> int:
    """Count of nodes with strictly-positive residual unserved energy."""
    return sum(1 for v in record.residual.values() if v > 0.0)


def _adder_scalar(adder: "float | dict") -> float:
    """Collapse a node's adder to one scalar MWh for reporting.

    A ``uniform`` adder is already the scalar per-timestep value; a ``timed``
    adder is a ``{(period, time): float}`` map — reported as the SUM of its
    per-cell values (its total per-timestep adder mass), so the CSV/summary
    stay single-valued and sortable across both modes.
    """
    if isinstance(adder, dict):
        return float(sum(adder.values()))
    return float(adder)


def write_report(result: CalibResult, *, out_dir: Path) -> list[Path]:
    """Write the two machine-readable CSV artifacts for *result*.

    Emits :data:`LONG_FILENAME` (per-``(iteration, node)``) and
    :data:`SUMMARY_FILENAME` (per-iteration) into *out_dir*, creating it if
    needed.  Rows are ordered iterations ascending then nodes sorted, so the
    output is byte-deterministic for a given result.  The file with the margins
    of an earlier calibration that could not be written to the database goes.

    Returns the two written paths in ``[long, summary]`` order.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    flagged = set(result.guard_flagged_nodes)

    with contextlib.suppress(OSError):      # of an earlier calibration that could not write to the database
        (out_dir / MARGINS_FILENAME).unlink(missing_ok=True)

    long_path = out_dir / LONG_FILENAME
    with long_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(LONG_COLUMNS)
        for record in sorted(result.trajectory, key=lambda r: r.iteration):
            for node in _record_nodes(record):
                writer.writerow(
                    [
                        record.iteration,
                        node,
                        record.residual.get(node, 0.0),
                        _adder_scalar(record.adders.get(node, 0.0)),
                        record.curtailment.get(node, 0.0),
                        record.penalty_by_node.get(node, 0.0),
                        node in flagged,
                    ]
                )

    summary_path = out_dir / SUMMARY_FILENAME
    with summary_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(SUMMARY_COLUMNS)
        ordered = sorted(result.trajectory, key=lambda r: r.iteration)
        last_iteration = ordered[-1].iteration if ordered else None
        for record in ordered:
            # ``converged`` is a run-level outcome; it is true only on the
            # final iteration of a converged run, false on every earlier row.
            # A stalled run converged too: ``total_unserved_mwh`` of that row
            # is the energy that stays unserved.
            row_converged = result.converged and record.iteration == last_iteration
            writer.writerow(
                [
                    record.iteration,
                    record.total_unserved,
                    record.penalty_total,
                    _n_shedding(record),
                    len(result.guard_flagged_nodes),
                    record.solve_seconds,
                    row_converged,
                ]
            )

    return [long_path, summary_path]


def remaining_by_cause(result: CalibResult) -> str:
    """Where the unserved energy of a stalled calibration is and why no margin of the calibration removes it, e.g.
    ``"59.0 MWh on 1 resource-capped node(s), where a larger margin did not help: they need firm capacity, imports or
    storage"``."""
    left = {node: mwh for node, mwh in result.trajectory[-1].residual.items() if mwh > 0.0}
    capped = left.keys() & set(result.guard_flagged_nodes)
    own = left.keys() & result.own_margin_nodes.keys()
    causes = [
        (capped, "resource-capped node(s), where a larger margin did not help: they need firm capacity, imports or "
                 "storage"),
        (own, "node(s) with an energy margin of their own, which the calibration leaves as set"),
        (left.keys() - capped - own, "node(s) with too little each to size a margin for"),
    ]
    return "; ".join(f"{sum(left[n] for n in nodes):,.1f} MWh on {len(nodes)} {what}" for nodes, what in causes if nodes)


def format_summary(result: CalibResult) -> str:
    """Render a compact human-readable summary of *result* for stdout.

    Covers: convergence status and iterations run; initial→final total
    unserved energy (and slack penalty, when non-zero); the final per-node
    adders sorted descending with each node's final residual; and a clearly
    marked resource-capped section listing the guard-flagged nodes (the ones
    that need firm capacity / imports / storage rather than more demand
    margin).  The status of a stalled run gives the energy that stays unserved
    and why.  Pure — reads only the in-memory *result*.
    """
    lines: list[str] = []
    lines.append("=" * 60)
    lines.append("Adequacy-margin calibration summary")
    lines.append("=" * 60)

    n_adjust = result.iterations_run - 1
    if result.stop_reason == "converged":
        lines.append(
            f"Status: CONVERGED after {result.iterations_run} solve(s) "
            f"({n_adjust} adjustment iteration(s))."
        )
    elif result.stop_reason == "stalled":
        lines.append(
            f"Status: CONVERGED, WITH {result.remaining_unserved:,.1f} MWh STILL UNSERVED, after "
            f"{result.iterations_run} solve(s) ({n_adjust} adjustment iteration(s))."
        )
        lines.append(
            f"The calibration cannot remove it: {remaining_by_cause(result)}. "
            f"More iterations would only repeat the last solve."
        )
    elif result.stop_reason == "no_step_to_size":
        lines.append(
            f"Status: NOT CONVERGED — stopped after {result.iterations_run} solve(s): a node is short only at time "
            f"steps that the investment solve does not have, so 'timed' sizing has no place for a (further) margin. "
            f"'--sizing uniform' puts one in every time step."
        )
    else:  # "budget_exhausted"
        lines.append(
            f"Status: NOT CONVERGED — ran the full budget of "
            f"{result.iterations_run} solve(s) without reaching the slack "
            f"threshold."
        )

    trajectory = sorted(result.trajectory, key=lambda r: r.iteration)
    if trajectory:
        first = trajectory[0]
        last = trajectory[-1]
        lines.append("")
        lines.append(
            f"Total unserved energy: {first.total_unserved:,.1f} MWh "
            f"(baseline) -> {last.total_unserved:,.1f} MWh (final)."
        )
        if first.penalty_total or last.penalty_total:
            lines.append(
                f"Slack penalty:         {first.penalty_total:,.3f} M-EUR "
                f"(baseline) -> {last.penalty_total:,.3f} M-EUR (final)."
            )
        if any(r.solve_seconds for r in trajectory):
            per_iter = ", ".join(
                f"#{r.iteration}:{r.solve_seconds:,.1f}s" for r in trajectory
            )
            total_s = sum(r.solve_seconds for r in trajectory)
            lines.append(
                f"Solve time:            {total_s:,.1f} s total "
                f"({per_iter})."
            )

    # Final per-node adders, largest first; pair each with its final residual.
    final_residual = trajectory[-1].residual if trajectory else {}
    lines.append("")
    if result.final_adders:
        lines.append("Final energy-margin adders (MWh/timestep), largest first:")
        for node, adder in sorted(
            result.final_adders.items(),
            key=lambda kv: (-_adder_scalar(kv[1]), kv[0]),
        ):
            resid = final_residual.get(node, 0.0)
            lines.append(
                f"  {node:<24} adder={_adder_scalar(adder):>14,.4f}   "
                f"final residual={resid:>14,.1f} MWh"
            )
    else:
        lines.append("Final energy-margin adders: none (no node was bumped).")

    # Resource-capped section — nodes the over-build guard froze.
    lines.append("")
    lines.append(
        "Resource-capped nodes (need firm capacity / imports / storage, "
        "not more demand margin):"
    )
    if result.guard_flagged_nodes:
        for node in result.guard_flagged_nodes:
            resid = final_residual.get(node, 0.0)
            lines.append(f"  {node:<24} final residual={resid:>14,.1f} MWh")
    else:
        lines.append("  none")

    if result.own_margin_nodes:
        lines.append("")
        lines.append(
            "Nodes with an energy margin of their own (left as set, no "
            "calibrated margin; remove it to calibrate the node):"
        )
        for node, what in result.own_margin_nodes.items():
            resid = final_residual.get(node, 0.0)
            lines.append(f"  {node:<24} {what}   final residual={resid:>14,.1f} MWh")

    if result.stop_reason == "budget_exhausted" and trajectory:
        lines.append("")
        lines.append(
            f"Residual unserved energy still {trajectory[-1].total_unserved:,.1f} "
            f"MWh at exit — raise --iterations or investigate the flagged nodes."
        )

    lines.append("=" * 60)
    return "\n".join(lines)


__all__ = [
    "LONG_COLUMNS",
    "LONG_FILENAME",
    "SUMMARY_COLUMNS",
    "SUMMARY_FILENAME",
    "format_summary",
    "remaining_by_cause",
    "write_report",
]
