"""
blocks.py — Per-node temporal block derivation (group ``new_stepduration``).

* Take group-level ``new_stepduration`` (v51 schema) and derive a
  **block** for every node: the node's ``new_stepduration`` group, or
  ``"default"``.  When no group sets ``new_stepduration`` the derivation
  collapses to the single block ``"default"``.
* Emit the per-solve block frames to ``solve_data/``:

  * ``entity_block.csv``            — one row per node.
  * ``block_duration.csv``          — (block, step_duration): each block's
                                       nominal step (default = the solve's step).
  * ``block_step_duration.csv``     — per (period, step) step duration
                                       of the default block (the solve's
                                       own steps, as ``steps_in_use.csv``).
  * ``block_period_time_last.csv``  — the default block's last step of
                                       each period.

The model reads the node -> group map and the group step durations from
these frames (``entity_block``, ``block_duration``) and the default
block's last step of each period; the coarse steps of a coarse node are
cut from the solve's own steps by
``flextool.engine.preprocess.params._coarse.coarse_node_frames``.

Units and connections have no block: their flows and online status stay
at the solve's step whatever groups they are listed in.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Iterable

import polars as pl

from flextool.engine.input._storage_view import STRUCTURAL_GROUP_NODE_CLASSES
from flextool.engine.preprocess.params._coarse import coarse_membership_warnings, warn_coarse_membership
from flextool.engine.preprocess._provider_io import (
    _cell_str,
    _emit,
)
from flextool.engine.preprocess.params._block_layout import validate_group_membership


# ---------------------------------------------------------------------------
# Single-frame writer (canonical _write helper)
# ---------------------------------------------------------------------------


if TYPE_CHECKING:  # pragma: no cover — import cycle guard only
    from flextool.engine.input._solve_config import SolveConfig
    from flextool.engine.input._timeline import TimelineConfig


# ---------------------------------------------------------------------------
# Public types
# ---------------------------------------------------------------------------


DEFAULT_BLOCK = "default"


@dataclass
class BlockAssignments:
    """Per-entity block mappings for a single solve.

    Attributes
    ----------
    node_block : dict[str, str]
        node_name → block_name.
    block_step_duration : dict[str, float]
        block_name → hours per step.  ``DEFAULT_BLOCK`` always present.
    """
    node_block: dict[str, str] = field(default_factory=dict)
    block_step_duration: dict[str, float] = field(default_factory=dict)


@dataclass
class BlockTimelines:
    """Per-block (period → [(step, duration_hours)]) timelines: the default block's steps.

    Used internally to emit ``block_step_duration.csv`` and the period boundaries.
    """
    per_block: dict[str, dict[str, list[tuple[str, float]]]] = field(default_factory=dict)


@dataclass
class BlockBoundaries:
    """Per-block last step of each period.

    ``last`` is a list of ``(block, period, step)`` rows over the blocks of the timelines; the ``"default"``
    block's rows equal the solve's ``period__time_last`` with the ``"default"`` tag prepended.
    """
    last: list[tuple[str, str, str]] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Block derivation
# ---------------------------------------------------------------------------


def _solve_step_duration(
    solve: str,
    solve_config: "SolveConfig | None",
    timeline_config: "TimelineConfig | None",
) -> float:
    """Return the default-block step duration for *solve* in hours.

    Priority (matches existing pre-v51 behaviour):

    1. ``solve.new_stepduration`` (v50 parameter).
    2. The smallest step duration that actually appears in any of the
       solve's timelines.  This catches the pre-v50 case where the
       timeline already encodes the desired resolution.

    When neither is available (unit-test fixture with only the bare
    block dicts) falls back to 1.0.  The return value is only used for
    the ``DEFAULT_BLOCK`` entry in ``block_step_duration.csv`` and the
    identity overlap rows; it does not participate in LP coefficients
    in Agent 1.1.
    """
    if solve_config is not None:
        pass  # type: ignore
    # Solve-level new_stepduration (v50)
    if timeline_config is not None:
        raw = timeline_config.new_step_durations.get(solve)
        if raw is not None:
            try:
                return float(raw)
            except (TypeError, ValueError):
                pass

    # Fall back to the finest step in the solve's timelines.
    if timeline_config is not None and solve_config is not None:
        timesets_used = solve_config.timesets_used_by_solves.get(solve, [])
        durations: list[float] = []
        for _period, ts in timesets_used:
            tl = timeline_config.timesets__timeline.get(ts)
            if not tl:
                continue
            for step, dur in timeline_config.timelines.get(tl, []):
                try:
                    durations.append(float(dur))
                except (TypeError, ValueError):
                    continue
        if durations:
            return min(durations)
    return 1.0


def _build_membership_index(
    memberships: Iterable[tuple[str, str]],
    resolution_groups: dict[str, float],
) -> dict[str, str]:
    """Pre-build {entity -> first resolution_group} so per-entity lookups
    in `derive_blocks` go from O(M) linear scan to O(1) dict lookup.

    "First match wins": when an entity appears in multiple resolution-groups, the first occurrence in
    *memberships* iteration order wins (``validate_group_membership`` rejects that case beforehand).
    """
    idx: dict[str, str] = {}
    for g, e in memberships:
        if e in idx:
            continue
        if g in resolution_groups:
            idx[e] = g
    return idx


def derive_blocks(
    solve: str,
    solve_config: "SolveConfig | None",
    timeline_config: "TimelineConfig | None",
    nodes: Iterable[str],
    resolution_groups: dict[str, float],
    group_node: Iterable[tuple[str, str]],
) -> BlockAssignments:
    """Compute per-node block assignments for *solve*.

    Args:
        solve: Solve name (for ``new_stepduration`` lookup).
        solve_config: Live SolveConfig (optional — None in unit tests).
        timeline_config: Live TimelineConfig (optional — None in unit
            tests).
        nodes: Iterable of node names in the solve.
        resolution_groups: group_name → hours (``new_stepduration``).
            Used as the set of resolution-groups and for
            ``block_step_duration`` lookup.
        group_node: ``(group, node)`` membership rows.

    Returns:
        BlockAssignments with node_block and block_step_duration populated.
    """
    gn = list(group_node)

    # Step-duration table for all blocks.  Always includes the default block.
    default_step_duration = _solve_step_duration(
        solve, solve_config, timeline_config
    )
    block_step_duration: dict[str, float] = {DEFAULT_BLOCK: default_step_duration}
    for g, dur in resolution_groups.items():
        try:
            block_step_duration[g] = float(dur)
        except (TypeError, ValueError):
            continue

    # Pre-build the node→group lookup once (O(|gn|) + O(|nodes|)).
    node_membership_index = _build_membership_index(gn, resolution_groups)
    node_block: dict[str, str] = {}
    for n in nodes:
        g = node_membership_index.get(n)
        node_block[n] = g if g is not None else DEFAULT_BLOCK

    return BlockAssignments(
        node_block=node_block,
        block_step_duration=block_step_duration,
    )


# ---------------------------------------------------------------------------
# Per-block timelines
# ---------------------------------------------------------------------------


def _build_block_timelines(
    solve: str,
    solve_config: "SolveConfig | None",
    timeline_config: "TimelineConfig | None",
    active_time_list: dict[str, list] | None = None,
) -> BlockTimelines:
    """Build the default block's timeline for *solve*: ``period → [(step, duration)]``, the same
    (timestep, duration) rows the rest of the solve data uses (``steps_in_use.csv``).  A coarse group's steps
    are not built here: the model cuts them from the solve's own steps (``params._coarse.coarse_node_frames``).
    """
    per_block: dict[str, dict[str, list[tuple[str, float]]]] = {}

    # --- Source timeline (default block) ---------------------------------
    # Priority: active_time_list from the orchestration loop (has the
    # trimmed per-solve windowing); otherwise reconstruct from the
    # timeline_config.
    default_periods: dict[str, list[tuple[str, float]]] = {}

    if active_time_list is not None:
        for period, rows in active_time_list.items():
            default_periods[period] = [
                (entry.timestep, float(entry.duration)) for entry in rows
            ]
    elif solve_config is not None and timeline_config is not None:
        for period, ts in solve_config.timesets_used_by_solves.get(solve, []):
            tl = timeline_config.timesets__timeline.get(ts)
            if not tl:
                continue
            tl_rows = timeline_config.timelines.get(tl, [])
            default_periods.setdefault(period, [])
            for step, dur in tl_rows:
                default_periods[period].append((step, float(dur)))
    per_block[DEFAULT_BLOCK] = default_periods
    return BlockTimelines(per_block=per_block)


def derive_block_boundaries(
    block_assignments: BlockAssignments,
    block_timelines: BlockTimelines,
) -> BlockBoundaries:
    """Compute per-block last step of each period (the solve-level ``period__time_last`` keyed at the block
    level)."""
    last: list[tuple[str, str, str]] = []
    for block in block_assignments.block_step_duration:
        rows_per_period = block_timelines.per_block.get(block, {})
        for period, rows in rows_per_period.items():
            if not rows:
                continue
            last.append((block, period, rows[-1][0]))
    return BlockBoundaries(last=last)


# ---------------------------------------------------------------------------
# CSV emission
# ---------------------------------------------------------------------------


def _entity_block_frame(block_assignments: BlockAssignments) -> pl.DataFrame:
    rows = list(block_assignments.node_block.items())
    return pl.DataFrame(
        {
            "entity": [r[0] for r in rows],
            "block": [r[1] for r in rows],
        },
        schema={"entity": pl.Utf8, "block": pl.Utf8},
    )


def _block_duration_frame(block_assignments: BlockAssignments) -> pl.DataFrame:
    """``(block, step_duration)``: each block's nominal step (the default block's is the solve's step,
    ``_solve_step_duration``; a group's its ``new_stepduration``) — the one definition of the solve's step the model
    uses to decide which groups are coarse."""
    rows = list(block_assignments.block_step_duration.items())
    return pl.DataFrame(
        {"block": [r[0] for r in rows], "step_duration": [float(r[1]) for r in rows]},
        schema={"block": pl.Utf8, "step_duration": pl.Float64},
    )


def _block_step_duration_frame(
    block_timelines: BlockTimelines | None,
) -> pl.DataFrame:
    blocks: list[str] = []
    periods: list[str] = []
    steps: list[str] = []
    durs: list[float] = []
    if block_timelines is not None:
        for block, period_rows in block_timelines.per_block.items():
            for period, rows in period_rows.items():
                for step, dur in rows:
                    blocks.append(block)
                    periods.append(period)
                    steps.append(step)
                    durs.append(float(dur))
    return pl.DataFrame(
        {
            "block": blocks, "period": periods,
            "step": steps, "step_duration": durs,
        },
        schema={
            "block": pl.Utf8, "period": pl.Utf8,
            "step": pl.Utf8, "step_duration": pl.Float64,
        },
    )


def _block_period_time_frame(
    rows: list[tuple[str, str, str]],
) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "block": [r[0] for r in rows],
            "period": [r[1] for r in rows],
            "step": [r[2] for r in rows],
        },
        schema={"block": pl.Utf8, "period": pl.Utf8, "step": pl.Utf8},
    )


def emit_block_data(
    block_assignments: BlockAssignments,
    block_timelines: BlockTimelines | None,
    block_boundaries: BlockBoundaries | None = None,
    *, provider,
) -> None:
    """Emit the four block frames under ``solve_data/<basename>`` keys via :func:`_emit` (dual-key
    registration: basename and parent/basename); the Provider is the only sink."""
    _emit(provider, "solve_data/entity_block.csv",
          _entity_block_frame(block_assignments))
    _emit(provider, "solve_data/block_duration.csv",
          _block_duration_frame(block_assignments))
    _emit(provider, "solve_data/block_step_duration.csv",
          _block_step_duration_frame(block_timelines))
    last_rows = (
        block_boundaries.last if block_boundaries is not None else []
    )
    _emit(provider, "solve_data/block_period_time_last.csv",
          _block_period_time_frame(last_rows))


# ---------------------------------------------------------------------------
# Orchestration hook
# ---------------------------------------------------------------------------


def _read_input_rows(
    inp: Path,
    basename: str,
    provider: "object | None" = None,
) -> list[list[str]]:
    """Return the data rows of the ``input/<stem>`` frame in *provider* as row-of-strings lists.

    Looks up ``input/<stem>`` first, then the bare ``<stem>``; the first frame found wins.  No frame → ``[]``.
    Files on disk are never read (*inp* only names the stem), so CSVs left in a reused work folder cannot
    change the block layout.  ``provider`` is required.

    ``provider.get`` returns data rows only (no header) and frames never carry empty rows, so the shape matches
    the former ``csv.reader`` loop with its header skip and blank-row filter.
    """
    if provider is None:
        raise ValueError(f"_read_input_rows({basename!r}) requires a FlexDataProvider; the work folder is not read")
    stem = basename[:-4] if basename.endswith(".csv") else basename
    for key in (f"input/{stem}", stem):
        df = provider.get(key)
        if df is None:
            continue
        return [[_cell_str(c) for c in row] for row in df.iter_rows()]
    return []


def emit_block_data_for_solve(
    solve: str,
    solve_config: "SolveConfig",
    timeline_config: "TimelineConfig",
    work_folder: Path,
    active_time_list: dict[str, list] | None = None,
    provider: "object | None" = None,
    *, emit_provider,
) -> BlockAssignments:
    """Derive the solve's node blocks and emit the block frames through :func:`emit_block_data`.

    ``provider`` is the *input* Provider (required): :func:`_read_input_rows`
    reads the ``input/*`` frames from it; the work folder is never read.
    The keyword-only ``emit_provider`` is the *output* Provider into
    which the block frames are emitted.
    """
    wf = Path(work_folder)
    inp = wf / "input"

    nodes: list[str] = []
    units: list[str] = []
    connections: list[str] = []
    for row in _read_input_rows(inp, "node.csv", provider):
        if row:
            nodes.append(row[0])
    for row in _read_input_rows(inp, "process_unit.csv", provider):
        if row:
            units.append(row[0])
    for row in _read_input_rows(inp, "process_connection.csv", provider):
        if row:
            connections.append(row[0])
    if not nodes and not units and not connections:
        for row in _read_input_rows(inp, "entity.csv", provider):
            if row:
                nodes.append(row[0])

    resolution_groups: dict[str, float] = {}
    p_group_rows = _read_input_rows(inp, "p_group.csv", provider)
    p_group_header: list[str] | None = None
    # The frame's column NAMES are the header.  Same key-candidate order as
    # ``_read_input_rows`` (``input/p_group`` before bare ``p_group``); first
    # non-None frame wins; no frame → the default header below.
    for key in ("input/p_group", "p_group"):
        df = provider.get(key)
        if df is not None:
            p_group_header = list(df.columns)
            break
    if p_group_header is None:
        p_group_header = ["group", "groupParam", "p_group"]

    def _row_dict(row: list[str], header: list[str]) -> dict[str, str]:
        return {h: (row[i] if i < len(row) else "")
                for i, h in enumerate(header)}

    for row in p_group_rows:
        r = _row_dict(row, p_group_header)
        if r.get("groupParam") == "new_stepduration":
            try:
                resolution_groups[r["group"]] = float(r["p_group"])
            except (TypeError, ValueError):
                continue
    decomposition_groups: dict[str, str] = {}
    p_group_decomp_header: list[str] | None = None
    # Same shape as the ``p_group`` header probe above.
    for key in ("input/p_group_decomposition", "p_group_decomposition"):
        df = provider.get(key)
        if df is not None:
            p_group_decomp_header = list(df.columns)
            break
    if p_group_decomp_header is None:
        p_group_decomp_header = ["group", "groupParam", "p_group"]
    for row in _read_input_rows(inp, "p_group_decomposition.csv", provider):
        r = _row_dict(row, p_group_decomp_header)
        if r.get("groupParam") == "decomposition_method":
            decomposition_groups[r["group"]] = str(r["p_group"])
    if not decomposition_groups:
        for row in p_group_rows:
            r = _row_dict(row, p_group_header)
            if r.get("groupParam") == "decomposition_method":
                decomposition_groups[r["group"]] = str(r["p_group"])

    group_node: list[tuple[str, str]] = []
    group_process: list[tuple[str, str]] = []
    # A built-in storage's state node takes its node's block (group__follow_node).
    for cls in STRUCTURAL_GROUP_NODE_CLASSES:
        for row in _read_input_rows(inp, f"{cls}.csv", provider):
            if len(row) >= 2:
                group_node.append((row[0], row[1]))
    for row in _read_input_rows(inp, "group__process.csv", provider):
        if len(row) >= 2:
            group_process.append((row[0], row[1]))

    unit_set = set(units)
    conn_set = set(connections)
    group_unit = [(g, p) for g, p in group_process if p in unit_set]
    group_connection = [(g, p) for g, p in group_process if p in conn_set]

    validate_group_membership(
        group_unit, group_connection, group_node,
        resolution_groups, decomposition_groups,
    )

    block_assignments = derive_blocks(
        solve=solve,
        solve_config=solve_config,
        timeline_config=timeline_config,
        nodes=nodes,
        resolution_groups=resolution_groups,
        group_node=group_node,
    )

    # Q-c15-A: a unit / connection listed in a coarse group keeps its flows and online status at the solve's
    # step; warn where the listing would have mattered (it touches a node outside the group).
    process_nodes: dict[str, set[str]] = defaultdict(set)
    for basename in ("process__source.csv", "process__sink.csv"):
        for row in _read_input_rows(inp, basename, provider):
            if len(row) >= 2:
                process_nodes[row[0]].add(row[1])
    solve_step = block_assignments.block_step_duration[DEFAULT_BLOCK]
    coarse = {g: float(st) for g, st in resolution_groups.items() if float(st) > solve_step + 1e-9}
    warn_coarse_membership(coarse_membership_warnings(group_unit + group_connection, process_nodes,
                                                      block_assignments.node_block, coarse))

    block_timelines = _build_block_timelines(
        solve=solve,
        solve_config=solve_config,
        timeline_config=timeline_config,
        active_time_list=active_time_list,
    )

    block_boundaries = derive_block_boundaries(
        block_assignments=block_assignments,
        block_timelines=block_timelines,
    )

    emit_block_data(
        block_assignments=block_assignments,
        block_timelines=block_timelines,
        block_boundaries=block_boundaries,
        provider=emit_provider,
    )

    return block_assignments
