"""A solve's active time and step structure: :func:`get_active_time` (periods to timeline entries),
:func:`make_step_jump`, :func:`make_period_block`, :func:`make_steps`, :func:`make_timeset_timeline`, and
:func:`separate_period_and_timeseries_data` (the ``pdt_*`` period / time shards).  Re-exported by ``_timeline``."""
from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING

import polars as pl

from flextool.engine.input._solve_state import ActiveTimeEntry
from flextool.engine.preprocess._provider_io import (
    _provider_key,
)

if TYPE_CHECKING:
    from flextool.engine.preprocess._flex_data_provider import FlexDataProvider


# ---------------------------------------------------------------------------
# Free functions (pure — no side effects beyond return values / file I/O)
# ---------------------------------------------------------------------------


def get_active_time(
    current_solve: str,
    timesets_used_by_solves: dict,
    timesets: dict,
    timelines: dict,
    timesets__timelines: dict,
) -> defaultdict:
    """Map periods to their corresponding timeline entries for a solve.

    Returns a defaultdict mapping period IDs to lists of
    :class:`ActiveTimeEntry` records.  The recursive solve builder
    (Γ.8.C) calls this at every node of its tree walk; the shape is
    load-bearing for downstream :func:`make_step_jump` and
    :func:`make_period_block` callers.

    Args:
        current_solve: Active solve name.
        timesets_used_by_solves: ``solve -> [(period, timeset), ...]``.
        timesets: ``timeset -> [(start, count), ...]`` (this is the
            ``timeset_durations`` field of :class:`TimelineConfig`,
            despite the parameter name).
        timelines: ``timeline -> [(timestep, duration), ...]``.
        timesets__timelines: ``timeset -> timeline``.
    """
    active_time: defaultdict = defaultdict(list)

    if current_solve not in timesets_used_by_solves:
        raise ValueError(
            f"{current_solve}: this solve does not have period_timeset "
            "defined. Check that it has period_timeset parameter "
            "defined and the names of period and timeset are spelled "
            "correctly (case sensitive). Check that the alternative is "
            "included in the scenario."
        )

    # Pre-build index for O(1) timestep-to-position lookup per timeline.
    timeline_index_cache: dict[str, dict[str, int]] = {}

    # Track which (timeset, block-start) first claimed each (period,
    # timestep) so an overlap can name the two colliding blocks.
    seen_by_period: dict[str, dict[str, tuple[str, str]]] = defaultdict(dict)
    # (period, timestep, incumbent (timeset, block_start), colliding (…)).
    overlaps: list[tuple[str, str, tuple[str, str], tuple[str, str]]] = []

    for period, timeset_id in timesets_used_by_solves[current_solve]:
        timeline_id = timesets__timelines.get(timeset_id)
        if not timeline_id:
            continue
        timeline_data = timelines.get(timeline_id, [])
        if not timeline_data:
            continue
        if timeline_id not in timeline_index_cache:
            timeline_index_cache[timeline_id] = {
                time_val: idx
                for idx, (time_val, _) in enumerate(timeline_data)
            }
        time_val_to_idx = timeline_index_cache[timeline_id]
        seen = seen_by_period[period]
        for start_time, duration in timesets[timeset_id]:
            idx = time_val_to_idx.get(start_time)
            if idx is not None:
                for step in range(int(float(duration))):
                    if idx + step < len(timeline_data):
                        entry = timeline_data[idx + step]
                        # An overlap means a single calendar timestep would
                        # belong to two representative-period blocks at once.
                        # We cannot silently collapse it: the timeline
                        # (``steps_in_use``) needs each timestep exactly once,
                        # but its representation weight is emitted per block
                        # (:func:`_compute_rp_frames` → ``timestep_weight``),
                        # so a collapse would keep one block's weight and drop
                        # the other — a silently wrong annualisation rather
                        # than the sum.  Refuse and point at the source data.
                        if entry[0] in seen:
                            overlaps.append(
                                (period, entry[0], seen[entry[0]],
                                 (timeset_id, start_time)))
                            continue
                        seen[entry[0]] = (timeset_id, start_time)
                        active_time[period].append(
                            ActiveTimeEntry(
                                timestep=entry[0],
                                index=idx + step,
                                duration=entry[1],
                            )
                        )

    if overlaps:
        n = len(overlaps)

        def _block(b: tuple[str, str]) -> str:
            ts, start = b
            return f"block starting {str(start)!r}" + (
                f" (timeset {str(ts)!r})" if ts != overlaps[0][3][0] else "")

        sample = "; ".join(
            f"period {str(p)!r} timestep {str(t)!r} is in both {_block(a)} and "
            f"{_block(c)}"
            for p, t, a, c in overlaps[:5]
        )
        more = "" if n <= 5 else f" (+{n - 5} more)"
        bad_timesets = sorted(
            {o[2][0] for o in overlaps} | {o[3][0] for o in overlaps})
        raise ValueError(
            f"{current_solve}: overlapping timeset_duration blocks put the "
            f"same timestep into more than one representative period. "
            f"{n} overlapping timestep(s) in timeset(s) "
            f"{', '.join(repr(ts) for ts in bad_timesets)}: {sample}{more}. "
            "Each timestep may belong to exactly one representative period — "
            "adjust the timeset_duration start/length values so the blocks "
            "do not overlap (a shorter block wholly inside a longer one, or "
            "two blocks whose windows intersect, both trigger this)."
        )

    if not active_time:
        raise ValueError(
            f"{current_solve}: Failed to map timeset to timeline. "
            "Check that all timeset entities have timeline parameter "
            "defined and the name of the timeline is spelled correctly "
            "(case sensitive). Check that the alternative of the "
            "timeline parameter is included in the modelled scenario."
        )

    return active_time


def make_step_jump(
    active_time_list: dict,
    period__branch: list[tuple],
    solve_branch__time_branch_list: list[tuple],
) -> list[tuple]:
    """Build a list of step-jump entries for the solver.

    Each entry describes the jump from one simulation step to the
    next, including cross-period jumps.

    Cross-period linkage for the first step of a period:

    * **anchor periods** (``(period, period) ∈ period__branch``): the
      nearest previous ANCHOR key in ``active_time_list`` order (skips
      branch periods, so a realized continuation period links to the
      previous realized period).  The solve's FIRST period keeps the
      cyclic wrap to the last dict key (a branch period in stochastic
      solves — retained quirk, consumed only by cyclic storage-binding
      paths).
    * **branch periods**: the nearest earlier period sharing the same
      time-branch in ``solve_branch__time_branch_list`` (a continuation
      branch period continues from the same branch's previous period);
      when no such period exists (the branching period's own fan) the
      period self-cycles on its own last step.
    """
    step_lengths: list[tuple] = []
    period_start_pos = 0
    period_counter = -1
    period_names = list(active_time_list)
    first_period_name = period_names[0]
    last_period_name = period_names[-1]
    for period, active_time in reversed(active_time_list.items()):
        period_counter -= 1
        period_last = len(active_time)
        block_last = len(active_time) - 1
        if period == first_period_name:
            previous_period_name = last_period_name
        else:
            previous_period_name = period_names[period_counter]
            if (period, period) in period__branch:
                # Anchor period: skip branch periods — link to the
                # nearest previous key that is itself an anchor.
                # Deterministic solves (every key an anchor) reduce to
                # the positional previous; when no earlier anchor
                # exists the positional previous is kept as fallback.
                pos = period_names.index(period)
                for k in range(pos - 1, -1, -1):
                    if (period_names[k], period_names[k]) in period__branch:
                        previous_period_name = period_names[k]
                        break
        for i, step in enumerate(reversed(active_time)):
            j = period_last - i - 1
            if j > 0:
                jump = active_time[j].index - active_time[j - 1].index
                if jump > 1:
                    step_lengths.insert(
                        period_start_pos,
                        (
                            period,
                            step.timestep,
                            active_time[j - 1].timestep,
                            active_time[block_last].timestep,
                            period,
                            active_time[j - 1].timestep,
                            jump,
                        ),
                    )
                    block_last = j - 1
                else:
                    step_lengths.insert(
                        period_start_pos,
                        (
                            period,
                            step.timestep,
                            active_time[j - 1].timestep,
                            active_time[j - 1].timestep,
                            period,
                            active_time[j - 1].timestep,
                            jump,
                        ),
                    )
            else:
                if (period, period) not in period__branch:
                    # Branch period: find the nearest EARLIER period
                    # sharing this period's time-branch — the
                    # continuation linkage (a continuation branch
                    # period continues from the same branch's previous
                    # period).  When none exists (the branching
                    # period's own fan: earlier periods carry only the
                    # realized time-branch), fall back to the
                    # self-cycle row on the period's own last step.
                    time_branch = None
                    for sb_tb in solve_branch__time_branch_list:
                        if sb_tb[0] == period:
                            time_branch = sb_tb[1]
                    past = False
                    found = False
                    previous_period_with_branch = None
                    for solve_period, _a_t in reversed(
                        active_time_list.items()
                    ):
                        if past:
                            for sb_tb in solve_branch__time_branch_list:
                                if (
                                    sb_tb[0] == solve_period
                                    and sb_tb[1] == time_branch
                                ):
                                    previous_period_with_branch = (
                                        solve_period
                                    )
                                    found = True
                            if found:
                                break
                        else:
                            if solve_period == period:
                                past = True
                    if found:
                        jump = (
                            active_time[j].index
                            - active_time_list[
                                previous_period_with_branch
                            ][-1].index
                        )
                        step_lengths.insert(
                            period_start_pos,
                            (
                                period,
                                step.timestep,
                                active_time[j - 1].timestep,
                                active_time[block_last].timestep,
                                previous_period_with_branch,
                                active_time_list[
                                    previous_period_with_branch
                                ][-1].timestep,
                                jump,
                            ),
                        )
                    else:
                        # No earlier same-time-branch period exists.  Two
                        # sub-cases (Slice E design §5.2):
                        #   * MID-HORIZON reveal — this branch copy's own
                        #     anchor period is NOT the first period, so a
                        #     shared pre-reveal trunk period precedes it.
                        #     The copy must inherit the shared end-of-trunk
                        #     storage state, so link its first step to the
                        #     nearest anchor STRICTLY BEFORE the copy's own
                        #     anchor period (two-stage storage-state
                        #     non-anticipativity).
                        #   * FIRST-PERIOD fan — the copy's anchor IS the
                        #     first period; no earlier anchor exists, so it
                        #     self-cycles on its own last step (byte-parity
                        #     with the pre-Slice-E behaviour).
                        # The search is anchored on the copy's OWN anchor
                        # period (via the (a, b) period__branch rows), NOT
                        # the copy's list index — an index-based search
                        # would find the copy's own realized sibling in the
                        # same calendar period (mid-horizon) or the first
                        # anchor at index 0 (first-period fan, breaking
                        # byte-parity).
                        prev_anchor = None
                        p_anchor = None
                        for a, b in period__branch:
                            if b == period and a != period:
                                p_anchor = a
                                break
                        if (p_anchor is not None and p_anchor in period_names
                                and active_time_list[p_anchor][-1].index < active_time[0].index):
                            # The anchor is a period label whose steps end before the copy's (a split
                            # realization roll: it holds the jump): the copy continues from its last step.
                            prev_anchor = p_anchor
                        elif p_anchor is not None and p_anchor in period_names:
                            pos_anchor = period_names.index(p_anchor)
                            for kk in range(pos_anchor - 1, -1, -1):
                                if (
                                    period_names[kk],
                                    period_names[kk],
                                ) in period__branch:
                                    prev_anchor = period_names[kk]
                                    break
                        elif p_anchor is not None:
                            # The anchor is a period label (no steps, not
                            # a key): walk the anchors in period__branch
                            # order back from it to the nearest one with
                            # steps.
                            pb_anchors = [a for a, b in period__branch if a == b]
                            if p_anchor in pb_anchors:
                                for a in reversed(pb_anchors[:pb_anchors.index(p_anchor)]):
                                    if a in period_names:
                                        prev_anchor = a
                                        break
                        if prev_anchor is not None:
                            jump = (
                                active_time[j].index
                                - active_time_list[prev_anchor][-1].index
                            )
                            step_lengths.insert(
                                period_start_pos,
                                (
                                    period,
                                    step.timestep,
                                    active_time[j - 1].timestep,
                                    active_time[block_last].timestep,
                                    prev_anchor,
                                    active_time_list[prev_anchor][
                                        -1
                                    ].timestep,
                                    jump,
                                ),
                            )
                        else:
                            jump = (
                                active_time[j].index - active_time[-1].index
                            )
                            step_lengths.insert(
                                period_start_pos,
                                (
                                    period,
                                    step.timestep,
                                    active_time[j - 1].timestep,
                                    active_time[block_last].timestep,
                                    period,
                                    active_time_list[period][-1].timestep,
                                    jump,
                                ),
                            )
                else:
                    jump = (
                        active_time[j].index
                        - active_time_list[previous_period_name][-1].index
                    )
                    step_lengths.insert(
                        period_start_pos,
                        (
                            period,
                            step.timestep,
                            active_time[j - 1].timestep,
                            active_time[block_last].timestep,
                            previous_period_name,
                            active_time_list[previous_period_name][
                                -1
                            ].timestep,
                            jump,
                        ),
                    )
    return step_lengths


def make_period_block(
    active_time_list: dict,
) -> tuple[list[tuple], list[tuple]]:
    """Build period_block_time and period_block_succ data.

    Blocks are maximal contiguous runs of active steps in the timeline
    — same detection rule as :func:`make_step_jump` (jump > 1 starts a
    new block).  Used by the ``bind_intraperiod_blocks`` storage
    binding method.

    Returns:
        period_block_time: ``[(period, block_first, step), ...]``,
            one row per active step.
        period_block_succ: ``[(period, block_first, block_first_next),
            ...]``, cyclic within period.
    """
    period_block_time: list[tuple] = []
    period_block_succ: list[tuple] = []

    for period, active_time in active_time_list.items():
        if not active_time:
            continue
        block_firsts_in_order: list[str] = [active_time[0].timestep]
        cur_block_first = active_time[0].timestep
        for j, step in enumerate(active_time):
            if (
                j > 0
                and active_time[j].index - active_time[j - 1].index > 1
            ):
                cur_block_first = step.timestep
                block_firsts_in_order.append(cur_block_first)
            period_block_time.append(
                (period, cur_block_first, step.timestep)
            )

        n_blocks = len(block_firsts_in_order)
        for i, b_first in enumerate(block_firsts_in_order):
            b_next = block_firsts_in_order[(i + 1) % n_blocks]
            period_block_succ.append((period, b_first, b_next))

    return period_block_time, period_block_succ


def make_steps(steplist: list, start: int, stop: int) -> list:
    """Return a slice of *steplist* from *start* to *stop* (inclusive)."""
    active_step = start
    steps: list = []
    while active_step <= stop:
        steps.append(steplist[active_step])
        active_step += 1
    return steps


def make_timeset_timeline(
    steplist: list, start: str, length: float
) -> list:
    """Build a timeset timeline from a steplist.

    Returns a slice of *steplist* starting at *start* and continuing
    for ``ceil(length)`` steps.
    """
    result: list = []
    startnum = steplist.index(start)
    for i in range(startnum, math.ceil(startnum + float(length))):
        result.append(steplist[i])
    return result


def separate_period_and_timeseries_data(
    timelines: dict,
    solve__period__timeset: dict,
    *,
    provider: "FlexDataProvider",
    work_folder: "Path | None" = None,
) -> None:
    """Split ``input/pdt_*.csv`` into per-period and per-timeseries shards.

    For each ``pdt_<X>.csv`` (currently ``pdt_commodity.csv`` and
    ``pdt_group.csv``), put two derived frames back onto the Provider:

    * ``input/pd_<X>`` — rows whose third column is a period identifier.
    * ``input/pt_<X>`` — rows whose third column is a timestep identifier.

    The discriminator is column-2 membership in the union of all
    timesteps (across all timelines) vs. all periods (from the
    ``solve__period__timeset`` map).

    *provider* is required: the cascade's Provider supplies the
    ``input/pdt_<X>`` frames and receives the two derived shards
    keyed under the same canonical ``<parent>/<stem>`` convention
    other writer-port modules use.  The source frame is read only from
    the Provider; the work folder is not read.
    """
    wf = Path(work_folder) if work_folder is not None else Path.cwd()

    inputfiles = ["pdt_commodity.csv", "pdt_group.csv"]
    timesteps: set[str] = set()
    for timeline in timelines.values():
        for step in timeline:
            timesteps.add(step[0])
    periods: set[str] = set()
    for period__timesets in solve__period__timeset.values():
        for period__timeset in period__timesets:
            periods.add(period__timeset[0])

    for inputfile in inputfiles:
        suffix = inputfile[4:-4]  # e.g. "commodity"
        in_path = wf / "input" / inputfile
        in_key = _provider_key(in_path)
        pd_key = _provider_key(wf / "input" / f"pd_{suffix}.csv")
        pt_key = _provider_key(wf / "input" / f"pt_{suffix}.csv")

        if not provider.has(in_key):
            # No source — skip the split.  Downstream consumers tolerate
            # missing keys.  Step 2.5: Provider-only — no disk fallback.
            continue
        df = provider.get(in_key)
        key_col = df.columns[2]
        pt_frame = df.filter(pl.col(key_col).is_in(timesteps))
        pd_frame = _rename_pdt_to_pd(
            df.filter(pl.col(key_col).is_in(periods))
        )
        provider.put(pt_key, pt_frame)
        provider.put(pd_key, pd_frame)


def _rename_pdt_to_pd(df: "pl.DataFrame") -> "pl.DataFrame":
    """Rename a ``pdt_<X>`` frame's last-two columns to the ``pd_<X>``
    convention: ``[..., 'period', 'pd_<X>_value']``.

    Legacy ``write_csv`` emitted ``headers[:-2] + ['period',
    f'pd_{headers[-1][3:]}']``; reproduce the same column-name
    transform on the frame so downstream readers (which key by
    position) see byte-identical column orderings.
    """
    cols = df.columns
    if len(cols) < 2:
        return df
    new_names = list(cols)
    new_names[-2] = "period"
    last = cols[-1]
    new_names[-1] = f"pd_{last[3:]}" if len(last) > 3 else last
    return df.rename(dict(zip(cols, new_names)))
