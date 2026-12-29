"""The sets of a solve that vary by solve: its periods, steps and links between steps.

One list for both of its readers, as for the parameters (:mod:`._solve_parameters`): :func:`.read_sets.read_sets` makes the
index of each set over the whole solve, :func:`.persist_realized_slice.write_all_sets_realized_slice` writes the part that
the solve realizes.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import polars as pl

from flextool.process_outputs._fan_labels import fan_branch_labels, recourse_branch_labels, with_label_rows

if TYPE_CHECKING:
    from flextool.engine.preprocess.flex_data import FlexData


@dataclass(frozen=True)
class SolveSet:
    """The set *name* of a solve: *members* has a text column per level, named as the level (without the solve).

    *realized_by*: a member is realized with its step (``time``: its ``(period, time)``), or when the solve realizes the
    dispatch or the investment of its ``period``; ``invest``: the investment of its ``period``; ``decision``: that of its
    ``period_invest``.  ``all``: written whole."""

    name: str
    members: pl.DataFrame
    realized_by: str = "period"

    def realized(self, *, steps: pl.DataFrame, dispatch: set[str], invest: set[str]) -> pl.DataFrame:
        """The members that the solve realizes: its *steps* ``(period, time)``, the periods whose *dispatch* and whose
        *invest* ment it realizes.

        For the links between steps the step itself counts, not the one before it: the link of a roll's first step
        points into the roll before (the storage level comes over with the handoff, not with these sets)."""
        if self.realized_by == "all":
            return self.members
        if self.realized_by == "time":
            return self.members.join(steps, on=["period", "time"], how="semi", maintain_order="left")
        column, periods = {"period": ("period", dispatch | invest), "invest": ("period", invest),
                           "decision": ("period_invest", invest)}[self.realized_by]
        return self.members.filter(pl.col(column).is_in(sorted(periods)))


def members_of(frame: "pl.DataFrame | None", **levels: str) -> pl.DataFrame:
    """``{level: column}`` of *frame* as text; no members without the frame or one of the columns."""
    if frame is None or frame.height == 0 or not set(levels.values()) <= set(frame.columns):
        return pl.DataFrame(schema=dict.fromkeys(levels, pl.String))
    return frame.select(pl.col(column).cast(pl.String).alias(level) for level, column in levels.items())


def _periods(names: Iterable) -> pl.DataFrame:
    return pl.DataFrame({"period": [str(n) for n in dict.fromkeys(names)]}, schema={"period": pl.String})


def _solve_period_order(flex_data: "FlexData", branch_of: dict[str, str]) -> list[str]:
    """The periods of the solve in solve order: those of ``dt`` in its row order (periods in solve order, A1), a
    stochastic fan's label without steps of its own placed before its first branch period (``branch_of``:
    ``{branch period: label}``)."""
    dt = flex_data.dt
    periods = [str(d) for d in dt["d"].unique(maintain_order=True).to_list()] if dt is not None and dt.height else []
    order: list[str] = []
    for d in periods:
        label = branch_of.get(d)
        if label is not None and label not in periods and label not in order:
            order.append(label)
        order.append(d)
    return order


def solve_sets(flex_data: "FlexData") -> list[SolveSet]:
    """The solve-keyed sets of the solve (module docstring)."""
    in_use = getattr(flex_data, "period_in_use_set", None)
    fan_branch_of = fan_branch_labels(flex_data)
    branches = getattr(flex_data, "period_branch_full", None)
    forecast = [] if branches is None else [b for d, b in branches.select("d", "b").iter_rows() if b != d]
    return [
        *_realized_periods(flex_data, fan_branch_of),
        # The periods that hold something of the solve; the look-ahead is cut off in the realized part.
        SolveSet("period_in_use", members_of(in_use, period="d") if in_use is not None
                 else members_of(flex_data.dt, period="d").unique(maintain_order=True)),
        *_lead_times(flex_data),
        *_links(flex_data),
        # Empty: no FlexData field has them.
        SolveSet("period__time_first", members_of(None, period="d", time="t"), "time"),
        SolveSet("period_first_of_solve", members_of(None, period="d")),
        # The forecast-branch periods of the solve's stochastic fans (``b`` of every ``(d, b)`` row of ``period__branch``
        # with ``b != d``): ``drop_levels`` removes the unrealized ones from every output.  And the period labels of the
        # fans: the investment costs of the capacity that starts to operate in a fan are reported at its label
        # (calc_costs).  Both of every solve, realized or not; empty for a deterministic solve.
        SolveSet("forecast_period", _periods(forecast), "all"),
        SolveSet("fan_label_period", _periods(fan_branch_of.values()), "all"),
    ]


def _realized_periods(flex_data: "FlexData", fan_branch_of: dict[str, str]) -> list[SolveSet]:
    """The steps and periods the solve realizes, and its investment options.

    The steps are ``flex_data.realized_dispatch``: without it we cannot tell realized steps from look-ahead ones, and the
    solve has none.

    ``d_realize_invest``: the periods in which investments *or retirements* are decided and realized (a model that only
    retires has no investment option).  The options also cover the look-ahead, so they are cut to the periods whose
    dispatch the solve realizes and to its realized investment periods (``realized_invest_periods``, which need not be
    within ``realized_periods``; a solve that realizes no dispatch, a forecasts-only fan, has only these: the labels of its
    fans).  Without either source (FlexData built by hand) nothing is cut.

    Under ``investments_after_reveal_period`` the reveal period's investment and retirement are decided on the forecast
    copies of the period (one value in all of them): their rows are also read at the fan's label, the realized period
    whose branch-weighted decision ``v_invest_fan`` / ``v_divest_fan`` carries (``_fan_labels.with_label_rows``).  The
    copies of a look-ahead period map to an unrealized label and are cut."""
    steps = members_of(flex_data.realized_dispatch, period="period", time="step")
    realized = set(steps["period"].to_list())
    in_dt = [] if flex_data.dt is None else flex_data.dt["d"].cast(pl.String).unique(maintain_order=True).to_list()
    # In the order of ``dt``: ``realized_dispatch`` can have the periods in another one.
    dispatch = [d for d in in_dt if d in realized] if in_dt else sorted(realized)
    options = {name: members_of(with_label_rows(frame, fan_branch_of, ("d",)), entity="e", period="d")
               for name, frame in (("ed_invest", flex_data.ed_invest_set), ("ed_divest", flex_data.ed_divest_set))}
    also = flex_data.realized_invest_periods
    allowed = set(dispatch) | {str(d) for d in also or ()} if dispatch or also is not None else None
    invest = [d for d in dict.fromkeys(d for option in options.values() for d in option["period"].to_list())
              if allowed is None or d in allowed]
    # A solve that realizes no dispatch reports its realized investment periods (the period labels of a forecasts-only
    # fan).  In the solve's period order: the capacity, retirement and cost tables take their rows and "the period
    # before" from this order (``_run_order.run_periods``).
    rank = {d: i for i, d in enumerate(_solve_period_order(flex_data, fan_branch_of))}
    either = sorted(dict.fromkeys([*dispatch, *invest, *(map(str, also or ()) if not dispatch else ())]),
                    key=lambda d: rank.get(d, len(rank)))
    return [SolveSet("dt_realize_dispatch", steps, "time"),
            SolveSet("d_realized_period", _periods(dispatch)),
            SolveSet("d_realize_invest", _periods(invest)),
            SolveSet("d_realize_dispatch_or_invest", _periods(either)),
            *(SolveSet(name, members, "invest") for name, members in options.items())]


def _lead_times(flex_data: "FlexData") -> list[SolveSet]:
    """The period in which the capacity of an investment decision starts to operate, and the periods in which it is in
    construction.  Only a solve with a construction lead time has them (else the decision comes online in its own
    period).  The fan's investment of a recourse solve is reported at its label (``v_invest_fan``): the start of operation
    of a branch decision is also read at the labels.  Both periods can be look-ahead periods of the deciding solve."""
    out = []
    for name in ("edd_invest_commission", "edd_invest_in_construction"):
        frame = members_of(getattr(flex_data, name, None), e="e", d_invest="d_invest", d="d")
        if name == "edd_invest_commission":
            frame = with_label_rows(frame, recourse_branch_labels(flex_data), ("d_invest", "d"))
        out.append(SolveSet(name, members_of(frame, entity="e", period_invest="d_invest", period="d"), "decision"))
    return out


def _links(flex_data: "FlexData") -> list[SolveSet]:
    """The steps before each step of the solve, for the storages and the ramps.  Sorted by the names where they come out
    of joins, so that they have the same order on every run."""
    steps = {"period": "d", "time": "t"}
    all_links = flex_data.dtttdt
    has = [] if all_links is None else all_links.columns
    lags = members_of(all_links, **steps, **{c: c for c in ("t_previous", "t_previous_within_timeset", "d_previous",
                                                          "t_previous_within_solve") if c in has or
                                           (c == "t_previous" and not has)})
    of_step = ["period", "time"]

    # The bind_within_period predecessor of each step in its own period (the first step wraps to the period's own last
    # step): the model's lag.
    within_period = members_of(getattr(flex_data, "dtttdt_within_period", None), **steps,
                             t_previous_within_period="t_previous_within_period").sort(of_step)

    # The bind_within_solve predecessors that differ from dtttdt's (with a stochastic fan in the solve's first period, the
    # first step of each root forecast continues from the last step of its own path): the model's lag.
    of_solve = {**steps, "d_previous": "d_previous", "t_previous_within_solve": "t_previous_within_solve"}
    within_solve = members_of(getattr(flex_data, "dtttdt_within_solve", None) if all_links is not None else None, **of_solve)
    if within_solve.height:
        within_solve = within_solve.join(members_of(all_links, **of_solve), on=within_solve.columns, how="anti").unique().sort(of_step)

    # The step each step's ramp is measured from: the adjacent predecessor in the solve or, at the first step of a
    # continuation roll, the previous roll's last realized step.  Steps without one have no ramp.  ``ramp_carry``: the
    # links of the second kind (not those of a step that also has an adjacent one): the model builds their ramp rows
    # whatever the ramp room (``core._ramp._ramp_rows``), and the ramp envelope reads them for the same rule.
    before = {**steps, "period_previous": "d_previous", "time_previous": "t_previous"}
    linked = members_of(getattr(flex_data, "dt_ramp_link", None), **before)
    carried = members_of(getattr(flex_data, "dt_ramp_carry", None), **before)

    return [
        SolveSet("dtttdt", lags, "time"),
        SolveSet("dtt_within_period", within_period, "time"),
        SolveSet("dtt_within_solve", within_solve, "time"),
        SolveSet("dtt", lags.select("period", "time", "t_previous").unique().sort(pl.all()), "time"),
        SolveSet("ramp_link", pl.concat([linked, carried]).unique().sort(of_step), "time"),
        SolveSet("ramp_carry", carried.join(linked, on=of_step, how="anti").unique().sort(of_step), "time"),
        SolveSet("node_state_prev", _state_links(flex_data), "time"),
    ]


def _state_links(flex_data: "FlexData") -> pl.DataFrame:
    """The step whose state each storage step starts from in the storage balance (``_self_discharge.state_links`` /
    ``previous_steps``, the lags of ``core._node_balance._state_change_terms``): the chronological predecessor, or the step
    a binding method relinks it to (bind_within_timeblock wraps the first step of a timeblock to the timeblock's last
    step).  A step without a row starts from a fixed / carried state or the free state of a representative block.  The
    ramp envelope caps the storage room toward a step with the state that step starts from."""
    from flextool.engine.model._common import _has_rows
    from flextool.engine.model._self_discharge import previous_steps, state_links

    levels = {"node": "n", "period": "d", "time": "t", "period_prev": "d_prev", "time_prev": "t_prev"}
    representative = _has_rows(getattr(flex_data, "nodeState_rp", None))
    if not representative and not _has_rows(getattr(flex_data, "nodeState", None)):
        return members_of(None, **levels)
    links = previous_steps(state_links(flex_data, has_rp=representative,
                                       has_nsb=_has_rows(getattr(flex_data, "nodeStateBlock", None))))
    return members_of(links, **levels).unique().sort("node", "period", "time")
