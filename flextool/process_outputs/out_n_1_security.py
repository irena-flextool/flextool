"""The results of N-1 security (``transfer_method`` *dc_power_flow_n_1*): the lines after their worst outages and the power that the
outages lose that split the network.

The engine evaluates both per solve (:mod:`flextool.engine.output._n_1_report`); here they become tables.  Numbers and names of
outages are in tables of their own.
"""
from __future__ import annotations

import polars as pl

from flextool import run_warnings
from flextool.result_table import ResultTable

#: The parameters of ``n_1_loading_dt_e`` / ``n_1_loading_d_e`` and of ``n_1_worst_outage_dt_e`` / ``n_1_worst_outage_d_e``, in column
#: order.
LOADING_PARAMETERS = ("loading", "flow_after", "rating_after", "overload")
PERIOD_PARAMETERS = ("loading_max", "overload_hours", "overload_energy")
WORST_PARAMETERS = ("outage", "overload_outage")
PERIOD_WORST_PARAMETERS = ("outage", "outage_kind", "time", "overload_outage", "overload_outage_kind", "overload_time")
#: The line of the cost tables with the price of the overloads.
COST_LINE = "N-1 overload penalty"
#: Loadings closer than this, and overloads closer than this share, are equal: the period shows the first step of them.
TIE = 1e-6


def _wide(report: pl.DataFrame, parameters: tuple[str, ...], rows: list[str], name: str, all_rows: pl.DataFrame) -> ResultTable:
    """The columns *parameters* of *report* as the table *name*: *rows* by (connection, parameter), the parameters of a connection
    side by side."""
    parts = [ResultTable.from_long(report.with_columns(parameter=pl.lit(parameter)), rows=rows, columns=["connection", "parameter"],
                                   value=parameter, all_rows=all_rows, name=name) for parameter in parameters]
    lines = report.select("connection").unique().sort("connection")
    order = lines.join(pl.DataFrame({"parameter": parameters}), how="cross", maintain_order="left_right")
    return parts[0].beside(*parts[1:]).pick(order)


def _with_loading(report: pl.DataFrame) -> pl.DataFrame:
    """*report* with ``loading`` = |flow_after| / rating_after; empty where the rating is 0."""
    return report.with_columns(loading=pl.when(pl.col("rating_after") > 0.0).then(pl.col("flow_after").abs() / pl.col("rating_after")))


def by_period(report: pl.DataFrame, period_share: ResultTable) -> pl.DataFrame:
    """``(period, connection, *PERIOD_PARAMETERS, *PERIOD_WORST_PARAMETERS)`` of the steps *report* (in the order of the run)::

        loading_max     = max_t loading                                      its first step gives outage, outage_kind and time
        overload_hours  = Σ_{t: overload > 0} hours / period_share            hours a year
        overload_energy = Σ_t priced · hours / period_share                   MWh a year; times the penalty it is the cost

    The first step of the largest overload gives overload_outage, overload_outage_kind and overload_time, empty without an
    overload.  A line without a loading in the whole period (its rating is 0) shows that step in all of them.  loading_max and overload_hours are empty
    where N-1 security did not check the line in some step (its overload is empty there)."""
    keys = ["period", "connection"]
    known = pl.col("overload").is_not_null().all()
    fullest = pl.col("loading").fill_null(-1.0)
    largest = pl.col("overload") >= pl.col("overload").max().over(keys) * (1.0 - TIE)
    first = (report.filter(fullest >= fullest.max().over(keys) - TIE).filter(pl.col("loading").is_not_null() | largest)
             .group_by(keys, maintain_order=True).agg(pl.col("outage", "outage_kind", "time").first()))
    over = (report.filter(largest & (pl.col("overload") > 0.0)).group_by(keys, maintain_order=True)
            .agg(pl.col("overload_outage", "overload_outage_kind").first(), overload_time=pl.col("time").first()))
    share = period_share.long().rename({"value": "share"}).select("period", "share")
    return (report.group_by(keys, maintain_order=True)
            .agg(loading_max=pl.when(known).then(pl.col("loading").max()), overload_hours=pl.when(known).then(pl.col("hours").filter(pl.col("overload") > 0.0).sum()),
                 overload_energy=(pl.col("priced") * pl.col("hours")).sum())
            .join(share, on="period", how="left", maintain_order="left")
            .with_columns(pl.col("overload_hours", "overload_energy") / pl.col("share")).drop("share")
            .join(first, on=keys, how="left", maintain_order="left").join(over, on=keys, how="left", maintain_order="left"))


def warn_not_secure(lines: "pl.DataFrame | None", uncovered: "pl.DataFrame | None") -> None:
    """One warning per solve (the rolls of a rolling solve are one) that is not N-1 secure in its realized steps: with an overload in the report
    *lines* (``n_1_line``), of which it names the largest with its line and outage, or a loss that reserve does not cover in the report *uncovered*
    (``n_1_uncovered``), of which it names the largest; or that is not known to be, because lines are not checked in some of them (no ``overload``)."""
    found: dict[str, list[str]] = {}
    names: dict[str, list[str]] = {}
    unchecked: dict[str, str] = {}
    if lines is not None:
        without = lines.filter(pl.col("overload").is_null()).with_columns(pl.col("solve").map_elements(run_warnings.complete_solve, return_dtype=pl.Utf8))
        for (solve,), rows in without.group_by("solve", maintain_order=True):
            named = rows["connection"].unique().sort().to_list()
            names[solve] = list(named)
            unchecked[solve] = (f"{len(named)} line{'' if len(named) == 1 else 's'} not checked in {rows.select('period', 'time').n_unique()} steps, "
                                "because the solve leaves out whole units and built a line of the network in part")
    for report, value, what, text in (
            (lines, "overload", "connection", "{n} lines, {steps} steps, worst {worst:.4g} MW on {connection} after {overload_outage}"),
            (uncovered, "uncovered", "outage", "reserve does not cover {n} outage{s}, {steps} steps, worst {worst:.4g} MW after {outage}")):
        if report is None:
            continue
        solves = {name: run_warnings.complete_solve(name) for name in report["solve"].unique().to_list()}
        over = report.filter(pl.col(value) > 0.0).with_columns(solve=pl.col("solve").replace(solves))
        for (solve,), rows in over.group_by("solve", maintain_order=True):
            worst = rows.sort(value, descending=True, maintain_order=True).row(0, named=True)
            named = rows[what].unique().sort().to_list()
            names.setdefault(solve, []).extend(named)
            found.setdefault(solve, []).append(text.format(
                n=len(named), s="" if len(named) == 1 else "s", steps=rows.select("period", "time").n_unique(), worst=worst[value], **{k: worst[k] for k in worst if k != value}))
    for solve, texts in found.items():
        run_warnings.warn_grouped("W-0411", list(dict.fromkeys(names[solve])), solve=solve,
                                  found="is not N-1 secure: " + "; ".join([*texts, *([unchecked[solve]] if solve in unchecked else [])]))
    for solve, text in unchecked.items():
        if solve not in found:
            run_warnings.warn_grouped("W-0411", names[solve], solve=solve, found=f"is not known to be N-1 secure: {text}")


def warn_unserved(unserved: "pl.DataFrame | None") -> None:
    """One warning per solve (the rolls of a rolling solve are one) with unserved energy in its realized steps that N-1 security can be the cause of (the report
    ``n_1_unserved``).  It names the nodes, the largest one in a step, and how to find out."""
    if unserved is None or unserved.height == 0:
        return
    of_solve = unserved.with_columns(pl.col("solve").map_elements(run_warnings.complete_solve, return_dtype=pl.Utf8))
    for (solve,), rows in of_solve.group_by("solve", maintain_order=True):
        worst = rows.sort("unserved", descending=True, maintain_order=True).row(0, named=True)
        run_warnings.warn_grouped("W-0419", rows["node"].unique().sort().to_list(), solve=solve,
                                  found="{steps} steps, worst {unserved:.4g} MW at {node} in {period}, {time}; to find out, solve with reduce_network_detail_method n_1 "
                                        "or a lower penalty_n_1_overload".format(steps=rows.select("period", "time").n_unique(), **worst))


def overload_sample(v) -> ResultTable:
    """The overloads that the model paid for, MWh by period and line: Σ_t priced · step_duration · timestep_weight, on the scale of the other slacks of
    ``summary_solve.csv``.  Without a column in a run without one."""
    lines = getattr(v, "n_1_line", None)
    if lines is None:
        lines = pl.DataFrame(schema={"period": pl.String, "connection": pl.String, "priced": pl.Float64, "hours": pl.Float64})
    paid = (lines.filter(pl.col("priced") > 0.0).group_by("period", "connection", maintain_order=True).agg(overload=(pl.col("priced") * pl.col("hours")).sum()))
    return ResultTable.from_long(paid, rows=["period"], columns=["connection"], value="overload", all_columns=paid.select("connection").unique().sort("connection"),
                                 name="n_1_overload_d_sample")


def overload_penalty(v, steps: pl.DataFrame) -> ResultTable:
    """The price of the overloads: CUR in each of *steps* (step_duration and timestep_weight in it) by line (level ``process``), 0 in a
    step without one.  Without a column in a run without an overload, so that the cost tables of such a run keep their columns."""
    lines = getattr(v, "n_1_line", None)
    if lines is None:
        lines = pl.DataFrame(schema={"period": pl.String, "time": pl.String, "connection": pl.String, "cost": pl.Float64})
    paid = lines.filter(pl.col("cost") != 0.0).rename({"connection": "process"})
    return ResultTable.from_long(paid, rows=["period", "time"], columns=["process"], value="cost", all_rows=steps,
                                 all_columns=paid.sort("process"), name=COST_LINE).filled(0.0)


def n_1_security(par, s, v, r, debug):
    """The tables of N-1 security, over the realized steps:

    * ``n_1_loading_dt_e`` (connection, parameter): *loading*, the flow after the worst outage divided by the rating after it;
      *flow_after* and *rating_after* [MW], and *overload* [MW], the largest flow above the rating after any outage;
    * ``n_1_worst_outage_dt_e`` (connection, parameter): the names of the *outage* of the loading and of the *overload_outage*;
    * ``n_1_loading_d_e`` and ``n_1_worst_outage_d_e``, per period (:func:`by_period`);
    * ``n_1_lost_dt_e`` / ``n_1_lost_d_e`` outage: the power [MW] that an outage loses which splits the network, and the largest of the
      period.

    A step of a solve that left N-1 security out is empty, and so are the loadings of a line in a step in which it is not checked."""
    results = []
    steps = s.dt_realize_dispatch
    periods = steps.select("period").unique(maintain_order=True)
    lines = getattr(v, "n_1_line", None)
    warn_not_secure(lines, getattr(v, "n_1_uncovered", None))
    warn_unserved(getattr(v, "n_1_unserved", None))
    if lines is not None and lines.height > 0:
        lines = _with_loading(steps.join(lines, on=["period", "time"], how="inner", maintain_order="left_right"))
        period = by_period(lines, par.complete_period_share_of_year)
        results += [
            _wide(lines, LOADING_PARAMETERS, ["period", "time"], "n_1_loading_dt_e", steps),
            _wide(lines, WORST_PARAMETERS, ["period", "time"], "n_1_worst_outage_dt_e", steps),
            _wide(period, PERIOD_PARAMETERS, ["period"], "n_1_loading_d_e", periods),
            _wide(period, PERIOD_WORST_PARAMETERS, ["period"], "n_1_worst_outage_d_e", periods)]
    lost = getattr(v, "n_1_lost", None)
    if lost is not None and lost.height > 0:
        outages = lost.select("outage").unique().sort("outage")
        largest = lost.group_by("period", "outage", maintain_order=True).agg(pl.col("lost").max())
        results += [
            ResultTable.from_long(lost, rows=["period", "time"], columns=["outage"], value="lost", all_rows=steps, all_columns=outages,
                                  name="n_1_lost_dt_e"),
            ResultTable.from_long(largest, rows=["period"], columns=["outage"], value="lost", all_rows=periods, all_columns=outages,
                                  name="n_1_lost_d_e")]
    return [(table, table.name) for table in results]
