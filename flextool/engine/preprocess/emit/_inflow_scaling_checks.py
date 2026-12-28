"""Input checks for the node inflow scaling methods.

``inflow_method`` ``scale_to_annual_flow``, ``scale_in_proportion`` and ``scale_to_annual_and_peak_flow`` rescale
the node's ``inflow`` per period (docs/how_to/basics.md "How to set the demand in a node"; docs/reference/nodes.md ``inflow_method``):

* ``scale_to_annual_flow``  — ``inflow · annual_flow / (|Σ inflow| / period share of year)``;
* ``scale_in_proportion``   — ``inflow · annual_flow / (|Σ inflow| / timeline duration in years)``;
* ``scale_to_annual_and_peak_flow`` — ``(peak/peak_old)·(1+c)·inflow − peak·c``, ``c`` set so the annual sum
  matches ``annual_flow``.

The scaling emitter (:mod:`._inflow_scaling`) drops every (node, period) whose ingredient is missing or zero, and
the node's inflow then silently becomes 0 in that period (no demand, objective near 0).  Worse, a
``scale_to_annual_and_peak_flow`` node without an ``inflow`` profile has ``peak_old = 0``: the slope term vanishes,
the profile's direction defaults to "supply" (the sign of an all-zero series is taken as ``+``), and the remaining
constant ``−peak·c`` equals ``+annual_flow / 8760`` whatever the sign of ``peak_inflow`` — a demand node becomes a
constant supply.  A ``peak_inflow`` of the opposite sign to the profile, or a negative ``annual_flow``, flips the
direction the same way.

:func:`check_inflow_scaling_inputs` runs per solve, per balance node with a scaling method and per period in use,
before any scaling frame is emitted.  Period values are read through :class:`~._pdt_lookup.PdLookup` (the same
period resolution as ``pdNode``, stochastic branch periods included).  Errors (``FlexToolConfigError``, all problems
of the solve in one message) for a result that is not what the method promises:

* ``annual_flow`` not given for the period, or negative;
* ``peak_inflow`` not given or 0 for the period (``scale_to_annual_and_peak_flow`` with ``annual_flow`` > 0);
* no ``inflow`` profile, or one that sums to 0 over the period where the method divides by that sum;
* ``peak_inflow`` with the opposite sign of the inflow profile's peak;
* none of these, and still no factor for the period: the node would silently have no inflow.

Warnings (printed once per node and run) where the result is well defined but likely unintended:

* ``annual_flow`` above ``|peak_inflow|`` times the time steps of a year (``8760 · S / H``: ``S`` the time steps of
  the period's complete solve, weighted, counted per original step on a solve with ``new_stepduration``; ``H`` their
  hours): no profile with that peak reaches the annual flow, so the scaled inflow exceeds ``peak_inflow`` at its
  off-peak steps;
* the scaled inflow changes direction (demand to supply or back) at steps where the original profile did not.

An explicit ``annual_flow`` of 0 is accepted (the inflow is 0 in that period).  A node whose inflow comes from
stochastic branch data (``pbt_node_inflow``) is not checked against its deterministic profile.
"""
from __future__ import annotations

from pathlib import Path

import polars as pl

from flextool import run_warnings
from flextool.engine.input._constants import HOURS_PER_YEAR
from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.engine.preprocess._provider_io import _provider_key
from flextool.engine.preprocess.emit._base_steps import (
    base_steps_of_solve_steps,
    complete_step_weights,
    complete_steps_by_period,
    read_new_step_base_steps,
    unequal_weight_periods,
)
from flextool.engine.preprocess.emit._pdt_lookup import PdLookup
from flextool.engine.preprocess.emit._vectorize import _value_lookup

_ANNUAL = "scale_to_annual_flow"
_PROPORTION = "scale_in_proportion"
_PEAK = "scale_to_annual_and_peak_flow"
_SCALING_METHODS = (_ANNUAL, _PROPORTION, _PEAK)
_BALANCE_TYPES = ("balance", "storage", "balance_within_period")


def _frame(provider, path: Path) -> pl.DataFrame | None:
    df = provider.get(_provider_key(path))
    return df if df is not None and df.height > 0 else None


def _col_strings(df: pl.DataFrame | None, idx: int) -> list[str]:
    if df is None:
        return []
    return [str(v) for v in df.get_column(df.columns[idx]).to_list() if v is not None and str(v) != ""]


def _fmt(v: float) -> str:
    return f"{v:.6g}"


def check_inflow_scaling_inputs(input_dir: Path, solve_data_dir: Path, *, provider,
                                frames: dict[str, pl.DataFrame]) -> None:
    """Raise / warn for scaling inputs that the inflow scaling cannot honour (see the module docstring).

    ``frames`` are the scaling frames of this solve (``ptNode_inflow.csv``, ``new_old_slope.csv``,
    ``new_old_section.csv``) from :func:`._inflow_scaling._compute_inflow_scaling_frames`.
    """
    from flextool.engine.preprocess.emit._mid_sets import derive_node_effective_type

    method_df = _frame(provider, solve_data_dir / "node__inflow_method.csv")
    if method_df is None:
        return
    pairs = [(str(n), str(m)) for n, m in method_df.select(method_df.columns[:2]).iter_rows()
             if m is not None and str(m) in _SCALING_METHODS]
    if not pairs:
        return
    node_types = derive_node_effective_type(input_dir, provider=provider)
    balance = set(node_types.filter(pl.col("type").cast(pl.Utf8).is_in(_BALANCE_TYPES))
                  .get_column("node").cast(pl.Utf8).to_list())
    pairs = [(n, m) for n, m in pairs if n in balance]
    if not pairs:
        return

    periods = _col_strings(_frame(provider, solve_data_dir / "period_in_use_set.csv"), 0)
    times = _col_strings(_frame(provider, solve_data_dir / "time.csv"), 0)
    pn = PdLookup(pd_csv=input_dir / "pd_node.csv", p_csv=input_dir / "p_node.csv",
                  period_branch_csv=solve_data_dir / "period__branch.csv", provider=provider)
    pd_node = {(r[0], r[1], r[2]): r[3] for r in _value_lookup(
        _frame(provider, solve_data_dir / "pdNode.csv"), (0, 1, 2), 3, ["node", "param", "period"], "value").iter_rows()}

    def _period_value(n: str, param: str, d: str) -> float | None:
        """``pdNode[n, param, d]`` (the value the scaling uses), or None when the input gives none for *d* (a 0
        in ``pdNode`` is the fallback of an unset parameter or of a period map without *d*)."""
        v = pd_node.get((n, param, d), 0.0)
        return v if v != 0 or pn.has(n, param, d) else None

    stochastic_nodes = set(_col_strings(_frame(provider, input_dir / "pbt_node_inflow.csv"), 0))
    explicit_nodes = set(_col_strings(_frame(provider, solve_data_dir / "pt_node_inflow.csv"), 0))
    full_timeline = {r[0]: r[1] for r in _value_lookup(
        _frame(provider, solve_data_dir / "node_full_timeline_flow.csv"), (0,), 1, ["node"], "value").iter_rows()}

    scaled_nodes = sorted({n for n, _m in pairs})
    pti = (_value_lookup(frames.get("ptNode_inflow.csv"), (0, 1), 2, ["node", "time"], "value")
           .filter(pl.col("node").is_in(scaled_nodes)))
    w_of = complete_step_weights(solve_data_dir, periods, provider=provider)
    weights = pl.DataFrame([(d, t, w) for (d, t), w in w_of.items()], orient="row",
                           schema={"period": pl.Utf8, "time": pl.Utf8, "w": pl.Float64})
    # A stochastic branch period's complete steps are its parent's (the mapping complete_hours_in_period uses).
    dtc_pairs = complete_steps_by_period(solve_data_dir, periods, provider=provider)
    dt_complete = pl.DataFrame({"period": [d for d, _t in dtc_pairs], "time": [t for _d, t in dtc_pairs]},
                               schema={"period": pl.Utf8, "time": pl.Utf8})

    def _weighted(steps: pl.DataFrame) -> pl.DataFrame:
        """Σ_t inflow[n, t] · w[d, t] over the (period, time) ``steps`` (the sums the methods divide by)."""
        return (pti.join(steps, on="time", how="inner")
                .join(weights, on=["period", "time"], how="left")
                .group_by(["node", "period"])
                .agg((pl.col("value") * pl.col("w").fill_null(1.0)).sum().alias("s")))

    period_frame = pl.DataFrame({"period": periods}, schema={"period": pl.Utf8})
    times_frame = pl.DataFrame({"time": times}, schema={"time": pl.Utf8})
    complete_sum = {(r[0], r[1]): r[2] for r in _weighted(dt_complete).iter_rows()}
    time_sum = {(r[0], r[1]): r[2] for r in _weighted(period_frame.join(times_frame, how="cross")).iter_rows()}
    # Original time steps per solve step (new_stepduration); empty → 1.  The peak is per original step and per
    # period: the extreme over the original steps behind the period's complete steps; a coarsened solve reads it from
    # the original series (input/pt_node_inflow, else the p_node constant).
    n_of, _absorbed = read_new_step_base_steps(solve_data_dir, provider=provider)
    base_steps = base_steps_of_solve_steps(solve_data_dir, provider=provider)
    const = {n: v for n, v in _value_lookup(_frame(provider, input_dir / "p_node.csv"), (0,), 2, ["node"], "value",
                                            param=(1, "inflow")).iter_rows()}
    peak_inflow = pti
    if n_of:
        peak_inflow = _value_lookup(_frame(provider, input_dir / "pt_node_inflow.csv"), (0, 1), 2, ["node", "time"],
                                    "value")
        explicit_nodes = set(peak_inflow.get_column("node").to_list())
    peak_nodes = sorted({n for n, m in pairs if m == _PEAK})
    node_const = pl.DataFrame({"node": peak_nodes, "const": [const.get(n, 0.0) for n in peak_nodes]},
                              schema={"node": pl.Utf8, "const": pl.Float64})
    original_steps = pl.DataFrame([(d, tb) for d, t in dtc_pairs for tb in base_steps.get(t, (t,))] if peak_nodes else [],
                                  schema={"period": pl.Utf8, "time": pl.Utf8}, orient="row")
    # (node, period) -> the highest and the lowest inflow of the period's original steps.
    extremes = {(n, d): (hi, lo) for n, d, hi, lo in (
        node_const.filter(pl.col("node").is_in(sorted(explicit_nodes)))
        .join(original_steps, how="cross")
        .join(peak_inflow, on=["node", "time"], how="left")
        .with_columns(pl.col("value").fill_null(pl.col("const")))
        .group_by("node", "period").agg(pl.col("value").max().alias("hi"), pl.col("value").min().alias("lo"))
        .iter_rows())}
    hours = {r[0]: r[1] for r in _value_lookup(
        _frame(provider, solve_data_dir / "complete_hours_in_period.csv"), (0,), 1, ["period"], "value").iter_rows()}
    share = {r[0]: r[1] for r in _value_lookup(
        _frame(provider, solve_data_dir / "complete_period_share_of_year_calc.csv"), (0,), 1, ["period"],
        "value").iter_rows()}
    unequal = unequal_weight_periods(dtc_pairs, w_of)

    def _old_peak(n: str, d: str) -> tuple[float, float]:
        """``(sign, peak)`` of the inflow profile in period *d* as the peak scaling reads them."""
        if n in explicit_nodes:
            hi, lo = extremes.get((n, d), (0.0, 0.0))
            sign = 1.0 if abs(hi) >= abs(lo) else -1.0
        else:
            hi = lo = const.get(n, 0.0)
            sign = 1.0 if hi >= 0 else -1.0
        return sign, hi if sign >= 0 else lo

    steps_of: dict[str, list[str]] = {}
    for d, t in dt_complete.iter_rows():
        steps_of.setdefault(d, []).append(t)
    peaks = [(n, d, v) for n in peak_nodes for d in periods if (v := _period_value(n, "peak_inflow", d))]
    flips = _direction_changes(
        pl.DataFrame(peaks, schema={"node": pl.Utf8, "period": pl.Utf8, "peak": pl.Float64}, orient="row"),
        _value_lookup(frames.get("new_old_slope.csv"), (0, 1), 2, ["node", "period"], "slope"),
        _value_lookup(frames.get("new_old_section.csv"), (0, 1), 2, ["node", "period"], "section"),
        dt_complete.with_columns(pl.col("time").replace_strict(n_of, default=1.0, return_dtype=pl.Float64).alias("n")),
        pti)

    def _steps_a_year(d: str) -> float:
        """``8760 · S_d / H_d``: time steps a year as the peak scaling counts them (8760 on 1 h steps)."""
        s_d = sum(n_of.get(t, 1.0) * w_of.get((d, t), 1.0) for t in steps_of.get(d, ()))
        h_d = hours.get(d, share.get(d, 0.0) * HOURS_PER_YEAR)
        return HOURS_PER_YEAR * (s_d / h_d if h_d != 0 else 1.0)

    # The (node, period) pairs that the scaling gave a factor (a pair without one gets no inflow).
    factors = {m: {(r[0], r[1]) for r in _value_lookup(frames.get(name), (0, 1), 2, ["node", "period"], "value")
                   .filter(pl.col("value") != 0).iter_rows()}
               for m, name in ((_ANNUAL, "period_flow_annual_multiplier.csv"),
                               (_PROPORTION, "period_flow_proportional_multiplier.csv"))}
    slope = _value_lookup(frames.get("new_old_slope.csv"), (0, 1), 2, ["node", "period"], "value")
    factors[_PEAK] = {(r[0], r[1]) for r in slope.iter_rows()}

    no_inflow_fix = ("give the node an inflow profile (negative values for a demand, positive for a supply), or "
                     "set inflow_method to no_inflow")
    errors: list[str] = []
    for n, m in pairs:
        for d in periods:
            where = f"node '{n}', inflow_method '{m}', period '{d}'"
            af = _period_value(n, "annual_flow", d)
            if af is None:
                errors.append(f"{where}: annual_flow is not given for this period; give annual_flow (a constant or "
                              "a map over periods that includes this period), or set inflow_method to use_original")
                continue
            if af < 0:
                errors.append(f"{where}: annual_flow is negative ({_fmt(af)}); annual_flow is the annual energy as a "
                              "positive number, the sign of inflow sets the direction (negative = demand)")
                continue
            if af == 0:
                continue
            peak = None
            if m == _PEAK:
                peak = _period_value(n, "peak_inflow", d)
                if not peak:
                    errors.append(f"{where}: peak_inflow is not given (or is 0) for this period; give peak_inflow "
                                  "with the sign of the inflow (negative for a demand)")
                    continue
            if n in stochastic_nodes:
                continue
            if m == _ANNUAL:
                if (d in unequal or full_timeline.get(n, 0.0) == 0) and complete_sum.get((n, d), 0.0) == 0:
                    errors.append(f"{where}: the inflow sums to 0 over the period's timesteps (no inflow profile?), "
                                  f"so it cannot be scaled to annual_flow {_fmt(af)}; {no_inflow_fix}")
                    continue
            elif m == _PROPORTION:
                if time_sum.get((n, d), 0.0) == 0:
                    errors.append(f"{where}: the inflow sums to 0 over the solve's timesteps (no inflow profile?), "
                                  f"so it cannot be scaled in proportion to annual_flow {_fmt(af)}; {no_inflow_fix}")
                    continue
            else:
                sign, old_peak = _old_peak(n, d)
                if old_peak == 0:
                    errors.append(f"{where}: the node has no inflow profile (all inflow is 0), so there is no shape "
                                  f"to scale to peak_inflow {_fmt(peak)} and annual_flow {_fmt(af)}; "
                                  f"{no_inflow_fix}")
                    continue
                if (peak > 0) != (sign > 0):
                    errors.append(f"{where}: peak_inflow {_fmt(peak)} has the opposite sign of the inflow profile's "
                                  f"peak {_fmt(old_peak)}; the scaling would turn "
                                  f"{'demand into supply' if sign < 0 else 'supply into demand'}. Give peak_inflow "
                                  "with the sign of the inflow (negative for a demand)")
                    continue
                _warn_peak(n, d, af, peak, flips.get((n, d)), _steps_a_year(d))
            if (n, d) not in factors[m]:
                errors.append(f"{where}: no scaling factor could be calculated from annual_flow {_fmt(af)} and the inflow, "
                              "so the node would have no inflow; check that the period has a timeset with time steps on "
                              "a timeline")
    if errors:
        raise FlexToolConfigError(
            "Inflow scaling cannot be applied:\n  - " + "\n  - ".join(errors)
            + "\nSee docs/how_to/basics.md 'How to set the demand in a node' for what each inflow_method needs.")


def _direction_changes(peaks: pl.DataFrame, slope: pl.DataFrame, section: pl.DataFrame, steps: pl.DataFrame,
                       inflow: pl.DataFrame) -> dict[tuple[str, str], tuple[int, float]]:
    """``{(node, period): (number of steps, furthest value)}`` of the scaled inflow ``slope · v − section · n`` that has
    the opposite direction of ``peak`` where the original inflow ``v`` has not.

    ``peaks`` ``(node, period, peak)``, ``slope`` / ``section`` ``(node, period, …)`` (a pair without them is left out),
    ``steps`` ``(period, time, n)`` with the ``n`` original steps of a solve step, ``inflow`` ``(node, time, value)``
    (no row = 0)."""
    s = pl.when(pl.col("peak") > 0).then(1.0).otherwise(-1.0)
    old = pl.col("value").fill_null(0.0)
    scaled = pl.col("slope") * old - pl.col("section") * pl.col("n")
    return {(n, d): (count, worst) for n, d, count, worst in (
        peaks.join(slope, on=["node", "period"], how="inner").join(section, on=["node", "period"], how="inner")
        .join(steps, on="period", how="inner").join(inflow, on=["node", "time"], how="left")
        .filter((s * old >= 0) & (s * scaled < -1e-9 * pl.col("peak").abs()))
        .group_by("node", "period").agg(pl.len(), scaled.sort_by(s * scaled).first().alias("worst"))
        .iter_rows())}


def _warn_peak(n: str, d: str, af: float, peak: float, flipped: tuple[int, float] | None, steps_a_year: float) -> None:
    """Warnings of ``scale_to_annual_and_peak_flow`` for a well-defined but likely unintended result.

    ``flipped`` is the entry of :func:`_direction_changes`; ``steps_a_year`` is ``8760 · S / H``.
    """
    reach = abs(peak) * steps_a_year
    if af > reach:
        run_warnings.warn("W-0510", n, per_run=True, details={n: (
            f"period '{d}': annual_flow {_fmt(af)} is above |peak_inflow| x {_fmt(steps_a_year)} time steps a year "
            f"= {_fmt(reach)}; no profile with peak {_fmt(peak)} reaches it")})
    if flipped is not None:
        count, worst = flipped
        run_warnings.warn("W-0511", n, per_run=True, details={n: (
            f"period '{d}': the scaled inflow changes direction at {count} timestep(s) (down to "
            f"{_fmt(worst)} against peak_inflow {_fmt(peak)}, annual_flow {_fmt(af)})")})
