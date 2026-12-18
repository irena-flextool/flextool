"""The results of the stages of a market design (``specs/market_simulation/m6/spec.md``): schedules, stage prices,
imbalance, and the cost of the fixes' last-resort slacks.

A planning roll writes no result tables (the run's results are the realization's), so :class:`MarketReport` writes
its parts to ``output_raw/`` as the run goes (``engine.solve._run_model``), one parquet per roll:

* ``market_schedule__<roll>.parquet`` — a roll of a stage other than the realization: what its ``fixes`` select
  (``solve._fix_ledger.stage_schedule``: units online, flows and reserve awards in MW) as decided, before a later
  stage lowered or released it, on each clock step of its delivery window (the design's time steps; a stage step
  covers the clock steps that start in it);
* ``market_prices__<roll>.parquet`` — every roll of a stage: the node prices of its LP (``_prices`` ``price_t``,
  CUR/MWh) on the clock steps of its delivery window (a realization roll: its jump); none from an LP with integer
  variables (no duals).  A stochastic roll's price at a step of a fan is the probability-weighted mean over the
  forecasts (``pdt_branch_weight``);
* ``market_imbalance__<roll>.parquet`` — a realization roll: at its realized steps, its decision of each decision
  type a stage fixed minus the last fixed schedule — per clock step the latest write of any stage (by run order),
  as decided — whose duration-weighted mean over the step it takes when every clock step of the step has a value
  (the ledger's read rule).

Rows carry the stage, its rank in ``market_stages``, the run order of the roll and the clock slot; a schedule or price
of a clock step that several rolls of a stage hold (``fixing_duration`` longer than the jump) is the latest roll's
(:func:`read_market_parts`).

The write hook of a roll that writes results (``engine.output._writer.write_outputs_for_solve``) writes
``market_fix_slack__<roll>.parquet`` (:func:`write_fix_slack_report`): the part of each fix the roll's slack broke
(``vq_flow_fix``, ``vq_reserve_fix``) at its realized steps, in MW, and its cost in the step, MW · penalty · Δt ·
timestep_weight (OBJ. flow_fix_slack / reserve_fix_slack without the period factors, as the other per-step costs).
"""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import polars as pl

from flextool.engine.solve._fix_ledger import _utf8

if TYPE_CHECKING:
    from flextool.engine.solve._run_model._market_clock import StageRoll

SCHEDULE_PREFIX = "market_schedule"
PRICES_PREFIX = "market_prices"
IMBALANCE_PREFIX = "market_imbalance"
SLACK_PREFIX = "market_fix_slack"
#: The entity key columns of the decision types (``solve._fix_ledger.KEYS``), in one long frame (null where a type
#: has no such key).
ENTITY_COLUMNS = ("process", "source", "sink", "reserve", "upDown", "node")
#: The cost line of each kind of fix slack (``process_outputs`` cost tables).
SLACK_LINES = {"flow": "flow fix slack penalty", "reserve": "reserve fix slack penalty"}


def _long(kind: str, frame: pl.DataFrame) -> pl.DataFrame:
    """*frame* with the entity key columns of every decision type (null where *kind* has none) and ``kind``."""
    return frame.with_columns([pl.lit(kind, dtype=pl.Utf8).alias("kind")]
                              + [pl.lit(None, dtype=pl.Utf8).alias(c) for c in ENTITY_COLUMNS
                                 if c not in frame.columns])


def stage_prices(sol, flex_data, *, scale_the_objective: "float | None") -> "pl.DataFrame | None":
    """``[node, period, step, value, weight]``: the node prices of a solved roll (CUR/MWh, ``_prices``
    ``solution_node_prices``) and the branch weight of each step (1 without one); None when the LP gives no duals
    (integer variables)."""
    from flextool.engine.output._horizon_dump import _duals_valid
    from flextool.engine.output._prices import solution_node_prices

    if sol is None or flex_data is None or not _duals_valid(sol):
        return None
    s = 1.0 if scale_the_objective is None else float(scale_the_objective)
    prices = (solution_node_prices(sol, flex_data, inv_scale=1.0 / s)
              .filter(pl.col("price").is_not_null())
              .select(pl.col("n").alias("node"), pl.col("d").alias("period"), pl.col("t").alias("step"),
                      pl.col("price").alias("value")))
    bw = getattr(flex_data, "pdt_branch_weight", None)
    frame = getattr(bw, "frame", None)
    if frame is None or frame.height == 0:
        return prices.with_columns(weight=pl.lit(1.0))
    weight = _utf8(frame.select("d", "t", pl.col("value").cast(pl.Float64).alias("weight")), ("d", "t"))
    return (prices.join(weight.rename({"d": "period", "t": "step"}), on=["period", "step"], how="left")
            .with_columns(pl.col("weight").fill_null(1.0)))


def prices_on_timeline(prices: pl.DataFrame, labels: dict[str, str]) -> pl.DataFrame:
    """*prices* (:func:`stage_prices`) on the realized timeline of the design (``solve._fix_ledger.on_timeline``):
    a forecast period's rows under the label of its fan, the probability-weighted mean over the forecasts at each
    step; a step the roll also has in the label period itself takes that row."""
    own = prices.filter(~pl.col("period").is_in(list(labels))).select("node", "period", "step", "value")
    if not labels:
        return own
    fan = (prices.filter(pl.col("period").is_in(list(labels)))
           .with_columns(pl.col("period").replace(labels))
           .group_by("node", "period", "step")
           .agg(((pl.col("value") * pl.col("weight")).sum() / pl.col("weight").sum()).alias("value"))
           .join(own, on=["node", "period", "step"], how="anti"))
    return pl.concat([own, fan.select(own.columns)])


class MarketReport:
    """Writes the market parts of a run (module docstring) to *output_dir*; *clocks* ``{design: clock}``
    (``_market_clock.clock_steps``)."""

    def __init__(self, clocks: dict[str, list], output_dir: Path):
        from flextool.engine.solve._fix_ledger import FixLedger

        #: The fixes of each design as decided (written as the fix ledger is, never lowered or released).
        self._decided = {design: FixLedger(clock) for design, clock in clocks.items()}
        self._dir = Path(output_dir)

    def _write(self, prefix: str, name: str, frame: pl.DataFrame) -> None:
        self._dir.mkdir(parents=True, exist_ok=True)
        frame.write_parquet(self._dir / f"{prefix}__{name}.parquet")

    def _on_clock(self, ledger, frame: pl.DataFrame, roll: "StageRoll", name: str, order: int) -> pl.DataFrame:
        cols = [c for c in frame.columns if c not in ("slot", "value")]
        return (frame.join(ledger.cells, on="slot", how="inner")
                .select(pl.lit(roll.stage, dtype=pl.Utf8).alias("stage"), pl.lit(roll.rank).alias("rank"),
                        pl.lit(order).alias("order"), pl.lit(name, dtype=pl.Utf8).alias("roll"), *cols,
                        "slot", "period", pl.col("step").alias("time"), "value"))

    def after_roll(self, name: str, order: int, roll: "StageRoll", handoff, steps: dict, realized: dict,
                   labels: dict[str, str], held: "dict[str, pl.DataFrame] | None" = None) -> None:
        """The parts of the solved market roll *name* (run position *order*, its active time list *steps*, realized
        steps *realized*, forecast labels *labels*; ``solve._fix_ledger.forecast_labels``) from its *handoff*
        (``stage_schedule``, ``stage_prices``): a planning roll's schedule (a stochastic roll's reference forecast
        without the cells it held from an earlier fix, *held*, as the fix ledger takes it), every roll's prices, a realization roll's imbalance.  Called before the fix ledger takes the
        roll's schedule."""
        from flextool.engine.solve._fix_ledger import on_realized_cells, on_timeline, schedule_on_timeline

        timeline = on_timeline(steps, labels)
        schedule = getattr(handoff, "stage_schedule", None)
        if not roll.realization:
            self.planning_roll(name, order, roll, schedule_on_timeline(schedule, steps, labels, held), timeline)
        prices = getattr(handoff, "stage_prices", None)
        self.prices(name, order, roll, prices_on_timeline(prices, labels) if prices is not None else None, timeline)
        if roll.realization:
            self.realization_roll(name, order, roll, on_realized_cells(schedule, labels),
                                  on_timeline(realized, labels))

    def expire(self, design: str, hour: float) -> None:
        """Drop the decided fixes of the clock steps that end at or before *hour* (``FixLedger.expire``)."""
        self._decided[design].expire(hour)

    def planning_roll(self, name: str, order: int, roll: "StageRoll", schedule: "dict[str, pl.DataFrame] | None",
                      steps: dict) -> None:
        """The schedule of the planning roll *name* (*schedule* on the realized timeline, its steps *steps*)."""
        if schedule is None:
            return
        ledger = self._decided[roll.design]
        parts = [self._on_clock(ledger, _long(kind, frame), roll, name, order)
                 for kind, frame in ledger.on_clock(roll, schedule, steps).items()]
        ledger.write(roll, schedule, steps)
        parts = [p.select("stage", "rank", "order", "roll", "kind", *ENTITY_COLUMNS, "slot", "period", "time",
                          "value") for p in parts if p.height > 0]
        if parts:
            self._write(SCHEDULE_PREFIX, name, pl.concat(parts))

    def prices(self, name: str, order: int, roll: "StageRoll", prices: "pl.DataFrame | None", steps: dict) -> None:
        """The node prices of the roll *name* (:func:`prices_on_timeline`) over its delivery window."""
        if prices is None or prices.height == 0:
            return
        ledger = self._decided[roll.design]
        frame = ledger.on_clock(roll, {"price": prices}, steps)["price"]
        if frame.height > 0:
            self._write(PRICES_PREFIX, name, self._on_clock(ledger, frame, roll, name, order))

    def realization_roll(self, name: str, order: int, roll: "StageRoll",
                         decisions: "dict[str, pl.DataFrame] | None", steps: dict) -> None:
        """The imbalance of the realization roll *name*: its *decisions* (``stage_schedule`` of the decision types
        the design fixes, on the realized timeline) minus the last fixed schedule at its realized steps *steps*."""
        from flextool.engine.solve._fix_ledger import KEYS

        if not decisions:
            return
        held = self._decided[roll.design].read(steps)
        parts = []
        for kind, frame in decisions.items():
            schedule = held.get(kind)
            if frame is None or schedule is None or schedule.height == 0:
                continue
            on = [*KEYS[kind], "period", "step"]
            rows = (_utf8(frame, on).join(schedule.rename({"value": "scheduled"}), on=on, how="inner")
                    .select(*KEYS[kind], "period", pl.col("step").alias("time"), pl.col("value").alias("realized"),
                            "scheduled", (pl.col("value") - pl.col("scheduled")).alias("value")))
            if rows.height > 0:
                parts.append(_long(kind, rows))
        if parts:
            self._write(IMBALANCE_PREFIX, name, pl.concat(parts, how="diagonal").select(
                pl.lit(roll.stage, dtype=pl.Utf8).alias("stage"), pl.lit(order).alias("order"), "kind",
                *ENTITY_COLUMNS, "period", "time", "realized", "scheduled", "value"))


def _latest(frames: list[pl.DataFrame], keys: list[str]) -> "pl.DataFrame | None":
    frames = [f for f in frames if f.height > 0]
    if not frames:
        return None
    return (pl.concat(frames, how="vertical_relaxed").sort("order", maintain_order=True)
            .unique(subset=keys, keep="last", maintain_order=True))


def read_market_parts(output_dir: Path) -> dict[str, "pl.DataFrame | None"]:
    """``{"schedule", "prices", "imbalance"}``: the parts of a run (module docstring) unioned over its rolls, a key
    and clock step from the latest roll (run order) that has it; None without any."""
    out: dict[str, pl.DataFrame | None] = {}
    for kind, prefix, keys, order in (
            ("schedule", SCHEDULE_PREFIX, ["stage", "kind", *ENTITY_COLUMNS, "slot"], ["rank", "kind", "slot"]),
            ("prices", PRICES_PREFIX, ["stage", "node", "slot"], ["rank", "slot"]),
            ("imbalance", IMBALANCE_PREFIX, ["stage", "kind", *ENTITY_COLUMNS, "period", "time"], ["order"])):
        frame = _latest([pl.read_parquet(p) for p in sorted(Path(output_dir).glob(f"{prefix}__*.parquet"))], keys)
        out[kind] = frame.sort(order, maintain_order=True) if frame is not None else None
    return out


def fix_slack_rows(sol, flex_data) -> "pl.DataFrame | None":
    """``[kind, process, source, sink, reserve, upDown, node, period, time, mw, cost]`` of each fix the roll's slack
    broke (a slack above 0; the solution is read with its noise set to 0), on every step (a coarse process's value on each fine step of its coarse step): MW = vq · unitsize, cost =
    vq · price · Δt · timestep_weight (price: ``flow_fix_penalty`` / ``reserve_fix_penalty``, the model's); None
    without a slack."""
    from flextool.engine.model._reserve_market import reserve_fix_penalty
    from flextool.engine.model.core._flows import flow_fix_penalty
    from flextool.engine.output._coarse_flows import expand_coarse

    if sol is None or flex_data is None:
        return None
    specs = [spec for spec in (
        ("flow", "vq_flow_fix", "p_fix_flow", ("p", "source", "sink"), flow_fix_penalty),
        ("reserve", "vq_reserve_fix", "p_fix_reserve", ("p", "r", "ud", "n"), reserve_fix_penalty))
        if spec[1] in getattr(sol, "_vars", {}) and getattr(flex_data, spec[2], None) is not None]
    if not specs:
        # A roll without fixed market decisions has no slack (and its FlexData may have no p_unitsize).
        return None
    unitsize = _utf8(flex_data.p_unitsize.frame.select("p", pl.col("value").cast(pl.Float64).alias("__us")), ("p",))
    weight = (_utf8(flex_data.p_step_duration.frame.select("d", "t", pl.col("value").cast(pl.Float64).alias("__dt")),
                    ("d", "t")))
    tw = getattr(flex_data, "p_timestep_weight", None)
    if tw is not None and tw.frame.height > 0:
        weight = (weight.join(_utf8(tw.frame.select("d", "t", pl.col("value").cast(pl.Float64).alias("__tw")),
                                    ("d", "t")), on=["d", "t"], how="left")
                  .with_columns((pl.col("__dt") * pl.col("__tw").fill_null(1.0)).alias("__dt")).drop("__tw"))
    parts = []
    for kind, var, fix_name, entity, penalty in specs:
        fix = getattr(flex_data, fix_name)
        keys = [*entity, "d", "t"]
        slack = _utf8(sol.value(var).select(*keys, pl.col("value").cast(pl.Float64)), keys)
        cells = (_utf8(fix.frame.select(*keys, pl.col("value").cast(pl.Float64)), keys)
                 .join(slack.select(keys), on=keys, how="semi")
                 .join(unitsize, on="p", how="left")
                 .select(*keys, (pl.col("value") / pl.col("__us").fill_null(1.0)).alias("value")))
        priced = _utf8(penalty(flex_data, cells).select(*keys, "__price"), keys)
        lp = slack.join(priced, on=keys, how="inner").select(*keys, "__price", "value")
        fine = expand_coarse(lp, flex_data, name=var)
        rows = (fine.filter(pl.col("value") > 0.0)
                .join(unitsize, on="p", how="left").join(weight, on=["d", "t"], how="left")
                .select(*keys, (pl.col("value") * pl.col("__us").fill_null(1.0)).alias("mw"),
                        (pl.col("value") * pl.col("__price") * pl.col("__dt").fill_null(1.0)).alias("cost")))
        if rows.height == 0:
            continue
        names = {"p": "process", "r": "reserve", "ud": "upDown", "n": "node", "d": "period", "t": "time"}
        parts.append(_long(kind, rows.rename({k: v for k, v in names.items() if k in rows.columns})))
    if not parts:
        return None
    return pl.concat(parts, how="diagonal").select("kind", *ENTITY_COLUMNS, "period", "time", "mw", "cost")


def write_fix_slack_report(sol, flex_data, *, output_dir: Path, solve_name: str, provider=None
                           ) -> "pl.DataFrame | None":
    """Write ``market_fix_slack__<solve>.parquet`` (module docstring) with the rows of :func:`fix_slack_rows` at the
    steps the solve realizes; None (no file) without a slack."""
    from flextool.engine.output._reserve_report import _realized_steps

    rows = fix_slack_rows(sol, flex_data)
    if rows is None:
        return None
    steps = _realized_steps(flex_data, provider)
    if steps is not None:
        rows = rows.join(steps, on=["period", "time"], how="semi")
    rows = rows.select(pl.lit(solve_name, dtype=pl.Utf8).alias("solve"), *rows.columns)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows.write_parquet(output_dir / f"{SLACK_PREFIX}__{solve_name}.parquet")
    return rows


def read_fix_slack_parts(output_dir: Path, solve_order: "dict[str, int] | None" = None) -> "pl.DataFrame | None":
    """The ``market_fix_slack__<solve>.parquet`` parts unioned over the solves, a row (kind, entity, step) from the
    last solve (``solve_order``) that has it; None without any row."""
    frames = [f for f in (pl.read_parquet(p) for p in sorted(Path(output_dir).glob(f"{SLACK_PREFIX}__*.parquet")))
              if f.height > 0]
    if not frames:
        return None
    order = solve_order or {}
    frames.sort(key=lambda f: order.get(str(f["solve"][0]), -1))
    return (pl.concat(frames, how="vertical_relaxed")
            .unique(subset=["kind", *ENTITY_COLUMNS, "period", "time"], keep="last", maintain_order=True))
