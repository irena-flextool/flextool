"""The per-solve block frames a solved work folder carries (``solve_data/``).

The emitter (``flextool.engine.preprocess.emit._blocks``) writes four frames: ``entity_block`` (node -> its
``new_stepduration`` group, else ``default``), ``block_duration`` (each block's nominal step),
``block_step_duration`` (the default block's steps: the solve's own steps) and ``block_period_time_last`` (the
default block's last step of each period).  The model reads the node -> group map and the group steps; a coarse
node's steps are cut from the solve's own steps (``params._coarse``), so no per-group timeline is written.

* ``base``: one ``default`` block, hourly steps.
* ``lh2_three_region``: ``hourly_group`` (1 h) and ``daily_group`` (24 h) over a 168 h week; the electricity and
  battery nodes are hourly, the hydrogen nodes daily (the fixture's ``group__node`` and ``new_stepduration``).
"""
from __future__ import annotations

from pathlib import Path

import polars as pl

DEFAULT_BLOCK = "default"


def _check_single_block(sd: Path) -> None:
    eb = pl.read_csv(sd / "entity_block.csv")
    assert eb.height >= 1
    assert set(eb["block"].to_list()) == {DEFAULT_BLOCK}

    bd = pl.read_csv(sd / "block_duration.csv")
    assert dict(zip(bd["block"].to_list(), bd["step_duration"].to_list())) == {DEFAULT_BLOCK: 1.0}

    bsd = pl.read_csv(sd / "block_step_duration.csv")
    assert set(bsd["block"].unique().to_list()) == {DEFAULT_BLOCK}
    assert (bsd["step_duration"] == 1.0).all()

    # Units and connections have no block.
    assert not (sd / "process_side_block.csv").exists()


def _check_multi_block(sd: Path) -> None:
    period = "y2030"
    hourly, daily = "hourly_group", "daily_group"
    horizon = 168.0  # one week of hourly steps

    bd = pl.read_csv(sd / "block_duration.csv")
    assert dict(zip(bd["block"].to_list(), bd["step_duration"].to_list())) == {
        DEFAULT_BLOCK: 1.0, hourly: 1.0, daily: 24.0}

    eb = pl.read_csv(sd / "entity_block.csv")
    nb = dict(zip(eb["entity"].to_list(), eb["block"].to_list()))
    for n in ("elec_A", "elec_B", "elec_C", "battery_A", "battery_B", "battery_C", "coal_market"):
        assert nb[n] == hourly, (n, nb.get(n))
    for n in ("h2_A", "h2_B", "h2_C", "lh2_A", "lh2_B", "lh2_C"):
        assert nb[n] == daily, (n, nb.get(n))

    # Only the default block's steps: 168 hourly steps of the week.
    bsd = pl.read_csv(sd / "block_step_duration.csv")
    assert set(bsd["block"].unique().to_list()) == {DEFAULT_BLOCK}
    assert bsd.height == int(horizon)
    assert bsd["step_duration"].sum() == horizon

    last = pl.read_csv(sd / "block_period_time_last.csv")
    assert last.to_dicts() == [{"block": DEFAULT_BLOCK, "period": period,
                                "step": bsd.filter(pl.col("period") == period)["step"][-1]}]

    assert not (sd / "process_side_block.csv").exists()
    assert not (sd / "process_block.csv").exists()


def test_block_frames_single_block(scenario_workdir):
    _check_single_block(scenario_workdir("base") / "solve_data")


def test_block_frames_multi_block(scenario_workdir):
    _check_multi_block(scenario_workdir("lh2_three_region", db_fixture="lh2") / "solve_data")
