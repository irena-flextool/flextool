"""``BlockLayout.load_from_solve_data`` (``flextool.engine.preprocess.params._block_layout``): the per-solve block
frames of a solved work folder, read from a provider, into the node -> group map, the group steps and the default
block's timeline that the coarse-node frames and the storage boundary read.

``lh2_three_region``: ``hourly_group`` (1 h) holds the electricity and battery nodes, ``daily_group`` (24 h) the
hydrogen nodes; the solve's steps are hourly over one 168 h week (period ``y2030``).
"""
from __future__ import annotations

from pathlib import Path

from flextool.engine.preprocess.params._block_layout import (
    _BLOCK_CSV_STEMS,
    DEFAULT_BLOCK,
    BlockLayout,
)
from flextool.engine.preprocess._flex_data_provider import FlexDataProvider
from tests._support.provider import provider_from_csv_dirs


def _load_solve_data(sd: Path) -> BlockLayout:
    """``BlockLayout.load_from_solve_data`` on the block CSVs of a solved workdir's ``solve_data/``,
    put into a provider (the loader reads only the provider it is given)."""
    return BlockLayout.load_from_solve_data(
        sd, provider=provider_from_csv_dirs(solve_data_dir=sd, names=_BLOCK_CSV_STEMS))


def test_load_from_solve_data_multi_block(scenario_workdir) -> None:
    layout = _load_solve_data(scenario_workdir("lh2_three_region", db_fixture="lh2") / "solve_data")

    assert layout.block_step_duration == {DEFAULT_BLOCK: 1.0, "hourly_group": 1.0, "daily_group": 24.0}
    assert layout.node_block["elec_A"] == "hourly_group"
    assert layout.node_block["h2_A"] == "daily_group"
    assert layout.node_block["lh2_C"] == "daily_group"

    assert set(layout.per_block_timeline) == {DEFAULT_BLOCK}
    steps = layout.per_block_timeline[DEFAULT_BLOCK]["y2030"]
    assert len(steps) == 168 and all(dur == 1.0 for _step, dur in steps)
    assert layout.block_period_time_last_frame.rows() == [(DEFAULT_BLOCK, "y2030", steps[-1][0])]
    assert not layout.is_empty()


def test_load_from_solve_data_missing_keys_returns_empty() -> None:
    """``missing_ok=True`` (default): a provider without the block frames yields an empty layout."""
    layout = BlockLayout.load_from_solve_data(Path("no_such_directory"), provider=FlexDataProvider())
    assert layout.is_empty()
    assert layout.node_block == {} and layout.block_step_duration == {}
