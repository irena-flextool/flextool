"""Unit tests for ``flextool.engine.preprocess.emit._blocks``.

The module's public surface: ``derive_blocks``, ``derive_block_boundaries``, ``validate_group_membership`` and
``emit_block_data``.  These tests cover the pure Python layer only; the frames of solved work folders are checked in
``tests/engine/test_block_preprocessing_invariants.py``.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from flextool.engine.preprocess.emit._blocks import (
    BlockAssignments,
    BlockBoundaries,
    BlockTimelines,
    DEFAULT_BLOCK,
    derive_block_boundaries,
    derive_blocks,
    emit_block_data,
    validate_group_membership,
)
from flextool.engine.preprocess._flex_data_provider import FlexDataProvider
from flextool.engine.input._solve_state import FlexToolConfigError


# ---------------------------------------------------------------------------
# derive_blocks
# ---------------------------------------------------------------------------


class TestDeriveBlocksDefaultCase:
    """When no group carries ``new_stepduration``, every node lands in
    ``"default"`` and the step duration matches the solve's timeline."""

    def test_all_entities_in_default_block(self) -> None:
        ba = derive_blocks(
            solve="invest",
            solve_config=None,
            timeline_config=None,
            nodes=["electricity", "hydrogen"],
            resolution_groups={},
            group_node=[("co2_cap", "electricity")],
        )

        assert ba.node_block == {
            "electricity": DEFAULT_BLOCK,
            "hydrogen": DEFAULT_BLOCK,
        }
        # Only the default block in the duration table.
        assert set(ba.block_step_duration) == {DEFAULT_BLOCK}


class TestDeriveBlocksTwoBlocks:
    """Hand-crafted fixture: one hourly group (block=hourly), one daily
    group (block=daily)."""

    def test_nodes_take_their_group_block(self) -> None:
        """Each node takes its new_stepduration group's block; units and
        connections have no block (their flows live on the solve's steps)."""
        ba = derive_blocks(
            solve="invest",
            solve_config=None,
            timeline_config=None,
            nodes=["elec_node", "h2_node", "other"],
            resolution_groups={"hourly": 1.0, "daily": 24.0},
            group_node=[
                ("hourly", "elec_node"),
                ("daily", "h2_node"),
            ],
        )
        assert ba.node_block == {"elec_node": "hourly", "h2_node": "daily", "other": DEFAULT_BLOCK}
        assert ba.block_step_duration == {
            DEFAULT_BLOCK: 1.0,
            "hourly": 1.0,
            "daily": 24.0,
        }
        assert not hasattr(ba, "process_block_in")


# ---------------------------------------------------------------------------
# validate_group_membership
# ---------------------------------------------------------------------------


class TestValidateGroupMembership:
    """Membership rules — at most one resolution-group and at most one
    decomposition-group per entity."""

    def test_double_resolution_raises(self) -> None:
        with pytest.raises(FlexToolConfigError) as excinfo:
            validate_group_membership(
                group_unit=[("hourly", "u1"), ("daily", "u1")],
                group_connection=[],
                group_node=[],
                resolution_groups={"hourly": 1.0, "daily": 24.0},
                decomposition_groups={},
            )
        assert "u1" in str(excinfo.value)
        assert "hourly" in str(excinfo.value)
        assert "daily" in str(excinfo.value)

    def test_double_decomposition_raises(self) -> None:
        with pytest.raises(FlexToolConfigError) as excinfo:
            validate_group_membership(
                group_unit=[],
                group_connection=[],
                group_node=[
                    ("r1", "n1"),
                    ("r2", "n1"),
                ],
                resolution_groups={},
                decomposition_groups={
                    "r1": "benders_regional",
                    "r2": "benders_regional",
                },
            )
        assert "n1" in str(excinfo.value)

    def test_regular_groups_unconstrained(self) -> None:
        """Membership in many regular (non-resolution, non-decomp)
        groups is always fine — no raise."""
        validate_group_membership(
            group_unit=[("co2_cap", "u1"), ("reserve_up", "u1"), ("inertia", "u1")],
            group_connection=[],
            group_node=[("co2_cap", "n1"), ("reserve_up", "n1")],
            resolution_groups={},
            decomposition_groups={"r1": "none"},
        )  # no raise

    def test_one_resolution_plus_one_decomposition_ok(self) -> None:
        """An entity may be in one resolution-group and one
        decomposition-group simultaneously."""
        validate_group_membership(
            group_unit=[("hourly", "u1")],
            group_connection=[],
            group_node=[("region_a", "u1")],
            resolution_groups={"hourly": 1.0},
            decomposition_groups={"region_a": "benders_regional"},
        )  # no raise

    # ---- reserves in resolution groups --------------------------------------

    def test_reserve_participants_in_resolution_group_ok(self) -> None:
        """Reserve participation is not a membership rule any more (the validator takes no reserve data): a
        reserve-group node and a unit in a resolution-group pass.  The reserve rows stay on the solve's steps and a
        coarse process holds one reserve per coarse step (owner decision 2026-11-04); end to end in
        tests/engine/test_coarse_online_reserves.py, which stopped with "participates in reserves" before."""
        validate_group_membership(
            group_unit=[("daily", "gen1")],
            group_connection=[],
            group_node=[("daily", "n1"), ("reserve_up_group", "n1"), ("daily", "elec_node")],
            resolution_groups={"daily": 24.0},
            decomposition_groups={},
        )  # no raise



class TestBlockBoundaries:
    """Per-block last step of each period."""

    def test_default_only(self) -> None:
        ba = BlockAssignments(
            node_block={"n1": DEFAULT_BLOCK},
            block_step_duration={DEFAULT_BLOCK: 1.0},
        )
        bt = BlockTimelines(per_block={
            DEFAULT_BLOCK: {"p": [("t1", 1.0), ("t2", 1.0), ("t3", 1.0)]},
        })
        bb = derive_block_boundaries(ba, bt)
        assert bb.last == [(DEFAULT_BLOCK, "p", "t3")]

    def test_two_blocks(self) -> None:
        ba = BlockAssignments(
            node_block={"n1": "daily"},
            block_step_duration={DEFAULT_BLOCK: 1.0, "daily": 24.0},
        )
        bt = BlockTimelines(per_block={
            DEFAULT_BLOCK: {"p": [("t00", 1.0), ("t01", 1.0), ("t02", 1.0)]},
            "daily": {"p": [("t00", 24.0), ("t24", 24.0)]},
        })
        bb = derive_block_boundaries(ba, bt)
        assert bb.last == [(DEFAULT_BLOCK, "p", "t02"), ("daily", "p", "t24")]


# ---------------------------------------------------------------------------
# emit_block_data — Provider-emit shape
# ---------------------------------------------------------------------------


class TestEmitBlockData:
    def test_emits_all_keys(self, tmp_path: Path) -> None:
        ba = BlockAssignments(
            node_block={"n1": "coarse", "n2": DEFAULT_BLOCK},
            block_step_duration={DEFAULT_BLOCK: 1.0, "coarse": 24.0},
        )
        bt = BlockTimelines(per_block={
            DEFAULT_BLOCK: {"p": [("t00", 1.0), ("t01", 1.0)]},
            "coarse": {"p": [("t00", 24.0)]},
        })
        bb = BlockBoundaries(last=[(DEFAULT_BLOCK, "p", "t01"), ("coarse", "p", "t00")])

        provider = FlexDataProvider()
        emit_block_data(
            block_assignments=ba,
            block_timelines=bt,
            block_boundaries=bb,
            provider=provider,
        )

        # Each emit_* registers under the canonical qualified key.
        for fname in [
            "entity_block.csv",
            "block_duration.csv",
            "block_step_duration.csv",
            "block_period_time_last.csv",
        ]:
            assert provider.get(f"solve_data/{fname}") is not None, fname

        # Units and connections have no block frames any more.
        assert not provider.has("solve_data/process_side_block")
        assert not provider.has("solve_data/process_block")

        bpl = provider.get("solve_data/block_period_time_last")
        assert bpl.columns == ["block", "period", "step"]
        assert [list(r) for r in bpl.rows()] == [[DEFAULT_BLOCK, "p", "t01"], ["coarse", "p", "t00"]]
