"""Tests for the regional filter (gap A4+A5).

Exercises ``flextool.engine.solve._region_filter.split`` on the LH2 three-region
fixture plus a few synthetic cases (single-region no-op, all-pairs
topology, missing-region defaults).  Asserts the output FlexDatas have:

* the right node / process membership per region;
* exactly the expected half-flow records, paired correctly;
* no original cross-region pipe rows leaking into a region's process
  frames;
* virtual half-flow connections present in pss_dt with the right
  capacity / unitsize / slope inheritance.
"""
from __future__ import annotations

import polars as pl
import pytest

from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.engine.model._pdt_join import compute_pss_dt
from flextool.engine.solve._region_filter import (
    load_region_membership,
    split,
)
from tests._support.load import load_scenario


@pytest.fixture(scope="module")
def lh2_run(scenario_run):
    return scenario_run("lh2_three_region", db_fixture="lh2")


# ---------------------------------------------------------------------------
# Region membership
# ---------------------------------------------------------------------------


class TestMembership:
    def test_region_membership_lh2(self, lh2_data) -> None:
        data = lh2_data
        mem = load_region_membership(
            data, ["region_A", "region_B", "region_C"]
        )
        assert {"elec_A", "h2_A", "lh2_A", "battery_A"} <= mem["region_A"]["nodes"]
        assert "elec_B" not in mem["region_A"]["nodes"]
        assert {"wind_A", "coal_A", "liquefier_A"} <= mem["region_A"]["processes"]
        assert "wind_B" not in mem["region_A"]["processes"]


# ---------------------------------------------------------------------------
# LH2 fixture: three regions, four cross-region arcs (pipe_AB×2 + pipe_BC×2)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def lh2_data(lh2_run):
    return load_scenario(lh2_run)


@pytest.fixture(scope="module")
def lh2_splits(lh2_data):
    return split(lh2_data, regions=["region_A", "region_B", "region_C"])


class TestLH2RegionA:
    def test_region_a_nodes(self, lh2_splits) -> None:
        sA = lh2_splits[0]
        nodes = set(sA.data.nodeBalance["n"].to_list())
        for required in ("elec_A", "h2_A", "lh2_A", "battery_A"):
            assert required in nodes
        # other regions' nodes excluded
        for forbidden in ("elec_B", "lh2_C", "h2_B"):
            assert forbidden not in nodes
        # No virtual nodes leak into the standard nodeBalance set —
        # half-flow virtual nodes sit OUTSIDE the balance equation.
        for n in nodes:
            assert not n.startswith("hf_")
            assert "__export__" not in n
            assert "__import__" not in n

    def test_region_a_processes(self, lh2_splits) -> None:
        sA = lh2_splits[0]
        procs = set(sA.data.process_source_sink["p"].unique().to_list())
        # local entities present
        assert "wind_A" in procs
        assert "coal_A" in procs
        assert "liquefier_A" in procs
        # other regions' processes excluded
        assert "wind_B" not in procs
        assert "coal_C" not in procs

    def test_region_a_cross_region_pipes_replaced(self, lh2_splits) -> None:
        sA = lh2_splits[0]
        # pipe_AB(lh2_A, lh2_B) original arc must NOT appear.
        cross = sA.data.process_source_sink.filter(
            (pl.col("p") == "pipe_AB")
            & (pl.col("source") == "lh2_A")
            & (pl.col("sink") == "lh2_B")
        )
        assert cross.height == 0
        # Virtual half-flow connection must appear — exactly one for the
        # export direction (A→B), one for the import direction (B→A).
        virtual_export = next(
            hf for hf in sA.half_flows
            if hf.original_p == "pipe_AB" and hf.side == "export"
        )
        virtual_import = next(
            hf for hf in sA.half_flows
            if hf.original_p == "pipe_AB" and hf.side == "import"
        )
        assert virtual_export.in_region_node == "lh2_A"
        assert virtual_import.in_region_node == "lh2_A"
        # Half-flow virtual connections present in pss_dt (computed on
        # demand via the helper).
        assert compute_pss_dt(sA.data).filter(
            pl.col("p") == virtual_export.virtual_p
        ).height == 168  # 168 timesteps in fixture

    def test_region_a_no_pipe_bc(self, lh2_splits) -> None:
        sA = lh2_splits[0]
        # pipe_BC has nothing to do with region_A.
        procs = set(sA.data.process_source_sink["p"].unique().to_list())
        assert "pipe_BC" not in procs
        # No half-flows for pipe_BC in region_A.
        for hf in sA.half_flows:
            assert hf.original_p != "pipe_BC"


class TestLH2RegionB:
    def test_region_b_has_four_half_flows(self, lh2_splits) -> None:
        sB = lh2_splits[1]
        # pipe_AB has two directions × pipe_BC has two directions, so B
        # touches all four cross-region arcs.
        assert len(sB.half_flows) == 4
        keys = {(hf.original_p, hf.side) for hf in sB.half_flows}
        assert keys == {
            ("pipe_AB", "import"),
            ("pipe_AB", "export"),
            ("pipe_BC", "export"),
            ("pipe_BC", "import"),
        }


class TestLH2RegionC:
    def test_region_c_pipe_bc_only(self, lh2_splits) -> None:
        sC = lh2_splits[2]
        for hf in sC.half_flows:
            assert hf.original_p == "pipe_BC"
        # One export (lh2_C → lh2_B back-flow) and one import
        # (lh2_B → lh2_C original direction).
        assert {hf.side for hf in sC.half_flows} == {"export", "import"}


class TestCouplingPairs:
    """Each cross-region (p, source, sink) arc has exactly one export
    half-flow and one import half-flow across the regions."""

    def test_each_arc_paired(self, lh2_splits) -> None:
        export_keys: dict[tuple, list[str]] = {}
        import_keys: dict[tuple, list[str]] = {}
        for s in lh2_splits:
            for hf in s.half_flows:
                k = (hf.original_p, hf.original_source, hf.original_sink)
                if hf.side == "export":
                    export_keys.setdefault(k, []).append(hf.region)
                else:
                    import_keys.setdefault(k, []).append(hf.region)
        # Same key set on both sides.
        assert set(export_keys.keys()) == set(import_keys.keys())
        for k in export_keys:
            assert len(export_keys[k]) == 1, f"{k}: multiple exports"
            assert len(import_keys[k]) == 1, f"{k}: multiple imports"
            # Different region on each side.
            assert export_keys[k][0] != import_keys[k][0]


class TestVirtualEntityWiring:
    def test_half_flow_capacities_inherit(self, lh2_splits, lh2_data) -> None:
        """Virtual half-flow's p_flow_upper rows match the original arc."""
        sA = lh2_splits[0]
        export_hf = next(
            hf for hf in sA.half_flows
            if hf.original_p == "pipe_AB" and hf.side == "export"
        )
        # Original p_flow_upper for pipe_AB
        orig = lh2_data.p_flow_upper.frame.filter(
            (pl.col("p") == "pipe_AB")
            & (pl.col("source") == "lh2_A")
            & (pl.col("sink") == "lh2_B")
        ).sort("d", "t")["value"].to_list()
        # Virtual p_flow_upper for the half-flow
        new = sA.data.p_flow_upper.frame.filter(
            pl.col("p") == export_hf.virtual_p
        ).sort("d", "t")["value"].to_list()
        assert new == orig

    def test_half_flow_unitsize_inherits(self, lh2_splits, lh2_data) -> None:
        sA = lh2_splits[0]
        export_hf = next(
            hf for hf in sA.half_flows
            if hf.original_p == "pipe_AB" and hf.side == "export"
        )
        orig_us = float(lh2_data.p_unitsize.frame.filter(
            pl.col("p") == "pipe_AB")["value"][0])
        new_us = float(sA.data.p_unitsize.frame.filter(
            pl.col("p") == export_hf.virtual_p)["value"][0])
        assert new_us == orig_us

    def test_export_halfflow_in_flow_from_n(self, lh2_splits) -> None:
        """Export half-flow must contribute to the in-region node's
        source-side balance (flow_from_n)."""
        sA = lh2_splits[0]
        export_hf = next(
            hf for hf in sA.half_flows
            if hf.original_p == "pipe_AB" and hf.side == "export"
        )
        rows = sA.data.flow_from_n.filter(
            (pl.col("p") == export_hf.virtual_p)
            & (pl.col("n") == "lh2_A")
        )
        assert rows.height == 1
        # And NOT in flow_to_n (the virtual node is not in nodeBalance).
        rows_to = sA.data.flow_to_n.filter(
            pl.col("p") == export_hf.virtual_p
        )
        assert rows_to.height == 0

    def test_import_halfflow_in_flow_to_n(self, lh2_splits) -> None:
        sB = lh2_splits[1]
        import_hf = next(
            hf for hf in sB.half_flows
            if hf.original_p == "pipe_AB" and hf.side == "import"
        )
        rows = sB.data.flow_to_n.filter(
            (pl.col("p") == import_hf.virtual_p)
            & (pl.col("n") == "lh2_B")
        )
        assert rows.height == 1
        rows_from = sB.data.flow_from_n.filter(
            pl.col("p") == import_hf.virtual_p
        )
        assert rows_from.height == 0


class TestSplitPreservesOriginalParityFields:
    """Filtering must not corrupt scalar/dt fields shared across regions."""

    def test_dt_unchanged(self, lh2_splits, lh2_data) -> None:
        for s in lh2_splits:
            assert s.data.dt.height == lh2_data.dt.height

    def test_step_duration_unchanged(self, lh2_splits, lh2_data) -> None:
        for s in lh2_splits:
            assert s.data.p_step_duration.frame.height \
                   == lh2_data.p_step_duration.frame.height


# ---------------------------------------------------------------------------
# Negative / edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    @pytest.mark.parametrize("regions", [["region_A"], ["region_A", "region_B"]])
    def test_region_subset_leaves_processes_without_a_side(self, lh2_data, regions) -> None:
        """With only some of the regions, the other regions' units have no node in a region or in the master (their
        nodes are passed to no side here): each region subproblem would hold a copy, so the split refuses them."""
        with pytest.raises(FlexToolConfigError, match=r"unit coal_C.* has no node in a region"):
            split(lh2_data, regions=regions)

    def test_empty_regions_returns_empty(self, lh2_data) -> None:
        assert split(lh2_data, regions=[]) == []


def test_region_ramp_sets_keep_only_region_arcs(lh2_data) -> None:
    """Ramp-limit sets of other regions' units do not reach a region's FlexData (the region LP would get
    ramp rows for arcs without v_flow)."""
    import copy

    pss = lh2_data.process_source_sink
    coal = pss.filter(pl.col("p").cast(pl.Utf8).is_in(["coal_A", "coal_B"]))
    assert coal["p"].cast(pl.Utf8).unique().sort().to_list() == ["coal_A", "coal_B"]
    data = copy.copy(lh2_data)   # keeps the axis enums attached to the loaded FlexData
    data.process_source_sink_ramp_limit_sink_up = coal.select("p", "source", "sink")
    sA = split(data, regions=["region_A", "region_B", "region_C"])[0]
    kept = sA.data.process_source_sink_ramp_limit_sink_up["p"].cast(pl.Utf8).unique().to_list()
    assert kept == ["coal_A"]


# ---------------------------------------------------------------------------
# A capacity-margin / inertia / non-synchronous group across regions
# ---------------------------------------------------------------------------


def _with_fields(data, **fields):
    import dataclasses

    new = dataclasses.replace(data)
    for k, v in fields.items():
        setattr(new, k, v)
    new._axis_enums = getattr(data, "_axis_enums", None)
    return new


def _inertia_limit(group: str, data) -> "object":
    from polar_high import Param

    dt = data.dt.select(pl.col("d").cast(pl.Utf8), pl.col("t").cast(pl.Utf8))
    return Param(("g", "d", "t"), dt.with_columns(g=pl.lit(group), value=pl.lit(10.0)).select("g", "d", "t", "value"))


class TestFeatureGroupAcrossRegions:
    """``daily_group`` has h2 / lh2 nodes in region_A, region_B and region_C: a group row over it would be
    required once per region, so an active inertia group over it is an error; an inactive one (no limit, so no
    row) is not checked."""

    def test_inertia_group_across_regions_raises(self, lh2_data) -> None:
        data = _with_fields(lh2_data, groupInertia=pl.DataFrame({"g": ["daily_group"]}),
                            pdtGroup_inertia_limit=_inertia_limit("daily_group", lh2_data))
        with pytest.raises(FlexToolConfigError, match=r"inertia group 'daily_group' has nodes in regions region_A, "
                                               r"region_B, region_C.*one group per region"):
            split(data, regions=["region_A", "region_B", "region_C"])

    def test_inactive_group_is_not_checked(self, lh2_data) -> None:
        data = _with_fields(lh2_data, groupInertia=pl.DataFrame({"g": ["daily_group"]}), pdtGroup_inertia_limit=None)
        assert len(split(data, regions=["region_A", "region_B", "region_C"])) == 3

    def test_group_in_one_region_is_kept(self, lh2_data) -> None:
        data = _with_fields(lh2_data, groupInertia=pl.DataFrame({"g": ["region_A"]}),
                            pdtGroup_inertia_limit=_inertia_limit("region_A", lh2_data))
        assert len(split(data, regions=["region_A", "region_B", "region_C"])) == 3


_REGIONS = ["region_A", "region_B", "region_C"]


def _utf8_pss(data, *rows: tuple[str, str, str]) -> pl.DataFrame:
    pss = data.process_source_sink.select(pl.col("p", "source", "sink").cast(pl.Utf8))
    return pl.concat([pss, pl.DataFrame(list(rows), schema=["p", "source", "sink"], orient="row")])


class TestGroupFeaturesOverRegions:
    """A requirement or limit over members of two regions is refused before any solve: each region subproblem would
    hold the whole requirement, cap or tier quantity over its own members.  ``coal_A``, ``coal_B``
    and ``coal_C`` take coal from ``coal_market``, a commodity node of no region; ``daily_group`` has the h2 / lh2
    nodes of all three regions."""

    def test_co2_cap_over_two_regions_raises(self, lh2_data) -> None:
        capped = pl.DataFrame({"p": ["coal_A", "coal_B"], "source": ["coal_market"] * 2, "sink": ["elec_A", "elec_B"],
                               "c": ["coal"] * 2, "g": ["co2_cap"] * 2})
        data = _with_fields(lh2_data, flow_from_co2_capped=capped)
        with pytest.raises(FlexToolConfigError, match=r"CO2 cap group 'co2_cap' caps flows of processes in regions "
                                                      r"region_A, region_B \(region_A: coal_A; region_B: coal_B\)"):
            split(data, regions=_REGIONS)

    def test_co2_cap_in_one_region_is_kept(self, lh2_data) -> None:
        capped = pl.DataFrame({"p": ["coal_A"], "source": ["coal_market"], "sink": ["elec_A"], "c": ["coal"],
                               "g": ["co2_cap"]})
        assert len(split(_with_fields(lh2_data, flow_from_co2_capped=capped), regions=_REGIONS)) == 3

    def test_reserve_requirement_over_two_regions_raises(self, lh2_data) -> None:
        data = _with_fields(lh2_data, reserve_upDown_group=pl.DataFrame(
            {"r": ["primary"], "ud": ["up"], "g": ["daily_group"]}))
        with pytest.raises(FlexToolConfigError, match=r"reserve requirement group 'daily_group' has nodes in regions "
                                                      r"region_A, region_B, region_C"):
            split(data, regions=_REGIONS)

    def test_flow_limit_over_two_regions_raises(self, lh2_data) -> None:
        from polar_high import Param

        members = pl.DataFrame({"g": ["fg"] * 2, "p": ["coal_A", "coal_B"], "n": ["elec_A", "elec_B"]})
        limit = Param(("g",), pl.DataFrame({"g": ["fg"], "value": [10.0]}))
        data = _with_fields(lh2_data, group_process_node=members, p_group_max_cumulative_flow=limit)
        with pytest.raises(FlexToolConfigError, match=r"flow limit group 'fg' has flows of processes in regions "
                                                      r"region_A, region_B"):
            split(data, regions=_REGIONS)

    @staticmethod
    def _on_ladder(data, nodes: list[str], quantity: float, kind: str):
        """*data* with coal on a ladder (*kind* ``ann`` / ``cum``) of one tier with *quantity*, bought at *nodes*."""
        from polar_high import Param

        cells = pl.DataFrame({"c": ["coal"] * len(nodes), "n": nodes, "d": ["y2030"] * len(nodes)})
        tier = pl.DataFrame({"c": ["coal"], "i": ["1"], "d": ["y2030"], "value": [quantity]})
        return _with_fields(data, cnd_ladder=cells, **{
            f"cndi_ladder_{kind}": cells.with_columns(i=pl.lit("1")), f"p_ladder_{kind}_quantity": Param(("c", "i", "d"), tier)})

    @pytest.mark.parametrize("kind", ["ann", "cum"])
    def test_price_ladder_bought_by_two_regions_raises(self, lh2_data, kind) -> None:
        with pytest.raises(FlexToolConfigError, match=r"commodity 'coal', which has a limited tier in its price ladder "
                                                      r"\(node 'coal_market'\), is bought by processes in regions region_A, "
                                                      r"region_B, region_C .*Buy the commodity in one region only"):
            split(self._on_ladder(lh2_data, ["coal_market"], 100.0, kind), regions=_REGIONS)

    def test_price_ladder_bought_at_a_node_in_each_of_two_regions_raises(self, lh2_data) -> None:
        """Each node has buyers of one region, so no node tells; the quantity is one for the commodity."""
        with pytest.raises(FlexToolConfigError, match=r"\(node 'elec_A', 'elec_B'\), is bought by processes in regions "
                                                      r"region_A, region_B"):
            split(self._on_ladder(lh2_data, ["elec_A", "elec_B"], 100.0, "cum"), regions=_REGIONS)
        assert len(split(self._on_ladder(lh2_data, ["elec_A"], 100.0, "cum"), regions=_REGIONS)) == 3

    def test_price_ladder_without_a_limited_tier_may_be_bought_by_two_regions(self, lh2_data) -> None:
        assert len(split(self._on_ladder(lh2_data, ["coal_market"], float("inf"), "cum"), regions=_REGIONS)) == 3

    def test_process_without_a_region_node_raises(self, lh2_data) -> None:
        data = _with_fields(lh2_data, process_source_sink=_utf8_pss(lh2_data, ("spare", "coal_market", "spare")))
        with pytest.raises(FlexToolConfigError, match=r"connection spare has no node in a region"):
            split(data, regions=_REGIONS)


class TestUserConstraintsOverRegions:
    """A user constraint over flows of two regions lives whole in the Benders master, which holds the units of its
    terms (their flows reach each region as pinned half-flows); one with a node term in a region is refused."""

    @staticmethod
    def _flow_terms(data, *arcs: tuple[str, str, str]):
        return pl.DataFrame([(p, s, k, "cap") for p, s, k in arcs], schema=["p", "source", "sink", "cn"], orient="row")

    def test_master_holds_the_units_of_a_constraint_over_two_regions(self, lh2_data) -> None:
        from flextool.engine.solve._region_filter import master_units

        terms = self._flow_terms(lh2_data, ("coal_A", "coal_market", "elec_A"), ("coal_B", "coal_market", "elec_B"))
        data = _with_fields(lh2_data, flow_constraint_idx=terms)
        mem = load_region_membership(data, _REGIONS)
        assert master_units(data, {r: m["nodes"] for r, m in mem.items()}) == {"coal_A", "coal_B"}
        splits = {s.region: s for s in split(data, regions=_REGIONS)}
        for r, unit in (("region_A", "coal_A"), ("region_B", "coal_B")):
            procs = set(splits[r].data.process_source_sink.get_column("p").cast(pl.Utf8).to_list())
            assert unit not in procs
            assert [(h.original_p, h.side) for h in splits[r].half_flows if h.original_p == unit] == [(unit, "import")]
            fci = splits[r].data.flow_constraint_idx
            assert fci is None or fci.height == 0

    def test_constraint_with_a_unit_of_the_master_brings_its_other_terms(self, lh2_data) -> None:
        from flextool.engine.solve._region_filter import master_units

        terms = pl.concat([self._flow_terms(lh2_data, ("coal_A", "coal_market", "elec_A"),
                                            ("coal_B", "coal_market", "elec_B")),
                           pl.DataFrame({"p": ["wind_A"], "source": ["wind_A"], "sink": ["elec_A"], "cn": ["other"]}),
                           pl.DataFrame({"p": ["coal_A"], "source": ["coal_market"], "sink": ["elec_A"],
                                         "cn": ["other"]})])
        data = _with_fields(lh2_data, flow_constraint_idx=terms)
        mem = load_region_membership(data, _REGIONS)
        assert master_units(data, {r: m["nodes"] for r, m in mem.items()}) == {"coal_A", "coal_B", "wind_A"}

    def test_node_term_in_a_constraint_over_two_regions_raises(self, lh2_data) -> None:
        from polar_high import Param

        coeff = Param(("n", "cn"), pl.DataFrame({"n": ["battery_A", "battery_B"], "cn": ["cap"] * 2,
                                                 "value": [1.0, 1.0]}))
        with pytest.raises(FlexToolConfigError, match=r"user constraint\(s\) with terms in more than one region.*"
                                                      r"'cap' \(battery_A \(region_A\), battery_B \(region_B\)\)"):
            split(_with_fields(lh2_data, p_node_constraint_state_coeff=coeff), regions=_REGIONS)


class TestReviewCases:
    """The split's side of a process: a listed process without a region node, a cut connection in a CO2 cap with
    both its nodes, and a unit with one direct flow that the master holds for a user constraint."""

    def test_listed_process_without_a_region_node_raises(self, lh2_data) -> None:
        data = _with_fields(lh2_data, process_source_sink=_utf8_pss(lh2_data, ("spare", "coal_market", "spare")),
                            group_entity=pl.concat([lh2_data.group_entity.select(pl.col("g", "e").cast(pl.Utf8)),
                                                    pl.DataFrame({"g": ["region_A"], "e": ["spare"]})]))
        with pytest.raises(FlexToolConfigError, match=r"connection spare has no node in a region"):
            split(data, regions=_REGIONS)

    def test_cut_connection_with_both_nodes_in_a_co2_cap_is_left_out_of_its_sides(self, lh2_data) -> None:
        """pipe_AB (lh2_A → lh2_B) emits at lh2_A and is credited at lh2_B, both in the cap: the pair cancels and
        the cap's other flows are coal_A's, in region_A only."""
        arc = {"p": ["pipe_AB"], "source": ["lh2_A"], "sink": ["lh2_B"], "c": ["co2"], "g": ["cap"]}
        capped = pl.concat([pl.DataFrame(arc), pl.DataFrame({"p": ["coal_A"], "source": ["coal_market"],
                                                             "sink": ["elec_A"], "c": ["co2"], "g": ["cap"]})])
        data = _with_fields(lh2_data, flow_from_co2_capped=capped, flow_to_co2_capped=pl.DataFrame(arc))
        assert len(split(data, regions=_REGIONS)) == 3

    def test_held_direct_unit_with_online_variables_raises(self, lh2_data) -> None:
        terms = pl.DataFrame({"p": ["coal_A", "coal_B"], "source": ["coal_market"] * 2, "sink": ["elec_A", "elec_B"],
                              "cn": ["cap"] * 2})
        data = _with_fields(lh2_data, flow_constraint_idx=terms,
                            process_online_linear=pl.DataFrame({"p": ["coal_A"]}))
        with pytest.raises(FlexToolConfigError, match=r"held by the master for a user constraint.*coal_A "
                                                      r"\(a startup_method"):
            split(data, regions=_REGIONS)
