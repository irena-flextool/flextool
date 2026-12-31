"""Which flows the non-synchronous limit counts (FA-11).

    infeed  = flagged unit arcs and DC connections into the group (v_flow, and v_flow_back of one-variable /
              DC arcs, which arrives at the arc's source) + positive inflow
    supply  = flows out of the group's nodes (v_flow, and v_flow_back leaving the arc's sink) + demand
    inside  = processes with a source and a different sink node in the group: counted in neither

Before: the inside set was empty on the single-solve path (internal lines and storage connections counted
both ways, and the optimiser circulated energy through them to loosen the limit), DC connections were
dropped as soon as one unit was flagged, and reverse flows were ignored.  The engine also warns about a
one-variable connection that crosses the boundary of a non-sync group (simultaneous flow both ways is free).
Every database is a JSON fixture plus an override alternative (canonical how-to JSON:
``initialize_database``).
"""
from __future__ import annotations

import math
from pathlib import Path

import polars as pl
import pytest

from tests._support.coded_warnings import capture_coded
from tests.engine._lp_rows import coef, row_bounds, row_terms
from tests.engine._unit_db import b64, build, make_db, run, utf8

pytestmark = pytest.mark.solver

NET = ["init", "west", "coal", "wind", "network"]
LL = ["Base", "lossless_2way"]
WIND = [["unit__outputNode", ["wind_plant", "west"], "is_non_synchronous", b64("yes", "str")]]
DC_WN = [["connection", "west_north", "is_DC", b64("yes", "str")]]
ROLLING = [["solve", "y2020_2day_dispatch", "solve_mode", b64("rolling_window", "str")],
           ["solve", "y2020_2day_dispatch", "rolling_solve_horizon", b64(36.0, "float")],
           ["solve", "y2020_2day_dispatch", "rolling_solve_jump", b64(24.0, "float")]]
HOWTO = (Path(__file__).resolve().parents[2] / "flextool" / "schemas" / "canonical_databases"
         / "howto_non_sync_and_curtailment.json")


def _ns_group(g: str, nodes: list[str], limit: float) -> tuple[list, list]:
    ents = [["group", g, None]] + [["group__node", [g, n], None] for n in nodes]
    vals = [["group", g, "has_non_synchronous", b64("yes", "str")],
            ["group", g, "non_synchronous_limit", b64(limit, "float")],
            ["group", g, "penalty_non_synchronous", b64(4000.0, "float")]]
    return ents, vals


def _steps(tmp_path_factory, alt: str, ents: list, vals: list, chain: list[str]) -> dict:
    url, scen = make_db(tmp_path_factory, alt=alt, values=vals, base_chain=chain, entities=ents)
    return run(tmp_path_factory, url, scen)


def _pairs(frame: pl.DataFrame | None) -> set[tuple[str, str]]:
    if frame is None:
        return set()
    f = utf8(frame)
    return set(f.select(f.columns[0], f.columns[1]).iter_rows()) if f.height else set()


def _gwe(tmp_path_factory, alt: str, extra: list, chain: list[str] = NET) -> dict:
    ents, vals = _ns_group("gwe", ["west", "east"], 0.3)
    return _steps(tmp_path_factory, alt, ents, vals + WIND + extra, chain)


# ---------------------------------------------------------------------------
# internal transfers (inside) and DC connections; single and rolling solves


def test_internal_line_not_counted_single_solve(tmp_path_factory) -> None:
    """{west, east} with west_east inside: the inside set is {(west_east, gwe)}, no
    west_east term in any of the 48 rows, and the optimum no longer circulates energy over the line."""
    step = list(_gwe(tmp_path_factory, "ns_net", []).values())[-1]
    fd = step.flex_data
    inside = _pairs(fd.process_group_inside_nonSync)
    assert inside == {("west_east", "gwe")}
    rows = row_terms(build(fd), "non_sync_constraint", "gwe,")
    assert len(rows) == 48
    for row, terms in rows.items():
        assert not [c for c in terms if c.startswith("v_flow[west_east,")], row
    assert step.solution.obj == pytest.approx(1_588_494_588.0718954, rel=1e-8)


@pytest.fixture(scope="module")
def dc_step(tmp_path_factory):
    """The single solve with west_north is_DC and wind flagged (read only)."""
    return list(_gwe(tmp_path_factory, "ns_dc", DC_WN).values())[-1]


def test_dc_connection_counts_with_flagged_unit(dc_step) -> None:
    """west_north is_DC with wind flagged: process_sink_nonSync holds both of its nodes and
    its flow north → west is non-synchronous infeed (+unitsize · Δt = 100) in every row."""
    step = dc_step
    fd = step.flex_data
    sink_ns = _pairs(fd.process_sink_nonSync)
    # The flagged wind arc and both nodes of the DC connection (tests.json flags no other arc).
    assert sink_ns == {("west_north", "west"), ("west_north", "north"), ("wind_plant", "west")}
    rows = row_terms(build(fd), "non_sync_constraint", "gwe,")
    assert len(rows) == 48
    for row, terms in rows.items():
        t = row.split(",")[-1].rstrip("]")
        assert coef(terms, f"v_flow[west_north,north,west,p2020,{t}]") == pytest.approx(100.0), row
    assert step.solution.obj == pytest.approx(1_590_055_502.7108438, rel=1e-8)


def test_rolling_rows_equal_single_solve(tmp_path_factory, dc_step) -> None:
    """Rolling dispatch (36 h / 24 h) of the same model, a flagged unit and an is_DC line: every roll has the single
    solve's inside set and its non-sync rows, coefficients and bounds, at its steps (the synthetic-solve path follows
    the same rule).

    The upper bound is the demand's share of the limit: 0.3 x (589 west + 300 east) = 266.7 MWh at t0001.  A roll
    that loses its demand has the bound 0 and the same coefficients, so the wind it may use drops to nothing."""
    single = dc_step
    single_pb = build(single.flex_data)
    ref = row_terms(single_pb, "non_sync_constraint", "gwe,")
    ref_bounds = row_bounds(single_pb, "non_sync_constraint", "gwe,")
    assert ref_bounds["non_sync_constraint[gwe,p2020,t0001]"] == pytest.approx((-math.inf, 266.7))
    rolls = _gwe(tmp_path_factory, "ns_dc_r", DC_WN + ROLLING)
    assert len(rolls) >= 2, list(rolls)
    for name, step in rolls.items():
        fd = step.flex_data
        assert _pairs(fd.process_group_inside_nonSync) == {("west_east", "gwe")}, name
        assert _pairs(fd.process_sink_nonSync) == _pairs(single.flex_data.process_sink_nonSync), name
        pb = build(fd)
        rows = row_terms(pb, "non_sync_constraint", "gwe,")
        assert rows, name
        for row, bounds in row_bounds(pb, "non_sync_constraint", "gwe,").items():
            assert bounds == pytest.approx(ref_bounds[row], rel=1e-12), (name, row)
        for row, terms in rows.items():
            assert terms.keys() == ref[row].keys(), (name, row)
            for col, v in terms.items():
                # the roll sub-solves read the single solve's unrounded p_slope (1 / 0.9, #140)
                assert v == pytest.approx(ref[row][col], rel=1e-12), (name, row, col)


# ---------------------------------------------------------------------------
# reverse flows of a one-variable DC line (lossless_2way: ll exports 100 MW from lw at t0001, imports at t0002)


def test_reverse_flow_out_of_group_is_supply(tmp_path_factory) -> None:
    """Group {le}, ll is_DC: the reverse flow le → lw (v_flow_back[ll,lw,le]) leaves le, so it is supply
    (−0.5 · 200 = −100 in every row); at t0002 le exports 100 MW and the shortfall halves (vq 50, was 100)."""
    ents, vals = _ns_group("gle", ["le"], 0.5)
    step = list(_steps(tmp_path_factory, "ns_back_sink", ents, vals + [
        ["connection", "ll", "is_DC", b64("yes", "str")]], LL).values())[-1]
    rows = row_terms(build(step.flex_data), "non_sync_constraint", "gle,")
    assert len(rows) == 2
    for row, terms in rows.items():
        t = row.split(",")[-1].rstrip("]")
        assert coef(terms, f"v_flow_back[ll,lw,le,p2020,{t}]") == pytest.approx(-100.0), row
    vq = {t: x for _g, _d, t, x in utf8(step.solution.value("vq_non_synchronous")).rows()}
    assert vq["t0002"] == pytest.approx(50.0, abs=1e-6)
    assert step.solution.obj == pytest.approx(1_752_000_000.0, rel=1e-9)


def test_reverse_flow_into_group_is_infeed(tmp_path_factory) -> None:
    """Group {lw}, ll is_DC: the reverse flow le → lw arrives at lw through a DC line, so it is non-synchronous
    infeed (+200 = unitsize · Δt), and the forward flow lw → le is supply (−100).  Before: no reverse
    term, and the free circulation of the one-variable line hid the infeed (objective 0)."""
    ents, vals = _ns_group("glw", ["lw"], 0.5)
    step = list(_steps(tmp_path_factory, "ns_back_src", ents, vals + [
        ["connection", "ll", "is_DC", b64("yes", "str")]], LL).values())[-1]
    rows = row_terms(build(step.flex_data), "non_sync_constraint", "glw,")
    assert len(rows) == 2
    for row, terms in rows.items():
        t = row.split(",")[-1].rstrip("]")
        assert coef(terms, f"v_flow_back[ll,lw,le,p2020,{t}]") == pytest.approx(200.0), row
        assert coef(terms, f"v_flow[ll,lw,le,p2020,{t}]") == pytest.approx(-100.0), row
    vq = {t: x for _g, _d, t, x in utf8(step.solution.value("vq_non_synchronous")).rows()}
    assert vq == pytest.approx({"t0001": 50.0, "t0002": 50.0}, abs=1e-6)


# ---------------------------------------------------------------------------
# canonical how-to (non_sync_and_curtailment): the battery connection is inside the group


def test_howto_battery_connection_inside(tmp_path_factory) -> None:
    """``curtailment``: nodeA_group = {nodeA, battery}, so con_battery is inside and has no term in the rows;
    the battery no longer cycles to inflate the supply side (objective 6.580699 → 8.788234 × 10⁶).  The battery
    (bind_forward_only, free start) now ends the solve at least at its start (storage_state_end_match): before, it
    started full and ended empty, and that free energy was worth the difference (8.788234 → 9.283591 × 10⁶)."""
    from flextool.engine import run_chain_from_db
    from flextool.update_flextool.db_migration import migrate_database
    from flextool.update_flextool.initialize_database import initialize_database

    work = tmp_path_factory.mktemp("ns_howto")
    db = work / "howto.sqlite"
    initialize_database(str(HOWTO), str(db))
    url = f"sqlite:///{db}"
    migrate_database(url)
    steps = run_chain_from_db(url, "curtailment", work_folder=work / "w", keep_solutions=True)
    step = list(steps.values())[-1]
    fd = step.flex_data
    assert ("con_battery", "nodeA_group") in _pairs(fd.process_group_inside_nonSync)
    rows = row_terms(build(fd), "non_sync_constraint")
    assert rows
    for row, terms in rows.items():
        assert not [c for c in terms if c.startswith("v_flow[con_battery,")], row
    assert list(row_terms(build(fd), "storage_state_end_match")) == [
        "storage_state_end_match[battery,first24h,t0001,first24h,t0024]"]
    assert step.solution.obj == pytest.approx(9_283_591.233815003, rel=1e-7)


# ---------------------------------------------------------------------------
# one-variable connection across the boundary


def test_one_variable_crossing_warning(tmp_path_factory) -> None:
    """One warning, for the one-variable line that leaves a non-synchronous group, with the connection, the group and
    the advice exclusive_mip.  Groups gw = {west} and gwn = {west, north}; four lines, by hand:

    * west_north, one-variable: leaves gw (warned), inside gwn (not);
    * west_east, one-variable and is_DC: leaves both, but its two-way flow tightens the limit (not);
    * east_north, exclusive_mip: leaves gwn (not);
    * a new regular line west - east: leaves both (not)."""
    e1, v1 = _ns_group("gw", ["west"], 0.3)
    e2, v2 = _ns_group("gwn", ["west", "north"], 0.3)
    line = "west_east_regular"
    ents = [["connection", line, None], ["connection__node__node", [line, "west", "east"], None]]
    methods = {"west_north": "no_losses_no_variable_cost", "west_east": "no_losses_no_variable_cost",
               "east_north": "exclusive_mip", line: "regular"}
    vals = [["connection", c, "transfer_method", b64(m, "str")] for c, m in methods.items()] + [
        ["connection", "west_north", "efficiency", b64(1.0, "float")],
        ["connection", "west_east", "efficiency", b64(1.0, "float")],
        ["connection", "west_east", "is_DC", b64("yes", "str")],
        ["connection", line, "efficiency", b64(0.9, "float")], ["connection", line, "existing", b64(100.0, "float")]]
    with capture_coded() as got:
        _steps(tmp_path_factory, "ns_warn", e1 + e2 + ents, v1 + v2 + WIND + vals, NET)
    hits = [n for call in got.calls if call.code == "W-0104" for n in call.names]
    assert hits == ["west_north, gw"], hits
    assert got.detail("W-0104", "west_north, gw") == "use transfer_method exclusive_mip"


# ---------------------------------------------------------------------------
# two groups joined by a line (#128): what an export / import is in each group


@pytest.mark.parametrize("dc", [False, True])
def test_two_groups_joined_by_a_line(tmp_path_factory, dc: bool) -> None:
    """{west} and {east}, each with a limit 0.3, wind flagged at west, west_east between them.  In each group
    the line's flow out is supply (negative, × limit), its flow in is infeed only when the line is is_DC: wind
    exported over an AC line arrives in east as synchronous (the documented semantics, #128); over a DC line it
    is non-synchronous infeed of east (+unitsize · Δt = 400)."""
    e1, v1 = _ns_group("gw", ["west"], 0.3)
    e2, v2 = _ns_group("ge", ["east"], 0.3)
    extra = [["connection", "west_east", "is_DC", b64("yes", "str")]] if dc else []
    step = list(_steps(tmp_path_factory, f"ns_two_{int(dc)}", e1 + e2, v1 + v2 + WIND + extra, NET).values())[-1]
    pb = build(step.flex_data)
    for g, out_arc, in_arc in (("gw", "west,east", "east,west"), ("ge", "east,west", "west,east")):
        rows = row_terms(pb, "non_sync_constraint", f"{g},")
        assert len(rows) == 48, g
        for row, terms in rows.items():
            t = row.split(",")[-1].rstrip("]")
            assert coef(terms, f"v_flow[west_east,{out_arc},p2020,{t}]") < 0.0, (g, row)
            infeed = [v for c, v in terms.items() if c == f"v_flow[west_east,{in_arc},p2020,{t}]"]
            if dc:
                assert infeed == [pytest.approx(400.0)], (g, row, terms)
            else:
                assert not infeed, (g, row)
        if g == "gw":
            for row, terms in rows.items():
                t = row.split(",")[-1].rstrip("]")
                assert [c for c in terms if c.startswith("v_flow[wind_plant,") and c.endswith(f",west,p2020,{t}]")]


def test_dc_power_flow_line_crossing_warning(tmp_path_factory) -> None:
    """west_north is a line of a dc_power_flow_n_0 group {west, north} (classified one-variable through
    the group override) and crosses {west, east}: one warning names the line and the group and the loophole,
    without recommending exclusive_mip (a DC power-flow line has no exclusive_mip option).  The line has the
    reactance a DC power-flow line needs (0.1 p.u.; groups.md, connections.md)."""
    ents, vals = _ns_group("gwe", ["west", "east"], 0.3)
    ents += [["group", "gdc", None], ["group__node", ["gdc", "west"], None], ["group__node", ["gdc", "north"], None]]
    vals = vals + WIND + [["group", "gdc", "transfer_method", b64("dc_power_flow_n_0", "str")],
                          ["connection", "west_north", "reactance", b64(0.1, "float")]]
    with capture_coded() as got:
        _steps(tmp_path_factory, "ns_w_dcpf", ents, vals, NET)
    hits = [n for call in got.calls if call.code == "W-0104" for n in call.names]
    assert hits == ["west_north, gwe"], hits
    assert got.detail("W-0104", "west_north, gwe") == "an AC line modelled with the DC power flow"
