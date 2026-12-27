"""Reserve rows and connections (#96).

(1) The reverse flow ``v_flow_back`` of one-variable and DC connections counts in the reserve requirements, as in
``nodeBalance_eq`` (it arrives at the arc's source and leaves its sink): in the dynamic requirement, in the n-1
requirement of a connection failing while it flows backwards, in the shortfall scale, and in the storage energy
rows of a one-variable connection to a storage node.  Before, these rows summed ``v_flow`` only.

(4) The reserve of a connection leaves it within its *upper_limit* and *lower_limit* profile at both nodes.  Before, the
profile rows counted the reserve at the second node of a one-way or one-variable connection only, and the downward one at
neither node of a two-way connection.

Most cases are a line between two nodes of its own, all solved side by side in two models (:data:`LINES`): ``ll_<case>``
from ``lw_<case>`` to ``le_<case>``, 200 MW, which carries 100 MW from lw at t0001 (v_flow) and 100 MW into lw at t0002
(v_flow_back on a one-variable line).  One model has one-variable lines only, so that no failing or storage arc is a
``v_flow`` there; the other the *regular* and one-way lines.  The rest are scenarios of ``tests.json``: wind_battery
(battery_inverter west → battery), west_east and, for the exact line, lossless_2way.
"""
from __future__ import annotations

import polars as pl
import pytest

from tests.db_utils import b64_map
from tests.engine._lp_rows import coef, row_terms
from tests.engine._unit_db import b64, build, fullyear_first_periods, inactive, last_stochastic, make_db, run, utf8

pytestmark = pytest.mark.solver

LL = ["Base", "lossless_2way"]
ONE_VAR = "no_losses_no_variable_cost"
TOL = 1e-6
REL = "reserve__upDown__connection__node"


def _reserve(r: str, ud: str, group: str, providers: list, *, method: str = "timeseries_only",
             reservation: float | None = None, extra: dict | None = None) -> tuple[list, list]:
    """Entities + values of reserve ``r``/``ud`` on ``group`` offered by connections [(conn, node), ...]."""
    grp = [r, ud, group]
    ents = [["upDown", ud, None], ["reserve", r, None], ["reserve__upDown__group", grp, None]]
    vals = [["reserve__upDown__group", grp, "reserve_method", b64(method, "str")],
            ["reserve__upDown__group", grp, "penalty_reserve", b64(1000.0, "float")]]
    if reservation is not None:
        vals.append(["reserve__upDown__group", grp, "reservation", b64(reservation, "float")])
    for conn, node in providers:
        rel = [r, ud, conn, node]
        ents.append([REL, rel, None])
        vals += [[REL, rel, "max_share", b64(1.0, "float")],
                 [REL, rel, "reliability", b64(1.0, "float")]]
        for k, v in (extra or {}).items():
            vals.append([REL, rel, k, b64(v, "float")])
    return ents, vals


def _group(name: str, node: str) -> list:
    return [["group", name, None], ["group__node", [name, node], None]]


def _steps(tpf, alt, ents, vals, chain=LL):
    url, scen = make_db(tpf, alt=alt, values=vals, base_chain=list(chain), entities=ents)
    return list(run(tpf, url, scen).values())


def _line(case: str, products: list[tuple], *, swing: float = 100.0, method: str = ONE_VAR, existing: float = 200.0,
          from_le: bool = False, efficiency: float = 1.0, inflow: "dict[str, float] | None" = None,
          limits: tuple = (None, None)) -> tuple[list, list]:
    """The line ``ll_<case>`` between ``lw_<case>`` and ``le_<case>`` (the first node le with *from_le*), whose nodes make it
    carry *swing* MW from lw at t0001 and into lw at t0002, or the constant *inflow* of each node.  *products*: ``(reserve,
    upDown, node, keywords of :func:`_reserve`)``, each offered by the line alone.  *limits*: its lower_limit and
    upper_limit profile."""
    nodes = {n: f"{n}_{case}" for n in ("lw", "le")}
    line = f"ll_{case}"
    ends = ["le", "lw"] if from_le else ["lw", "le"]
    ents = [["connection", line, None], ["connection__node__node", [line, *(nodes[n] for n in ends)], None]]
    vals = [["connection", line, k, b64(v)] for k, v in (("transfer_method", method), ("existing", existing), ("efficiency", efficiency))]
    for n, sign in (("lw", 1.0), ("le", -1.0)):
        own = b64(inflow[n]) if inflow is not None else b64_map({"t0001": sign * swing, "t0002": -sign * swing}, "time")
        ents += [["node", nodes[n], None], *_group(f"g_{nodes[n]}", nodes[n])]
        vals += [["node", nodes[n], k, v] for k, v in (("node_type", b64("balance")), ("inflow", own),
                                                       ("penalty_up", b64(10000.0)), ("penalty_down", b64(10000.0)))]
    for r, ud, node, options in products:
        more = _reserve(f"{r}_{case}", ud, f"g_{nodes[node]}", [(line, nodes[node])], **options)
        ents, vals = ents + more[0], vals + more[1]
    for name, share in zip(("lower_limit", "upper_limit"), limits):
        if share is not None:
            profile = f"{name}_{case}"
            ents += [["profile", profile, None], ["connection__profile", [line, profile], None]]
            vals += [["profile", profile, "profile", b64(share)], ["connection__profile", [line, profile], "profile_method", b64(name)]]
    return ents, vals


#: The products of a line that offers two upward and two downward ones at lw and two downward ones at le, 200 MW each.
SIX = [(r, ud, node, dict(reservation=200.0)) for r, ud, node in (
    ("r1", "up", "lw"), ("r2", "up", "lw"), ("d1", "down", "lw"), ("d2", "down", "lw"), ("e1", "down", "le"), ("e2", "down", "le"))]
#: The four products of a line with a profile, 200 MW each.
FOUR = [(f"{ud}_{node}", ud, node, dict(reservation=200.0)) for ud, node in (("up", "le"), ("down", "lw"), ("up", "lw"), ("down", "le"))]
BAND, ONE_DIRECTION = (-0.5, 0.5), (0.2, 0.5)

#: ``{case: (transfer_method, the first node is le, MW from lw to le, limits, efficiency, MW held of each product)}``
#: (:func:`test_a_profile_holds_after_the_reserve_is_used`)
PROFILED = {
    "lossless": (ONE_VAR, False, -40.0, BAND, 1.0, (90.0, 90.0, 10.0, 10.0)),
    "lossless_from_le": (ONE_VAR, True, -40.0, BAND, 1.0, (90.0, 90.0, 10.0, 10.0)),
    "lossless_one_direction": (ONE_VAR, False, 40.0, ONE_DIRECTION, 1.0, (10.0, 10.0, 20.0, 20.0)),
    "lossless_from_le_one_direction": (ONE_VAR, True, 40.0, ONE_DIRECTION, 1.0, (10.0, 10.0, 20.0, 20.0)),
    "regular": ("regular", False, -40.0, (None, 0.5), 1.0, (50.0, 90.0, 10.0, 10.0)),
    "regular_losses": ("regular", False, -40.0, (None, 0.5), 0.8, (50.0, 100.0, 10.0, 12.5)),
    "one_way": ("unidirectional", False, 40.0, ONE_DIRECTION, 1.0, (10.0, 10.0, 20.0, 20.0)),
    "one_way_losses": ("unidirectional", False, 40.0, ONE_DIRECTION, 0.8, (10.0, 12.5, 25.0, 20.0))}


def _profiled(case: str) -> tuple[list, list]:
    method, from_le, sent, limits, efficiency, _ = PROFILED[case]
    if from_le:
        limits = (-limits[1], -limits[0])
    drawn = abs(sent) / efficiency
    inflow = {"lw": drawn if sent > 0 else sent, "le": -sent if sent > 0 else drawn}
    return _line(case, FOUR, method=method, existing=100.0, from_le=from_le, efficiency=efficiency, inflow=inflow, limits=limits)


FAILURE = dict(method="large_failure_only", extra={"large_failure_ratio": 1.0})
LINES = {
    "one_variable": [
        _line("dyn", [("dyu", "up", "lw", dict(method="dynamic_only", extra={"increase_reserve_ratio": 0.5}))]),
        _line("n1u", [("n1u", "up", "lw", FAILURE)]), _line("n1d", [("n1d", "down", "le", FAILURE)]),
        _line("up", [("ts", "up", "lw", dict(reservation=150.0))]), _line("down", [("ts", "down", "lw", dict(reservation=150.0))]),
        _line("two_full", SIX, swing=200.0), _line("two_half", SIX, swing=100.0),
        _line("single", [("r3", "up", "lw", dict(reservation=400.0)), ("d3", "down", "lw", dict(reservation=400.0))], swing=200.0),
        *(_profiled(case) for case, (method, *_) in PROFILED.items() if method == ONE_VAR)],
    "arcs": [
        _line("two_full", SIX, swing=200.0, method="regular"), _line("two_half", SIX, swing=100.0, method="regular"),
        *(_profiled(case) for case, (method, *_) in PROFILED.items() if method != ONE_VAR)]}


@pytest.fixture(scope="module")
def lines(tmp_path_factory) -> dict:
    """``{model: (step, LP)}`` of :data:`LINES`."""
    out = {}
    for name, systems in LINES.items():
        (step,) = _steps(tmp_path_factory, f"cr_{name}", [row for ents, _ in systems for row in ents],
                         [inactive("connection", "ll"), *(row for _, vals in systems for row in vals)])
        out[name] = step, build(step.flex_data)
    return out


def _by_step(rows: dict) -> dict[str, dict[str, float]]:
    """``{t: terms}`` of the rows of one key."""
    out = {row.split(",")[-1].rstrip("]"): terms for row, terms in rows.items()}
    assert len(out) == len(rows)
    return out


def _vals(step, var: str, **flt) -> dict[str, float]:
    v = utf8(step.solution.value(var))
    for k, x in flt.items():
        v = v.filter(pl.col(k) == x)
    return {t: x for t, x in v.select("t", "value").rows()}


def test_dynamic_counts_reverse_flow(lines) -> None:
    """C1: dynamic up reserve at lw with the line's increase_reserve_ratio 0.5: the requirement row has its v_flow_back
    (the import into lw) with −100 (0.5 × unitsize 200) as well as its v_flow; the shortfall scale holds both
    directions' bounds (200 MW).  Its v_flow (the export from lw) has −100 too: the docs count either direction.
    Solved: the requirement is 50 MW at both steps (0.5 × the 100 MW exported at t0001 and imported at t0002) and
    is met.  Before: no v_flow_back term, the import raised no requirement."""
    step, pb = lines["one_variable"]
    rows = _by_step(row_terms(pb, "reserveBalance_dynamic_eq", "dyu_dyn,up,g_lw_dyn,"))
    assert sorted(rows) == ["t0001", "t0002"]
    flow, back = (_vals(step, var, p="ll_dyn") for var in ("v_flow", "v_flow_back"))
    assert (flow, back) == (pytest.approx({"t0001": 0.5, "t0002": 0.0}, abs=TOL), pytest.approx({"t0001": 0.0, "t0002": 0.5}, abs=TOL))
    held, short = _vals(step, "v_reserve", p="ll_dyn"), _vals(step, "vq_reserve", r="dyu_dyn")
    for t, terms in rows.items():
        assert coef(terms, f"v_flow_back[ll_dyn,lw_dyn,le_dyn,p2020,{t}]") == pytest.approx(-100.0)
        assert coef(terms, f"v_flow[ll_dyn,lw_dyn,le_dyn,p2020,{t}]") == pytest.approx(-100.0)
        assert coef(terms, f"vq_reserve[dyu_dyn,up,g_lw_dyn,p2020,{t}]") == pytest.approx(200.0)
        assert held[t] * 200.0 + short[t] * 200.0 >= 50.0 - 1e-6, t


def test_n_1_counts_reverse_flow(lines) -> None:
    """C2 (up): the line fails while importing into lw (v_flow_back at t0002): reserveBalance_up_n_1_eq rows for it with
    v_flow_back −200 (ratio 1 × unitsize 200).  It is the only provider and its own reserve does not count, so
    the 100 MW import is a 0.5 shortfall of the 200 MW scale at t0002.  Before: no row, and no scale (the scale is the
    reverse flow's bound of 200 MW, as no v_flow arc fails into lw)."""
    from flextool.engine.model._reserve import reserve_shortfall_scale

    step, pb = lines["one_variable"]
    rows = _by_step(row_terms(pb, "reserveBalance_up_n_1_eq", "n1u_n1u,up,g_lw_n1u,ll_n1u,"))
    assert sorted(rows) == ["t0001", "t0002"]
    for t, terms in rows.items():
        assert coef(terms, f"v_flow_back[ll_n1u,lw_n1u,le_n1u,p2020,{t}]") == pytest.approx(-200.0)
        assert coef(terms, f"vq_reserve[n1u_n1u,up,g_lw_n1u,p2020,{t}]") == pytest.approx(200.0)
    assert _vals(step, "vq_reserve", r="n1u_n1u") == pytest.approx({"t0001": 0.0, "t0002": 0.5}, abs=1e-6)
    scale = utf8(reserve_shortfall_scale(step.flex_data).frame).filter(pl.col("g") == "g_lw_n1u")
    assert scale["value"].to_list() == [pytest.approx(200.0)] * 2


def test_n_1_down_counts_reverse_flow(lines) -> None:
    """C2 (down): at le, the line draws power from le by its reverse flow (le → lw at t0002): a downward n-1 row for it
    at le with v_flow_back −200.  Before: no row (it has no v_flow arc leaving le)."""
    rows = _by_step(row_terms(lines["one_variable"][1], "reserveBalance_down_n_1_eq", "n1d_n1d,down,g_le_n1d,ll_n1d,"))
    assert sorted(rows) == ["t0001", "t0002"]
    for t, terms in rows.items():
        assert coef(terms, f"v_flow_back[ll_n1d,lw_n1d,le_n1d,p2020,{t}]") == pytest.approx(-200.0)
        assert not [c for c in terms if c.startswith("v_flow[")]


def test_storage_reserve_through_reverse_flow(tmp_path_factory) -> None:
    """C3: battery_inverter as a one-variable connection (west → battery; discharging is its reverse flow) holds
    upward reserve at west with reserve_duration 2: reserve_storage_up_floor of the battery holds that reserve
    (−unitsize × 2 × slope 1).  Before: no row (only v_flow arcs from the storage counted)."""
    ents, vals = _reserve("rs", "up", "electricity", [("battery_inverter", "west")], reservation=5.0)
    vals += [["reserve__upDown__group", ["rs", "up", "electricity"], "reserve_duration", b64(2.0, "float")],
             ["connection", "battery_inverter", "transfer_method", b64("no_losses_no_variable_cost", "str")]]
    step = _steps(tmp_path_factory, "cr_sto", ents, vals, chain=["init", "west", "wind", "battery"])[-1]
    fd = step.flex_data
    us = float(utf8(fd.p_unitsize.frame).filter(pl.col("p") == "battery_inverter")["value"][0])
    rows = row_terms(build(fd), "reserve_storage_up_floor", "battery,")
    assert rows
    for row, terms in rows.items():
        t = row.split(",")[-1].rstrip("]")
        assert coef(terms, f"v_reserve[battery_inverter,rs,up,west,p2020,{t}]") == pytest.approx(-us * 2.0)


# ---------------------------------------------------------------------------
# (2) Connection reserve limited by its net position (connection_reserve_* rows)

UNI = ["init", "west", "coal", "wind", "network", "unidirectional"]
WE = "west_east"


@pytest.mark.parametrize("ud, expect, short_t", [("up", {"t0001": 0.75, "t0002": 0.5}, "t0002"),
                                                 ("down", {"t0001": 0.5, "t0002": 0.75}, "t0001")])
def test_one_variable_reserve_net_position(lines, ud, expect, short_t) -> None:
    """A line of 200 MW holds a 150 MW reserve at lw.  Up: room = capacity into lw − import + export, 1.5 units at
    t0001 (export 100 MW: the reservation 0.75 is met) and 0.5 at t0002 (import 100 MW: shortfall 50 MW = 1/3 of
    the 150 MW scale); down mirrored.  Before: 1 unit (200 MW) in both steps whatever the flow."""
    step, pb = lines["one_variable"]
    line, lw, le = f"ll_{ud}", f"lw_{ud}", f"le_{ud}"
    assert _vals(step, "v_reserve", p=line) == pytest.approx(expect, abs=1e-6)
    assert _vals(step, "vq_reserve", r=f"ts_{ud}")[short_t] == pytest.approx(1.0 / 3.0, abs=1e-6)
    rows = _by_step(row_terms(pb, f"connection_reserve_{ud}", f"{line},{lw},"))
    assert sorted(rows) == ["t0001", "t0002"]
    sign = 1.0 if ud == "up" else -1.0
    for t, terms in rows.items():
        assert coef(terms, f"v_flow_back[{line},{lw},{le},p2020,{t}]") == pytest.approx(sign)
        assert coef(terms, f"v_flow[{line},{lw},{le},p2020,{t}]") == pytest.approx(-sign)
        assert coef(terms, f"v_reserve[{line},ts_{ud},{ud},{lw},p2020,{t}]") == pytest.approx(1.0)


def test_one_way_connection_floor_and_headroom(tmp_path_factory) -> None:
    """One-way west_east (400 MW, efficiency 0.9, west → east) at its sending node west.  Down reserve (send
    more): ``v_flow + R·0.9 ≤ 1`` (R/s, s = 1/0.9); up reserve (send less): ``−v_flow/0.9 + R ≤ 0`` (at most what it
    draws).  Solved (300 MW each): the flow and the down reserve share the line, the up reserve is at most what
    the line draws.  Before: no row, both reserves 1 unit at every step (test_reserve_input_side's
    "connections are not coupled")."""
    ed, vd = _reserve("rdw", "down", "gww", [(WE, "west")], reservation=300.0)
    eu, vu = _reserve("ruw", "up", "gww", [(WE, "west")], reservation=300.0)
    step = _steps(tmp_path_factory, "cr_d2", _group("gww", "west") + ed + eu, vd + vu, chain=UNI)[-1]
    pb = build(step.flex_data)
    dn = row_terms(pb, "connection_reserve_down", f"{WE},west,")
    up = row_terms(pb, "connection_reserve_up", f"{WE},west,")
    assert len(dn) == len(up) == 48
    for row, terms in dn.items():
        t = row.split(",")[-1].rstrip("]")
        assert coef(terms, f"v_flow[{WE},west,east,p2020,{t}]") == pytest.approx(1.0)
        assert coef(terms, f"v_reserve[{WE},rdw,down,west,p2020,{t}]") == pytest.approx(0.9)
    for row, terms in up.items():
        t = row.split(",")[-1].rstrip("]")
        assert coef(terms, f"v_flow[{WE},west,east,p2020,{t}]") == pytest.approx(-1.0 / 0.9)
        assert coef(terms, f"v_reserve[{WE},ruw,up,west,p2020,{t}]") == pytest.approx(1.0)
    f = _vals(step, "v_flow", p=WE)
    rd = _vals(step, "v_reserve", p=WE, r="rdw")
    ru = _vals(step, "v_reserve", p=WE, r="ruw")
    for t in f:
        assert f[t] + 0.9 * rd[t] <= 1.0 + TOL
        assert ru[t] <= f[t] / 0.9 + TOL
    # The flow uses capacity the down reserve cannot (before: rd = 1 at every step whatever the flow).
    shared = [t for t in f if f[t] > 0.1 and f[t] + 0.9 * rd[t] >= 1.0 - TOL]
    assert shared and all(rd[t] < 1.0 - 0.1 for t in shared)


def test_two_way_reserve_rows(tmp_path_factory) -> None:
    """battery_inverter (regular, η 0.95) with up and down reserve at west (reserve_duration 2): maxFlow of
    its arc into west has no v_reserve; up row (x_in 1, x_out −1/0.95, R 1), down row (x_out 1, x_in −0.95, R 0.95);
    objective 1030.991 M (was 1027.312 M: the down reserve now needs charging headroom, the up reserve may count
    stopping the charging).  The battery is bind_within_timeblock with fix_start 0.1, so 5 MWh is pinned on the
    wrap target v_state[t0048] (#135; 1030.137 M when it sat on the end of step 1).  Derived independently with a
    highspy LP of the fixture (exact self-discharge, pin on the last step of the 48-step block): 1030990802.5756."""
    eu, vu = _reserve("rs", "up", "electricity", [("battery_inverter", "west")], reservation=50.0)
    ed, vd = _reserve("rs", "down", "electricity", [("battery_inverter", "west")], reservation=50.0)
    vals = vu + vd + [["reserve__upDown__group", ["rs", ud, "electricity"], "reserve_duration", b64(2.0, "float")]
                      for ud in ("up", "down")]
    step = _steps(tmp_path_factory, "cr_d3", eu + ed, vals, chain=["init", "west", "wind", "battery"])[-1]
    pb = build(step.flex_data)
    mf = row_terms(pb, "maxFlow", "battery_inverter,battery,west,")
    assert mf and all(not [c for c in t if c.startswith("v_reserve[")] for t in mf.values())
    bi = "battery_inverter"
    for row, terms in row_terms(pb, "connection_reserve_up", f"{bi},west,").items():
        t = row.split(",")[-1].rstrip("]")
        assert coef(terms, f"v_flow[{bi},battery,west,p2020,{t}]") == pytest.approx(1.0)
        assert coef(terms, f"v_flow[{bi},west,battery,p2020,{t}]") == pytest.approx(-1.0 / 0.95)
        assert coef(terms, f"v_reserve[{bi},rs,up,west,p2020,{t}]") == pytest.approx(1.0)
    for row, terms in row_terms(pb, "connection_reserve_down", f"{bi},west,").items():
        t = row.split(",")[-1].rstrip("]")
        assert coef(terms, f"v_flow[{bi},west,battery,p2020,{t}]") == pytest.approx(1.0)
        assert coef(terms, f"v_flow[{bi},battery,west,p2020,{t}]") == pytest.approx(-0.95)
        assert coef(terms, f"v_reserve[{bi},rs,down,west,p2020,{t}]") == pytest.approx(0.95)
    assert step.solution.obj == pytest.approx(1030.9908025756e6, rel=1e-8)


def test_online_connection_reserve(tmp_path_factory) -> None:
    """west_east with linear online
    variables (JSON startup_method) holds upward reserve at its receiving node east and at its sending node west.
    connection_reserve_up_online_linear[west_east,east] = v_flow + R − v_online ≤ 0 (the old maxFlow_online
    coupling, now from its own row), maxFlow_online_linear has no v_reserve; at west the floor −v_flow/0.9 + R ≤ 0
    (no online row: west_east has no in-channel at west)."""
    ents = []
    vals = []
    for node in ("east", "west"):
        e, v = _reserve("ru", "up", f"g_{node}", [(WE, node)], reservation=10.0)
        ents += _group(f"g_{node}", node) + e
        vals += v
    vals += [["connection", WE, "startup_method", b64("linear", "str")]]
    step = _steps(tmp_path_factory, "cr_d4", ents, vals, chain=["init", "west", "coal", "coal_min_load", "wind",
                                                                "network", "unidirectional"])[-1]
    pb = build(step.flex_data)
    on = row_terms(pb, "connection_reserve_up_online_linear", f"{WE},east,")
    assert len(on) == 48
    for row, terms in on.items():
        t = row.split(",")[-1].rstrip("]")
        assert coef(terms, f"v_flow[{WE},west,east,p2020,{t}]") == pytest.approx(1.0)
        assert coef(terms, f"v_reserve[{WE},ru,up,east,p2020,{t}]") == pytest.approx(1.0)
        assert coef(terms, f"v_online_linear[{WE},p2020,{t}]") < 0.0
    assert not row_terms(pb, "connection_reserve_up_online_linear", f"{WE},west,")
    for terms in row_terms(pb, "maxFlow_online_linear", f"{WE},").values():
        assert not [c for c in terms if c.startswith("v_reserve[")]
    west = row_terms(pb, "connection_reserve_up", f"{WE},west,")
    assert len(west) == 48
    for row, terms in west.items():
        t = row.split(",")[-1].rstrip("]")
        assert coef(terms, f"v_flow[{WE},west,east,p2020,{t}]") == pytest.approx(-1.0 / 0.9)


def test_exact_connection_reserve(tmp_path_factory) -> None:
    """Exact ll (forward lw → le) with up and down reserve at lw.  The up row's channel is the reverse arc
    le → lw: ``… + Ū·y ≤ Ū``; the down row's channel is the forward arc lw → le: ``… − Ū·y ≤ 0``."""
    eu, vu = _reserve("ru", "up", "gw", [("ll", "lw")], reservation=50.0)
    ed, vd = _reserve("rd", "down", "gw", [("ll", "lw")], reservation=50.0)
    vals = vu + vd + [["connection", "ll", "transfer_method", b64("exclusive_mip", "str")]]
    step = _steps(tmp_path_factory, "cr_d5", _group("gw", "lw") + eu + ed, vals)[-1]
    pb = build(step.flex_data)
    from tests.engine._lp_rows import row_bounds
    for ud, sign, cap in (("up", 1.0, 1.0), ("down", -1.0, 0.0)):
        rows = row_terms(pb, f"connection_reserve_{ud}_exact", "ll,lw,")
        bounds = row_bounds(pb, f"connection_reserve_{ud}_exact", "ll,lw,")
        assert len(rows) == 2, ud
        for row, terms in rows.items():
            t = row.split(",")[-1].rstrip("]")
            assert coef(terms, f"v_exact_forward[ll,p2020,{t}]") == pytest.approx(sign), (ud, terms)
            assert bounds[row][1] == pytest.approx(cap)


def test_connection_reserve_rolling_and_stochastic(tmp_path_factory) -> None:
    """Every roll of the rolling fullYear dispatch and every branch period of the stochastic 2-day dispatch get the
    connection reserve rows (sending-node floor of a one-way connection)."""
    eu, vu = _reserve("ruw", "up", "gww", [(WE, "west")], reservation=100.0)
    rolls = _steps(tmp_path_factory, "cr_roll", _group("gww", "west") + eu,
                   vu + [*fullyear_first_periods(1, ("dispatch_fullYear_roll",)),
                         ["solve", "dispatch_fullYear_roll", "rolling_solve_horizon", b64(36.0, "float")],
                         ["solve", "dispatch_fullYear_roll", "rolling_solve_jump", b64(24.0, "float")]],
                   chain=["init", "west", "battery", "wind", "coal", "network", "unidirectional", "fullYear",
                          "dispatch_fullYear_roll"])
    assert len(rolls) == 3
    for s in rolls:
        rows = row_terms(build(s.flex_data), "connection_reserve_up", f"{WE},west,")
        assert len(rows) == s.flex_data.dt.height
    from tests.engine._unit_db import FLEXTOOL_ROOT
    ents = [["node", "north", None], ["connection", "dn_north", None],
            ["connection__node__node", ["dn_north", "demand_node", "north"], None]]
    vals = [["node", "north", "node_type", b64("balance", "str")], ["node", "north", "inflow", b64(-150.0, "float")],
            ["node", "north", "penalty_up", b64(5000.0, "float")],
            ["connection", "dn_north", "transfer_method", b64("unidirectional", "str")],
            ["connection", "dn_north", "existing", b64(200.0, "float")]]
    er, vr = _reserve("rdn", "up", "gdn", [("dn_north", "demand_node")], reservation=50.0)
    url, scen = make_db(tmp_path_factory, alt="cr_stoch", values=vals + vr, base_chain=["base", "init", "system",
                                                                                          "2day"],
                        entities=ents + _group("gdn", "demand_node") + er,
                        fixture_json=FLEXTOOL_ROOT / "tests" / "fixtures" / "stochastics.json")
    step = last_stochastic(run(tmp_path_factory, url, scen))
    rows = row_terms(build(step.flex_data), "connection_reserve_up", "dn_north,demand_node,")
    periods = {r.split(",")[-2] for r in rows}
    assert len(rows) == step.flex_data.dt.height and len(periods) > 1


def test_connection_reserve_with_investment(tmp_path_factory) -> None:
    """The built rows carry the channel arc's invest terms (as its maxFlow row): battery_inverter can invest
    (wind_battery_invest), its connection_reserve_up row at west has −M·v_invest_p with the maxFlow multiplier of
    its in-arc battery → west."""
    eu, vu = _reserve("ru", "up", "electricity", [("battery_inverter", "west")], reservation=5.0)
    step = _steps(tmp_path_factory, "cr_inv", eu, vu,
                  chain=["init", "west", "wind", "battery", "battery_invest", "5weeks"])[-1]
    pb = build(step.flex_data)
    up = row_terms(pb, "connection_reserve_up", "battery_inverter,west,")
    mf = row_terms(pb, "maxFlow", "battery_inverter,battery,west,")
    assert up and mf
    for row, terms in up.items():
        d, t = row.split(",")[-2], row.split(",")[-1].rstrip("]")
        inv = {c: v for c, v in terms.items() if c.startswith("v_invest_p[battery_inverter,")}
        mf_inv = {c: v for c, v in mf[f"maxFlow[battery_inverter,battery,west,{d},{t}]"].items()
                  if c.startswith("v_invest_p[battery_inverter,")}
        assert inv and inv == pytest.approx(mf_inv)


# ---------------------------------------------------------------------------
# (3) The net-position headroom reaches 2 × capacity summed over the products

@pytest.mark.parametrize("model", list(LINES))
@pytest.mark.parametrize("case, mw", [("two_full", 200.0), ("two_half", 100.0)])
def test_net_position_two_products_reach_twice_capacity(lines, model: str, case: str, mw: float) -> None:
    """Two up products r1, r2 and two down products d1, d2 at lw, two down products e1, e2 at le, 200 MW each.
    The headroom is capacity − net signed flow, linear in the flow and summed over the products: exporting mw
    from lw, lw's up headroom is 200 + mw MW (stop exporting, then import) and its down headroom 200 − mw; le
    (importing mw) has a down headroom of 200 + mw.  At full export (mw = 200) that is 2 × capacity up at lw
    and down at le, and nothing down at lw; t0002 is the mirror.  Rows: ``capacity_in − net flow + Σ R ≤ 1``
    (one-variable: ``−v_flow + v_flow_back``; regular: ``−v_flow[lw→le] + v_flow[le→lw]``)."""
    step, pb = lines[model]
    line, lw, le = f"ll_{case}", f"lw_{case}", f"le_{case}"
    u = {r: _vals(step, "v_reserve", p=line, r=f"{r}_{case}") for r, *_ in SIX}
    share = mw / 200.0
    for t, sign in (("t0001", 1.0), ("t0002", -1.0)):
        assert u["r1"][t] + u["r2"][t] == pytest.approx(1.0 + sign * share, abs=TOL), t
        assert u["d1"][t] + u["d2"][t] == pytest.approx(1.0 - sign * share, abs=TOL), t
        assert u["e1"][t] + u["e2"][t] == pytest.approx(1.0 + sign * share, abs=TOL), t
        assert all(u[r][t] <= 1.0 + TOL for r in u), t      # each product ≤ max_share × capacity
    back = f"v_flow_back[{line},{lw},{le}," if model == "one_variable" else f"v_flow[{line},{le},{lw},"
    for ud, node, sign, rs in (("up", lw, 1.0, ("r1", "r2")), ("down", lw, -1.0, ("d1", "d2")), ("down", le, 1.0, ("e1", "e2"))):
        rows = _by_step(row_terms(pb, f"connection_reserve_{ud}", f"{line},{node},"))
        assert sorted(rows) == ["t0001", "t0002"], (ud, node)
        for t, terms in rows.items():
            assert coef(terms, f"{back}p2020,{t}]") == pytest.approx(sign)
            assert coef(terms, f"v_flow[{line},{lw},{le},p2020,{t}]") == pytest.approx(-sign)
            for r in rs:
                assert coef(terms, f"v_reserve[{line},{r}_{case},{ud},{node},p2020,{t}]") == pytest.approx(1.0)


def test_net_position_single_product_capped_by_max_share(lines) -> None:
    """One up product r3 and one down product d3 at lw, 400 MW each, the line swinging 200 MW: a single product stays
    at most max_share × capacity (1 unit = 200 MW; ``max_share`` is a share of the provider's capacity), so half
    of r3 is short at t0001 (full export) and half of d3 at t0002 (full import).  The owner's 2 × capacity rule is
    about the sum over products (test above)."""
    step, pb = lines["one_variable"]
    for r, t, family in (("r3_single", "t0001", "reserve_process_upward"), ("d3_single", "t0002", "reserve_process_downward")):
        assert _vals(step, "v_reserve", p="ll_single", r=r)[t] == pytest.approx(1.0, abs=TOL)
        assert _vals(step, "vq_reserve", r=r)[t] == pytest.approx(0.5, abs=TOL)
        rows = row_terms(pb, family, f"ll_single,{r},")
        assert rows and all(coef(terms, f"v_reserve[ll_single,{r},") == pytest.approx(1.0) for terms in rows.values()), family


# ---------------------------------------------------------------------------
# (4) The profile of a connection holds after the reserve is used, at both nodes


@pytest.mark.parametrize("case", list(PROFILED))
def test_a_profile_holds_after_the_reserve_is_used(lines, case) -> None:
    """A line of 100 MW brings 40 MW from lw to le, or 40 back, within *limits* (lower, upper) on its flow from lw to le.
    Four products, 200 MW each, are held side by side: one change of the flow serves the upward reserve at one end and the
    downward one at the other.  max_share 1 is 100 MW.

    40 MW towards lw within ±50: the flow can turn by 90 (upward at le, downward at lw) and grow by 10 (upward at lw, downward
    at le).  An *upper_limit* on a *regular* line is that band, as it holds in each direction; its row at the receiving node
    does not count the flow that it can stop: 50 at le, not 90.  40 MW towards le within 20 … 50: 10 more or 20 less.
    With losses the power at the sending node is 1/0.8 of the flow: 10 → 12.5 and 20 → 25; of the *regular* line, downward at
    lw, 40 stopped and 50/0.8 sent, more than the 100."""
    method, *_, held = PROFILED[case]
    step, _ = lines["one_variable" if method == ONE_VAR else "arcs"]
    for (product, *_), mw in zip(FOUR, held):
        units = _vals(step, "v_reserve", p=f"ll_{case}", r=f"{product}_{case}")
        assert {t: 100.0 * x for t, x in units.items()} == pytest.approx({"t0001": mw, "t0002": mw}), product
