"""Coarse processes in rows that couple several entities: exact connections, DC power flow and the row rule.

Owner decision 2026-11-04 ("Coarse flows for units with online variables / reserves", (8) and the row rule): an
exact connection whose nodes are all coarse is coarse, with one direction per coarse step; a DC line whose nodes
are all coarse is coarse, and the nodes of a DC network whose every line is coarse (its nodes with the same coarse
steps) have one voltage angle per coarse step (Q3: a DC network with a line at the solve's step keeps every angle
per solve step).  A row whose every member is coarse
— the capacity-margin, inertia, non-synchronous and flow-group instant-flow rows of a group, a user constraint, the
forecast storage-use tie, a DC power-flow row between coarse-angle nodes — is one averaged row per coarse step
(``<family>_coarse``); a row that mixes coarse and fine members stays per solve step and reads the coarse terms at
their constant value.  The inertia / non-synchronous slack of an averaged row is one value per coarse step.

Exact checks are relational: the coarse model has the objective of the model whose processes keep the solve's step
with their values tied over each coarse step (every parameter constant within each step), and the structure of
the rows.  Fixtures: ``tests/fixtures/lh2_three_region.json`` (h2_* / lh2_* daily nodes; the liquefiers h2 -> lh2
and the pipes lh2 <-> lh2 are between daily nodes, the electrolysers elec -> h2 are not; one week of hourly steps),
``case14_dc_power_flow.json`` (4 hourly steps) and ``stochastics.json``, with override alternatives built from
JSON under the pytest tmp dir.
"""
from __future__ import annotations

import polars as pl
import pytest

from tests.db_utils import b64_map, scenario_chain
from tests.engine._lp_rows import row_bounds, row_terms
from tests.engine._unit_db import b64, build, last_stochastic, make_db, run, utf8, without_realization
from tests.engine.test_coarse_flows import (
    LH2_COARSE, STOCH, _STOCH_ENTITIES, _coarse_procs, _forecasts, _keys, _lh2, _stoch_values, _tmap_lh2,
    _total_objective,
)
from tests.engine.test_coarse_groups import DC

pytestmark = pytest.mark.solver

_DAYS = [f"t{24 * k + 1:04d}" for k in range(7)]


def _cols(pb, prefix: str) -> list[str]:
    return [c for c in pb.canonicalise().col_names if c.startswith(prefix)]


def _steps_of(rows: dict) -> list[str]:
    return sorted(_keys(r)[-1] for r in rows)


# ---------------------------------------------------------------------------
# The fine model with every coarse value tied over its coarse step

_LEVELS = ("v_flow", "v_flow_back", "v_online_linear", "v_online_integer", "v_reserve", "v_exact_forward",
           "v_angle", "vq_inertia", "vq_non_synchronous")


def _add_ties(pb, fd) -> None:
    """In the fine LP ``pb`` of ``fd`` (every entity at the solve's step): ``x[…,t] = x[…,b]`` for each level x of
    a coarse entity and each interior fine step t of its coarse step b (the variable's coarse steps:
    ``engine.output._coarse_flows.coarse_steps`` — the coarse processes, the coarse-angle nodes, the groups of an
    averaged inertia / non-synchronous row)."""
    from polar_high.engine import Var

    from flextool.engine.output._coarse_flows import coarse_steps

    for name in _LEVELS:
        var = pb._vars.get(name)
        steps = coarse_steps(fd, name)
        if var is None or steps is None:
            continue
        dims = var.dims
        key = steps.columns[0]
        st = steps.rename({key: f"_{dims[0]}", "d": "_d", "b_first": "_b_first", "t": "_t"})
        fr = var.frame.with_columns(*(pl.col(c).cast(pl.Utf8).alias(f"_{c}") for c in dims))
        inner = (fr.join(st, on=[f"_{dims[0]}", "_d", "_t"], how="inner")
                 .filter(pl.col("_t") != pl.col("_b_first")))
        if inner.height == 0:
            continue
        first = fr.select(*[f"_{c}" for c in dims], pl.col("col_id").alias("__first"))
        keys = [f"_{c}" for c in dims[:-1]]
        paired = inner.join(first.rename({"_t": "_b_first"}), on=[*keys, "_b_first"], how="inner")
        assert paired.height == inner.height, name
        pb.add_cstr(f"tie_{name}", over=inner.select(dims), sense="==",
                    lhs_terms={"a": Var(name, dims, inner.select(*dims, "col_id")),
                               "b": -Var(name, dims, paired.select(*dims, pl.col("__first").alias("col_id")))},
                    rhs_terms={})


def _tied_fine(monkeypatch) -> None:
    """Build every solve fine (the model ignores the coarse processes) with the coarse values tied
    (:func:`_add_ties`).  The tie rows are a test device outside the autoscale registry: not strict there."""
    import flextool.engine.model.core as core
    from flextool.engine.model import _coarse_flows

    monkeypatch.delenv("FLEXTOOL_AUTOSCALE_STRICT", raising=False)
    monkeypatch.setattr(_coarse_flows, "prepare", lambda b: None)
    original = core.build_flextool

    def build_tied(pb, data, *args, **kwargs):
        out = original(pb, data, *args, **kwargs)
        _add_ties(pb, data)
        return out

    monkeypatch.setattr(core, "build_flextool", build_tied)


def _assert_equals_tied(coarse: dict, tied: dict) -> None:
    assert len(coarse) == len(tied)
    assert _total_objective(coarse) == pytest.approx(_total_objective(tied), rel=1e-9)


# ---------------------------------------------------------------------------
# Exact connections: one direction per coarse step

_EXACT = [["connection", "pipe_AB", "transfer_method", b64("exclusive_mip")],
          ["solve", "lh2_week", "solver_mip_gap", b64(1e-9)]]


def test_exact_connection_is_coarse_with_one_direction_per_day(tmp_path_factory, monkeypatch) -> None:
    """pipe_AB (lh2_A <-> lh2_B, both daily) with the exclusive_mip transfer method is coarse: its direction switch has 7
    columns (one per day), its direction rows are one averaged row per day (maxFlow_exact_{forward,reverse}_coarse:
    v_flow ≤ Ū_b · v_exact_forward[pipe_AB,d,b]) and none per hour; its flows have 7 columns per arc.  Before: an
    exact connection kept the solve's step (168 columns, 168 rows per direction).  With every parameter constant within a day, the
    objective is that of the hourly model whose flows and direction switch are tied over each day."""
    coarse = _lh2(tmp_path_factory, "rr_exact", _EXACT)
    fd = last_stochastic(coarse).flex_data
    assert _coarse_procs(fd) == LH2_COARSE
    pb = build(fd)
    assert [_keys(c)[-1] for c in _cols(pb, "v_exact_forward[pipe_AB,")] == _DAYS
    for fam in ("maxFlow_exact_forward_coarse", "maxFlow_exact_reverse_coarse"):
        assert _steps_of(row_terms(pb, fam, "pipe_AB,")) == _DAYS, fam
    for fam in ("maxFlow_exact_forward", "maxFlow_exact_reverse"):
        assert not row_terms(pb, fam, "pipe_AB,"), fam
    for arc in ("pipe_AB,lh2_A,lh2_B,", "pipe_AB,lh2_B,lh2_A,"):
        assert [_keys(c)[-1] for c in _cols(pb, f"v_flow[{arc}")] == _DAYS
    # One averaged row: the flow and the switch of the same day.
    row = row_terms(pb, "maxFlow_exact_forward_coarse", "pipe_AB,lh2_A,lh2_B,y2030,t0025")
    terms = next(iter(row.values()))
    assert set(terms) == {"v_flow[pipe_AB,lh2_A,lh2_B,y2030,t0025]", "v_exact_forward[pipe_AB,y2030,t0025]"}
    _tied_fine(monkeypatch)
    _assert_equals_tied(coarse, _lh2(tmp_path_factory, "rr_exact_fine", _EXACT))


# ---------------------------------------------------------------------------
# DC power flow: angles per coarse step where every line of the DC network is coarse

_BUSES = [f"bus_{i}" for i in range(1, 15)]


def _dc_case(tmp_path_factory, alt: str, buses: list[str], load3: "list[float] | None" = None,
             buses_4h: tuple[str, ...] = ()) -> dict:
    """case14 on 4 hourly steps with ``buses`` in the 2-h group blk and ``buses_4h`` in the 4-h group blk4
    (constant inflows; ``load3`` the hourly inflow of bus_3)."""
    four = b64_map({f"t000{i}": 1.0 for i in range(1, 5)}, "time")
    ents = [["timeline", "tl_dispatch", None], ["group", "blk", None]]
    ents += [["group__node", ["blk", n], None] for n in buses]
    vals = [["timeline", "tl_dispatch", "timestep_duration", four],
            ["timeset", "ts_dispatch", "timeset_duration", b64_map({"t0001": 4.0}, "time")],
            ["group", "blk", "new_stepduration", b64(2.0)]]
    if buses_4h:
        ents += [["group", "blk4", None], *(["group__node", ["blk4", n], None] for n in buses_4h)]
        vals.append(["group", "blk4", "new_stepduration", b64(4.0)])
    if load3 is not None:
        vals.append(["node", "bus_3", "inflow", b64_map({f"t000{i}": v for i, v in enumerate(load3, 1)}, "time")])
    url, scen = make_db(tmp_path_factory, alt=alt, values=vals,
                        base_chain=scenario_chain(DC, "dc_opf_test"), entities=ents,
                        fixture_json=DC)
    return run(tmp_path_factory, url, scen)


#: The two networks that several tests read: every bus coarse, with a bus_3 inflow that changes between the two coarse steps
#: (constant within each), and only bus_13 and bus_14.
_NETWORKS = {"all": (_BUSES, [-94.2, -94.2, -250.0, -250.0]), "mixed": (["bus_13", "bus_14"], None)}


@pytest.fixture(scope="module")
def dc(tmp_path_factory) -> dict[str, dict]:
    return {k: _dc_case(tmp_path_factory, f"rr_dc_{k}", *case) for k, case in _NETWORKS.items()}


def test_all_coarse_dc_network_has_angles_per_coarse_step(dc) -> None:
    """Every bus of case14 in a 2-h group: every line is coarse, every bus a coarse-angle node with 2 angle
    columns (t0001, t0003); each line has one dc_flow_eq_coarse row per coarse step on its flow, reverse flow and
    the two end angles of that step, and no hourly row; the reference angle is pinned once per coarse step.
    Before: DC lines kept the solve's step (angles, flows and rows on all 4 hours)."""
    fd = last_stochastic(dc["all"]).flex_data
    lines = set(utf8(fd.connection_dc_power_flow)["p"].to_list())
    assert lines and _coarse_procs(fd) == lines
    pb = build(fd)
    for n in _BUSES:
        assert [_keys(c)[-1] for c in _cols(pb, f"v_angle[{n},")] == ["t0001", "t0003"], n
    assert not row_terms(pb, "dc_flow_eq")
    rows = row_terms(pb, "dc_flow_eq_coarse", "line_1_2,")
    assert _steps_of(rows) == ["t0001", "t0003"]
    terms = rows["dc_flow_eq_coarse[line_1_2,bus_1,bus_2,p1,t0003]"]
    assert {c for c in terms if c.startswith("v_angle")} == {"v_angle[bus_1,p1,t0003]", "v_angle[bus_2,p1,t0003]"}
    assert {c for c in terms if c.startswith("v_flow")} == {"v_flow[line_1_2,bus_1,bus_2,p1,t0003]",
                                                            "v_flow_back[line_1_2,bus_1,bus_2,p1,t0003]"}
    assert _steps_of(row_terms(pb, "dc_reference_angle_eq")) == ["t0001", "t0003"]


@pytest.mark.parametrize("network", list(_NETWORKS))
def test_coarse_dc_network_equals_tied_fine_model(tmp_path_factory, monkeypatch, dc, network) -> None:
    """The all-coarse DC network (inflows constant within each coarse step) has the objective of the hourly model whose
    flows and angles are tied over each 2-h step; and so does the mixed case (bus_13 and bus_14 coarse, line_13_14
    coarse, the other lines at the solve's step)."""
    _tied_fine(monkeypatch)
    _assert_equals_tied(dc[network], _dc_case(tmp_path_factory, f"rr_dc_{network}_fine", *_NETWORKS[network]))


def test_dc_line_at_a_node_with_a_fine_line_keeps_per_step_rows(dc) -> None:
    """bus_13 and bus_14 in the 2-h group: line_13_14 is coarse (2 flow columns per arc), but bus_13 also has the
    hourly lines line_12_13 and line_6_13, and bus_14 the hourly line_9_14, so both keep an angle per solve step
    (Q3); line_13_14's dc_flow_eq stays per solve step (4 rows) with its flow at the coarse step's column (the row
    rule: a mixed row) and the behaviour notice names it."""
    from flextool.engine.preprocess.flex_data import coarse_process_reasons

    fd = last_stochastic(dc["mixed"]).flex_data
    assert _coarse_procs(fd) == {"line_13_14"}
    pb = build(fd)
    assert [_keys(c)[-1] for c in _cols(pb, "v_flow[line_13_14,")] == ["t0001", "t0003"]
    for n in ("bus_13", "bus_14"):
        assert len(_cols(pb, f"v_angle[{n},")) == 4
    rows = row_terms(pb, "dc_flow_eq", "line_13_14,")
    assert _steps_of(rows) == ["t0001", "t0002", "t0003", "t0004"]
    assert "v_flow[line_13_14,bus_13,bus_14,p1,t0001]" in rows["dc_flow_eq[line_13_14,bus_13,bus_14,p1,t0002]"]
    assert not row_terms(pb, "dc_flow_eq_coarse")
    why = coarse_process_reasons(fd, fd.process_coarse_step)["line_13_14"]
    assert any("DC power-flow row stays at the solve's step" in w for w in why)


def _per_step_angles(monkeypatch) -> None:
    """Build every model with every voltage angle per solve step (no coarse-angle node); flows stay coarse."""
    import flextool.engine.preprocess.flex_data as fdm
    from flextool.engine.preprocess.flex_data import _coarse

    def no_coarse_angle(d):
        return pl.DataFrame(schema={c: pl.Utf8 for c in ("n", "d", "b_first", "t")})

    # The package for the readers outside it, _coarse for its own reader (the DC-line notice).
    for module in (fdm, _coarse):
        monkeypatch.setattr(module, "coarse_angle_steps", no_coarse_angle)


@pytest.mark.parametrize("buses, buses_4h, load3", [
    # bus_12's lines (line_6_12, line_12_13) are coarse, but bus_6 and bus_13 also have hourly lines.
    (["bus_6", "bus_12", "bus_13"], (), [-94.2, -250.0, -94.2, -250.0]),
    # Every line coarse, but bus_14 has 4-h steps and the lines at it 2-h steps.
    ([f"bus_{i}" for i in range(1, 14)], ("bus_14",), [-94.2, -94.2, -250.0, -250.0]),
], ids=["fine-line-in-network", "different-coarse-steps"])
def test_dc_network_not_all_coarse_keeps_per_step_angles(tmp_path_factory, monkeypatch, buses, buses_4h,
                                                         load3) -> None:
    """A coarse angle is held only where the whole DC network is coarse with one set of coarse steps.  In a network
    with an hourly line (or with nodes of different coarse steps) a coarse angle would force the coarse lines' rows
    (flow and one end angle constant over the step) to hold the neighbouring angles constant too, and through
    them the hourly lines' flows.  So every angle stays per solve step: the model equals the same coarse model
    built with every angle per solve step.  Before: bus_12 (bus_14) had one angle per coarse step and the objective
    was higher (the hourly lines lost their per-step physics)."""
    coarse = _dc_case(tmp_path_factory, f"rr_dc_net_{len(buses_4h)}", buses, load3, buses_4h)
    fd = last_stochastic(coarse).flex_data
    pb = build(fd)
    for n in ("bus_12", "bus_14"):
        assert len(_cols(pb, f"v_angle[{n},")) == 4, n
    assert not row_terms(pb, "dc_flow_eq_coarse")
    _per_step_angles(monkeypatch)
    per_step = _dc_case(tmp_path_factory, f"rr_dc_net_ps_{len(buses_4h)}", buses, load3, buses_4h)
    assert _total_objective(coarse) == pytest.approx(_total_objective(per_step), rel=1e-9)


def test_all_coarse_dc_network_equals_per_step_angles(tmp_path_factory, monkeypatch, dc) -> None:
    """In an all-coarse DC network with one set of coarse steps the per-step rows of the coarse lines already hold
    every angle difference constant over a coarse step, and the reference angle is 0: one angle per coarse step
    is exact (equal objective with every angle per solve step), here with a bus_3 inflow that changes between the
    two coarse steps."""
    _per_step_angles(monkeypatch)
    per_step = _dc_case(tmp_path_factory, "rr_dc_all_ps", *_NETWORKS["all"])
    assert _total_objective(dc["all"]) == pytest.approx(_total_objective(per_step), rel=1e-9)


def test_angle_outputs_are_constant_within_a_coarse_step(dc) -> None:
    """The readers write a coarse-angle node's angle on every solve step, constant through its coarse step
    (``engine.output._coarse_flows.var_values``, copy mode): 4 values per bus, equal in pairs."""
    from flextool.engine.output._coarse_flows import var_values

    step = last_stochastic(dc["all"])
    ang = utf8(var_values(step.solution, step.flex_data, "v_angle"))
    for n in ("bus_5", "bus_9"):
        v = ang.filter(pl.col("n") == n).sort("t")
        assert v["t"].to_list() == ["t0001", "t0002", "t0003", "t0004"]
        vals = v["value"].to_list()
        assert vals[0] == vals[1] and vals[2] == vals[3]


# ---------------------------------------------------------------------------
# The row rule: group rows, flow-group instant limits and user constraints, all in one investment solve
#
# Each limit has members of its own.  A *sink* is a daily node fed only by a daily link from h2_B, with a demand above what
# its limit lets through, so the limit binds; the lh2 nodes have a constant demand (their hourly inflow would vary within a
# day).  ``constants``: every parameter constant within a day, so that the model equals the tied hourly model;
# ``varying``: limits that vary within a day.

#: The demand of each sink (MW): fg_day and fg_part limit the instant flow of their link, uc_day is a user constraint on the
#: flow of its link and cm_day a capacity margin at its node.
_SINKS = {"fg_day": 9.0, "fg_part": 8.0, "uc_day": 7.0, "cm_day": 5.0}
_CONST_LH2 = [["node", "lh2_A", "inflow", b64(-60.0)], ["node", "lh2_B", "inflow", b64(-60.0)]]
_INVEST = [["solve", "lh2_week", param, b64({"value_type": "str", "data": ["y2030"]}, "array")]
           for param in ("invest_periods", "realized_invest_periods")]


def _sinks() -> tuple[list, list]:
    ents, vals = [], [*_CONST_LH2, *_INVEST]
    for name, mw in _SINKS.items():
        node, link = f"sink_{name}", f"link_{name}"
        ents += [["node", node, None], ["group__node", ["daily_group", node], None], ["connection", link, None],
                 ["connection__node__node", [link, "h2_B", node], None]]
        vals += [["node", node, "node_type", b64("balance")], ["node", node, "inflow", b64(-mw)],
                 ["node", node, "penalty_up", b64(9000.0)], ["connection", link, "existing", b64(100.0)],
                 ["connection", link, "efficiency", b64(1.0)], ["connection", link, "transfer_method", b64("regular")]]
    return ents, vals


def _group(g: str, nodes: list[str], **values) -> tuple[list, list]:
    return ([["group", g, None]] + [["group__node", [g, n], None] for n in nodes],
            [["group", g, param, v if isinstance(v, list) else b64(v)] for param, v in values.items()])


def _inertia(g: str, limit) -> tuple[list, list]:
    """Liquefier_A / _B carry an inertia constant on their lh2 outputs, less than ``limit`` at their usual load: the slack is
    used."""
    ents, vals = _group(g, ["lh2_A", "lh2_B"], has_inertia="yes", inertia_limit=limit, penalty_inertia=10.0)
    return ents, vals + [["unit__outputNode", [f"liquefier_{x}", f"lh2_{x}"], "inertia_constant", b64(v)]
                         for x, v in (("A", 2.0), ("B", 3.0))]


def _nonsync(g: str, limit) -> tuple[list, list]:
    """Liquefier_A's output is non-synchronous; the group allows less than its share: the slack is used."""
    ents, vals = _group(g, ["lh2_A", "lh2_B"], has_non_synchronous="yes", non_synchronous_limit=limit, penalty_non_synchronous=10.0)
    return ents, vals + [["unit__outputNode", ["liquefier_A", "lh2_A"], "is_non_synchronous", b64("yes")]]


def _instant(fg: str, members: list[tuple[str, str]], cap, fee: float | None = None) -> tuple[list, list]:
    vals = [["flowGroup", fg, "max_instant_flow", cap if isinstance(cap, list) else b64(cap)]]
    if fee is not None:
        vals.append(["flowGroup", fg, "fee_above_max_instant_flow", b64(fee)])
    return [["flowGroup", fg, None]] + [["flowGroup__connection__node", [fg, *m], None] for m in members], vals


def _uc(name: str, members: list[tuple[str, str]], constant: float) -> tuple[list, list]:
    """User constraint ``name``: Σ flows of ``members`` (``(connection, node)``) ≤ ``constant``."""
    ents = [["constraint", name, None]] + [["connection__node", [*m], None] for m in members]
    vals = [["constraint", name, "sense", b64("less_than")], ["constraint", name, "constant", b64(constant)]]
    return ents, vals + [["connection__node", [*m], "constraint_flow_coeff", b64_map({name: 1.0}, "constraint")] for m in members]


def _margin(g: str, node: str, mw: float) -> tuple[list, list]:
    return _group(g, [node], capacity_margin_method="absolute", capacity_margin_absolute=mw, penalty_capacity_margin=100.0)


def _first_half_of_the_day(cap: float) -> list:
    """``cap`` authored on the first 12 hours of each day only (no limit on the other hours)."""
    return b64_map({f"t{h + 1:04d}": cap for h in range(168) if h % 24 < 12}, "time")


def _halves(first: float, second: float) -> list:
    """``first`` in the first 12 hours of each day, ``second`` in the last 12."""
    return _tmap_lh2(lambda h: first if h % 24 < 12 else second)


_CONSTANTS = [
    _sinks(), _inertia("lh2_in", 5000.0), _nonsync("lh2_ns", 0.02),
    _instant("fg_day", [("link_fg_day", "sink_fg_day")], 6.0),
    _instant("fg_part", [("link_fg_part", "sink_fg_part")], _first_half_of_the_day(5.0)),
    _instant("fg_mixed", [("pipe_AB", "lh2_B"), ("electrolyser_A", "h2_A")], 60.0),
    _uc("uc_day", [("link_uc_day", "sink_uc_day")], 4.0),
    _uc("uc_mixed", [("pipe_BC", "lh2_C"), ("electrolyser_C", "h2_C")], 70.0),
    # The flow members of a margin are the processes at its nodes that do not count at capacity (storage-backed units,
    # connections, consumption): cm_day has the coarse link only; h2_A the hourly electrolyser_A and the coarse liquefier_A.
    _margin("cm_day", "sink_cm_day", 10.0), _margin("cm_mixed", "h2_A", 20.0)]
_VARYING = [
    _sinks(), _inertia("lh2_in", _halves(4000.0, 6000.0)),
    _nonsync("ns_map", _halves(0.01, 0.03)), _nonsync("ns_const", 0.02),
    _instant("fg_day", [("link_fg_day", "sink_fg_day")], _halves(3.0, 7.0), fee=5.0),
    _instant("fg_part", [("link_fg_part", "sink_fg_part")], _first_half_of_the_day(5.0), fee=6.0)]


def _limits(tmp_path_factory, alt: str, limits: list) -> dict:
    ents, vals = ([row for part in limits for row in part[i]] for i in (0, 1))
    seen: list = []
    for row in vals:                # what two limits share is written once
        if row not in seen:
            seen.append(row)
    return _lh2(tmp_path_factory, alt, seen, ents)


@pytest.fixture(scope="module")
def constants(tmp_path_factory):
    steps = _limits(tmp_path_factory, "rr_const", _CONSTANTS)
    return steps, last_stochastic(steps), build(last_stochastic(steps).flex_data)


@pytest.fixture(scope="module")
def varying(tmp_path_factory):
    from flextool.engine.preprocess.flex_data import coarse_process_reasons

    fd = last_stochastic(_limits(tmp_path_factory, "rr_varying", _VARYING)).flex_data
    return fd, build(fd), coarse_process_reasons(fd, fd.process_coarse_step)


#: The averaged rows, and the group, flow group or constraint they belong to.
_AVERAGED = {"inertia_constraint": "lh2_in", "non_sync_constraint": "lh2_ns", "maxInstant_flow": "fg_day",
             "process_constraint_less_than": "uc_day", "capacityMargin": "cm_day"}


@pytest.mark.parametrize("family, key", list(_AVERAGED.items()))
def test_a_row_of_coarse_processes_is_one_row_per_day(constants, family, key) -> None:
    """A row whose members are all coarse is one averaged row per day (<family>_coarse), none per hour.  Before, a process
    at a node of an inertia / non-synchronous group, or with a flow term in a user constraint, kept the solve's step."""
    _, step, pb = constants
    assert _coarse_procs(step.flex_data) == LH2_COARSE | {f"link_{name}" for name in _SINKS}
    assert _steps_of(row_terms(pb, f"{family}_coarse", f"{key},")) == _DAYS
    assert not row_terms(pb, family, f"{key},")


def test_the_slack_of_an_averaged_row_is_one_per_day(constants) -> None:
    _, _, pb = constants
    for slack in ("vq_inertia[lh2_in,", "vq_non_synchronous[lh2_ns,"):
        assert [_keys(c)[-1] for c in _cols(pb, slack)] == _DAYS, slack


@pytest.mark.parametrize("family, key, coarse_flow", [
    ("maxInstant_flow", "fg_mixed", "v_flow[pipe_AB,"), ("process_constraint_less_than", "uc_mixed", "v_flow[pipe_BC,"),
    ("capacityMargin", "cm_mixed", "v_flow[liquefier_A,")])
def test_a_row_that_mixes_coarse_and_fine_flows_stays_per_step(constants, family, key, coarse_flow) -> None:
    """The row also has an hourly electrolyser: 168 rows, each reading the coarse flow at its day's column."""
    _, step, pb = constants
    rows = row_terms(pb, family, f"{key},")
    assert len(rows) == 168 and not row_terms(pb, f"{family}_coarse", f"{key},")
    for row, terms in rows.items():
        day = _DAYS[(int(_keys(row)[-1][1:]) - 1) // 24]
        read = {_keys(c)[-1] for c in terms if c.startswith(coarse_flow)}
        assert read == {day}, row
        assert any(c.startswith("v_flow[electrolyser_") and _keys(c)[-1] == _keys(row)[-1] for c in terms), row


def test_the_notice_names_a_mixed_row(constants) -> None:
    from flextool.engine.preprocess.flex_data import coarse_process_reasons

    fd = constants[1].flex_data
    why = coarse_process_reasons(fd, fd.process_coarse_step)
    assert any("flow-group instant-flow row of 'fg_mixed' stays at the solve's step" in w for w in why["pipe_AB"])
    assert not any("uses the step mean" in w for reasons in why.values() for w in reasons)          # all limits are constant


def test_instant_flow_on_part_of_a_coarse_step_stays_per_step(constants) -> None:
    """fg_part's max_instant_flow is authored on the first 12 hours of each day only, so the fine model has a row
    on those hours and none on the others.  An averaged row would count the 12 hours without a row as a limit of 0
    (bound (12·5 + 12·0)/24 = 2.5 MW); instead the row stays per solve step on the hours it covers: 12 rows per day
    with the authored bound 5 MW, each on the day's flow column, no maxInstant_flow_coarse row."""
    _, _, pb = constants
    assert not row_terms(pb, "maxInstant_flow_coarse", "fg_part,")
    bounds = row_bounds(pb, "maxInstant_flow", "fg_part,")
    assert _steps_of(bounds) == [f"t{h + 1:04d}" for h in range(168) if h % 24 < 12]
    assert all(hi == pytest.approx(5.0) for _, hi in bounds.values())
    terms = row_terms(pb, "maxInstant_flow", "fg_part,y2030,t0030")["maxInstant_flow[fg_part,y2030,t0030]"]
    assert set(terms) == {f"v_flow[link_fg_part,{a},{b},y2030,t0025]"
                          for a, b in (("h2_B", "sink_fg_part"), ("sink_fg_part", "h2_B"))}


def test_the_coarse_rows_equal_the_tied_fine_model(tmp_path_factory, monkeypatch, constants) -> None:
    """With every parameter constant within a day, the coarse model has the objective of the hourly model whose flows and
    slacks are tied over each day.  Each limit counts in it: its rows have a price (a sink's demand is above its limit; the
    inertia, the non-synchronous share and the margins use their slack).  The slack outputs are constant within each day
    (copy mode) and equal the tied model's."""
    from flextool.engine.output._coarse_flows import var_values

    coarse, step, _ = constants
    for family, key in [*((f"{f}_coarse", k) for f, k in _AVERAGED.items()), ("maxInstant_flow", "fg_part"),
                        ("maxInstant_flow", "fg_mixed"), ("process_constraint_less_than", "uc_mixed"),
                        ("capacityMargin", "cm_mixed")]:
        price = [v for k, v in step.solution.constraint_dual(family).iter_rows() if k.startswith(f"{key},")]
        assert max(map(abs, price)) > 1e-9, (family, key)
    _tied_fine(monkeypatch)
    tied = _limits(tmp_path_factory, "rr_const_fine", _CONSTANTS)
    _assert_equals_tied(coarse, tied)
    fine = last_stochastic(tied)
    for slack in ("vq_inertia", "vq_non_synchronous"):
        vc, vf = (utf8(var_values(x.solution, x.flex_data, slack)).sort("g", "d", "t") for x in (step, fine))
        assert vc.height == vf.height == 168
        assert vc["value"].to_list() == pytest.approx(vf["value"].to_list(), abs=1e-6)
        assert vc["value"].sum() > 1e-6


def test_a_limit_that_varies_within_a_day_uses_its_step_mean(varying) -> None:
    """Hand derivation (EQ. <family>_coarse, w = Δt/Δ_b = 1/24):

    * inertia_limit 4000 / 6000 MWs: the bound is (12·4000 + 12·6000)/24 = 5000 MWs, and so is the coefficient of the
      day's one slack column (vq · mean(L));
    * max_instant_flow 3 / 7 MW: the bound is (12·3 + 12·7)/24 = 5 MW, on the day's one column of each direction.

    The coarse-flow behaviour notice names the varying limit for the processes in its rows."""
    _, pb, why = varying
    bounds = row_bounds(pb, "inertia_constraint_coarse", "lh2_in,")
    assert _steps_of(bounds) == _DAYS
    assert all(lo == pytest.approx(5000.0, rel=1e-12) for lo, _ in bounds.values())
    row = row_terms(pb, "inertia_constraint_coarse", "lh2_in,y2030,t0025")["inertia_constraint_coarse[lh2_in,y2030,t0025]"]
    assert row["vq_inertia[lh2_in,y2030,t0025]"] == pytest.approx(5000.0, rel=1e-12)
    assert any("inertia row of 'lh2_in' uses the step mean" in w for w in why["liquefier_A"])
    bounds = row_bounds(pb, "maxInstant_flow_coarse", "fg_day,")
    assert _steps_of(bounds) == _DAYS and not row_terms(pb, "maxInstant_flow", "fg_day,")
    assert all(hi == pytest.approx(5.0) for _, hi in bounds.values())
    row = row_terms(pb, "maxInstant_flow_coarse", "fg_day,y2030,t0025")["maxInstant_flow_coarse[fg_day,y2030,t0025]"]
    assert {c for c in row if c.startswith("v_flow[")} == {
        f"v_flow[link_fg_day,{a},{b},y2030,t0025]" for a, b in (("h2_B", "sink_fg_day"), ("sink_fg_day", "h2_B"))}
    assert any("flow-group instant-flow row of 'fg_day' uses the step mean" in w for w in why["link_fg_day"])


def test_non_synchronous_limit_varying_within_a_day_is_its_step_mean(varying) -> None:
    """non_synchronous_limit 1 % / 3 %: every right-hand-side term is × ns_limit and the rest of each term is constant
    within the day (the coarse flows are one column per day, the inflows a constant −60 MW), so the row's coefficients and
    bound take the limit's step mean (12·0.01 + 12·0.03)/24 = 0.02: the row of ns_const with its constant 2 %, coefficient
    by coefficient.  The notice names ns_map only."""
    _, pb, why = varying
    rows = {g: row_terms(pb, "non_sync_constraint_coarse", f"{g},") for g in ("ns_map", "ns_const")}
    assert _steps_of(rows["ns_map"]) == _steps_of(rows["ns_const"]) == _DAYS
    bounds = {g: row_bounds(pb, "non_sync_constraint_coarse", f"{g},") for g in rows}
    for name, terms in rows["ns_const"].items():
        twin = name.replace("ns_const", "ns_map")
        assert {c.replace("ns_map", "ns_const"): v for c, v in rows["ns_map"][twin].items()} == pytest.approx(terms, rel=1e-12)
        assert bounds["ns_map"][twin] == pytest.approx(bounds["ns_const"][name], rel=1e-12)
        assert any(not c.startswith(("vq_", "v_flow[liquefier_A,")) for c in terms), "no right-hand-side (× ns_limit) column"
    named = [w for w in why["liquefier_A"] if "non-synchronous row of" in w]
    assert any("'ns_map' uses the step mean" in w for w in named) and not any("ns_const" in w for w in named)


@pytest.mark.parametrize("fg, family, n", [("fg_day", "maxInstant_flow_coarse", 7), ("fg_part", "maxInstant_flow", 7 * 12)])
def test_instant_flow_fee_deviation_follows_the_rows(varying, fg, family, n) -> None:
    """fee_above_max_instant_flow: the deviation has one column per row, so with the cap on the whole day (one
    maxInstant_flow_coarse row per day) one column per day, and with the cap on the first 12 hours of each day only (12
    rows a day) one column per hour row: 7 vs 84 columns; each row holds its own column."""
    _, pb, _ = varying
    rows = row_terms(pb, family, f"{fg},")
    assert len(_cols(pb, f"vq_instant_flow_above[{fg},")) == len(rows) == n
    for row, terms in rows.items():
        (dev,) = [c for c in terms if c.startswith("vq_instant_flow_above[")]
        assert _keys(dev)[-1] == _keys(row)[-1], (row, dev)


# ---------------------------------------------------------------------------
# The forecast storage-use tie, averaged over the coarse step

# stochastics.json with 'upper' (a daily storage node whose only process is upper_turbine, coarse) also in the
# stochastic group: its tie has only coarse members.  hydro_reservoir also has the hourly hydro plant: mixed.
_STOCH_UPPER = _STOCH_ENTITIES + [["group__node", ["add_stochastics", "upper"], None]]


def _stoch_upper(tmp_path_factory, alt: str) -> dict:
    url, scen = make_db(tmp_path_factory, alt=alt, values=_stoch_values(24.0),
                        base_chain=scenario_chain(STOCH, "2_day_stochastic_dispatch"), entities=_STOCH_UPPER,
                        fixture_json=STOCH)
    return run(tmp_path_factory, url, scen)


def test_storage_use_tie_of_a_coarse_node_is_averaged(tmp_path_factory, monkeypatch) -> None:
    """2-day stochastic dispatch, every step tied: the tie of 'upper' (members: upper_turbine, coarse) is one
    non_anticipativity_storage_use_coarse row per forecast pair and day (the row's Δt-weighted mean, so a slope
    that varies within the day enters by its step mean instead of over-determining 24 hourly ties of one flow
    column); hydro_reservoir, with the hourly hydro plant, keeps its hourly ties, each reading upper_turbine's
    flow at its day's column.  The objective equals the tied hourly model's."""
    coarse = _stoch_upper(tmp_path_factory, "rr_na")
    fd = last_stochastic(coarse).flex_data
    pairs = sum(len(f) - 1 for f in _forecasts(fd).values())
    assert pairs >= 1 and "upper_turbine" in _coarse_procs(fd)
    pb = build(fd)
    rows = row_terms(pb, "non_anticipativity_storage_use_coarse", "upper,")
    assert len(rows) == 2 * pairs
    assert {_keys(r)[-1] for r in rows} == {"t0001", "t0025"}
    assert not row_terms(pb, "non_anticipativity_storage_use", "upper,")
    hydro = row_terms(pb, "non_anticipativity_storage_use", "hydro_reservoir,")
    assert len(hydro) == 48 * pairs
    _tied_fine(monkeypatch)
    _assert_equals_tied(without_realization(coarse), without_realization(_stoch_upper(tmp_path_factory, "rr_na_f")))
