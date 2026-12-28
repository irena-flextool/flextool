"""A one-variable connection (``no_losses_no_variable_cost``, DC power-flow lines) has one signed flow (package K).

* ``other_operational_cost`` is not used (it would be a cost one way and a revenue the other): the LP and the
  objective are those without it.
* ``efficiency`` ≠ 1 cannot be a loss (it would be a gain in the reverse direction).  It is not used (slope 1) on a
  DC power-flow line and when the two nodes share a ``unit_of_measure`` or either has none; between nodes in
  different units it is a conversion, the same in both directions: the forward flow takes f · slope from the source
  and the reverse flow gives f · slope back there.

These values are kept for the connection's other transfer methods, so no run warns about them (W-0589, W-0590 and
W-0591 are retired): ``_no_warning`` checks that none of them is given.

The model is ``lossless_2way`` of ``tests.json``: ``ll`` (200 MW) between lw and le, lw exports 100 MW at t0001
and imports 100 MW at t0002.  The cases are copies of it, lw_<case>, le_<case> and ll_<case>, in two models
(:data:`LINES`): in ``no_units`` no node has a ``unit_of_measure`` and no connection a cost.
"""
from __future__ import annotations

import polars as pl
import pytest

from tests._support.coded_warnings import capture_coded
from tests.db_utils import b64_map, named_apart
from tests.engine._lp_rows import assert_same_part, row_terms
from tests.engine._unit_db import b64, build, make_db, run

pytestmark = pytest.mark.solver

LL = ["Base", "lossless_2way"]
ROLLING = [["solve", "lossless_2way_solve", "solve_mode", b64("rolling_window", "str")],
           ["solve", "lossless_2way_solve", "rolling_solve_horizon", b64(1.0, "float")],
           ["solve", "lossless_2way_solve", "rolling_solve_jump", b64(1.0, "float")]]


#: lw in MWh and le in t: an efficiency of ll is a unit conversion.
UNITS = [["node", "lw", "unit_of_measure", b64("MWh", "str")], ["node", "le", "unit_of_measure", b64("t", "str")]]


def _solve(tmp_path_factory, alt: str, efficiency: float, cost: float | None, extra: list | None = None,
           entities: list | None = None):
    vals = [["connection", "ll", "efficiency", b64(efficiency, "float")]]
    if cost is not None:
        vals.append(["connection", "ll", "other_operational_cost", b64(cost, "float")])
    with capture_coded() as got:
        url, scen = make_db(tmp_path_factory, alt=alt, values=vals + (extra or []), base_chain=LL,
                            entities=entities)
        steps = run(tmp_path_factory, url, scen)
    return steps, got


def _no_warning(got) -> None:
    assert not [c for c in got.calls if c.code in ("W-0589", "W-0590", "W-0591")], got.calls


def _rows(step) -> dict:
    """The nodeBalance_eq rows of the step's LP."""
    return row_terms(build(step.flex_data), "nodeBalance_eq")


#: A ring lw → le → lx → lw of one-variable connections, for a system with a third node.
RING = "ring"
#: Per model its lines: case → (efficiency, cost, unit of lw, unit of le, ``ring`` for two more connections by a third node).
LINES = {
    "no_units": {"plain": (1.0, None, None, None, None), "ignored": (0.98, None, None, None, None),
                 "ring_98": (0.98, None, None, None, RING), "ring_100": (1.0, None, None, None, RING)},
    "units": {"no_cost": (1.0, None, None, None, None), "cost_5": (1.0, 5.0, None, None, None),
              "same": (1.0, None, "t", " t", None), "same_ignored": (0.98, None, "t", " t", None),
              "one": (1.0, None, None, "t", None), "one_ignored": (0.98, None, None, "t", None),
              "half": (0.5, None, "MWh", "t", None), "double": (2.0, None, "MWh", "t", None)},
}


def _line(case: str, efficiency: float, cost: float | None, unit_lw: str | None, unit_le: str | None,
          ring: str | None) -> tuple[list, list]:
    """The entities and values of a copy of the fixture's line and its two nodes."""
    lines = [("ll", "lw", "le")] + ([("l2", "le", "lx"), ("l3", "lx", "lw")] if ring else [])
    ents = [["node", n, None] for n in ("lw", "le", *(["lx"] if ring else []))]
    vals = [["node", n, "node_type", b64("balance")] for _cls, n, _none in ents]
    for c, a, b in lines:
        ents += [["connection", c, None], ["connection__node__node", [c, a, b], None]]
        vals += [["connection", c, "transfer_method", b64("no_losses_no_variable_cost")], ["connection", c, "existing", b64(200.0)],
                 ["connection", c, "efficiency", b64(efficiency)]]
    vals += [["node", n, "inflow", b64_map({"t0001": x, "t0002": -x}, "time")] for n, x in (("lw", 100.0), ("le", -100.0))]
    vals += [["node", n, "unit_of_measure", b64(unit)] for n, unit in (("lw", unit_lw), ("le", unit_le)) if unit]
    if cost is not None:
        vals.append(["connection", "ll", "other_operational_cost", b64(cost)])
    return named_apart(f"_{case}", ents, vals)


@pytest.fixture(scope="module")
def lines(tmp_path_factory):
    """``lines(model)``: the last step of a model of :data:`LINES`, solved once without a warning on its lines."""
    got = {}

    def get(model: str):
        if model not in got:
            parts = [_line(case, *given) for case, given in LINES[model].items()]
            steps, log = _solve(tmp_path_factory, f"k_{model}", 1.0, None, [v for p in parts for v in p[1]],
                                [e for p in parts for e in p[0]])
            _no_warning(log)
            got[model] = list(steps.values())[-1]
        return got[model]

    return get


def test_variable_cost_is_ignored(lines) -> None:
    """With other_operational_cost 5 the LP (rows and objective coefficients) of a line is
    that without a cost (before: 5 · Δt on the forward flow only, objective 2.19e9 with efficiency 0.5); no
    warning."""
    step = lines("units")
    assert_same_part(step, "_cost_5", "_no_cost")
    assert step.flex_data.p_pdt_varCost_process is None


@pytest.mark.parametrize(("case", "efficiency"), [("half", 0.5), ("double", 2.0)])
def test_efficiency_is_the_same_conversion_both_ways(lines, case: str, efficiency: float) -> None:
    """Nodes in different units: at lw (the source) the forward flow takes 200 / efficiency per unit and the reverse
    flow gives the same back; at le (the sink) both are ±200.  So the net transfer is one signed flow and sending
    the same amount both ways changes no node (before: the reverse flow gave 200 at lw, with efficiency 2 a free
    100 MW there).  No warning: the conversion is how the method reads the efficiency."""
    rows = _rows(lines("units"))
    ll, lw_, le_ = (f"{n}_{case}" for n in ("ll", "lw", "le"))
    for t in ("t0001", "t0002"):
        lw = rows[f"nodeBalance_eq[{lw_},p2020,{t}]"]
        le = rows[f"nodeBalance_eq[{le_},p2020,{t}]"]
        fwd, back = f"v_flow[{ll},{lw_},{le_},p2020,{t}]", f"v_flow_back[{ll},{lw_},{le_},p2020,{t}]"
        assert lw[fwd] == pytest.approx(-200.0 / efficiency) and lw[back] == pytest.approx(200.0 / efficiency)
        assert le[fwd] == pytest.approx(200.0) and le[back] == pytest.approx(-200.0)


def test_no_warning_in_a_rolling_solve(tmp_path_factory) -> None:
    """A rolling solve of two rolls with efficiency 0.5 and cost 5 on ll: no warning in any roll."""
    steps, got = _solve(tmp_path_factory, "k_roll", 0.5, 5.0, ROLLING)
    assert len(steps) >= 2, list(steps)
    _no_warning(got)


def test_dc_power_flow_line_cost_and_efficiency_are_ignored(tmp_path_factory) -> None:
    """A line of a dc_power_flow_with_angles group is a one-variable connection too: its other_operational_cost
    is dropped and its efficiency is not used (slope 1) even between nodes in different units, without a warning.
    The line has the reactance a DC power-flow line needs (0.1 p.u.)."""
    ents = [["group", "gdc", None], ["group__node", ["gdc", "west"], None], ["group__node", ["gdc", "north"], None]]
    vals = [["group", "gdc", "transfer_method", b64("dc_power_flow_with_angles", "str")],
            ["connection", "west_north", "reactance", b64(0.1, "float")],
            ["connection", "west_north", "other_operational_cost", b64(3.0, "float")],
            ["connection", "west_north", "efficiency", b64(0.9, "float")],
            ["node", "west", "unit_of_measure", b64("MWh", "str")],
            ["node", "north", "unit_of_measure", b64("MWh_th", "str")]]
    with capture_coded() as got:
        url, scen = make_db(tmp_path_factory, alt="k_dcpf", values=vals, entities=ents,
                            base_chain=["init", "west", "coal", "wind", "network"])
        steps = run(tmp_path_factory, url, scen)
    _no_warning(got)
    for step in steps.values():
        slope = step.flex_data.p_slope.frame.filter(pl.col("p").cast(pl.Utf8) == "west_north")
        assert slope.height > 0 and (slope.get_column("value") == 1.0).all()
        cost = step.flex_data.p_pdt_varCost_process
        assert cost is None or "west_north" not in {str(p) for p in cost.frame.get_column("p").to_list()}


@pytest.mark.parametrize(("model", "ignored", "without"), [
    ("no_units", "_ignored", "_plain"), ("units", "_same_ignored", "_same"), ("units", "_one_ignored", "_one")],
    ids=["no_units", "same_units", "one_unit"])
def test_efficiency_without_a_unit_conversion_is_ignored(lines, model: str, ignored: str, without: str) -> None:
    """Efficiency 0.98 between nodes without units, in the same unit, or with a unit on one node only: the LP is that of
    efficiency 1 (the reverse flow cannot gain what the forward flow loses); no
    warning."""
    assert_same_part(lines(model), ignored, without)


@pytest.mark.parametrize("case", ["ring_98", "ring_100"])
def test_a_ring_cannot_circulate_energy(lines, case: str) -> None:
    """A ring of one-variable connections, all with the efficiency 0.98 or 1: every flow column (forward and reverse) puts
    as much into the balance of one node as it takes from another, so no direction and no loop creates or
    destroys energy; the LP is that of efficiency 1."""
    by_column: dict[str, float] = {}
    for terms in _rows(lines("no_units")).values():
        for col, val in terms.items():
            if col.startswith(("v_flow[", "v_flow_back[")) and col.split("[")[1].split(",")[0].endswith(f"_{case}"):
                by_column[col] = by_column.get(col, 0.0) + val
    assert {col.split("[")[1].split(",")[0] for col in by_column} == {f"{c}_{case}" for c in ("ll", "l2", "l3")}
    assert all(v == pytest.approx(0.0, abs=1e-9) for v in by_column.values()), by_column


def test_results_match_the_objective(tmp_path_factory) -> None:
    """Efficiency 0.5 between lw (MWh) and le (t) and cost 5: the reported connection cost is 0, the flow results
    are the signed flow at le and twice it at lw, the balance results of lw add up to 0, and the varCost frame
    of the CSV dump has no row of ll (the cost is not used)."""
    import pandas as pd

    from flextool.engine import run_chain_from_db
    from flextool.process_outputs.write_outputs import write_outputs

    vals = UNITS + [["connection", "ll", "efficiency", b64(0.5, "float")],
                    ["connection", "ll", "other_operational_cost", b64(5.0, "float")]]
    url, scen = make_db(tmp_path_factory, alt="k_results", values=vals, base_chain=LL)
    work = tmp_path_factory.mktemp("k_results_w")
    steps = run_chain_from_db(url, scenario_name=scen, work_folder=work, csv_dump=True)
    last = next(reversed(list(steps.values())))
    provider = last.flex_data_provider
    write_outputs(scenario_name=scen, output_location=str(work), subdir=scen, write_methods=["csv"],
                  flex_data=last.flex_data, solution=last.solution, solve_name=last.solve_name,
                  flex_data_provider=provider, raw_output_dir=str(work / "output_raw"))
    out = work / "output_csv" / scen
    cost = pd.read_csv(out / "cost_connection_discounted__d.csv")
    assert cost.loc[cost["connection"] == "ll", "other operational"].tolist() == [0]
    flow = pd.read_csv(out / "connection__dt.csv").set_index("time")["ll"]
    assert flow.to_dict() == pytest.approx({"t0001": 50.0, "t0002": -50.0})
    node = pd.read_csv(out / "node__dt.csv", header=[0, 1], index_col=[0, 1, 2])
    lw = node["lw"].droplevel([0, 1])
    assert lw["To connections"].to_dict() == pytest.approx({t: -2.0 * f for t, f in flow.items()})
    assert lw.sum(axis=1).to_dict() == pytest.approx({"t0001": 0.0, "t0002": 0.0}, abs=1e-9)
    key = "solve_data/pdtProcess__source__sink__dt_varCost"
    assert provider.has(key)
    assert "ll" not in provider.get(key).get_column("process").cast(pl.Utf8).to_list()

