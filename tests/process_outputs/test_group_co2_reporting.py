"""Group CO2 is reported for every group with node members; the CO2 cost stays on the priced groups; the whole-model
CO2 per period (``CO2_d``) adds up to the horizon total (``CO2__``).

Hand-built model (on ``tests/fixtures/tests.json``, alternative ``init`` only; never a checked-in ``.sqlite``): one
period p2020 with ``years_represented`` 2, timeset ``2day`` cut to four 1-h steps t0001..t0004 (period share 4/8760,
so a ``_d`` table is the 4-h sum × 2190).  Node ``elec`` with demand 60 MW in every step; commodity nodes ``coal_n``
(coal 10 €/MWh, 0.34 t/MWh) and ``oil_n`` (oil 50 €/MWh, 0.27 t/MWh); unit ``cp`` coal_n -> elec, 40 MW, efficiency
0.4; unit ``op`` oil_n -> elec, 100 MW, efficiency 0.5.  Groups: ``priced`` (coal_n, ``co2_method`` price, 10 €/t),
``unpriced`` (coal_n and oil_n, no CO2 method) and ``elec_only`` (elec, no CO2 method).

Hand values: coal costs 10 / 0.4 + 10 × 0.34 / 0.4 = 33.5 €/MWh of electricity, oil 50 / 0.5 = 100, so ``cp`` runs at
its 40 MW and ``op`` gives the other 20 MW in every step.  Coal 40 / 0.4 = 100 MWh a step → 34 t; oil 20 / 0.5 = 40 MWh
a step → 10.8 t.  Over the four hours: coal 136 t, oil 43.2 t; CO2 cost 34 t × 10 €/t = 340 € a step (coal only:
``unpriced`` has no price and adds no cost).
- ``CO2_d_g`` (t/a): priced 136 × 2190, unpriced (136 + 43.2) × 2190; ``elec_only`` has no row (no fuel leaves elec).
- ``CO2_d`` (t/a): (136 + 43.2) × 2190 = 392 448.
- ``CO2__`` (Mt): 392 448 × 2 years / 10^6.
"""
from __future__ import annotations

import pytest

from tests.engine._unit_db import RunCache, b64, time_map, write_run_outputs

pytestmark = pytest.mark.solver

SOLVE = "y2020_2day_dispatch"
STEPS = ["t0001", "t0002", "t0003", "t0004"]
ANNUAL = 8760.0 / 4.0
COAL_T = 4 * (40.0 / 0.4) * 0.34      # 136 t
OIL_T = 4 * (20.0 / 0.5) * 0.27       # 43.2 t

_RUNS = RunCache()
_OUT: dict[str, object] = {}


@pytest.fixture(scope="module", autouse=True)
def _free_runs():
    yield
    _RUNS.clear()
    _OUT.clear()


@pytest.fixture(autouse=True)
def _strict_autoscale(monkeypatch) -> None:
    """A missing autoscale registry entry raises instead of falling back to an unscaled LP."""
    monkeypatch.setenv("FLEXTOOL_AUTOSCALE_STRICT", "1")


def _f(x: float) -> list:
    return b64(float(x), "float")


def _s(x: str) -> list:
    return b64(x, "str")


ENTITIES = [["node", "elec", None], ["node", "coal_n", None], ["node", "oil_n", None],
            ["commodity", "coal", None], ["commodity", "oil", None],
            ["commodity__node", ["coal", "coal_n"], None], ["commodity__node", ["oil", "oil_n"], None],
            ["unit", "cp", None], ["unit__inputNode", ["cp", "coal_n"], None],
            ["unit__outputNode", ["cp", "elec"], None],
            ["unit", "op", None], ["unit__inputNode", ["op", "oil_n"], None],
            ["unit__outputNode", ["op", "elec"], None],
            ["group", "priced", None], ["group__node", ["priced", "coal_n"], None],
            ["group", "unpriced", None], ["group__node", ["unpriced", "coal_n"], None],
            ["group__node", ["unpriced", "oil_n"], None],
            ["group", "elec_only", None], ["group__node", ["elec_only", "elec"], None]]

VALUES = [["timeset", "2day", "timeset_duration", b64({"index_type": "str", "data": [["t0001", 4.0]]}, "map")],
          ["solve", SOLVE, "years_represented",
           b64({"index_type": "str", "index_name": "period", "data": [["p2020", 2.0]]}, "map")],
          ["node", "elec", "node_type", _s("balance")],
          ["node", "elec", "inflow", time_map({}, -60.0)],
          ["node", "coal_n", "node_type", _s("commodity")], ["node", "oil_n", "node_type", _s("commodity")],
          ["commodity", "coal", "price", _f(10.0)], ["commodity", "coal", "co2_content", _f(0.34)],
          ["commodity", "oil", "price", _f(50.0)], ["commodity", "oil", "co2_content", _f(0.27)],
          ["unit", "cp", "existing", _f(40.0)], ["unit", "cp", "efficiency", _f(0.4)],
          ["unit", "op", "existing", _f(100.0)], ["unit", "op", "efficiency", _f(0.5)],
          ["group", "priced", "co2_method", _s("price")], ["group", "priced", "co2_price", _f(10.0)]]


def _table(tmp_path_factory, name: str):
    """The output table ``name`` (pandas, the scenario column level dropped), written once with the default output
    settings into a folder of its own."""
    from flextool.lean_parquet import read_lean_parquet

    steps, wf, scen = _RUNS.get(tmp_path_factory, alt="group_co2", values=VALUES, base_chain=["init"],
                                entities=ENTITIES)
    assert steps and all(st.solution is not None for st in steps.values())
    if "dir" not in _OUT:
        _OUT["dir"] = write_run_outputs(steps, wf, scen, tmp_path_factory.mktemp("group_co2_out"))
    df = read_lean_parquet(_OUT["dir"] / f"{name}.parquet")
    return df.droplevel(0, axis=1) if df.columns.nlevels > 1 else df


def test_every_group_with_emitting_nodes_has_its_co2(tmp_path_factory) -> None:
    """``CO2_d_g``: the priced group has the coal emissions, the unpriced group the coal and the oil emissions; a group
    whose nodes no fuel leaves has no row."""
    co2 = _table(tmp_path_factory, "CO2_d_g")
    assert sorted(co2.columns) == ["priced", "unpriced"]
    assert float(co2["priced"].iloc[0]) == pytest.approx(COAL_T * ANNUAL, rel=1e-9)
    assert float(co2["unpriced"].iloc[0]) == pytest.approx((COAL_T + OIL_T) * ANNUAL, rel=1e-9)


def test_only_the_priced_group_has_a_co2_cost(tmp_path_factory) -> None:
    """``costs_dt_p`` (currency per step): the CO2 cost is the priced group's 34 t × 10 €/t = 340 € a step, nothing
    from the unpriced group; per unit (``cost_unit_annualized_d_ec``, M CUR/a) only ``cp`` has a CO2 cost."""
    costs = _table(tmp_path_factory, "costs_dt_p")
    assert [float(costs["co2"].xs(t, level="time").iloc[0]) for t in STEPS] == pytest.approx([340.0] * 4, rel=1e-9)
    per_unit = _table(tmp_path_factory, "cost_unit_annualized_d_ec")
    co2 = per_unit["co2"].fillna(0.0).groupby(level="unit").sum()
    assert float(co2["cp"]) == pytest.approx(4 * 340.0 * ANNUAL / 1e6, rel=1e-9)
    assert float(co2["op"]) == 0.0


def test_whole_model_co2_per_period_adds_up_to_the_horizon_total(tmp_path_factory) -> None:
    """``CO2_d`` (t/a) is the coal and oil emissions × 2190; times the 2 years represented, in Mt, it is ``CO2__``."""
    per_period = _table(tmp_path_factory, "CO2_d")
    assert list(per_period.columns) == ["model_wide"]
    assert float(per_period["model_wide"].iloc[0]) == pytest.approx((COAL_T + OIL_T) * ANNUAL, rel=1e-9)
    horizon = _table(tmp_path_factory, "CO2__")
    assert float(horizon["model_wide"].iloc[0]) == pytest.approx((COAL_T + OIL_T) * ANNUAL * 2.0 / 1e6, rel=1e-9)
