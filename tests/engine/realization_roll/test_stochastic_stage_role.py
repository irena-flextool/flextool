"""T-d3a: the stochastic stage of the market design that a rolling ``separate_dispatch`` solve becomes (data version
88) has the ``market`` non-anticipativity role: across its forecasts it ties only what it
fixes, the units online of the group ``fix_in_uc``.

Model: lp_snapshot's patch ``rsd_storage_reserve`` = ``rolling_separate_dispatch.json`` (the design ``1week_rolling``,
3 rolls of each stage, jump 24 h, horizon 48 h; forecasts ``upper`` / ``lower`` / ``mid`` made at each roll's first
step, so 2 forecast pairs of the reference forecast) with ``hydro_reservoir`` a storage in the stochastic group, an
upward reserve on ``demand_node`` offered by the hydro, coal and gas units, and ``gas_plant`` ``linear`` and out of
``fix_in_uc`` (``coal_plant`` stays in it).

Hand count of each stochastic-stage roll (the 24 jump steps are the tied steps: the fixing window is the jump):
* ``non_anticipativity_online_integer``: coal only, 1 unit x 2 pairs x 24 steps = 48 rows.
* no ``non_anticipativity_online_linear`` (gas is not in the group; the full role: 48), ``_reserve`` (3 providers x
  2 x 24 = 144), ``_storage_use`` (1 node x 2 x 24 = 48), ``_storage_state_first`` or ``_rp_block_start``.
The realization-stage rolls hold coal (``online_fix_eq_integer``, 24 per roll) and not gas.

Free start: beside it the storage ``pond`` in the stochastic group, which serves a town of its own with wind, has no
``storage_start_end_method`` and no ``storage_solve_horizon_method`` (absent = ``fix_nothing``, ``free``;
``hydro_reservoir``'s ``fix_start`` and ``use_reference_value`` each give every forecast the same start already).  Roll 0
has no carried state, so its three forecasts would each pick their own start level of the pond; with no
``non_anticipativity_storage_state_first`` row, ``storage_state_fan_start`` ties every other forecast to the first sorted
one (``period1_lower``): 2 rows, and the three start levels (v_state at t0001, the first step of a bind_forward_only node
has no state change) are equal.  Rolls 1-2 start from the carried level.
"""
from __future__ import annotations

import json
from pathlib import Path

import polars as pl
import pytest

from tests.db_utils import storage_rows
from tests.engine import _solve_copy_models as scm
from tests.engine._lp_rows import lp_snapshot

pytestmark = pytest.mark.solver

FIXTURE = Path(__file__).resolve().parents[2] / "fixtures" / "rolling_separate_dispatch.json"
SCENARIO = "rsd_storage_reserve_pond"
UNTIED = ("non_anticipativity_online_linear", "non_anticipativity_reserve", "non_anticipativity_storage_use",
          "non_anticipativity_storage_state_first", "non_anticipativity_rp_block_start")


def _data() -> dict:
    """The patched fixture with the ``pond`` system (module docstring) in the scenario :data:`SCENARIO`."""
    lps = lp_snapshot()
    data = lps._patch_rsd_storage_reserve(json.loads(FIXTURE.read_text(encoding="utf-8")))
    pond = storage_rows("pond", unit_size_energy=5000.0, number_of_existing_storages=1.0)
    entities = [["node", "pond"], ["node", "pond_town"], ["unit", "pond_plant"], ["unit", "pond_wind"],
                ["unit__inputNode", ["pond_plant", "pond"]], ["unit__outputNode", ["pond_plant", "pond_town"]],
                ["unit__outputNode", ["pond_wind", "pond_town"]], ["unit__node__profile", ["pond_wind", "pond_town", "wind"]],
                ["group__node", ["add_stochastics", "pond"]], ["group__unit", ["add_stochastics", "pond_wind"]]]
    values = [["node", "pond", "node_type", "balance"], ["node", "pond", "inflow", 40.0], ["node", "pond_town", "node_type", "balance"],
              ["node", "pond_town", "inflow", -300.0], ["node", "pond_town", "penalty_up", 5000.0], ["node", "pond_town", "penalty_down", 0.0],
              ["unit", "pond_plant", "existing", 300.0], ["unit", "pond_wind", "existing", 400.0],
              ["unit__node__profile", ["pond_wind", "pond_town", "wind"], "profile_method", "upper_limit"]]
    return lps._overlay(data, name=SCENARIO, base="rsd_storage_reserve", entities=entities + pond[0], values=values + pond[1])


def _run(data: dict, folder: Path):
    path = folder / "rsd.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    built, steps = scm.run_capturing(scm.build_db(path, folder), SCENARIO, folder)
    lps = lp_snapshot()
    uc = [lps.parse_mps(p) for s, p, _ in built if s.startswith("1week_rolling_uc")]
    real = [lps.parse_mps(p) for s, p, _ in built if s.startswith("1week_rolling_dispatch")]
    return uc, real, steps


def _families(lp) -> dict[str, int]:
    out: dict[str, int] = {}
    for row in lp.rows:
        fam = lp_snapshot().family_of(row)
        out[fam] = out.get(fam, 0) + 1
    return out


@pytest.fixture(scope="module")
def rolls(tmp_path_factory):
    return _run(_data(), tmp_path_factory.mktemp("rsd_stage_role"))


def test_stochastic_stage_ties_only_the_units_online_it_fixes(rolls):
    uc, real, steps = rolls
    assert len(uc) == 3 and len(real) == 3
    assert all(s.solution.optimal for s in steps.values())
    for k, lp in enumerate(uc):
        fams = _families(lp)
        assert fams.get("non_anticipativity_online_integer") == 48, k
        assert not {f: fams[f] for f in UNTIED if f in fams}, k
        online = [r for r in lp.rows if r.startswith("non_anticipativity_online_integer")]
        assert all("coal_plant" in r for r in online), k
    for k, lp in enumerate(real):
        pins = [r for r in lp.rows if r.startswith("online_fix_eq")]
        assert len(pins) == 24 and all(r.startswith("online_fix_eq_integer[coal_plant,") for r in pins), k


def test_free_start_levels_tied_by_fan_start(rolls):
    uc, _real, steps = rolls
    fams = [_families(lp) for lp in uc]
    assert fams[0].get("storage_state_fan_start") == 2
    assert all("storage_state_fan_start" not in f for f in fams[1:])
    assert all("pond," in r for r in uc[0].rows if r.startswith("storage_state_fan_start"))
    assert not any(f in fam for fam in fams for f in UNTIED)
    roll0 = steps["1week_rolling_uc_roll_0"]
    state = (roll0.solution.value("v_state")
             .with_columns(pl.col(c).cast(pl.Utf8) for c in ("n", "d", "t"))
             .filter((pl.col("n") == "pond") & (pl.col("t") == "t0001")))
    assert sorted(state["d"].to_list()) == ["period1_lower", "period1_mid", "period1_upper"]
    levels = state["value"].to_list()
    assert max(levels) - min(levels) == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("market, kept", [(False, {"uc", "lin", "res"}), (True, {"uc"})])
def test_coarse_processes_kept_fine_only_where_tied(market, kept):
    """``flex_data.coarse_tie_straddles``: a coarse step (b1 = t1-t2) that the tie covers only in part (the tied step
    is t1) keeps the processes tied there at the solve's step.  Full role: every online process and reserve provider;
    ``market`` role fixing ``online`` of the unit ``uc``: only ``uc`` (``lin`` is online but not fixed, ``res`` offers
    reserve; neither is tied)."""
    from types import SimpleNamespace

    from flextool.engine.preprocess.flex_data import coarse_tie_straddles

    def frame(**cols):
        return pl.DataFrame(cols)

    procs = ["uc", "lin", "res"]
    d = SimpleNamespace(
        na_market_ties=frame(kind=["online"], p=["uc"]) if market else None,
        process_source_sink=frame(p=procs, source=procs, sink=["elec"] * 3),
        dt=frame(d=["p_A", "p_A", "p_B", "p_B"], t=["t1", "t2", "t1", "t2"]),
        dt_non_anticipativity=frame(d=["p"], t=["t1"]),
        period_branch_full=frame(d=["p", "p", "p"], b=["p", "p_A", "p_B"]),
        period_in_use_set=frame(d=["p_A", "p_B"]),
        process_online=frame(p=["uc", "lin"]),
        process_reserve_upDown_node_active=frame(p=["res"]),
        group_node=None, groupStochastic=None, nodeBalance=None)
    steps = frame(p=[p for p in procs for _ in range(4)],
                  d=["p_A", "p_A", "p_B", "p_B"] * 3,
                  b_first=["t1"] * 12,
                  t=["t1", "t2"] * 6)
    assert coarse_tie_straddles(d, steps) == kept
