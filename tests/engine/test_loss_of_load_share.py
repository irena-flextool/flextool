"""Loss of load is shared in proportion to demand where the placement costs nothing (lossOfLoadShare).

docs/reference/nodes.md "Balance penalties": equally priced loss of load that the network can move freely is
spread over the nodes in proportion to their demand in the step.  The model bounds every node's upward slack by
L[d,t] × its demand (``lossOfLoadShare``: vq_state_up·Δt ≤ L·D, D = −inflow > 0) and puts ε·P·ΣD·L in the
objective (ε = 1e-6, P = the smallest penalty_up of the step), so the LP minimises the largest relative shortage
L among the placements of equal real cost.  A node's shortage beyond L × its demand is "unshared"
(v_loss_of_load_unshared, MWh) at κ·ε·P per MWh (κ = 10), so the tie-break never weighs more than that.

Fixture (from JSON): ``tests.json`` ``lossless_2way`` (nodes lw, le, the lossless line ll lw → le, 200 MW, two 1-h
steps, no units, no costs) + an override alternative: demand lw 30 MW, le 10 MW in both steps (inflow −30 / −10
MWh), the cost-free unit ``gen`` (no input) feeding lw, default penalty_up 10 000 CUR/MWh.  The two hours stand
for the year (period_share 2/8760, no discounting), so every objective below is × 4 380 in the LP.

Hand values (MW, each of the two steps):

1. ``gen`` 32 MW, ll 200 MW: 8 MW short.  min L s.t. s_lw + s_le = 8, s_lw ≤ 30·L, s_le ≤ 10·L → L = 8/40 = 0.2,
   s_lw = 6, s_le = 2.  Objective 10 000 · 8 · 2 = 160 000 plus the tie-break ε·P·ΣD·L = 1e-6 · 10 000 · 40 · 0.2
   per step (0.08 · 2 = 0.16).  Before the rows existed any split of the 8 MW was optimal.
2. ll 2 MW: le receives at most 2 MW, so s_le = 8, s_lw = 0 (L = 0.8); objective 160 000 + 1e-6·10 000·40·0.8·2.
3. penalty_up le 5 000: le sheds first, s_le = 8, s_lw = 0; objective 5 000 · 8 · 2 = 80 000 + ε-term with
   P = 5 000.
4. ``gen`` 50 MW: no shortage, L = 0, objective 0.
5. Rows: one lossOfLoadShare row per node and step with demand; le with ``penalty_method`` off has no upward slack,
   which leaves lw alone with one: nothing to share, so no rows at all.
6. A small pocket: le demand 0.1 MW, ll 0 MW, ``gen`` 30 MW covers lw.  le is 0.1 MW short whatever happens.  Through
   L it would cost ε·P·ΣD/D_le = ε·P·30.1/0.1 = 301·ε·P per MWh, unshared κ·ε·P = 10·ε·P: it stays unshared, L = 0,
   objective 10 000·0.1·2 + 10·1e-6·10 000·0.1·2 = 2 000.02 (× the year factor).  The written objective (v_obj)
   leaves the tie-break out: 2 000 in case 6, 160 000 in case 1.
"""
from __future__ import annotations

import json
from pathlib import Path

import polars as pl
import pytest

from tests.engine._unit_db import BASE_FIXTURE_JSON, add_override_alternative, b64, utf8

pytestmark = pytest.mark.solver

LL = ["Base", "lossless_2way"]
TIMES = ("t0001", "t0002")
TOL = 1e-6
EPS = 1e-6
#: The two modelled hours stand for the year (period_share 2/8760, no discounting): every cost × 8760/2.
YEAR = 8760.0 / 2.0
DEMAND = {"lw": 30.0, "le": 10.0}
_WORK: dict[str, Path] = {}         # override alternative -> the run's work folder (its output_raw/)


def _values(gen: float, *, line: float = 200.0, extra: list | None = None, le: float = DEMAND["le"]) -> list:
    vals = [["node", "lw", "inflow", b64(-DEMAND["lw"], "float")],
            ["node", "le", "inflow", b64(-le, "float")],
            ["unit", "gen", "existing", b64(gen, "float")],
            ["connection", "ll", "existing", b64(line, "float")]]
    return vals + (extra or [])


ENTITIES = [["unit", "gen", None], ["unit__outputNode", ["gen", "lw"], None]]


def _run(tpf, alt: str, values: list):
    """``lossless_2way`` + override ``alt``, solved under FLEXTOOL_AUTOSCALE_STRICT=1; returns the single step."""
    from flextool.engine import run_chain_from_db
    from flextool.update_flextool.db_migration import migrate_database
    from tests.db_utils import json_to_db

    data = json.loads(Path(BASE_FIXTURE_JSON).read_text(encoding="utf-8"))
    scenario = add_override_alternative(data, alt, values, LL, ENTITIES)
    work = tpf.mktemp(f"{alt}_db")
    (work / f"{alt}.json").write_text(json.dumps(data), encoding="utf-8")
    url = json_to_db(work / f"{alt}.json", work / f"{alt}.sqlite")
    migrate_database(url)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("FLEXTOOL_AUTOSCALE_STRICT", "1")
        wf = tpf.mktemp(f"{alt}_w")
        steps = run_chain_from_db(url, scenario, work_folder=wf, keep_solutions=True)
    assert len(steps) == 1, list(steps)
    step = next(iter(steps.values()))
    assert step.solution is not None and step.solution.optimal
    _WORK[alt] = wf
    return step


def _slack_up(step) -> dict[tuple[str, str], float]:
    """{(node, t): MW} of vq_state_up (0 where the node has no column)."""
    out = {(n, t): 0.0 for n in DEMAND for t in TIMES}
    for n, _d, t, x in utf8(step.solution.value("vq_state_up")).select("n", "d", "t", "value").rows():
        out[(n, t)] = x
    return out


def _share(step) -> dict[str, float]:
    """{t: L} of v_loss_of_load_share."""
    return {t: x for _d, t, x in utf8(step.solution.value("v_loss_of_load_share")).select("d", "t", "value").rows()}


def _tiebreak(penalty: float, share: float) -> float:
    """ε·P·ΣD·L summed over the two 1-h steps, before the year factor."""
    return EPS * penalty * sum(DEMAND.values()) * share * len(TIMES)


@pytest.fixture(scope="module")
def cases(tmp_path_factory) -> dict:
    tpf = tmp_path_factory
    return {
        "spread": _run(tpf, "lols_spread", _values(32.0)),
        "congested": _run(tpf, "lols_congested", _values(32.0, line=2.0)),
        "cheaper_le": _run(tpf, "lols_cheaper_le",
                           _values(32.0, extra=[["node", "le", "penalty_up", b64(5000.0, "float")]])),
        "enough": _run(tpf, "lols_enough", _values(50.0)),
        "le_off": _run(tpf, "lols_le_off",
                       _values(50.0, extra=[["node", "le", "penalty_method", b64("off", "str")]])),
        "pocket": _run(tpf, "lols_pocket", _values(30.0, line=0.0, le=0.1)),
    }


def _written_objective(alt: str) -> float:
    """The objective of output_raw/v_obj__*.parquet of the run of ``alt``."""
    (path,) = (_WORK[alt] / "output_raw").glob("v_obj__*.parquet")
    return float(pl.read_parquet(path)["objective"][0])


def test_free_placement_is_spread_by_demand(cases) -> None:
    """Case 1: 8 MW short with no grid limit → 6 MW at lw (demand 30), 2 MW at le (demand 10), L = 0.2."""
    step = cases["spread"]
    slack = _slack_up(step)
    for t in TIMES:
        assert slack[("lw", t)] == pytest.approx(6.0, abs=TOL), t
        assert slack[("le", t)] == pytest.approx(2.0, abs=TOL), t
        assert _share(step)[t] == pytest.approx(0.2, abs=TOL), t
    assert step.solution.obj == pytest.approx(YEAR * (160_000.0 + _tiebreak(10_000.0, 0.2)), rel=1e-9)
    assert _written_objective("lols_spread") == pytest.approx(YEAR * 160_000.0, rel=1e-9)


def test_congested_line_keeps_the_shortage_where_it_must_be(cases) -> None:
    """Case 2: ll 2 MW → all 8 MW at le, none at lw; total and penalty cost as in case 1."""
    step = cases["congested"]
    slack = _slack_up(step)
    for t in TIMES:
        assert slack[("le", t)] == pytest.approx(8.0, abs=TOL), t
        assert slack[("lw", t)] == pytest.approx(0.0, abs=TOL), t
    assert step.solution.obj == pytest.approx(YEAR * (160_000.0 + _tiebreak(10_000.0, 0.8)), rel=1e-9)


def test_cheaper_penalty_sheds_first(cases) -> None:
    """Case 3: penalty_up le 5 000 < lw 10 000 → all 8 MW at le."""
    step = cases["cheaper_le"]
    slack = _slack_up(step)
    for t in TIMES:
        assert slack[("le", t)] == pytest.approx(8.0, abs=TOL), t
        assert slack[("lw", t)] == pytest.approx(0.0, abs=TOL), t
    assert step.solution.obj == pytest.approx(YEAR * (80_000.0 + _tiebreak(5_000.0, 0.8)), rel=1e-9)


def test_no_shortage_leaves_the_objective_unchanged(cases) -> None:
    """Case 4: gen 50 MW covers the 40 MW demand → no slack, L = 0, objective 0."""
    step = cases["enough"]
    assert all(v == pytest.approx(0.0, abs=TOL) for v in _slack_up(step).values())
    assert all(v == pytest.approx(0.0, abs=TOL) for v in _share(step).values())
    assert step.solution.obj == pytest.approx(0.0, abs=TOL)


def test_rows_only_for_nodes_with_an_upward_slack(cases) -> None:
    """Case 5: lossOfLoadShare rows for lw and le in each step; with le penalty_method off none (lw alone)."""
    def rows(step) -> set[tuple[str, str]]:
        names = [nm for nm in step.solution.row_names if nm.startswith("lossOfLoadShare[")]
        return {(inner[0], inner[-1]) for inner in (nm[nm.index("[") + 1:-1].split(",") for nm in names)}

    assert rows(cases["enough"]) == {(n, t) for n in DEMAND for t in TIMES}
    assert rows(cases["le_off"]) == set()


def test_small_pocket_stays_unshared(cases) -> None:
    """Case 6: le (demand 0.1 MW, no line) is 0.1 MW short; spreading it through L would cost 301·ε·P per MWh, so it
    stays unshared at κ·ε·P and L = 0; the written objective leaves the tie-break out."""
    step = cases["pocket"]
    slack = _slack_up(step)
    unshared = {t: x for n, _d, t, x in utf8(step.solution.value("v_loss_of_load_unshared"))
                .select("n", "d", "t", "value").rows() if n == "le"}
    for t in TIMES:
        assert slack[("le", t)] == pytest.approx(0.1, abs=TOL), t
        assert slack[("lw", t)] == pytest.approx(0.0, abs=TOL), t
        assert _share(step)[t] == pytest.approx(0.0, abs=TOL), t
        assert unshared[t] == pytest.approx(0.1, abs=TOL), t
    assert step.solution.obj == pytest.approx(YEAR * (2_000.0 + 10 * EPS * 10_000.0 * 0.1 * 2), rel=1e-9)
    assert _written_objective("lols_pocket") == pytest.approx(YEAR * 2_000.0, rel=1e-9)
