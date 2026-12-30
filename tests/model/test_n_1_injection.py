"""N-1 security of the DC power flow: outages that take power from the network, and the reserve that replaces it through the lines
(``engine/model/_n_1_injection.py``).

Hand values, per hour.  **The town**: a triangle A, B, C with equal reactances and lines ab 40, ac 60 and cb 50 MW.  At A a demand of 100 MW, U
(10 CUR/MWh, 100 MW, ``large_failure_ratio`` 1, no reserve) and L (60 CUR/MWh, no reserve); R1 at B (100 MW) and R2 at C (50 MW), 40
CUR/MWh, hold upward reserve.  Of an import i_B from B and i_C from C ab carries 2/3 i_B + 1/3 i_C and ac 1/3 i_B + 2/3 i_C.

* **unit**: after the outage of U A imports what U gave.  ab: 2/3 i_B + 1/3 i_C ≤ 40 with i_C ≤ 50 lets i_B = 35 through: 85 MW.  So U = 85, L = 15:
  850 + 900 = 1750.  One MW more to replace is one MW less of U: the reserve price is 60 − 10 = 50.  Output of R1 or R2 in place of L uses the
  same lines and costs more.  With *dc_power_flow_n_0*: U = 100, cost 1000.  ``reliability`` 0.8 of R2: i_C = 40, i_B = 40: U = 80, 2000.
* **both ends**: the link has the ratio at X too, in the same reserve group: at X nothing is lost, so the same.
* **outside**: 100 MW of reserve at a node W without a line to the town, in the same reserve group: it counts for the group, but it cannot come: 1750.
* **storage** (discharge only, free, enough energy) in the place of U: 85 MW of discharge, L 15: 900.
* **link**: U at a node X, joined to A by an ``is_DC`` connection that has the ratio: 1750.
* **one of several**: ab and ac 10 MW, cb 100: the import after an outage is at most 20 (10 from each side).  U is 4 × 25 MW with *equal_subunit_share*: U/4 ≤ 20:
  U = 80, 800 + 1200 = 2000.  When U can hold reserve (``max_share`` 1): (U + own)/4 ≤ 20 + own with own = 100 − U: U = 95, 950 + 300 = 1250.
* **exact_subunit**, 2 × 50 MW, the same lines: one unit has all of the output up to 50 MW: U ≤ 20: 200 + 4800 = 5000.  With *equal_subunit_share* U/2 ≤ 20:
  U = 40, 400 + 3600 = 4000.  With ab and ac 25 MW the import is 50 MW, a full unit: U = 100, 1000.
* **two categories**: ac 30 MW.  ``fast`` is held by R1 only, ``slow`` by R2 only; each must replace U by itself.  From B: 2/3 U ≤ 40, 60.  From C: 2/3 U ≤
  30, 45.  U = 45: 450 + 3300 = 3750.
* **a shortfall**: without L (demand 100, shed load 10 000 CUR/MWh) U = 100, and 15 MW cannot come after the outage.  Each MW more from B puts 2/3 MW too
  much on ab.  At a ``penalty_n_1_overload`` of 5000 that costs 3333, less than the 5000 of a shortfall: 10 MW of overload.  At 10 000 it costs 6667:
  a shortfall of 15 MW.
* **downward**: lines ab and ac 100, cb 20 MW.  K at A draws 90 MW and has the ratio; a demand of 60 at C; gB (20 CUR/MWh, no reserve), gC (50) with downward
  reserve.  gB + gC = 150.  The reserve of 90 needs gC ≥ 90.  After the outage gC gives 90 less: gB is all that is left at B and goes to
  C, 2/3 of it over cb: gB ≤ 30: gC = 120, 600 + 6000 = 6600.  With *dc_power_flow_n_0* gB = 60, gC = 90: 5700.
* **one name**: a storage that is called U too gives 30 MW to a demand of 30 at B; its loss is replaced at B.  Two outages: U = 85.
* **reserve at the other end of a link**, which has the ratio at A only.  *far, for another plant*: V gives 50 MW to a demand at X, and only the link
  can replace them there, so it holds 50 MW at X.  What it loses in the town is its flow only: 1750.  *far, for itself*: 2 × 50 MW, lines of 100 MW (with
  ratings after an outage of 1 and of 9 times that), R1 holds 10 MW, no R2.  The circuit that is left holds reserve at X, which replaces nothing at A: flow / 2 ≤ 10,
  U = 20, 200 + 4800 = 5000.
* **a small share of a large loss**: U and L serve 4000 MW at A, R1 at B holds 4000.  A-B has 10 000 MW/rad, a second line of 0.1 MW beside it 0.5: it takes 0.5 / 10000.5 of
  what is deployed: U = 0.1 · 20001 = 2000.1 MW.  The factor is 5e-5, less than ``small_number_threshold``.
* **charging**: a storage at A that charges 90 MW in place of K: the reserve requirement is the same, but the loss of a charging storage is no outage of the
  network: 5700.
"""
from __future__ import annotations

import polars as pl
import pytest

from flextool.engine import run_chain_from_db
from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.engine.model import _n_1_flows
from flextool.engine.model._n_1_flows import Steps, checked_pairs, flows_after_outages, uncovered_losses
from flextool.engine.output._n_1_report import largest_uncovered
from flextool.engine.output._reserve_report import reserve_requirement_report
from flextool.engine.preprocess._reduce_detail import apply_reduce_detail, summary_line
from flextool.lean_parquet import read_lean_parquet
from tests.db_utils import named_apart
from tests.engine._unit_db import FLEXTOOL_ROOT, RunCache, b64, build, cstr_over, make_db, unitsize, utf8, write_run_outputs
from tests.model._n_1_db import ROLLING, SOLVE, STEPS, by_index

pytestmark = pytest.mark.solver

_RUNS = RunCache()
UNIT, LINK, STORAGE = "reserve__upDown__unit__node", "reserve__upDown__connection__node", "reserve__upDown__storage"
GROUP = "reserve__upDown__group"
COST = {"U": 10.0, "L": 60.0, "R1": 40.0, "R2": 40.0, "gB": 20.0, "gC": 50.0}


def _value(v):
    return v if isinstance(v, list) else b64(v)


class Model:
    """The entities and values of a small DC power-flow model with a reserve group ``area``.  *lines* ``{name: (first and second node, {parameter:
    value})}`` in the place of the triangle ab, ac, cb."""

    def __init__(self, *, method: str = "dc_power_flow_n_1", ab=40.0, ac=60.0, cb=50.0, demand=None, ud: str = "up",
                 reserves: tuple[str, ...] = ("fast",), lines: "dict[str, tuple[str, dict]] | None" = None, **line) -> None:
        if lines is None:
            lines = {"ab": ("AB", {"existing": ab}), "ac": ("AC", {"existing": ac}), "cb": ("CB", {"existing": cb})}
        self.ud, self.reserves = ud, reserves
        self.entities: list = [["group", "net", None], ["group", "area", None]]
        self.values: list = [["group", "net", "transfer_method", b64(method)],
                             ["timeset", "2day", "timeset_duration", b64({"index_type": "str", "data": [["t0001", 2.0]]}, "map")]]
        for r in reserves:
            self.add("reserve", r)
            self.add(GROUP, [r, ud, "area"], reserve_method="large_failure_only", penalty_reserve=5000.0)
        for n in sorted({n for ends, _values in lines.values() for n in ends}):
            self.node(n, network=True)
        for n, mw in ({"A": 100.0} if demand is None else demand).items():
            self.values.append(["node", n, "inflow", _value(mw if isinstance(mw, list) else -mw)])
        for name, (ends, values) in lines.items():
            self.link(name, *ends, **{"reactance": 0.1, **line, **values})

    def add(self, cls: str, name, **values) -> "Model":
        self.entities.append([cls, name, None])
        self.values += [[cls, name, k, _value(v)] for k, v in values.items()]
        return self

    def node(self, n: str, *, network: bool = False, reserve: bool = True) -> "Model":
        self.add("node", n, node_type="balance", penalty_up=10000.0, penalty_down=10000.0)
        for g in (["net"] if network else []) + (["area"] if reserve else []):
            self.add("group__node", [g, n])
        return self

    def link(self, name: str, a: str, b: str, **values) -> "Model":
        self.add("connection", name, **values)
        return self.add("connection__node__node", [name, a, b])

    def unit(self, name: str, node: str, mw: float = 1000.0, *, side: str = "output", **values) -> "Model":
        self.add("unit", name, **{"existing": mw, "conversion_method": "none", **values})
        cost = {"other_operational_cost": COST[name]} if name in COST else {}
        return self.add(f"unit__{side}Node", [name, node], **cost)

    def reserve(self, name: str, node: "str | None", share: float, *, cls: str = UNIT, reserves=None, **values) -> "Model":
        for r in reserves or self.reserves:
            self.add(cls, [r, self.ud, name] + ([] if node is None else [node]), max_share=share, **values)
        return self

    def rows(self, *extra) -> tuple[list, list]:
        return self.entities, self.values + list(extra)


def _with_providers(model: Model, *, reliability: float = 1.0) -> Model:
    model.unit("R1", "B", 100.0).unit("R2", "C", 50.0)
    first, last = model.reserves[:1], model.reserves[-1:]
    return model.reserve("R1", "B", 1.0, reserves=first).reserve("R2", "C", 1.0, reserves=last, reliability=reliability)


def _town(*, plant: dict | None = None, share: float = 0.0, reliability: float = 1.0, last_resort: bool = True, **kwargs) -> Model:
    plant = plant or {}
    model = _with_providers(Model(**kwargs), reliability=reliability).unit("U", "A", **{"mw": 100.0, **plant})
    model.reserve("U", "A", share, large_failure_ratio=1.0)
    return model.unit("L", "A") if last_resort else model


def _solve(tmp_path_factory, alt: str, model: Model, *extra, only: bool = True):
    entities, values = model.rows(*extra)
    steps, _wf, _scen = _RUNS.get(tmp_path_factory, alt=alt, base_chain=["init"], entities=entities, values=values)
    return next(iter(steps.values())) if only else steps


def _mw(step, name: str, var: str = "v_flow") -> dict[str, float]:
    rows = utf8(step.solution.value(var)).filter(pl.col("p") == name).group_by("t").agg(pl.col("value").sum())
    return {t: v * unitsize(step, name) for t, v in rows.select("t", "value").iter_rows()}


def _assert_mw(step, *, steps=STEPS, **expected: float) -> None:
    for name, mw in expected.items():
        assert _mw(step, name) == {t: pytest.approx(mw, abs=1e-4) for t in steps}, name


def _overload(step) -> dict[tuple[str, str], float]:
    frames = [utf8(step.solution.value(f"vq_n_1_overload_{side}")) for side in ("forward", "back")]
    return {(p, t): v for p, t, v in pl.concat(frames).select("p", "t", "value").iter_rows() if v > 1e-6}


def _outages(step) -> list[tuple[str, str]]:
    """``(name, kind)`` of the outages that take power from the network."""
    d = step.flex_data
    return d.n_1_outage.join(d.n_1_injection.select("o"), on="o", how="semi").sort("o").select("o", "kind").rows() if d.n_1_injection is not None else []


# ─── the town ──────────────────────────────────────────────────────────────


def _replaced_by(kind: str, *, listed: bool) -> Model:
    """The town with a storage, or a unit behind a link, in the place of U."""
    model = _with_providers(Model()).unit("L", "A")
    if kind == "storage":
        model.add("storage", "S", storage_method="discharge_only", unit_size_energy=1000.0, unit_size_flow=100.0, efficiency=1.0,
                  number_of_existing_storages=1.0, storage_state_start=1.0, storage_start_end_method="fix_start")
        model.add("storage__node", ["S", "A"]).reserve("S", None, 0.0, cls=STORAGE, large_failure_ratio=1.0)
        return model.add("group__storage", ["net", "S"]) if listed else model
    model.node("X", reserve=False).unit("U", "X", 100.0).link("hv", "X", "A", existing=100.0, is_DC="yes")
    model.reserve("hv", "A", 0.0, cls=LINK, large_failure_ratio=1.0)
    return model.add("group__connection", ["net", "hv"]) if listed else model


def _both_ends(link: dict, lines: tuple[float, float, float]) -> Model:
    """U at X, a part of the same groups with a line of its own to Z, behind a link that has a ratio at both ends.  Its flow into A is the loss at A;
    at X nothing is lost (upward), although one requirement covers both.  The limits are those of U at A."""
    model = _with_providers(Model(**dict(zip(("ab", "ac", "cb"), lines)))).unit("L", "A").node("X", network=True).node("Z", network=True)
    model.link("xz", "X", "Z", existing=100.0, reactance=0.1).unit("U", "X", 100.0).link("hv", "X", "A", is_DC="yes", **link)
    for n in "AX":
        model.reserve("hv", n, 0.0, cls=LINK, large_failure_ratio=1.0)
    return model


def _one_name() -> Model:
    model = _town(demand={"A": 100.0, "B": 30.0})
    model.add("storage", "U", storage_method="discharge_only", unit_size_energy=1000.0, unit_size_flow=30.0, efficiency=1.0,
              number_of_existing_storages=1.0, storage_state_start=1.0, storage_start_end_method="fix_start")
    return model.add("storage__node", ["U", "B"]).reserve("U", None, 0.0, cls=STORAGE, large_failure_ratio=1.0)


def _far_for_another() -> Model:
    model = _replaced_by("link", listed=False).unit("V", "X", 50.0)
    model.values.append(["node", "X", "inflow", b64(-50.0)])
    model.add("group__node", ["area", "X"]).add("group", "beyond").add("group__node", ["beyond", "X"])
    model.add(GROUP, ["fast", "up", "beyond"], reserve_method="large_failure_only", penalty_reserve=5000.0)
    return model.reserve("V", "X", 0.0, large_failure_ratio=1.0).reserve("hv", "X", 1.0, cls=LINK)


def _far_for_itself(ratio: float) -> Model:
    model = Model(ab=100.0, ac=100.0, cb=100.0, post_outage_rating_ratio=ratio).unit("L", "A").unit("R1", "B", 10.0).reserve("R1", "B", 1.0)
    model.node("X").unit("U", "X", 300.0).link("hv", "X", "A", existing=2.0, virtual_unitsize=50.0, large_failure_method="equal_circuit_share", is_DC="yes")
    return model.reserve("hv", "A", 0.0, cls=LINK, large_failure_ratio=1.0).reserve("hv", "X", 1.0, cls=LINK)


CIRCUITS = {"existing": 4.0, "virtual_unitsize": 25.0, "large_failure_method": "equal_circuit_share"}
PLANT = {"mw": 4.0, "virtual_unitsize": 25.0, "large_failure_method": "equal_subunit_share"}
INTEGER = {"mw": 2.0, "virtual_unitsize": 50.0, "startup_method": "integer", "startup_cost": 0.0, "large_failure_method": "exact_subunit"}


def _downward(kind: str, **kwargs) -> Model:
    model = Model(ab=100.0, ac=100.0, cb=20.0, demand={"C": 60.0}, ud="down", **kwargs)
    model.unit("gB", "B", 200.0).unit("gC", "C", 200.0).reserve("gC", "C", 1.0)
    if kind == "unit":
        model.node("factory", reserve=False).unit("K", "A", 90.0, side="input", conversion_method="constant_efficiency", efficiency=1.0)
        model.add("unit__outputNode", ["K", "factory"]).reserve("K", "A", 0.0, large_failure_ratio=1.0)
        model.values.append(["node", "factory", "inflow", b64(-90.0)])
        return model.add("group__unit", ["net", "K"])
    model.add("storage", "S", storage_method="round_trip_combined_limit", unit_size_energy=1000.0, unit_size_flow=90.0, efficiency=1.0,
              number_of_existing_storages=1.0, storage_state_start=0.0, storage_state_end=0.18, storage_start_end_method="fix_start_end")
    model.add("storage__node", ["S", "A"]).reserve("S", None, 0.0, cls=STORAGE, large_failure_ratio=1.0)
    model.add(GROUP, ["fast", "up", "area"], reserve_method="large_failure_only", penalty_reserve=5000.0)
    model.add(STORAGE, ["fast", "up", "S"], max_share=0.0, large_failure_ratio=1.0)
    return model.add("group__storage", ["net", "S"])


def _plant(plant: dict, share: float, lines: float) -> Model:
    return _town(plant=plant, share=share, ab=lines, ac=lines, cb=100.0)


NARROW = (10.0, 10.0, 100.0)
OF_U = [("U (fast up)", "unit")]
#: ``{case: (model, the output of each process [MW], the outages that take power from the network)}``
CASES = {
    "unit": (_town(), {"U": 85.0, "L": 15.0}, OF_U),
    "n_0": (_town(method="dc_power_flow_n_0"), {"U": 100.0, "L": 0.0}, []),
    "reliability": (_town(reliability=0.8), {"U": 80.0, "L": 20.0}, OF_U),
    "rated_1_7": (_town(post_outage_rating_ratio=1.7), {"U": 100.0, "L": 0.0}, OF_U),
    "outside": (_town().node("W").unit("far", "W", 100.0).reserve("far", "W", 1.0), {"U": 85.0, "L": 15.0}, OF_U),
    "storage": (_replaced_by("storage", listed=False), {"L": 15.0}, [("S (fast up)", "storage")]),
    "storage_listed": (_replaced_by("storage", listed=True), {"L": 15.0}, [("S (fast up)", "storage")]),
    "link": (_replaced_by("link", listed=False), {"U": 85.0, "L": 15.0}, [("hv (fast up)", "link")]),
    "link_listed": (_replaced_by("link", listed=True), {"U": 85.0, "L": 15.0}, [("hv (fast up)", "link")]),
    "both_ends": (_both_ends({"existing": 100.0}, (40.0, 60.0, 50.0)), {"U": 85.0, "L": 15.0},
                  [("hv at A (fast up)", "link"), ("hv at X (fast up)", "link")]),
    "both_ends_circuits": (_both_ends(CIRCUITS, NARROW), {"U": 80.0, "L": 20.0},
                           [("hv at A (fast up)", "link_unit"), ("hv at X (fast up)", "link_unit")]),
    "one_name": (_one_name(), {"U": 85.0, "L": 15.0}, [("U (fast up)", "unit"), ("U (storage) (fast up)", "storage")]),
    "far_for_another": (_far_for_another(), {"U": 85.0, "L": 15.0}, [("hv (fast up)", "link")]),
    "far_for_itself": (_far_for_itself(1.0), {"U": 20.0, "L": 80.0}, [("hv (fast up)", "link_unit")]),
    "far_for_itself_wide": (_far_for_itself(9.0), {"U": 20.0, "L": 80.0}, [("hv (fast up)", "link_unit")]),
    "one_of_4": (_plant(PLANT, 0.0, 10.0), {"U": 80.0, "L": 20.0}, OF_U),
    "one_of_4_own": (_plant(PLANT, 1.0, 10.0), {"U": 95.0, "L": 5.0}, OF_U),
    "one_of_2": (_plant({**PLANT, "mw": 2.0, "virtual_unitsize": 50.0}, 0.0, 10.0), {"U": 40.0, "L": 60.0}, OF_U),
    "two_categories": (_town(ac=30.0, reserves=("fast", "slow")), {"U": 45.0, "L": 55.0}, [*OF_U, ("U (slow up)", "unit")]),
    "down": (_downward("unit"), {"gB": 30.0, "gC": 120.0}, [("K (fast down)", "unit")]),
    "down_n_0": (_downward("unit", method="dc_power_flow_n_0"), {"gB": 60.0, "gC": 90.0}, []),
    "charging": (_downward("charging"), {"gB": 60.0, "gC": 90.0}, [("S (fast up)", "storage")]),
}
INTEGER_CASES = {
    "part_load": (_plant(INTEGER, 0.0, 10.0), {"U": 20.0, "L": 80.0}, OF_U),
    "full": (_plant(INTEGER, 0.0, 25.0), {"U": 100.0, "L": 0.0}, OF_U),
}


@pytest.mark.parametrize("rounds", ["all_constraints", "violated_constraints"])
@pytest.mark.parametrize("cases", [CASES, INTEGER_CASES], ids=["linear", "integer"])
def test_the_reserve_must_come_through_the_lines(tmp_path_factory, cases, rounds) -> None:
    """The cases side by side in one model: every name of case c ends with _c."""
    entities, values = [], []
    for case, (model, *_expected) in cases.items():
        named = named_apart(f"_{case}", *model.rows())
        entities += named[0]
        values += [v for v in named[1] if v not in values]
    values += [["solve", SOLVE, "solver_mip_gap", b64(0.0)], ["solve", SOLVE, "n_1_solve_method", b64(rounds)]]
    steps, _wf, _scen = _RUNS.get(tmp_path_factory, alt=f"inj_{'_'.join(cases)[:20]}", base_chain=["init"], entities=entities, values=values)
    [step] = steps.values()
    found = _outages(step)
    for case, (_model, output, outages) in cases.items():
        assert {name: _mw(step, f"{name}_{case}") for name in output} == {
            name: {t: pytest.approx(mw, abs=1e-4) for t in STEPS} for name, mw in output.items()}, case
        assert [(o.replace(f"_{case} ", " ").replace(f"_{case})", ")"), kind) for o, kind in found
                if o.split(" ")[0].partition("_")[2] == case] == outages, case
    blocks = step.flex_data.n_1_injection_blocks
    assert (blocks is None) == (rounds == "all_constraints")
    # None where all can come.
    assert blocks is None or not {o for o in blocks["o"] if "rated_1_7" in o or "charging" in o}


def test_a_small_share_of_a_large_loss_counts(tmp_path_factory) -> None:
    model = Model(demand={"A": 4000.0}, lines={"ab": ("AB", {"existing": 5000.0, "reactance": 0.01}), "weak": ("AB", {"existing": 0.1, "reactance": 200.0})})
    model.unit("U", "A", 4000.0).unit("L", "A", 4000.0).unit("R1", "B", 4000.0)
    model.reserve("U", "A", 0.0, large_failure_ratio=1.0).reserve("R1", "B", 1.0)
    step = _solve(tmp_path_factory, "inj_small_share", model, ["group", "net", "penalty_n_1_overload", b64(1e7)])
    u = utf8(step.solution.value("v_flow")).filter((pl.col("p") == "U") & (pl.col("t") == "t0001"))["value"].item() * unitsize(step, "U")
    assert u == pytest.approx(2000.1, rel=1e-6)
    assert uncovered_losses(step.flex_data, step.solution, Steps(step.flex_data, None)) is None


@pytest.mark.parametrize("level", ["none", "integers"])
def test_a_link_with_integer_start_ups(tmp_path_factory, level) -> None:
    """The start-ups of a link change nothing of what fails, also with a ratio at both ends in one reserve group: U/2 ≤ 20."""
    model = _both_ends({**CIRCUITS, "existing": 2.0, "virtual_unitsize": 50.0, "startup_method": "integer"}, NARROW)
    _assert_mw(_solve(tmp_path_factory, f"inj_both_{level}", model, ["solve", SOLVE, "reduce_unit_detail_method", b64(level)]), U=40.0, L=60.0)


def test_a_link_fails_whole_by_default(tmp_path_factory) -> None:
    """Without a ``large_failure_method`` the reserve covers both circuits: U ≤ 20, and the outage is that of both."""
    model = _both_ends({"existing": 2.0, "virtual_unitsize": 50.0}, NARROW)
    step = _solve(tmp_path_factory, "inj_both_whole", model)
    _assert_mw(step, U=20.0, L=80.0)
    assert {kind for _o, kind in _outages(step)} == {"link_all_units"}


def test_a_full_subunit_must_come_through_the_lines_too(tmp_path_factory) -> None:
    """*full_subunit_always*, 2 × 50 MW: 20 MW can come of the 50 of a full subunit, whether the plant runs or not, so U = 100 and 30 MW are short.  The
    report counts the loss as the row does, also in the second hour, in which there is no demand and U stands still."""
    model = _town(plant={"mw": 2.0, "virtual_unitsize": 50.0, "large_failure_method": "full_subunit_always"}, ab=10.0, ac=10.0, cb=100.0,
                  demand={"A": by_index("time", {"t0001": -100.0, "t0002": 0.0})})
    step = _solve(tmp_path_factory, "inj_always", model, ["group", "net", "penalty_n_1_overload", b64(100000.0)])
    assert _mw(step, "U") == {"t0001": pytest.approx(100.0), "t0002": pytest.approx(0.0, abs=1e-6)}
    summary, _provider, violations = reserve_requirement_report(step.flex_data, step.solution)
    assert violations.height == 0, violations
    for column, mw in (("requirement", 50.0), ("counted", 20.0), ("shortfall", 30.0)):
        assert summary[column].to_list() == [pytest.approx(mw, abs=1e-4)] * 2, column
    assert uncovered_losses(step.flex_data, step.solution, Steps(step.flex_data, None))["uncovered"].to_list() == [pytest.approx(30.0, abs=1e-4)] * 2


def test_too_much_flow_costs_less_than_a_shortfall(tmp_path_factory) -> None:
    step = _solve(tmp_path_factory, "inj_over", _town(last_resort=False))
    _assert_mw(step, U=100.0)
    assert _overload(step) == {("ab", t): pytest.approx(10.0, abs=1e-5) for t in STEPS}


def test_a_shortfall_is_what_cannot_come(tmp_path_factory) -> None:
    """The report of the reserve counts what can come, and its check finds nothing."""
    step = _solve(tmp_path_factory, "inj_short", _town(last_resort=False), ["group", "net", "penalty_n_1_overload", b64(10000.0)])
    _assert_mw(step, U=100.0)
    assert _overload(step) == {}
    summary, _provider, violations = reserve_requirement_report(step.flex_data, step.solution)
    assert violations.height == 0, violations
    for column, mw in (("requirement", 100.0), ("counted", 85.0), ("shortfall", 15.0)):
        assert summary[column].to_list() == [pytest.approx(mw, abs=1e-4)] * 2, column


def _without_lines(why: str) -> Model:
    """The town without a line in service in the second step, or in both."""
    model = _town(**(dict(ab=0.0, ac=0.0, cb=0.0) if why == "no_capacity" else {}))
    if why == "out_in_a_step":
        model.values += [["connection", line, "availability", by_index("time", {"t0001": 1.0, "t0002": 0.0})] for line in ("ab", "ac", "cb")]
    if why == "no_line":
        lines = ("ab", "ac", "cb")
        model.entities = [e for e in model.entities if e[1] not in lines and e[1][0] not in lines]
        model.values = [v for v in model.values if v[1] not in lines]
    return model


@pytest.mark.parametrize("why, first", [("out_in_a_step", 85.0), ("no_capacity", 0.0), ("no_line", 0.0)])
def test_no_reserve_comes_without_a_line(tmp_path_factory, why, first) -> None:
    """Each node is a network of its own: nothing at A can replace U."""
    step = _solve(tmp_path_factory, f"inj_{why}", _without_lines(why))
    for name, mw in (("U", first), ("L", 100.0 - first)):
        assert _mw(step, name) == {"t0001": pytest.approx(mw, abs=1e-4), "t0002": pytest.approx(0.0 if name == "U" else 100.0, abs=1e-4)}, name


def test_a_link_between_parts_that_are_one_network_in_a_step(tmp_path_factory) -> None:
    """hv, an ``is_DC`` link B-A of 100 MW, holds up to 50 MW of reserve at A, all there is; far at B costs 70 CUR/MWh.  Step 1: ab joins A and B, so what hv brings to A is
    taken from the same network: it replaces nothing, U = 0 and L = 100, 6000.  Step 2: ab is out, B and C are another network, and the 50 MW replace U: U = 50, L = 50, 3500."""
    model = Model(lines={"ab": ("AB", {"existing": 100.0, "availability": by_index("time", {"t0001": 1.0, "t0002": 0.0})}), "bc": ("BC", {"existing": 100.0})})
    model.unit("U", "A", 100.0).reserve("U", "A", 0.0, large_failure_ratio=1.0).unit("L", "A").link("hv", "B", "A", existing=100.0, is_DC="yes")
    model.reserve("hv", "A", 0.5, cls=LINK).add("unit", "far", existing=100.0, conversion_method="none").add("unit__outputNode", ["far", "B"], other_operational_cost=70.0)
    step = _solve(tmp_path_factory, "inj_parts", model)
    assert (_mw(step, "U"), _mw(step, "L")) == ({"t0001": pytest.approx(0.0, abs=1e-4), "t0002": pytest.approx(50.0, abs=1e-4)},
                                                {"t0001": pytest.approx(100.0, abs=1e-4), "t0002": pytest.approx(50.0, abs=1e-4)})
    assert step.obj / 8760.0 * 2 == pytest.approx(9500.0, rel=1e-6)
    summary, _providers, violations = reserve_requirement_report(step.flex_data, step.solution)
    assert violations.height == 0 and summary["shortfall"].to_list() == pytest.approx([0.0, 0.0], abs=1e-6)
    assert largest_uncovered(step.flex_data, step.solution) is None


def test_a_name_that_two_outages_would_have_is_refused(tmp_path_factory) -> None:
    """hv has a ratio at both ends, so its outages are named with the node; so is a unit called "hv at A"."""
    model = _both_ends({"existing": 100.0}, (40.0, 60.0, 50.0)).unit("hv at A", "A", 10.0).reserve("hv at A", "A", 0.0, large_failure_ratio=1.0)
    with pytest.raises(FlexToolConfigError, match=r"Several outages .* the name 'hv at A \(fast up\)'"):
        _solve(tmp_path_factory, "inj_same_name", model)


def _two_failures(kind: str) -> Model:
    """*at_one_node*: E at A gives 30 MW of a demand of 130 beside U.  85 can come to A: enough for E, 15 too few for U.
    *the_smaller*: U gives 80 MW at A and E 60 at C; only R1 at B holds reserve, and cb has 30 MW.  From B to A a third of the power goes over cb (80 / 3),
    from B to C two thirds: 45 of the 60 MW of E can come.  A requirement of its own group makes R1 hold all of its 100 MW."""
    if kind == "at_one_node":
        return _town(last_resort=False, demand={"A": 130.0}).unit("E", "A", 30.0).reserve("E", "A", 0.0, large_failure_ratio=1.0)
    model = Model(ab=100.0, ac=100.0, cb=30.0, demand={"A": 80.0, "C": 60.0}).unit("R1", "B", 100.0).reserve("R1", "B", 1.0)
    model.add("group", "all").add("group__node", ["all", "B"]).add(GROUP, ["fast", "up", "all"], reserve_method="timeseries_only", reservation=100.0)
    model.unit("U", "A", 80.0).reserve("U", "A", 0.0, large_failure_ratio=1.0)
    return model.unit("E", "C", 60.0).reserve("E", "C", 0.0, large_failure_ratio=1.0)


@pytest.mark.parametrize("kind, short, other", [("at_one_node", ("U", 100.0), ("E", 30.0)), ("the_smaller", ("E", 60.0), ("U", 80.0))])
def test_a_shortfall_belongs_to_the_failure_that_is_not_covered(tmp_path_factory, monkeypatch, kind, short, other) -> None:
    """The shortfall of 15 MW lets the deployment after the other outage be 15 MW less than what it loses, at the same cost.  Whatever the
    solver chose, the reports replace the whole of it, and name the failure that has the shortfall."""
    step = _solve(tmp_path_factory, f"inj_two_{kind}", _two_failures(kind), ["group", "net", "penalty_n_1_overload", b64(20000.0)])
    of_solver = _n_1_flows.var_values

    def the_least(sol, d, name):
        frame = of_solver(sol, d, name)
        if name != "v_n_1_deployed":
            return frame
        of_other = pl.col("o") == f"{other[0]} (fast up)"
        return frame.with_columns(value=pl.when(of_other).then(pl.col("value") * (other[1] - 15.0) / pl.col("value").sum().over("o", "d", "t"))
                                  .otherwise(pl.col("value")))

    monkeypatch.setattr(_n_1_flows, "var_values", the_least)
    d, sol = step.flex_data, step.solution
    summary, _provider, violations = reserve_requirement_report(d, sol)
    summary = summary.filter(pl.col("node_group") == "area")
    assert summary["binding_process"].to_list() == [short[0]] * 2 and violations.height == 0
    for column, mw in (("requirement", short[1]), ("counted", short[1] - 15.0), ("shortfall", 15.0)):
        assert summary[column].to_list() == [pytest.approx(mw, abs=1e-4)] * 2, column
    missing = uncovered_losses(d, sol, Steps(d, None))
    assert missing.select("o", "t").rows() == [(f"{short[0]} (fast up)", t) for t in STEPS]
    assert missing["uncovered"].to_list() == [pytest.approx(15.0, abs=1e-4)] * 2
    flows = flows_after_outages(d, sol, Steps(d, None), checked_pairs(d).filter(pl.col("o") == f"{other[0]} (fast up)"))
    [(_outage, _at, after, _share)] = list(flows)
    at = {"A": ("ab", "ac"), "C": ("ac", "cb")}["A" if other[0] == "U" or kind == "at_one_node" else "C"]
    lines = flows.lines["p"].to_list()
    assert after[[lines.index(line) for line in at]].sum(axis=0) == pytest.approx([-other[1]] * 2, abs=1e-4)


def test_coarse_steps(tmp_path_factory) -> None:
    """The network balances over both hours together, 80 and 120 MW of demand are 100: U = 85, one flow for both hours."""
    model = _town(demand={"A": by_index("time", {"t0001": -80.0, "t0002": -120.0})})
    step = _solve(tmp_path_factory, "inj_coarse", model, ["group", "net", "new_stepduration", b64(2.0)])
    _assert_mw(step, steps=STEPS[:1], U=85.0, L=15.0)


def test_rolls(tmp_path_factory) -> None:
    """One step each; in the second a demand of 50 MW, which U can serve: 50 of 85."""
    model = _town(demand={"A": by_index("time", {"t0001": -100.0, "t0002": -50.0})})
    steps = _solve(tmp_path_factory, "inj_rolls", model, *ROLLING, only=False)
    got: dict[str, float] = {}
    for step in steps.values():
        got |= _mw(step, "U")
    assert len(steps) == 2 and got == {"t0001": pytest.approx(85.0, abs=1e-4), "t0002": pytest.approx(50.0, abs=1e-4)}


def test_a_solve_without_reserves_checks_the_lines_only(tmp_path_factory) -> None:
    whole = _solve(tmp_path_factory, "inj_res", _town()).flex_data
    _data, report = apply_reduce_detail(whole, system="reserves")
    assert "N-1 security does not check 1 outage (U (fast up)), whose power reserves would replace" in summary_line(report, whole, "s")
    step = _solve(tmp_path_factory, "inj_reduced", _town(), ["solve", SOLVE, "reduce_system_detail_method", b64("reserves")])
    _assert_mw(step, U=100.0)
    pb = build(step.flex_data)
    assert cstr_over(pb, "n_1_injection_rating_forward") is None and "v_n_1_replaced" not in pb._vars


def _benders(tmp_path_factory, alt: str, model: Model, **regions: str) -> list:
    """The solves of the *model* beside the two regions of a Benders solve, with its nodes in the *regions* given."""
    for region, nodes in regions.items():
        for n in nodes:
            model.add("group__node", [region, n])
    entities, values = model.rows()
    entities = [["upDown", "up", None], ["upDown", "down", None], *entities]
    url, scenario = make_db(tmp_path_factory, alt=alt, entities=entities, values=[v for v in values if v[0] != "timeset"],
                            base_chain=["lh2_three_region", "lh2_three_region_trade_invest"],
                            fixture_json=FLEXTOOL_ROOT / "tests" / "fixtures" / "lh2_three_region_trade_invest.json")
    return list(run_chain_from_db(url, scenario, work_folder=tmp_path_factory.mktemp(alt), keep_solutions=True).values())


def test_in_one_region_of_a_benders_solve(tmp_path_factory) -> None:
    [step] = _benders(tmp_path_factory, "inj_benders", _town(), region_A="ABC")
    output = _mw(step, "U")
    assert step.is_benders and len(output) == 48 and list(output.values()) == pytest.approx([85.0] * 48, abs=1e-3)


def test_a_failing_link_between_regions_is_refused(tmp_path_factory) -> None:
    with pytest.raises(FlexToolConfigError, match="is_DC connection.s. between regions in the outage list of a dc_power_flow_n_1 group: hv"):
        _benders(tmp_path_factory, "inj_benders_link", _replaced_by("link", listed=False), region_A="ABC", region_B="X")


# ─── input errors ──────────────────────────────────────────────────────────


def _two_nodes(*listed: str) -> Model:
    model = _town(plant={"conversion_method": "constant_efficiency"}).add("unit__outputNode", ["U", "B"]).add("unit__inputNode", ["U", "fuel"])
    model.add("node", "fuel", node_type="balance", penalty_up=1.0, penalty_down=1.0)
    for cls, name in listed:
        model.add(cls, ["net", name])
    return model


def test_a_unit_at_two_nodes_of_the_network_is_no_outage(tmp_path_factory) -> None:
    with pytest.raises(FlexToolConfigError, match="unit 'U' has flows at the nodes A, B.*is_DC connection.*group__unit"):
        _solve(tmp_path_factory, "inj_two_nodes", _two_nodes())
    _solve(tmp_path_factory, "inj_two_nodes_listed", _two_nodes(("group__connection", "ab")))     # runs without it


def _split_unit(method: str, *, fails: bool) -> Model:
    """U gives 0.6 of its power at A and 0.4 at B.  *fails*: it is an outage; else it holds reserve for the outage of L."""
    model = _with_providers(Model(method=method, demand={"A": 60.0, "B": 40.0})).unit("U", "A", 100.0).unit("L", "A").add("unit__outputNode", ["U", "B"])
    model.values += [["unit__outputNode", ["U", n], "fixed_flow_share", b64(share)] for n, share in (("A", 0.6), ("B", 0.4))]
    model.reserve("U" if fails else "L", "A", 0.0, large_failure_ratio=1.0)
    return model if fails else model.reserve("U", "B", 1.0)


@pytest.mark.parametrize("fails", [True, False])
def test_a_unit_with_fixed_shares_runs_without_n_1_security_only(tmp_path_factory, fails) -> None:
    what = "an outage" if fails else "holds reserve"
    with pytest.raises(FlexToolConfigError, match=f"fixed_flow_share at several nodes of one network: unit 'U' at A, B .{what}.*does not support"):
        _solve(tmp_path_factory, f"inj_split_{fails}", _split_unit("dc_power_flow_n_1", fails=fails))
    step = _solve(tmp_path_factory, f"inj_split_n_0_{fails}", _split_unit("dc_power_flow_n_0", fails=fails))
    size = unitsize(step, "U")
    rows = utf8(step.solution.value("v_flow")).filter(pl.col("p") == "U").sort("sink", "t")
    assert [v * size for v in rows["value"]] == pytest.approx([60.0, 60.0, 40.0, 40.0], abs=1e-4)


@pytest.mark.parametrize("cls, name, message", [
    ("group__unit", "L", "nothing replaces the power of L .*reserve__upDown__unit__node"),
    ("group__unit", "away", "away has no flow at a node of the group"),
    ("group__connection", "hv", "nothing replaces the power of hv .*reserve__upDown__connection__node"),
    ("group__connection", "pipe", "pipe is neither a line between two nodes of the group nor an is_DC connection of one of them"),
    ("group__storage", "tank", "nothing replaces the power of tank .*reserve__upDown__storage, upward.*node_is_the_storage"),
])
def test_a_listed_outage_needs_something_that_replaces_it(tmp_path_factory, cls, name, message) -> None:
    model = _town().node("X", reserve=False).unit("away", "X").link("hv", "X", "A", existing=10.0, is_DC="yes")
    model.node("Y", reserve=False).link("pipe", "Y", "X", existing=10.0)
    model.add("storage", "tank", storage_method="charge_only", unit_size_energy=10.0, unit_size_flow=1.0, number_of_existing_storages=1.0)
    model.add("storage__node", ["tank", "A"]).add(cls, ["net", name])
    with pytest.raises(FlexToolConfigError, match=message):
        _solve(tmp_path_factory, f"inj_refused_{name}", model)


# ─── results ───────────────────────────────────────────────────────────────


def _tables(tmp_path_factory, alt: str, model: Model, *extra) -> tuple[list, "object"]:
    """The solves and a reader of the result tables: ``{column: values}`` (None: no such table)."""
    entities, values = model.rows(*extra)
    steps, work, scenario = _RUNS.get(tmp_path_factory, alt=alt, base_chain=["init"], entities=entities, values=values, results=True)
    folder = write_run_outputs(steps, work, scenario, tmp_path_factory.mktemp(f"{alt}_out"))

    def cells(name: str) -> "dict | None":
        if not (folder / f"{name}.parquet").exists():
            return None
        table = read_lean_parquet(folder / f"{name}.parquet").without_first_level()
        return {column[0] if len(column) == 1 else column: table.values[f"c{i}"].to_list() for i, column in enumerate(table.columns.rows())}

    return list(steps.values()), cells


def _twice(value) -> list:
    return [value if isinstance(value, str) or value is None else pytest.approx(value, abs=1e-4)] * 2


def test_the_tables_name_what_fails_and_its_reserve(tmp_path_factory) -> None:
    """The town: 35 MW from B and 50 from C put 40 on ab (full), 45 of 60 on ac and 5 of 50 on cb.  No outage of a line does anything: no line has a
    flow before it.  The price of one MW more to replace: 50."""
    _steps, cells = _tables(tmp_path_factory, "inj_res", _town())
    loading, worst = cells("n_1_loading_dt_e"), cells("n_1_worst_outage_dt_e")
    for line, share, flow in (("ab", 1.0, -40.0), ("ac", 0.75, -45.0), ("cb", 0.1, 5.0)):
        assert loading[line, "loading"] == _twice(share) and loading[line, "flow_after"] == _twice(flow), line
        assert worst[line, "outage"] == _twice("U (fast up)") and worst[line, "overload_outage"] == _twice(None), line
    assert cells("n_1_worst_outage_d_e")["ab", "outage_kind"] == ["unit"]
    assert list(cells("reserve_prices_dt_ppg").values()) == [_twice(50.0)]


def test_an_overload_after_the_outage_of_a_unit(tmp_path_factory, coded_log) -> None:
    """50 MW from each side: 50 on ab, 10 too much."""
    _steps, cells = _tables(tmp_path_factory, "inj_res_over", _town(last_resort=False))
    assert cells("n_1_loading_dt_e")["ab", "overload"] == _twice(10.0)
    assert cells("n_1_worst_outage_dt_e")["ab", "overload_outage"] == _twice("U (fast up)")
    [line] = [x for x in coded_log().splitlines() if "is not N-1 secure" in x]
    assert "10 MW on ab after U (fast up)" in line and "reserve" not in line


def _asks_for_more(demand: float) -> Model:
    """The town without L, with a reservation of 500 MW that nobody can hold, beside the requirement for U."""
    model = _town(last_resort=False, demand={"A": demand})
    model.values = [v for v in model.values if v[2] != "reserve_method"]
    model.values += [[GROUP, ["fast", "up", "area"], name, b64(value)] for name, value in (
        ("reserve_method", "timeseries_and_large_failure"), ("reservation", 500.0))]
    return model


OVERLOAD_10000 = ["group", "net", "penalty_n_1_overload", b64(10000.0)]


def test_a_solve_with_a_loss_that_reserve_does_not_cover_is_not_secure(tmp_path_factory, coded_log) -> None:
    """No line is too full: 15 of the 100 MW of U cannot come."""
    _steps, cells = _tables(tmp_path_factory, "inj_res_short", _town(last_resort=False), OVERLOAD_10000)
    assert cells("n_1_loading_dt_e")["ab", "overload"] == _twice(0.0)
    [line] = [x for x in coded_log().splitlines() if "is not N-1 secure" in x]
    assert f"solve '{SOLVE}' is not N-1 secure: reserve does not cover 1 outage, 2 steps, worst 15 MW after U (fast up)" in line


@pytest.mark.parametrize("case, model, said", [
    ("fits", _town(), "N-1 secure after 2 solves (4 of 36 rows)"),
    ("over", _town(last_resort=False), "not N-1 secure after 2 solves (4 of 36 rows): up to 10 MW above the rating on ab after U (fast up)"),
    ("short", _town(last_resort=False), "not N-1 secure after 2 solves (4 of 36 rows): up to 15 MW not covered by reserve after U (fast up)"),
    ("another_requirement", _asks_for_more(50.0), "N-1 secure after 1 solve (0 of 36 rows)")])
def test_repeated_solves_say_whether_the_reserve_fits(tmp_path_factory, capsys, case, model, said) -> None:
    """No line has a flow before an outage, so no outage of a line does anything (24 rows of 36); that the reserve for U must come over ab (4 rows: 2 steps, 2
    directions) is in the second solve.
    *another requirement*: a shortfall of the reservation, but all of the 50 MW of U can come."""
    extra = [["solve", SOLVE, "n_1_solve_method", b64("violated_constraints")]] + ([OVERLOAD_10000] if case == "short" else [])
    url, scenario = make_db(tmp_path_factory, alt=f"inj_said_{case}", base_chain=["init"], **dict(zip(("entities", "values"), model.rows(*extra))))
    run_chain_from_db(url, scenario, work_folder=tmp_path_factory.mktemp("inj_said"))
    [line] = [line for line in capsys.readouterr().out.splitlines() if line.startswith("N-1 security of solve")]
    assert line == f"N-1 security of solve {SOLVE}: {said}"


def test_a_line_without_rows_shows_a_deployment_of_the_reserve(tmp_path_factory) -> None:
    """With ratings after an outage of 3 times the capacity no line can be too full: no row, and the reserve that replaces the 100 MW of U is
    shared in proportion to what the providers hold.  Whatever that is, ab and ac bring 100 MW together."""
    [step], cells = _tables(tmp_path_factory, "inj_res_wide", _town(post_outage_rating_ratio=3.0))
    pb = build(step.flex_data)
    assert cstr_over(pb, "n_1_injection_rating_forward") is None and "v_n_1_replaced" not in pb._vars
    loading = cells("n_1_loading_dt_e")
    assert [a + b for a, b in zip(loading["ab", "flow_after"], loading["ac", "flow_after"])] == _twice(-100.0)
    assert cells("n_1_worst_outage_dt_e")["ab", "outage"] == _twice("U (fast up)")


@pytest.mark.parametrize("units, ab, ac", [(1, -80.0 / 3.0, -70.0 / 3.0), (2, -80.0 / 9.0, -70.0 / 9.0)])
def test_the_reserve_of_what_fails_replaces_nothing(tmp_path_factory, units, ab, ac) -> None:
    """A demand of 50 MW, all from U; U holds 50 MW of reserve, R1 30 and R2 20, all for a reservation of 100.  One unit: 30 from B and 20
    from C come, 2/3 · 30 + 1/3 · 20 over ab.  Two: one loses 25 MW of output and 25 of reserve; of the 25 + 50 left each deploys a third, 10 from B
    and 20/3 from C."""
    model = _town(plant={"mw": 100.0} if units == 1 else {"mw": 2.0, "virtual_unitsize": 50.0, "large_failure_method": "equal_subunit_share"}, share=1.0, last_resort=False, demand={"A": 50.0},
                  ab=100.0, ac=100.0, cb=100.0, post_outage_rating_ratio=9.0)
    mw = {"R1": 30.0, "R2": 20.0}
    model.values = [v for v in model.values if v[2] != "reserve_method" and not (str(v[1]) in mw and v[2] == "existing")]
    model.values += [["unit", name, "existing", b64(x)] for name, x in mw.items()] + [
        [GROUP, ["fast", "up", "area"], "reserve_method", b64("timeseries_and_large_failure")], [GROUP, ["fast", "up", "area"], "reservation", b64(100.0)]]
    _steps, cells = _tables(tmp_path_factory, f"inj_res_own_{units}", model)
    loading = cells("n_1_loading_dt_e")
    assert (loading["ab", "flow_after"], loading["ac", "flow_after"]) == (_twice(ab), _twice(ac))


def test_a_charging_storage_is_no_outage(tmp_path_factory) -> None:
    """It is the only outage of the list, and it charges in both hours: nothing is checked."""
    _steps, cells = _tables(tmp_path_factory, "inj_res_charging", _downward("charging"))
    assert cells("n_1_loading_dt_e") is None


def test_the_flow_is_that_of_the_reserve_that_replaces_the_loss(tmp_path_factory) -> None:
    """A demand of 30 MW in the second hour: U gives 30, whatever the solver deploys beyond that is not shown."""
    model = _town(demand={"A": by_index("time", {"t0001": -100.0, "t0002": -30.0})})
    _steps, cells = _tables(tmp_path_factory, "inj_res_less", model)
    loading = cells("n_1_loading_dt_e")
    assert loading["ab", "flow_after"][1] + loading["ac", "flow_after"][1] == pytest.approx(-30.0, abs=1e-4)


def test_a_storage_with_the_name_of_a_unit_has_one_name_in_all_tables(tmp_path_factory) -> None:
    """The unit U and the storage U: the outages and the providers of the reserve are called the same, and so is a storage U whose unit U is no outage."""
    both = _one_name()
    both.values = [[*v[:3], b64(0.5), *v[4:]] if v[1][2:3] == ["U"] and v[2] == "max_share" else v for v in both.values]
    storage_only = _one_name()
    storage_only.add("group__storage", ["net", "U"])
    for alt, model, named in (("both", both, {"U (fast up)", "U (storage) (fast up)"}), ("storage", storage_only, {"U (storage) (fast up)"})):
        [step], cells = _tables(tmp_path_factory, f"inj_res_name_{alt}", model)
        assert set(step.flex_data.n_1_injection["o"].to_list()) == named, alt
        if alt == "both":
            assert {"U", "U (storage)"} <= {column[3] for column in cells("nodeGroup_reserve_provider_dt_eegee")}
