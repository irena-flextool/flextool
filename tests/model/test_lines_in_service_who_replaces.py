"""Who can provide reserve for a failure in an N-1 network with AC lines in whole units, how much fails when the solve can take circuits away, and plants and links without an investment limit.

Hand values, CUR per hour.  The costs of a solve that can retire a line are those beside the fixed costs of what exists: it saves them; the dispatch after it has the costs of its flows alone.

**Reserve of a line.**  k: A-B, 100 MW, ratio 1 at B; load 80 at B; gA 20 CUR/MWh, gB 50, 30 MW, which holds reserve; a shortfall costs 100.  q: D-B, 80 MW, X = 100, holds reserve at B itself.
r: A-D can be retired and saves 3000.  A line brings power, it makes none: without r nothing is at D.  1600 + 50 short: **6600**, 3600 beside what r saves.  With the reserve of q it would be 1600 + 100.
An ``is_DC`` link D-B holds reserve the same way; new lines can join D to A and to B, so it is not known where its power comes from: **6600**, not 1600.

**No line left.**  q alone joins A and B; load 100 at A, U 100 MW (10 CUR/MWh, ratio 1), L (60), the reserve is at B: not built, U = 0: **6000**.  At X = 10 it is built: U = 80, L = 20: **2010**.

**One circuit left.**  k: 2 x 50 MW with *equal_circuit_share*, each saves 100 when it is retired; gB of 100 MW holds 12.5 MW of reserve.  One circuit is left, and fails whole: f = 12.5, 250 + 3375 =
**3625**.  Counted as a half of k: f = 25, 3250 before the dispatch says otherwise.  A link of two poles of 50 MW that leaves the network and brings power for nothing, load 100, L at 60, 25 MW of reserve:
25 MW on it: **4500**.

**A line that may have no capacity joins nothing for certain.**  k as above, without N-1 security; q: D-B, 80 MW, X = 500; gD: 40 MW at D, 19 CUR/MWh; r: A-D is *linear*.  q and gD: 40 on k, 10 short:
760 + 800 + 500 + 1000 = **3060** where r is new and dear; 1000 less where it is there and saves 1000.  The dispatch after it: **2560**.  With q counted for the 10 MW both would be 1000 too low.

**availability above 1**: k of 2 x 50 MW at 1.5 has two circuits, not three: half of it fails, 10 MW of reserve allow f = 20: 400 + 3000 = **3400**.

**Without a limit.**  A-B of 50 MW, overloads cost nothing; load 200 at A; U at A, 100 MW, 10 CUR/MWh, more at 1 CUR/MW and hour without a limit; R1 at B holds 300 MW of reserve.  U = 200: **2100**, and 200 MW come
over A-B after its outage.  The loss can be 200 MW, the load.  q, X = 1000, is not built; its bound is 50 + 200, with half of the loss 150, and it would be: 3100.  *A link* B-A of 100 MW, more at 1 CUR/MW and hour, in
the place of U; gB at B, 400 MW, makes the power at 20 CUR/MWh and holds the reserve: 50 on A-B, 150 on the link: **4050**, and all 200 on A-B after its outage.  270 MW can leave A, the load, A-B and q of 20 MW; with half of it
the bound of q is 185 and q is built, which leaves A-B only 20 MW before the outage: 5060.

**An existing capacity that stands for no limit**, 1e6 MW or more: the same as with 100 MW.  Load 100 at A, U there (10 CUR/MWh, ratio 1), L (60); q (80 MW, X) leads to the reserve at B: 800 + 1200 + X,
without it 6000: X = 100: **2100**, 3000: **5000**; the dispatch after it **2000**.  W-0418 names it.  What a profile makes U give counts, also above the load.

**What must run gives more than can leave its node.**  A-B of 50 MW, q beside it: 50 MW, X = 500, the same reactance; load 100 at A, where dumping is for nothing; gB at B, 1000 MW, holds the reserve; a MW
above a rating costs 100.  U at A (5 CUR/MWh, ratio 1, 800 MW) gives 400 MW: its one unit is online for an inertia limit, at its minimum load of a half; or it gives as much heat as power, and the heat
load is 400 MW.  At most 200 MW can leave A, the load and the two lines, but all 400 fail, and come from B: 200 on each line, 2 x 150 above: 2000 + 500 + 30000 = **32500**; without q 350 above, 37000.
*A link* of 500 MW brings 400 MW, the inflow of a node that has no other way out, for nothing: **30500**."""
from __future__ import annotations

import polars as pl
import pytest

from flextool.engine.model import _n_1_injection, _reserve
from flextool.engine.model._n_1_flows import Steps
from flextool.engine.output._n_1_report import largest_overload, largest_uncovered, line_report, lost_report, uncovered_report
from flextool.engine.preprocess.flex_data import _node_power
from tests.engine._unit_db import b64, build
from tests.model._n_1_db import SOLVE
from tests.model.test_lines_in_service import _said
from tests.model.test_lines_in_service_reserve import METHODS, _behind as _reserve_behind, chain, checked, in_service, new, old, per_hour, secure, solved
from tests.model.test_n_1_injection import LINK, Model
from tests.model.test_n_1_split import _plant, _ratio
from tests.model.test_n_1_split_unit import _fails as _split_plant

pytestmark = pytest.mark.solver

N_0, N_1 = "dc_power_flow_n_0", "dc_power_flow_n_1"
THERE = {"existing": 100.0}
TWO_POLES = {"existing": 2.0, "virtual_unitsize": 50.0, "large_failure_method": "equal_circuit_share"}


def _model(lines: dict, *, method: str = N_1, b: tuple[float, float] = (30.0, 1.0)) -> Model:
    model = _ratio(Model(demand={"B": 80.0}, lines=lines, method=method), "B", line="k")
    _plant(model, "gA", 400.0, 20.0)
    _plant(model, "gB", b[0], 50.0, b[1])
    model.values = [[*v[:3], b64(100.0)] if v[2] == "penalty_reserve" else v for v in model.values]
    return model


def _uncovered(step) -> "float | None":
    found = largest_uncovered(step.flex_data, step.solution)
    return None if found is None else round(found[0], 3)


def _rounds(method: str) -> list:
    return ["solve", SOLVE, "n_1_solve_method", b64(method)]


# ─── who ───────────────────────────────────────────────────────────────────


def _behind_a_line_that_goes(retires: bool = True) -> Model:
    r = old(80.0, 3000.0) if retires else {"existing": 80.0}
    return _model({"k": ("AB", THERE), "q": ("DB", new(80.0, 100.0)), "r": ("AD", r), "d2": ("AC", THERE)}).reserve("q", "B", 1.0, cls=LINK)


@METHODS
def test_a_line_replaces_nothing_with_its_reserve(tmp_path_factory, rounds) -> None:
    step = solved(tmp_path_factory, _behind_a_line_that_goes(), _rounds(rounds))
    assert per_hour(step) == pytest.approx(3600.0, rel=1e-6) and in_service(step)["r"] == 0.0
    assert _uncovered(step) == 50.0
    checked(step)
    inv, disp = chain(tmp_path_factory, _behind_a_line_that_goes())
    assert (per_hour(inv), per_hour(disp)) == pytest.approx((3600.0, 6600.0), rel=1e-6)


def test_the_verdict_has_the_rule_of_the_rows_without_a_shortfall_too(tmp_path_factory, monkeypatch) -> None:
    """A solution of rows that count the reserve of q has no shortfall, and is not secure."""
    data = solved(tmp_path_factory, _behind_a_line_that_goes()).flex_data
    with monkeypatch.context() as patch:
        patch.setattr(_n_1_injection, "_replacing", lambda _d, everyone, reach: everyone.join(reach, on=["o", "n"]).select("o", "d", "c", "p", "n"))
        solution = build(data).solve(options={"mip_rel_gap": 0.0})
    assert solution.obj / 8760.0 == pytest.approx(-1300.0, rel=1e-6)
    assert solution.value("vq_reserve")["value"].abs().max() < 1e-9
    missing, outage = largest_uncovered(data, solution)      # 50 of the 80 MW, or more where gB holds less than it could
    assert missing > 50.0 - 1e-3 and outage == "k (fast up)"


@pytest.mark.parametrize("q2, cost, missing", [(new(80.0, 1e6), 6600.0, 50.0), (None, 1600.0, None)], ids=["joined_to_both", "of_its_own"])
def test_a_link_replaces_where_its_other_node_is_in_no_part_that_lines_can_join(tmp_path_factory, q2, cost, missing) -> None:
    lines = {"k": ("AB", THERE), "dc": ("DB", {"existing": 1.0, "virtual_unitsize": 80.0, "is_DC": "yes"})}
    lines |= {"q": ("DB", new(80.0, 100.0)), "q2": ("AD", q2)} if q2 else {"q": ("AC", new(80.0, 100.0))}
    step = solved(tmp_path_factory, _model(lines).reserve("dc", "B", 1.0, cls=LINK))
    assert per_hour(step) == pytest.approx(cost, rel=1e-6)
    assert _uncovered(step) == missing
    checked(step)


@METHODS
def test_no_line_is_left(tmp_path_factory, rounds) -> None:
    for x, cost, built in ((1e6, 6000.0, 0.0), (10.0, 2010.0, 1.0)):
        model = Model(demand={"A": 100.0}, lines={"q": ("AB", new(80.0, x))}).unit("U", "A", 100.0).reserve("U", "A", 0.0, large_failure_ratio=1.0)
        step = solved(tmp_path_factory, model.unit("L", "A").unit("R1", "B", 100.0).reserve("R1", "B", 1.0), _rounds(rounds))
        assert per_hour(step) == pytest.approx(cost, rel=1e-6) and in_service(step) == {"q": built}
        assert secure(step)
        checked(step)
        steps = Steps(step.flex_data, None)
        reports = [report(step.flex_data, step.solution, steps) for report in (line_report, uncovered_report, lost_report)]
        assert built or [report is None or report.height == 0 for report in reports] == [True] * 3


# ─── how much ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize("method", [N_1, N_0])
def test_the_last_circuit_fails_whole(tmp_path_factory, method) -> None:
    k = new(50.0, 100.0, existing=2.0, invest_method="retire_no_limit", large_failure_method="equal_circuit_share")
    inv, disp = chain(tmp_path_factory, _model({"k": ("AB", k), "ac": ("AC", {"existing": 10.0})}, method=method, b=(100.0, 0.125)))
    assert (per_hour(inv), per_hour(disp)) == pytest.approx((3525.0, 3625.0), rel=1e-6)
    for step in (inv, disp):
        checked(step)
        assert method == N_0 or _uncovered(step) is None


def test_the_last_pole_fails_whole(tmp_path_factory) -> None:
    model = Model(demand={"A": 100.0}, lines={"ab": ("AB", {"existing": 25.0}), "q": ("AC", new(80.0, 1.0))}).node("X", reserve=False)
    model.link("dc", "A", "X", **TWO_POLES, is_DC="yes", fixed_cost=100.0 * 8.76 / 50.0, capacity_integrality_method="integer", invest_method="retire_no_limit", discount_rate=0.0,
               lifetime_technical=40.0).unit("Z", "X").reserve("dc", "A", 0.0, cls=LINK, large_failure_ratio=1.0)
    inv, disp = chain(tmp_path_factory, model.unit("L", "A").unit("R1", "B", 100.0).reserve("R1", "B", 0.25))
    assert (per_hour(inv), per_hour(disp)) == pytest.approx((4400.0, 4500.0), rel=1e-6)
    assert secure(inv) and secure(disp)


def test_more_availability_is_no_more_circuits(tmp_path_factory) -> None:
    step = solved(tmp_path_factory, _model({"k": ("AB", {**TWO_POLES, "availability": 1.5}), "ac": ("AC", {"existing": 10.0})}, b=(100.0, 0.1)))
    assert per_hour(step) == pytest.approx(3400.0, rel=1e-6)
    assert _reserve._failure.failing_share(step.flex_data).frame["value"].unique().to_list() == [0.5]


# ─── what is certain ───────────────────────────────────────────────────────


@pytest.mark.parametrize("r, cost", [
    (new(80.0, 1000.0, existing=1.0, invest_method="retire_no_limit", capacity_integrality_method="linear"), 2060.0),
    (new(80.0, 1e6, capacity_integrality_method="linear"), 3060.0)], ids=["retirable", "new"])
def test_a_linear_line_that_may_go_joins_nothing_for_certain(tmp_path_factory, r, cost) -> None:
    model = _model({"k": ("AB", THERE), "q": ("DB", new(80.0, 500.0)), "r": ("AD", r)}, method=N_0)
    _plant(model, "gD", 40.0, 19.0)
    inv, disp = chain(tmp_path_factory, model)
    assert in_service(inv) == {"q": 1.0} and inv.flex_data.reserve_free_line is None
    assert (per_hour(inv), per_hour(disp)) == pytest.approx((cost, 2560.0), rel=1e-6)


def test_a_linear_line_that_keeps_a_part_is_certain(tmp_path_factory) -> None:
    r = new(80.0, 1000.0, existing=1.0, invest_method="retire_total", retire_max_total=70.0, capacity_integrality_method="linear")
    step = solved(tmp_path_factory, _model({"k": ("AB", THERE), "q": ("DB", new(80.0, 500.0)), "r": ("AD", r)}, method=N_0))
    assert step.flex_data.reserve_free_line["p"].unique().to_list() == ["q"]


# ─── without a limit ───────────────────────────────────────────────────────


def _unlimited(what: str, overload: float = 0.0) -> Model:
    more = {"existing": 1.0, "virtual_unitsize": 100.0, "invest_method": "invest_no_limit", "fixed_cost": 8.76, "invest_cost": 0.0, "discount_rate": 0.0, "lifetime_technical": 40.0}
    model = Model(demand={"A": 200.0}, lines={"ab": ("AB", {"existing": 50.0}), "q": ("AB", new(20.0, 1000.0))})
    model.values.append(["group", "net", "penalty_n_1_overload", b64(overload)])
    if what == "plant":
        _plant(model, "gB", 300.0, 20.0, 1.0)
        return model.unit("U", "A", **more).reserve("U", "A", 0.0, large_failure_ratio=1.0)
    _plant(model, "gB", 400.0, 20.0, 1.0)
    return model.link("dc", "B", "A", is_DC="yes", **more).reserve("dc", "A", 0.0, cls=LINK, large_failure_ratio=1.0)


@METHODS
@pytest.mark.parametrize("what, cost, lost", [("plant", 2100.0, 200.0), ("link", 4050.0, 270.0)])
def test_the_loss_is_what_can_leave_the_node(tmp_path_factory, monkeypatch, what, cost, lost, rounds) -> None:
    step = solved(tmp_path_factory, _unlimited(what), _rounds(rounds))
    assert per_hour(step) == pytest.approx(cost, rel=1e-6) and in_service(step) == {"q": 0.0}
    d, name = step.flex_data, "U" if what == "plant" else "dc"
    assert _node_power.most_brought(d, pl.DataFrame({"p": [name], "n": ["A"]}))["most"].to_list() == pytest.approx([lost])
    if what == "link" or rounds == "violated_constraints":
        return
    whole = _node_power.most_brought
    monkeypatch.setattr(_reserve, "most_brought", lambda *args: whole(*args).with_columns(pl.col("most") / 2.0))
    assert build(d).solve(options={"mip_rel_gap": 0.0}).obj / 8760.0 == pytest.approx(cost + 1000.0, rel=1e-6)


def test_the_loss_of_a_link_is_needed(tmp_path_factory, monkeypatch) -> None:
    whole = _node_power.most_brought
    monkeypatch.setattr(_node_power, "most_brought", lambda *args: whole(*args).with_columns(pl.col("most") / 2.0))
    # The bound is made with the data: another run than that of the test above, so another price of next to nothing.
    assert per_hour(solved(tmp_path_factory, _unlimited("link", 1e-9))) == pytest.approx(5060.0, rel=1e-6)


def test_the_warning_names_what_nothing_limits(tmp_path_factory, coded_log) -> None:
    """A plant that uses power at A has no limit either: it could use all of U."""
    more = {"virtual_unitsize": 100.0, "invest_method": "invest_no_limit", "fixed_cost": 8.76, "invest_cost": 0.0, "discount_rate": 0.0, "lifetime_technical": 40.0}
    solved(tmp_path_factory, _unlimited("plant"), ["solve", SOLVE, "n_1_solve_method", b64("automatic")])
    assert not _said(coded_log(), "W-0418")
    solved(tmp_path_factory, _unlimited("plant").unit("E", "A", 1.0, side="input", **more))
    [warned] = _said(coded_log(), "W-0418")
    assert "'U'" in warned and "'q'" not in warned


@METHODS
@pytest.mark.parametrize("size", [100.0, 1e6, 1e8])
def test_an_existing_capacity_without_a_real_limit(tmp_path_factory, coded_log, size, rounds) -> None:
    for x, cost in ((100.0, 2100.0), (3000.0, 5000.0)):
        step = solved(tmp_path_factory, _reserve_behind(new(80.0, x), plant={"mw": size}), _rounds(rounds))
        assert per_hour(step) == pytest.approx(cost, rel=1e-6) and in_service(step) == {"q": 1.0}
        assert secure(step)
        checked(step)
        assert _node_power.most_brought(step.flex_data, pl.DataFrame({"p": ["U"], "n": ["A"]}))["most"].to_list() == [100.0]
    said = _said(coded_log(), "W-0418")
    assert [("'U'" in line and "what can leave its node" in line) for line in said] == ([] if size == 100.0 else [True, True])


def _must_run(what: str) -> Model:
    model = Model(lines={"l": ("AB", {"existing": 50.0}), "q": ("AB", new(50.0, 500.0))})
    model.values = [[*v[:3], b64(0.0)] if v[:3] == ["node", "A", "penalty_down"] else v for v in model.values] + [["group", "net", "penalty_n_1_overload", b64(100.0)]]
    _plant(model, "gB", 1000.0, 30.0, 1.0)
    if what == "link":
        model.node("S", reserve=False).values.append(["node", "S", "inflow", b64(400.0)])
        return model.link("dc", "S", "A", existing=500.0, is_DC="yes").reserve("dc", "A", 0.0, cls=LINK, large_failure_ratio=1.0)
    if what == "inertia":
        model.add("unit", "U", existing=1.0, virtual_unitsize=800.0, conversion_method="none", startup_method="integer", startup_cost=0.0, min_load=0.5)
        model.add("unit__outputNode", ["U", "A"], other_operational_cost=5.0, inertia_constant=5.0)
        model.add("group", "spin", has_inertia="yes", inertia_limit=4000.0, penalty_inertia=2000.0).add("group__node", ["spin", "A"]).add("group__node", ["spin", "B"])
    else:
        model.node("heat", reserve=False).values.append(["node", "heat", "inflow", b64(-400.0)])
        model.add("unit", "U", existing=800.0, conversion_method="none").add("constraint", "chp", sense="equal", constant=0.0)
        for n, coeff, cost in (("A", 1.0, 5.0), ("heat", -1.0, 0.0)):
            model.add("unit__outputNode", ["U", n], other_operational_cost=cost, constraint_flow_coeff=b64({"index_type": "str", "index_name": "constraint", "data": [["chp", coeff]]}, "map"))
    return model.reserve("U", "A", 0.0, large_failure_ratio=1.0)


@METHODS
@pytest.mark.parametrize("what, cost", [("inertia", 32500.0), ("heat", 32500.0), ("link", 30500.0)])
def test_the_loss_of_what_must_run(tmp_path_factory, what, cost, rounds) -> None:
    step = solved(tmp_path_factory, _must_run(what), _rounds(rounds))
    assert per_hour(step) == pytest.approx(cost, rel=1e-6) and in_service(step) == {"q": 1.0}
    assert largest_overload(step.flex_data, step.solution)[0] == pytest.approx(150.0)
    assert _uncovered(step) is None


@METHODS
@pytest.mark.parametrize("x, built, cost", [(100.0, 1.0, 1100.0), (1000.0, 0.0, 1450.0)])
def test_a_split_plant_without_a_real_limit(tmp_path_factory, x, built, cost, rounds) -> None:
    """U at A 0.6 and B 0.4, with C-A of 50 MW: 1450.  A second line C-A of 50 MW beside it: two carry all that U gave, 1000 + X."""
    model = _split_plant("reduced", 50.0, more={"q": ("CA", new(50.0, x))}, plant={"mw": 1e8})
    step = solved(tmp_path_factory, model, _rounds(rounds))
    assert per_hour(step) == pytest.approx(cost, rel=1e-6) and in_service(step) == {"q": built}
    assert secure(step)
    most = _node_power.most_brought(step.flex_data, pl.DataFrame({"p": ["U", "U"], "n": ["A", "B"]}))
    assert most["most"].max() < 1e4


def test_the_solve_after_it_has_the_bound_too(tmp_path_factory) -> None:
    """q is there, nothing can be added: 800 + 1200."""
    inv, disp = chain(tmp_path_factory, _reserve_behind(new(80.0, 100.0), plant={"mw": 1e8}))
    assert (per_hour(inv), per_hour(disp)) == pytest.approx((2100.0, 2000.0), rel=1e-6) and not _node_power.can_add(disp.flex_data)
    for step in (inv, disp):
        assert secure(step)
        assert _node_power.bounds_apply(step.flex_data)


@pytest.mark.parametrize("size, method, profile, most", [
    (1e6, "fixed", 4e-4, 400.0), (1e6, "lower_limit", 4e-4, 400.0), (1e6, "lower_limit", 5e-5, 100.0), (1e6, "upper_limit", 4e-4, 100.0), (1000.0, "upper_limit", 0.4, 1000.0)])
def test_what_a_profile_makes_run_counts(tmp_path_factory, size, method, profile, most) -> None:
    """Of a capacity without a real limit; any other counts whole."""
    model = _reserve_behind(new(80.0, 100.0), plant={"mw": size}).add("profile", "run", profile=profile).add("unit__node__profile", ["U", "A", "run"], profile_method=method)
    step = solved(tmp_path_factory, model, _rounds("all_constraints"))
    assert _node_power.most_brought(step.flex_data, pl.DataFrame({"p": ["U"], "n": ["A"]}))["most"].to_list() == pytest.approx([most])


def test_the_warning_says_which_size_has_no_limit(tmp_path_factory, coded_log) -> None:
    """E at A could use all of U: nothing limits the loss of U."""
    model = _reserve_behind(new(80.0, 100.0), plant={"mw": 1e6}).unit("E", "A", 1e6, side="input", conversion_method="constant_efficiency", efficiency=1.0).node("heat", reserve=False)
    solved(tmp_path_factory, model.add("unit__outputNode", ["E", "heat"]))
    [warned] = _said(coded_log(), "W-0418")
    assert "'U'" in warned and "its existing capacity stands for no limit" in warned
