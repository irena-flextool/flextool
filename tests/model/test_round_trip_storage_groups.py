"""A built-in ``round_trip`` storage whose node is in a stochastic, coarse-step (``new_stepduration``) or decomposition
group, and its state options in rolling, nested and representative-period solves:
``specs/release_4.8.0/st3c/spec.md``.

The internal state node ``S|state`` follows its node X into the structural group roles only (stochastics, the coarse
step, the decomposition region) through the internal membership ``group__follow_node``; every other role reads
``group__node`` and sees only X.  Each setup is compared with its twin: a ``node_is_the_storage`` storage on node
``bat`` (in the same groups as X) and a connection ``bat_link`` X -> bat with efficiency eta and unit size F.  The two
stand side by side in one model, with the model without a storage where the hand values need it: every name of system
``c`` ends with ``_c``.  Their LPs are the same up to entity names, so their flows agree to 1e-7 absolute (HiGHS's
primal feasibility tolerance).  The Benders twins are two models and are compared after the final solve (investments pinned
to the incumbent), at the toy's ``benders_tolerance`` 1e-6 relative for the objective and 1e-5 for the flows: the
two runs may stop at different incumbents within the gap.

Storage S: ``efficiency`` 0.81 (eta 0.9), E 100 MWh, F 22.5 MW, one existing, start 0 (``fix_start``).
"""
from __future__ import annotations


import polars as pl
import pytest

from tests.db_utils import named_apart
from tests.engine._unit_db import RunCache, b64, last_stochastic, utf8
from tests.model.test_round_trip_storage import ETA, STEPS, _base, _flows, _obj, _round_trip, _tmap, _value
from flextool.update_flextool.db_handle import open_database_mapping

pytestmark = pytest.mark.solver

_RUNS = RunCache()
SIZES = dict(unit_size_energy=100.0, unit_size_flow=22.5, number_of_existing_storages=1.0)
NAMES = {"S|flow": "bat_link", "S|state": "bat"}


def _storage(node: str, **params):
    """``(entities, values)`` of the built-in storage S on *node*."""
    ents, vals = _round_trip(**{**SIZES, **params})
    ents = [["storage", "S", None], ["storage__node", ["S", node], None]]
    return ents, vals


def _twin(node: str, groups: list[str], *, inflow: list | None = None, **storage):
    """``(entities, values)`` of the twin of :func:`_storage`: storage node ``bat`` (in *groups*) and connection
    ``bat_link`` *node* -> bat."""
    from tests.db_utils import storage_rows

    ents, vals = storage_rows("bat", unit_size_energy=100.0, number_of_existing_storages=1.0, pack=b64,
                              described=True, storage_start_end_method="fix_start", storage_state_start=0.0,
                              **storage)
    entities = [["node", "bat", None], *ents, ["connection", "bat_link", None],
                ["connection__node__node", ["bat_link", node, "bat"], None],
                *(["group__node", [g, "bat"], None] for g in groups)]
    node_raw = {"node_type": "balance", "penalty_method": "off"}
    if inflow is not None:
        # A user's node has no down_only penalty_method: regular, whose up slack (10 000) is never used.
        node_raw.update(inflow=inflow, penalty_down=1.0, penalty_method="regular")
    values = [*(["node", "bat", k, v if isinstance(v, list) else b64(v)] for k, v in node_raw.items()), *vals,
              *(["connection", "bat_link", k, b64(v)] for k, v in
                {"efficiency": ETA, "virtual_unitsize": 22.5, "existing": 1.0, "transfer_method": "regular"}.items())]
    return entities, values


def _run(tmp_path_factory, alt: str, systems: dict[str, tuple], chain: list[str], values: list = ()) -> dict:
    """The steps of the *systems* ``{name: (entities, values), …}`` (each a sequence of such parts) side by side; the rows of
    timesets, solves and the model are shared, *values* added."""
    entities, shared, own = [], list(values), []
    for name, parts in systems.items():
        rows = [row for part in parts for row in part[1]]
        shared += [row for row in rows if row[0] in ("timeset", "solve", "model") and row not in shared]
        named = named_apart(f"_{name}", [row for part in parts for row in part[0]],
                            [row for row in rows if row[0] not in ("timeset", "solve", "model")])
        entities += named[0]
        own += named[1]
    steps, _wf, _scen = _RUNS.get(tmp_path_factory, alt=alt, values=shared + own, base_chain=chain, entities=entities)
    return steps


def _of(step, system: str) -> dict[tuple[str, str, str], list[float]]:
    """The flows of *system*, without its suffix and with S's internal entities named as the twin's."""
    def plain(name: str) -> str:
        name = name.replace(f"S_{system}|", "S|").removesuffix(f"_{system}")
        return NAMES.get(name, name)
    return {tuple(plain(x) for x in key): v for key, v in _flows(step).items()
            if any(x.endswith(f"_{system}") or x.startswith(f"S_{system}|") for x in key)}


def _assert_same_flows(steps_a: dict, a: str, steps_b: dict, b: str, *, abs_: float = 1e-7, total: bool = False) -> None:
    """System *a* (built-in) has the flows of *b* (twin) in every step; with *total* their sums."""
    assert list(steps_a) == list(steps_b)
    for name in steps_a:
        fa, fb = _of(steps_a[name], a), _of(steps_b[name], b)
        assert ("bat_link" in {x for key in fa for x in key}) and any(any(v) for v in fb.values()), name
        for key in fa.keys() | fb.keys():
            n = len(next(v for v in (fa.get(key), fb.get(key)) if v is not None))
            pair = [flows.get(key, [0.0] * n) for flows in (fa, fb)]
            if total:
                pair = [[sum(values)] for values in pair]
            assert pair[0] == pytest.approx(pair[1], abs=abs_), (name, key)


def _supply_cost(step, system: str, hours: float) -> float:
    """cheap at 10 and peak at 100 CUR/MWh over the *hours* of the solve (a coarse flow holds for its step)."""
    flows = _of(step, system)
    return sum(price * sum(flows[unit, unit, "elec"]) * hours / len(flows[unit, unit, "elec"])
               for unit, price in (("cheap", 10.0), ("peak", 100.0)))


# ── C1: a coarse step ────────────────────────────────────────────────────────────────────────────────────────────
#
# 4 h; elec inflow [0, 0, -80, -80]; cheap available only in t1; elec in g_co with new_stepduration 2 h, so the
# coarse steps are t1-2 and t3-4 and cheap's mean availability in the first is 0.5 (500 MW, not binding).  S|state
# follows elec into the coarse block, so S|flow (both ends coarse) is coarse: it charges 22.5 MW for 2 h (45 MWh
# stored, 50 drawn) and discharges 45 * 0.9 = 40.5 MWh (20.25 MW, below F) in t3-4; peak 160 - 40.5 = 119.5.
# Cost 50 * 10 + 119.5 * 100 = 12 450 (x k); without the storage 160 * 100 = 16 000 (x k).

C1_BASE = dict(steps=4, inflow=[0.0, 0.0, -80.0, -80.0], cheap_avail=[1.0, 0.0, 0.0, 0.0])
CO_GROUP = ([["group", "g_co", None], ["group__node", ["g_co", "elec"], None]],
            [["group", "g_co", "new_stepduration", b64(2.0, "float")]])


def _single(tmp_path_factory):
    """The one solve of 4 h with the systems of C1, G1 and G2."""
    c1, g2 = _base(**C1_BASE), _base(4, [0.0, -80.0], cheap_avail=[1.0, 0.0])
    (step,) = _run(tmp_path_factory, "st3c_single", {
        "c1_none": (c1, CO_GROUP), "c1": (c1, CO_GROUP, _storage("elec")), "c1_twin": (c1, CO_GROUP, _twin("elec", ["g_co"])),
        "g1": _g1_system(), "g2_none": (g2, NS_GROUP), "g2": (g2, NS_GROUP, _storage("elec", is_non_synchronous="yes")),
    }, ["init"]).values()
    return step


def test_c1_coarse_step_hand_values(tmp_path_factory) -> None:
    step = _single(tmp_path_factory)
    assert _supply_cost(step, "c1_none", 4.0) == pytest.approx(16000.0, rel=1e-9)
    assert _supply_cost(step, "c1", 4.0) == pytest.approx(12450.0, rel=1e-9)
    # The state (in units of E = 100 MWh) holds one level per coarse step: 45 MWh after t1-2, 0 after t3-4 (a fine
    # S|state would reach 22.5 after t1).
    assert _value(step, "v_state", n="S_c1|state") == pytest.approx([0.45, 0.45, 0.0, 0.0], abs=1e-9)
    flows = _of(step, "c1")
    assert flows[("bat_link", "elec", "bat")] == pytest.approx([22.5, 0.0], abs=1e-7)
    assert flows[("bat_link", "bat", "elec")] == pytest.approx([0.0, 20.25], abs=1e-7)


def test_c1_twin(tmp_path_factory) -> None:
    steps = {"": _single(tmp_path_factory)}
    _assert_same_flows(steps, "c1", steps, "c1_twin")


# ── G1: memberships ──────────────────────────────────────────────────────────────────────────────────────────────
#
# S on elec (is_non_synchronous); elec is in g_co (new_stepduration), g_st (include_stochastics), g_ns (a
# non-synchronous limit), g_cm (a capacity margin), g_res (an upward reserve that peak provides), g_inv and
# group__storage(g_inv, S).  Expected: S|state follows elec into every group of elec (group_follow_node) and the
# structural readers see it (the stochastic nodes, g_co's block); the other readers do not: S|state is in no
# group_node row, not in the reserve groups' nodes nor the capacity-margin nodes, and S|flow is not inside g_ns (it
# would be, with S|state in g_ns, and so drop out of the limit; G2 shows the effect); group_entity(g_inv) holds
# S|state once (group__storage, not the follow row).

G1_GROUPS = ["g_co", "g_st", "g_ns", "g_cm", "g_res", "g_inv"]


def _g1_system() -> tuple:
    base = _base(**C1_BASE, invest=True)
    part = _storage("elec", is_non_synchronous="yes")
    res_key = ["rs", "up", "g_res"]
    entities = (base[0] + part[0] + [["group", g, None] for g in G1_GROUPS]
                + [["group__node", [g, "elec"], None] for g in G1_GROUPS]
                + [["group__storage", ["g_inv", "S"], None], ["reserve", "rs", None], ["upDown", "up", None],
                   ["reserve__upDown__group", res_key, None],
                   ["reserve__upDown__unit__node", ["rs", "up", "peak", "elec"], None]])
    values = (base[1] + part[1]
              + [["group", "g_co", "new_stepduration", b64(2.0, "float")],
                 ["group", "g_st", "include_stochastics", b64("yes", "str")],
                 ["group", "g_ns", "has_non_synchronous", b64("yes", "str")],
                 ["group", "g_ns", "non_synchronous_limit", b64(1.0, "float")],
                 ["group", "g_ns", "penalty_non_synchronous", b64(10000.0, "float")],
                 ["group", "g_cm", "capacity_margin_method", b64("absolute", "str")],
                 ["group", "g_cm", "capacity_margin_absolute", b64(0.0, "float")],
                 ["group", "g_cm", "penalty_capacity_margin", b64(1000.0, "float")],
                 ["reserve__upDown__group", res_key, "reserve_method", b64("timeseries_only", "str")],
                 ["reserve__upDown__group", res_key, "reservation", b64(1.0, "float")],
                 ["reserve__upDown__group", res_key, "penalty_reserve", b64(1000.0, "float")],
                 ["reserve__upDown__unit__node", ["rs", "up", "peak", "elec"], "max_share", b64(1.0, "float")],
                 ["reserve__upDown__unit__node", ["rs", "up", "peak", "elec"], "reliability", b64(1.0, "float")]])
    return ((entities, values),)


def test_g1_memberships(tmp_path_factory) -> None:
    from flextool.engine.model import _group_slack, _reserve
    from flextool.engine.model._non_anticipativity import _stochastic_nodes
    from flextool.engine.preprocess.flex_data import structural_group_node

    fd = _single(tmp_path_factory).flex_data
    state = "S_g1|state"
    follow = set(utf8(fd.group_follow_node).select("g", "n").iter_rows())
    assert {g for g, n in follow if n == state} == {f"{g}_g1" for g in G1_GROUPS}
    # The structural readers.
    union = set(utf8(structural_group_node(fd)).select("g", "n").iter_rows())
    assert {("g_co_g1", state), ("g_st_g1", state), ("g_co_g1", "elec_g1")} <= union
    assert state in set(utf8(_stochastic_nodes(fd))["n"].to_list())
    assert fd.block_layout.node_block[state] == "g_co_g1"
    # The other readers.
    assert state not in set(utf8(fd.group_node)["n"].to_list())
    assert state not in set(utf8(_reserve._group_nodes(fd))["n"].to_list())
    assert set(utf8(_group_slack.capacity_margin_nodes(fd)).select("g", "n").iter_rows()) == {("g_cm_g1", "elec_g1")}
    inside = fd.process_group_inside_nonSync
    assert inside is None or "S_g1|flow" not in set(utf8(inside)["p"].to_list())
    ge = utf8(fd.group_entity).filter((pl.col("g") == "g_inv_g1") & (pl.col("e") == state))
    assert ge.height == 1


# ── G2: the non-synchronous limit counts the storage's discharge (S|state does not follow into g_ns) ─────────────
#
# R1 (2 steps; elec inflow [0, -80], cheap only in t1, peak 100) with S is_non_synchronous and elec in g_ns with
# non_synchronous_limit 0.2 (penalty 10 000).  In t2 the non-synchronous infeed, S's discharge d at elec, is at most
# 0.2 x the group's supply, the 80 of demand (S charges nothing in t2): d <= 16.  S stores 16 / 0.9 = 17.78 MWh,
# drawn 16 / 0.81 = 19.75 from cheap; peak 64.  Cost 19.75 * 10 + 64 * 100 = 6597.53 (x k); without the storage
# 80 * 100 = 8000 (x k).  Were S|state in g_ns, S|flow would be inside the group and the discharge unlimited:
# d = 20.25 and 6225 (x k).

NS_GROUP = ([["group", "g_ns", None], ["group__node", ["g_ns", "elec"], None]],
            [["group", "g_ns", "has_non_synchronous", b64("yes", "str")],
             ["group", "g_ns", "non_synchronous_limit", b64(0.2, "float")],
             ["group", "g_ns", "penalty_non_synchronous", b64(10000.0, "float")]])


def test_g2_the_non_synchronous_limit_counts_the_discharge(tmp_path_factory) -> None:
    step = _single(tmp_path_factory)
    assert _supply_cost(step, "g2_none", 4.0) == pytest.approx(8000.0, rel=1e-9)
    assert _supply_cost(step, "g2", 4.0) == pytest.approx(16.0 / 0.81 * 10.0 + 6400.0, rel=1e-9)
    assert _of(step, "g2")[("bat_link", "bat", "elec")] == pytest.approx([0.0, 16.0, 0.0, 0.0], abs=1e-7)


# ── S1: stochastic ───────────────────────────────────────────────────────────────────────────────────────────────
#
# y2020_2day_dispatch, 2 steps, with two forecasts from t1 (weights 0.5 / 0.5, no realized branch) and
# dispatch_realization_method within_solve: the solve realizes p2020, so the non-anticipativity window is the whole
# horizon and the storage use of every stochastic node (its net flow and state) is the same in both forecasts.  elec
# (in g_st, include_stochastics) needs 80 MWh in t2 in forecast "up" and 10 in "down"; cheap is available only in t1;
# the elec penalties are 10 000.  elec's net supply s in t2 is one value: s = 10 ("down" would spill above it, "up"
# takes 70 of slack).  S|state follows elec into g_st, so S's use is tied too, and the cheaper supply of the 10 is S:
# discharge 10, charge 10 / 0.9 = 11.11 in t1 (drawn 10 / 0.81 = 12.35 from cheap at 10).  Cost
# 123.46 + 0.5 * 70 * 10 000 = 350 123.46 (x k); without S, peak gives the 10: 1000 + 350 000 = 351 000 (x k).

BRANCHES = ("up", "down")


def _branch_map(per_branch: dict[str, list[float]]) -> list:
    """Stochastic-time map (branch -> analysis time t0001 -> time) over the first steps."""
    return b64({"index_type": "str", "index_name": "branch", "data": [
        [br, {"type": "map", "index_type": "str", "index_name": "analysis_time", "data": [
            ["t0001", {"type": "map", "index_type": "str", "index_name": "time",
                       "data": [[STEPS[i], v] for i, v in enumerate(series)]}]]}] for br, series in per_branch.items()]},
        "map")


ST_GROUP = ([["group", "g_st", None], ["group__node", ["g_st", "elec"], None]],
            [["group", "g_st", "include_stochastics", b64("yes", "str")],
             ["solve", "y2020_2day_dispatch", "dispatch_realization_method", b64("within_solve", "str")],
             ["solve", "y2020_2day_dispatch", "stochastic_branches", b64({"index_type": "str", "index_name": "period",
              "data": [["p2020", {"type": "map", "index_type": "str", "index_name": "branch", "data": [
                  [br, {"type": "map", "index_type": "str", "index_name": "analysis_time", "data": [
                      ["t0001", {"type": "map", "index_type": "str", "index_name": "realized",
                                 "data": [["no", 0.5]]}]]}] for br in BRANCHES]}]]}, "map")]])


def _s1(tmp_path_factory) -> dict:
    """The systems without a storage, with S and with its twin, and the last two with a stochastic storage inflow."""
    base = _base(2, [0.0, 0.0], cheap_avail=[1.0, 0.0])
    base = (base[0], [v for v in base[1] if v[:3] != ["node", "elec", "inflow"]]
            + [["node", "elec", "inflow", _branch_map({"up": [0.0, -80.0], "down": [0.0, -10.0]})]])
    inflow = _branch_map({"up": [2.0, 2.0], "down": [4.0, 4.0]})
    return _run(tmp_path_factory, "st3c_s1", {
        name: (base, ST_GROUP, part) for name, part in (
            ("none", ([], [])), ("s", _storage("elec")), ("twin", _twin("elec", ["g_st"])),
            ("s_inflow", _storage("elec", inflow=inflow, penalty_down=1.0)),
            ("twin_inflow", _twin("elec", ["g_st"], inflow=inflow)))}, ["init"])


def test_s1_storage_use_is_tied_across_forecasts(tmp_path_factory) -> None:
    from flextool.engine.model._non_anticipativity import _stochastic_nodes

    step = last_stochastic(_s1(tmp_path_factory))
    # Per forecast t1, t2: the 10 MW of "down", from peak or from the storage; both leave 70 of slack in "up".
    assert _of(step, "none")[("peak", "peak", "elec")] == pytest.approx([0.0, 10.0] * 2, abs=1e-7)
    flows = _of(step, "s")
    assert flows[("bat_link", "bat", "elec")] == pytest.approx([0.0, 10.0] * 2, abs=1e-7)
    assert flows[("cheap", "cheap", "elec")] == pytest.approx([10.0 / 0.81, 0.0] * 2, abs=1e-7)
    assert flows[("peak", "peak", "elec")] == pytest.approx([0.0] * 4, abs=1e-7)
    frame = utf8(step.solution.value("v_state")).filter(pl.col("n") == "S_s|state")
    assert len(set(frame["d"].to_list())) == 2
    assert "S_s|state" in set(utf8(_stochastic_nodes(step.flex_data))["n"].to_list())
    by_t = frame.group_by("t").agg(spread=pl.col("value").max() - pl.col("value").min())
    assert by_t["spread"].max() == pytest.approx(0.0, abs=1e-9)


def test_s1_ungrouped_stochastic_storage_inflow_names_the_storage(tmp_path_factory) -> None:
    """S1's forecasts-only fan with a stochastic storage inflow but elec in no include_stochastics group: the
    error names storage S (never its internal node) and says to put the storage's node in such a group."""
    from flextool.engine import run_chain_from_db
    from flextool.engine.input._solve_state import FlexToolConfigError
    from tests.engine._unit_db import make_db

    base = _base(2, [0.0, -10.0], cheap_avail=[1.0, 0.0])
    part = _storage("elec", inflow=_branch_map({"up": [2.0, 2.0], "down": [4.0, 4.0]}), penalty_down=1.0)
    group_values = [v for v in ST_GROUP[1] if v[1] != "g_st"]
    url, scen = make_db(tmp_path_factory, alt="st3c_s1_ungrouped", values=base[1] + group_values + part[1],
                        base_chain=["init"], entities=base[0] + part[0])
    with pytest.raises(FlexToolConfigError) as err:
        run_chain_from_db(url, scen, work_folder=tmp_path_factory.mktemp("st3c_s1_ungrouped_w"))
    text = str(err.value)
    assert "storage 'S'" in text and "Add the node of storage 'S' to a group that has include_stochastics" in text
    assert "S|state" not in text


@pytest.mark.parametrize("inflow", ["", "_inflow"], ids=["no_inflow", "inflow"])
def test_s1_twin(tmp_path_factory, inflow) -> None:
    steps = _s1(tmp_path_factory)
    _assert_same_flows(steps, f"s{inflow}", steps, f"twin{inflow}")


# ── B1 / B2: Benders regions ─────────────────────────────────────────────────────────────────────────────────────
#
# The two-region toy (tests/engine/_benders_two_region.py) with S on rB.  B1: rB in region_B, so S|state is one of
# region_B's nodes and S|flow (both ends there) one of its processes.  B2: rB master-hosted, so S|state is
# master-hosted with it.  B3: S on the master-hosted rB, tied (only invest_cost_flow), worth investing in; see
# test_b3_tied_storage_on_a_master_hosted_node.


_BENDERS: dict = {}


@pytest.fixture(scope="module", autouse=True)
def _free_benders():
    yield
    _BENDERS.clear()


def _benders(tmp_path_factory, which: str, *, master_hosted: bool) -> dict:
    """The run of :func:`_solve_benders`, once per module."""
    if (which, master_hosted) not in _BENDERS:
        _BENDERS[which, master_hosted] = _solve_benders(tmp_path_factory, which, master_hosted=master_hosted)
    return _BENDERS[which, master_hosted]


def _solve_benders(tmp_path_factory, which: str, *, master_hosted: bool, invest: bool = False) -> dict:
    from tests.engine import _benders_two_region as two_region
    from tests.engine._unit_db import run

    extra_ents, extra_vals = [], []
    # lifetime_method reinvest_automatic: the default before data version 86, which these cases were written for.
    if which == "built_in" and invest:
        ents, vals = _storage("rB", unit_size_energy=4000.0, unit_size_flow=400.0, number_of_existing_storages=0.0,
                              invest_cost_flow=1.0, invest_method="invest_no_limit", lifetime_technical=20.0,
                              lifetime_method="reinvest_automatic")
        extra_ents = [["unit", "genD", None], ["unit__outputNode", ["genD", "rB"], None]]
        extra_vals = [["unit", "genD", "existing", b64(1000.0, "float")],
                      ["unit", "genD", "availability", _tmap([1.0] * 12 + [0.0] * 36)]]
    elif which == "built_in":
        ents, vals = _storage("rB")
    else:
        ents, vals = _twin("rB", [] if master_hosted else ["region_B"])
    tag = f"st3c_b_{which}_{'mh' if master_hosted else 'reg'}{'_inv' if invest else ''}"
    url, scen = two_region.build(tmp_path_factory, transfer_method="regular", master_hosted_rB=master_hosted,
                                 alt=tag, extra_entities=ents + extra_ents, extra_values=vals + extra_vals)
    return run(tmp_path_factory, url, scen)


def _storage_rows(data) -> dict[str, set]:
    """The rows of the storage view's frames in one build's data that name S's parts."""
    out = {}
    for name, cols in (("group_follow_node", ("g", "n")), ("storage_tie", ("p", "n")),
                       ("storage_combined_limit", ("storage", "p")), ("connection_cost_sink", ("p", "n"))):
        frame = getattr(data, name, None)
        out[name] = set() if frame is None else {tuple(r) for r in utf8(frame).select(*cols).iter_rows()}
    return out


@pytest.mark.parametrize("master_hosted", [False, True])
def test_b_region_membership(tmp_path_factory, master_hosted) -> None:
    """B1: rB in region_B: S|state is a node of region_B, S|flow (both ends there) one of its processes and no
    half-flow, and only region_B's data holds S's follow row and combined limit.  B2: rB master-hosted: S|state is
    master-hosted, and only the master's data holds S's combined limit (no follow row: rB is in no group)."""
    from flextool.engine.solve._region_filter import master_network_data, split
    from flextool.engine.solve._region_filter._regions import compute_master_hosted_nodes, load_region_membership

    steps = _benders(tmp_path_factory, "built_in", master_hosted=master_hosted)
    fd = list(steps.values())[-1].flex_data
    regions = ["region_A", "region_C"] if master_hosted else ["region_A", "region_B"]
    membership = load_region_membership(fd, regions)
    hosted = frozenset(compute_master_hosted_nodes(fd, membership)) if master_hosted else frozenset()
    splits = split(fd, regions=regions, region_membership=membership, benders_uncap_cross_region=True,
                   master_hosted_nodes=hosted)
    master = master_network_data(fd, regions, region_membership=membership, master_hosted_nodes=hosted)
    assert not [h for h in (h for sp in splits for h in sp.half_flows) if h.original_p == "S|flow"]
    combined = {("S", "S|flow")}
    rows = {sp.region: _storage_rows(sp.data) for sp in splits}
    if master_hosted:
        assert "S|state" in hosted
        assert _storage_rows(master)["storage_combined_limit"] == combined
        assert all(not r["storage_combined_limit"] for r in rows.values())
    else:
        assert membership["region_B"]["nodes"] == {"rB", "S|state"}
        assert "S|flow" in set(utf8(next(sp.data for sp in splits if sp.region == "region_B")
                                    .process_source_sink)["p"].to_list())
        assert rows["region_B"]["group_follow_node"] == {("region_B", "S|state")}
        assert rows["region_B"]["storage_combined_limit"] == combined
        assert rows["region_A"] == {k: set() for k in rows["region_A"]}
        assert _storage_rows(master) == {k: set() for k in rows["region_A"]}


@pytest.mark.parametrize("master_hosted", [False, True])
def test_b_twin(tmp_path_factory, master_hosted) -> None:
    a = _benders(tmp_path_factory, "built_in", master_hosted=master_hosted)
    b = _benders(tmp_path_factory, "twin", master_hosted=master_hosted)
    assert list(a) == list(b)
    for name in a:
        assert _obj(a[name]) == pytest.approx(_obj(b[name]), rel=1e-6), name
        fa = {tuple(NAMES.get(x, x) for x in key): v for key, v in _flows(a[name]).items()}
        fb = _flows(b[name])
        for key in fa.keys() | fb.keys():
            assert fa.get(key, [0.0] * 48) == pytest.approx(fb.get(key, [0.0] * 48), abs=1e-5), (name, key)


def test_b3_tied_storage_on_a_master_hosted_node(tmp_path_factory, monkeypatch) -> None:
    """The master-hosted toy (rB in no region; rA in region_A, rC in region_C) plus unit genD -> rB (1000 MW, free,
    available in hours 1-12 only) and S on rB: no existing storage, E0 = 4000 MWh and F0 = 400 MW per unit,
    invest_cost_flow 1 CUR/kW and no invest_cost_energy, so energy and flow are one count k.

    rB must export 100 MW to rA in hours 1-24 (rA needs 200, genA has 100) and cover 100 MW of its own 200 in hours
    25-48 (the link brings genA's 100).  genD covers hours 1-12; the other 36 h of 100 MW come from S or from genB
    (100 CUR/kW).  S: 3600 MWh at the node, 3600 / 0.9 = 4000 MWh from the storage, so k·4000 >= 4000; the charge of
    4000 MWh into the storage in 12 h is 333.33 MW <= k·400, and the discharge 100 MW too.  Per MW of genB displaced
    S costs 4 CUR/kW (k = 1 buys 400 MW of flow for 100 MW of service) against genB's 100, so k = 1 and genB invests
    nothing.  The energy binds: the flow alone would need 333.33 / 400 = 0.8333 units, so a count of 1 on S|flow is
    the tie, which the Benders master must hold for its incumbent (the final solve pins both counts to it)."""
    import flextool.engine.model._storage_ties as storage_ties

    built: list[int] = []
    real = storage_ties._tie

    def recording(b, name, var_p, var_n, keys):
        if name == "storageInvestTie" and var_p is not None and var_n is not None:
            built.append(var_p.frame.filter(pl.col("p").cast(pl.Utf8) == "S|flow").height)
        return real(b, name, var_p, var_n, keys)

    monkeypatch.setattr(storage_ties, "_tie", recording)
    steps = _solve_benders(tmp_path_factory, "built_in", master_hosted=True, invest=True)
    step = list(steps.values())[-1]
    assert step.is_benders
    # The tie row over S's investment is built twice: in the Benders master (which holds rB, S and the invest
    # columns) and in the final solve; no region builds S's investment.
    assert built == [1, 1]
    p = _value(step, "v_invest_p", p="S|flow")
    n = _value(step, "v_invest_n", n="S|state")
    assert len(p) == len(n) == 1                      # both parts invest in p2020
    assert n[0] == pytest.approx(1.0, abs=1e-6)       # 4000 MWh
    assert p[0] == pytest.approx(1.0, abs=1e-6)       # 400 MW: tied to the energy, not the 0.8333 the flow needs
    assert sum(_value(step, "v_invest_p", p="genB")) == pytest.approx(0.0, abs=1e-6)
    flows = _flows(step)
    # 4000 MWh charged in hours 1-12 (how it spreads over them is free) and 3600 MWh discharged at rB in 13-48.
    assert sum(flows[("S|flow", "rB", "S|state")]) == pytest.approx(4000.0, rel=1e-6)
    assert sum(flows[("S|flow", "S|state", "rB")]) == pytest.approx(3600.0, rel=1e-6)


# ── rolling, nested and representative periods (state options keyed by the internal node's name) ───────────────


def _periodic(pattern: list[float], steps: int) -> list[float]:
    return [pattern[i % len(pattern)] for i in range(steps)]


#: 12-h cycle: cheap available in hours 1-4, elec demand 40 MW in hours 5-12; peak costs 100 + the hour of the cycle,
#: so the storage's discharge hours are unique (a constant cost would leave the optimum degenerate).
ROLL_PEAK = _periodic([100.0 + h for h in range(12)], 72)
ROLL_AVAIL = _periodic([1.0] * 4 + [0.0] * 8, 24)
ROLL_INFLOW = _periodic([0.0] * 4 + [-40.0] * 8, 24)
STORAGE_INFLOW = _tmap([2.0] * 24)


def test_rolling_twin(tmp_path_factory) -> None:
    """y2020_2day_dispatch rolling over 24 h (horizon 24 h, jump 8 h); bind_within_solve with a storage inflow of 2 MW
    (the horizon-end anchor of a carried state reads it).  The second roll starts in the middle of a discharge."""
    base = _base(24, ROLL_INFLOW, cheap_avail=ROLL_AVAIL, peak_cost=ROLL_PEAK[:24])
    solve = [["solve", "y2020_2day_dispatch", "solve_mode", b64("rolling_window", "str")],
             ["solve", "y2020_2day_dispatch", "rolling_solve_horizon", b64(24.0, "float")],
             ["solve", "y2020_2day_dispatch", "rolling_solve_jump", b64(8.0, "float")]]
    state = dict(inflow=STORAGE_INFLOW, storage_binding_method="bind_within_solve")
    steps = _run(tmp_path_factory, "st3c_roll", {"s": (base, _storage("elec", penalty_down=1.0, **state)),
                                                 "twin": (base, _twin("elec", [], **state))}, ["init"], solve)
    assert len(steps) == 3
    _assert_same_flows(steps, "s", steps, "twin")


NESTED_CHAIN = ["init", "fullYear", "dispatch_fullYear_roll", "storage_fullYear_6h"]


def test_nested_twin(tmp_path_factory) -> None:
    """storage_fullYear_6h (72 h, 6-h steps, p2020 only) containing the rolling dispatch_fullYear_roll (8 h / 4 h);
    storage_nested_method fix_quantity: the storage solve's levels fix the dispatch rolls' levels."""
    base = _base(72, _periodic([0.0] * 4 + [-40.0] * 8, 72), cheap_avail=_periodic([1.0] * 4 + [0.0] * 8, 72),
                 peak_cost=ROLL_PEAK)
    p2020 = lambda v: b64({"index_type": "str", "index_name": "period", "data": [["p2020", v]]}, "map")  # noqa: E731
    solve = [["model", "flexTool", "solves", b64({"value_type": "str", "data": ["storage_fullYear_6h"]}, "array")],
             ["solve", "storage_fullYear_6h", "period_timeset", p2020("fullYear_6h")],
             ["solve", "storage_fullYear_6h", "years_represented", p2020(1.0)],
             ["solve", "storage_fullYear_6h", "plans_to_lower_solve_periods",
              b64({"value_type": "str", "data": ["p2020"]}, "array")],
             ["solve", "dispatch_fullYear_roll", "period_timeset", p2020("fullYear")],
             ["solve", "dispatch_fullYear_roll", "years_represented", p2020(1.0)],
             ["solve", "dispatch_fullYear_roll", "realized_periods",
              b64({"value_type": "str", "data": ["p2020"]}, "array")]]
    state = dict(storage_nested_method="fix_quantity")
    steps = _run(tmp_path_factory, "st3c_nest", {"s": (base, _storage("elec", **state)),
                                                 "twin": (base, _twin("elec", [], **state))}, NESTED_CHAIN, solve)
    assert len(steps) == 1 + 72 / 4
    _assert_same_flows(steps, "s", steps, "twin")


def test_representative_periods_twin(tmp_path_factory) -> None:
    """The 2day timeset on representative periods: block t0001-t0004 stands for the base periods t0001 and t0005
    (8 h); bind_within_solve_blended_weights (nodeState_rp).

    Every flow's total over the block agrees; the steps of a flow need not.  Demand is 40 MW in both t3 and t4, peak
    costs the same in both, and the 40.5 MWh the storage delivers fits either way within F = 22.5 MW: any split of the
    discharge between t3 and t4 (each 18 to 22.5 MW) is optimal, and the two may end at different splits."""
    base = _base(4, [0.0, 0.0, -40.0, -40.0], cheap_avail=[1.0, 1.0, 0.0, 0.0])
    weights = b64({"index_type": "str", "index_name": "base_period", "data": [
        [t, {"type": "map", "index_type": "str", "index_name": "representative_period", "data": [["t0001", 1.0]]}]
        for t in ("t0001", "t0005")]}, "map")
    state = dict(storage_binding_method="bind_within_solve_blended_weights")
    steps = _run(tmp_path_factory, "st3c_rp", {"s": (base, _storage("elec", **state)),
                                               "twin": (base, _twin("elec", [], **state))}, ["init"],
                 [["timeset", "2day", "representative_period_weights", weights]])
    _assert_same_flows(steps, "s", steps, "twin", total=True)


# ── representative-period selection: the storage's inflow counts as the twin node's ──────────────────────────────
#
# S on elec with inflow [5, 7] (MW) vs the twin's bat with node inflow [5, 7]; elec in the flagged group g_rp.  The
# selection reads S's series under S|state where it reads bat's under bat: in the node-level fallback S|state is a
# unit of its own, and with the flagged group it is a member of g_rp with elec.


def _selection_inputs(tmp_path_factory, which: str, flagged: bool):
    import spinedb_api as api

    from flextool.representative_periods.netload_inputs import read_netload_inputs
    from flextool.representative_periods.preprocess import _read_region_maps, _read_time_series
    from tests.engine._unit_db import make_db

    base = _base(2, [-10.0, -10.0])
    inflow = _tmap([5.0, 7.0])
    part = _storage("elec", inflow=inflow, penalty_down=1.0) if which == "built_in" else \
        _twin("elec", ["g_rp"], inflow=inflow)
    entities = base[0] + part[0] + [["group", "g_rp", None], ["group__node", ["g_rp", "elec"], None]]
    values = base[1] + part[1]
    if flagged:
        values.append(["group", "g_rp", "use_for_representative_periods", b64("yes", "str")])
    url, scen = make_db(tmp_path_factory, alt=f"st3c_sel_{which}_{flagged}", values=values, base_chain=["init"],
                        entities=entities)
    with open_database_mapping(url) as db:
        api.filters.scenario_filter.scenario_filter_from_dict(
            db, api.filters.scenario_filter.scenario_filter_config(scen))
        db.fetch_all("parameter_value")
        netload = read_netload_inputs(db)
        _profiles, inflows, scalars = _read_time_series(db)
        _rprof, _rdemand, region_nodes = _read_region_maps(db, ["g_rp"], scalars)
    return netload, inflows, region_nodes


@pytest.mark.parametrize("flagged", [False, True])
def test_representative_period_selection_counts_the_storage_inflow(tmp_path_factory, flagged) -> None:
    a_net, a_in, a_reg = _selection_inputs(tmp_path_factory, "built_in", flagged)
    b_net, b_in, b_reg = _selection_inputs(tmp_path_factory, "twin", flagged)
    expected = [("t0001", 5.0), ("t0002", 7.0)]
    assert [tuple(x) for x in a_net.demand_ts["S|state"]][:2] == expected
    assert a_net.labels == {"S|state": "storage 'S'"}
    assert a_net.demand_ts["S|state"] == b_net.demand_ts["bat"]
    assert a_in["S|state"] == b_in["bat"]
    swap = {"S|state": "bat"}
    assert {swap.get(g, g): sorted(swap.get(n, n) for n in ns) for g, ns in a_net.units_by_group.items()} == \
        {g: sorted(ns) for g, ns in b_net.units_by_group.items()}
    assert {g: sorted(swap.get(n, n) for n in ns) for g, ns in a_reg.items()} == \
        {g: sorted(ns) for g, ns in b_reg.items()}
