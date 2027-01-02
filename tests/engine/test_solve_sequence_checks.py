"""What a run says before anything solves of a sequence of solves that holds realized time again, goes back in time, or has no plan for
a contained solve (``engine/solve/_run_model/_sequence_checks.py``), and above all the sequences that run without a word.

The toy of ``test_rolling_timeset_weights`` with periods of 8 h: 1 MW of demand, coal (1 t/MWh) and a clean unit.  Why the error: with a cap
of 4,380 t/a (4 t in the 8 h of p1), s1 {p1} emits nothing and s2 {p1, p2} plans 8 t = 8,760 t/a in the finished p1, to fill a storage for p2.
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import polars as pl
import pytest
import spinedb_api as api

from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.engine.solve._run_model import _native_run_model
from flextool.period_order import told_order
from flextool.engine.solve._run_model._sequence_checks import solve_paths
from tests._support.coded_warnings import capture_coded
from tests.engine._unit_db import utf8
from tests.engine.test_roll_lengths_of_a_shared_period import STORAGE
from tests.engine.test_rolling_timeset_weights import ROLLS, _map, _run

CODES = ("W-0563", "W-0564", "W-0565")
CAP = 4380.0
CHAIN = {"s1": (["p1"], ["p1"]), "s2": (["p1", "p2"], ["p2"])}


class _Checked(BaseException):
    """Raised after the checks, in place of the rest of the run."""


def _solve(periods, realized=(), **more) -> dict:
    """The parameters of a solve that holds *periods* and realizes *realized*; an array is a list."""
    return {"period_timeset": _map(dict.fromkeys(periods, "ts"), "period"), "years_represented": _map(dict.fromkeys(periods, 1.0), "period"),
            "realized_periods": api.Array(list(realized)) if realized else None,
            **{k: api.Array(v) if isinstance(v, list) else v for k, v in more.items()}}


def _model(limit: str = "", storage: "dict | None" = None, *, cap=CAP) -> dict:
    """``entities`` and ``values`` of the toy with one *limit* per period of *cap* a year, and a storage of 8 MWh with the changes *storage*."""
    entities, values = [], [("node", "e", "inflow", -1.0)]
    if storage is not None:
        entities += [("storage", "S"), ("storage__node", ("S", "e"))]
        values += [("storage", "S", k, v) for k, v in {**STORAGE, "storage_state_start": 0.0, "unit_size_energy": 8.0,
                                                        "unit_size_flow": 8.0, **storage}.items()]
    if limit in ("annual", "cumulative"):
        entities += [("group", "g"), ("group__node", ("g", "mine"))]
        values += [("group", "g", "co2_method", limit), ("group", "g", f"co2_max_{limit}", cap)]
    elif limit == "ladder":
        tiers = [_map({"price": 10.0, "quantity": cap}, "parameter"), _map({"price": 1000.0, "quantity": math.inf}, "parameter")]
        values += [("commodity", "fuel", "price_method", "price_ladder_annual"),
                   ("commodity", "fuel", "price_ladder_annual", api.Map(["1", "2"], tiers, index_name="tier"))]
    elif limit in ("period_total", "per_timestep"):
        entities += [("constraint", "cn")]
        values += [("constraint", "cn", "constraint_period_method", limit), ("constraint", "cn", "sense", "less_than"),
                   ("constraint", "cn", "constant", cap), ("unit__outputNode", ("coal", "e"), "constraint_flow_coeff", _map({"cn": 1.0}, "constraint"))]
    elif limit in ("max_cumulative_flow", "min_cumulative_flow"):
        entities += [("flowGroup", "fg"), ("flowGroup__unit__node", ("fg", "coal", "e"))]
        values += [("flowGroup", "fg", limit, cap)]
    return {"entities": entities, "values": values}


def _go(tmp_path_factory, solves: dict, model: dict, top: "list | None" = None) -> dict:
    """The steps of a run of *solves* ``{name: the parameters, or the arguments of _solve}``; a parameter that is None is a null."""
    given = {name: of if isinstance(of, dict) else _solve(*of) for name, of in solves.items()}
    nulls = [("solve", name, k, None) for name, of in given.items() for k, v in of.items() if v is None]
    return _run(tmp_path_factory, first=2.0, top=top or list(solves), entities=model["entities"], values=[*model["values"], *nulls],
                solves={name: {k: v for k, v in of.items() if v is not None} for name, of in given.items()})


def _said(monkeypatch, tmp_path_factory, solves: dict, model: dict, top: "list | None" = None, codes: tuple = CODES) -> list[tuple]:
    """``(code, names, fields)`` of the lines of *codes* that a run of *solves* gives up to the end of the checks."""
    def stop(*_args, **_kwargs):
        raise _Checked

    monkeypatch.setattr(_native_run_model, "report_divided_totals", stop)
    with capture_coded() as said, pytest.raises(_Checked):
        _go(tmp_path_factory, solves, model, top)
    return [(call.code, call.names, call.fmt) for call in said.calls if call.code in codes]


# ---------------------------------------------------------------------------
# Time held again

def _error(limit: str) -> str:
    return (f"Solve 's2' holds time of p1 that solve 's1' has already realized, and does not realize it itself. The limit per period there ({limit}) "
            "would count this time twice, so 's2' could plan more than allowed, and base its storage use and investments on it. Let each solve "
            "start at the first hour that it realizes: take the periods that an earlier solve has realized out of its period_timeset and its "
            "other period parameters. Look-ahead to periods that no earlier solve has realized can stay.")


@pytest.mark.parametrize(("limit", "named"), [
    ("annual", "co2_max_annual of group 'g'"), ("ladder", "price_ladder_annual of commodity 'fuel'"),
    ("period_total", "period_total of constraint 'cn'"), ("max_cumulative_flow", "max_cumulative_flow of flow group 'fg'"),
    ("min_cumulative_flow", "min_cumulative_flow of flow group 'fg'")])
@pytest.mark.parametrize("storage", [None, {}], ids=["no_storage", "storage"])
def test_a_limit_per_period_in_time_that_is_held_again_is_an_error(monkeypatch, tmp_path_factory, limit, named, storage) -> None:
    with pytest.raises(FlexToolConfigError) as err:
        _said(monkeypatch, tmp_path_factory, CHAIN, _model(limit, storage))
    assert str(err.value) == _error(named)


def test_an_investment_solve_after_a_dispatch_is_no_exception(monkeypatch, tmp_path_factory) -> None:
    """It invests for p2 by its plan of the finished p1."""
    solves = {"s1": (["p1"], ["p1"]), "s2": _solve(["p1", "p2"], invest_periods=["p2"], realized_invest_periods=["p2"]), "s3": (["p2"], ["p2"])}
    with pytest.raises(FlexToolConfigError) as err:
        _said(monkeypatch, tmp_path_factory, solves, _model("annual"))
    assert str(err.value) == _error("co2_max_annual of group 'g'")


@pytest.mark.parametrize(("limit", "named"), [
    ("annual", "co2_max_annual of group 'g'"), ("max_cumulative_flow", "max_cumulative_flow of flow group 'fg'"),
    ("min_cumulative_flow", "min_cumulative_flow of flow group 'fg'")])
def test_the_error_names_only_the_periods_with_a_limit_that_counts_twice(monkeypatch, tmp_path_factory, limit, named) -> None:
    """A limit of 0 in p1: 0 realized and 0 planned are 0."""
    solves = {"s1": (["p1", "p2"], ["p1", "p2"]), "s2": (["p1", "p2", "p3"], ["p3"])}
    with pytest.raises(FlexToolConfigError) as err:
        _said(monkeypatch, tmp_path_factory, solves, _model(limit, cap=_map({"p1": 0.0, "p2": CAP, "p3": CAP}, "period")))
    assert str(err.value) == _error(named).replace("time of p1", "time of p2")


#: An investment (or storage) solve over p1-p3 contains d1, which realizes p1, and d2, which holds all three and realizes p2 and p3.
BESIDE = {"up": _solve(["p1", "p2", "p3"], contains_solves=["d1", "d2"], plans_to_lower_solve_periods=["p1", "p2", "p3"]),
          "d1": (["p1"], ["p1"]), "d2": (["p1", "p2", "p3"], ["p2", "p3"])}


def test_two_solves_contained_in_one_count_like_two_solves_of_the_model(monkeypatch, tmp_path_factory) -> None:
    """A cap of 4 t in the 8 h of p1, and d1 emits nothing: d2 planned 8 t there."""
    with pytest.raises(FlexToolConfigError) as err:
        _said(monkeypatch, tmp_path_factory, BESIDE, _model("annual"), ["up"])
    assert str(err.value) == _error("co2_max_annual of group 'g'").replace("'s", "'d")
    assert _said(monkeypatch, tmp_path_factory, BESIDE, _model("", {}), ["up"]) == [
        ("W-0563", ["S"], {"later": "d2", "earlier": "d1", "periods": "p1", "more": ""})]


#: An investment solve realizes p1-p3; then s2, which realizes p2, looks ahead to p3.
def _invest_first(realized: list, second: tuple, listed: "tuple | None" = ("p1", "p2", "p3")) -> dict:
    """*listed*: the ``realized_invest_periods`` of the investment solve; None: not set."""
    every = ["p1", "p2", "p3"]
    return {"inv": _solve(every, realized, invest_periods=every, **({"realized_invest_periods": list(listed)} if listed else {})),
            "s1": (["p1", "p2"], ["p1"]), "s2": second}


def _look_ahead_error(way: str) -> str:
    return (
        "Solve 's2' holds time of p3 that solve 'inv' has already realized, and does not realize it itself. The limit per period there "
        "(co2_max_annual of group 'g') would count this time twice, so 's2' could plan more than allowed, and base its storage use and "
        f"investments on it. Where 's2' only looks ahead to p3: let it realize p3 too. Or take p3 out of the realized_periods of 'inv'{way}; the "
        "results have the dispatch of p3 only if a later solve realizes it. Look-ahead to periods that no earlier solve has realized can "
        "stay.")


@pytest.mark.parametrize(("listed", "way"), [
    (("p1", "p2", "p3"), " (keep its realized_invest_periods)"),
    (None, " and list p1, p2 and p3 in its realized_invest_periods"),       # realized_periods stood for it
    (("p1", "p2"), " and list p3 in its realized_invest_periods")], ids=["listed", "not_set", "without_p3"])
def test_look_ahead_to_a_period_that_an_investment_solve_realizes(monkeypatch, tmp_path_factory, listed, way) -> None:
    """The cap counts p3 twice here too.  Each way out that the message names runs; where no solve realizes the investments of p3, the
    dispatch of p3 needs them first, as another error says."""
    every = ["p1", "p2", "p3"]
    with pytest.raises(FlexToolConfigError) as err:
        _said(monkeypatch, tmp_path_factory, _invest_first(every, (["p2", "p3"], ["p2"]), listed), _model("annual", {}))
    assert str(err.value) == _look_ahead_error(way)
    taken_out = _invest_first(["p1", "p2"], (["p2", "p3"], ["p2"]), ("p1", "p2", "p3"))
    for solves in (_invest_first(every, (["p2", "p3"], ["p2", "p3"]), None if listed is None else ("p1", "p2", "p3")), taken_out,
                   {**taken_out, "s3": (["p3"], ["p3"])}):
        assert _said(monkeypatch, tmp_path_factory, solves, _model("annual", {})) == []


def _later(realized: tuple = ()) -> dict:
    """A later solve that realizes the investments of p3 (and the dispatch of *realized*)."""
    return {"inv3": _solve(["p3"], realized, invest_periods=["p3"], realized_invest_periods=["p3"])}


@pytest.mark.parametrize(("invested", "listed", "later"), [
    (["p1", "p2", "p3"], ("p1", "p2"), _later()), (["p1", "p2", "p3"], None, _later()), (["p1"], None, {})],
    ids=["another_solve_realizes_p3", "both_realize_p3", "no_investments_in_p3"])
def test_nothing_to_list_when_the_investments_of_the_period_stay_realized(monkeypatch, tmp_path_factory, invested, listed, later) -> None:
    """Another solve realizes the investments of p3, or there are none: p3 only has to leave ``realized_periods``, which still stand for the
    investments of the other periods.  After that the run has no error, and each period's investments are realized once (no W-0501)."""
    def solves(realized: list) -> dict:
        given = _invest_first(realized, (["p2", "p3"], ["p2"]), listed)
        return {**given, "inv": {**given["inv"], "invest_periods": api.Array(invested)}, **later}

    with pytest.raises(FlexToolConfigError) as err:
        _said(monkeypatch, tmp_path_factory, solves(["p1", "p2", "p3"]), _model("annual", {}))
    assert "Or take p3 out of the realized_periods of 'inv'; the results have the dispatch" in str(err.value)
    assert _said(monkeypatch, tmp_path_factory, solves(["p1", "p2"]), _model("annual", {}), codes=(*CODES, "W-0501")) == []


def test_nothing_to_keep_when_another_solve_realizes_the_listed_investments_too(monkeypatch, tmp_path_factory) -> None:
    """Both solves list p3 in ``realized_invest_periods``: the error does not say to keep that, as W-0501 says to take it out of one of them."""
    solves = {**_invest_first(["p1", "p2", "p3"], (["p2", "p3"], ["p2"])), **_later()}
    with pytest.raises(FlexToolConfigError) as err:
        _said(monkeypatch, tmp_path_factory, solves, _model("annual", {}))
    assert "Or take p3 out of the realized_periods of 'inv'; the results have the dispatch" in str(err.value)
    solves["inv"] = {**solves["inv"], "realized_periods": api.Array(["p1", "p2"])}
    assert [code for code, *_ in _said(monkeypatch, tmp_path_factory, solves, _model("annual", {}), codes=(*CODES, "W-0501"))] == ["W-0501"]


@pytest.mark.parametrize(("listed", "holds", "way"), [
    ([], ["p2", "p3", "p6"],
     "take p3 and p6 out of the realized_periods of 'inv' and list p1, p2, p4, p5 and p6 in its realized_invest_periods;"),
    (["p1"], ["p1", "p2", "p3", "p4", "p5", "p6"],
     "take p2, p3, p4, p5 and p6 out of the realized_periods of 'inv' and list p2, p4, p5 and p6 in its realized_invest_periods;")],
    ids=["not_set", "set"])
def test_the_periods_to_list_are_all_named(monkeypatch, tmp_path_factory, listed, holds, way) -> None:
    """Another solve realizes the investments of p3.  A range "p1 ... p6" would take p3 along, and its investments would be realized twice."""
    every = [f"p{i}" for i in range(1, 7)]
    solves = {"inv": _solve(every, every, invest_periods=every, **({"realized_invest_periods": listed} if listed else {})),
              "s2": (holds, holds[:1]), **_later()}
    with pytest.raises(FlexToolConfigError) as err:
        _said(monkeypatch, tmp_path_factory, solves, _model("annual", {}))
    assert way in str(err.value)


@pytest.mark.solver
@pytest.mark.parametrize(("listed", "capacity"), [(("p1", "p2"), 3.0), (("p1", "p2", "p3"), 4.0)], ids=["as_advised", "listed_twice"])
def test_two_solves_that_realize_the_investments_of_a_period_build_it_twice(tmp_path_factory, listed, capacity) -> None:
    """Why the advice leaves out a period of another solve: 1 MW may be built in each of three periods, for a demand of 10 MW."""
    model = {"entities": [], "values": [
        ("unit", "coal", "existing", 0.0), *(("unit", "clean", name, value) for name, value in {
            "existing": 0.0, "virtual_unitsize": 1.0, "invest_method": "invest_period", "invest_max_period": 1.0, "invest_cost": 1.0,
            "discount_rate": 0.05, "lifetime_technical": 20.0}.items())]}
    steps = _go(tmp_path_factory, {**_invest_first(["p1", "p2"], (["p2", "p3"], ["p2"]), listed), **_later(("p3",))}, model)
    flow = utf8(steps["inv3"].solution.value("v_flow")).filter((pl.col("p") == "clean") & (pl.col("d") == "p3"))
    assert flow["value"].to_list() == pytest.approx([capacity] * 8)


def test_look_ahead_to_a_period_that_a_dispatch_solve_realizes(monkeypatch, tmp_path_factory) -> None:
    with pytest.raises(FlexToolConfigError, match="let it realize p3 too .the results of the last solve count., or take p3 out of its period_"):
        _said(monkeypatch, tmp_path_factory, {"s1": (["p3"], ["p3"]), "s2": (["p2", "p3"], ["p2"])}, _model("annual"))


def test_a_storage_that_reaches_the_realized_time_gets_a_warning(monkeypatch, tmp_path_factory) -> None:
    assert _said(monkeypatch, tmp_path_factory, CHAIN, _model("", {})) == [
        ("W-0563", ["S"], {"later": "s2", "earlier": "s1", "periods": "p1", "more": ""})]


def test_every_solve_holds_all_the_periods(monkeypatch, tmp_path_factory) -> None:
    """One line for the whole sequence: s2 holds p1 again, s3 p1 and p2.  (In s1 all but p1 is look-ahead.)"""
    every = ["p1", "p2", "p3"]
    assert _said(monkeypatch, tmp_path_factory, {f"s{k}": (every, [f"p{k}"]) for k in (1, 2, 3)}, _model("", {})) == [
        ("W-0563", ["S"], {"later": "s2", "earlier": "s1", "periods": "p1", "more": " (and 1 more solve)"})]


@pytest.mark.parametrize("model", [
    pytest.param(_model(), id="nothing"),
    pytest.param(_model("cumulative"), id="a_limit_over_the_run"),
    pytest.param(_model("per_timestep"), id="a_constraint_per_time_step"),
    *(pytest.param(_model(limit, cap=0.0), id=f"{limit}_of_0") for limit in ("annual", "max_cumulative_flow", "min_cumulative_flow")),
    pytest.param(_model("annual", cap=_map({"p1": math.inf, "p2": CAP}, "period")), id="no_cap_in_the_repeated_period"),
    pytest.param(_model("period_total", cap=math.inf), id="an_unlimited_constraint"),
    pytest.param(_model("ladder", cap=math.inf), id="an_unlimited_tier"),
    pytest.param(_model("max_cumulative_flow", cap=_map({"p1": math.inf, "p2": 0.5}, "period")), id="no_flow_limit_in_the_repeated_period"),
    pytest.param(_model("min_cumulative_flow", cap=-math.inf), id="an_unlimited_minimum"),
    pytest.param({**_model("annual"), "entities": [("group", "g"), ("group__node", ("g", "e"))]}, id="a_group_without_co2"),
    *(pytest.param(_model("", {"storage_binding_method": method, "storage_start_end_method": "fix_nothing"}), id=method)
      for method in ("bind_within_period", "bind_within_timeblock", "bind_intraperiod_blocks")),
])
def test_time_held_again_without_such_a_limit_or_storage(monkeypatch, tmp_path_factory, model) -> None:
    assert _said(monkeypatch, tmp_path_factory, CHAIN, model) == []


_ABOVE = {"plans_to_lower_solve_periods": None, "contains_solves": ["dp"]}


@pytest.mark.parametrize(("solves", "top"), [
    pytest.param({"s1": (["p1", "p2"], ["p1"]), "s2": (["p2", "p3"], ["p2"]), "s3": (["p3"], ["p3"])}, None, id="look_ahead"),
    pytest.param({"s1": (["p1"], ["p1"]), "s2": (["p1", "p2"], ["p1", "p2"])}, None, id="realized_again"),
    pytest.param({"inv": _solve(["p1", "p2"], invest_periods=["p1", "p2"], realized_invest_periods=["p1", "p2"]),
                  "s1": (["p1"], ["p1"]), "s2": (["p2"], ["p2"])}, None, id="investments_first"),
    pytest.param({"s1": _solve(["p1", "p2"], **{**_ABOVE, "plans_to_lower_solve_periods": ["p1", "p2"]}),
                  "s2": _solve(["p2", "p3"], **{**_ABOVE, "plans_to_lower_solve_periods": ["p2", "p3"]}),
                  "dp": _solve(["p1", "p2", "p3"], ["p1", "p2", "p3"], **ROLLS)}, ["s1", "s2"], id="storage_solves_that_overlap"),
    pytest.param({"inv": _solve(["p1", "p2", "p3"], plans_to_lower_solve_periods=["p1", "p2", "p3"], contains_solves=["s1", "s2"]),
                  "s1": _solve(["p1", "p2"], **{**_ABOVE, "plans_to_lower_solve_periods": ["p1", "p2"]}),
                  "s2": _solve(["p2", "p3"], **{**_ABOVE, "plans_to_lower_solve_periods": ["p2", "p3"]}),
                  "dp": _solve(["p1", "p2", "p3"], ["p1", "p2", "p3"], **ROLLS)}, ["inv"], id="storage_solves_that_overlap_in_another"),
    pytest.param({"inv": _solve(["p1", "p2", "p3"], plans_to_lower_solve_periods=["p1", "p2", "p3"], contains_solves=["d1", "d2", "d3"]),
                  "d1": (["p1", "p2"], ["p1"]), "d2": (["p2", "p3"], ["p2"]), "d3": (["p3"], ["p3"])}, ["inv"], id="look_ahead_in_another"),
    pytest.param({"y2012": (["p3"], ["p3"]), "y1995": (["p1"], ["p1"]), "y2003": (["p2"], ["p2"])}, None, id="beside_each_other"),
])
@pytest.mark.parametrize("limit", ["annual", "ladder", "period_total", ""])
def test_ordinary_sequences_run_without_a_word(monkeypatch, tmp_path_factory, solves, top, limit) -> None:
    assert _said(monkeypatch, tmp_path_factory, solves, _model(limit, {}), top) == []


def test_the_place_of_a_solve() -> None:
    """A storage solve above a dispatch, the stages of a market design, and a stochastic solve with its realization solve (the single
    one by its name, the rolling one by its rolls, both contained in ``up``)."""
    complete = {"st": "st", "dp_roll_0": "dp", "da_0": "da", "id_0": "id", "f": "f", "f_realized": "f_realized", "up": "up", "w_roll_0": "w",
                "r_roll_0": "r"}
    parent = {**dict.fromkeys(complete), "dp_roll_0": "st", "w_roll_0": "up", "r_roll_0": "up"}
    rolls = {"da_0": SimpleNamespace(design="market"), "id_0": SimpleNamespace(design="market")}
    assert solve_paths(list(complete), complete, parent, {"f_realized": "f", "r": "w", "r_roll_0": "w_roll_0"}, rolls) == {
        "st": ("st",), "dp_roll_0": ("st", "dp"), "da_0": ("market",), "id_0": ("market",), "f": ("f",), "f_realized": ("f",),
        "up": ("up",), "w_roll_0": ("up", "w"), "r_roll_0": ("up", "w")}


# ---------------------------------------------------------------------------
# Solves in reverse order of time

BACK = {"s1": (["p3"], ["p3"]), "s2": (["p1", "p2"], ["p1", "p2"])}


def _available(model: dict, *periods: str) -> dict:
    return {**model, "values": [*model["values"], ("model", "flextool", "periods_available", api.Array(list(periods)))]}


@pytest.mark.parametrize("solves, model", [
    (BACK, _available(_model("annual", {}), "p1", "p2", "p3")),
    ({**BACK, "s2": _solve(["p1", "p2", "p3"], ["p1", "p2"], plans_to_lower_solve_periods=["p1", "p2", "p3"])}, _model("", {}))],
    ids=["periods_available", "an_array"])
def test_solves_in_reverse_order_of_time_get_a_warning(monkeypatch, tmp_path_factory, solves, model) -> None:
    assert _said(monkeypatch, tmp_path_factory, solves, model) == [
        ("W-0564", ["S"], {"later": "s2", "early": "p1", "earlier": "s1", "late": "p3"})]


@pytest.mark.parametrize(("solves", "storage"), [
    (BACK, None), (BACK, {"storage_binding_method": "bind_within_period"}), (BACK, {"storage_binding_method": "bind_within_solve"}),
    (dict(reversed(BACK.items())), {}), (_invest_first(["p1", "p2", "p3"], (["p2"], ["p2"])), {})],
    ids=["no_storage", "within_the_period", "within_the_solve", "in_order", "investments_first"])
def test_an_order_that_changes_nothing(monkeypatch, tmp_path_factory, solves, storage) -> None:
    """Nothing goes over from solve to solve, or no other order is possible (an investment solve that realizes all periods, and dispatch
    solves that realize p1 and p2 again)."""
    assert _said(monkeypatch, tmp_path_factory, solves, _available(_model("", storage), "p1", "p2", "p3")) == []


def test_the_order_of_time_does_not_come_from_names(monkeypatch, tmp_path_factory) -> None:
    """Weather years in any order, say.  Nothing tells how p3 and p1 follow each other."""
    assert _said(monkeypatch, tmp_path_factory, BACK, _model("annual", {})) == []


@pytest.mark.parametrize(("arrays", "available", "told", "untold"), [
    ([["a", "b"], ["b", "c"]], [], ["ab", "bc", "ac"], ["ba", "ca"]),
    ([["a", "b"]], ["b", "c"], ["ab", "bc", "ac"], ["ca"]),
    ([["a", "b"]], ["c", "b", "a"], ["ab"], ["ba", "ca", "cb"]),        # periods_available contradicts an array
    ([["a", "b"], ["b", "a"], ["b", "c"]], [], ["bc", "ac"], ["ab", "ba"]),
    ([["a"], ["b"]], [], [], ["ab", "ba"]),
])
def test_what_the_input_tells_of_the_order_of_time(arrays, available, told, untold) -> None:
    follows = told_order(arrays, available)
    assert [pair for pair in told + untold if follows(*pair)] == told


# ---------------------------------------------------------------------------
# A state that is not carried (W-0502), which a solve finds when it starts

@pytest.mark.solver
@pytest.mark.parametrize(("storage", "values", "said"), [
    (None, [], []),
    ({}, [], [("W-0563", ["S"])]),
    (None, [("unit", "coal", "startup_method", "linear")], [("W-0502", ["s1"])]),
], ids=["nothing_goes_over", "said_by_the_storage_warning", "units_online"])
def test_a_state_that_is_not_carried_is_said_once(tmp_path_factory, storage, values, said) -> None:
    model = _model("", storage)
    with capture_coded() as warned:
        _go(tmp_path_factory, CHAIN, {**model, "values": [*model["values"], *values]})
    assert [(call.code, call.names) for call in warned.calls if call.code in (*CODES, "W-0502")] == said


# ---------------------------------------------------------------------------
# A contained solve without a plan

def _two_below(held: list, second: dict) -> dict:
    return {"up": _solve(held, plans_to_lower_solve_periods=["p1"], contains_solves=["d1", "d2"]),
            "d1": (["p1"], ["p1"]), "d2": _solve(["p2"], ["p2"], **second)}


@pytest.mark.solver
@pytest.mark.parametrize("second", [{}, ROLLS], ids=["single", "rolling"])
def test_a_contained_solve_without_a_plan_runs(tmp_path_factory, second) -> None:
    """Coal costs 10 in p1 and 500 in p2, where the clean unit costs 100.  ``up`` plans to fill the storage in p1.  d1 follows that plan, 8 MWh
    at its end, and d2, which has none, goes on from there and empties it.  Before, the run stopped with an ``IndexError``."""
    model = _model("", {"storage_nested_method": "fix_quantity"})
    model["values"] += [("commodity", "fuel", "price_method", "price"), ("commodity", "fuel", "price", _map({"p1": 10.0, "p2": 500.0}, "period"))]
    with capture_coded() as said:
        steps = _go(tmp_path_factory, _two_below(["p1", "p2"], second), model, ["up"])
    assert [(call.code, call.fmt) for call in said.calls if call.code in CODES] == [("W-0565", {"above": "up", "periods": "p2"})]
    level = [8.0 * value for name, step in steps.items() if name.startswith("d")
             for value in utf8(step.solution.value("v_state")).filter(pl.col("n") == "S|state").sort("d", "t")["value"]]
    assert level[7] == pytest.approx(8.0) and level[8:] == pytest.approx([7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0, 0.0], abs=1e-6)


@pytest.mark.parametrize("second", [{}, ROLLS], ids=["single", "rolling"])
def test_a_contained_solve_in_time_that_the_one_above_does_not_have(monkeypatch, tmp_path_factory, second) -> None:
    with pytest.raises(FlexToolConfigError) as err:
        _said(monkeypatch, tmp_path_factory, _two_below(["p1"], second), _model(), ["up"])
    assert str(err.value) == (
        "Solve 'up' contains solve 'd2', but has none of its periods (p2): it has no plan to hand down to it. Add them to period_timeset and "
        "plans_to_lower_solve_periods of 'up', or take 'd2' out of contains_solves of 'up' and list it in the solves of the model.")


# ---------------------------------------------------------------------------
# A shared period out of the order of time: only what goes over from one period to the next makes it wrong

def _shared(*above: tuple) -> dict:
    return {**{f"s{k}": _solve(periods, **{**_ABOVE, "plans_to_lower_solve_periods": list(periods)}) for k, periods in enumerate(above, 1)},
            "dp": _solve(["p1", "p2", "p3"], ["p1", "p2", "p3"], **ROLLS)}


#: The storage solves, in the order in which they run.
OUT_OF_ORDER = [pytest.param((("p2", "p3"), ("p1", "p2")), id="backwards"), pytest.param((("p2",), ("p1", "p2", "p3")), id="p2_then_all"),
                pytest.param((("p1", "p2", "p3"), ("p2",)), id="all_then_p2")]
CONSTANT = {"storage_start_end_method": "fix_nothing"}


def _with(*values, entities=()) -> dict:
    model = _model()
    return {"entities": [*model["entities"], *entities], "values": [*model["values"], *values]}


@pytest.mark.parametrize("above", OUT_OF_ORDER)
@pytest.mark.parametrize("model", [
    pytest.param(_model("annual"), id="no_storage"),
    pytest.param(_model("", {"storage_binding_method": "bind_within_period", **CONSTANT}), id="within_period"),
    pytest.param(_model("", {"storage_binding_method": "bind_within_timeblock", **CONSTANT}), id="within_timeblock"),
])
def test_solves_that_share_a_period_in_any_order(monkeypatch, tmp_path_factory, above, model) -> None:
    assert _said(monkeypatch, tmp_path_factory, _shared(*above), model, [f"s{k}" for k in range(1, len(above) + 1)]) == []


@pytest.mark.parametrize("model", [
    pytest.param(_model("", {}), id="storage"),
    pytest.param(_model("", {"storage_binding_method": "bind_within_solve", **CONSTANT}), id="storage_over_the_solve"),
    pytest.param(_model("", {"storage_binding_method": "bind_within_period", "storage_start_end_method": "fix_start_end",
                             "storage_state_end": 0.0}), id="fixed_ends_chain_forward"),
    pytest.param(_with(("unit", "coal", "startup_method", "linear")), id="units_online"),
    pytest.param(_with(("unit", "coal", "minimum_time_method", "min_uptime"), ("unit", "coal", "min_uptime", 2.0)), id="minimum_time"),
    pytest.param(_with(("unit__outputNode", ("coal", "e"), "ramp_method", "ramp_limit"),
                       ("unit__outputNode", ("coal", "e"), "ramp_speed_up", 0.01)), id="ramps"),
    pytest.param(_with(("unit", "coal", "delay", 1.0)), id="delay"),
    pytest.param(_with(("flowGroup", "fg", "flow_window", 4.0), ("flowGroup", "fg", "max_window_flow", 5.0),
                       entities=[("flowGroup", "fg"), ("flowGroup__unit__node", ("fg", "coal", "e"))]), id="window_limit"),
])
def test_what_goes_over_from_period_to_period_needs_the_order_of_time(monkeypatch, tmp_path_factory, model) -> None:
    with pytest.raises(FlexToolConfigError, match="they do not follow the time: period p2 would not continue from the last results of period p1"):
        _said(monkeypatch, tmp_path_factory, _shared(("p2", "p3"), ("p1", "p2")), model, ["s1", "s2"])


@pytest.mark.solver
def test_a_shared_period_in_reverse_order_gives_the_flows_of_one_solve(tmp_path_factory) -> None:
    """Cap of 4 t in the 8 h of each period, coal at 10 and the clean unit at 100: every period burns 4 MWh, whatever the order."""
    steps = _go(tmp_path_factory, _shared(("p2", "p3"), ("p1", "p2")), _model("annual"), ["s1", "s2"])
    burnt: dict[tuple, float] = {}       # (the later run of p2 counts)
    for name, step in steps.items():
        if name.startswith("dp"):
            flow = utf8(step.solution.value("v_flow")).filter((pl.col("p") == "coal") & (pl.col("sink") == "e"))
            burnt |= {(d, t): 50.0 * value for d, t, value in flow.select("d", "t", "value").iter_rows()}
    assert [sum(v for (d, _t), v in burnt.items() if d == p) for p in ("p1", "p2", "p3")] == pytest.approx([4.0, 4.0, 4.0], rel=1e-6)


#: A storage that is bound within the periods and starts the model full: p1 must run first.
START = _model("", {"storage_binding_method": "bind_within_period", "storage_state_start": 1.0})


@pytest.mark.parametrize("above", OUT_OF_ORDER[1:])
def test_a_fixed_start_of_the_model_where_the_first_period_counts_first(monkeypatch, tmp_path_factory, above) -> None:
    assert _said(monkeypatch, tmp_path_factory, _shared(*above), START, ["s1", "s2"]) == []


def test_a_fixed_start_of_the_model_needs_the_first_period_first(monkeypatch, tmp_path_factory) -> None:
    """Without the error, p1 starts from a free level (run: 0 of 60 MWh instead of 42)."""
    with pytest.raises(FlexToolConfigError, match="they do not follow the time: period p1 does not run first, so the level that a storage has"):
        _said(monkeypatch, tmp_path_factory, _shared(("p2", "p3"), ("p1", "p2")), START, ["s1", "s2"])
