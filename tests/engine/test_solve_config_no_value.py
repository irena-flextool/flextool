"""A solve, model or market parameter whose value says nothing is read as no value.

``docs/excel_interface.md`` offers ``(null)`` and ``(empty)`` to cancel the value of a lower alternative.  A null, an
empty map or array and a null inside a map must therefore load as the same model without that value.  The expected
fields below are written from the tiny model (``_tiny_model_db``): one solve ``one`` on period ``p1``, timeset
``full``.  One database holds all cases, each as a scenario with the solves of its own (:data:`CASES`).
"""
from __future__ import annotations

from collections.abc import Callable

import pytest
import spinedb_api as api

from flextool.engine.input._db_loader import FlexToolRunner
from flextool.engine.input._param_shapes import solve_years_represented
from flextool.engine.input._solve_config import SolveConfig
from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.engine.input._spinedb_reader import SpineDbReader
from flextool.engine.preprocess.params._derived._periods import _solve_periods
from tests.engine import _tiny_model_db as T

EMPTY_MAP = api.Map([], [], index_type=str, index_name="period")
EMPTY_ARRAY = api.Array([], value_type=str)
#: Parameter → (the SolveConfig field it fills, its empty value).
MAPS = {"years_represented": "solve_period_years_represented", "stochastic_branches": "stochastic_branches",
        "period_timeset": "timesets_used_by_solves"}
ARRAYS = {"realized_periods": "realized_periods", "invest_periods": "invest_periods",
          "realized_invest_periods": "realized_invest_periods",
          "plans_to_lower_solve_periods": "plans_to_lower_solve_periods", "contains_solves": "contains_solves",
          "market_stages": "market_stages"}
SCALARS = {"solve_mode": "solve_modes", "scaling": "scaling", "decomposition": "decomposition",
           "benders_max_iter": "benders_max_iter", "rolling_solve_jump": "rolling_times",
           "representative_period_storage_window": "rp_storage_window", "decision_offset": "decision_offset"}


#: (parameter, the SolveConfig field it fills, a value that says nothing)
SAYS_NOTHING = [
    *((p, f, None) for p, f in {**MAPS, **ARRAYS, **SCALARS}.items()),
    *((p, f, EMPTY_MAP) for p, f in MAPS.items()),
    *((p, f, EMPTY_ARRAY) for p, f in ARRAYS.items()),
    # A 2-D period map with nothing in it splits no solve.
    ("invest_periods", "invest_periods", api.Map(["a", "b"], [EMPTY_MAP, EMPTY_MAP], index_name="solve")),
    ("years_represented", "solve_period_years_represented", api.Map(["p1"], [None], index_name="period")),
]
NO_PERIODS = {"unnamed empty map": api.Map([], [], index_type=str), "named empty map": EMPTY_MAP,
              "unnamed map of a null": api.Map(["p1"], [None]), "empty array": EMPTY_ARRAY}


def _branches(p2_weight):
    return api.Map(["p1", "p2"], [
        api.Map(["real"], [api.Map(["t1"], [T.tmap({"yes": 1.0}, "realized")])], index_name="branch"),
        api.Map(["wet"], [api.Map(["t1"], [T.tmap({"no": p2_weight}, "realized")])], index_name="branch"),
    ], index_name="period")


def _containing(**inner) -> dict[str, dict]:
    inner = {parameter: value for parameter, value in T.dispatch_solve(**inner).items() if value != "absent"}
    return {"outer": T.dispatch_solve(contains_solves=T.arr(["inner"])), "inner": inner}


#: Case → its solves, all in ``model.solves``.
CASES: dict[str, dict[str, dict]] = {
    **{f"nothing_{i}": {"one": T.dispatch_solve(**{parameter: value})} for i, (parameter, _, value) in enumerate(SAYS_NOTHING)},
    **{name: {"a": T.dispatch_solve(invest_periods=nothing), "b": T.dispatch_solve(invest_periods=api.Array(["p1"]))}
       for name, nothing in NO_PERIODS.items()},
    "solver": {"one": T.dispatch_solve(solver=None, solver_mip_gap=None, solver_precommand=None, solver_arguments=EMPTY_MAP)},
    "model null": {"one": T.dispatch_solve()},
    "model empty": {"one": T.dispatch_solve()},
    "null in maps": {"one": T.dispatch_solve(
        dispatch_realization_method="within_solve",
        years_represented=api.Map(["p1", "p2", "p3"], [None, 5.0, None], index_name="period"),
        period_timeset=api.Map(["p1", "p2"], ["full", None], index_name="period"),
        solver_arguments=api.Map(["threads", "presolve"], [None, "on"], index_name="option"),
        stochastic_branches=_branches(None))},
    # Rows a (p1), b (empty) and c (null): one solve, one_a.
    "2d": {"one": T.dispatch_solve(realized_periods=api.Map(
        ["a", "b", "c"], [T.tmap({"p1": 1.0}, "period"), EMPTY_MAP, None], index_name="solve"))},
    "inner absent": _containing(period_timeset="absent"),
    "inner null": _containing(period_timeset=None),
    "inner empty": _containing(period_timeset=EMPTY_MAP),
}
#: Values of the model above its own, in the case's alternative.
OF_THE_MODEL = {"model null": None, "model empty": EMPTY_ARRAY}


@pytest.fixture(scope="module")
def url(tmp_path_factory) -> str:
    """The tiny model with a scenario per case: the alternative of the model below the one of the case, which has the values
    of its solves and leaves the other solves out.  The scenario ``empty`` has no alternative."""
    from flextool.update_flextool.db_handle import open_database_mapping

    url = T.build_db(tmp_path_factory.mktemp("no_value"), {}, model_solves=["one"])
    names = sorted({solve for solves in CASES.values() for solve in solves})
    values = [("solve", solve, parameter, value, case) for case, solves in CASES.items()
              for solve, given in solves.items() for parameter, value in given.items()]
    for case, solves in CASES.items():
        if case in OF_THE_MODEL:
            values += [("model", "flextool", p, OF_THE_MODEL[case], case) for p in ("solves", "periods_available")]
        else:
            top = ["outer"] if "outer" in solves else list(solves)
            values.append(("model", "flextool", "solves", T.arr(top), case))
    with open_database_mapping(url) as db:
        _count, errors = api.import_data(
            db, alternatives=[(case, "") for case in CASES], scenarios=["empty", *CASES],
            scenario_alternatives=[row for case in CASES for row in ((case, T.ALT, case), (case, case, None))],
            entities=[("solve", name) for name in names],
            entity_alternatives=[("solve", name, case, name in solves) for case, solves in CASES.items() for name in names],
            parameter_values=values)
        assert not errors, errors
        db.commit_session("the cases")
    return url


@pytest.fixture
def load(url) -> Callable[[str], SolveConfig]:
    return lambda case: SolveConfig.load_from_db_url(url, case)


@pytest.mark.parametrize(("case", "parameter", "field"), [
    pytest.param(f"nothing_{i}", parameter, field, id=f"{parameter}-{type(value).__name__}-{i}")
    for i, (parameter, field, value) in enumerate(SAYS_NOTHING)])
def test_a_value_that_says_nothing_gives_the_solve_no_entry(load, case, parameter, field) -> None:
    cfg = load(case)
    assert "one" not in getattr(cfg, field)
    assert cfg.model_solve == {"flextool": ["one"]}
    if parameter != "realized_periods":
        assert cfg.realized_periods == {"one": [("p1", "p1")]}


@pytest.mark.parametrize("case", NO_PERIODS)
def test_a_solve_without_a_value_leaves_the_others_their_periods(url, case) -> None:
    """The engine reads the periods of a solve from the frame of all solves.  A value that says nothing, on the solve
    that comes first, must not give that frame its columns: with ``x`` for the positions of an array, ``b`` would have
    the period ``0``."""
    reader = SpineDbReader(url, case)
    frame = reader.parameter("solve", "invest_periods")
    assert (frame.columns, frame.rows()) == (["name", "_array_index", "value"], [("b", 0, "p1")])
    assert _solve_periods(reader, "b", "invest_periods") == ["p1"]
    assert not _solve_periods(reader, "a", "invest_periods")


def test_the_solver_parameters_without_a_value_leave_the_solver_defaults(load) -> None:
    cfg = load("solver")
    assert (cfg.solver_configs, cfg.solver_settings.solvers, cfg.solver_settings.precommand,
            cfg.solver_settings.arguments) == ({}, {}, {}, {})


@pytest.mark.parametrize("case", OF_THE_MODEL)
def test_model_solves_without_a_value_runs_the_only_solve(load, case) -> None:
    cfg = load(case)
    assert cfg.model_solve == {"flextool": ["one"]} and cfg.periods_available == {}


def test_a_null_inside_a_map_is_no_value_for_its_key(load) -> None:
    cfg = load("null in maps")
    assert cfg.solve_period_years_represented == {"one": [("p2", 5.0)]}
    assert cfg.timesets_used_by_solves == {"one": [("p1", "full")]}
    assert cfg.solver_configs["one"].options == {"presolve": "on"}
    assert cfg.stochastic_branches == {"one": [["p1", "real", "t1", "yes", 1.0]]}


def test_the_engine_reads_no_years_for_a_period_with_a_null(url) -> None:
    assert solve_years_represented(SpineDbReader(url, scenario="null in maps")).rows() == [("one", "p2", 5.0)]


def test_a_row_of_a_2d_period_map_without_periods_makes_no_solve(load) -> None:
    cfg = load("2d")
    assert cfg.model_solve == {"flextool": ["one_a"]}
    assert cfg.realized_periods == {"one_a": [("a", "p1")]}


@pytest.mark.parametrize("case", ["inner absent", "inner null", "inner empty"])
def test_a_contained_solve_without_period_timeset_is_named_as_the_user_named_it(url, tmp_path, case) -> None:
    with pytest.raises(FlexToolConfigError, match=r"^solve 'inner' has no period_timeset\. .*contains_solves of 'outer'"):
        FlexToolRunner(input_db_url=url, scenario_name=case, work_folder=tmp_path)


def test_a_scenario_without_alternatives_is_refused_by_name_of_the_problem(load) -> None:
    with pytest.raises(FlexToolConfigError, match="^No alternatives in the scenario, i.e. empty scenario.$"):
        load("empty")
