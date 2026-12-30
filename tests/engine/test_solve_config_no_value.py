"""A solve, model or market parameter whose value says nothing is read as no value.

``docs/excel_interface.md`` offers ``(null)`` and ``(empty)`` to cancel the value of a lower alternative.  A null, an
empty map or array and a null inside a map must therefore load as the same model without that value.  The expected
fields below are written from the tiny model (``_tiny_model_db``): one solve ``one`` on period ``p1``, timeset
``full``.
"""
from __future__ import annotations

import pytest
import spinedb_api as api

from flextool.engine.input._db_loader import FlexToolRunner
from flextool.engine.input._param_shapes import solve_years_represented
from flextool.engine.input._solve_config import SolveConfig
from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.engine.input._spinedb_reader import SpineDbReader
from flextool.engine.preprocess.params._derived._periods import _solve_periods
from tests.db_utils import new_db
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


def _load(folder, solves: dict[str, dict], **kwargs) -> SolveConfig:
    return SolveConfig.load_from_db_url(T.build_db(folder, solves, **kwargs), T.SCENARIO)


@pytest.mark.parametrize(("parameter", "field", "value"), [
    *((p, f, None) for p, f in {**MAPS, **ARRAYS, **SCALARS}.items()),
    *((p, f, EMPTY_MAP) for p, f in MAPS.items()),
    *((p, f, EMPTY_ARRAY) for p, f in ARRAYS.items()),
    # A 2-D period map with nothing in it splits no solve.
    ("invest_periods", "invest_periods", api.Map(["a", "b"], [EMPTY_MAP, EMPTY_MAP], index_name="solve")),
    ("years_represented", "solve_period_years_represented", api.Map(["p1"], [None], index_name="period")),
])
def test_a_value_that_says_nothing_gives_the_solve_no_entry(tmp_path, parameter, field, value) -> None:
    cfg = _load(tmp_path, {"one": T.dispatch_solve(**{parameter: value})})
    assert "one" not in getattr(cfg, field)
    assert cfg.model_solve == {"flextool": ["one"]}
    if parameter != "realized_periods":
        assert cfg.realized_periods == {"one": [("p1", "p1")]}


@pytest.mark.parametrize("nothing", [api.Map([], [], index_type=str), EMPTY_MAP, api.Map(["p1"], [None]), EMPTY_ARRAY],
                         ids=["unnamed empty map", "named empty map", "unnamed map of a null", "empty array"])
def test_a_solve_without_a_value_leaves_the_others_their_periods(tmp_path, nothing) -> None:
    """The engine reads the periods of a solve from the frame of all solves.  A value that says nothing, on the solve
    that comes first, must not give that frame its columns: with ``x`` for the positions of an array, ``b`` would have
    the period ``0``."""
    url = T.build_db(tmp_path, {"a": T.dispatch_solve(invest_periods=nothing),
                                "b": T.dispatch_solve(invest_periods=api.Array(["p1"]))}, model_solves=["a", "b"])
    reader = SpineDbReader(url, T.SCENARIO)
    frame = reader.parameter("solve", "invest_periods")
    assert (frame.columns, frame.rows()) == (["name", "_array_index", "value"], [("b", 0, "p1")])
    assert _solve_periods(reader, "b", "invest_periods") == ["p1"]
    assert not _solve_periods(reader, "a", "invest_periods")


def test_the_solver_parameters_without_a_value_leave_the_solver_defaults(tmp_path) -> None:
    cfg = _load(tmp_path, {"one": T.dispatch_solve(solver=None, solver_mip_gap=None, solver_precommand=None,
                                                   solver_arguments=EMPTY_MAP)})
    assert (cfg.solver_configs, cfg.solver_settings.solvers, cfg.solver_settings.precommand,
            cfg.solver_settings.arguments) == ({}, {}, {}, {})


@pytest.mark.parametrize("value", [None, EMPTY_ARRAY])
def test_model_solves_without_a_value_runs_the_only_solve(tmp_path, value) -> None:
    url = T.build_db(tmp_path, {"one": T.dispatch_solve()}, model_solves=["one"])
    _overwrite(url, [("model", "flextool", "solves", value), ("model", "flextool", "periods_available", value)])
    cfg = SolveConfig.load_from_db_url(url, T.SCENARIO)
    assert cfg.model_solve == {"flextool": ["one"]} and cfg.periods_available == {}


def _overwrite(url: str, values: list[tuple]) -> None:
    """Give these values in an alternative above the model's own."""
    from flextool.update_flextool.db_handle import open_database_mapping

    with open_database_mapping(url) as db:
        _count, errors = api.import_data(
            db, alternatives=[("top", "")], scenario_alternatives=[(T.SCENARIO, "top", None)],
            parameter_values=[(*value, "top") for value in values])
        assert not errors, errors
        db.commit_session("values of a higher alternative")


def test_a_null_inside_a_map_is_no_value_for_its_key(tmp_path) -> None:
    def branches(p2_weight):
        return api.Map(["p1", "p2"], [
            api.Map(["real"], [api.Map(["t1"], [T.tmap({"yes": 1.0}, "realized")])], index_name="branch"),
            api.Map(["wet"], [api.Map(["t1"], [T.tmap({"no": p2_weight}, "realized")])], index_name="branch"),
        ], index_name="period")

    cfg = _load(tmp_path, {"one": T.dispatch_solve(
        dispatch_realization_method="within_solve",
        years_represented=api.Map(["p1", "p2", "p3"], [None, 5.0, None], index_name="period"),
        period_timeset=api.Map(["p1", "p2"], ["full", None], index_name="period"),
        solver_arguments=api.Map(["threads", "presolve"], [None, "on"], index_name="option"),
        stochastic_branches=branches(None))})
    assert cfg.solve_period_years_represented == {"one": [("p2", 5.0)]}
    assert cfg.timesets_used_by_solves == {"one": [("p1", "full")]}
    assert cfg.solver_configs["one"].options == {"presolve": "on"}
    assert cfg.stochastic_branches == {"one": [["p1", "real", "t1", "yes", 1.0]]}


def test_the_engine_reads_no_years_for_a_period_with_a_null(tmp_path) -> None:
    url = T.build_db(tmp_path, {"one": T.dispatch_solve(
        years_represented=api.Map(["p1", "p2"], [None, 5.0], index_name="period"))})
    assert solve_years_represented(SpineDbReader(url, scenario=T.SCENARIO)).rows() == [("one", "p2", 5.0)]


def test_a_row_of_a_2d_period_map_without_periods_makes_no_solve(tmp_path) -> None:
    # Rows a (p1), b (empty) and c (null): one solve, one_a.
    split = api.Map(["a", "b", "c"], [T.tmap({"p1": 1.0}, "period"), EMPTY_MAP, None], index_name="solve")
    cfg = _load(tmp_path, {"one": T.dispatch_solve(realized_periods=split)})
    assert cfg.model_solve == {"flextool": ["one_a"]}
    assert cfg.realized_periods == {"one_a": [("a", "p1")]}


def test_an_empty_fixes_map_fixes_nothing_and_a_null_is_no_value(tmp_path) -> None:
    # The one empty value with a meaning of its own (the description of solve.fixes).
    cfg = _load(tmp_path, {"one": T.dispatch_solve(fixes=EMPTY_MAP), "two": T.dispatch_solve(fixes=None)})
    assert cfg.fixes == {"one": {}}


@pytest.mark.parametrize("value", ["absent", None, EMPTY_MAP])
def test_a_contained_solve_without_period_timeset_is_named_as_the_user_named_it(tmp_path, value) -> None:
    inner = T.dispatch_solve(period_timeset=value)
    if value == "absent":
        del inner["period_timeset"]
    url = T.build_db(tmp_path, {"outer": T.dispatch_solve(contains_solves=T.arr(["inner"])), "inner": inner},
                     model_solves=["outer"])
    with pytest.raises(FlexToolConfigError, match=r"^solve 'inner' has no period_timeset\. .*contains_solves of 'outer'"):
        FlexToolRunner(input_db_url=url, scenario_name=T.SCENARIO, work_folder=tmp_path)


def test_a_scenario_without_alternatives_is_refused_by_name_of_the_problem(tmp_path) -> None:
    url = new_db(tmp_path / "empty.sqlite", scenarios=[("s", False, "")])
    with pytest.raises(FlexToolConfigError, match="^No alternatives in the scenario, i.e. empty scenario.$"):
        SolveConfig.load_from_db_url(url, "s")
