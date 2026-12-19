"""Data version 88: a ``within_solve`` solve whose added realization solve kept the units online of the ``_fix_in_uc``
units becomes the two-stage market design of a ``separate_dispatch`` solve (``specs/market_simulation/m5b/spec.md``,
default 1).

A database at 87 (the v86 schema migrated to 87) gets, before step 88, unit ``coal`` ``integer_fix_in_uc`` in ``base``
and these solves, each with ``dispatch_realization_method`` ``within_solve`` in ``base``:

* ``one``: single, a ``realized: yes`` branch → a design (its realization solve kept coal online);
* ``noreal``: single, forecasts only (no realization solve) → unchanged;
* ``roll``: rolling with a ``realized: yes`` branch → a design only in a database with a unit ``delay`` (without
  delays it realized in its own rolls and pinned nothing);
* ``inv``: single with ``invest_periods`` → unchanged; its realization now decides coal's units online again, so the
  step prints coal and names ``inv``;
* ``inner``: single with a ``realized: yes`` branch, contained in ``outer`` → unchanged (no realization solve);
* ``decl``: single with a ``realized: yes`` branch, followed in ``model.solves`` by ``decl_r`` (single, no
  ``stochastic_branches``): ``decl_r`` was its realization solve (it kept coal online) → unchanged, named in the notice;
* ``late``: single, periods p1, p2, realized p1, ``realized: yes`` only at p2 (look-ahead): no realization solve →
  unchanged.

Expected by the rules alone (spec default 1, m5/spec.md defaults 1–3).
"""
from __future__ import annotations

import contextlib
import io
import json
import shutil
from pathlib import Path

import pytest
from spinedb_api import Array, Map, to_database

from flextool.update_flextool.db_handle import open_database_mapping
from flextool.update_flextool.db_migration import migrate_database

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


def _quiet(fn, *args, **kwargs) -> str:
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        fn(*args, **kwargs)
    return out.getvalue()


def _value(db, cls: str, name, parameter: str, alternative: str, parsed) -> None:
    val, typ = to_database(parsed)
    db.add_parameter_value(entity_class_name=cls, entity_byname=(name,) if isinstance(name, str) else name,
                           parameter_definition_name=parameter, alternative_name=alternative, value=val, type=typ)


def _branches(realized: bool, period: str = "p1") -> Map:
    """period → branch → analysis_time t01 → realized → weight."""
    rows = [("f1", "no", 1.0)] + ([("rlz", "yes", 0.0)] if realized else [])
    return Map([period], [Map([b for b, _r, _w in rows],
                            [Map(["t01"], [Map([r], [w], index_name="realized")], index_name="analysis_time")
                             for _b, r, w in rows], index_name="branch")], index_name="period")


def _build(v86_schema_db_url: str, folder: Path, *, delay: bool) -> tuple[Path, str]:
    path = folder / "db.sqlite"
    shutil.copy(Path(v86_schema_db_url.removeprefix("sqlite:///")), path)
    _quiet(migrate_database, str(path), up_to=87, keep_copy=False)
    with open_database_mapping(f"sqlite:///{path}") as db:
        for solve in ("one", "noreal", "roll", "inv", "inner", "outer", "decl", "decl_r", "late"):
            db.add_entity(entity_class_name="solve", name=solve)
        db.add_entity(entity_class_name="model", name="m")
        _value(db, "model", "m", "solves", "base", Array(["decl", "decl_r"]))
        db.add_entity(entity_class_name="unit", name="coal")
        _value(db, "unit", "coal", "startup_method", "base", "integer_fix_in_uc")
        if delay:
            db.add_entity(entity_class_name="unit", name="slow")
            _value(db, "unit", "slow", "delay", "base", 2.0)
        for solve in ("one", "noreal", "roll", "inv", "inner", "decl"):
            _value(db, "solve", solve, "dispatch_realization_method", "base", "within_solve")
            _value(db, "solve", solve, "stochastic_branches", "base", _branches(solve != "noreal"))
            _value(db, "solve", solve, "period_timeset", "base", Map(["p1"], ["ts"], index_name="period"))
            _value(db, "solve", solve, "realized_periods", "base", Array(["p1"]))
            _value(db, "solve", solve, "solve_mode", "base", "rolling_window" if solve == "roll" else "single_solve")
        _value(db, "solve", "roll", "rolling_solve_jump", "base", 24.0)
        _value(db, "solve", "roll", "rolling_solve_horizon", "base", 48.0)
        _value(db, "solve", "inv", "invest_periods", "base", Array(["p1"]))
        _value(db, "solve", "outer", "contains_solves", "base", Array(["inner"]))
        for name, value in (("period_timeset", Map(["p1"], ["ts"], index_name="period")),
                            ("realized_periods", Array(["p1"])), ("solve_mode", "single_solve")):
            _value(db, "solve", "decl_r", name, "base", value)
        _value(db, "solve", "late", "dispatch_realization_method", "base", "within_solve")
        _value(db, "solve", "late", "stochastic_branches", "base", _branches(True, "p2"))
        _value(db, "solve", "late", "period_timeset", "base", Map(["p1", "p2"], ["ts", "ts"], index_name="period"))
        _value(db, "solve", "late", "realized_periods", "base", Array(["p1"]))
        _value(db, "solve", "late", "solve_mode", "base", "single_solve")
        db.commit_session("v87 data")
    return path, _quiet(migrate_database, str(path), keep_copy=False)


@pytest.fixture(scope="module")
def migrated(v86_schema_db_url, tmp_path_factory) -> tuple[Path, str]:
    return _build(v86_schema_db_url, tmp_path_factory.mktemp("v88_ws"), delay=False)


@pytest.fixture(scope="module")
def migrated_with_delay(v86_schema_db_url, tmp_path_factory) -> tuple[Path, str]:
    return _build(v86_schema_db_url, tmp_path_factory.mktemp("v88_ws_delay"), delay=True)


def _values(db, cls: str, name: str) -> dict:
    out = {}
    for pv in db.find_parameter_values(entity_class_name=cls, entity_byname=(name,)):
        value = pv["parsed_value"]
        if isinstance(value, Array):
            value = list(value.values)
        elif isinstance(value, Map) and pv["parameter_definition_name"] != "stochastic_branches":
            value = dict(zip(value.indexes, value.values))
        elif isinstance(value, Map):
            value = "branches"
        out[(pv["parameter_definition_name"], pv["alternative_name"])] = value
    return out


def _solves(path: Path) -> set[str]:
    with open_database_mapping(f"sqlite:///{path}") as db:
        return {e["name"] for e in db.get_items("entity", entity_class_name="solve")}


def test_a_single_solve_with_a_realized_branch_is_a_design(migrated) -> None:
    path, log = migrated
    copied = {("dispatch_realization_method", "base"): "within_solve", ("stochastic_branches", "base"): "branches",
              ("period_timeset", "base"): {"p1": "ts"}, ("realized_periods", "base"): ["p1"],
              ("solve_mode", "base"): "single_solve"}
    with open_database_mapping(f"sqlite:///{path}") as db:
        assert _values(db, "solve", "one") == {
            ("solve_mode", "base"): "market_design", ("market_stages", "base"): ["one_uc", "one_dispatch"],
            ("stochastic_branches", "base"): "branches", ("period_timeset", "base"): {"p1": "ts"},
            ("realized_periods", "base"): ["p1"]}
        assert _values(db, "solve", "one_uc") == {**copied, ("fixes", "base"): {"online": "fix_in_uc"}}
        assert _values(db, "solve", "one_dispatch") == copied
        members = [(e["entity_byname"], ea["alternative_name"], ea["active"])
                   for e in db.get_items("entity", entity_class_name="group__unit")
                   for ea in db.get_items("entity_alternative", entity_class_name="group__unit",
                                          entity_byname=e["entity_byname"])]
        assert members == [(("fix_in_uc", "coal"), "base", True)]
        assert _values(db, "unit", "coal") == {("startup_method", "base"): "integer"}
    assert ("v88: solve one had dispatch_realization_method within_solve and a realization solve that kept the units "
            "online of the _fix_in_uc units; it is now a market design") in log


def test_solves_without_a_pinned_realization_keep_their_values(migrated) -> None:
    """No realization solve (forecasts only, contained in a solve), a rolling solve without delayed units (realized
    in its own rolls) and an investment solve stay as they are."""
    path, log = migrated
    assert _solves(path) == {"one", "one_uc", "one_dispatch", "noreal", "roll", "inv", "inner", "outer", "decl",
                             "decl_r", "late"}
    with open_database_mapping(f"sqlite:///{path}") as db:
        for solve in ("noreal", "roll", "inv", "inner", "decl", "late"):
            values = _values(db, "solve", solve)
            assert values[("dispatch_realization_method", "base")] == "within_solve"
            assert values[("solve_mode", "base")] in ("single_solve", "rolling_window")
    assert "solve roll " not in log and "solve noreal " not in log and "solve inner " not in log


def test_the_notice_names_the_realizations_that_now_decide_the_units_online(migrated) -> None:
    _path, log = migrated
    assert "The realization of the stochastic solves decl, inv (of an investment solve" in log
    assert "  unit coal [base] = integer_fix_in_uc" in log


def test_a_rolling_solve_in_a_model_with_delayed_units_is_a_design(migrated_with_delay) -> None:
    path, log = migrated_with_delay
    with open_database_mapping(f"sqlite:///{path}") as db:
        assert _values(db, "solve", "roll")[("market_stages", "base")] == ["roll_uc", "roll_dispatch"]
        dispatch = _values(db, "solve", "roll_dispatch")
        assert dispatch[("dispatch_realization_method", "base")] == "within_solve"
        assert (dispatch[("rolling_solve_jump", "base")], dispatch[("rolling_solve_horizon", "base")]) == (24.0, 48.0)
        assert _values(db, "solve", "roll_uc")[("fixes", "base")] == {"online": "fix_in_uc"}
    assert "v88: solve roll had dispatch_realization_method within_solve" in log


def test_a_separate_dispatch_solve_with_a_plain_within_solve_alternative_is_named(v86_schema_db_url,
                                                                                  tmp_path) -> None:
    """Rolling, ``separate_dispatch`` in ``base``, ``within_solve`` in ``ws``, no delayed units: the design is in
    ``base`` only, so a scenario where ``ws`` wins still gets ``solve_mode`` ``market_design``: the step names it."""
    path = tmp_path / "db.sqlite"
    shutil.copy(Path(v86_schema_db_url.removeprefix("sqlite:///")), path)
    _quiet(migrate_database, str(path), up_to=87, keep_copy=False)
    with open_database_mapping(f"sqlite:///{path}") as db:
        db.add_alternative(name="ws")
        db.add_entity(entity_class_name="solve", name="rs")
        db.add_entity(entity_class_name="unit", name="coal")
        _value(db, "unit", "coal", "startup_method", "base", "integer_fix_in_uc")
        _value(db, "solve", "rs", "solve_mode", "base", "rolling_window")
        _value(db, "solve", "rs", "dispatch_realization_method", "base", "separate_dispatch")
        _value(db, "solve", "rs", "dispatch_realization_method", "ws", "within_solve")
        _value(db, "solve", "rs", "stochastic_branches", "base", _branches(True))
        _value(db, "solve", "rs", "realized_periods", "base", Array(["p1"]))
        db.commit_session("v87 data")
    log = _quiet(migrate_database, str(path), keep_copy=False)
    with open_database_mapping(f"sqlite:///{path}") as db:
        assert _values(db, "solve", "rs")[("market_stages", "base")] == ["rs_uc", "rs_dispatch"]
        assert ("solve_mode", "ws") not in _values(db, "solve", "rs")
    assert "check solve_mode (the market design is in the alternative of separate_dispatch or within_solve): rs" in log


def test_without_fix_in_uc_units_nothing_becomes_a_design(v86_schema_db_url, tmp_path) -> None:
    """The realization solve kept nothing: the same model, no design and no group."""
    path = tmp_path / "db.sqlite"
    shutil.copy(Path(v86_schema_db_url.removeprefix("sqlite:///")), path)
    _quiet(migrate_database, str(path), up_to=87, keep_copy=False)
    with open_database_mapping(f"sqlite:///{path}") as db:
        db.add_entity(entity_class_name="solve", name="one")
        _value(db, "solve", "one", "dispatch_realization_method", "base", "within_solve")
        _value(db, "solve", "one", "stochastic_branches", "base", _branches(True))
        db.commit_session("v87 data")
    log = _quiet(migrate_database, str(path), keep_copy=False)
    assert _solves(path) == {"one"}
    with open_database_mapping(f"sqlite:///{path}") as db:
        assert not db.get_items("entity", entity_class_name="group")
    assert "market design" not in log


# ---------------------------------------------------------------------------
# End to end: the old within_solve database, upgraded and run
# ---------------------------------------------------------------------------


def _b64(value) -> list:
    import base64

    val, typ = to_database(value)
    return [base64.b64encode(val).decode(), typ]


def _old_single_within_solve(tmp_path: Path) -> Path:
    """``separate_dispatch_noinvest.json`` as a 4.7 database had it with ``within_solve``: the market design of the
    fixture taken back to the solve ``stoch_rd`` (single, ``within_solve``), ``peaker`` ``linear_fix_in_uc``, the
    realized wind 0.9 and the version 87 (the step 88 upgrades it)."""
    data = json.loads((FIXTURES / "separate_dispatch_noinvest.json").read_text(encoding="utf-8"))
    gone = {("solve", "stoch_rd_uc"), ("solve", "stoch_rd_dispatch"), ("group", "fix_in_uc")}
    data["entities"] = [e for e in data["entities"] if (e[0], str(e[1])) not in gone]
    values = []
    for pv in data["parameter_values"]:
        cls, name, parameter = pv[0], str(pv[1]), pv[2]
        if (cls, name) in gone or (cls, name, parameter) in {("solve", "stoch_rd", "market_stages"),
                                                              ("solve", "stoch_rd", "solve_mode")}:
            continue
        if (cls, name, parameter) == ("unit", "peaker", "startup_method"):
            pv = [*pv[:3], _b64("linear_fix_in_uc"), pv[4]]
        if (cls, name, parameter) == ("profile", "wprof", "profile"):
            # the realized branch rlz: wind 0.9 (the forecasts high 0.8, low 0.0 as in the fixture)
            rlz = Map(["t0001"], [Map(["t0001", "t0002", "t0003"], [0.9, 0.9, 0.9])])
            branches = {"rlz": rlz,
                        "high": Map(["t0001"], [Map(["t0001", "t0002", "t0003"], [0.8, 0.8, 0.8])]),
                        "low": Map(["t0001"], [Map(["t0001", "t0002", "t0003"], [0.0, 0.0, 0.0])])}
            pv = [*pv[:3], _b64(Map(list(branches), list(branches.values()))), pv[4]]
        values.append(pv)
    values += [["solve", "stoch_rd", "solve_mode", _b64("single_solve"), "init"],
               ["solve", "stoch_rd", "dispatch_realization_method", _b64("within_solve"), "init"]]
    data["parameter_values"] = values
    data["parameter_value_lists"].append(["startup_methods", _b64("linear_fix_in_uc")])
    data["parameter_definitions"] = [
        [*d[:2], _b64(87.0), *d[3:]] if (d[0], d[1]) == ("model", "version") else d
        for d in data["parameter_definitions"]]
    path = tmp_path / "old.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


@pytest.mark.solver
def test_the_upgraded_single_within_solve_keeps_the_committed_units_online(tmp_path, monkeypatch) -> None:
    """Wind 100 MW (high 0.8, low 0.0, realized 0.9), demand 100, peaker 2 × 50 MW (min load 0.5, 10 CUR/MWh, linear
    units online), 3 steps of 2 920 h.  The stochastic stage ties the peaker's units online v over the 3 steps: low
    needs v = 2, so high runs ≥ 50 MW: (50 + 100) · 10 / 2 · 8 760 = 6 570 000.  The realization keeps v = 2 (min
    load 50 MW of the 90 MW wind's 10 MW need): 50 · 10 · 8 760 = 4 380 000 — the objectives of the 4.7 run (the
    solve and its realization solve).  Re-deciding v (0.2, 10 MW) would give 876 000."""
    monkeypatch.setenv("FLEXTOOL_AUTOSCALE_STRICT", "1")
    from flextool.engine import run_chain_from_db
    from tests.db_utils import json_to_db

    url = json_to_db(_old_single_within_solve(tmp_path), tmp_path / "db.sqlite")
    log = _quiet(migrate_database, url)
    assert "v88: solve stoch_rd had dispatch_realization_method within_solve" in log
    work = tmp_path / "work"
    work.mkdir()
    steps = run_chain_from_db(url, "separate_dispatch_noinvest", work_folder=work, warm=False, keep_solutions=True)
    assert {n: float(s.obj) for n, s in steps.items()} == pytest.approx(
        {"stoch_rd_uc_roll_0": 6_570_000.0, "stoch_rd_dispatch_roll_0": 4_380_000.0}, rel=1e-9)
