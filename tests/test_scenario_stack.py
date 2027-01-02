"""Tests of :mod:`flextool.representative_periods.scenario_stack`: the place of a selection among the alternatives of a scenario.

The database is built once, on a copy of the session's schema database; each test gets a copy.
"""

from __future__ import annotations

import logging
import shutil
import sys
from pathlib import Path

import pytest

from flextool._errors import FlexToolConfigError
from flextool.input_data import MapValue, load_input
from flextool.input_writer import (
    AddAlternative,
    AddEntity,
    Change,
    SetScenario,
    SetValue,
    write_input,
)
from flextool.representative_periods import preprocess
from flextool.representative_periods.scenario_stack import (
    dedup_alternative_name,
    place_on_top,
)
from tests.db_utils import database_rows
from tests.engine.representative_periods.test_netload_iterate import _build_iter_db

INVEST = ["invest"]


def _periods_of(alternative: str, timeset: str | None = None, solve: str = "invest") -> SetValue:
    """The solve gets the *timeset* (that of the alternative's own name) in the *alternative*."""
    return SetValue("solve", (solve,), "period_timeset", alternative, MapValue("x", "str", ["y1"], [timeset or alternative]))


def _selection(alternative: str) -> list[Change]:
    """What the tools write into the *alternative*."""
    weights = MapValue("base_period", "str", ["t1"], [MapValue("representative_period", "str", ["t1"], [1.0])])
    return [AddAlternative(alternative), AddEntity("timeset", (alternative,)),
            SetValue("timeset", (alternative,), "representative_period_weights", alternative, weights), _periods_of(alternative)]


@pytest.fixture(scope="module")
def stack_db(schema_db_url: str, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The scenario ``s`` has the selection ``rp`` below: another selection, a user's periods of another solve, a user's margins, and
    ``rp_solves``.  ``t`` has it below a user's periods of the investment solve, ``u`` below a user's weights of its timeset."""
    path = tmp_path_factory.mktemp("stack") / "stack.sqlite"
    shutil.copy(schema_db_url.removeprefix("sqlite:///"), path)
    write_input(path, [
        AddAlternative("base"), *(AddEntity("solve", (name,)) for name in ("invest", "dispatch")), AddEntity("node", ("n",)),
        *_selection("rp"), *_selection("rp2"), *(AddAlternative(name) for name in ("full", "margins", "rp_solves", "mine", "weights", "x")),
        _periods_of("full", "whole", "dispatch"), SetValue("node", ("n",), "energy_margin_adder", "margins", 1.0),
        _periods_of("mine", "whole"), SetValue("timeset", ("rp",), "timeline", "weights", "tl"),
        SetScenario("s", ["base", "rp", "rp2", "full", "margins", "rp_solves"]), SetScenario("t", ["base", "rp", "mine"]),
        SetScenario("u", ["base", "rp", "weights"]), SetScenario("without", ["base", "mine"])], "fixture", extensions=["complex_solves"])
    return path


@pytest.fixture
def db(stack_db: Path, tmp_path: Path) -> Path:
    return Path(shutil.copy(stack_db, tmp_path / "stack.sqlite"))


def _placed(db: Path, scenario: str, alternative: str, new_scenario: str | None = None) -> tuple[str, ...]:
    """The alternatives of the scenario that got the selection *alternative*."""
    scenarios = load_input(db, alternatives="all", parameters="names", classes=[]).whole.scenarios
    write_input(db, [place_on_top(str(db), scenarios, scenario, alternative, INVEST, wait=1, new_scenario=new_scenario)], "place")
    return database_rows(db)["scenarios"][new_scenario or scenario][1]


def test_dedup_alternative_name():
    # Free base name is returned unchanged.
    assert dedup_alternative_name("lt_rp_40rp_54h", set()) == "lt_rp_40rp_54h"
    # First collision → _2; then _3, skipping already-taken suffixes.
    assert (
        dedup_alternative_name("lt_rp_40rp_54h", {"lt_rp_40rp_54h"})
        == "lt_rp_40rp_54h_2"
    )
    assert (
        dedup_alternative_name(
            "lt_rp_40rp_54h", {"lt_rp_40rp_54h", "lt_rp_40rp_54h_2"}
        )
        == "lt_rp_40rp_54h_3"
    )


def test_a_selection_in_the_scenario_goes_on_top_below_its_solves_only(db):
    placed = ("base", "rp2", "full", "margins", "rp", "rp_solves")
    assert _placed(db, "s", "rp") == placed
    assert _placed(db, "s", "rp") == placed


def test_a_new_alternative_goes_on_top_of_the_users(db):
    assert _placed(db, "without", "rp") == ("base", "mine", "rp")


@pytest.mark.parametrize("scenario, names", [("t", "'mine' (solve invest: period_timeset)"), ("u", "'weights' (timeset rp: timeline)")])
@pytest.mark.parametrize("copy", [None, "copy"])
def test_what_the_user_set_above_the_selection_is_not_overruled(db, scenario, names, copy):
    with pytest.raises(FlexToolConfigError) as error:
        _placed(db, scenario, "rp", copy)
    assert names in str(error.value) and f"Scenario '{scenario}'" in str(error.value)


def test_a_copy_has_the_selection_on_top_and_the_scenario_stays(db):
    before = database_rows(db)["scenarios"]["s"]
    copied = ("base", "rp2", "full", "margins", "rp_solves", "rp")
    assert _placed(db, "s", "rp", "copy") == copied
    assert database_rows(db)["scenarios"]["s"] == before
    assert _placed(db, "s", "rp", "copy")[:4] == copied[:4]         # (again: the same scenario)
    assert _placed(db, "s", "x", "with x") == (*before[1], "x")


def test_a_scenario_that_is_no_copy_is_not_changed(db):
    with pytest.raises(FlexToolConfigError, match="There is a scenario 'without' already"):
        _placed(db, "s", "rp", "without")


# -- the command -----------------------------------------------------------------------------------------------


def _select(monkeypatch, url: str, *options: str) -> None:
    monkeypatch.setattr(sys, "argv", ["preprocess", url, "base", "2", "2", *options])
    preprocess.main()


def test_the_command_writes_the_selection_and_its_place_in_one_commit(tmp_path, monkeypatch):
    url, path = _build_iter_db(tmp_path / "m.sqlite"), tmp_path / "m.sqlite"
    _select(monkeypatch, url, "--alternative-name", "a", "--add-to-scenario")
    _select(monkeypatch, url, "--alternative-name", "b", "--add-to-scenario")
    _select(monkeypatch, url, "--alternative-name", "a", "--add-to-scenario")
    _select(monkeypatch, url, "--new-scenario", "copy")             # (the default name)
    rows = database_rows(path)
    assert {name: stack for name, (_, stack) in rows["scenarios"].items()} == {
        "base": ("base", "b", "a"), "copy": ("base", "b", "a", "hull_2rp_2h")}


def test_a_refused_place_leaves_no_selection_behind(tmp_path, monkeypatch, capsys):
    url, path = _build_iter_db(tmp_path / "m.sqlite"), tmp_path / "m.sqlite"
    write_input(path, [SetScenario("other", ("base",)), AddAlternative("more"), SetScenario("taken", ("base", "more"))], "scenarios")
    before = database_rows(path)
    with pytest.raises(SystemExit):
        _select(monkeypatch, url, "--alternative-name", "a", "--new-scenario", "taken")
    assert "There is a scenario 'taken' already" in capsys.readouterr().err
    assert database_rows(path) == before


def test_the_command_warns_of_other_scenarios_and_of_a_hidden_selection(tmp_path, monkeypatch, caplog):
    url, path = _build_iter_db(tmp_path / "m.sqlite"), tmp_path / "m.sqlite"
    for name in "ab":
        _select(monkeypatch, url, "--alternative-name", name, "--add-to-scenario")
    write_input(path, [SetScenario("other", ("base", "a"))], "another scenario")
    assert not caplog.records
    with caplog.at_level(logging.WARNING):
        _select(monkeypatch, url, "--alternative-name", "a")
    shared, hidden = [record.getMessage() for record in caplog.records]
    assert "other scenarios" in shared and shared.count("other.") == 1
    assert "'base'" in hidden and "'b'" in hidden and "--add-to-scenario" in hidden
    assert database_rows(path)["scenarios"]["base"][1] == ("base", "a", "b")
