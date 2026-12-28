"""Behaviour-change notices: printed only with the database's marker, each entity once per run, naming the
version (or the not-yet-published release) and how to silence it."""
from __future__ import annotations

import dataclasses
import json
from types import SimpleNamespace

import polars as pl
import pytest
from polar_high import Param

from flextool.engine import _behaviour_changes as bc
from flextool.update_flextool import install_info

CHANGE = "storage_default_fix_nothing"


@pytest.fixture(autouse=True)
def _clean_run():
    yield
    bc.start_run(None)


def test_no_marker_no_notice(capsys) -> None:
    bc.start_run({})
    assert not bc.notice(CHANGE, "storage nodes", ["a"])
    assert capsys.readouterr().out == ""


def test_each_entity_once_per_run(coded_log) -> None:
    bc.start_run({CHANGE: "77"})
    assert bc.notice(CHANGE, "storage nodes", ["a", "b"])
    assert not bc.notice(CHANGE, "storage nodes", ["b", "a"])  # a later roll of the same run
    assert bc.notice(CHANGE, "storage nodes", ["b", "c"])
    out = coded_log()
    assert [ln for ln in out.splitlines() if ln.startswith("Note: ")] == [
        "Note: changed in 4.2.0: storage starts free by default (fix_nothing) (2 cases, e.g. 'a') [W-0600]",
        "Note: changed in 4.2.0: storage starts free by default (fix_nothing) ('c') [W-0600]"]
    notices = [ln for ln in out.splitlines() if ln.startswith("W-0600 Behaviour changed in FlexTool 4.2.0")]
    assert len(notices) == 2
    assert "Affected storage nodes: a, b." in notices[0] and "Affected storage nodes: c." in notices[1]
    bc.start_run({CHANGE: "77"})  # a new run announces again
    assert bc.notice(CHANGE, "storage nodes", ["a"])


def test_every_database_change_has_a_note_code() -> None:
    """The run notices are coded notes whose documentation is the change's summary (one text for the console note,
    the GUI / assistant and the warnings page)."""
    from flextool.run_warnings import WARNINGS
    for change in bc.BEHAVIOUR_CHANGES.values():
        if change.id == "gui_solver_defaults":
            assert change.code is None
            continue
        spec = WARNINGS[change.code]
        assert spec.severity == "note" and spec.body.startswith(change.summary) and change.silence in spec.body


def test_text_names_version_and_silence(monkeypatch) -> None:
    change = dataclasses.replace(bc.BEHAVIOUR_CHANGES[CHANGE], since=None, published=None)
    monkeypatch.setitem(bc.BEHAVIOUR_CHANGES, CHANGE, change)
    monkeypatch.setattr(install_info, "flextool_version", lambda: "4.1.1")
    text = bc.notice_text(CHANGE, "storage nodes", ["a"])
    assert text.startswith("Behaviour changed in the FlexTool release after 4.1.1 (not yet published): ")
    assert text.endswith(change.silence)
    released = dataclasses.replace(change, since="4.2.0", published="1.12.2026")
    monkeypatch.setitem(bc.BEHAVIOUR_CHANGES, CHANGE, released)
    assert bc.notice_text(CHANGE, "storage nodes", ["a"]).startswith(
        "Behaviour changed in FlexTool 4.2.0 (published 1.12.2026): ")


def test_marker_json() -> None:
    bc.start_run({"storage_fix_method_rewritten": '{"since": 77, "rewrites": [["n", "A", "fix_start", "x"]]}',
                  CHANGE: "77"})
    assert bc.marker_json("storage_fix_method_rewritten")["rewrites"] == [["n", "A", "fix_start", "x"]]
    assert bc.marker_json(CHANGE) == {}


def test_display_text_puts_each_notice_in_its_own_paragraph() -> None:
    first = bc.notice_parts(CHANGE, "storage nodes", ["a", "b"], "Detail sentence.")
    second = bc.notice_parts("gui_solver_defaults", "projects", ["p"])
    change = bc.BEHAVIOUR_CHANGES[CHANGE]
    assert first[1:] == ["Affected storage nodes: a, b.", "Detail sentence.", change.silence]
    assert first[0].endswith(change.summary)
    # The printed line is unchanged: the items joined by spaces.
    assert bc.notice_text(CHANGE, "storage nodes", ["a", "b"], "Detail sentence.") == " ".join(first)
    text = bc.display_text([first, second])
    assert text.split("\n\n") == ["\n".join(first), "\n".join(second)]
    assert text.count("\n\n") == 1 and "Affected projects: p." in text.split("\n\n")[1].splitlines()


@pytest.mark.parametrize(("starts", "named"), [({"battery": 0.1}, "ev"), ({}, None)])
def test_the_storages_that_the_new_default_frees_are_named(coded_log, starts, named) -> None:
    """The database was upgraded from the default fix_start.  battery has a method of its own, ev has none.  With a
    start value on battery the old default fixed ev at 0 and the new one does not: ev is named.  With no start value
    anywhere the old default did nothing: no line.  A rewritten method is named where the storage is in the solve."""
    from flextool.engine.preprocess.params._direct._entities import _storage_behaviour_notices

    methods = pl.DataFrame({"name": ["battery"], "value": ["fix_start"]})
    source = SimpleNamespace(parameter_explicit=lambda _cls, _name: methods)
    start = Param(("n",), pl.LazyFrame({"n": list(starts), "value": list(starts.values())})) if starts else None
    data = SimpleNamespace(nodeState=pl.DataFrame({"n": ["battery", "ev"]}), p_state_start=start)
    bc.start_run({CHANGE: "77", "storage_fix_method_rewritten": json.dumps({"since": 77, "rewrites": [
        ["battery", "base", "default fix_start", "fix_start"], ["gone", "base", "fix_end", "fix_nothing"]]})})
    _storage_behaviour_notices(source, data)
    lines = coded_log.notices()
    assert len(lines) == (2 if named else 1), lines
    if named:
        assert f"storage nodes: {named}." in lines[0]
    assert "battery (alternative base: default fix_start -> fix_start)" in lines[-1] and "gone" not in lines[-1]


def test_zero_cost_notice_detail_lists_fresh_entities_only(coded_log, monkeypatch) -> None:
    """A later solve of the run that adds one entity lists only that entity's periods, not those of the entities
    an earlier solve announced."""
    from flextool.engine.preprocess.params import _derived

    found = {"invest_cost": {"g": ["p2020"]}, "net_salvage_value": {}}
    monkeypatch.setattr(_derived._invest_apply, "_zero_cost_pairs", lambda _s, _p, cost, _c, _online=None: dict(found[cost]))
    bc.start_run({"invest_without_cost_offered": "79"})
    _derived.zero_cost_invest_notice(None, None, None)
    found["invest_cost"] = {"g": ["p2020", "p2025"], "h": ["p2025"]}
    _derived.zero_cost_invest_notice(None, None, None)
    lines = coded_log.notices()
    assert len(lines) == 2, lines
    assert "(entity, periods): g (p2020)." in lines[0]
    assert "(entity, periods): h (p2025)." in lines[1] and "g (p2020" not in lines[1], lines[1]
