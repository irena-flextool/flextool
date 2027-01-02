"""``tools/message_snapshot.py`` as a gate: it sees a changed text, a lost warning, a swapped order, a changed value and
another exception in what a run says; it masks folders, times and memory and nothing else; an accepted difference is
accepted once and reported when it is gone; the tally names what no case reached.
"""
from __future__ import annotations

import dataclasses
import importlib.util
import json
import logging
import os
import subprocess
import sys
from pathlib import Path

import pytest

from flextool import run_warnings
from flextool._errors import FlexToolConfigError
from flextool.update_flextool.db_handle import open_database_mapping
from tests.db_utils import FIXTURES, new_db, plain, stored_values

pytestmark = pytest.mark.dev_tools

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def tool():
    """The tool, loaded by path (``tools/`` is on ``sys.path`` for its own modules)."""
    key = "_message_snapshot_for_tests"
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, REPO / "tools" / "message_snapshot.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[key] = mod
        spec.loader.exec_module(mod)
    return sys.modules[key]


# -- the mask -----------------------------------------------------------------------------------------------------


def test_the_mask_takes_folders_times_and_memory_and_nothing_else(tool, tmp_path: Path) -> None:
    mask = tool.Mask({"<work>": tmp_path / "run", "<input>": tmp_path})
    assert mask(f"read {tmp_path / 'run' / 'a.opt'}") == "read <work>" + os.sep + "a.opt"
    assert mask(f"sqlite:///{(tmp_path / 'in.sqlite').as_posix()}?x=1") == "sqlite:///<input>/in.sqlite?x=1"
    # rows as the phase progress table writes them, with small, large and missing figures
    rows = ["Inputs prepared            1.23s (+0.12) |   544 MB (-5) |  16.9 GB (-0.01) |          0 MB (+0)",
            "Inputs prepared 10000s (+10000) |     2.1 GB (+512 kB) |                - |                -"]
    assert {mask(row) for row in rows} == {"Inputs prepared <time> | <memory> | <memory> | <memory>"}
    assert mask("Run start      0.01s (-) |  230 MB (+230) |  30 GB (+30) | 1 GB (+1)").startswith("Run start <time> |")
    # figures that are input data stay
    for text in ("rolling_solve_horizon (12 h) is shorter than rolling_solve_jump (24 h)", "a limit of 5 MB (+1)",
                 "node 'n' 1.23s (+0.12)", "period 2020-01-01 12:00"):
        assert mask(text) == text


# -- faults -------------------------------------------------------------------------------------------------------


def _say(tool, tmp_path: Path, messages) -> str:
    """The record of the function *messages*."""
    recorder = tool.Recorder(tool.Mask({"<tmp>": tmp_path}))
    run_warnings.start_run()
    with recorder.recording():
        messages()
    return recorder.text()


def test_a_record_holds_each_message_with_its_parts_in_order(tool, tmp_path: Path) -> None:
    def messages() -> None:
        logging.getLogger("flextool.any").info("two\nlines")
        logging.getLogger("flextool.any").debug("not shown")
        run_warnings.warn_grouped("W-0319", ["b", "a"], method="m", details={"b": "why"})
        print("printed")
        run_warnings.warn_grouped("W-0319", ["a"], solve="s", method="m")
        run_warnings.warn_grouped("W-0319", ["a"], solve="s", method="m")

    line = run_warnings.format_line("W-0319", ["b", "a"], method="m")
    one = run_warnings.format_line("W-0319", ["a"], solve="s", method="m")
    assert _say(tool, tmp_path, messages) == (
        "[log INFO] two\n    | lines\n"
        f'[note W-0319] {line}\n    names: ["b", "a"]\n    value method: "m"\n    detail: "b: why"\n'
        "[print] printed\n"
        f'[note W-0319] {one}\n    names: ["a"]\n    solve: "s"\n    value method: "m"\n'
        '[note W-0319] (no line)\n    names: ["a"]\n    solve: "s"\n    value method: "m"\n')


@pytest.fixture(scope="module")
def run_of(tool, tmp_path_factory):
    """``run_of()``: the record of a run of the scenario ``coal`` of ``tests.json`` up to the first LP.  The plant has a
    negative *existing* capacity (W-0223), two nodes nothing is connected to (W-0301)."""
    folder = tmp_path_factory.mktemp("message_snapshot")
    count = iter(range(100))

    def record(existing: float = -5.0) -> str:
        path = folder / f"input{existing:g}.sqlite"
        url = f"sqlite:///{path.as_posix()}"
        if not path.exists():
            names = ["loose_a", "loose_b"]
            new_db(path, FIXTURES / "tests.json",
                   entities=[("node", name, None) for name in names],
                   entity_alternatives=[("node", (name,), "coal", True) for name in names],
                   parameter_values=[*(("node", (name,), "node_type", "balance", "coal") for name in names),
                                     ("unit", ("coal_plant",), "existing", existing, "coal")])
        # one name in every record: the two databases differ in the value only
        return tool.record_run(url, "coal", folder / f"run{next(count)}").text().replace(path.name, "input.sqlite")

    return record


@pytest.fixture(scope="module")
def unchanged(run_of) -> str:
    return run_of()


def _codes(record: str) -> list[str]:
    return [line.split("]")[0].split()[-1] for line in record.splitlines() if line.startswith(("[warning ", "[note "))]


def _compare(tool, tmp_path: Path, base: str, new: str, accepted=()) -> tuple[int, str]:
    """``compare`` of two snapshots that hold one case, whose ``plain`` records are *base* and *new*."""
    for name, text in (("base", base), ("new", new)):
        folder = tmp_path / name / "case"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / tool.LOG_FILE).write_text("", encoding="utf-8")
        (folder / "plain.txt").write_text(text, encoding="utf-8", newline="\n")
        (folder / "toolbox.txt").write_text("[end] the same\n", encoding="utf-8", newline="\n")
    said: list[str] = []
    code = tool.compare_folders(tmp_path / "base", tmp_path / "new", list(accepted), say=said.append)
    return code, "\n".join(said)


def test_two_runs_of_one_model_say_the_same(tool, run_of, unchanged: str, tmp_path: Path) -> None:
    assert _codes(unchanged) == ["W-0223", "W-0301"]
    assert unchanged.endswith("[end] the first LP build, of solve y2020_2day_dispatch\n")
    assert run_of() == unchanged
    code, said = _compare(tool, tmp_path, unchanged, unchanged)
    assert code == 0 and "2 identical, 0 accepted, 0 different, 0 missing" in said


def test_a_changed_text_is_seen(tool, run_of, unchanged: str, tmp_path: Path, monkeypatch) -> None:
    spec = run_warnings.WARNINGS["W-0301"]
    monkeypatch.setitem(run_warnings.WARNINGS, "W-0301",
                        dataclasses.replace(spec, message=spec.message.replace("nothing", "Nothing")))
    code, said = _compare(tool, tmp_path, unchanged, run_of())
    assert code == 1 and "DIFFERENT  case/plain" in said
    assert "    +[warning W-0301] Warning: node has no units, connections or inflow; it does Nothing" in said


def test_a_lost_warning_is_seen(tool, run_of, unchanged: str, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("flextool.input_derivation._validators.warn_node_connections", lambda db: None)
    new = run_of()
    assert _codes(new) == ["W-0223"]
    code, said = _compare(tool, tmp_path, unchanged, new)
    assert code == 1 and "    -[warning W-0301]" in said


def test_a_swapped_order_is_seen(tool, run_of, unchanged: str, tmp_path: Path, monkeypatch) -> None:
    from flextool.input_derivation import _validators

    sanity, connections = _validators.validate_basic_sanity, _validators.warn_node_connections
    given: list = []
    monkeypatch.setattr(_validators, "validate_basic_sanity", lambda *facts: given.extend(facts))
    monkeypatch.setattr(_validators, "warn_node_connections", lambda db: (connections(db), sanity(*given)))
    new = run_of()
    assert _codes(new) == ["W-0301", "W-0223"]
    assert sorted(new.splitlines()) == sorted(unchanged.splitlines())
    assert _compare(tool, tmp_path, unchanged, new)[0] == 1


def test_a_changed_value_is_seen(tool, run_of, unchanged: str, tmp_path: Path) -> None:
    code, said = _compare(tool, tmp_path, unchanged, run_of(-5.5))
    assert code == 1
    assert [line[4:] for line in said.splitlines() if line.startswith(("    -", "    +"))] == [
        """-    detail: "coal_plant: existing = -5 (alternative 'coal')\"""",
        """+    detail: "coal_plant: existing = -5.5 (alternative 'coal')\""""]


def test_another_exception_with_the_same_text_is_seen(tool, run_of, tmp_path: Path, monkeypatch) -> None:
    def fails_with(kind):
        def check(db):
            raise kind("no such node\nsecond line")
        monkeypatch.setattr("flextool.input_derivation._validators.warn_node_connections", check)
        return run_of()

    base, new = fails_with(FlexToolConfigError), fails_with(ValueError)
    error = "[error flextool._errors.FlexToolConfigError] no such node\n    | second line\n"
    assert base.endswith(error)
    code, said = _compare(tool, tmp_path, base, new)
    assert code == 1 and "    +[error builtins.ValueError] no such node" in said


# -- the comparison -----------------------------------------------------------------------------------------------


_MOVED = """[log ERROR] stopped
    with a._old.AnError: "no node"
[error a._old.AnError] no such node
    | [error a._old.AnError] as a text
[end] x
"""


def test_an_exception_class_that_only_moved_is_no_difference(tool, tmp_path: Path) -> None:
    new = _MOVED.replace("with a._old.", "with b.").replace("\n[error a._old.", "\n[error b.")
    code, said = _compare(tool, tmp_path, _MOVED, new)
    assert code == 0 and "2 identical, 0 accepted, 0 different" in said


@pytest.mark.parametrize("old, new", [
    ("[error a._old.AnError] no such", "[error b.Another] no such"),
    ("with a._old.AnError", "with b.Another"),
    ("[error a._old.AnError] no such node", "[error b.AnError] no such unit"),
    ("| [error a._old.AnError]", "| [error b.AnError]"),            # a line of the message's own text
    ("[end] x", "[end] y")])
def test_a_moved_exception_class_hides_no_other_difference(tool, tmp_path: Path, old: str, new: str) -> None:
    """Every class of the new record has moved, and one line differs otherwise too: the diff has that line only, in full."""
    moved = _MOVED.replace(old, new).replace("with a._old.", "with b.").replace("\n[error a._old.", "\n[error b.")
    code, said = _compare(tool, tmp_path, _MOVED, moved)
    changed = [line[4:] for line in said.splitlines() if line.startswith(("    -", "    +"))]
    assert code == 1 and len(changed) == 2
    assert old in changed[0] and new in changed[1]


def test_a_case_on_one_side_only_is_a_difference(tool, tmp_path: Path) -> None:
    _compare(tool, tmp_path, "[end] x\n", "[end] x\n")
    (tmp_path / "new" / "case" / "toolbox.txt").unlink()
    said: list[str] = []
    assert tool.compare_folders(tmp_path / "base", tmp_path / "new", [], say=said.append) == 1
    assert "MISSING in new: case/toolbox" in said
    (tmp_path / "none").mkdir()
    assert tool.compare_folders(tmp_path / "none", tmp_path / "none", [], say=said.append) == 1


_ACCEPTED = """
[[accepted]]
reason = "the version is checked first"
cases = ["ca*/plain"]
removed = ["[error *.ValueError] period [p] 5 *"]
added = ["[error *.FlexToolConfigError] version 5"]
"""


def test_an_accepted_difference_is_accepted_line_by_line(tool, tmp_path: Path) -> None:
    file = tmp_path / "accepted.toml"
    file.write_text(_ACCEPTED, encoding="utf-8")
    base, new = "[log INFO] a\n[error x.ValueError] period [p] 5 is odd\n", "[log INFO] a\n[error x.FlexToolConfigError] version 5\n"
    assert _compare(tool, tmp_path, base, new)[0] == 1
    code, said = _compare(tool, tmp_path, base, new, tool.load_accepted(file))
    assert code == 0 and "accepted   case/plain" in said
    # one more changed line is not covered by the entry
    code, said = _compare(tool, tmp_path, base, new.replace("INFO] a", "INFO] b"), tool.load_accepted(file))
    assert code == 1 and "DIFFERENT  case/plain" in said


def test_an_accepted_difference_that_is_gone_is_reported(tool, tmp_path: Path) -> None:
    file = tmp_path / "accepted.toml"
    file.write_text(_ACCEPTED, encoding="utf-8")
    code, said = _compare(tool, tmp_path, "[end] x\n", "[end] x\n", tool.load_accepted(file))
    assert code == 1 and said.count("ACCEPTED DIFFERENCE NOT FOUND") == 2
    # a comparison without the entry's cases says nothing of it
    file.write_text(_ACCEPTED.replace("ca*/plain", "other/plain"), encoding="utf-8")
    assert _compare(tool, tmp_path, "[end] x\n", "[end] x\n", tool.load_accepted(file))[0] == 0


def test_an_accepted_difference_needs_a_reason(tool, tmp_path: Path) -> None:
    file = tmp_path / "accepted.toml"
    file.write_text(_ACCEPTED.replace("the version is checked first", " "), encoding="utf-8")
    with pytest.raises(ValueError, match="needs a reason and cases"):
        tool.load_accepted(file)


# -- the tally ----------------------------------------------------------------------------------------------------

_MODULE = '''"""W-0001 in a docstring is no code."""


def check(x):
    """raise nothing here"""
    if x:
        raise ValueError(
            f"{x} is a bad value")
    warn("W-0002")


def guard(x):
    if x:
        raise KeyError(x)
'''


def test_the_tally_names_what_was_not_reached(tool) -> None:
    file = "flextool/engine/input/_x.py"

    def tally(codes, lines, *reasons) -> tuple[int, str]:
        said: list[str] = []
        code = tool.tally({file: _MODULE}, codes, {file: lines}, [
            tool.Reason(why, [tool.Pattern(site)]) for why, site in reasons], say=said.append)
        return code, "\n".join(said)

    code, said = tally({"W-0002"}, {6, 7})
    assert code == 1
    assert "warning codes: 1 of 1 reached" in said and "raise statements: 1 of 2 reached" in said
    assert "message texts: 0 of 1 reached" in said          # line 8, the text's own line
    assert f"NO REASON GIVEN: {file}::guard line 14: raise KeyError(x)" in said
    assert tally({"W-0002"}, {7}, ("a guard of the caller", "*::guard"))[0] == 0
    code, said = tally(set(), {7, 14}, ("a guard of the caller", "*::guard"))
    assert code == 1 and "NO REASON GIVEN: W-0002" in said and "REASON NOT NEEDED: *::guard" in said


# -- the cases and the command line -------------------------------------------------------------------------------


def test_an_error_case_becomes_the_database_it_describes(tool, tmp_path: Path) -> None:
    """Values replace those of the fixture (no merging of maps), ``steps`` are written out, removed values and entities
    are gone, and the case's scenario is its chain."""
    path = tmp_path / "input.sqlite"
    new_db(path, FIXTURES / "tests.json")
    tool.corpus.write_error_case(path, {
        "name": "c", "base": "tests.json", "chain": ["init", "coal", "c"], "remove_entities": [["profile", "wind_profile"]],
        "remove": [["unit", "coal_plant", "existing", "coal"]],
        "rows": [["node", "west", "inflow", {"type": "map", "value": {
                     "index_type": "str", "index_name": "time", "steps": "t0009..t0011", "data": [1.0, 2.0, 3.0]}}, "west"],
                 ["node", "west", "penalty_up", None]],
        "sql": ["UPDATE alternative SET description = 'x' WHERE name = 'c'"]})
    url = f"sqlite:///{path.as_posix()}"
    values = {key: plain(value) for key, value in stored_values(url).items()}
    assert values["node", ("west",), "inflow", "west"] == ("time", (("t0009", 1.0), ("t0010", 2.0), ("t0011", 3.0)))
    assert values["node", ("west",), "penalty_up", "c"] is None
    assert ("unit", ("coal_plant",), "existing", "coal") not in values
    with open_database_mapping(url) as db:
        assert "wind_profile" not in {e["name"] for e in db.find_entities(entity_class_name="profile")}
        chain = sorted(db.get_items("scenario_alternative", scenario_name="c"), key=lambda row: row["rank"])
        assert [row["alternative_name"] for row in chain] == ["init", "coal", "c"]
    with pytest.raises(RuntimeError, match="changed nothing"):
        tool.corpus.write_error_case(path, {"name": "d", "chain": ["init", "d"], "sql": [
            "UPDATE alternative SET description = 'x' WHERE name = 'none'"]})


def test_the_fast_cases_are_error_cases_and_every_case_has_its_folder(tool) -> None:
    cases = tool.select("", fast=False)        # raises when two cases share a folder name
    assert {"tests.base", "lp.dc_n_1"} <= {c.name for c in cases}
    fast = tool.select("", fast=True)
    assert fast and all(c.name.startswith("err.") for c in fast)
    with pytest.raises(ValueError, match="no such case: err.none"):
        tool.select("err.none", fast=False)


@pytest.mark.nightly_heavy
def test_a_snapshot_runs_its_own_checkout_from_any_folder(tool, tmp_path: Path) -> None:
    """A snapshot by the command line, without ``PYTHONPATH`` and with a setting of the caller's that a run would show,
    records what a run in this process says, with either URL; the worker says which ``flextool`` it ran."""
    out = tmp_path / "out"
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"} | {"FLEXTOOL_MEMORY_VERBOSE": "1"}
    proc = subprocess.run([sys.executable, str(REPO / "tools" / "message_snapshot.py"), "snapshot", str(out),
                           "--cases", "tests.coal"], env=env, cwd=str(tmp_path), capture_output=True, text=True,
                          encoding="utf-8")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    case = out / "tests.coal"
    assert f"flextool package: {(REPO / 'flextool').resolve()}" in (case / tool.LOG_FILE).read_text(encoding="utf-8")
    url = new_db(tmp_path / "input.sqlite", FIXTURES / "tests.json")
    here = tool.record_run(url, "coal", tmp_path / "here").text()
    assert "[end] the first LP build" in here
    assert {form: (case / f"{form}.txt").read_text(encoding="utf-8") for form in tool.FORMS} == dict.fromkeys(tool.FORMS, here)
    record = json.loads((out / "provenance.json").read_text(encoding="utf-8"))
    assert record["selection"] == "tests.coal" and list(record["cases"]) == ["tests.coal"]
