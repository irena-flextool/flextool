"""An import of a workbook with items that the database refuses: they are listed with their cells, and the rest is written only
when the user says so; else the database stays byte for byte as it was, also one that the import would have emptied.

The workbook (by hand; the schema's node_type has no choice ``ballance``, and node no parameter ``penalty_upp``):

    sheet node_c    A alternative  B entity  D node_type  E penalty_up  F penalty_upp
    row 4           base           west      balance      5             1
    row 5           base           east      ballance     6             2
    row 6           (empty)        north                  7

refuses four items: E6, whose row names no alternative; F4 and F5, one line for the column; D5.  The rest is ``west`` with a type
and a penalty and ``east`` with a penalty (3 values), 3 entities, 1 alternative and no scenario."""
from __future__ import annotations

import io
import sqlite3
import subprocess
import sys
from pathlib import Path

import openpyxl
import pytest

from flextool._child_python import child_env
from flextool.cli import cmd_read_self_describing_tabular_input, cmd_read_tabular_input
from flextool.input_writer import AddEntity, InputWriteError, Refusal, Rest, write_input
from flextool.process_inputs import refused_items, workbook_import
from flextool.process_inputs.refused_items import EXIT_REFUSED, of_output
from flextool.process_inputs.read_self_describing_excel import Cell
from flextool.process_inputs.write_old_flextool_to_db import _version
from flextool.update_flextool import FLEXTOOL_DB_VERSION
from flextool.update_flextool.db_handle import open_database_mapping
from flextool.update_flextool.frozen import freeze
from tests.db_utils import database_rows, new_db

LISTED = [
    "The database refuses 4 items of the workbook:",
    "  - sheet 'node_c', cell E6: node 'north', parameter 'penalty_up': the row names no alternative",
    "  - sheet 'node_c', cells F4 to F5: node has no parameter 'penalty_upp' (did you mean 'penalty_up'?) (2 items)",
    "  - sheet 'node_c', cell D5: node 'east', parameter 'node_type' (alternative 'base'): 'ballance' is not in the list of "
    "node_type: balance, balance_within_period, commodity",
    "The rest that can be written: 3 values, 3 entities, 1 alternative and 0 scenarios.",
]
HEAD = [("navigate", None, "description"), (None, None, "data type", "string", "float", "float"),
        ("alternative", "entity: node", "parameter", "node_type", "penalty_up", "penalty_upp")]
ODD = [("base", "west", None, "balance", 5, 1), ("base", "east", None, "ballance", 6, 2), (None, "north", None, None, 7)]
#: What the rest makes of any database: ``(class, byname, parameter, alternative)``.
REST = {("node", ("west",), "node_type", "base"): ("str", b'"balance"'), ("node", ("west",), "penalty_up", "base"): ("float", b"5.0"),
        ("node", ("east",), "penalty_up", "base"): ("float", b"6.0")}
QUESTION = "Write the rest, without the refused items?  Otherwise nothing is written. [y/N] "


def workbook(path: Path, rows: list[tuple], *, version: int = FLEXTOOL_DB_VERSION, head: list[tuple] = HEAD, **others: list[tuple]) -> Path:
    """A workbook with the sheet node_c, and *others*: the lines of each sheet, its head included."""
    book = openpyxl.Workbook()
    front = book.active
    front.title = "navigate"
    front["F15"], front["G15"] = "FlexTool DB version:", version
    sheet = book.create_sheet("node_c")
    for line in (*head, *rows):
        sheet.append(line)
    for name, lines in others.items():
        sheet = book.create_sheet(name)
        for line in lines:
            sheet.append(line)
    book.save(path)
    return path


@pytest.fixture
def filled(tmp_path) -> Path:
    path = tmp_path / "filled.sqlite"
    new_db(path, entities=[("node", "old"), ("node", "west")], alternatives=["before", "base"], parameter_values=[
        ("node", "old", "penalty_up", 9.0, "before"), ("node", "west", "penalty_up", 9.0, "base")])
    return path


class _Terminal(io.StringIO):
    def isatty(self) -> bool:
        return True


def run(monkeypatch, main, *argv: object, answer: str | None = None) -> object:
    """The exit code of the command; *answer* is typed at a terminal, without one there is no terminal."""
    monkeypatch.setattr(sys, "argv", ["import", *map(str, argv)])
    monkeypatch.setattr(sys, "stdin", io.StringIO("") if answer is None else _Terminal(answer + "\n"))
    monkeypatch.setattr(sys.stdout, "isatty", lambda: answer is not None, raising=False)
    try:
        main()
    except SystemExit as exit_:
        return exit_.code
    return 0


def commits(path: Path) -> int:
    connection = sqlite3.connect(path)
    try:
        return connection.execute('SELECT count(*) FROM "commit"').fetchone()[0]
    finally:
        connection.close()


def test_without_a_terminal_nothing_is_written_and_the_cells_are_named(tmp_path, filled, monkeypatch, capsys):
    book, before = workbook(tmp_path / "odd.xlsx", ODD), filled.read_bytes()
    assert run(monkeypatch, cmd_read_self_describing_tabular_input.main, book, f"sqlite:///{filled}") == EXIT_REFUSED == 3
    told = capsys.readouterr().err.splitlines()
    assert of_output(told) == LISTED
    assert told[-1] == ("Nothing was written. Correct the workbook and import it again, or give --skip-refused to write the rest "
                        "without them.")
    assert filled.read_bytes() == before


@pytest.mark.parametrize("answer", ["", "n", "what"])
def test_every_answer_but_yes_writes_nothing(tmp_path, filled, monkeypatch, capsys, answer):
    book, before = workbook(tmp_path / "odd.xlsx", ODD), filled.read_bytes()
    assert run(monkeypatch, cmd_read_self_describing_tabular_input.main, book, f"sqlite:///{filled}", answer=answer) == EXIT_REFUSED
    told = capsys.readouterr()
    assert QUESTION in told.out
    assert told.err == "Nothing was written.\n"         # (the list is on the screen already)
    assert filled.read_bytes() == before


@pytest.mark.parametrize(("options", "answer"), [((), "y"), ((), "Yes"), (("--skip-refused",), None)])
def test_the_rest_is_written_in_one_commit(tmp_path, filled, monkeypatch, options, answer):
    book, before = workbook(tmp_path / "odd.xlsx", ODD), commits(filled)
    assert run(monkeypatch, cmd_read_self_describing_tabular_input.main, book, f"sqlite:///{filled}", *options, answer=answer) == 0
    rows = database_rows(filled)
    assert rows["values"] == REST
    assert list(rows["alternatives"]) == ["base"]
    assert {byname for cls, byname in rows["entities"] if cls == "node"} == {("west",), ("east",), ("north",)}
    assert commits(filled) == before + 1


def test_nothing_is_asked_when_nothing_is_refused(tmp_path, filled, monkeypatch, capsys):
    book = workbook(tmp_path / "good.xlsx", [("base", "west", None, "balance", 5)])
    assert run(monkeypatch, cmd_read_self_describing_tabular_input.main, book, f"sqlite:///{filled}", answer="n") == 0
    assert QUESTION not in capsys.readouterr().out


def test_no_question_when_nothing_would_be_left(tmp_path, filled, monkeypatch, capsys):
    book = workbook(tmp_path / "none.xlsx", [(None, "west")], head=[
        ("navigate", None, "description"), (None, None, "data type", "float"), ("alternative", "entity: nod", "parameter", "penalty_up")])
    assert run(monkeypatch, cmd_read_self_describing_tabular_input.main, book, f"sqlite:///{filled}", answer="y") == EXIT_REFUSED
    told = capsys.readouterr()
    assert QUESTION not in told.out
    assert "  - sheet 'node_c', cell B4: nod 'west': there is no class 'nod' (did you mean 'node'?)" in told.err.splitlines()
    assert told.err.splitlines()[-1] == "Nothing was written. Correct the workbook and import it again."


def test_no_purge_keeps_what_the_database_has(tmp_path, filled, monkeypatch, caplog):
    book = workbook(tmp_path / "odd.xlsx", ODD)
    assert run(monkeypatch, cmd_read_self_describing_tabular_input.main, book, f"sqlite:///{filled}", "--no-purge", "--skip-refused") == 0
    nine = ("float", b"9.0")
    assert database_rows(filled)["values"] == {
        **REST, ("node", ("west",), "penalty_up", "base"): nine, ("node", ("old",), "penalty_up", "before"): nine}
    assert ("The database already has node 'west', parameter 'penalty_up' (alternative 'base'): kept, the workbook's is not imported."
            ) in caplog.messages


def test_the_import_of_any_workbook_does_the_same(tmp_path, filled, monkeypatch, capsys):
    """Its import is a child process, which has no terminal here."""
    book, before = workbook(tmp_path / "odd.xlsx", ODD), filled.read_bytes()
    argv = f"sqlite:///{filled}", "--tabular-file-path", book
    assert run(monkeypatch, cmd_read_tabular_input.main, *argv) == EXIT_REFUSED
    assert capsys.readouterr().err == "filled.sqlite was not changed.\n"
    assert filled.read_bytes() == before
    assert run(monkeypatch, cmd_read_tabular_input.main, *argv, "--skip-refused") == 0
    assert database_rows(filled)["values"] == REST


def test_an_older_workbook_is_written_at_its_version_and_upgraded(tmp_path, monkeypatch):
    target = tmp_path / "new.sqlite"
    argv = f"sqlite:///{target}", "--tabular-file-path", workbook(tmp_path / "old.xlsx", ODD, version=89)
    assert run(monkeypatch, cmd_read_tabular_input.main, *argv) == EXIT_REFUSED
    assert not target.exists()
    assert run(monkeypatch, cmd_read_tabular_input.main, *argv, "--skip-refused") == 0
    values = database_rows(target)["values"]
    assert values["node", ("east",), "penalty_up", "base"] == ("float", b"6.0")
    assert ("node", ("east",), "node_type", "base") not in values


DIRECT = cmd_read_self_describing_tabular_input.main


def _head(cls: str, parameter: str) -> list[tuple]:
    """The first lines of a sheet of one parameter of a class."""
    return [("navigate", None, "description"), (None, None, "data type", "float"), ("alternative", f"entity: {cls}", "parameter", parameter)]


def test_the_rest_is_written_beside_a_class_that_the_database_lacks(tmp_path, filled, monkeypatch):
    book = workbook(tmp_path / "class.xlsx", [("base", "west", None, "balance", 5)], nod_c=[*_head("nod", "penalty_up"), ("base", "x", None, 1)])
    assert run(monkeypatch, DIRECT, book, f"sqlite:///{filled}", answer="y") == 0
    rows = database_rows(filled)
    assert rows["values"] == {key: value for key, value in REST.items() if key[1] == ("west",)}
    assert not [entity for entity in rows["entities"] if entity[0] == "nod"]


def test_a_frozen_database_is_refused(tmp_path, filled, monkeypatch):
    freeze(filled, "pub")
    book, before = workbook(tmp_path / "good.xlsx", [("base", "west", None, "balance", 5)]), filled.read_bytes()
    for options in ((), ("--no-purge",), ("--new-target",)):
        said = run(monkeypatch, DIRECT, book, f"sqlite:///{filled}", *options)
        assert str(said).startswith("filled.sqlite is frozen ('pub'")
        assert "flextool-freeze" in said
    assert filled.read_bytes() == before


def test_a_target_that_is_no_database_is_told_without_a_traceback(tmp_path, monkeypatch):
    book, missing, text = workbook(tmp_path / "good.xlsx", [("base", "west")]), tmp_path / "missing.sqlite", tmp_path / "text.sqlite"
    text.write_text("no database, but long enough to be read as the head of one " * 20, encoding="utf-8")
    assert run(monkeypatch, DIRECT, book, f"sqlite:///{missing}") == f"Could not open '{missing}': the database file does not exist."
    assert not missing.exists()
    assert run(monkeypatch, DIRECT, book, f"sqlite:///{text}") == "text.sqlite could not be read (file is not a database).  It was not changed."


@pytest.mark.parametrize("lock", ["EXCLUSIVE", "IMMEDIATE"])
def test_a_database_in_use_is_named_after_the_wait(tmp_path, filled, monkeypatch, lock):
    """A program that only prepares to write (immediate) lets the import read, which then waits before its own change."""
    monkeypatch.setattr(workbook_import, "WAIT_S", 0.3)
    monkeypatch.setattr("flextool.process_inputs.write_self_describing_to_db.write_input", _short_wait)
    book = workbook(tmp_path / "good.xlsx", [("base", "west", None, "balance", 5)])
    holder = sqlite3.connect(filled, isolation_level=None)
    try:
        holder.execute(f"BEGIN {lock}")
        said = run(monkeypatch, DIRECT, book, f"sqlite:///{filled}")
    finally:
        holder.close()
    assert str(said).startswith("filled.sqlite is in use by another program (waited 0.3 s): close it")


def test_the_import_of_a_2x_workbook_names_a_database_in_use_too(filled, monkeypatch):
    monkeypatch.setattr(_version, "WAIT_S", 0.3)
    holder = sqlite3.connect(filled, isolation_level=None)
    try:
        holder.execute("BEGIN IMMEDIATE")
        with pytest.raises(ValueError, match=r"^filled.sqlite is in use by another program \(waited 0.3 s\)"):
            _version._db_version(f"sqlite:///{filled}")
    finally:
        holder.close()


def _short_wait(*args, **options):
    return write_input(*args, **options, wait=0.3)


_UP, _DOWN = (f"node 'west', parameter 'penalty_{way}' (alternative 'base'): the sheet gives it another value in cell " for way in ("up", "down"))


@pytest.mark.parametrize(("rows", "fault", "written"), [
    ([(5, None), (7, 3)], f"cell D4: {_UP}D5", {"penalty_down": b"3.0"}),
    ([(5, 1), (5, 2), (5, 1)], f"cell E4: {_DOWN}E5", {"penalty_up": b"5.0"}),
    ([(5, None), (5.0, None), (None, 3)], None, {"penalty_up": b"5.0", "penalty_down": b"3.0"}),
], ids=["differ", "one of two", "the same"])
def test_a_constant_that_a_sheet_gives_two_values(tmp_path, filled, monkeypatch, capsys, rows, fault, written):
    head = [("navigate", None, "description"), (None, None, "data type", "float", "float"),
            ("alternative", "entity: node", "parameter", "penalty_up", "penalty_down")]
    book = workbook(tmp_path / "twice.xlsx", [("base", "west", None, *row) for row in rows], head=head)
    assert run(monkeypatch, DIRECT, book, f"sqlite:///{filled}", "--skip-refused") == 0
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("  - ")]
    assert lines == ([] if fault is None else [f"  - sheet 'node_c', {fault}"])
    assert {key[2]: value for key, (_type, value) in database_rows(filled)["values"].items()} == written


_WITH_ACTIVITY = [("navigate", None, "description"), (None, None, "data type", None, "float"),
                  ("alternative", "entity: node", "parameter", "entity existence", "penalty_up")]
_ACTIVITY = "cell D4: the activity of node 'west' (alternative 'base'): the sheet gives it another value in cell "


@pytest.mark.parametrize(("given", "fault", "written"), [
    (["TRUE", "FALSE"], f"{_ACTIVITY}D5", {}),
    (["FALSE", "FALSE", "TRUE"], f"{_ACTIVITY}D6", {}),
    (["FALSE", None, "FALSE"], None, {("node", ("west",), "base"): False}),
], ids=["differ", "the third", "the same"])
def test_an_activity_that_a_sheet_gives_two_values(tmp_path, filled, monkeypatch, capsys, given, fault, written):
    """The value of the same rows is written; the database says nothing of an activity that is refused."""
    book = workbook(tmp_path / "twice.xlsx", [("base", "west", None, active, 5) for active in given], head=_WITH_ACTIVITY)
    assert run(monkeypatch, DIRECT, book, f"sqlite:///{filled}", "--skip-refused") == 0
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("  - ")]
    assert lines == ([] if fault is None else [f"  - sheet 'node_c', {fault}"])
    rows = database_rows(filled)
    assert rows["values"] == {("node", ("west",), "penalty_up", "base"): ("float", b"5.0")}
    assert rows["activity"] == written


def test_an_activity_on_two_sheets_counts_as_the_first_gives_it(tmp_path, filled, monkeypatch):
    book = workbook(tmp_path / "two.xlsx", [("base", "west", None, "FALSE", 5)], head=_WITH_ACTIVITY,
                    node_p=[*_WITH_ACTIVITY, ("base", "west", None, "TRUE", 5)])
    assert run(monkeypatch, DIRECT, book, f"sqlite:///{filled}") == 0
    assert database_rows(filled)["activity"] == {("node", ("west",), "base"): False}


def test_a_constant_on_two_sheets_counts_as_the_first_gives_it(tmp_path, filled, monkeypatch):
    """As in workbooks of older versions."""
    book = workbook(tmp_path / "two.xlsx", [("base", "west", None, None, 5)], node_p=[*_head("node", "penalty_up"), ("base", "west", None, 7)])
    assert run(monkeypatch, DIRECT, book, f"sqlite:///{filled}") == 0
    assert database_rows(filled)["values"] == {("node", ("west",), "penalty_up", "base"): ("float", b"5.0")}


def test_another_order_of_alternatives_that_is_kept_is_told(tmp_path, monkeypatch, caplog):
    path = tmp_path / "order.sqlite"
    new_db(path, alternatives=["base", "a", "b"], scenarios=["s"],
           scenario_alternatives=[("s", "base", "a"), ("s", "a", "b"), ("s", "b")])
    book = workbook(tmp_path / "order.xlsx", [], scenario=[
        ("navigate", "Scenario names"), (None, "s"), ("base_alternative", "base"), ("alternative_1", "b"), ("alternative_2", "a")])
    assert run(monkeypatch, DIRECT, book, f"sqlite:///{path}", "--no-purge") == 0
    assert [stack for _text, stack in database_rows(path)["scenarios"].values()] == [("base", "a", "b")]
    assert "The database already has the scenario 's' with another order of alternatives: kept, the workbook's is not imported." in caplog.messages


# -- the list: every item is in it ---------------------------------------------------------------------------


def test_the_cells_of_one_fault_are_all_named(tmp_path, filled, monkeypatch, capsys):
    """Three rows without an alternative, of which one has two values: each of the four cells is on the line."""
    head = [HEAD[0], (None, None, "data type", "string", "float"), ("alternative", "entity: node", "parameter", "node_type", "penalty_up")]
    rows = [(None, "a", None, "balance", None), ("base", "b", None, None, 1), (None, "c", None, "balance", None), (None, "d", None, "balance", 2)]
    book = workbook(tmp_path / "gaps.xlsx", rows, head=head)
    assert run(monkeypatch, DIRECT, book, f"sqlite:///{filled}") == EXIT_REFUSED
    lines = capsys.readouterr().err.splitlines()
    assert lines[:2] == ["The database refuses 4 items of the workbook:",
                         "  - sheet 'node_c', cells D4, D6 to D7, E7: the row names no alternative (4 items)"]


def test_what_goes_with_a_refused_item_is_named_by_its_cell(tmp_path, monkeypatch, capsys):
    """The units west and old have names that nodes have, in a database whose classes share their names: their values go with them."""
    own = tmp_path / "own.sqlite"
    new_db(own)
    with open_database_mapping(own) as mapping:
        mapping.add_entity_class(name="place")
        for cls in ("node", "unit"):
            mapping.add_superclass_subclass(superclass_name="place", subclass_name=cls)
        mapping.commit_session("own superclass")
    write_input(own, [AddEntity("node", ("west",)), AddEntity("node", ("old",))], "nodes")
    units = [("navigate", None, "description"), (None, None, "data type", "float", "float"),
             ("alternative", "entity: unit", "parameter", "existing", "lifetime_technical"), ("base", "west", None, 1, 2), ("base", "old", None, 3)]
    book = workbook(tmp_path / "units.xlsx", [("low", "west"), ("low", "old")], unit_c=units)
    assert run(monkeypatch, DIRECT, book, f"sqlite:///{own}", "--no-purge") == EXIT_REFUSED
    share = "and the classes of the superclass 'place' share their names"
    assert capsys.readouterr().err.splitlines()[:7] == [
        "The database refuses 2 items of the workbook:",
        f"  - sheet 'unit_c', cell D4: unit 'west': the name is taken by node 'west', {share}",
        f"  - sheet 'unit_c', cell D5: unit 'old': the name is taken by node 'old', {share}",
        "Left out with them, because they need something that is refused: 3 items:",
        "  - sheet 'unit_c', cells D4, E4: needs unit 'west' (2 items)",
        "  - sheet 'unit_c', cell D5: unit 'old', parameter 'existing' (alternative 'base'): needs unit 'old'",
        "The rest that can be written: 0 values, 0 entities, 1 alternative and 0 scenarios."]


#: 40 nodes, every second one with a wrong type: D4, D6, ... D82, and a parameter that is not there on all: F4 to F83.
MANY = [("base", f"n{at}", None, "balance" if at % 2 else "bad", None, 1) for at in range(80)]


@pytest.mark.parametrize("terminal", [True, False])
def test_a_terminal_shows_a_long_list_shortened_and_a_file_has_it_all(tmp_path, filled, monkeypatch, capsys, terminal):
    book = workbook(tmp_path / "many.xlsx", MANY)
    monkeypatch.setattr(refused_items, "MOST_LINES", 3)
    run(monkeypatch, DIRECT, book, f"sqlite:///{filled}", answer="n" if terminal else None)
    told, file = capsys.readouterr(), tmp_path / "many.refused.txt"
    text = told.out if terminal else told.err
    if not terminal:            # a log, the window's too
        assert not file.exists()
        assert "... and" not in text
    else:
        assert f"The whole list is in {file.resolve()}" in text.splitlines()
        text = file.read_text(encoding="utf-8")
    assert "  - sheet 'node_c', cells " + ", ".join(f"D{row}" for row in range(4, 84, 2)) + ": 'bad' is not in the list" in text
    assert "  - sheet 'node_c', cells F4 to F83: node has no parameter 'penalty_upp'" in text


def test_the_shortened_list_says_how_much_it_leaves_out():
    refused = [Refusal(f"item {at}", fault, Cell("x", row, 3)) for at, (row, fault) in enumerate(
        [(3, "a"), (5, "a"), (7, "a"), (8, "a"), (9, "b"), (10, "c"), (11, "d")])]
    text, shortened = refused_items.listing(InputWriteError("", refused, Rest(1, 2, 0, 0, 1)), 2)
    assert shortened
    assert text.splitlines() == [
        "The database refuses 7 items of the workbook:", "  - sheet 'x', cells D4, D6 and 2 more: a (4 items)", "  - sheet 'x', cell D10: item 4: b",
        "  - ... and 2 more lines", "The rest that can be written: 1 value, 2 entities, 0 alternatives and 0 scenarios; and 1 change of what the database has."]


def test_two_items_of_one_cell_are_told_apart_by_their_names():
    refused = [Refusal(what, "a fault", Cell("x", 3, 3)) for what in ("node 'a'", "node 'b'")]
    assert refused_items.listing(InputWriteError("", refused))[0].splitlines()[1:] == [
        "  - sheet 'x', cell D4: node 'a': a fault", "  - sheet 'x', cell D4: node 'b': a fault"]


# -- exit status and the Basic Console -----------------------------------------------------------------------


def test_the_three_commands_end_with_the_documented_status(tmp_path, filled):
    """3 for refused items, without a terminal; as the console scripts run them."""
    book, before, url = workbook(tmp_path / "odd.xlsx", ODD), filled.read_bytes(), f"sqlite:///{filled.as_posix()}"
    for argv in (["flextool.cli.cmd_read_self_describing_tabular_input", str(book), url],
                 ["flextool.cli.cmd_read_tabular_input", url, "--tabular-file-path", str(book)],
                 ["flextool.cli.cmd_execute_flextool_workflow", url, f"sqlite:///{(tmp_path / 'info.sqlite').as_posix()}", "s",
                  "--tabular-file-path", str(book)]):
        done = subprocess.run([sys.executable, "-m", *argv], env=child_env(), cwd=tmp_path, capture_output=True, encoding="utf-8",
                              stdin=subprocess.DEVNULL)
        assert done.returncode == EXIT_REFUSED, argv[0]
        assert LISTED[1] in done.stderr
        assert "Traceback" not in done.stderr
    assert filled.read_bytes() == before


def test_a_refused_workbook_leaves_the_basic_console_of_toolbox_running(tmp_path, filled):
    """The console runs the file of the command in a Python session, and takes an exception for a failure."""
    book = workbook(tmp_path / "odd.xlsx", ODD)
    argv = ["cmd", f"sqlite:///{filled.as_posix()}", "--tabular-file-path", str(book)]
    file = cmd_read_tabular_input.__file__
    typed = "\n".join([
        f"import sys; sys.argv = {argv!r}",
        f"exec(compile(open({file!r}, encoding='utf-8').read(), 'cmd', 'exec'), {{'__name__': '__main__', '__file__': {file!r}}})",
        "print('still', 'here')", ""])
    done = subprocess.run([sys.executable, "-i", "-q"], input=typed, env=child_env(), cwd=tmp_path, capture_output=True, encoding="utf-8")
    assert "still here" in done.stdout
    assert "RuntimeError: FlexTool Tool failed (exit code 3)." in done.stderr
