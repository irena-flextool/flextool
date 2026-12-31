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
import sys
from pathlib import Path

import openpyxl
import pytest

from flextool.cli import cmd_read_self_describing_tabular_input, cmd_read_tabular_input
from flextool.process_inputs.refused_items import EXIT_REFUSED, of_output
from flextool.update_flextool import FLEXTOOL_DB_VERSION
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


def workbook(path: Path, rows: list[tuple], *, version: int = FLEXTOOL_DB_VERSION, head: list[tuple] = HEAD) -> Path:
    book = openpyxl.Workbook()
    front = book.active
    front.title = "navigate"
    front["F15"], front["G15"] = "FlexTool DB version:", version
    sheet = book.create_sheet("node_c")
    for line in (*head, *rows):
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


def test_the_import_of_any_workbook_does_the_same(tmp_path, filled, monkeypatch):
    """Its import is a child process, which has no terminal here."""
    book, before = workbook(tmp_path / "odd.xlsx", ODD), filled.read_bytes()
    argv = f"sqlite:///{filled}", "--tabular-file-path", book
    assert run(monkeypatch, cmd_read_tabular_input.main, *argv) == "filled.sqlite was not changed."
    assert filled.read_bytes() == before
    assert run(monkeypatch, cmd_read_tabular_input.main, *argv, "--skip-refused") == 0
    assert database_rows(filled)["values"] == REST


def test_an_older_workbook_is_written_at_its_version_and_upgraded(tmp_path, monkeypatch):
    target = tmp_path / "new.sqlite"
    argv = f"sqlite:///{target}", "--tabular-file-path", workbook(tmp_path / "old.xlsx", ODD, version=89)
    assert run(monkeypatch, cmd_read_tabular_input.main, *argv) == "new.sqlite was not changed."
    assert not target.exists()
    assert run(monkeypatch, cmd_read_tabular_input.main, *argv, "--skip-refused") == 0
    values = database_rows(target)["values"]
    assert values["node", ("east",), "penalty_up", "base"] == ("float", b"6.0")
    assert ("node", ("east",), "node_type", "base") not in values
