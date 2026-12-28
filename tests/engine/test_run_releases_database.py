"""A FlexTool run leaves no open handle to its input database or to the databases it writes.

Windows cannot delete or replace a file that is still open, so a database a run left open cannot be swapped or
removed by the caller after an in-process run (WinError 32).  ``with DatabaseMapping(...)`` closes only the
session; the engine keeps the SQLite file open until it is disposed.  Right after the run each test replaces the
databases, which only Windows refuses for an open one, and lists the process's open files under the test folder where
``/proc`` has them (Linux).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

from tests.db_utils import new_db

pytestmark = pytest.mark.solver

FIXTURE = Path(__file__).resolve().parent.parent / "fixtures" / "stoch_two_period.json"


def _open_files_under(folder: Path) -> list[str]:
    """The files under *folder* that this process has open; none where the system has no ``/proc``."""
    out = []
    listed = Path("/proc/self/fd")
    for fd in listed.iterdir() if listed.is_dir() else ():
        try:
            target = os.readlink(fd)
        except OSError:
            continue
        if target.startswith(str(folder)):
            out.append(target)
    return out


def _assert_released(folder: Path, *databases: str) -> None:
    assert _open_files_under(folder) == []
    for name in databases:
        new = folder / f"new_{name}"
        new.write_bytes(b"another file")
        os.replace(new, folder / name)
        assert (folder / name).read_bytes() == b"another file"


@pytest.fixture
def input_db(tmp_path) -> str:
    url = new_db(tmp_path / "input.sqlite", FIXTURE)
    assert _open_files_under(tmp_path) == [], "building the input database"
    return url


@pytest.mark.parametrize("scenario", [pytest.param("det", marks=pytest.mark.platform), "stoch"])
def test_run_chain_from_db_releases_input_database(input_db, test_solver_config_dir, tmp_path, scenario) -> None:
    from flextool.engine import run_chain_from_db

    run_chain_from_db(
        input_db_url=input_db, scenario_name=scenario, work_folder=tmp_path / "work",
        solver_config_dir=test_solver_config_dir, warm=False,
    )
    _assert_released(tmp_path, "input.sqlite")


def test_cli_run_releases_all_databases(input_db, tmp_path, monkeypatch) -> None:
    # The in-process command line run: input database, output-info database and the spinedb results database.
    from flextool.cli import cmd_run_flextool

    monkeypatch.setattr(sys, "argv", [
        "cmd_run_flextool", input_db, f"sqlite:///{tmp_path / 'info.sqlite'}",
        "--scenario-name", "det", "--output-location", str(tmp_path / "out"), "--work-folder", str(tmp_path / "work"),
        "--write-methods", "csv", "spinedb", "--results-db-url", f"sqlite:///{tmp_path / 'results.sqlite'}",
    ])
    try:
        cmd_run_flextool.main()
    except SystemExit as exc:
        assert exc.code in (None, 0)
    assert (tmp_path / "info.sqlite").is_file() and (tmp_path / "results.sqlite").is_file()
    _assert_released(tmp_path, "input.sqlite", "info.sqlite", "results.sqlite")
