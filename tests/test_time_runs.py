"""``flextool-time-runs``: phase split of ``timings.csv`` and one real timed run."""
from __future__ import annotations

import csv
import io
import os
import sqlite3
import subprocess
import sys
from contextlib import closing, redirect_stdout
from pathlib import Path

import pytest

from flextool.cli.cmd_time_runs import db_scenarios, main, phase_seconds
from tests.db_utils import leave_unfinished_commit, new_db
from tests.update_flextool._rerun import restamp_file

_HEADER = ["phase", "subphase", "solve", "roll_index", "seconds", "started_at_iso", "cumulative_s"]


def _rows(*rows: tuple[str, str, float]) -> list[dict[str, str]]:
    # cumulative_s is deliberately nonsense: the split must not read it.
    return [dict(zip(_HEADER, (p, s, "", "", f"{sec}", "", "999"))) for p, s, sec in rows]


def test_phase_split_from_whitelisted_rows() -> None:
    """Hand-summed buckets; ``warm_used`` (a 1.0 flag) and ``handoff_part`` (inside ``handoff``) are not added."""
    rows = _rows(
        ("imports", "engine", 0.4), ("imports", "outputs", 0.1),
        ("read_input", "", 0.5),
        ("preprocessing_global", "", 0.01),
        ("roll_setup", "", 0.02), ("roll_setup", "", 0.03),
        ("per_iter", "preprocessing", 0.1), ("per_iter", "preprocessing", 0.2),
        ("per_iter", "lp_build", 0.3), ("per_iter", "lp_build", 0.4),
        ("per_iter", "solve", 0.05), ("per_iter", "solve", 0.15),
        ("per_iter", "warm_used", 0.0), ("per_iter", "warm_used", 1.0),
        ("handoff_part", "write_outputs_for_solve", 0.25), ("handoff_part", "write_outputs_for_solve", 0.25),
        ("per_iter", "handoff", 0.3), ("per_iter", "handoff", 0.3),
        ("all_solves", "", 3.0),
        ("write_outputs", "Read configuration files", 0.2),
        ("write_outputs", "Computed plot plans", 0.4),
        ("write_outputs", "Plotted figures", 0.6),
        ("write_outputs", "total", 1.5),
        ("total", "", 4.6),
    )
    got = phase_seconds(rows, wall_s=6.0)
    expected = {"startup": 1.9, "read_input": 0.5, "preprocess": 1.06, "solve": 0.2, "outputs": 1.1,
                "viewer": 0.4, "plots": 0.6, "untimed": 0.24}
    assert got == pytest.approx(expected)


def test_phase_split_of_a_run_that_stopped() -> None:
    """No ``total`` row: start-up and untimed are unknown, the rows that are there still count."""
    got = phase_seconds(_rows(("read_input", "", 0.5), ("per_iter", "solve", 0.05)), wall_s=2.0)
    assert got["startup"] is None and got["untimed"] is None
    assert got["read_input"] == pytest.approx(0.5)
    assert got["solve"] == pytest.approx(0.05)
    assert got["outputs"] == 0.0
    assert phase_seconds([], wall_s=1.0)["read_input"] is None


@pytest.fixture(scope="module")
def coal_run(tmp_path_factory: pytest.TempPathFactory) -> tuple[int, str, dict[str, str]]:
    """``coal`` from the examples timed once: the exit code, the printed report and the CSV row.

    matplotlib's font cache is built first: the session's home folder is a fresh one (``tests/user_dirs_guard.py``),
    and building the cache (about 1 s, once per computer) inside the timed run would land in its untimed part."""
    subprocess.run([sys.executable, "-c", "import matplotlib.font_manager"], check=True, timeout=300)
    folder = tmp_path_factory.mktemp("time_runs_coal")
    out_csv = folder / "times.csv"
    buf = io.StringIO()
    with pytest.MonkeyPatch.context() as mp, redirect_stdout(buf):
        mp.chdir(folder)
        code = main(["--source", "templates_examples", "--scenario", "coal", "--target", "0.001",
                     "--strict", "--csv", str(out_csv)])
    with open(out_csv, encoding="utf-8", newline="") as f:
        (row,) = list(csv.DictReader(f))
    return code, buf.getvalue(), row


def test_one_example_run(coal_run: tuple[int, str, dict[str, str]]) -> None:
    """``coal`` from the examples: one table row, phases from the run's timings.csv, over a tiny target."""
    code, text, row = coal_run
    assert code == 2, text  # ran fine, over the target, --strict
    assert text.startswith("Machine: ")
    assert any(line.startswith("! coal ") and line.rstrip().endswith("optimal") for line in text.splitlines())
    wall = float(row["wall_s"])
    assert row["scenario"] == "coal" and row["ok"] == "1" and row["over_target"] == "1"
    assert float(row["read_input_s"]) > 0
    assert float(row["preprocess_s"]) > 0 and float(row["solve_s"]) > 0
    assert float(row["plots_s"]) == 0.0  # plots off by default
    assert float(row["untimed_s"]) >= 0
    parts = sum(float(row[f"{k}_s"]) for k in
                ("startup", "read_input", "preprocess", "solve", "outputs", "viewer", "plots", "untimed"))
    assert parts == pytest.approx(wall, abs=0.01)


# A performance check, not a correctness one: the share of the run that no timings.csv row names depends on the
# computer and its load (the set-up between the phases; a shared macOS CI runner gave 21 %).
# Timing checks run locally, at each minor release, never on the shared CI runners.
@pytest.mark.release_only  # no CI job runs it; run at each minor release (pyproject markers)
def test_one_example_run_leaves_little_untimed(coal_run: tuple[int, str, dict[str, str]]) -> None:
    """Less than a fifth of the ``coal`` run's wall time is outside the timed phases."""
    _code, _text, row = coal_run
    assert float(row["untimed_s"]) < 0.2 * float(row["wall_s"])


def test_db_runs_from_a_copy_with_the_gui_threads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``--db``: the run gets a copy (the file is unchanged), ``--threads 1``, the workspace's
    option folder (``--workspace-solver-config-dir``, judged for trust as the window's) and the GUI's UTF-8
    environment with the malloc arena cap."""
    import hashlib

    from flextool.cli import cmd_time_runs

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("FLEXTOOL_SOLVER_CONFIG_DIR", raising=False)
    monkeypatch.delenv("MALLOC_ARENA_MAX", raising=False)
    db_folder = tmp_path / "my #project"  # '#' would break an unencoded file: URI
    url = cmd_time_runs._build_sqlite(cmd_time_runs._resolve_source("templates_examples"), db_folder)
    db = Path(url.removeprefix("sqlite:///"))
    before = hashlib.sha256(db.read_bytes()).hexdigest()
    calls: list[tuple[list[str], dict[str, str]]] = []

    def fake_run(cmd, *, env, **kwargs):
        calls.append((cmd, env))
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(cmd_time_runs.subprocess, "run", fake_run)
    with redirect_stdout(io.StringIO()):
        main(["--db", str(db), "--scenario", "coal"])
    # No solver_config/ in the current folder: no flag (a missing folder would warn on every run).
    (cmd, _env), = [c for c in calls if "flextool.cli.cmd_run_flextool" in c[0]]
    assert "--solver-config-dir" not in cmd and "--workspace-solver-config-dir" not in cmd
    calls.clear()
    (tmp_path / "solver_config").mkdir()
    with redirect_stdout(io.StringIO()) as buf:
        main(["--db", str(db), "--scenario", "coal"])
    assert hashlib.sha256(db.read_bytes()).hexdigest() == before
    (cmd, env), = [c for c in calls if "flextool.cli.cmd_run_flextool" in c[0]]
    run_url = cmd[cmd.index("flextool.cli.cmd_run_flextool") + 1]
    assert run_url.startswith("sqlite:///") and Path(run_url.removeprefix("sqlite:///")) != db
    assert cmd[cmd.index("--threads") + 1] == "1"
    # As the window: the workspace's option folder (here the current folder's), whatever the database's folder,
    # passed as a found folder (judged for trust), never as the trusted --solver-config-dir.
    assert cmd[cmd.index("--workspace-solver-config-dir") + 1] == str(tmp_path / "solver_config")
    assert "--solver-config-dir" not in cmd
    assert env["PYTHONIOENCODING"] == "utf-8" and env["FLEXTOOL_PHASE_TIMING"] == "1"
    assert env["MALLOC_ARENA_MAX"] == "4"  # as the window: glibc reads it when the engine starts
    assert "[1/1] coal (" in buf.getvalue()


def test_db_that_is_not_flextool(tmp_path: Path) -> None:
    """A .sqlite without a scenario table is one message, not a traceback."""
    import sqlite3

    other = tmp_path / "other.sqlite"
    sqlite3.connect(other).execute("CREATE TABLE x (a)").connection.close()
    with pytest.raises(SystemExit, match="not a FlexTool input database"):
        main(["--db", str(other)])


def test_scenarios_of_a_database(tmp_path: Path) -> None:
    """By name; a database that a run refuses is refused with the run's message."""
    path = tmp_path / "a.sqlite"
    new_db(path, scenarios=[("b", True, ""), ("a", True, "")])
    assert db_scenarios(path) == ["a", "b"]
    restamp_file(path, 90)
    with pytest.raises(SystemExit, match="is at FlexTool data version 90"):
        db_scenarios(path)


@pytest.mark.skipif(os.name == "nt" or os.geteuid() == 0, reason="the rights of a POSIX folder")
def test_a_copy_to_run_from_is_without_a_change_that_was_cut_off(tmp_path: Path) -> None:
    """A program was killed while it saved in a database of a folder that the user may not write, so SQLite cannot take the change back there."""
    from flextool.cli import cmd_time_runs

    folder = tmp_path / "archive"
    folder.mkdir()
    db = folder / "m.sqlite"
    with closing(sqlite3.connect(db)) as connection:
        connection.execute("CREATE TABLE entity (name)")
        connection.executemany("INSERT INTO entity VALUES (?)", [(f"entity_{i}",) for i in range(2000)])
        connection.commit()
    leave_unfinished_commit(db)
    folder.chmod(0o555)
    try:
        copy = cmd_time_runs._copy_db(db, tmp_path / "copies", 1)
    finally:
        folder.chmod(0o755)
    with closing(sqlite3.connect(copy)) as connection:
        assert connection.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
        assert connection.execute("SELECT count(*), sum(name LIKE '%unfinished') FROM entity").fetchall() == [(2000, 0)]
