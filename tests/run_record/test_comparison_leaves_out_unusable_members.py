"""The terminal comparison leaves out a member whose latest run is not usable (running, failed), with one line
naming the reason each, as the window's comparison does; with no member left it ends with an error (exit 1).

Fixture: ``output_parquet/{A,B,C}`` each with one table; A's record says ``succeeded`` (current results format), B's
``failed`` with the message ``boom``, C's ``running``.  Expected by the run record's rule (``results_usable``): A is
compared, B and C are left out; the comparison parquet holds only A's columns.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

from tests._support.result_frames import read_lean_parquet, write_lean_parquet
from flextool.run_record import RESULTS_FORMAT, write_status_atomic


def _folder(base: Path, name: str, state: str, message: str | None = None) -> None:
    folder = base / "output_parquet" / name
    folder.mkdir(parents=True)
    capacity = pd.DataFrame([[100.0]], index=pd.Index(["p2020"], name="period"),
                            columns=pd.Index(["coal"], name="unit"))
    write_lean_parquet(pd.concat({name: capacity}, axis=1, names=["scenario"]), folder / "unit_capacity_ed_p.parquet")
    status: dict = {"state": state, "outputs": {"parquet_state": "written", "written_at": "2026-12-01T10:00:00+02:00",
                                                "by": "run", "results_format": RESULTS_FORMAT}}
    if message is not None:
        status["error"] = {"message": message}
    write_status_atomic(folder, status)


def _cli(monkeypatch, tmp_path: Path, *names: str) -> None:
    from flextool.cli import cmd_scenario_results

    config = tmp_path / "plots.yaml"
    config.write_text("plots: {}\n", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", [
        "cmd_scenario_results", "--parquet-base-dir", str(tmp_path / "output_parquet"), "--alternatives", *names,
        "--plot-dir", str(tmp_path / "plots"), "--output-config-path", str(config),
        "--comparison-parquet-dir", str(tmp_path / "comparison")])
    cmd_scenario_results.main()


def test_running_and_failed_members_are_left_out_with_their_reason(tmp_path, monkeypatch, capsys):
    _folder(tmp_path, "A", "succeeded")
    _folder(tmp_path, "B", "failed", "boom")
    _folder(tmp_path, "C", "running")
    _cli(monkeypatch, tmp_path, "A", "B", "C")
    out = capsys.readouterr().out
    assert "Left out B: latest run failed: boom" in out
    assert "Left out C: latest run" in out
    assert "Left out A" not in out
    compared = read_lean_parquet(tmp_path / "comparison" / "unit_capacity_ed_p.parquet")
    assert sorted(set(compared.columns.get_level_values("scenario"))) == ["A"]


def test_no_member_left_is_an_error(tmp_path, monkeypatch, capsys):
    _folder(tmp_path, "B", "failed", "boom")
    with pytest.raises(SystemExit) as exit_info:
        _cli(monkeypatch, tmp_path, "B")
    assert exit_info.value.code == 1
    assert "Left out B: latest run failed: boom" in capsys.readouterr().out
    assert not (tmp_path / "comparison").exists()
