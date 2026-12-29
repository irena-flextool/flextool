"""A failure in an output step is shown, never only logged as a warning.

The result viewer's files (the plot plans): a failure in one is collected, every other output is still
written, and the run (or the scenario comparison) then fails with each collected failure at error level and a
non-zero exit.  The results database: a table that cannot be converted stops the write before the database is
touched.  ``output_raw/manifest.json``: a failure stops the run.  The command line run: a failure while writing the
results after the solves finished (a missing file, result viewer files, any other error after the solves) ends it
with exit code 3, not 1 (which says the model did not solve); a missing-file error there once gave "outputs skipped"
and exit 0.  An Output-info database that cannot be updated after complete results: exit code 5, and the run record
says the run succeeded (its results are usable) with the Output-info error.

One injected failure per site; ``base`` is solved once for the module.
"""
from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pandas as pd
import pytest

from flextool.common_utils.viewer_failures import ViewerFilesFailed
from flextool.engine import run_chain_from_db
from flextool.process_outputs.write_outputs import write_outputs
from flextool.sqlite_url import sqlite_url_string
from flextool.update_flextool.db_handle import open_database_mapping

REPO = Path(__file__).resolve().parents[2]
OUTPUT_CONFIG = REPO / "flextool" / "schemas" / "default_plots.yaml"
SCENARIO = "base"


class _Injected(RuntimeError):
    """The failure a test injects."""


def _raise(*_a, **_k):
    raise _Injected("injected failure")


@pytest.fixture(scope="module")
def solved(test_db_url, tmp_path_factory):
    work = tmp_path_factory.mktemp("f7_work")
    steps = run_chain_from_db(input_db_url=test_db_url, scenario_name=SCENARIO, work_folder=work, warm=False)
    last = next(reversed(list(steps.values())))
    return work, last


def _write(solved, out: Path, *, methods=("parquet", "csv"), results_db_url=None):
    work, last = solved
    return write_outputs(
        SCENARIO,
        output_location=str(out),
        subdir=SCENARIO,
        output_config_path=str(OUTPUT_CONFIG),
        write_methods=list(methods),
        raw_output_dir=str(work / "output_raw"),
        flex_data=last.flex_data,
        solution=last.solution,
        solve_name=last.solve_name,
        flex_data_provider=last.flex_data_provider,
        results_db_url=results_db_url,
    )


def _csvs(out: Path) -> list[str]:
    return sorted(p.name for p in (out / "output_csv" / SCENARIO).glob("*.csv"))


def _parquet_dir(out: Path) -> Path:
    return out / "output_parquet" / SCENARIO


# ---------------------------------------------------------------------------
# Result viewer files: collected, the rest written, the call fails at the end
# ---------------------------------------------------------------------------


def test_a_failed_plot_plan_is_reported_and_the_other_outputs_are_written(solved, tmp_path, monkeypatch, caplog):
    """Before: one warning line, that result's plots missing in the viewer, the run successful."""
    import flextool.plot_outputs.plan as plan_mod

    real = plan_mod.config_plans
    failed: list[str] = []

    def first_fails(table, key, name, *a, **k):
        if not failed:
            failed.extend((key, name))
            raise _Injected("injected failure")
        return real(table, key, name, *a, **k)

    monkeypatch.setattr(plan_mod, "config_plans", first_fails)
    out = tmp_path / "out"
    with caplog.at_level(logging.ERROR), pytest.raises(ViewerFilesFailed) as info:
        _write(solved, out)
    key = failed[0]
    assert [what for what, _ in info.value.failures] == [f"the plot plan of '{key}', configuration '{failed[1]}'"]
    assert f"'{key}'" in str(info.value) and "injected failure" in str(info.value)
    assert any(f"'{key}'" in r.getMessage() and "injected failure" in r.getMessage()
               for r in caplog.records if r.levelno == logging.ERROR)
    # Everything else is written: the other plans, the CSVs.
    available = json.loads((_parquet_dir(out) / "plot_plans" / "_availability.json").read_text(encoding="utf-8"))
    pairs = {tuple(pair) for pair in available["available"]}
    assert pairs and (key, failed[1]) not in pairs and any(k == key for k, _ in pairs)      # its other plots are there
    assert "summary_solve.csv" in _csvs(out)


def test_plans_that_cannot_be_saved_do_not_stop_the_images(solved, tmp_path, monkeypatch):
    """The folder of an earlier run's plans has a locked file, and the value ranges cannot be written: both are reported, and
    the image files and the CSVs of the run are there, in place of the earlier images."""
    import flextool.plot_outputs.orchestrator as plot_orchestrator

    monkeypatch.setattr(plot_orchestrator, "_empty_plan_dir", _raise)
    monkeypatch.setattr(plot_orchestrator.ManifestAccumulator, "write", _raise)
    out = tmp_path / "out"
    images = out / "output_plots" / SCENARIO
    images.mkdir(parents=True)
    (images / "earlier.png").write_bytes(b"old")
    (_parquet_dir(out) / "plot_plans").mkdir(parents=True)
    with pytest.raises(ViewerFilesFailed) as info:
        _write(solved, out, methods=("parquet", "plot", "csv"))
    failed = [what for what, _ in info.value.failures]
    assert len(failed) == 2 and "plot_plans" in failed[0] and "_axis_bounds.json" in failed[1]
    drawn = {p.name for p in images.glob("*.png")}
    assert drawn and "earlier.png" not in drawn
    assert "summary_solve.csv" in _csvs(out)


def test_failed_plot_plans_step_is_reported_and_the_other_outputs_are_written(solved, tmp_path, monkeypatch,
                                                                              caplog):
    """The plot-plans step failing as a whole (not one result's plan): one collected item, the CSVs still written."""
    import flextool.plot_outputs.orchestrator as plot_orchestrator

    monkeypatch.setattr(plot_orchestrator, "compute_all_plot_plans", _raise)
    out = tmp_path / "out"
    with caplog.at_level(logging.ERROR), pytest.raises(ViewerFilesFailed) as info:
        _write(solved, out)
    assert [what for what, _ in info.value.failures] == ["the plot plans"]
    assert any("the plot plans" in r.getMessage() and "injected failure" in r.getMessage()
               for r in caplog.records if r.levelno == logging.ERROR)
    assert "summary_solve.csv" in _csvs(out)


def test_a_failed_plot_plan_list_is_reported(tmp_path, monkeypatch):
    """The ``_availability.json`` write; a caller without a collector gets the failure raised at the end."""
    import flextool.plot_outputs.orchestrator as plot_orchestrator
    from tests._support.plot_figures import save_plans

    monkeypatch.setattr(plot_orchestrator, "write_text_atomic", _raise)
    df = pd.DataFrame({"x": [1.0, 2.0]}, index=pd.Index(["a", "b"], name="t"))
    with pytest.raises(ViewerFilesFailed) as info:
        save_plans({"rk": df}, {}, tmp_path / "comparison")
    assert [what for what, _ in info.value.failures] == ["the plot plan list (_availability.json)"]


# ---------------------------------------------------------------------------
# Manifest and results database: the failure stops the call
# ---------------------------------------------------------------------------


def test_a_failed_manifest_stops_the_write(solved, tmp_path, monkeypatch):
    """Before: a warning, the run successful without ``output_raw/manifest.json``."""
    import flextool.engine.output._parquet_bundle as bundle

    monkeypatch.setattr(bundle, "write_manifest", _raise)
    out = tmp_path / "out"
    with pytest.raises(_Injected):
        _write(solved, out)
    assert "summary_solve.csv" in _csvs(out)


def test_a_results_table_that_cannot_be_converted_leaves_the_database_untouched(solved, tmp_path, monkeypatch):
    """Before: the table was logged and left out of ``results.sqlite``, the run successful.  After: the error names
    the table and the database keeps the earlier write of the alternative (no purge, no partial write)."""
    import flextool.process_outputs.write_spinedb as ws

    db_path = tmp_path / "results.sqlite"
    db_url = sqlite_url_string(str(db_path))
    _write(solved, tmp_path / "out1", methods=("parquet", "spinedb"), results_db_url=db_url)

    def values() -> int:
        with open_database_mapping(db_url) as db:
            return len(db.find_parameter_values(alternative_name=SCENARIO))

    before = values()
    assert before > 0
    real = ws.table_to_spine_maps
    failed: list[str] = []

    def first_fails(table, spec, sets, solve_name, *, table_name):
        if not failed:
            failed.append(table_name)
            raise _Injected("injected failure")
        return real(table, spec, sets, solve_name, table_name=table_name)

    monkeypatch.setattr(ws, "table_to_spine_maps", first_fails)
    with pytest.raises(RuntimeError, match="result table '") as info:
        _write(solved, tmp_path / "out2", methods=("parquet", "spinedb"), results_db_url=db_url)
    assert f"'{failed[0]}'" in str(info.value) and isinstance(info.value.__cause__, _Injected)
    assert values() == before


def test_a_results_database_that_fails_is_not_created(solved, tmp_path, monkeypatch):
    import flextool.process_outputs.write_spinedb as ws

    monkeypatch.setattr(ws, "table_to_spine_maps", _raise)
    db_path = tmp_path / "results.sqlite"
    with pytest.raises(RuntimeError, match="could not be converted"):
        _write(solved, tmp_path / "out", methods=("parquet", "spinedb"),
               results_db_url=sqlite_url_string(str(db_path)))
    assert not db_path.exists()


# ---------------------------------------------------------------------------
# Scenario comparison
# ---------------------------------------------------------------------------


def test_comparison_plot_plan_failure_is_reported_after_the_other_files(solved, tmp_path, monkeypatch):
    from unittest.mock import patch

    import flextool.scenario_comparison.orchestrator as comparison_orch
    from flextool.scenario_comparison.orchestrator import run

    out = tmp_path / "out"
    _write(solved, out, methods=("parquet",))
    monkeypatch.setattr(comparison_orch, "compute_all_plot_plans", _raise)
    comparison = tmp_path / "comparison"
    with patch("flextool.scenario_comparison.orchestrator.write_plot_files") as plots, \
            pytest.raises(ViewerFilesFailed) as info:
        run(db_url=None, parquet_subdir="", plot_dir=str(tmp_path / "plots"), output_config_path=str(OUTPUT_CONFIG),
            active_configs=["default"], plot_rows=[0, 167], write_to_xlsx=False, write_dispatch_xlsx=False,
            dispatch_plots=False,
            scenario_folders={SCENARIO: str(out / "output_parquet")}, comparison_parquet_dir=str(comparison))
    assert [what for what, _ in info.value.failures] == ["the plot plans and the image files"]
    assert info.value.context == "Scenario comparison"
    assert (comparison / "_metadata.json").is_file()
    assert plots.called


def test_the_comparison_command_exits_non_zero(monkeypatch, caplog):
    import flextool.cli.cmd_scenario_results as csr

    def fails(**_kw):
        raise ViewerFilesFailed("Scenario comparison", [("the plot plans", _Injected("injected failure"))])

    monkeypatch.setattr(csr, "read_scenario_folders", lambda url, alternatives=None: {"base": "/p/base"})
    monkeypatch.setattr(csr.orchestrator, "run", fails)
    monkeypatch.setattr(sys, "argv", ["flextool-scenario-results", "sqlite:///members.sqlite"])
    with caplog.at_level(logging.ERROR), pytest.raises(SystemExit) as exit_info:
        csr.main()
    assert exit_info.value.code == 1
    assert "result viewer file(s) could not be written" in caplog.text


# ---------------------------------------------------------------------------
# The command line run: exit code and run record
# ---------------------------------------------------------------------------


def _cli_run(test_db_url: str, tmp_path: Path, inject: str, info_url: str | None = None) -> subprocess.CompletedProcess:
    positional = [test_db_url] + ([info_url] if info_url else [])
    script = textwrap.dedent(f"""
        import sys
        {inject}
        from flextool.cli.cmd_run_flextool import main
        sys.argv = ["flextool", *{positional!r}, "--scenario-name", {SCENARIO!r},
                    "--work-folder", {str(tmp_path / "w")!r}, "--output-location", {str(tmp_path / "out")!r},
                    "--write-methods", "parquet", "csv"]
        main()
    """)
    # PYTHONIOENCODING: the child writes in its console's encoding (cp1252 on a Windows runner), read here as utf-8.
    return subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, encoding="utf-8",
                          cwd=str(tmp_path), timeout=600, env=dict(os.environ, PYTHONIOENCODING="utf-8"))


def _status(tmp_path: Path) -> dict:
    found = sorted((tmp_path / "out").rglob("_run_status.json"))
    assert found, "no _run_status.json"
    return json.loads(found[0].read_text(encoding="utf-8"))


def test_the_run_command_fails_after_writing_the_results_when_a_plot_plan_fails(test_db_url, tmp_path):
    inject = textwrap.dedent("""
        import flextool.plot_outputs.plan as plan_mod
        def _fail(df, key, *a, **k):
            raise RuntimeError("injected failure for " + key)
        plan_mod.config_plans = _fail
    """).replace("\n", "\n        ")
    proc = _cli_run(test_db_url, tmp_path, inject)
    assert proc.returncode == 3, proc.stdout + proc.stderr
    text = proc.stdout + proc.stderr
    assert "the plot plan of '" in text and "injected failure for" in text
    assert "result viewer file(s) could not be written" in text
    assert (tmp_path / "out" / "output_csv" / SCENARIO / "summary_solve.csv").is_file()
    status = _status(tmp_path)
    assert status["state"] == "failed" and status["exit_code"] == 3
    assert status["outputs"]["parquet_state"] == "written"


def test_the_run_command_fails_on_a_missing_file_while_writing_the_outputs(test_db_url, tmp_path):
    """Exit code 3 (the solves finished; the results could not be written).  Once: a warning, "outputs skipped" in
    the run record, exit 0; then the uncaught error's exit 1, which says the model did not solve."""
    inject = textwrap.dedent("""
        import importlib
        wo = importlib.import_module("flextool.process_outputs.write_outputs")  # the package exports a function of that name
        def _fail(*a, **k):
            raise FileNotFoundError("injected missing file")
        wo.post_process_results = _fail
    """).replace("\n", "\n        ")
    proc = _cli_run(test_db_url, tmp_path, inject)
    assert proc.returncode == 3, proc.stdout + proc.stderr
    text = proc.stdout + proc.stderr
    assert "The solves finished, but writing the results failed: injected missing file" in text
    status = _status(tmp_path)
    assert status["state"] == "failed" and status["exit_code"] == 3
    assert status["error"] == {"type": "FileNotFoundError", "message": "injected missing file"}


def test_an_error_after_the_solves_outside_the_result_writer_exits_3(test_db_url, tmp_path):
    """Any error in the output stage after accepted solves outside ``write_outputs``, here the run's timing of the
    stage: exit 3 and the "writing the results failed" line; before, exit 1 (which says the model did not solve)."""
    inject = textwrap.dedent("""
        from flextool.cli import _timing
        _record = _timing.TimingRecorder.record
        def _fail(self, phase, *a, **k):
            if phase == "write_outputs" and k.get("subphase") == "total":  # the run's own timing of the stage
                raise RuntimeError("injected post-solve failure")
            return _record(self, phase, *a, **k)
        _timing.TimingRecorder.record = _fail
    """).replace("\n", "\n        ")
    proc = _cli_run(test_db_url, tmp_path, inject)
    assert proc.returncode == 3, proc.stdout + proc.stderr
    assert ("The solves finished, but writing the results failed: injected post-solve failure"
            in proc.stdout + proc.stderr)
    status = _status(tmp_path)
    assert status["state"] == "failed" and status["exit_code"] == 3
    assert status["error"] == {"type": "RuntimeError", "message": "injected post-solve failure"}


def test_an_output_info_database_that_cannot_be_updated_exits_5_with_usable_results(test_db_url, tmp_path):
    """The Output-info database is a text file: the results are complete, so the record says ``succeeded`` (they
    are offered) with exit code 5 and the Output-info error; before, ``failed`` and exit 1 ("infeasible or
    unbounded"), which hid the results."""
    from flextool.run_record import results_usable

    info = tmp_path / "bad_info.sqlite"
    info.write_text("not a database\n", encoding="utf-8")
    proc = _cli_run(test_db_url, tmp_path, "", info_url="sqlite:///" + info.as_posix())
    assert proc.returncode == 5, proc.stdout + proc.stderr
    text = proc.stdout + proc.stderr
    assert "The results are complete" in text and "could not be updated" in text and "bad_info.sqlite" in text
    status = _status(tmp_path)
    assert status["state"] == "succeeded" and status["exit_code"] == 5
    assert status["error"]["type"] == "OutputInfoNotUpdated" and "bad_info.sqlite" in status["error"]["message"]
    assert status["outputs"]["parquet_state"] == "written" and results_usable(status)
    assert any(_parquet_dir(tmp_path / "out").glob("*.parquet"))
