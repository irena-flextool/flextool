"""The run entry's command-line options: one output configuration rule, one default output set, the re-plot command,
the comparison's ``--alternatives`` URL, the Output-info record under parallel runs and the printed times.

- ``_output_settings.resolve_output_config``: unset → the bundled ``schemas/default_plots.yaml``; a relative
  ``default_plots.yaml`` / ``default_comparison_plots.yaml`` (bare, or under ``templates/`` as earlier settings
  databases carry it) → the bundled file; any other value must name a file, else an error naming it.  Before, the
  three commands had three rules and a mistyped path silently became the bundled file.
- The default write methods are ``plot parquet`` (the help and the terminal docs); before, ``plot parquet excel``.
- ``flextool-write-outputs`` always reads the run's parquet: ``--read-parquet-dir DIR`` names that folder.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
from spinedb_api.spine_db_server import closing_spine_db_server

from flextool._resources import package_data_path
from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.process_outputs._output_settings import _resolve_settings, resolve_output_config
from flextool.scenario_key import record_run, recorded_runs
from flextool.update_flextool.db_handle import open_database_mapping

REPO = Path(__file__).resolve().parents[1]
BUNDLED = str(package_data_path("schemas/default_plots.yaml"))


# ---------------------------------------------------------------------------
# The output configuration file
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("value", [None, "", "templates/default_plots.yaml", "templates\\default_plots.yaml",
                                   "default_plots.yaml", "default_comparison_plots.yaml",
                                   "templates/default_comparison_plots.yaml"])
def test_unset_and_legacy_names_give_the_bundled_file(value):
    assert resolve_output_config(value) == BUNDLED


def test_an_existing_file_is_used_also_when_it_has_the_bundled_name(tmp_path):
    own = tmp_path / "default_plots.yaml"
    own.write_text("default: {}\n", encoding="utf-8")
    assert Path(resolve_output_config(str(own))) == own


def test_a_relative_file_is_taken_from_the_working_folder(tmp_path, monkeypatch):
    (tmp_path / "plots").mkdir()
    (tmp_path / "plots" / "mine.yaml").write_text("default: {}\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    assert Path(resolve_output_config("plots/mine.yaml")) == tmp_path / "plots" / "mine.yaml"


@pytest.mark.parametrize("name", ["my_typo_plots.yaml", "elsewhere/default_plots.yaml"])
def test_a_missing_file_is_an_error_naming_it(tmp_path, monkeypatch, name):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FlexToolConfigError, match=name.split("/")[-1]):
        resolve_output_config(name)


def test_a_missing_file_given_to_the_run_stops_it_before_the_solve(tmp_path):
    """``flextool-run --output-config <typo>`` exits 1 naming the file (the input database is never opened)."""
    proc = subprocess.run(
        [sys.executable, "-m", "flextool.cli.cmd_run_flextool", str(tmp_path / "no_input.sqlite"),
         "--scenario-name", "base", "--work-folder", str(tmp_path / "w"), "--output-location", str(tmp_path),
         "--output-config", str(tmp_path / "my_typo_plots.yaml")],
        capture_output=True, text=True, encoding="utf-8", timeout=300,
        env=dict(os.environ, PYTHONIOENCODING="utf-8"), cwd=str(tmp_path))
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert "my_typo_plots.yaml" in proc.stdout + proc.stderr


def test_a_missing_file_given_to_the_comparison_stops_it(tmp_path, monkeypatch, capsys):
    from flextool.cli import cmd_scenario_results

    (tmp_path / "output_parquet" / "a").mkdir(parents=True)
    monkeypatch.setattr(cmd_scenario_results.orchestrator, "run", lambda **k: pytest.fail("compared"))
    monkeypatch.setattr(sys, "argv", ["scenario_results", "--parquet-base-dir", str(tmp_path / "output_parquet"),
                                      "--alternatives", "a",
                                      "--output-config-path", str(tmp_path / "my_typo_plots.yaml")])
    with pytest.raises(SystemExit) as stopped:
        cmd_scenario_results.main()
    assert stopped.value.code == 1
    assert "my_typo_plots.yaml" in capsys.readouterr().err


def test_the_output_snapshot_tool_points_at_the_bundled_file():
    sys.path.insert(0, str(REPO / "tools"))
    try:
        import output_snapshot
    finally:
        sys.path.remove(str(REPO / "tools"))
    assert output_snapshot.OUTPUT_CONFIG.is_file()


# ---------------------------------------------------------------------------
# The default output set
# ---------------------------------------------------------------------------

def test_the_default_write_methods_are_plot_and_parquet():
    methods, config, *_ = _resolve_settings(None, None, None, None, None, None, None, None)
    assert methods == ["plot", "parquet"]
    assert config == BUNDLED


def test_the_workflow_leaves_the_write_methods_and_the_config_to_the_run():
    """No ``--write-methods`` / ``--output-config`` given: the workflow passes neither, so ``flextool-run`` applies
    its default (and a settings database's values)."""
    from flextool.cli.cmd_execute_flextool_workflow import build_parser, run_flextool_args

    args = build_parser().parse_args(["in.sqlite", "info.sqlite", "base"])
    argv = run_flextool_args(args, output_subdir="base")
    assert "--write-methods" not in argv and "--output-config" not in argv
    args = build_parser().parse_args(["in.sqlite", "info.sqlite", "base", "--write-methods", "csv",
                                      "--output-config", "/x/mine.yaml"])
    argv = run_flextool_args(args, output_subdir="base")
    assert argv[argv.index("--write-methods") + 1] == "csv"
    assert argv[argv.index("--output-config") + 1] == "/x/mine.yaml"


def test_the_run_has_no_output_spreadsheet_option():
    from flextool.cli.cmd_run_flextool import build_parser

    with pytest.raises(SystemExit):
        build_parser().parse_args(["in.sqlite", "--output-spreadsheet", "x.xlsx"])


# ---------------------------------------------------------------------------
# flextool-write-outputs
# ---------------------------------------------------------------------------

def _write_outputs(monkeypatch, argv: list[str]) -> list[dict]:
    import flextool.cli.cmd_write_outputs as cwo

    calls: list[dict] = []
    monkeypatch.setattr(cwo, "write_outputs", lambda **kwargs: calls.append(kwargs))
    monkeypatch.setattr(sys, "argv", ["write_outputs", *argv])
    cwo.main()
    return calls


def test_write_outputs_without_a_parquet_folder_replays_the_runs_parquet(tmp_path, monkeypatch):
    """The documented ``--scenario-name base`` re-plot: before, it took the removed raw-CSV path and crashed."""
    calls = _write_outputs(monkeypatch, ["--scenario-name", "coal", "--output-location", str(tmp_path)])
    assert [(c["read_parquet_dir"], c["output_location"], c["subdir"]) for c in calls] == [
        (True, str(tmp_path), "coal")]


def test_write_outputs_reads_the_parquet_folder_given(tmp_path, monkeypatch):
    """``--read-parquet-dir /e/output_parquet/coal_x``: location ``/e``, folder ``coal_x`` (before, the value was
    only a truth value and ``./output_parquet/coal`` was read)."""
    folder = tmp_path / "e" / "output_parquet" / "coal_x"
    calls = _write_outputs(monkeypatch, ["--scenario-name", "coal", "--read-parquet-dir", str(folder)])
    assert [(c["read_parquet_dir"], Path(c["output_location"]), c["subdir"]) for c in calls] == [
        (True, tmp_path / "e", "coal_x")]


def test_write_outputs_accepts_a_parquet_folder_that_agrees_with_location_and_subdir(tmp_path, monkeypatch):
    folder = tmp_path / "output_parquet" / "coal_2"
    calls = _write_outputs(monkeypatch, ["--scenario-name", "coal", "--read-parquet-dir", str(folder),
                                         "--output-location", str(tmp_path), "--subdir", "coal_2"])
    assert [(Path(c["output_location"]), c["subdir"]) for c in calls] == [(tmp_path, "coal_2")]


@pytest.mark.parametrize("extra", [[], ["--subdir", "other"], ["--output-location", "/elsewhere"]])
def test_write_outputs_refuses_a_parquet_folder_it_cannot_place(tmp_path, monkeypatch, extra):
    folder = tmp_path / "output_parquet" / "coal" if extra else tmp_path / "coal"
    with pytest.raises(SystemExit) as stopped:
        _write_outputs(monkeypatch, ["--scenario-name", "coal", "--read-parquet-dir", str(folder), *extra])
    assert stopped.value.code == 1


def test_write_outputs_has_no_input_db_url():
    import flextool.cli.cmd_write_outputs as cwo

    with pytest.raises(SystemExit):
        cwo.build_parser().parse_args(["--input-db-url", "sqlite:///x.sqlite"])


# ---------------------------------------------------------------------------
# The comparison's --alternatives with a relative sqlite:/// URL
# ---------------------------------------------------------------------------

def test_the_comparison_reads_its_settings_behind_a_spine_db_server(tmp_path, monkeypatch):
    """Spine Toolbox gives the address of a server for each database: the settings database, and the output-info database that
    a run writes."""
    from flextool.cli import cmd_scenario_results

    info, settings = (f"sqlite:///{(tmp_path / name).as_posix()}" for name in ("info.sqlite", "settings.sqlite"))
    record_run(info, folder="base", scenario_name="base", output_location=str(tmp_path / "A"))
    with open_database_mapping(settings, create=True) as db:
        db.add_entity_class(name="settings")
        db.add_parameter_definition(entity_class_name="settings", name="plot-file-format")
        db.add_entity(entity_class_name="settings", name="mine")
        db.add_parameter_value(entity_class_name="settings", entity_byname=("mine",), alternative_name="Base",
                               parameter_definition_name="plot-file-format", parsed_value="svg")
        db.commit_session("settings")
    seen: dict = {}
    monkeypatch.setattr(cmd_scenario_results.orchestrator, "run", lambda **k: seen.update(k))
    with closing_spine_db_server(info) as info_server, closing_spine_db_server(settings) as settings_server:
        record_run(info_server, folder="other", scenario_name="other", output_location=str(tmp_path / "B"))
        monkeypatch.setattr(sys, "argv", ["scenario_results", info_server, "--settings-db-url", settings_server,
                                          "--plot-dir", str(tmp_path / "cmp")])
        cmd_scenario_results.main()
    assert seen["scenario_folders"] == {"base": str(tmp_path / "A"), "other": str(tmp_path / "B")}
    assert "svg" in seen.values()


def test_alternatives_keep_a_relative_output_info_url(tmp_path, monkeypatch):
    """``sqlite:///info.sqlite`` in the working folder with ``--alternatives base``: before, the filter turned the
    URL into ``/info.sqlite`` (the root folder)."""
    from flextool.cli import cmd_scenario_results
    from flextool.scenario_comparison.db_reader import read_scenario_folders

    monkeypatch.chdir(tmp_path)
    record_run("sqlite:///info.sqlite", folder="base_2", scenario_name="base", output_location=str(tmp_path / "A"))
    record_run("sqlite:///info.sqlite", folder="other", scenario_name="other", output_location=str(tmp_path / "B"))
    assert read_scenario_folders("sqlite:///info.sqlite", ["base"]) == {"base_2": str(tmp_path / "A")}
    assert read_scenario_folders("sqlite:///info.sqlite") == {"base_2": str(tmp_path / "A"),
                                                             "other": str(tmp_path / "B")}
    seen: dict = {}
    monkeypatch.setattr(cmd_scenario_results.orchestrator, "run", lambda **k: seen.update(k))
    monkeypatch.setattr(sys, "argv", ["scenario_results", "sqlite:///info.sqlite", "--alternatives", "base",
                                      "--plot-dir", str(tmp_path / "cmp")])
    cmd_scenario_results.main()
    assert seen["scenario_folders"] == {"base_2": str(tmp_path / "A")}


# ---------------------------------------------------------------------------
# The Output-info record: two runs creating it at once
# ---------------------------------------------------------------------------

_WRITER = """
import sys, time
from pathlib import Path
from flextool.scenario_key import record_run
folder, name = Path(sys.argv[1]), sys.argv[2]
for db in sys.argv[3:]:
    while not (folder / f"{db}.go").exists():
        time.sleep(0.002)
    record_run(f"sqlite:///{(folder / db).as_posix()}", folder=name, scenario_name=name, output_location="/loc/" + name)
    (folder / f"{db}.{name}").touch()
"""


def test_two_runs_recording_into_a_new_output_info_both_keep_their_record(tmp_path):
    """Two processes released together, one round after the other, on Output-info databases without the ``scenario`` class
    (four empty Spine databases, four with no file yet): before, one of the two failed (``UNIQUE constraint failed:
    entity_class.name``, ``table ... already exists``)."""
    rounds = [f"{kind}_{k}.sqlite" for k in range(4) for kind in ("empty", "missing")]
    urls = {db: f"sqlite:///{(tmp_path / db).as_posix()}" for db in rounds}
    for db in rounds:
        if db.startswith("empty"):
            with open_database_mapping(urls[db], create=True):
                pass
    procs = [subprocess.Popen([sys.executable, "-c", _WRITER, str(tmp_path), name, *rounds], cwd=str(REPO),
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8") for name in ("a", "b")]
    time.sleep(3)  # both have imported FlexTool and wait for the start
    for db in rounds:       # a writer that failed has ended: then the other is only let through
        (tmp_path / f"{db}.go").touch()
        while all(p.poll() is None for p in procs) and not all((tmp_path / f"{db}.{name}").exists() for name in ("a", "b")):
            time.sleep(0.01)
    outputs = [p.communicate(timeout=300)[0] for p in procs]
    assert [p.returncode for p in procs] == [0, 0], outputs
    for db in rounds:
        with open_database_mapping(urls[db]) as db_map:
            assert recorded_runs(db_map, "a") == {"a": "/loc/a"}, db
            assert recorded_runs(db_map, "b") == {"b": "/loc/b"}, db
        assert not (tmp_path / f"{db}.record.lock").exists(), db


# ---------------------------------------------------------------------------
# Threads and times
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("script", ["/repo/run_flextool.py", "C:\\repo\\execute_flextool_workflow.py"])
def test_the_root_scripts_take_threads_before_polars(script):
    from flextool import _thread_budget as tb

    assert tb.cli_threads_from_argv([script, "db.sqlite", "--threads", "2"], []) == 2


def test_run_flextool_py_threads_size_polars():
    """``python run_flextool.py ... --threads 2`` (documented): polars gets 2 threads (before: 8 and two false
    warnings)."""
    code = ("import sys; sys.argv = ['/repo/run_flextool.py', 'db.sqlite', '--threads', '2']; import flextool, "
            "polars; print(polars.thread_pool_size())")
    environ = {k: v for k, v in os.environ.items() if k not in ("POLARS_MAX_THREADS", "FLEXTOOL_THREADS")}
    out = subprocess.run([sys.executable, "-c", code], env=environ, capture_output=True, text=True, timeout=180,
                         check=True, encoding="utf-8")
    assert out.stdout.strip().splitlines()[-1] == "2"


def test_the_run_times_are_printed_whole(capsys):
    """12345.678 s: "12345.7 seconds" (``%.4s`` printed "1234")."""
    from flextool.cli.cmd_run_flextool import print_run_end

    print_run_end(12345.678, None)
    assert "--- Full execution time 12345.7 seconds" in capsys.readouterr().out


def test_the_window_passes_its_plot_config_file_as_an_absolute_path(tmp_path, monkeypatch):
    """The Plot settings dialog stores a file relative to the window's working folder; the output and comparison
    processes run in another folder, so the command lines carry the absolute path (before, the relative one, which
    the child did not find and silently replaced by the bundled file)."""
    from flextool.gui.execution_manager._commands import plot_config_path

    monkeypatch.chdir(tmp_path)
    assert plot_config_path("plots/mine.yaml") == tmp_path / "plots" / "mine.yaml"
    assert plot_config_path(str(tmp_path / "x.yaml")) == tmp_path / "x.yaml"
    assert str(plot_config_path("")) == BUNDLED
    assert str(plot_config_path("templates/default_plots.yaml")) == BUNDLED
    assert str(plot_config_path("templates/default_comparison_plots.yaml")) == BUNDLED
