"""Unit tests for the calibrator CLI (C2) — no solver.

The solve is stubbed: :func:`run_calibration` is patched to a spy that
returns a canned :class:`CalibResult`, so these tests exercise the argument
surface, the config translation, report writing and summary printing without
launching any subprocess.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from flextool.calibrate import _cli
from flextool.calibrate._loop import CalibConfig, CalibError, CalibResult, IterRecord
from flextool.calibrate._report import LONG_FILENAME, SUMMARY_FILENAME


def _canned_result(stop_reason: str = "converged", unserved: float = 0.0) -> CalibResult:
    rec = IterRecord(
        iteration=0,
        adders={},
        residual={"west": unserved},
        curtailment={"west": 0.0},
        penalty_total=0.0,
        penalty_by_node={"west": 0.0},
    )
    return CalibResult(
        converged=stop_reason == "converged",
        iterations_run=1,
        final_adders={},
        trajectory=[rec],
        guard_flagged_nodes=[],
        stop_reason=stop_reason,
    )


def test_build_parser_defaults():
    parser = _cli.build_parser()
    args = parser.parse_args(["mydb.sqlite", "scenA", "--iterations", "3"])
    assert args.db == "mydb.sqlite"
    assert args.scenario == "scenA"
    assert args.iterations == 3
    assert args.slack_threshold_mwh == _cli.DEFAULT_SLACK_THRESHOLD_MWH
    assert args.damping_first == 1.0
    assert args.damping_remaining == 0.5
    assert args.warm_start_cache_dir is None
    assert args.work_dir == _cli.DEFAULT_WORK_DIR
    assert args.out_root == _cli.DEFAULT_OUT_ROOT
    assert args.debug is False
    # Final outputs default to regenerating csv from the surviving parquet; the
    # skip flag defaults off and no explicit results-db is set.
    assert args.final_write_methods == ["csv"]
    assert args.skip_final_outputs is False
    assert args.results_db_url is None
    # Sizing defaults to the timed placement, the calibrator's one default.
    assert args.sizing == "timed"
    # Overshoot safety multiplier defaults to off (1.0); guard stall fraction
    # defaults to 0.05.
    assert args.overshoot == 1.0
    assert args.stall_fraction == 0.05


def test_overshoot_and_stall_fraction_parse_and_thread():
    parser = _cli.build_parser()
    args = parser.parse_args(
        [
            "db.sqlite", "scen", "--iterations", "1",
            "--overshoot", "1.2", "--stall-fraction", "0.2",
        ]
    )
    assert args.overshoot == 1.2
    assert args.stall_fraction == 0.2
    cfg = _cli._config_from_args(args)
    assert cfg.overshoot == 1.2
    assert cfg.stall_fraction == 0.2


def test_overshoot_and_stall_fraction_config_defaults():
    parser = _cli.build_parser()
    args = parser.parse_args(["db.sqlite", "scen", "--iterations", "1"])
    cfg = _cli._config_from_args(args)
    assert cfg.overshoot == 1.0
    assert cfg.stall_fraction == 0.05


def test_sizing_flag_parses_and_threads():
    parser = _cli.build_parser()
    args = parser.parse_args(
        ["db.sqlite", "scen", "--iterations", "1", "--sizing", "timed"]
    )
    assert args.sizing == "timed"
    assert _cli._config_from_args(args).sizing == "timed"


def test_sizing_flag_rejects_unknown():
    parser = _cli.build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(
            ["db.sqlite", "scen", "--iterations", "1", "--sizing", "bogus"]
        )


def test_build_parser_all_flags():
    parser = _cli.build_parser()
    args = parser.parse_args(
        [
            "db.sqlite",
            "scen",
            "--iterations",
            "5",
            "--slack-threshold",
            "2.5",
            "--damping-first-iteration",
            "0.8",
            "--damping-remaining-iterations",
            "0.3",
            "--warm-start-cache-dir",
            "/tmp/wc",
            "--work-dir",
            "/tmp/wk",
            "--output-location",
            "/tmp/out",
            "--debug",
        ]
    )
    assert args.iterations == 5
    assert args.slack_threshold_mwh == 2.5
    assert args.damping_first == 0.8
    assert args.damping_remaining == 0.3
    assert args.warm_start_cache_dir == Path("/tmp/wc")
    assert args.work_dir == Path("/tmp/wk")
    assert args.out_root == Path("/tmp/out")
    assert args.debug is True


def test_iterations_required():
    parser = _cli.build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["db.sqlite", "scen"])


def test_config_from_args_warm_start_default():
    parser = _cli.build_parser()
    args = parser.parse_args(
        ["db.sqlite", "scen", "--iterations", "1", "--work-dir", "/tmp/wk"]
    )
    config = _cli._config_from_args(args)
    assert isinstance(config, CalibConfig)
    # Warm-start cache defaults relative to the work dir.
    assert config.warm_start_cache_dir == Path("/tmp/wk") / "warm_start_cache"
    # Final outputs default to csv (regenerated from parquet post-loop).
    assert config.final_write_methods == ("csv",)


def test_config_from_args_final_write_methods_explicit():
    parser = _cli.build_parser()
    args = parser.parse_args(
        [
            "db.sqlite",
            "scen",
            "--iterations",
            "1",
            "--final-write-methods",
            "excel",
            "spinedb",
        ]
    )
    config = _cli._config_from_args(args)
    assert config.final_write_methods == ("excel", "spinedb")


def test_config_from_args_skip_final_outputs_wins():
    parser = _cli.build_parser()
    args = parser.parse_args(
        [
            "db.sqlite",
            "scen",
            "--iterations",
            "1",
            "--final-write-methods",
            "excel",
            "--skip-final-outputs",
        ]
    )
    config = _cli._config_from_args(args)
    # The skip flag overrides any requested formats.
    assert config.final_write_methods == ()


def test_final_write_methods_rejects_parquet():
    parser = _cli.build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(
            ["db.sqlite", "scen", "--iterations", "1",
             "--final-write-methods", "parquet"]
        )


def test_main_success_writes_report_and_prints(tmp_path, monkeypatch, capsys):
    captured = {}

    def _stub(url, scenario, config):
        captured["url"] = url
        captured["scenario"] = scenario
        captured["config"] = config
        return _canned_result()

    monkeypatch.setattr(_cli, "run_calibration", _stub)

    # Stub the parquet replay: this suite never solves, so there is no parquet
    # tree to regenerate from. Record the call to assert the wiring.
    final = {}

    def _final(out_root, scenario, methods, *, subdir=None, results_db_url=None):
        final["out_root"] = out_root
        final["scenario"] = scenario
        final["subdir"] = subdir
        final["methods"] = methods
        final["results_db_url"] = results_db_url
        return list(methods)

    monkeypatch.setattr(_cli, "write_final_outputs", _final)

    out_root = tmp_path / "out"
    rc = _cli.main(
        [
            "db.sqlite",
            "scenA",
            "--iterations",
            "2",
            "--slack-threshold",
            "3.0",
            "--work-dir",
            str(tmp_path / "wk"),
            "--output-location",
            str(out_root),
        ]
    )

    assert rc == 0
    # The default final-write step ran with the scenario's parquet tree.
    assert final["scenario"] == "scenA"
    assert final["subdir"] == "scenA"            # no --output-subdir: the scenario name
    assert final["out_root"] == out_root
    assert final["methods"] == ("csv",)
    # The config passed to the (stubbed) solve carries the parsed flags.
    cfg = captured["config"]
    assert captured["url"] == "db.sqlite"
    assert captured["scenario"] == "scenA"
    assert cfg.iterations == 2
    assert cfg.slack_threshold_mwh == 3.0
    assert cfg.out_root == out_root
    assert cfg.warm_start_cache_dir == (tmp_path / "wk") / "warm_start_cache"

    # Report CSVs were written under <out_root>/calibration_reports/<scenario>/.
    report_dir = out_root / "calibration_reports" / "scenA"
    assert (report_dir / LONG_FILENAME).exists()
    assert (report_dir / SUMMARY_FILENAME).exists()

    # Summary printed to stdout.
    out = capsys.readouterr().out
    assert "CONVERGED" in out


def test_main_output_subdir_names_every_folder_of_the_calibration(tmp_path, monkeypatch, capsys):
    """``--output-subdir base_2`` (the window's ``<scenario>_<source>``): the config, the report folder and the
    final-output replay all use ``base_2``, never the bare ``base``."""
    captured = {}
    monkeypatch.setattr(_cli, "run_calibration",
                        lambda url, scenario, config: captured.setdefault("config", config) and _canned_result())

    def _final(out_root, scenario, methods, *, subdir=None, results_db_url=None):
        captured["final"] = (scenario, subdir)
        return list(methods)

    monkeypatch.setattr(_cli, "write_final_outputs", _final)
    out_root = tmp_path / "out"
    rc = _cli.main(["db.sqlite", "base", "--iterations", "1", "--output-location", str(out_root),
                    "--output-subdir", "base_2"])
    assert rc == 0
    assert captured["config"].out_subdir == "base_2"
    assert captured["final"] == ("base", "base_2")
    assert (out_root / "calibration_reports" / "base_2" / SUMMARY_FILENAME).exists()
    assert not (out_root / "calibration_reports" / "base").exists()


def test_main_refuses_an_output_subdir_that_is_no_folder_name(tmp_path, capsys):
    rc = _cli.main(["db.sqlite", "base", "--iterations", "1", "--output-location", str(tmp_path),
                    "--output-subdir", "../escape"])
    assert rc == 1
    assert "--output-subdir name" in capsys.readouterr().err


def test_main_skip_final_outputs_does_not_replay(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(
        _cli, "run_calibration", lambda url, sc, cfg: _canned_result()
    )

    called = {"n": 0}

    def _final(*a, **k):
        called["n"] += 1
        return []

    monkeypatch.setattr(_cli, "write_final_outputs", _final)

    rc = _cli.main(
        [
            "db.sqlite",
            "scenA",
            "--iterations",
            "1",
            "--output-location",
            str(tmp_path / "out"),
            "--skip-final-outputs",
        ]
    )
    assert rc == 0
    # An empty final_write_methods short-circuits before the replay call.
    assert called["n"] == 0


def test_main_final_output_failure_fails_the_run(tmp_path, monkeypatch, capsys):
    """The requested csv / excel / plots could not be made: exit 3 with the reason (before: a warning, exit 0, a
    green job in the window with no files)."""
    monkeypatch.setattr(
        _cli, "run_calibration", lambda url, sc, cfg: _canned_result()
    )

    def _boom(*a, **k):
        raise FileNotFoundError("no parquet to replay")

    monkeypatch.setattr(_cli, "write_final_outputs", _boom)

    rc = _cli.main(
        [
            "db.sqlite",
            "scenA",
            "--iterations",
            "1",
            "--output-location",
            str(tmp_path / "out"),
        ]
    )
    assert rc == _cli.EXIT_OUTPUT_FAILED == 3
    err = capsys.readouterr().err
    assert "could not regenerate csv from parquet: no parquet to replay" in err
    assert "are intact" in err


@pytest.mark.parametrize("stop_reason", ["stalled", "budget_exhausted"])
def test_main_not_converged_exits_4(tmp_path, monkeypatch, capsys, stop_reason):
    """A calibration that ends above the threshold (stalled, or out of iterations) exits 4 and says so; its
    report and outputs are still written."""
    monkeypatch.setattr(_cli, "run_calibration", lambda url, sc, cfg: _canned_result(stop_reason, 12.5))
    monkeypatch.setattr(_cli, "write_final_outputs", lambda *a, **k: ["csv"])
    rc = _cli.main(["db.sqlite", "scenA", "--iterations", "1", "--output-location", str(tmp_path / "out")])
    assert rc == _cli.EXIT_NOT_CONVERGED == 4
    assert f"calibration not converged ({stop_reason}): 12.5 MWh still unserved" in capsys.readouterr().err
    assert (tmp_path / "out" / "calibration_reports" / "scenA").is_dir()


def test_main_calib_error_returns_nonzero(tmp_path, monkeypatch, capsys):
    def _boom(url, scenario, config):
        raise CalibError("iteration 0 solve not trusted: missing output")

    monkeypatch.setattr(_cli, "run_calibration", _boom)

    rc = _cli.main(
        [
            "db.sqlite",
            "scenA",
            "--iterations",
            "1",
            "--output-location",
            str(tmp_path / "out"),
        ]
    )
    assert rc == 1
    err = capsys.readouterr().err
    assert "calibration failed" in err
    assert "missing output" in err
