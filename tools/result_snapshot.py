"""The results of kept solves, written again by the code of this checkout, and a strict compare of two such sets.

The solves of a fixture are run once and kept (:func:`keep`): what ``write_outputs`` gets from them.  Each version of the result
code then writes every format from the same solves, so a difference comes from the result code, not from a solver::

    python tools/result_snapshot.py keep KEPT [--fixtures a,b] [-j N]      # solve and keep (default: FIXTURES)
    python tools/result_snapshot.py keep-run KEPT NAME -- URL --scenario-name S [flextool-run options]
    python tools/result_snapshot.py write KEPT OUT [--fixtures a,b] [--formats parquet,csv] [-j N]
    python tools/result_snapshot.py compare A B [--fixtures a,b] [--accept PATTERN]
    python tools/result_snapshot.py tables OUT                              # which tables have rows, and in which fixtures

``write`` gives ``OUT/<name>/`` with parquet files, plot plans, CSV files, a workbook and a results database, and
``OUT/_comparison/`` with the comparison of three of them (:data:`COMPARED`).  Every process has one thread and
``PYTHONHASHSEED=0``.  ``compare`` (:mod:`result_compare`) fails on another order, type, label or empty cell.
The kept files hold objects of the engine: they fit the engine code that kept them.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import copy
import os
import pickle
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lp_snapshot import own_engine_path, own_tree_env  # noqa: E402  (puts this checkout first on sys.path)

#: Fixtures whose tables cover the result code: the first fifteen have rows in every table that some fixture of
#: ``lp_snapshot`` fills (148); the others add rolls inside rolls, forecasts, features a solve left out, online units, and
#: (``plot_snapshot``'s fixture) periods and steps whose order in the run is not that of their names.  The next four have steps or periods
#: that no solve realizes: two single solves with look-ahead periods (the parameters then have every step of the solve, the variables the
#: realized ones), rolls that look ahead within a period (cut to the realized steps in both) and a stochastic solve with forecasts.  In
#: the last two a solve has no row in some price tables, and no period is realized.
FIXTURES: tuple[str, ...] = (
    "storage_ties", "test_a_lot", "market_fixes", "dc_opf_test", "capacity_margin", "lh2_three_region_rp_invest", "profile_fees_soft",
    "co2_period_rolling", "network_coal_wind_reserve_n_1", "user_constraint_capacity_fees", "user_constraint_senses",
    "coarse_nonsync_internal_dc", "co2_cap_minload", "chp_misc", "nested_follow_quantity",
    "nested_rolling_storage_uc", "stochastic_1_week_rolling_wind", "reduce_online_w2", "uc_midhorizon_input", "conn_online_regular",
    "relabelled_multi_year",
    "wind_battery_invest", "look_ahead_periods", "ramp_rolling", "rp_stoch_midhorizon",
    "free_in_later_solves", "stoch_two_period",
)
#: Benders solves without a result of their final solve, by their name in ``tests/engine/test_benders_final_solve.RUNS``: a run
#: with investments only, and one after a solve with a dispatch.
BENDERS = {"benders_investment_only": "ret_off", "benders_after_dispatch": "last_off"}
#: The runs of the comparison.
COMPARED = ("storage_ties", "co2_period_rolling", "network_coal_wind_reserve_n_1")
FORMATS = ("parquet", "csv", "excel", "spinedb")
_FACTS = ("scenario_name", "solve_name", "last_solve_investment_only")
_OUTPUT_CONFIG = REPO / "flextool" / "schemas" / "default_plots.yaml"


# -- keeping solves ------------------------------------------------------------------------------------------------

def _keeping(folder: Path):
    """Let this process's ``write_outputs`` keep its input in *folder* and write nothing."""
    from flextool.process_outputs import write_outputs as module

    def keep(scenario_name, **given):
        solution = copy.copy(given["solution"])
        solution.highs = solution._highs_name_passer = None     # the solver's handles cannot be kept, and no result reads them
        facts = {"scenario_name": scenario_name, **{k: given[k] for k in _FACTS if k in given}}
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copytree(given["raw_output_dir"], folder / "output_raw", dirs_exist_ok=True,
                        ignore=lambda _, names: [n for n in names if n != "rolls.arrows"])
        with open(folder / "solves.pickle", "wb") as file:
            pickle.dump({**facts, "flex_data": given["flex_data"], "flex_data_provider": given["flex_data_provider"],
                         "solution": solution}, file, protocol=5)

    module.write_outputs = keep


def _keep_worker(folder: Path, arguments: list[str]) -> None:
    _keeping(folder)
    with tempfile.TemporaryDirectory(prefix="result_snapshot_") as tmp:
        if folder.name in BENDERS:
            arguments = _benders_arguments(BENDERS[folder.name], Path(tmp))
        if arguments:                                                           # the arguments of flextool-run
            from flextool.cli.cmd_run_flextool import main as run

            sys.argv = ["flextool-run", *arguments, "--work-folder", f"{tmp}/work", "--output-location", f"{tmp}/out",
                        "--write-methods", "parquet", "--threads", "1", "--highs-threads", "1"]
            run()
            return
        from output_snapshot import TESTS_DIR, _build_fixture_db, _run_cli_like
        from plot_snapshot_parts.fixtures import fixture as fixture_named

        sys.path.insert(0, str(TESTS_DIR))
        fixture = fixture_named(folder.name)
        url, _ = _build_fixture_db(fixture, Path(tmp), "fixture")
        (Path(tmp) / "solver_config").mkdir()
        shutil.copy(TESTS_DIR / "highs.opt", Path(tmp) / "solver_config" / "highs.opt")
        (Path(tmp) / "work").mkdir()
        _run_cli_like(url, fixture.scenario, Path(tmp) / "work", Path(tmp) / "solver_config")


def _benders_arguments(run: str, folder: Path) -> list[str]:
    """The database of *run* made in *folder*, as the arguments of flextool-run."""
    sys.path[:0] = [str(REPO / "tests" / "engine"), str(REPO / "tests"), str(REPO)]
    from tests.engine._unit_db import make_db
    from tests.engine.test_benders_final_solve import RUNS

    class Folders:
        """What ``make_db`` needs of pytest's ``tmp_path_factory``."""

        def mktemp(self, name: str, **_) -> Path:
            return Path(tempfile.mkdtemp(prefix=name, dir=folder))

    fixture, chain, values, flags = RUNS[run]
    url, scenario = make_db(Folders(), alt="p", values=values, base_chain=chain, fixture_json=fixture)
    return [url, "--scenario-name", scenario, *flags]


# -- writing results -----------------------------------------------------------------------------------------------

def _write_worker(kept: Path, out: Path, formats: list[str]) -> None:
    from flextool.process_outputs.write_outputs import write_outputs

    with open(kept / "solves.pickle", "rb") as file:
        given = pickle.load(file)
    started = time.perf_counter()
    write_outputs(given.pop("scenario_name"), subdir=out.name, output_location=str(out), output_config_path=str(_OUTPUT_CONFIG),
                  raw_output_dir=str(kept / "output_raw"), write_methods=formats, **given)
    print(f"seconds in write_outputs: {time.perf_counter() - started:.2f}")


def _comparison_worker(root: Path) -> None:
    from flextool.scenario_comparison.orchestrator import run

    folders = {name: str(root / name) for name in COMPARED if (root / name / "output_parquet" / name).is_dir()}
    out = root / "_comparison"
    run(None, "output_parquet", str(out / "plots"), str(_OUTPUT_CONFIG), ["default"], [0, 167], True, True, True, scenario_folders=folders,
        excel_dir=str(out), write_plot_data=True, comparison_parquet_dir=str(out / "parquet"))
    for path in [*out.rglob("*.png")]:                                          # the drawn data stands beside each as a CSV
        path.unlink()


# -- the command line ----------------------------------------------------------------------------------------------

def _start(log: Path, *arguments: str) -> tuple[str, int, float]:
    """Run a worker of this file in a process of its own, its output in *log*."""
    env = {**own_tree_env(dict(os.environ)), "PYTHONHASHSEED": "0", "POLARS_MAX_THREADS": "1", "FLEXTOOL_THREADS": "1",
           "FLEXTOOL_SKIP_SOLVER_PROBE": "1", "PYTHONIOENCODING": "utf-8"}
    began = time.monotonic()
    done = subprocess.run([sys.executable, str(Path(__file__).resolve()), "_worker", *arguments], env=env, cwd=str(REPO),
                          capture_output=True, text=True, encoding="utf-8", errors="replace")
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(f"{done.stdout}\n{done.stderr}", encoding="utf-8")
    if done.returncode:
        print(f"{log.stem}: FAILED, see {log}\n{done.stderr.strip()[-1500:]}", file=sys.stderr)
    return log.stem, done.returncode, time.monotonic() - began


def _start_all(jobs: int, logs: Path, work: list[tuple[str, list[str]]]) -> int:
    failed = 0
    with cf.ThreadPoolExecutor(max_workers=jobs) as pool:
        for done in cf.as_completed([pool.submit(_start, logs / f"{name}.log", *arguments) for name, arguments in work]):
            name, code, seconds = done.result()
            failed += bool(code)
            print(f"{name:45s} {'ok' if not code else 'FAILED':8s}{seconds:7.1f} s", flush=True)
    return failed


def _names(given: str, default) -> list[str]:
    return [n.strip() for n in given.split(",") if n.strip()] or list(default)


def _kept_names(root: Path) -> list[str]:
    return sorted(p.parent.name for p in root.glob("*/solves.pickle"))


def cmd_keep(args) -> int:
    root = Path(args.kept).resolve()
    if args.cmd == "keep-run":
        return bool(_start_all(1, root / "_logs", [(args.name, ["keep", str(root / args.name), *args.arguments])]))
    names = _names(args.fixtures, (*FIXTURES, *BENDERS))
    return bool(_start_all(args.jobs, root / "_logs", [(n, ["keep", str(root / n)]) for n in names]))


def cmd_write(args) -> int:
    kept, out = Path(args.kept).resolve(), Path(args.out).resolve()
    names = _names(args.fixtures, _kept_names(kept))
    for name in names:
        shutil.rmtree(out / name, ignore_errors=True)
    failed = _start_all(args.jobs, out / "_logs", [(n, ["write", str(kept / n), str(out / n), args.formats]) for n in names])
    if set(COMPARED) <= set(names) and "parquet" in args.formats:
        shutil.rmtree(out / "_comparison", ignore_errors=True)
        failed += _start_all(1, out / "_logs", [("_comparison", ["comparison", str(out)])])
    return bool(failed)


def cmd_compare(args) -> int:
    from result_compare import compare_trees, lines_of

    a, b = Path(args.a).resolve(), Path(args.b).resolve()
    have = [{p.name for p in r.iterdir() if p.is_dir() and p.name != "_logs"} for r in (a, b)]
    failed = 0
    for name in _names(args.fixtures, sorted(have[0] | have[1])):
        if not (a / name).is_dir() or not (b / name).is_dir():
            print(f"{name}: MISSING in {a if not (a / name).is_dir() else b}")
            failed += 1
            continue
        count, differences = compare_trees(a / name, b / name)
        lines, faults = lines_of(differences, re.compile(args.accept) if args.accept else None)
        failed += bool(faults) or not count
        print(f"{name}: {count} files, {faults} with a fault, {len(differences)} not the same bytes in value")
        print("\n".join(lines), end="\n" if lines else "")
    print("FAILED" if failed else "equal")
    return bool(failed)


def cmd_tables(args) -> int:
    import polars as pl

    where: dict[str, list[str]] = {}
    for path in sorted(Path(args.out).glob("*/output_parquet/*/*.parquet")):
        frame = pl.read_parquet(path)
        where.setdefault(path.stem, [])
        if frame.height and frame.width > 1:
            where[path.stem].append(path.parent.name)
    for name, fixtures in sorted(where.items()):
        print(f"{name:55s} {len(fixtures):3d}  {', '.join(fixtures[:4])}")
    return 0


def _worker(arguments: list[str]) -> int:
    print(f"engine: {own_engine_path()}")
    task, *rest = arguments
    if task == "keep":
        _keep_worker(Path(rest[0]), rest[1:])
    elif task == "write":
        _write_worker(Path(rest[0]), Path(rest[1]), rest[2].split(","))
    else:
        _comparison_worker(Path(rest[0]))
    return 0


def main(argv: "list[str] | None" = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["_worker"]:
        return _worker(argv[1:])
    split = argv.index("--") if "--" in argv else len(argv)
    argv, passed = argv[:split], argv[split + 1:]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="cmd", required=True)
    for name, run, places in (("keep", cmd_keep, ("kept",)), ("keep-run", cmd_keep, ("kept", "name")), ("write", cmd_write, ("kept", "out")),
                              ("compare", cmd_compare, ("a", "b")), ("tables", cmd_tables, ("out",))):
        command = commands.add_parser(name)
        for place in places:
            command.add_argument(place)
        command.add_argument("--fixtures", default="", help="names, separated by commas")
        command.add_argument("-j", "--jobs", type=int, default=4)
        command.add_argument("--formats", default=",".join(FORMATS))
        command.add_argument("--accept", default="", help="a pattern of explained faults, on '<file>: <fault>'")
        command.set_defaults(run=run)
    args = parser.parse_args(argv)
    args.arguments = passed
    return args.run(args)


if __name__ == "__main__":
    raise SystemExit(main())
