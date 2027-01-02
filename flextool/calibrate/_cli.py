"""Command-line front end for the adequacy-margin calibrator (C2).

Wires the argument surface onto :class:`~flextool.calibrate._loop.CalibConfig`,
runs :func:`~flextool.calibrate._loop.run_calibration`, then renders the
report CSVs and prints the human-readable summary.  Exposed as
``python -m flextool.calibrate`` via :mod:`flextool.calibrate.__main__`.

The calibrator solves ``--iterations + 1`` times (iteration 0 is the
baseline) and, for every shedding node, sizes an ``energy_margin_adder``
increment that injects that node's residual unserved energy back as demand,
damped and guarded against over-build.  This module is the operator's entry
point to that loop.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from flextool.calibrate._loop import (
    CalibConfig,
    CalibError,
    CalibResult,
    run_calibration,
)
from flextool.calibrate._final_outputs import (
    FINAL_WRITE_METHOD_CHOICES,
    write_final_outputs,
)
from flextool.calibrate._report import format_summary, remaining_by_cause, write_report
from flextool.calibrate._sizing import DEFAULT_SIZING, SIZING_MODES
from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.run_input import refuse_nodal_file

DEFAULT_WORK_DIR = Path("calib_work")
DEFAULT_OUT_ROOT = Path("calib_out")
# Small positive default: convergence when total residual unserved energy is
# at/below this many MWh (a single-MWh floor absorbs solver noise).
DEFAULT_SLACK_THRESHOLD_MWH = 1.0

#: Exit codes of ``python -m flextool.calibrate``.  0: the calibration converged; energy that no margin of the
#: calibration can remove may stay unserved (the last line and the report say how much).
EXIT_OK = 0
#: An iteration's solve failed (or was not trusted), its margins could not be written, the calibration was stopped, or a
#: name was refused; the database keeps the latest calibration that finished (the message says when it does not).
EXIT_FAILED = 1
#: The requested final outputs (csv, excel, plots, ...) could not be regenerated; the parquet results are intact.
EXIT_OUTPUT_FAILED = 3
#: The calibration ran out of iterations (or ``timed`` sizing found no time step to place a margin at); its margins
#: are kept in the database.
EXIT_NOT_CONVERGED = 4


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser for the calibrator CLI."""
    parser = argparse.ArgumentParser(
        prog="flextool.calibrate",
        description=(
            "Calibrate per-node energy-margin adders until every node's "
            "residual unserved energy falls to/under the slack threshold, "
            "freezing resource-capped nodes rather than over-building demand."
        ),
        epilog=(
            "Exit codes: 0 converged, also when unserved energy stays that no margin can remove (the last line "
            "and the report say how much and where); 1 a solve failed, the database could not be written or the calibration was stopped; 3 the final "
            "outputs could not be made; 4 not converged: out of iterations, or no time step to place a margin at."
        ),
    )
    parser.add_argument(
        "db",
        help="SpineDB URL (or path) of the model to calibrate.",
    )
    parser.add_argument(
        "scenario",
        help="Name of the scenario (model instance) to calibrate.",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        required=True,
        help=(
            "Number of ADJUSTMENT iterations after the baseline; the loop "
            "runs iterations+1 solves (iteration 0 is the baseline)."
        ),
    )
    parser.add_argument(
        "--slack-threshold",
        type=float,
        default=DEFAULT_SLACK_THRESHOLD_MWH,
        dest="slack_threshold_mwh",
        help=(
            "Convergence threshold in MWh: stop once total residual unserved "
            "energy is at/under this value (default: "
            f"{DEFAULT_SLACK_THRESHOLD_MWH})."
        ),
    )
    parser.add_argument(
        "--stall-fraction",
        type=float,
        default=0.05,
        dest="stall_fraction",
        help=(
            "Over-build guard STALL fraction [0..1]. A shedding node whose "
            "residual unserved energy drops by LESS than this fraction of its "
            "prior gap in response to its own bump is frozen as resource-capped "
            "(margin buys it no adequacy) and reported as needing firm "
            "capacity / imports / storage. HIGHER freezes a stalled node "
            "SOONER; 0.0 disables the guard. Default: 0.05."
        ),
    )
    parser.add_argument(
        "--damping-first-iteration",
        type=float,
        default=1.0,
        dest="damping_first",
        help=(
            "Damping factor lambda applied to the FIRST correction "
            "(increment = lambda * residual / W). 1.0 = full undamped step. "
            "Default: 1.0."
        ),
    )
    parser.add_argument(
        "--damping-remaining-iterations",
        type=float,
        default=0.5,
        dest="damping_remaining",
        help=(
            "Damping factor lambda applied to every correction AFTER the "
            "first; lower damps oscillation as slack nears zero. Default: 0.5."
        ),
    )
    parser.add_argument(
        "--overshoot",
        type=float,
        default=1.0,
        dest="overshoot",
        help=(
            "Planning-margin SAFETY multiplier on the sized margin (default "
            "1.0 = off). A single-year (or single-year representative-period) "
            "model under-estimates true multi-year severity, so a value >1 "
            "deliberately over-provisions: overshoot=1.2 builds ~20%% beyond "
            "the measured slack. Higher builds more headroom for unmodeled "
            "multi-year risk; the right value is MODEL-DEPENDENT."
        ),
    )
    parser.add_argument(
        "--sizing",
        choices=SIZING_MODES,
        default=DEFAULT_SIZING,
        dest="sizing",
        help=(
            "Where the margin goes (default: %(default)s); both inject the "
            "residual's annual energy (times damping and overshoot). 'timed': "
            "at the time steps of the investment solve where the node sheds, "
            "folded from node_slack_up_dt_e onto that solve's time steps. "
            "'uniform': the same constant amount in every time step "
            "(lambda*residual/W)."
        ),
    )
    parser.add_argument(
        "--warm-start-cache-dir",
        type=Path,
        default=None,
        dest="warm_start_cache_dir",
        help=(
            "Directory for the warm-start basis cache shared across "
            "iterations (default: <work-dir>/warm_start_cache)."
        ),
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=DEFAULT_WORK_DIR,
        dest="work_dir",
        help=(
            "Subprocess working directory for the per-iteration solves "
            f"(default: {DEFAULT_WORK_DIR}/)."
        ),
    )
    parser.add_argument(
        "--output-location",
        type=Path,
        default=DEFAULT_OUT_ROOT,
        dest="out_root",
        help=(
            "Output-location root; solve outputs land under "
            "<output-location>/output_parquet/<output-subdir>/ and the report "
            "CSVs under <output-location>/calibration_reports/<output-subdir>/ "
            f"(default: {DEFAULT_OUT_ROOT}/)."
        ),
    )
    parser.add_argument(
        "--output-subdir",
        type=str,
        default=None,
        dest="out_subdir",
        help=(
            "The result folder of the calibration under output_parquet/ and "
            "calibration_reports/ (default: the scenario name).  The FlexTool "
            "window passes <scenario>_<source number>, the folder of the "
            "scenario's regular runs in its project."
        ),
    )
    parser.add_argument(
        "--final-write-methods",
        type=str,
        nargs="+",
        default=["csv"],
        choices=list(FINAL_WRITE_METHOD_CHOICES),
        dest="final_write_methods",
        help=(
            "After the loop, regenerate these output formats from the final "
            "surviving parquet (<output-location>/output_parquet/<output-subdir>/) "
            "WITHOUT re-solving — so the calibrated model's results are "
            "available just like a regular run's. parquet is always present, "
            "so it is not a choice here; the rest derive from it. "
            "Default: csv. Use --skip-final-outputs to leave the results "
            "parquet-only."
        ),
    )
    parser.add_argument(
        "--skip-final-outputs",
        action="store_true",
        dest="skip_final_outputs",
        help=(
            "Do not regenerate any non-parquet outputs after the loop; leave "
            "the results as the parquet tree written by the final solve."
        ),
    )
    parser.add_argument(
        "--results-db-url",
        type=str,
        default=None,
        dest="results_db_url",
        help=(
            "Target SpineDB URL for the 'spinedb' final-write-method (default: "
            "<output-location>/results.sqlite). Only consulted when 'spinedb' "
            "is in --final-write-methods."
        ),
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help=(
            "Archive each iteration's outputs to out_iter_<k>/<output-subdir>/ instead of "
            "clearing them between iterations."
        ),
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Threads for each FlexTool solve of the calibration: FlexTool's data "
            "processing and the solver (passed on as --threads). Default: the "
            "available cores."
        ),
    )
    parser.add_argument(
        "--solver-config-dir",
        type=Path,
        default=None,
        action="append",
        metavar="PATH",
        help=(
            "A folder of the solver option files (highs.opt, gurobi.opt, ...) for each solve (passed on as --solver-config-dir); repeat the flag for several folders, highest first (each solver's file comes from the first folder that has it). Default: each solve finds the folders itself (FLEXTOOL_SOLVER_CONFIG_DIR, next to the input database, its project and workspace)."
        ),
    )
    parser.add_argument(
        "--workspace-solver-config-dir",
        type=Path,
        default=None,
        action="append",
        metavar="PATH",
        help=(
            "A solver option folder the FlexTool window found (its project's, then its workspace's), passed on to "
            "each solve as --workspace-solver-config-dir; repeat for several, highest first. Its files are trusted "
            "only when this computer set its workspace or project up."
        ),
    )
    return parser


def _config_from_args(args: argparse.Namespace) -> CalibConfig:
    """Translate parsed args into a :class:`CalibConfig`.

    Fills the warm-start cache default relative to the work dir when the
    operator did not pin one.
    """
    warm_start_cache_dir = args.warm_start_cache_dir
    if warm_start_cache_dir is None:
        warm_start_cache_dir = Path(args.work_dir) / "warm_start_cache"
    # --skip-final-outputs wins over any requested formats.
    final_write_methods = (
        () if args.skip_final_outputs else tuple(args.final_write_methods)
    )
    return CalibConfig(
        iterations=args.iterations,
        slack_threshold_mwh=args.slack_threshold_mwh,
        damping_first=args.damping_first,
        damping_remaining=args.damping_remaining,
        warm_start_cache_dir=Path(warm_start_cache_dir),
        work_dir=Path(args.work_dir),
        out_root=Path(args.out_root),
        out_subdir=args.out_subdir,
        debug=args.debug,
        sizing=args.sizing,
        overshoot=args.overshoot,
        stall_fraction=args.stall_fraction,
        final_write_methods=final_write_methods,
        threads=args.threads if args.threads is not None and args.threads >= 1 else None,
        solver_config_dir=tuple(args.solver_config_dir) if args.solver_config_dir else None,
        workspace_solver_config_dir=(
            tuple(args.workspace_solver_config_dir) if args.workspace_solver_config_dir else None),
    )


def main(argv: list[str] | None = None) -> int:
    """Run the calibrator from the command line.

    Parses *argv* (or ``sys.argv``), runs the calibration, writes the report
    CSVs under ``<output-location>/calibration_reports/<output-subdir>/``, prints the
    summary to stdout, and (unless ``--skip-final-outputs``) regenerates the
    requested non-parquet output formats from the final surviving parquet
    without re-solving.

    Returns :data:`EXIT_OK` for a converged calibration (a stalled one ends with a
    line that gives the energy that stays unserved); :data:`EXIT_FAILED` on a
    fail-closed solve, a stop or Ctrl+C (:class:`CalibError`, the reason on stderr);
    :data:`EXIT_OUTPUT_FAILED` when the final outputs could not be regenerated;
    :data:`EXIT_NOT_CONVERGED` when it ran out of iterations or could place no
    margin.  Each non-zero exit says why on stderr.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    refuse_nodal_file(args.db)
    # The scenario name (or --output-subdir) becomes folder names (output_parquet/<folder>/,
    # calibration_reports/<folder>/).
    from flextool.safe_names import UnsafeNameError, check_output_name
    try:
        check_output_name(args.scenario, "scenario name")
        if args.out_subdir is not None:
            check_output_name(args.out_subdir, "--output-subdir name")
    except UnsafeNameError as exc:
        print(f"calibration failed: {exc}", file=sys.stderr)
        return EXIT_FAILED
    config = _config_from_args(args)

    try:
        result: CalibResult = run_calibration(args.db, args.scenario, config)
    except (CalibError, FlexToolConfigError) as exc:    # the second: a database that cannot be run
        print(f"calibration failed: {exc}", file=sys.stderr)
        return EXIT_FAILED
    except KeyboardInterrupt:
        print("calibration failed: stopped with Ctrl+C before it changed the database", file=sys.stderr)
        return EXIT_FAILED

    # Namespace the report CSVs by the result folder (matching output_parquet/<folder>/)
    # so calibrating several scenarios (or one scenario of several sources) into one
    # shared output-location root does not overwrite one report with the next.
    folder = config.folder(args.scenario)
    report_dir = config.report_dir(args.scenario)
    write_report(result, out_dir=report_dir)
    print(format_summary(result))
    print(f"\nReport CSVs written under {report_dir}/")

    # Regenerate the requested regular output formats from the final surviving
    # parquet (no re-solve).  A failure fails the run (the parquet stays).
    exit_code = EXIT_OK
    if config.final_write_methods:
        try:
            written = write_final_outputs(
                config.out_root,
                args.scenario,
                config.final_write_methods,
                subdir=folder,
                results_db_url=args.results_db_url,
            )
            print(
                f"Final outputs ({', '.join(written)}) regenerated from parquet "
                f"under {config.out_root}/"
            )
        except KeyboardInterrupt:
            print("calibration outputs failed: stopped with Ctrl+C.  The calibration had finished: its margins are in the "
                  "database.", file=sys.stderr)
            return EXIT_OUTPUT_FAILED
        except Exception as exc:  # noqa: BLE001 — any failure of the regeneration fails the run, said
            print(
                f"calibration outputs failed: could not regenerate "
                f"{', '.join(config.final_write_methods)} from parquet: {exc}. "
                f"The parquet results under {config.out_root}/output_parquet/"
                f"{folder}/ are intact.",
                file=sys.stderr,
            )
            exit_code = EXIT_OUTPUT_FAILED
    if not result.converged:
        print(
            f"calibration not converged ({result.stop_reason}): "
            f"{result.remaining_unserved:,.1f} MWh still unserved; the margins of the last solve are "
            f"kept in the database (see the summary above).",
            file=sys.stderr,
        )
        if exit_code == EXIT_OK:
            exit_code = EXIT_NOT_CONVERGED
    elif result.stop_reason == "stalled":
        # The last line, on stdout as the summary: a buffered stdout must not put the summary after it.
        print(
            f"calibration converged, but {result.remaining_unserved:,.1f} MWh is still unserved and the "
            f"calibration cannot remove it: {remaining_by_cause(result)}."
        )
    return exit_code


__all__ = ["build_parser", "main"]
