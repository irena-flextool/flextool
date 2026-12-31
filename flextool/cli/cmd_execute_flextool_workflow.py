#!/usr/bin/env python3
"""
FlexTool Workflow Orchestrator

Runs the FlexTool workflow in two phases:
1. Input preparation (optional): convert tabular data into a FlexTool input
   database. Runs only when --tabular-file-path or --csv-directory-path is
   given; otherwise the existing input database is used as-is.  Either way, an input
   database older than this FlexTool is migrated before the model runs (a frozen one is
   refused: migrate a copy with ``flextool-migrate-database DB --copy-to NEW.sqlite``).
2. Model execution + output write: run the optimisation model and write
   results in the requested formats (--write-methods; by default those of
   flextool-run: plot and parquet).
"""

import argparse
import logging
import subprocess
import sys

from flextool.cli._console import run_tool
from flextool._child_python import child_env, python_module_argv
from flextool.process_inputs.refused_items import SKIP_REFUSED, SKIP_REFUSED_HELP
from flextool.update_flextool.ensure_settings_db import ensure_settings_db


def run_flextool_args(args: argparse.Namespace, *, output_subdir: str) -> list[str]:
    """The ``cmd_run_flextool`` arguments of the model-execution phase.

    The workflow's only run option is ``--threads``, passed on as given; otherwise the child run inherits this
    process's environment unchanged, so solver settings given as environment variables reach it as set.
    ``--write-methods`` and ``--output-config`` are passed only when given: the run applies its own defaults (and
    resolves the configuration file, refusing one that does not exist).  The run records ``workflow`` as its
    launcher (``--run-launcher``).
    """
    argv = [args.input_db_url, args.output_db_url,
            '--scenario-name', args.scenario_name,
            '--output-subdir', output_subdir]
    if args.write_methods:
        argv.extend(['--write-methods', *args.write_methods])
    if args.output_config:
        argv.extend(['--output-config', args.output_config])
    if args.debug != 'off':
        argv.append(f'--debug={args.debug}')
    if args.threads is not None:
        argv.extend(['--threads', str(args.threads)])
    argv.extend(['--run-launcher', 'workflow'])
    return argv


def build_parser() -> argparse.ArgumentParser:
    """The ``cmd_execute_flextool_workflow`` command line."""
    parser = argparse.ArgumentParser(
        description='Execute complete FlexTool workflow',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Full workflow with Excel input
  python execute_flextool_workflow.py input.sqlite results.sqlite my_scenario --tabular-file-path input.xlsx

  # Full workflow with CSV input
  python execute_flextool_workflow.py input.sqlite results.sqlite my_scenario --csv-directory-path input_data/

  # Use an existing input database (no tabular/csv source -> input prep is skipped)
  python execute_flextool_workflow.py input.sqlite results.sqlite my_scenario

  # CSV files as well as the default plots and parquet
  python execute_flextool_workflow.py input.sqlite results.sqlite my_scenario --write-methods plot parquet csv
        """
    )

    # Required arguments
    parser.add_argument('input_db_url', help='Input database URL (e.g., sqlite:///input.sqlite or input.sqlite)')
    parser.add_argument('output_db_url', help='Output database URL for storing result metadata')
    parser.add_argument('scenario_name', help='Name of the scenario to execute')

    # Input phase arguments. Presence of either flag triggers Phase 1
    # (input preparation); when neither is given, the existing input
    # database is used as-is.
    input_group = parser.add_mutually_exclusive_group()
    input_group.add_argument('--tabular-file-path', help='Path to Excel/ODS input file')
    input_group.add_argument('--csv-directory-path', help='Path to directory containing CSV input files')
    parser.add_argument(SKIP_REFUSED, action='store_true', help=f'{SKIP_REFUSED_HELP}. Not for FlexTool 2.x and 3.x inputs.')

    # Output controls — forwarded to cmd_run_flextool, which writes
    # outputs inline using the live in-memory flex_data + solution.
    parser.add_argument('--write-methods', nargs='+',
                        default=None,
                        choices=['plot', 'parquet', 'excel', 'csv', 'spinedb'],
                        help="Output formats to generate (default: flextool-run's, plot parquet).")
    parser.add_argument('--output-subdir', help='Subdirectory for output files (default: scenario_name)')
    parser.add_argument('--output-config', default=None,
                        help='Path to output configuration YAML file (default: the bundled '
                             'flextool/schemas/default_plots.yaml); a file that does not exist stops the run')

    # Additional options
    parser.add_argument('--debug',
                        nargs='?',
                        const='basic',
                        default='off',
                        choices=['off', 'basic', 'full'],
                        metavar='LEVEL',
                        help='Diagnostic verbosity level passed through '
                             'to cmd_run_flextool.  Bare ``--debug`` '
                             'selects ``basic``.  See cmd_run_flextool '
                             '--help for level semantics.')
    parser.add_argument('--threads', type=int, default=None, metavar='N',
                        help="Threads for the FlexTool run: FlexTool's data processing and the solver "
                             "(passed on to cmd_run_flextool --threads).  Default: the available cores.")

    return parser


def main():
    args = build_parser().parse_args()

    # Self-heal missing lightweight settings DBs so fresh clones don't
    # fail opaquely when the user forgot to run `flextool-update`. Only
    # seeds output_info / output_settings / comparison_settings by
    # basename; other paths are left untouched.
    for _candidate in (args.output_db_url,):
        try:
            ensure_settings_db(_candidate)
        except Exception as _exc:
            logging.warning("Failed to auto-seed %s: %s", _candidate, _exc)

    # Phase 1 runs only when a tabular/csv source is provided; otherwise
    # the existing input database is used as-is.
    run_input_prep = bool(args.tabular_file_path or args.csv_directory_path)

    # Set default output subdirectory to scenario name if not specified
    output_subdir = args.output_subdir if args.output_subdir else args.scenario_name

    # Phase 1: Input Preparation
    if run_input_prep:
        print(f"\n{'='*70}")
        print("PHASE 1: PREPARING INPUT DATA")
        print(f"{'='*70}")
        if args.tabular_file_path:
            print(f"  Input file:  {args.tabular_file_path}")
        else:
            print(f"  Input directory: {args.csv_directory_path}")
        print(f"  Target DB:   {args.input_db_url}")
        print()

        cmd = python_module_argv('flextool.cli.cmd_read_tabular_input', args.input_db_url)
        if args.tabular_file_path:
            cmd.extend(['--tabular-file-path', args.tabular_file_path])
        else:
            cmd.extend(['--csv-directory-path', args.csv_directory_path])
        if args.skip_refused:
            cmd.append(SKIP_REFUSED)

        result = subprocess.run(cmd, env=child_env())
        if result.returncode != 0:
            print("\n" + "="*70)
            print("ERROR: Input preparation failed with return code", result.returncode)
            print("="*70)
            sys.exit(result.returncode)

        print(f"\n{'='*70}")
        print("PHASE 1: COMPLETED SUCCESSFULLY")
        print(f"{'='*70}\n")
    else:
        print(f"\n{'='*70}")
        print("PHASE 1: SKIPPED (using existing input database)")
        print(f"{'='*70}\n")

    # The engine refuses an input database that is not at the current version: migrate it first (never a frozen
    # one), as flextool-run --migrate does: a database that is not migrated stops here with its message (exit 2 for a
    # frozen one, else 1).
    from flextool.update_flextool.migrate_before_run import migrate_or_report
    migrate_code = migrate_or_report(args.input_db_url)
    if migrate_code:
        sys.exit(migrate_code)

    # Phase 2: Model Execution + Output Write
    # cmd_run_flextool writes outputs inline using the live in-memory
    # flex_data + solution from the cascade. There is no separate
    # standalone "write outputs" subprocess — the data is gone once the
    # solver exits.
    print(f"\n{'='*70}")
    print("PHASE 2: RUNNING FLEXTOOL MODEL + WRITING OUTPUTS")
    print(f"{'='*70}")
    print(f"  Input DB:    {args.input_db_url}")
    print(f"  Output DB:   {args.output_db_url}")
    print(f"  Scenario:    {args.scenario_name}")
    print(f"  Formats:     {', '.join(args.write_methods) if args.write_methods else 'the run default'}")
    print(f"  Subdirectory: {output_subdir}")
    print()

    # The flextool-run supervisor runs the engine and writes the run's _run.log.
    cmd = python_module_argv('flextool_run_supervisor',
                             *run_flextool_args(args, output_subdir=output_subdir))

    result = subprocess.run(cmd, env=child_env())
    if result.returncode != 0:
        print("\n" + "="*70)
        print("ERROR: Model execution failed with return code", result.returncode)
        print("="*70)
        sys.exit(result.returncode)

    print(f"\n{'='*70}")
    print("PHASE 2: COMPLETED SUCCESSFULLY")
    print(f"{'='*70}\n")

    # Success summary
    print(f"\n{'='*70}")
    print("SUCCESS: COMPLETE WORKFLOW EXECUTED")
    print(f"{'='*70}")
    print(f"  Scenario:     {args.scenario_name}")
    print(f"  Input DB:     {args.input_db_url}")
    print(f"  Output DB:    {args.output_db_url}")
    print(f"  Output dir:   {output_subdir}/")
    print(f"{'='*70}\n")


def cli():
    """Console script: :func:`main` through :func:`flextool.cli._console.run_tool` (control characters escaped)."""
    run_tool(main)


if __name__ == '__main__':
    cli()
