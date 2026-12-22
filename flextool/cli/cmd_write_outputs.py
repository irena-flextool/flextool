"""``flextool-write-outputs``: write the outputs (plots, CSV, Excel, results database) of finished runs again from
their parquet results (``output_parquet/<folder>/``), for example with other plot settings."""
from pathlib import Path

from flextool import project_paths
from flextool.cli._console import run_tool
from flextool.common_utils.viewer_failures import ViewerFilesFailed
from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.process_outputs.write_outputs import write_outputs
from flextool.run_record import EarlierResultsError
from flextool.update_flextool.ensure_settings_db import ensure_settings_db
from flextool.update_flextool.db_handle import database_mapping
from flextool.scenario_key import recorded_runs
import argparse
import logging
import sys


def build_parser() -> argparse.ArgumentParser:
    """The ``flextool-write-outputs`` command line."""
    parser = argparse.ArgumentParser(
        description='Write FlexTool outputs again from the parquet results of finished runs')
    parser.add_argument('--scenario-name', type=str, help='Name of a scenario whose run has parquet results (when re-plotting a single scenario from the terminal)')
    parser.add_argument('--output-locations-db-url', type=str, help='URL of the database that holds the locations of existing outputs (for re-plotting from Toolbox)')
    parser.add_argument('--settings-db-url', type=str, default=None,
                        help='URL of the settings database (fills in unset params)')
    parser.add_argument('--config-path', type=str, default=None,
                        help='Path to output configuration YAML file (default: the bundled flextool/schemas/default_plots.yaml)')
    parser.add_argument('--active-configs', type=str, nargs='+', default=None,
                        help='Which plot configurations from config_path yaml to use (default: default)')
    parser.add_argument('--output-location', type=str, default=None,
                        help='Location of the output folders (default: the current folder), overridden by output-locations-db-url')
    parser.add_argument('--subdir', type=str, default=None,
                        help='The result folder under output_parquet/ (and the other output folders) (default: scenario name)')
    parser.add_argument('--read-parquet-dir', type=str, default=None, metavar='DIR',
                        help='The result folder to read, <output location>/output_parquet/<folder>: gives the output '
                             'location and the folder (when --output-location / --subdir are given too, they must '
                             'name the same folder)')
    parser.add_argument('--write-methods', type=str, nargs='+', default=None,
                        choices=['plot', 'parquet', 'excel', 'csv', 'spinedb'],
                        help='Output methods to use (default: plot parquet, or the settings database\'s)')
    parser.add_argument('--results-db-url', type=str, default=None,
                        help='Target SpineDB URL for the spinedb write-method (default: <output-dir>/results.sqlite)')
    parser.add_argument('--plot-rows', type=int, nargs=2, default=None,
                        help='First and last row to plot in time series (default: 0 167)')
    parser.add_argument('--plot-file-format', type=str, default=None,
                        choices=['png', 'svg'],
                        help='File format for plot output (default: png)')
    parser.add_argument('--debug', action='store_true',
                        help='Enable debug output')
    parser.add_argument('--only-first-file-per-plot', action='store_true', default=False,
                        help='Only produce the first file for each plot (quick overview mode)')
    parser.add_argument('--write-plot-data', action='store_true', default=False,
                        help='Also write the data drawn in each plot as a CSV file next to it (same name, .csv)')
    parser.add_argument('--single-result', type=str, nargs=6,
                        metavar=('KEY', 'CSV_NAME', 'PLOT_NAME', 'PLOT_TYPE', 'SUBPLOTS_PER_ROW', 'LEGEND_POSITION'),
                        help='Process a single result (overrides --config): key csv_name plot_name plot_type subplots_per_row legend_position. Use "null" for None values.')
    return parser


def _place_parquet_dir(folder: str, output_location: str | None, subdir: str | None) -> tuple[str, str]:
    """``(output location, result folder)`` of the result folder *folder* (``--read-parquet-dir``), which must be
    ``<location>/output_parquet/<folder>`` and agree with *output_location* / *subdir* when they are given;
    :class:`FlexToolConfigError` otherwise."""
    path = Path(folder).resolve()
    if path.parent.name != project_paths.PARQUET:
        raise FlexToolConfigError(
            f"--read-parquet-dir {folder} is not a result folder: it must be <output location>/"
            f"{project_paths.PARQUET}/<folder>.")
    location = path.parent.parent
    if output_location is not None and Path(output_location).resolve() != location:
        raise FlexToolConfigError(
            f"--read-parquet-dir {folder} is in the output location {location}, not in --output-location "
            f"{output_location}.")
    if subdir is not None and subdir != path.name:
        raise FlexToolConfigError(f"--read-parquet-dir {folder} is the result folder {path.name}, not --subdir {subdir}.")
    return str(location), path.name


def main():
        args = build_parser().parse_args()
        output_locations_db_url = args.output_locations_db_url

        # Self-heal missing lightweight settings DBs so fresh clones don't
        # fail opaquely when the user forgot to run `flextool-update`.
        # Only seeds output_info / output_settings / comparison_settings.
        for _candidate in (output_locations_db_url, args.settings_db_url):
            try:
                ensure_settings_db(_candidate)
            except Exception as _exc:
                logging.warning("Failed to auto-seed %s: %s", _candidate, _exc)
        if args.scenario_name:
            scenario_names = [args.scenario_name]
        else:
            scenario_names = []

        output_location = args.output_location
        subdir_arg = args.subdir

        db_map = None
        try:
            if args.read_parquet_dir is not None:
                output_location, subdir_arg = _place_parquet_dir(args.read_parquet_dir, output_location, subdir_arg)
            if output_locations_db_url:
                db_map = database_mapping(output_locations_db_url)
                filter_configs = db_map.get_filter_configs()
                if filter_configs:
                    alternative_names = filter_configs[0]['alternatives']
                    scenario_names = alternative_names

            from flextool.safe_names import UnsafeNameError, check_output_name
            try:
                for _name in [*scenario_names, *([subdir_arg] if subdir_arg else [])]:
                    check_output_name(_name, "scenario name" if _name in scenario_names else "--subdir name")
            except UnsafeNameError as exc:
                logging.error("%s", exc)
                sys.exit(1)

            if not scenario_names:
                logging.critical("No scenario provided through any of the arguments: scenario-name or output-locations-db-url")
                sys.exit(1)

            if subdir_arg:
                subdir = subdir_arg
            else:
                subdir = scenario_names[0]

            # A scenario whose result viewer files failed: the others are still written, the command fails at the end.
            viewer_failed: list[ViewerFilesFailed] = []
            # (scenario, output location, result folder) of each write.  With the Output-info database: every run of
            # each scenario it records, each in its own result folder.
            runs: list[tuple[str, str, str]] = []
            for scenario_name in scenario_names:
                if output_locations_db_url:
                    recorded = recorded_runs(db_map, scenario_name)
                    if not recorded:
                        raise FileNotFoundError(f"Could not find output data location directory for scenario {scenario_name} from db {output_locations_db_url}.")
                    try:
                        for folder in recorded:
                            check_output_name(folder, "recorded result folder")
                    except UnsafeNameError as exc:
                        logging.error("%s", exc)
                        sys.exit(1)
                    runs.extend((scenario_name, location, folder) for folder, location in recorded.items())
                else:
                    runs.append((scenario_name, output_location, subdir))
            for scenario_name, output_location, subdir in runs:
                try:
                    write_outputs(
                        scenario_name=scenario_name,
                        output_config_path=args.config_path,
                        active_configs=args.active_configs,
                        output_funcs=None,
                        output_location=output_location,
                        subdir=subdir,
                        read_parquet_dir=True,  # a replay of the run's parquet results
                        write_methods=args.write_methods,
                        plot_rows=tuple(args.plot_rows) if args.plot_rows else None,
                        debug=args.debug,
                        single_result=tuple(args.single_result) if args.single_result else None,
                        settings_db_url=args.settings_db_url,
                        plot_file_format=args.plot_file_format,
                        only_first_file=args.only_first_file_per_plot,
                        write_plot_data=args.write_plot_data,
                        results_db_url=args.results_db_url,
                    )
                except ViewerFilesFailed as exc:
                    viewer_failed.append(exc)
            if viewer_failed:
                for exc in viewer_failed:
                    logging.error("%s", exc.summary)
                sys.exit(1)
        except (FlexToolConfigError, EarlierResultsError) as exc:  # e.g. a results-database server URL in the
            # settings database; results written by an earlier FlexTool
            logging.error("%s", exc)
            sys.exit(1)
        finally:
            if db_map is not None:
                db_map.close()

def cli():
    """Console script: :func:`main` through :func:`flextool.cli._console.run_tool` (control characters escaped)."""
    run_tool(main)


if __name__ == '__main__':
    cli()
