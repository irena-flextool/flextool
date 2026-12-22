from flextool.cli._console import run_tool
from flextool.common_utils.viewer_failures import ViewerFilesFailed
from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.process_outputs.write_outputs import write_outputs
from flextool.run_record import EarlierResultsError
from flextool.update_flextool.ensure_settings_db import ensure_settings_db
from flextool.update_flextool.db_handle import database_mapping, open_database_mapping
from flextool.scenario_key import recorded_runs
from spinedb_api.filters.tools import name_from_dict
import logging
import sys

def main():

        import argparse

        parser = argparse.ArgumentParser(description='Write FlexTool outputs to various formats')
        parser.add_argument('--input-db-url', type=str, help='URL of the input database with scenario filter (used when run_flextool.py calls this from Toolbox)')
        parser.add_argument('--scenario-name', type=str, help='Name of a scenario that must have raw outputs available (when re-plotting single scenario from terminal)')
        parser.add_argument('--output-locations-db-url', type=str, help='URL of the database that holds the locations of existing outputs (for re-plotting from Toolbox)')
        parser.add_argument('--settings-db-url', type=str, default=None,
                            help='URL of the settings database (fills in unset params)')
        parser.add_argument('--config-path', type=str, default=None,
                            help='Path to output configuration YAML file (default: the bundled flextool/schemas/default_plots.yaml)')
        parser.add_argument('--active-configs', type=str, nargs='+', default=None,
                            help='Which plot configurations from config_path yaml to use (default: default)')
        parser.add_argument('--output-location', type=str, default=None,
                            help='Location for the output directories (default: flextool root), overridden by output-locations-db-url')
        parser.add_argument('--subdir', type=str, default=None,
                            help='Subdirectory for outputs (default: scenario name)')
        parser.add_argument('--read-parquet-dir', type=str, default=False,
                            help='Directory to read existing parquet files from (default: False, reads from raw CSV files)')
        parser.add_argument('--write-methods', type=str, nargs='+', default=None,
                            choices=['plot', 'parquet', 'excel', 'csv', 'spinedb'],
                            help='Output methods to use (default: plot parquet excel)')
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

        args = parser.parse_args()
        input_db_url = args.input_db_url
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

        read_parquet_dir=args.read_parquet_dir
        output_location = args.output_location

        db_map = None
        try:
            if input_db_url:
                with open_database_mapping(input_db_url) as db_map_tmp:
                    scenario_names = [name_from_dict(db_map_tmp.get_filter_configs()[0])]
            elif output_locations_db_url:
                db_map = database_mapping(output_locations_db_url)
                filter_configs = db_map.get_filter_configs()
                if filter_configs:
                    alternative_names = filter_configs[0]['alternatives']
                    scenario_names = alternative_names
                read_parquet_dir = True

            from flextool.safe_names import UnsafeNameError, check_output_name
            try:
                for _name in [*scenario_names, *([args.subdir] if args.subdir else [])]:
                    check_output_name(_name, "scenario name" if _name in scenario_names else "--subdir name")
            except UnsafeNameError as exc:
                logging.error("%s", exc)
                sys.exit(1)

            if not scenario_names:
                logging.critical("No scenario provided through any of the arguments: scenario-name or output-locations-db-url (or input-db-url by run_flextool.py)")
                sys.exit(1)

            if args.subdir:
                subdir = args.subdir
            else:
                subdir = scenario_names[0]

            # A scenario whose result viewer files failed: the others are still written, the command fails at the end.
            viewer_failed: list[ViewerFilesFailed] = []
            # (scenario, output location, result folder) of each write.  With the Output-info database: every run of
            # each scenario it records, each in its own result folder.
            runs: list[tuple[str, str, str]] = []
            for scenario_name in scenario_names:
                if not input_db_url and output_locations_db_url:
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
                        read_parquet_dir=read_parquet_dir,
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
