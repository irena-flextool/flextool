"""Read a FlexTool workbook (or a folder of FlexTool 3.x CSV files) into an input database.

Without ``--migration-follows`` the database is replaced by the workbook at the current data version, as the
FlexTool window converts a workbook (:func:`~flextool.process_inputs.workbook_import.import_workbook`): a
self-describing workbook of any version, a FlexTool 3.x specification workbook and a FlexTool 2.x ``.xlsm`` are
all read.  Spine Toolbox's "Read input spreadsheet" step and ``flextool-execute-workflow --tabular-file-path``
run this.  With ``--migration-follows`` the caller has prepared the database (the v25 base) and migrates it after:
only the 3.x specification reader runs (the window's conversion).

The exit status is 3 when the database refused items of the workbook and nothing was written, and 1 after another error.
"""
import argparse
import os
import sys
from pathlib import Path

from spinedb_api import SpineDBAPIError

from flextool._errors import FlexToolConfigError
from flextool.cli._console import run_tool
from flextool.process_inputs.read_tabular_with_specification import TabularReader
from flextool.process_inputs.refused_items import EXIT_REFUSED, SKIP_REFUSED, SKIP_REFUSED_HELP
from flextool.process_inputs.write_to_input_db import write_to_flextool_input_db
from flextool.run_input import refuse_nodal_file


def _target_path(target_db_url: str) -> Path | None:
    """The sqlite file of *target_db_url* (a ``sqlite:`` URL, the address of a Spine DB server of one, from Spine Toolbox,
    or a ``.sqlite`` path), ``None`` for anything else."""
    from flextool.sqlite_url import is_sqlite_url, sqlite_file_path
    from flextool.update_flextool.db_handle import database_url

    target_db_url = database_url(target_db_url)
    if is_sqlite_url(target_db_url):
        return sqlite_file_path(target_db_url)
    if target_db_url.lower().endswith(".sqlite"):
        return Path(target_db_url)
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument('target_db_url', help="URL to FlexTool input database (e.g. sqlite:///input_data.sqlite)")

    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument('--tabular-file-path', help="A FlexTool workbook (xlsx, ods or a FlexTool 2.x xlsm).")
    input_group.add_argument('--csv-directory-path', help="Input data as csv files in FlexTool 3.x format.")
    parser.add_argument('--migration-follows', action='store_true',
                        help="The database was prepared by the caller, which migrates it after the import: read a "
                             "FlexTool 3.x specification workbook into it as it is")
    parser.add_argument(SKIP_REFUSED, action='store_true',
                        help=f"{SKIP_REFUSED_HELP}. Not for FlexTool 2.x and 3.x inputs.")

    args = parser.parse_args()
    refuse_nodal_file(args.target_db_url)

    if args.migration_follows:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        json_path = os.path.join(script_dir, "..", "process_inputs", "import_old_excel_input.json")
        tabular_reader = TabularReader(json_path)
        if args.tabular_file_path:
            input_path, input_type = args.tabular_file_path, 'excel'
        else:
            input_path, input_type = args.csv_directory_path, 'csv'
        from flextool.process_inputs.write_to_input_db import IncompleteImport

        try:
            write_to_flextool_input_db(input_path, tabular_reader, args.target_db_url, input_type)
        except (ValueError, FileNotFoundError, IncompleteImport) as exc:
            # A layout older than the importer, an unreadable workbook or one without the tables, a target without
            # a data version or file, or items the database refused (written: everything else).
            sys.exit(str(exc))
        return

    from flextool.process_inputs.workbook_import import RefusedItems, import_workbook

    try:
        target = _target_path(args.target_db_url)
    except SpineDBAPIError as exc:      # a Spine DB server that has stopped
        sys.exit(str(exc))
    if target is None:
        # FlexTool reads its input from sqlite files only (a database server is not supported).
        sys.exit(f"The input database must be a local sqlite file: {args.target_db_url}")
    source = args.tabular_file_path or args.csv_directory_path
    try:
        import_workbook(source, target, csv=args.csv_directory_path is not None, skip_refused=args.skip_refused)
    except RefusedItems as exc:
        print(exc, file=sys.stderr)
        sys.exit(EXIT_REFUSED)
    except (RuntimeError, FileNotFoundError, FlexToolConfigError) as exc:       # a failed step, a frozen or busy target
        sys.exit(str(exc))
    print(f"{target.name} now holds the data of {Path(source).name} at the current FlexTool data version.")


def cli() -> None:
    """Console script: :func:`main` through :func:`flextool.cli._console.run_tool` (control characters escaped)."""
    run_tool(main)


if __name__ == '__main__':
    cli()
