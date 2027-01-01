"""CLI entry point for importing a self-describing FlexTool Excel file to a Spine DB.

Exits with an error (status 1) and a message when the workbook was written by the old-format export or is not at the
data version of the database, and when the database is frozen, in use or cannot be opened.  When the database refuses some
of the workbook's items, they are listed with their cells, and in a terminal the user is asked whether to write the rest;
elsewhere ``--skip-refused`` says so.  Without a yes the exit status is 3.  Everything is one commit: after an error the database is as it was.  A sheet that is not a FlexTool sheet (a
user's own calculations) is left out with a note.
"""

import argparse
import sys
from pathlib import Path

from spinedb_api import SpineDBAPIError

from flextool.process_inputs.read_self_describing_excel import (
    read_behaviour_markers,
    read_self_describing_excel,
)
from flextool._errors import FlexToolConfigError
from flextool.cli._console import run_tool
from flextool.input_writer import InputWriteError
from flextool.process_inputs import ExcelFormat, detect_excel_format, old_export_message
from flextool.process_inputs.refused_items import (
    EXIT_REFUSED,
    SKIP_REFUSED,
    SKIP_REFUSED_HELP,
    RestQuestion,
)
from flextool.process_inputs.workbook_import import (
    FrozenTarget,
    WorkbookVersionError,
    refuse_frozen_target,
    refuse_other_version,
)
from flextool.process_inputs.write_self_describing_to_db import import_sheets
from flextool.run_input import refuse_nodal_file
from flextool.sqlite_url import sqlite_file_path
from flextool.update_flextool.data_version import DataVersionError
from flextool.update_flextool.db_handle import database_url


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Import a self-describing FlexTool Excel (.xlsx) into a Spine DB."
    )
    parser.add_argument(
        "xlsx_path",
        help="Path to the self-describing Excel file (.xlsx)",
    )
    parser.add_argument(
        "target_db_url",
        help="Target database URL (e.g. sqlite:///output.sqlite)",
    )
    parser.add_argument(
        "--no-purge",
        action="store_true",
        help="Do not purge existing data before importing",
    )
    parser.add_argument(
        "--keep-entities",
        action="store_true",
        help=(
            "When purging, keep the target database's entities (by default they are deleted with the "
            "alternatives, scenarios and parameter values)"
        ),
    )
    parser.add_argument(
        "--new-target",
        action="store_true",
        help=(
            "The target database was just created for this import (as the import plan does): it keeps only the "
            "database extensions the workbook lists or has data of"
        ),
    )
    parser.add_argument(SKIP_REFUSED, action="store_true", help=f"{SKIP_REFUSED_HELP}.")
    args = parser.parse_args()
    refuse_nodal_file(args.target_db_url)

    print(f"Reading Excel: {args.xlsx_path}")
    info = detect_excel_format(args.xlsx_path)
    if info.format == ExcelFormat.OLD_EXPORT:
        sys.exit(old_export_message(Path(args.xlsx_path).name))
    try:
        target = sqlite_file_path(database_url(args.target_db_url))
        if target is not None:
            refuse_frozen_target(target, "the workbook")
        if not args.new_target:     # the import plan built that one at the workbook's version
            refuse_other_version(args.xlsx_path, info, args.target_db_url)
    except (WorkbookVersionError, FrozenTarget, FlexToolConfigError, DataVersionError, SpineDBAPIError) as exc:
        sys.exit(str(exc))
    question = RestQuestion(args.xlsx_path, skip_refused=args.skip_refused)
    try:
        sheets = read_self_describing_excel(args.xlsx_path, skip_sheets={"navigate", "version"})
        total_records = sum(len(s.records) for s in sheets)
        total_links = sum(len(s.link_entities) for s in sheets)
        print(f"Parsed {len(sheets)} sheets: {total_records} records, {total_links} links")
        print(f"Writing to database: {args.target_db_url}")
        import_sheets(
            sheets, args.target_db_url, listed=info.extensions, new_target=args.new_target,
            purge_first=not args.no_purge, keep_entities=args.keep_entities,
            markers=read_behaviour_markers(args.xlsx_path),
            # (the import plan builds the database of an older workbook from the v25 template)
            data_version=None if info.version is None else max(info.version, 25),
            write_rest=question,
        )
    except InputWriteError as exc:
        if not exc.refused:
            sys.exit(str(exc))
        print(question.nothing_written(exc), file=sys.stderr)
        sys.exit(EXIT_REFUSED)
    except FlexToolConfigError as exc:      # a database that cannot be opened
        sys.exit(str(exc))
    except ValueError as exc:       # a sheet that cannot be read
        sys.exit(f"{exc}\nNothing was written.")
    print("Import complete!")


def cli() -> None:
    """Console script: :func:`main` through :func:`flextool.cli._console.run_tool` (control characters escaped)."""
    run_tool(main)


if __name__ == "__main__":
    cli()
