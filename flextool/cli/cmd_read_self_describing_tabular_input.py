"""CLI entry point for importing a self-describing FlexTool Excel file to a Spine DB.

Exits with an error (status 1) and a message when the workbook was written by the old-format export or is not at the
data version of the database (nothing is written), or when the database refuses any of the workbook's items (everything
else is written; the message lists the refused items).  A sheet that is not a FlexTool sheet (a user's own calculations)
is left out with a note.
"""

import argparse
import sys
from pathlib import Path

from flextool.process_inputs.read_self_describing_excel import (
    read_behaviour_markers,
    read_self_describing_excel,
)
from flextool.process_inputs.write_to_input_db import IncompleteImport
from flextool.process_inputs import ExcelFormat, detect_excel_format, old_export_message
from flextool.process_inputs.workbook_import import WorkbookVersionError, refuse_other_version
from flextool.process_inputs.write_self_describing_to_db import (
    restore_behaviour_markers,
    settle_workbook_extensions,
    write_sheet_data_to_db,
)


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
    args = parser.parse_args()

    print(f"Reading Excel: {args.xlsx_path}")
    info = detect_excel_format(args.xlsx_path)
    if info.format == ExcelFormat.OLD_EXPORT:
        sys.exit(old_export_message(Path(args.xlsx_path).name))
    if not args.new_target:     # the import plan built that one at the workbook's version
        try:
            refuse_other_version(args.xlsx_path, info, args.target_db_url)
        except WorkbookVersionError as exc:
            sys.exit(str(exc))
    sheets = read_self_describing_excel(args.xlsx_path, skip_sheets={"navigate", "version"})

    total_records = sum(len(s.records) for s in sheets)
    total_links = sum(len(s.link_entities) for s in sheets)
    print(f"Parsed {len(sheets)} sheets: {total_records} records, {total_links} links")

    # The database gets the extensions the workbook lists or holds values of (a new target: only those).
    settle_workbook_extensions(args.target_db_url, sheets, info.extensions,
                               new_target=args.new_target)
    print(f"Writing to database: {args.target_db_url}")
    incomplete = None
    try:
        write_sheet_data_to_db(
            sheets, args.target_db_url,
            purge_first=not args.no_purge,
            keep_entities=args.keep_entities,
        )
    except IncompleteImport as exc:     # the rest is written: its markers follow it
        incomplete = exc
    restore_behaviour_markers(args.target_db_url, read_behaviour_markers(args.xlsx_path))
    if incomplete is not None:
        sys.exit(str(incomplete))
    print("Import complete!")


if __name__ == "__main__":
    main()
