"""CLI entry point for importing a self-describing FlexTool Excel file to a Spine DB."""

import argparse

from flextool.process_inputs.read_self_describing_excel import read_behaviour_markers, read_self_describing_excel
from flextool.process_inputs import detect_excel_format
from flextool.process_inputs.write_self_describing_to_db import (
    install_workbook_extensions,
    restore_behaviour_markers,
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
    args = parser.parse_args()

    print(f"Reading Excel: {args.xlsx_path}")
    sheets = read_self_describing_excel(args.xlsx_path, skip_sheets={"navigate", "version"})

    total_records = sum(len(s.records) for s in sheets)
    total_links = sum(len(s.link_entities) for s in sheets)
    print(f"Parsed {len(sheets)} sheets: {total_records} records, {total_links} links")

    # A database at this FlexTool's version gets the extensions the workbook lists or holds values of.
    install_workbook_extensions(args.target_db_url, sheets, detect_excel_format(args.xlsx_path).extensions or ())
    print(f"Writing to database: {args.target_db_url}")
    write_sheet_data_to_db(
        sheets, args.target_db_url,
        purge_first=not args.no_purge,
        keep_entities=args.keep_entities,
    )
    restore_behaviour_markers(args.target_db_url, read_behaviour_markers(args.xlsx_path))
    print("Import complete!")


if __name__ == "__main__":
    main()
