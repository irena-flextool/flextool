"""Input data reading: converts CSV/Excel/ODS files to Spine database format."""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from flextool.process_inputs.read_self_describing_excel import (
    EXPORT_FLAG_PREFIX, EXPORT_FLAGS, NAVIGATE_VERSION_CELL, NAVIGATE_VERSION_LABEL,
)
from flextool.process_inputs.read_tabular_with_specification import TabularReader
from flextool.process_inputs.write_to_input_db import write_to_flextool_input_db
from flextool.update_flextool import FLEXTOOL_DB_VERSION as CURRENT_FLEXTOOL_DB_VERSION

__all__ = [
    'TabularReader', 'write_to_flextool_input_db',
    'ExcelFormat', 'ExcelFormatInfo', 'detect_excel_format',
    'CURRENT_FLEXTOOL_DB_VERSION',
    'MIN_SUPPORTED_SPECIFICATION_VERSION',
    'read_specification_changelog_version',
    'unsupported_specification_message',
    'old_export_message',
]

logger = logging.getLogger(__name__)

# Oldest specification-format Excel *template changelog* version the importer
# can read.  Below this the sheet/parameter layout diverges too much (the
# changelog-v11 source/sink -> input/output rename and earlier) to bridge with
# the parameter/sheet remaps in read_tabular_with_specification.py.
MIN_SUPPORTED_SPECIFICATION_VERSION = 12


class ExcelFormat(Enum):
    """Excel input format variants recognised by FlexTool."""
    SELF_DESCRIBING = "self_describing"   # New format — metadata embedded in sheets
    SPECIFICATION = "specification"       # FlexTool 3.x — needs import_old_excel_input.json
    OLD_V2 = "old_v2"                     # FlexTool 2.x .xlsm — completely different layout
    OLD_EXPORT = "old_export"             # Written by the old-format export (removed): cannot be read back
    UNKNOWN = "unknown"


@dataclass
class ExcelFormatInfo:
    """Result of :func:`detect_excel_format`."""
    format: ExcelFormat
    version: int | None = None  # DB schema version found in the file (None = unknown)
    #: The database extensions of a self-describing workbook of data version 88 or later (its
    #: ``flextool_extension:<name>`` rows; none: core only); ``None``: the workbook predates the list (every extension).
    extensions: frozenset[str] | None = None
    #: The flags of the export that left empty sheets or columns out of a self-describing workbook (of ``EXPORT_FLAGS``,
    #: from its ``flextool_export:<flag>`` rows).
    export_flags: tuple[str, ...] = ()


#: Where an exported workbook keeps its metadata rows (the behaviour-change markers and the installed extensions of the
#: database, and the export flags): ``(sheet, name column, first row)``, the value in the next column.
_METADATA_CELLS = (("navigate", NAVIGATE_VERSION_CELL[1], NAVIGATE_VERSION_CELL[0] + 1), ("version", 1, 2))


def workbook_metadata_rows(wb, prefix: str) -> list[tuple[str, str]]:
    """The metadata rows ``(name, value)`` whose name starts with *prefix* that an exported workbook (an open
    :func:`~flextool.process_inputs.cell_workbook.open_cell_workbook` workbook) carries: on the navigate sheet below the version (columns F/G) or on the version sheet below
    row 1 (columns A/B); sorted, without duplicates."""
    rows: set[tuple[str, str]] = set()
    sheets = {name.lower(): name for name in wb.sheetnames}
    for sheet, column, first in _METADATA_CELLS:
        if sheet not in sheets:
            continue
        for name, value in wb[sheets[sheet]].iter_rows(min_row=first, max_row=200, min_col=column,
                                                        max_col=column + 1, values_only=True):
            if isinstance(name, str) and name.startswith(prefix) and value is not None:
                rows.add((name, str(value)))
    return sorted(rows)


def _whole_number(value) -> int | None:
    """The data version in a workbook's version cell: a whole number (``89``, ``89.0``, ``"89"``), else ``None``
    (empty, text, a fraction): a version that cannot be read is never rounded into one."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return int(value) if float(value).is_integer() else None
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return None


def _workbook_extensions(wb, version: int | None) -> frozenset[str] | None:
    from flextool.update_flextool.extensions import FIRST_VERSION, METADATA_PREFIX

    if version is None or version < FIRST_VERSION:
        return None
    return frozenset(name[len(METADATA_PREFIX):] for name, _value in workbook_metadata_rows(wb, METADATA_PREFIX))


def _workbook_export_flags(wb) -> tuple[str, ...]:
    names = {name for name, _value in workbook_metadata_rows(wb, EXPORT_FLAG_PREFIX)}
    return tuple(flag for flag in EXPORT_FLAGS if EXPORT_FLAG_PREFIX + flag in names)


def detect_excel_format(file_path: str | Path) -> ExcelFormatInfo:
    """Detect which FlexTool Excel format *file_path* uses.

    Returns an :class:`ExcelFormatInfo` with the detected format and,
    where possible, the database schema version embedded in the file.

    Detection logic:

    * **OLD_EXPORT** — ``version`` sheet, cell A1 starts with
      ``"Generated from FlexTool sqlite version"``: the version sheet the
      old-format export wrote.  FlexTool cannot read that layout back
      (:func:`old_export_message`); the version number is parsed from that
      same cell.
    * **SELF_DESCRIBING** — ``navigate`` sheet with the FlexTool version
      label (the self-describing export); the version is the next cell.
    * **SPECIFICATION** — ``version`` sheet, row 3 contains column
      headers ``Version number, Date, Author, Description``
      (FlexTool 3.x format that needs ``import_old_excel_input.json``).
      The version is always 25 (the schema these files target).
    * **OLD_V2** — file has a ``master`` sheet (FlexTool 2.x).
    * **UNKNOWN** — none of the above.
    """
    from flextool.process_inputs.cell_workbook import open_cell_workbook

    file_path = Path(file_path)
    try:
        wb = open_cell_workbook(file_path)
    except Exception:
        logger.warning("Cannot open '%s' as an Excel or ODS workbook.", file_path)
        return ExcelFormatInfo(ExcelFormat.UNKNOWN)

    try:
        sheet_names_lower = {s.lower(): s for s in wb.sheetnames}

        # --- Check version sheet ---
        if "version" in sheet_names_lower:
            ws = wb[sheet_names_lower["version"]]
            rows = list(ws.iter_rows(max_row=4, values_only=True))

            # The old-format export: first cell "Generated from FlexTool sqlite version: <N>"
            if rows and rows[0] and rows[0][0]:
                first_cell = str(rows[0][0]).strip()
                if first_cell.lower().startswith("generated from flextool sqlite"):
                    m = re.search(r"version:\s*(\S+)", first_cell)
                    version = _whole_number(m.group(1)) if m else None
                    logger.info("Detected OLD_EXPORT format (version %s): %s", version, file_path.name)
                    return ExcelFormatInfo(ExcelFormat.OLD_EXPORT, version)

            # Old 3.x: row 2 (0-indexed) has "Version number", "Date", …
            if len(rows) >= 3 and rows[2]:
                header = [str(c).strip().lower() if c else "" for c in rows[2]]
                if "version number" in header and "date" in header:
                    # Specification-format files always target the v25 schema
                    logger.info(
                        "Detected SPECIFICATION (3.x) format: %s", file_path.name,
                    )
                    return ExcelFormatInfo(ExcelFormat.SPECIFICATION, 25)

        # --- Check navigate sheet for v2 self-describing format ---
        # When exported in v2 format, the version sheet is removed and
        # the version is written to the navigate sheet (row 15, col F-G).
        if "navigate" in sheet_names_lower:
            ws_nav = wb[sheet_names_lower["navigate"]]
            row, col = NAVIGATE_VERSION_CELL
            nav_version_label = ws_nav.cell(row=row, column=col).value
            if nav_version_label and NAVIGATE_VERSION_LABEL.lower().rstrip(":") in str(nav_version_label).lower():
                version = _whole_number(ws_nav.cell(row=row, column=col + 1).value)
                logger.info(
                    "Detected SELF_DESCRIBING v2 format (version %s): %s",
                    version, file_path.name,
                )
                return ExcelFormatInfo(ExcelFormat.SELF_DESCRIBING, version, _workbook_extensions(wb, version),
                                       _workbook_export_flags(wb))

        # --- Check for old 2.x .xlsm (has 'master' sheet) ---
        if "master" in sheet_names_lower:
            logger.info("Detected OLD_V2 format: %s", file_path.name)
            return ExcelFormatInfo(ExcelFormat.OLD_V2)

        logger.warning("Could not detect Excel format for '%s'.", file_path.name)
        return ExcelFormatInfo(ExcelFormat.UNKNOWN)

    finally:
        wb.close()


def read_specification_changelog_version(file_path) -> int | None:
    """Return the template version of a specification-format Excel.

    Specification (3.x) Excels carry a ``version`` sheet whose changelog table
    lists template versions in the first column (``Version number, Date,
    Author, Description`` header on row 3).  The file's version is the highest
    integer in that column.  Used to gate import support and to message the
    user when a file's layout predates the importer.

    Returns ``None`` when the file has no such changelog (e.g. a
    self-describing Excel, a CSV directory, or an unreadable file), so callers
    can safely skip the check for non-specification inputs.  *file_path*: a
    ``.xlsx`` or ``.ods`` file, or the workbook an import has opened
    (:func:`~flextool.process_inputs.cell_workbook.open_table_workbook`).
    """
    import contextlib

    from flextool.process_inputs.cell_workbook import TableWorkbook, open_table_workbook

    if isinstance(file_path, TableWorkbook):
        opened = contextlib.nullcontext(file_path)
    else:
        try:
            opened = open_table_workbook(file_path)
        except ValueError:
            return None
    with opened as wb:
        sheet_names_lower = {s.lower(): s for s in wb.sheet_names}
        if "version" not in sheet_names_lower:
            return None
        column = [row[0] for row in wb.table(sheet_names_lower["version"]) if row]
    # The changelog starts after its header row (``Version number``; row 3 of the template).
    header = next((i for i, cell in enumerate(column) if str(cell).strip().lower().startswith("version number")),
                  None)
    if header is None:
        return None
    best: int | None = None
    for cell in column[header + 1:]:
        m = re.match(r"\s*(\d+)", str(cell)) if isinstance(cell, (str, int, float)) else None
        if m:
            value = int(m.group(1))
            best = value if best is None else max(best, value)
    return best


def old_export_message(file_name: str) -> str:
    """User-facing message for a workbook the old-format export wrote (its ``version`` sheet starts with "Generated
    from FlexTool sqlite version"): no FlexTool reads that layout back."""
    return (
        f"'{file_name}' was written by the old-format Excel export of an earlier FlexTool (its version sheet starts "
        "with 'Generated from FlexTool sqlite version'). FlexTool cannot read that layout back. Export the workbook "
        "again from the database it was made from, with this FlexTool (the window's export or "
        "cmd_export_to_tabular), and use the new workbook."
    )


def unsupported_specification_message(version: int | None) -> str:
    """User-facing message for specification Excels older than support (the GUI box and the CLI print it)."""
    shown = f"the input layout of v{version}" if version is not None else "an older input layout"
    return (
        f"This Excel file uses {shown}; FlexTool imports v{MIN_SUPPORTED_SPECIFICATION_VERSION} and newer. "
        "Import it with legacy FlexTool (the 'master' branch, with Spine Toolbox), or convert it by hand."
    )
