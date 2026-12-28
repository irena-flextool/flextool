"""Top-level orchestrator for exporting a FlexTool Spine DB to an Excel file."""

from __future__ import annotations

import gc
import importlib
import logging
import math
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any

from openpyxl import Workbook
from openpyxl.utils.exceptions import IllegalCharacterError
from openpyxl.worksheet.worksheet import Worksheet

from flextool.export_to_tabular.db_reader import DatabaseContents, read_database
from flextool.export_to_tabular.sheet_config import (
    SheetSpec,
    assign_marker_homes,
    UnexportableValueError,
    build_sheet_specs,
    load_settings,
)
from flextool.export_to_tabular.excel_writer import (
    IndexClassifier,
    write_array_transposed_sheet_v2,
    write_constant_sheet_v2,
    write_link_sheet_v2,
    write_navigate_sheet,
    write_nested_periodic_sheet_v2,
    write_periodic_sheet_v2,
    write_alternative_sheet,
    write_scenario_sheet,
    write_ladder_sheet_v2,
    write_stochastic_sheet_v2,
    write_timeseries_sheet_v2,
    is_pure_array_param,
)
from flextool.export_to_tabular.excel_writer import _common, _periodic, _transposed, _v2_metadata
from flextool.export_to_tabular import index_names
from flextool.export_to_tabular.workbook_check import WorkbookCheck


def _build_tab_color_map(navigate_groups: list[dict[str, Any]]) -> dict[str, str]:
    """Build a mapping from sheet name to tab color (hex RGB string) from navigate groups."""
    color_map: dict[str, str] = {}
    for group in navigate_groups:
        color = group["color"]
        for row in group.get("rows", []):
            for sheet_name in row:
                color_map[sheet_name] = color
    return color_map


def _write_parameter_sheet(
    wb: Workbook,
    ws: Worksheet,
    writer: Callable[[Worksheet, SheetSpec, DatabaseContents], list[str]],
    spec: SheetSpec,
    db_contents: DatabaseContents,
    omit_empty_columns: bool,
) -> Worksheet:
    """Write a constant or periodic v2 sheet; with *omit_empty_columns*, write it again without its empty columns.

    The writer itself decides which values land on the sheet, so the columns it left empty are known only after
    writing.  A sheet whose parameter columns are all empty keeps them: without any parameter column the reader
    would take it for a link sheet.  Returns the sheet that holds the result.
    """
    empty = writer(ws, spec, db_contents)
    all_params = list(spec.pre_ea_params) + list(spec.parameter_names)
    if not omit_empty_columns or not empty or len(empty) == len(all_params):
        return ws
    index = wb.sheetnames.index(ws.title)
    wb.remove(ws)
    ws = wb.create_sheet(spec.sheet_name, index)
    dropped = set(empty)
    writer(ws, replace(
        spec,
        parameter_names=[p for p in spec.parameter_names if p not in dropped],
        pre_ea_params=[p for p in spec.pre_ea_params if p not in dropped],
        omitted_params=empty,
    ), db_contents)
    return ws


logger = logging.getLogger(__name__)

# Where openpyxl's cell writer looks up its value formatter (private API: looked up at each save, so a future
# openpyxl that moves it only loses the exact floats, see _exact_floats).
_OPENPYXL_CELL_WRITER = "openpyxl.cell._writer"
_OPENPYXL_FORMATTER = "safe_string"


def _exact_number_formatter(original: Callable[[Any], str]) -> Callable[[Any], str]:
    """openpyxl's cell-value formatter *original*, but a finite float is written with ``repr``.

    openpyxl writes numbers with ``"%.16g"``, which loses the 17th significant digit (0.1 + 0.2 comes back as
    0.3).  ``repr`` gives the shortest string that reads back to the same float; Excel and LibreOffice read it.
    LibreOffice itself keeps only 15 significant digits when it saves an xlsx again, so the exact value survives
    only in a workbook that is not re-saved there.
    """
    def exact_number_string(value: Any) -> str:
        if isinstance(value, float) and math.isfinite(value):
            return repr(float(value))  # float() also turns a numpy float into a plain one (numpy's repr differs)
        return original(value)
    return exact_number_string


@contextmanager
def _exact_floats() -> Iterator[None]:
    """Write floats exactly while saving: swap the formatter openpyxl's cell writer looks up for each cell.

    The formatter in place on entry is put back on exit.  When openpyxl no longer has it where expected, the save
    goes ahead with openpyxl's own formatting (16 significant digits) and a warning says so.
    """
    try:
        cell_writer = importlib.import_module(_OPENPYXL_CELL_WRITER)
        original = getattr(cell_writer, _OPENPYXL_FORMATTER)
    except (ImportError, AttributeError):
        logger.warning(
            "openpyxl has no %s.%s: the workbook's numbers are written with 16 significant digits, so a value "
            "that needs 17 may read back slightly different.", _OPENPYXL_CELL_WRITER, _OPENPYXL_FORMATTER)
        yield
        return
    setattr(cell_writer, _OPENPYXL_FORMATTER, _exact_number_formatter(original))
    try:
        yield
    finally:
        setattr(cell_writer, _OPENPYXL_FORMATTER, original)


def _save_workbook(wb: Workbook, path: str | Path) -> None:
    """Save *wb* with every float written exactly (see :func:`_exact_number_formatter`)."""
    with _exact_floats():
        wb.save(path)


@contextmanager
def _no_cycle_collection() -> Iterator[None]:
    """Pause Python's cyclic garbage collector, as it was on entry afterwards.

    The export creates millions of cells, each a tracked object: the collector, triggered by the allocations,
    walks the ever larger heap again and again, which took most of the time spent creating the cells.  Memory
    freed by reference counting is freed as usual; only reference cycles wait for the collector.
    """
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if was_enabled:
            gc.enable()


def _release_cells(wb: Workbook) -> None:
    """Drop the cells of the saved workbook *wb*, which is discarded next.

    A cell and its sheet refer to each other, so without this the cells would wait for the collector, which
    :func:`_no_cycle_collection` paused: its first run would walk all of them at once.  Dropped here, reference
    counting frees them.
    """
    for ws in wb.worksheets:
        ws._cells.clear()


def _cells_as_text(wb: Workbook) -> None:
    """Keep every string a string: openpyxl stores a string that starts with ``=`` as a formula.

    The export writes no formulas of its own (its links are cell hyperlinks), and names and descriptions come
    from the input data, so a formula cell would run in Excel on opening, and read back with ``data_only=True``
    it would have no value (the name would be lost).  The value stays exactly as it was.
    """
    for ws in wb.worksheets:
        # ``_cells`` holds only the cells that were written (iter_rows would create the empty ones).
        for cell in ws._cells.values():
            if cell.data_type == "f" and isinstance(cell.value, str):
                cell.data_type = "s"


def export_to_excel(
    db_url: str,
    output_path: str,
    include_advanced: bool = False,
    include_groups: list[str] | None = None,
    units_row: bool = False,
    omit_empty_columns: bool = False,
    *,
    verbose: bool = True,
) -> None:
    """Export a FlexTool Spine DB to an Excel (.xlsx) file.

    Args:
        db_url: Spine DB URL (e.g., 'sqlite:///path/to/db.sqlite')
        output_path: Output .xlsx file path
        include_advanced: Whether to include advanced sheets (solve sequences,
            periods_available, stochastic data).
        include_groups: When given, restrict output to parameters whose
            ``parameter_group_name`` is in the list (e.g. ``['basics',
            'model', 'timeline', 'solve_basics']``).  Parameters with no
            group are dropped.  Sheets that lose all their columns are
            dropped, unless listed under a selected group in
            ``always_include_with_groups`` in ``export_settings.yaml``.
        units_row: When True, the first metadata row of the standard sheets (label ``unit``) holds only each
            parameter's unit; the full description stays in the note on the parameter name.
        omit_empty_columns: When True, a parameter column with no value on its constant or periodic sheet is
            left out (the reference block to the right still lists it).  A sheet whose parameter columns are all
            empty keeps them.
        verbose: When True, print the progress and the summary of the written workbook.  A warning prints always.

    Raises :class:`~flextool.export_to_tabular.sheet_config.UnexportableValueError`, and writes no file, when the
    database holds a value that an import of the workbook would not give back (:mod:`.workbook_check`).
    """
    with _no_cycle_collection():
        try:
            _export(db_url, output_path, include_advanced, include_groups, units_row, omit_empty_columns, verbose)
        except IllegalCharacterError as exc:
            raise UnexportableValueError(
                f"The workbook is not written: a text of the database has a control character, which a cell cannot "
                f"hold ({str(exc)!r}).  Correct the text in the database and export again.") from exc


def _export(
    db_url: str,
    output_path: str,
    include_advanced: bool,
    include_groups: list[str] | None,
    units_row: bool,
    omit_empty_columns: bool,
    verbose: bool,
) -> None:
    """:func:`export_to_excel` after its arguments are settled."""
    # 1. Read all data from the database
    if verbose:
        print(f"Reading database: {db_url}")
    db_contents: DatabaseContents = read_database(db_url)

    # 1b. Build index classifier and entity alternatives index
    _common._index_classifier = IndexClassifier(db_contents)
    _common._build_entity_alts_index(db_contents)

    # 2. Load settings and build ordered sheet specifications
    if verbose:
        print("Building sheet specifications...")
    settings = load_settings()

    # 2b. Load data type overrides and width settings
    _v2_metadata._data_type_overrides = settings.get("data_type_overrides", {})
    _v2_metadata._units_row = units_row
    _transposed._stochastic_index_names = settings.get("stochastic_index_names",
                                                        ["forecast", "branch_time", "time", "is_realized"])
    _periodic._time_structure_classes = set(settings.get("time_structure_classes", []))
    index_names.configure(settings)
    specs: list[SheetSpec] = build_sheet_specs(
        db_contents,
        settings,
        include_groups=set(include_groups) if include_groups else None,
    )
    navigate_groups: list[dict[str, Any]] = settings.get("navigate_groups", [])
    tab_color_map = _build_tab_color_map(navigate_groups) if navigate_groups else {}

    # Filter out advanced sheets unless requested OR they have data
    advanced_sheets: set[str] = set(settings.get("advanced_sheets", []))
    if not include_advanced:
        # Pre-build a set of (class, param) pairs that have data for fast lookup
        _data_keys: set[tuple[str, str]] = set()
        for (cls, _bn, pn, _alt) in db_contents.parameter_values:
            _data_keys.add((cls, pn))

        def _has_data(spec: SheetSpec) -> bool:
            for cls in spec.entity_classes:
                for pn in spec.parameter_names:
                    if (cls, pn) in _data_keys:
                        return True
            return False

        specs = [s for s in specs
                 if s.sheet_name not in advanced_sheets or _has_data(s)]

    assign_marker_homes(specs, db_contents)

    # Load info rows setting
    _transposed._info_rows = settings.get("info_rows", {})

    # 3. Create the workbook
    wb = Workbook()

    # 4. Delete the default 'Sheet' worksheet
    if "Sheet" in wb.sheetnames:
        del wb["Sheet"]

    check = WorkbookCheck(db_contents)

    # Track counts by layout for the summary
    layout_counts: dict[str, int] = {}

    # 5. Write each sheet
    for spec in specs:
        ws = wb.create_sheet(spec.sheet_name)
        layout = spec.layout

        if layout == "constant":
            # A pure-array parameter (model_solve_sequence etc.) gets a transposed sheet
            if (len(spec.parameter_names) == 1
                    and is_pure_array_param(spec.parameter_names[0], spec.entity_classes, db_contents)):
                write_array_transposed_sheet_v2(ws, spec, db_contents)
            else:
                ws = _write_parameter_sheet(wb, ws, write_constant_sheet_v2, spec, db_contents, omit_empty_columns)
        elif layout == "periodic":
            ws = _write_parameter_sheet(wb, ws, write_periodic_sheet_v2, spec, db_contents, omit_empty_columns)
        elif layout == "nested_periodic":
            write_nested_periodic_sheet_v2(ws, spec, db_contents)
        elif layout == "timeseries":
            write_timeseries_sheet_v2(ws, spec, db_contents)
        elif layout == "stochastic":
            write_stochastic_sheet_v2(ws, spec, db_contents)
        elif layout == "ladder":
            write_ladder_sheet_v2(ws, spec, db_contents)
        elif layout == "link":
            write_link_sheet_v2(ws, spec, db_contents)
        elif layout == "scenario":
            write_scenario_sheet(ws, db_contents)
        elif layout == "alternative":
            write_alternative_sheet(ws, db_contents)
        elif layout == "navigate":
            # The navigate sheet carries the database version and metadata rows
            write_navigate_sheet(ws, specs, navigate_groups=navigate_groups, version=db_contents.version,
                                 metadata_rows=db_contents.metadata_rows)
        else:
            print(f"  Warning: unknown layout '{layout}' for sheet '{spec.sheet_name}', skipping.")
            continue

        _common.check_sheet_size(ws.title, ws.max_row, ws.max_column)
        if layout not in ("link", "scenario", "alternative", "navigate"):
            check.add(ws, spec.entity_classes, [*spec.pre_ea_params, *spec.parameter_names])

        # Set tab color from navigate group config
        if spec.sheet_name in tab_color_map:
            ws.sheet_properties.tabColor = tab_color_map[spec.sheet_name]

        layout_counts[layout] = layout_counts.get(layout, 0) + 1

    check.finish(set(include_groups) if include_groups else None)

    # 6. Ensure the output directory exists and save
    output_dir = Path(output_path).parent
    output_dir.mkdir(parents=True, exist_ok=True)

    _cells_as_text(wb)
    _save_workbook(wb, output_path)
    _release_cells(wb)

    # 7. Print summary
    if not verbose:
        return
    total = len(specs)
    print(f"\nExport complete: {output_path}")
    print(f"  Total sheets: {total}")
    for layout_type, count in sorted(layout_counts.items()):
        print(f"    {layout_type}: {count}")
    if db_contents.version is not None:
        version_display = int(db_contents.version) if db_contents.version == int(db_contents.version) else db_contents.version
        print(f"  DB version: {version_display}")
