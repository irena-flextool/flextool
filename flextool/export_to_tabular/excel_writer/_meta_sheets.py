"""The scenario, alternative, version and navigate sheets.

Part of :mod:`flextool.export_to_tabular.excel_writer` (see the package docstring)."""

from __future__ import annotations

from typing import Any

from openpyxl.styles import Font, PatternFill
from openpyxl.styles.colors import Color
from openpyxl.worksheet.worksheet import Worksheet

from flextool.export_to_tabular.db_reader import DatabaseContents

from flextool.export_to_tabular.formatting import (
    add_navigate_link,
    auto_column_width,
    fit_column_widths,
    freeze_panes_at,
    FILL_ENTITY_HEADER,
    FILL_PARAM_HEADER,
    FONT_NAVIGATE_LINK,
)
from flextool.export_to_tabular.sheet_config import SheetSpec


# ---------------------------------------------------------------------------
# Scenario sheet
# ---------------------------------------------------------------------------


def write_scenario_sheet(
    ws: Worksheet,
    db_contents: DatabaseContents,
    include_stochastics: bool = False,
) -> None:
    """Write the scenario sheet with formatting.

    Layout:
        Row 1: navigate | Scenario names
        Row 2: index:   | scenario_1 | scenario_2 | ...
        Row 3: base_alternative | alt | alt | ...
        Row 4-33: alternative_1..30 | ...
    """
    scenarios = db_contents.scenarios
    font_dark = Font(color=Color(theme=1, tint=0.0))

    # Row 1: 'navigate' | 'Scenario names'
    cell_b1 = ws.cell(row=1, column=2, value="Scenario names")
    cell_b1.font = font_dark

    # Row 2: 'index:' | scenario names
    ws.cell(row=2, column=1, value="index:")
    for col_idx, sc in enumerate(scenarios, start=2):
        cell = ws.cell(row=2, column=col_idx, value=sc["name"])
        cell.fill = FILL_ENTITY_HEADER
        cell.font = font_dark

    # Row 3: 'base_alternative' | alt names (rank 0)
    cell_a3 = ws.cell(row=3, column=1, value="base_alternative")
    cell_a3.fill = FILL_PARAM_HEADER
    cell_a3.font = font_dark
    for col_idx, sc in enumerate(scenarios, start=2):
        alts = sc.get("alternatives", [])
        if alts:
            cell = ws.cell(row=3, column=col_idx, value=alts[0][0])
            cell.font = font_dark

    # Rows 4-33: alternative_1..30 — autofill to 30
    max_alts = max((len(sc.get("alternatives", [])) for sc in scenarios), default=0)
    total_alt_rows = max(30, max_alts)

    for alt_idx in range(1, total_alt_rows + 1):
        row = 3 + alt_idx
        cell_label = ws.cell(row=row, column=1, value=f"alternative_{alt_idx}")
        cell_label.fill = FILL_PARAM_HEADER
        cell_label.font = font_dark
        for col_idx, sc in enumerate(scenarios, start=2):
            alts = sc.get("alternatives", [])
            if alt_idx < len(alts):
                cell = ws.cell(row=row, column=col_idx, value=alts[alt_idx][0])
                cell.font = font_dark

    add_navigate_link(ws)
    columns: dict[int, tuple[str, int]] = {1: ("key", 1)}
    for col_idx in range(2, len(scenarios) + 2):
        columns[col_idx] = ("scenario", 2)
    fit_column_widths(ws, columns)
    freeze_panes_at(ws, 3, 2)


# ---------------------------------------------------------------------------
# Alternative sheet
# ---------------------------------------------------------------------------

def write_alternative_sheet(ws: Worksheet, db_contents: DatabaseContents) -> None:
    """Write every alternative of the database, in its order, with its description, so that an alternative with
    no data and in no scenario survives the workbook too.

    Layout:
        Row 1: navigate    | Alternative names
        Row 2: alternative | description
        Row 3+: name       | description
    """
    from flextool.process_inputs.alternative_sheet import ALTERNATIVE_SHEET_MARKER

    font_dark = Font(color=Color(theme=1, tint=0.0))
    ws.cell(row=1, column=2, value=ALTERNATIVE_SHEET_MARKER).font = font_dark
    for col, label in ((1, "alternative"), (2, "description")):
        cell = ws.cell(row=2, column=col, value=label)
        cell.fill = FILL_PARAM_HEADER
        cell.font = font_dark
    for row, name in enumerate(db_contents.alternatives, start=3):
        ws.cell(row=row, column=1, value=name)
        description = db_contents.alternative_descriptions.get(name)
        if description:
            ws.cell(row=row, column=2, value=description)
    add_navigate_link(ws)
    fit_column_widths(ws, {1: ("key", 1), 2: ("key", 1)})
    freeze_panes_at(ws, 3, 1)


# ---------------------------------------------------------------------------
# Version sheet
# ---------------------------------------------------------------------------


def write_version_sheet(
    ws: Worksheet,
    version: float | None,
    metadata_rows: list[tuple[str, str]] | None = None,
) -> None:
    """Write the version sheet: the version in A1, then one row per
    behaviour-change marker and installed extension (name in column A, value
    in column B)."""
    if version is not None:
        version_int = int(version) if version == int(version) else version
        ws.cell(row=1, column=1, value=f"Generated from FlexTool sqlite version: {version_int}")
    else:
        ws.cell(row=1, column=1, value="Generated from FlexTool sqlite")
    for i, (name, value) in enumerate(metadata_rows or ()):
        ws.cell(row=2 + i, column=1, value=name)
        ws.cell(row=2 + i, column=2, value=value)


# ---------------------------------------------------------------------------
# Navigate sheet
# ---------------------------------------------------------------------------


def write_navigate_sheet(
    ws: Worksheet,
    all_specs: list[SheetSpec],
    navigate_groups: list[dict[str, Any]] | None = None,
    version: float | None = None,
    metadata_rows: list[tuple[str, str]] | None = None,
) -> None:
    """Write the navigate sheet with grouped, colour-coded hyperlinks.

    Args:
        ws: Target worksheet.
        all_specs: All sheet specifications (used for fallback if no groups).
        navigate_groups: Navigate group configuration from export_settings.yaml.
        version: FlexTool DB version to display.
        metadata_rows: Behaviour-change markers and installed extensions of the
            database, written below the version (name in column F, value in
            column G).
    """
    # Build set of sheet names that actually exist in the workbook specs
    existing_sheets: set[str] = {spec.sheet_name for spec in all_specs if spec.layout != "navigate"}

    if not navigate_groups:
        # Fallback: flat 3-column list (original behaviour)
        _write_navigate_flat(ws, all_specs, existing_sheets)
        return

    # --- Row 1: column headers ---
    ws.cell(row=1, column=1, value="Constants")
    ws.cell(row=1, column=2, value="Periodic")
    ws.cell(row=1, column=3, value="Timeseries")
    ws.cell(row=1, column=4, value="Stochastic")

    # --- Column F: help text ---
    help_lines = [
        "FlexTool can take parameter data in four ways:",
        "- constants (sheet ends with '_c') - Almost any value can be a constant or can be set as a time series.",
        "- period series (sheets ends with '_p') - These parameters have a period index (e.g. year).",
        "- time series (sheets ends with '_t') - These parameters can have values for each timestep.",
        "- stochastic (sheets ends with '_s') - These parameters have forecast branches with time series.",
        "  Period + time maps of such a parameter are on its '_pt' sheet.",
        "",
        "Some sheets establish only relationships between entities without additional parameters.",
        "",
        "Parameters with valid types (drop-down lists) show allowed values when you select the cell.",
    ]
    for i, text in enumerate(help_lines):
        if text:
            ws.cell(row=1 + i, column=6, value=text)

    # --- Version info at E15 ---
    if version is not None:
        version_int = int(version) if version == int(version) else version
        ws.cell(row=15, column=6, value="FlexTool DB version:")
        ws.cell(row=15, column=7, value=version_int)
    for i, (name, value) in enumerate(metadata_rows or ()):
        ws.cell(row=16 + i, column=6, value=name)
        ws.cell(row=16 + i, column=7, value=value)

    # --- Write grouped rows ---
    current_row = 2  # start after header row

    for group in navigate_groups:
        group_color = group["color"]
        group_fill = PatternFill(patternType="solid", fgColor=group_color)
        rows_in_group = group.get("rows", [])

        for sheet_row in rows_in_group:
            # Place each sheet name into columns A, B, C in order
            for col_offset, sheet_name in enumerate(sheet_row):
                if sheet_name in existing_sheets:
                    col = col_offset + 1  # 1-based
                    cell = ws.cell(row=current_row, column=col, value=sheet_name)
                    cell.hyperlink = f"#{sheet_name}!A1"
                    cell.font = FONT_NAVIGATE_LINK

            # Apply group fill to columns A, B, C for this row
            for col in range(1, 5):
                ws.cell(row=current_row, column=col).fill = group_fill

            current_row += 1

        # Blank separator row after each group
        current_row += 1

    # --- Sheet mappings section (documents multi-mapping entity classes) ---
    mapping_specs = [s for s in all_specs
                     if s.direction_map and len(s.entity_classes) > 1
                     and s.sheet_name in existing_sheets]
    if mapping_specs:
        current_row += 1
        header_fill = PatternFill(patternType="solid", fgColor="BDD7EE")
        ws.cell(row=current_row, column=1, value="Sheet mappings")
        ws.cell(row=current_row, column=1).fill = header_fill
        ws.cell(row=current_row, column=2, value="Entity classes")
        ws.cell(row=current_row, column=2).fill = header_fill
        ws.cell(row=current_row, column=3, value="Filter column")
        ws.cell(row=current_row, column=3).fill = header_fill
        ws.cell(row=current_row, column=4, value="Filter value")
        ws.cell(row=current_row, column=4).fill = header_fill
        ws.cell(row=current_row, column=5, value="Dimensions")
        ws.cell(row=current_row, column=5).fill = header_fill
        ws.cell(row=current_row, column=6, value="Orientation")
        ws.cell(row=current_row, column=6).fill = header_fill
        current_row += 1

        seen_sheets: set[str] = set()
        for spec in mapping_specs:
            if spec.sheet_name in seen_sheets:
                continue
            seen_sheets.add(spec.sheet_name)

            orientation = "rows" if spec.layout == "timeseries" else "columns"
            for cls_name, direction_val in spec.direction_map.items():
                ws.cell(row=current_row, column=1, value=spec.sheet_name)
                ws.cell(row=current_row, column=2, value=cls_name)
                ws.cell(row=current_row, column=3, value=spec.direction_column)
                ws.cell(row=current_row, column=4, value=direction_val)
                dims = ", ".join(spec.entity_columns)
                ws.cell(row=current_row, column=5, value=dims)
                ws.cell(row=current_row, column=6, value=orientation)
                current_row += 1

    auto_column_width(ws)


def _write_navigate_flat(
    ws: Worksheet,
    all_specs: list[SheetSpec],
    existing_sheets: set[str],
) -> None:
    """Fallback: write a flat 3-column navigate sheet (original behaviour)."""
    constants: list[str] = []
    periodic: list[str] = []
    timeseries: list[str] = []

    for spec in all_specs:
        if spec.layout == "navigate":
            continue
        elif spec.layout in ("periodic", "nested_periodic"):
            periodic.append(spec.sheet_name)
        elif spec.layout == "timeseries":
            timeseries.append(spec.sheet_name)
        else:
            constants.append(spec.sheet_name)

    ws.cell(row=1, column=1, value="Constants")
    ws.cell(row=1, column=2, value="Periodic")
    ws.cell(row=1, column=3, value="Timeseries")

    for row_idx, name in enumerate(constants, start=2):
        cell = ws.cell(row=row_idx, column=1, value=name)
        cell.hyperlink = f"#{name}!A1"
        cell.font = FONT_NAVIGATE_LINK

    for row_idx, name in enumerate(periodic, start=2):
        cell = ws.cell(row=row_idx, column=2, value=name)
        cell.hyperlink = f"#{name}!A1"
        cell.font = FONT_NAVIGATE_LINK

    for row_idx, name in enumerate(timeseries, start=2):
        cell = ws.cell(row=row_idx, column=3, value=name)
        cell.hyperlink = f"#{name}!A1"
        cell.font = FONT_NAVIGATE_LINK

    auto_column_width(ws)
