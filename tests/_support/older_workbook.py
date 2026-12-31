"""A workbook as FlexTool 4.8.0 to 4.8.4 exported it, made from one that this FlexTool exports (an export of a database
of an older data version is refused, and the repository holds no workbooks)."""
from __future__ import annotations

from pathlib import Path

import openpyxl


def as_workbook_of(version: int, xlsx: Path, target: Path) -> Path:
    """A copy of the workbook *xlsx* at *target* as FlexTool wrote it at data version *version*, 88 (4.8.0), 89 (4.8.1) or 90
    (4.8.2 to 4.8.4): the version cell, and below 90 every cell that is a parameter or a ``co2_method`` choice which data
    version 90 renamed (column heads, ``ladder`` rows, values) with the old name.  What version 91 changed is not set back:
    *xlsx* has to hold the parameters and values of version 90 already.  Returns *target*."""
    from flextool.process_inputs.read_self_describing_excel import NAVIGATE_VERSION_LABEL
    from flextool.update_flextool.db_migration.v90_names import V90_CO2_CHOICES, V90_RENAMES

    assert version in (88, 89, 90)
    old = {} if version == 90 else {new: name for _cls, name, new in V90_RENAMES} | {new: name for name, new in V90_CO2_CHOICES.items()}
    wb = openpyxl.load_workbook(str(xlsx))
    try:
        for sheet in wb:
            for cell in (cell for row in sheet.iter_rows() for cell in row):
                if cell.value == NAVIGATE_VERSION_LABEL:
                    sheet.cell(cell.row, cell.column + 1).value = version
                elif isinstance(cell.value, str) and cell.value.removeprefix("parameter: ") in old:
                    cell.value = cell.value.replace(name := cell.value.removeprefix("parameter: "), old[name])
        wb.save(str(target))
    finally:
        wb.close()
    return target
