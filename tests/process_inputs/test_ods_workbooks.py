"""An OpenDocument spreadsheet (``.ods``, LibreOffice's own format) imports as the same workbook saved as ``.xlsx``.

Before, the format detection and the self-describing reader opened a workbook with openpyxl, which cannot read
``.ods``: an exported workbook saved as ``.ods`` was not recognised by its version cell, was read as a FlexTool 3.x
specification workbook and failed (blank periods everywhere).  A damaged ``.ods`` reported openpyxl's "does not
support .ods" instead of what was wrong with the file.

Hand-derived expectations (the workbooks of ``test_read_tabular_input_pipeline``):
- A workbook exported from a current database with node ``n``, ``inflow`` -10 in alternative ``init``, saved as
  ``.ods``: detected as the same self-describing workbook (format and data version) as its ``.xlsx``; the import
  holds ``n`` with -10 in ``init`` and equals the import of the ``.xlsx``.
- The 3.x specification workbook saved as ``.ods``: ``bat`` becomes a storage with ``storage_state_start`` 0.5 and
  ``n`` keeps ``inflow`` -10, as from the ``.xlsx``.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from tests._support.ods import xlsx_as_ods
from tests.process_inputs.test_read_tabular_input_pipeline import (
    _contents,
    _current_db,
    _run,
    _specification_workbook,
)


def _import(monkeypatch, workbook: Path, target: Path) -> tuple:
    _current_db(target, "old")
    url = f"sqlite:///{target.as_posix()}"
    _run(monkeypatch, url, "--tabular-file-path", str(workbook))
    return _contents(url)


def test_a_self_describing_workbook_saved_as_ods_imports_as_its_xlsx(tmp_path, monkeypatch) -> None:
    from flextool.export_to_tabular.export_to_excel import export_to_excel
    from flextool.process_inputs import ExcelFormat, detect_excel_format

    source = _current_db(tmp_path / "source.sqlite", "n", alternative="init", inflow=-10.0)
    xlsx = tmp_path / "book.xlsx"
    export_to_excel(source, str(xlsx), include_advanced=True)
    ods = xlsx_as_ods(xlsx, tmp_path / "book.ods")

    assert detect_excel_format(ods) == detect_excel_format(xlsx)
    assert detect_excel_format(ods).format is ExcelFormat.SELF_DESCRIBING

    from_ods = _import(monkeypatch, ods, tmp_path / "from_ods.sqlite")
    assert ("node", ("old",)) not in from_ods[1]
    assert from_ods[2][("node", ("n",), "inflow", "init")] == -10
    assert from_ods == _import(monkeypatch, xlsx, tmp_path / "from_xlsx.sqlite")


def test_a_specification_workbook_saved_as_ods_imports(tmp_path, monkeypatch) -> None:
    ods = xlsx_as_ods(_specification_workbook(tmp_path / "spec.xlsx"), tmp_path / "spec.ods")
    _version, entities, values = _import(monkeypatch, ods, tmp_path / "input_data.sqlite")
    assert {("node", ("bat",)), ("storage", ("bat",)), ("storage__node", ("bat", "bat")),
            ("node", ("n",))} <= entities
    assert values[("storage", ("bat",), "storage_state_start", "Base")] == 0.5
    assert values[("node", ("n",), "inflow", "Base")] == -10


def test_a_damaged_ods_reports_why_it_cannot_be_read(tmp_path) -> None:
    """The error is calamine's (the only reader of .ods), not openpyxl's "does not support .ods"."""
    from flextool.process_inputs import ExcelFormat, detect_excel_format
    from flextool.process_inputs.read_tabular_with_specification import open_workbook

    damaged = tmp_path / "damaged.ods"
    damaged.write_bytes(b"not a zip archive")
    with pytest.raises(ValueError, match="cannot be read as an ODS workbook") as caught:
        open_workbook(damaged)
    assert "openpyxl" not in str(caught.value)
    assert detect_excel_format(damaged).format is ExcelFormat.UNKNOWN
