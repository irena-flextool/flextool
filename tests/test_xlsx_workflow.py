"""The full FlexTool workflow from a workbook: the examples database -> xlsx -> Spine database -> model run -> results.

The workbook is exported from ``schemas/canonical_databases/templates_examples.json`` (never the files under
``templates/``), read by the self-describing importer's command, and the scenario ``coal`` (one solve, one period) is run
from the database by the command line.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from flextool.export_to_tabular.export_to_excel import export_to_excel
from flextool.update_flextool.db_handle import open_database_mapping
from flextool.update_flextool.initialize_database import initialize_database
from tests.db_utils import new_db

FLEXTOOL_ROOT = Path(__file__).resolve().parent.parent
TEMPLATES_JSON = FLEXTOOL_ROOT / "flextool" / "schemas" / "canonical_databases" / "templates_examples.json"


def _command(module: str, *args: str) -> None:
    done = subprocess.run([sys.executable, "-m", f"flextool.cli.{module}", *args], capture_output=True, text=True,
                          encoding="utf-8", cwd=str(FLEXTOOL_ROOT), timeout=300)
    assert done.returncode == 0, f"{module}:\nstdout: {done.stdout}\nstderr: {done.stderr}"


def _contents(url: str) -> tuple[set[str], set[str]]:
    """The scenarios and the units of a database."""
    with open_database_mapping(url) as db:
        return ({s["name"] for s in db.get_scenario_items()},
                {e["name"] for e in db.get_items("entity") if e["entity_class_name"] == "unit"})


def test_full_workflow_from_xlsx(tmp_path) -> None:
    """The import replaces what the database held (the unit ``old``), again when it is run once more; then the run of a
    scenario writes its result files."""
    source, xlsx = f"sqlite:///{(tmp_path / 'src.sqlite').as_posix()}", tmp_path / "example_input.xlsx"
    initialize_database(str(TEMPLATES_JSON), str(tmp_path / "src.sqlite"))
    export_to_excel(source, str(xlsx), include_advanced=True)
    url = new_db(tmp_path / "input.sqlite", entities=[("unit", ("old",))])
    assert "old" in _contents(url)[1]
    for _ in range(2):
        _command("cmd_read_self_describing_tabular_input", str(xlsx), url)
        assert _contents(url) == _contents(source) and "coal" in _contents(url)[0]
    (tmp_path / "work").mkdir()
    _command("cmd_run_flextool", url, "--scenario-name", "coal", "--work-folder", str(tmp_path / "work"),
             "--write-methods", "parquet", "--output-location", str(tmp_path))
    assert list((tmp_path / "output_parquet").rglob("*.parquet"))
