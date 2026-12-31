"""``import flextool`` (which every ``flextool.*`` import runs first) loads polars inside the thread budget and
nothing of the output writer or the database tools; the FlexTool window's module loads neither the engine, the
result viewer's matplotlib nor networkx before the window shows.  Each check runs in a fresh interpreter.

By hand: before, ``import flextool`` imported ``flextool.process_outputs`` (matplotlib, pandas, spinedb_api) and
``flextool.update_flextool``; ``flextool.gui.main_window`` imported ``dialogs.calibrate_dialog`` → ``scenario_solves`` →
``flextool.engine`` and ``result_viewer`` → ``network_graph`` → networkx.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _modules_after(statement: str, names: list[str]) -> dict:
    code = (f"import json, os, sys\n{statement}\n"
            f"print(json.dumps({{n: n in sys.modules for n in {names!r}}}))")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, encoding="utf-8",
                          cwd=ROOT, timeout=120, check=True)
    return json.loads(done.stdout.strip().splitlines()[-1])


def test_import_flextool_loads_polars_only():
    loaded = _modules_after("import flextool", [
        "polars", "flextool.process_outputs.write_outputs", "flextool.update_flextool", "spinedb_api", "matplotlib",
    ])
    assert loaded == {"polars": True, "flextool.process_outputs.write_outputs": False,
                      "flextool.update_flextool": False, "spinedb_api": False, "matplotlib": False}


def test_the_package_names_resolve_on_first_use():
    code = ("import flextool, inspect\n"
            "from flextool.process_outputs.write_outputs import write_outputs as w\n"
            "from flextool.update_flextool import migrate_database as m, initialize_database as i\n"
            "print(flextool.write_outputs is w, flextool.migrate_database is m, flextool.initialize_database is i)")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, encoding="utf-8",
                          cwd=ROOT, timeout=120, check=True)
    assert done.stdout.split() == ["True", "True", "True"]


def test_the_thread_budget_is_restored_after_polars_loads():
    """``POLARS_MAX_THREADS`` unset before: polars got the budget, the environment is as it was."""
    code = ("import os\nos.environ.pop('POLARS_MAX_THREADS', None)\nimport flextool, polars\n"
            "print(os.environ.get('POLARS_MAX_THREADS'), polars.thread_pool_size() > 0)")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, encoding="utf-8",
                          cwd=ROOT, timeout=120, check=True)
    assert done.stdout.split() == ["None", "True"]


def test_the_window_module_leaves_the_engine_and_the_viewer_for_later():
    loaded = _modules_after("import flextool.gui.main_window", [
        "flextool.engine", "networkx", "matplotlib", "flextool.gui.result_viewer",
        "flextool.gui.dialogs.calibrate_dialog", "flextool.export_to_tabular",
    ])
    assert not any(loaded.values()), loaded


def test_the_shared_test_helpers_do_not_load_the_engine():
    """A test of a workbook, an upgrade or the window builds its databases without the engine."""
    loaded = _modules_after("import tests.db_utils, tests.engine._unit_db, tests.engine._lp_rows",
                            ["flextool.engine", "polar_high"])
    assert loaded == {"flextool.engine": False, "polar_high": False}


def test_a_project_open_outside_a_test_build_does_not_load_the_engine():
    """``storage_conversion.pending_test_copies`` (every source refresh) returns ``[]`` before importing the
    storage flattener, which imports the engine."""
    loaded = _modules_after(
        "from flextool.gui.storage_conversion import pending_test_copies\nassert pending_test_copies([]) == []",
        ["flextool.engine"])
    assert loaded == {"flextool.engine": False}
