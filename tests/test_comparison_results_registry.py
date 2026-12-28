"""The scenario comparison keeps every processed result table.

``TimeSeriesResults.from_dict`` drops a parquet table that has no field, so a new output table without a field
silently vanishes from the comparison plots (the horizon tables ``nodeGroup_g_p`` / ``nodeGroup_VRE_share_g`` did).
"""
from __future__ import annotations

import ast
import fnmatch
import inspect
import re
from dataclasses import fields
from pathlib import Path

import pandas as pd

from flextool.engine.output._parquet_bundle import REGISTRY
from flextool.lean_parquet import write_lean_parquet
from flextool.process_outputs.write_outputs import ALL_OUTPUTS
from flextool.scenario_comparison.data_models import _DISPATCH_MAPPING_FILENAMES, TABLES_LEFT_OUT, TimeSeriesResults

#: What the comparison knows: a field, a dispatch mapping that it reads apart, or left out on purpose.
_KNOWN = {f.name for f in fields(TimeSeriesResults)} | _DISPATCH_MAPPING_FILENAMES | TABLES_LEFT_OUT
#: The names of result tables end with their dimensions: ``_dt_ee``, ``_d_p``, ``_gd_t``, ``_dt_``.
_TABLE_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]*_(d|dt|ed|gd|gdt|g|p)_[a-z]*")


def test_every_processed_table_has_a_field() -> None:
    processed = {key for key, spec in REGISTRY.items() if spec.category == "processed"}
    missing = sorted(processed - _KNOWN)
    assert missing == [], f"add fields to scenario_comparison/data_models.py: {missing}"


def _table_names(source: str) -> set[str]:
    """The table names in the code *source* of an output function: the second of a pair ``(table, "name")``, and any text of the
    form of one (``name="..."``, a list of names).  A changing part (``f"{kind}_capacity_ed_p"``) stands as ``*``."""
    tree = ast.parse(source)
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.JoinedStr):
            found.add("".join(part.value if isinstance(part, ast.Constant) else "*" for part in node.values))
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            found.add(node.value)
    return {name for name in found if _TABLE_NAME.fullmatch(name.replace("*", "x"))}


def test_every_table_of_an_output_function_is_known_to_the_comparison() -> None:
    """A new table needs a field in ``TimeSeriesResults`` (``scenario_comparison/data_models.py``), or a place in ``TABLES_LEFT_OUT``."""
    modules = {inspect.getmodule(output) for output in ALL_OUTPUTS}
    names = set().union(*(_table_names(inspect.getsource(module)) for module in modules))
    assert {"unit_outputNode_dt_ee", "*_cohort_capacity_ed_p", "storage_slack_*_dt_e", "cost_*_*_d_ec", "market_flow_dt_eee"} <= names
    assert sorted(name for name in names if not fnmatch.filter(_KNOWN, name)) == []


def test_a_table_as_the_docs_write_it_is_found() -> None:
    source = """def n_1(par, s, v, r, debug):
    loading = ResultTable.from_long(report, rows=["period"], columns=["line"], value="value", name="n_1_loading_dt_e")
    return [(loading, loading.name), (worst, 'n_1_worst_outage_dt_e')]"""
    assert _table_names(source) == {"n_1_loading_dt_e", "n_1_worst_outage_dt_e"}


def _write_scenario(base: Path, scenario: str, share: float) -> None:
    """The two horizon tables as write_outputs writes them (scenario level prepended to the columns)."""
    d = base / scenario
    d.mkdir(parents=True)
    g_p = pd.DataFrame(
        {"1. Loss of load share": [0.05], "2. VRE share of demand": [share], "3. Excess load share": [0.0],
         "4. Curtailed VRE of demand": [0.07], "5. Inflow (horizon total)": [5.0e6],
         "6. Curtailed VRE of potential VRE": [0.07]},
        index=pd.Index(["electricity"], name="group"))
    g_p.columns.name = "parameter"
    vre = pd.DataFrame({"electricity": [share]}, index=pd.Index(["total"], name="horizon"))
    vre.columns.name = "group"
    for name, df in (("nodeGroup_g_p", g_p), ("nodeGroup_VRE_share_g", vre)):
        write_lean_parquet(pd.concat({scenario: df}, axis=1, names=["scenario"]), d / f"{name}.parquet")


def test_comparison_keeps_and_plots_the_horizon_tables(tmp_path: Path, capsys) -> None:
    """The comparison run (the CLI path) reads both tables and draws their 'total' plots."""
    from flextool._resources import package_data_path
    from flextool.scenario_comparison.db_reader import build_scenario_folders_from_dir, get_scenario_results
    from flextool.scenario_comparison.orchestrator import run

    base = tmp_path / "output_parquet"
    _write_scenario(base, "A", 0.93)
    _write_scenario(base, "B", 0.95)
    folders = build_scenario_folders_from_dir(base, ["A", "B"])
    _folders, results = get_scenario_results(parquet_subdir="", scenario_folders=folders)
    assert "not registered" not in capsys.readouterr().out
    assert results.nodeGroup_g_p is not None and results.nodeGroup_VRE_share_g is not None
    assert set(results.nodeGroup_VRE_share_g.columns.get_level_values("scenario")) == {"A", "B"}

    plot_dir = tmp_path / "plots"
    run(db_url=None, parquet_subdir="", plot_dir=str(plot_dir),
        output_config_path=str(package_data_path("schemas/default_plots.yaml")), active_configs=["sum_periods"],
        plot_rows=[0, 167], write_to_xlsx=False, write_dispatch_xlsx=False, dispatch_plots=False, scenario_folders=folders)
    assert "not registered" not in capsys.readouterr().out
    names = {p.name for p in plot_dir.iterdir()}
    assert "NodeGroup indicators total.png" in names
    assert "NodeGroup VRE share total.png" in names
