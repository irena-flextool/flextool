"""Static guards for the CLAUDE.md invariants that no behavioural test pins at the point of the mistake.

Each guard scans source text and fails with the rule and the way out, so the message carries the guidance where it is
needed.  The counted ones are ratchets: a count may fall (lower its baseline here) but never rise without a decision.

* Axis detection by column name in the engine (invariant 2): a DB parameter's period / time axis comes from
  ``_param_shapes`` (``resolve_param_shape`` → ``broadcast_to_period_time`` → ``promote_param_to_dt``), never from
  ``"t" in df.columns``.  Spine names an unnamed Map index ``"x"``, so a column-name check misreads a time series as a
  scalar and cross-joins it against the whole timeline.
* Tests reading a generated template database (invariant 3): tests build their database from JSON (``json_to_db``,
  ``schema_db_url``); a template ``.sqlite`` lags the schema and concurrent xdist opens of one file can hang Windows CI.
* Value columns rendered with a cast in the vectorized emit (invariant 5): render with ``_render_value_column`` (the
  ``repr()`` loop); ``.cast(pl.Utf8)`` diverges on sci-notation padding and ``NaN``.
* Module size: a module stays under ``MAX_MODULE_LINES``; the larger ones may not grow more than ``GROWTH_SLACK``
  lines past their size when the ratchet was set.  Agents read and edit large modules badly; new code goes in a new,
  cohesive module.
* ``node_type`` in the ``Base`` alternative of a fixture or shipped example JSON: an old migration step wrote
  ``commodity`` there for every node, and a scenario that ranks ``Base`` above the real type turns the node into a
  commodity node.  Give a node its type in the alternative that defines it.
* ``with DatabaseMapping(...)``: leaving the block closes only the session; the engine's pooled SQLite connection
  stays open until the garbage collector finalises it.  On Windows the file cannot be deleted meanwhile, and Python
  3.13+ reports the finalised connection as an unclosed-database ``ResourceWarning`` in whichever test the collection
  happens to run (pytest turns it into that test's failure).  Open with ``open_database_mapping``, which also
  disposes the engine.
* FlexTool's own version read with ``importlib.metadata.version("flextool")``: in an editable install the metadata is
  frozen at the last ``pip install -e .``.  ``flextool.update_flextool.install_info.flextool_version`` reads the
  checkout's ``pyproject.toml`` there, and ``flextool_version_label`` adds the test-build tag for people to read.
"""
from __future__ import annotations

import ast
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

_AXIS_BY_NAME = re.compile(r"""["'](t|time|step|d|period)["'] (not )?in [A-Za-z_][\w.\[\]"']*\.columns""")

#: Column-name axis checks per engine module today.  They read model-internal frames whose columns the engine itself
#: wrote, which is fine; the count stops a new one appearing unnoticed.
AXIS_BY_NAME_BASELINE: dict[str, int] = {
    "flextool/engine/input/_inmemory_reader.py": 3,
    "flextool/engine/input/_param_shapes.py": 4,
    "flextool/engine/model/_commodity_ladder.py": 1,
    "flextool/engine/model/_cumulative_invest.py": 2,
    "flextool/engine/model/_period_rows.py": 2,
    "flextool/engine/model/core/_storage_links.py": 1,
    "flextool/engine/model/core/_storage_state.py": 1,
    "flextool/engine/model/core/_user_constraints.py": 1,
    "flextool/engine/output/_reserve_report.py": 1,
    "flextool/engine/preprocess/_invest_seeds.py": 2,
    "flextool/engine/preprocess/_solve_context.py": 4,
    "flextool/engine/preprocess/flex_data/_coarse.py": 4,
    "flextool/engine/preprocess/flex_data/_handoff_commodity.py": 10,
    "flextool/engine/preprocess/flex_data/_load.py": 1,
    "flextool/engine/preprocess/flex_data/_load_features.py": 2,
    "flextool/engine/preprocess/flex_data/_load_storage.py": 1,
    "flextool/engine/preprocess/flex_data/_realized_end.py": 3,
    "flextool/engine/preprocess/params/_branch.py": 5,
    "flextool/engine/preprocess/params/_coarse.py": 1,
    "flextool/engine/preprocess/params/_derived/_active_steps.py": 1,
    "flextool/engine/preprocess/params/_derived/_dtttdt.py": 2,
    "flextool/engine/preprocess/params/_derived/_existing_capacity.py": 4,
    "flextool/engine/preprocess/params/_derived/_handoff_state.py": 1,
    "flextool/engine/preprocess/params/_derived/_inflation.py": 2,
    "flextool/engine/preprocess/params/_derived/_ladder.py": 2,
    "flextool/engine/preprocess/params/_derived/_periods.py": 5,
    "flextool/engine/preprocess/params/_derived/_storage.py": 1,
    "flextool/engine/preprocess/params/_derived/_time.py": 1,
    "flextool/engine/preprocess/params/_direct.py": 4,
    "flextool/engine/preprocess/params/_discount.py": 1,
    "flextool/engine/preprocess/params/_lifetime_costs.py": 1,
    "flextool/engine/solve/_benders.py": 1,
    "flextool/engine/solve/_warm.py": 2,
}

_TEMPLATE_DB = re.compile(
    r"""["'/](comparison_settings|examples|input_data_template|output_info|output_settings|results_template"""
    r"""|time_settings_only)\.sqlite["']""")

#: Test modules that name a template database today (most copy it to tmp_path or open it read-only first).
TEMPLATE_DB_READERS: frozenset[str] = frozenset({
    "tests/conftest.py",
    "tests/docs/test_parameter_catalogue.py",
    "tests/engine/test_param_shapes_phase_a.py",
    "tests/engine/test_spinedb_settings.py",
    "tests/gui/test_input_source_numbering.py",
    "tests/model/test_examples_e2e.py",
    "tests/spinedb_backend/test_parsed_value_eviction.py",
    "tests/test_ensure_settings_db.py",
    "tests/test_export_to_tabular.py",
    "tests/test_open_results_db.py",
    "tests/test_safe_names.py",
    "tests/update_flextool/test_ensure_runtime_files.py",
    # names the schema sources of old release tags as git paths; opens no file
    "tests/update_flextool/test_migration_sweep_sources.py",
    "tests/update_flextool/test_settings_param_sync.py",
})

MAX_MODULE_LINES = 1500
GROWTH_SLACK = 150

#: Lines of each module over MAX_MODULE_LINES when the ratchet was set (2026-11-24).  Lower an entry when the
#: module shrinks; drop it when it is split under the limit.
LARGE_MODULES: dict[str, int] = {
    "flextool/assistant/chat_cli.py": 1592,
    "flextool/assistant/session.py": 1948,
    "flextool/engine/input/_param_shapes.py": 3525,
    "flextool/engine/input/_solve_config.py": 1915,
    "flextool/engine/input/_spinedb_reader.py": 1890,
    "flextool/engine/input/_timeline.py": 1872,
    "flextool/engine/model/_group_slack.py": 1570,
    "flextool/engine/model/_reserve.py": 1897,
    "flextool/engine/preprocess/emit/_arc_unions.py": 1577,
    "flextool/engine/preprocess/emit/_inflow_scaling.py": 1555,
    "flextool/engine/preprocess/emit/_period_params.py": 2576,
    "flextool/engine/preprocess/params/_branch.py": 2119,
    "flextool/engine/preprocess/params/_direct.py": 3243,
    "flextool/engine/preprocess/params/_projection.py": 2206,
    "flextool/engine/solve/_benders.py": 3657,
    "flextool/engine/solve/_orchestration/_cascade.py": 3012,
    "flextool/engine/solve/_run_model/_native_run_model.py": 1659,
    "flextool/engine/solve/_solver_dispatch.py": 1874,
    "flextool/engine/solve/_subprocess_solve.py": 2951,
    "flextool/export_to_tabular/excel_writer.py": 3570,
    "flextool/gui/dialogs/plot_settings_picker.py": 2215,
    "flextool/gui/execution_manager.py": 2080,
    "flextool/gui/main_window.py": 6943,
    "flextool/gui/result_viewer.py": 4662,
    "flextool/input_derivation/_validators.py": 3303,
    "flextool/plot_outputs/plan.py": 1869,
    "flextool/plot_outputs/plot_bars.py": 1543,
    "flextool/process_inputs/read_tabular_with_specification.py": 1502,
    "flextool/process_inputs/write_old_flextool_to_db.py": 4055,
    "flextool/process_outputs/_output_meta.py": 2045,
    "flextool/process_outputs/read_highs_solution.py": 2162,
    "flextool/process_outputs/read_parameters.py": 2018,
    "flextool/process_outputs/write_outputs.py": 1566,
    "flextool/project_package.py": 1647,
    "tools/assistant_eval.py": 3531,
    "tools/lp_snapshot.py": 3490,
    # One topic: the proof that a split only moved code; the class-into-mixins check (check 8) shares its
    # resolution, scope and order logic.
    "tools/split_check.py": 1530,
}

_VALUE_CAST = re.compile(r"""col\(\s*["']value["']\s*\)\s*\.cast\(\s*(pl\.)?(Utf8|String)\b""")


def _sources(folder: str) -> dict[str, str]:
    return {p.relative_to(ROOT).as_posix(): p.read_text(encoding="utf-8")
            for p in sorted((ROOT / folder).rglob("*.py"))}


def test_no_new_axis_detection_by_column_name():
    grown = {}
    for rel, text in _sources("flextool/engine").items():
        n = len(_AXIS_BY_NAME.findall(text))
        if n > AXIS_BY_NAME_BASELINE.get(rel, 0):
            grown[rel] = (AXIS_BY_NAME_BASELINE.get(rel, 0), n)
    assert not grown, (
        f"New column-name axis checks (baseline, now): {grown}.  A DB parameter's period / time axis must come from "
        "flextool/engine/input/_param_shapes.py (resolve_param_shape -> broadcast_to_period_time -> "
        "promote_param_to_dt); Spine names an unnamed Map index 'x', so a column-name check misreads a time series. "
        "If the frame is model-internal (columns the engine wrote itself), raise the baseline in "
        "tests/test_invariant_guards.py and say why in the commit message.")


def test_no_new_test_reads_a_template_database():
    new = sorted(rel for rel, text in _sources("tests").items()
                 if _TEMPLATE_DB.search(text) and rel not in TEMPLATE_DB_READERS)
    assert not new, (
        f"{new} name a template .sqlite.  Build the test database from JSON in tmp_path (json_to_db, the "
        "session-scoped schema_db_url) instead.  If the test must read a template, open it read-only or from a "
        "tmp_path copy and add the module to TEMPLATE_DB_READERS in tests/test_invariant_guards.py.")


def test_template_reader_list_has_no_stale_entries():
    sources = _sources("tests")
    stale = sorted(rel for rel in TEMPLATE_DB_READERS if not _TEMPLATE_DB.search(sources.get(rel, "")))
    assert not stale, f"Drop from TEMPLATE_DB_READERS (no longer name a template database): {stale}"


def test_emit_renders_value_columns_without_a_cast():
    hits = [f"{rel}:{text.count(chr(10), 0, m.start()) + 1}"
            for rel, text in _sources("flextool/engine/preprocess/emit").items()
            for m in _VALUE_CAST.finditer(text)]
    assert not hits, (
        f"value column cast to a string in the vectorized emit: {hits}.  Render it with _render_value_column "
        "(flextool/engine/preprocess/emit/_vectorize.py, the repr() loop): .cast(pl.Utf8) diverges from the "
        "per-roll writer on sci-notation padding and NaN, which breaks byte parity.")


def test_modules_do_not_grow_past_their_ratchet():
    grown = {}
    for folder in ("flextool", "tools"):
        for rel, text in _sources(folder).items():
            lines = text.count("\n")
            limit = LARGE_MODULES[rel] + GROWTH_SLACK if rel in LARGE_MODULES else MAX_MODULE_LINES
            if lines > limit:
                grown[rel] = (limit, lines)
    assert not grown, (
        f"Modules over their size limit (limit, lines): {grown}.  Put the code where it belongs by topic.  If that "
        "is this module, raise its entry in LARGE_MODULES (tests/test_invariant_guards.py) and say why in the commit "
        "message.  A module over its limit is a candidate for a planned refactor; do not split it piecemeal to get "
        f"under the limit (a new module of its own topic stays under {MAX_MODULE_LINES} lines).")


def test_large_module_list_has_no_stale_entries():
    stale = sorted(rel for rel in LARGE_MODULES if not (ROOT / rel).exists())
    assert not stale, f"Drop from LARGE_MODULES (the module no longer exists): {stale}"


def test_no_example_json_sets_node_type_in_base():
    files = sorted((ROOT / "tests" / "fixtures").glob("*.json")) + sorted(
        (ROOT / "flextool" / "schemas" / "canonical_databases").glob("*.json"))
    hits = {}
    for path in files:
        data = json.loads(path.read_text(encoding="utf-8"))
        rows = data.get("parameter_values", []) if isinstance(data, dict) else []
        nodes = sorted(row[1] for row in rows if row[0] == "node" and row[2] == "node_type" and row[4] == "Base")
        if nodes:
            hits[path.relative_to(ROOT).as_posix()] = nodes
    assert not hits, (
        f"node_type set in the Base alternative: {hits}.  A scenario that ranks Base above the node's own "
        "alternative makes the node a commodity node.  Set node_type in the alternative that defines the node.")


def _tracked_python(*folders: str) -> list[Path]:
    """The tracked ``.py`` files under *folders* (a local, git-ignored module is the owner's own); every file when
    git cannot list them."""
    try:
        out = subprocess.run(["git", "ls-files", "--", *folders], cwd=ROOT, capture_output=True, text=True,
                             encoding="utf-8", check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return sorted(p for folder in folders for p in (ROOT / folder).rglob("*.py"))
    return sorted(ROOT / line for line in out.splitlines() if line.endswith(".py"))


def test_no_database_mapping_is_opened_as_a_bare_context():
    hits = []
    for path in _tracked_python("flextool", "tests", "tools"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, (ast.With, ast.AsyncWith)):
                continue
            for item in node.items:
                call = item.context_expr
                func = call.func if isinstance(call, ast.Call) else None
                name = func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else ""
                if name == "DatabaseMapping":
                    hits.append(f"{path.relative_to(ROOT).as_posix()}:{node.lineno}")
    assert not hits, (
        f"with DatabaseMapping(...) at {hits}.  Leaving the block closes only the session: the SQLite connection stays "
        "open until garbage collection (a Windows file lock, and an unclosed-database ResourceWarning that fails a "
        "later test on Python 3.13+).  Use flextool.update_flextool.db_handle.open_database_mapping, which closes "
        "the engine too.")


#: The one module that reads FlexTool's version from the package metadata.
_VERSION_HELPER = "flextool/update_flextool/install_info.py"


def test_flextool_version_is_read_only_through_the_helper():
    hits = []
    for path in _tracked_python("flextool", "tests", "tools"):
        rel = path.relative_to(ROOT).as_posix()
        if rel == _VERSION_HELPER:
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Call) or not node.args:
                continue
            func = node.func
            name = func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else ""
            first = node.args[0]
            if name == "version" and isinstance(first, ast.Constant) and first.value == "flextool":
                hits.append(f"{rel}:{node.lineno}")
    assert not hits, (
        f'version("flextool") at {hits}.  In an editable install the package metadata is frozen at the last '
        "`pip install -e .`, so it reports an old version.  Use flextool.update_flextool.install_info.flextool_version "
        "(compared, stored) or flextool_version_label (shown to people: adds the test-build tag).")
