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
* Names that data version 90 replaced (``co2_max_period`` is ``co2_max_annual``, ...): every run upgrades its database
  first, so an old name in the engine, a plot setting, a document or a fixture matches nothing.  It lives in the steps
  that wrote it, in the step that renames it and its tests, and in the inputs of an older data version.
* pandas in ``flextool/plot_outputs/``: the package plots from polars tables (``long_table``), and the pandas results of
  a run come in through one adapter, ``process_outputs/_plot_frames.py``.
"""
from __future__ import annotations

import ast
import json
import re
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.dev_tools

ROOT = Path(__file__).resolve().parents[1]

_AXIS_BY_NAME = re.compile(r"""["'](t|time|step|d|period)["'] (not )?in [A-Za-z_][\w.\[\]"']*\.columns""")

#: Column-name axis checks per engine module today.  They read model-internal frames whose columns the engine itself
#: wrote, which is fine; the count stops a new one appearing unnoticed.
AXIS_BY_NAME_BASELINE: dict[str, int] = {
    "flextool/engine/input/_inmemory_reader.py": 3,
    "flextool/engine/input/_param_shapes/_resolve.py": 4,
    "flextool/engine/model/_commodity_ladder.py": 1,
    "flextool/engine/model/_cumulative_invest.py": 2,
    "flextool/engine/model/_period_rows.py": 2,
    "flextool/engine/model/core/_storage_links.py": 1,
    "flextool/engine/model/core/_storage_state.py": 1,
    "flextool/engine/output/_reserve_report.py": 1,
    "flextool/engine/preprocess/_invest_seeds.py": 2,
    "flextool/engine/preprocess/_solve_context.py": 4,
    "flextool/engine/preprocess/flex_data/_coarse.py": 4,
    "flextool/engine/preprocess/flex_data/_handoff_commodity.py": 10,
    "flextool/engine/preprocess/flex_data/_load.py": 1,
    "flextool/engine/preprocess/flex_data/_load_features.py": 2,
    "flextool/engine/preprocess/flex_data/_load_storage.py": 1,
    "flextool/engine/preprocess/flex_data/_realized_end.py": 3,
    "flextool/engine/preprocess/params/_branch/_lineage.py": 2,
    "flextool/engine/preprocess/params/_branch/_recourse.py": 3,
    "flextool/engine/preprocess/params/_coarse.py": 1,
    "flextool/engine/preprocess/params/_derived/_active_steps.py": 1,
    "flextool/engine/preprocess/params/_derived/_dtttdt.py": 2,
    "flextool/engine/preprocess/params/_derived/_existing_capacity.py": 4,
    "flextool/engine/preprocess/params/_derived/_handoff_state.py": 1,
    "flextool/engine/preprocess/params/_derived/_ladder.py": 2,
    "flextool/engine/preprocess/params/_derived/_periods.py": 6,
    "flextool/engine/preprocess/params/_derived/_storage.py": 1,
    "flextool/engine/preprocess/params/_derived/_time.py": 1,
    "flextool/engine/preprocess/params/_direct/_commodity_co2.py": 1,
    "flextool/engine/preprocess/params/_direct/_common.py": 3,
    "flextool/engine/preprocess/params/_discount.py": 1,
    "flextool/engine/preprocess/params/_lifetime_costs.py": 1,
    "flextool/engine/solve/_benders/_master.py": 1,
    "flextool/engine/solve/_warm.py": 2,
}

_TEMPLATE_DB = re.compile(
    r"""["'/](comparison_settings|examples|input_data_template|output_info|output_settings|results_template"""
    r"""|time_settings_only)\.sqlite["']""")

#: Test modules that name a template database today (most copy it to tmp_path or open it read-only first).
TEMPLATE_DB_READERS: frozenset[str] = frozenset({
    "tests/conftest.py",
    "tests/docs/test_parameter_catalogue.py",
    "tests/engine/test_param_shapes_axes_contract.py",
    "tests/engine/test_spinedb_settings.py",
    "tests/gui/test_input_source_numbering.py",
    "tests/test_ensure_settings_db.py",
    "tests/test_export_to_tabular.py",
    "tests/test_open_results_db.py",
    "tests/test_safe_names.py",
    "tests/update_flextool/test_ensure_runtime_files.py",
    # names the schema sources of old release tags as git paths; opens no file
    "tests/update_flextool/test_migration_sweep_sources.py",
    "tests/update_flextool/test_settings_param_sync.py",
})

#: What a test takes from the shared helpers instead of a copy of its own: a pattern, the helper, and the modules that
#: may use the pattern (a folder ends with a slash).
SHARED_TEST_HELPERS: tuple[tuple[re.Pattern[str], str, tuple[str, ...]], ...] = (
    (re.compile(r"b64encode\(\s*json\.dumps\("), "tests.db_utils.b64 / b64_map (a packed value)", (
        "tests/db_utils.py", "tests/fixtures/")),
    (re.compile(r"json_to_db\((?:[^()]|\([^()]*\))*\)\s*\n\s*(?:\w+\.)?migrate_database\(\w+(?:, keep_copy=False)?\)"
                r"|migrate_database\(\s*json_to_db\((?:[^()]|\([^()]*\))*\)(?:, keep_copy=False)?\)"),
     "tests.db_utils.new_db (a fixture at the current version)", ()),
    (re.compile(r"(?i:initialize_database\([^\n]*schema)(?:(?!\n(?:def|class) )[\s\S]){0,5000}?\bimport_data\("),
     "tests.db_utils.new_db (a model on the shipped schema)", (
        "tests/engine/_tiny_model_db.py",)),    # chooses the extensions
    (re.compile(r"next\(\s*(\w+) for \1 in (\w+) if \1 not in (?:set\()?\2\.values\(\)"),
     "tests.db_utils.scenario_chain", ("tests/db_utils.py",)),
    (re.compile(r"export_to_excel\((?:(?!\n *(?:def|class) )[\s\S]){0,2500}?write_sheet_data_to_db\("
                r"(?:(?!\n *(?:def|class) )[\s\S]){0,1500}?(?:from_database|get_items)\("),
     "tests.db_utils.round_trip and stored_values", (
        "tests/test_export_workbook_layout.py",)),  # its own comparison: a workbook gives an unnamed map a name
    (re.compile(r"\n(_\w*RUNS) = RunCache\(\)[\s\S]*?yield\s*\n\s*\1\.clear\(\)"),
     "nothing: tests/conftest.py frees the runs of a module when it ends", ()),
    (re.compile(r'spec_from_file_location\([^)]*"lp_snapshot\.py"'), "tests.engine._lp_rows.lp_snapshot",
     ("tests/engine/_lp_rows.py",)),
    (re.compile(r"\.col_ptr\b"), "tests.engine._lp_rows (row_terms, lp_by_name, assert_same_lp)", (
        "tests/engine/_lp_rows.py",
        # each sums or splits the matrix in its own way
        "tests/engine/test_existing_unit_count.py", "tests/engine/test_reserve_group_demand.py",
        "tests/engine/test_reserve_group_outputs.py", "tests/engine/test_reserve_n_1_total.py",
        "tests/engine/test_startup_input.py", "tests/model/test_piecewise_oracles.py")),
    (re.compile(r'(?:setenv\(|environ\[)\s*"FLEXTOOL_AUTOSCALE_STRICT"(?:,|\]\s*=)\s*"1"'),
     "nothing: tests/conftest.py sets the strict mode for every test", (
        # their other tests run without it
        "tests/engine/autoscale/test_scaling_guard.py", "tests/engine/autoscale/test_scaling_guard_runs.py",
        "tests/engine/realization_roll/test_period_row_registry.py", "tests/engine/test_benders_scaling_guard.py")),
)

MAX_MODULE_LINES = 1500
GROWTH_SLACK = 150

#: Lines of each module over MAX_MODULE_LINES when the ratchet was set (2026-11-24).  Lower an entry when the
#: module shrinks; drop it when it is split under the limit.
LARGE_MODULES: dict[str, int] = {
    # One function (the cascade's per-roll loop, _run_one); a phased refactor is planned separately (item 1048).
    "flextool/engine/solve/_orchestration/_cascade.py": 2972,
    # One function (native_run_model, the ordered per-roll emits); a phased refactor is planned separately (item 1048).
    "flextool/engine/solve/_run_model/_native_run_model.py": 1589,
    # One topic (the self-describing workbook reader: sheet layouts, their parsing and the one-pass sheet read),
    # eleven lines over the limit.
    "flextool/process_inputs/read_self_describing_excel.py": 1511,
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
        "flextool/engine/input/_param_shapes/ (resolve_param_shape -> broadcast_to_period_time -> "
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


def _own_copies(sources: dict[str, str]) -> dict[str, str]:
    """``{module: the shared helper}`` of the modules in *sources* that hold a helper of :data:`SHARED_TEST_HELPERS`
    themselves."""
    return {rel: helper for pattern, helper, allowed in SHARED_TEST_HELPERS for rel, text in sources.items()
            if not rel.startswith(allowed) and pattern.search(text)}


def test_no_test_module_has_its_own_copy_of_a_shared_helper():
    found = _own_copies({rel: text for rel, text in _sources("tests").items()
                         if not rel.startswith(("tests/csv_reload/", "tests/test_invariant_guards.py"))})
    assert not found, f"use the shared helper instead of a copy (docs/dev/testing.md, 'Small databases'): {found}"


@pytest.mark.parametrize("text", [
    "def _pack(v):\n    return [base64.b64encode(json.dumps(v).encode()).decode(), 'float']\n",
    'url = json_to_db(work / "f.json", work / "f.sqlite")\n    migrate_database(url)\n',
    'migrate_database(json_to_db(FIXTURES / "tests.json", path), keep_copy=False)\n',
    'initialize_database(str(SCHEMA), str(path))\n    with open_database_mapping(url) as db:\n        import_data(db, x=1)\n',
    "alt = next(a for a in nxt if a not in set(nxt.values()))\n",
    'export_to_excel(url, book)\n    write_sheet_data_to_db(sheets, back)\n    v = from_database(p["value"], p["type"])\n',
    "\n_RUNS = RunCache()\n\n@pytest.fixture(autouse=True)\ndef _free():\n    yield\n    _RUNS.clear()\n",
    'spec = importlib.util.spec_from_file_location(name, REPO / "tools" / "lp_snapshot.py")\n',
    "for k in range(m.col_ptr[c], m.col_ptr[c + 1]):\n",
    'monkeypatch.setenv("FLEXTOOL_AUTOSCALE_STRICT", "1")\n',
], ids=["pack", "build", "build_in_one", "schema", "chain", "workbook", "free", "lp_snapshot", "matrix", "strict"])
def test_a_copy_of_a_shared_helper_is_found(text):
    assert _own_copies({"tests/model/test_new.py": text})


@pytest.mark.parametrize("text", [
    "data = base64.b64encode(png_bytes)\n",
    "missing = [name for name in wanted if name not in renamed.values()]\n",
    "migrate_database(json_to_db(SEED, path), up_to=84)\n",
    "initialize_database(str(SCHEMA), str(path))\n\n\ndef test_other():\n    import_data(db, x=1)\n",
    "_STEPS = {}\n\n@pytest.fixture(autouse=True)\ndef _free():\n    yield\n    _STEPS.clear()\n",
], ids=["bytes", "values", "old_version", "schema_alone", "own_cache"])
def test_code_that_only_looks_like_a_shared_helper_is_not_refused(text):
    assert not _own_copies({"tests/model/test_new.py": text})


def test_the_modules_that_may_copy_a_shared_helper_still_do():
    sources = _sources("tests")
    stale = [(module, helper) for pattern, helper, allowed in SHARED_TEST_HELPERS for module in allowed
             if not any(rel.startswith(module) and pattern.search(text) for rel, text in sources.items())]
    assert not stale, stale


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


def test_plot_outputs_does_not_import_pandas():
    """Checks the import statements of the package, also those inside functions.  It does not prove that pandas stays
    unloaded: ``flextool.lean_parquet``, which reads the result tables, still imports it at module level."""
    hits = []
    for path in _tracked_python("flextool/plot_outputs"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = ([alias.name for alias in node.names] if isinstance(node, ast.Import)
                     else [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
            if any(name.split(".")[0] == "pandas" for name in names):
                hits.append(f"{path.relative_to(ROOT).as_posix()}:{node.lineno}")
    assert not hits, (
        f"pandas imported in flextool/plot_outputs/ at {hits}.  The package works on polars: read a result with "
        "long_table.read_wide_table, and turn a pandas table into a long one in process_outputs/_plot_frames.py.")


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


#: Parameters, choices, result tables and model rows of data version 89 and before (``db_migration/v90_names.py``).  The
#: choice *period_total* is not among them: the user constraints have one of that name.
_NAMES_BEFORE_V90 = re.compile(
    r"co2_max_(?:period|total)|co2_fee_above_max_(?:period|total)|\bprice_(?:period_)?total\b|co2_capped_total"
    r"|(?:co2|CO2)_price_(?:period|total)_d_g|group_CO2_price_(?:period|total)|\blimit_total\b"
    r"|capacity_(?:max|min)_coeff")
#: Where they may stand: the migration and its tests, the release history, inputs of an older data version (upgraded
#: after they are read) with their importers, and this guard.
_MAY_NAME_THEM = (
    "flextool/update_flextool/db_migration/", "tests/update_flextool/", "tests/test_v70_migration.py",
    "tests/expected/REGEN_LOG.md", "CHANGELOG.md",
    "flextool/schemas/pre_v26/", "flextool/schemas/old_flextool_import_template.json",
    "flextool/process_inputs/import_old_excel_input.json", "flextool/process_inputs/write_old_flextool_to_db/",
    "tests/test_invariant_guards.py")


def _tracked_text_files() -> dict[str, str]:
    """``{path: text}`` of the tracked files that are UTF-8 text."""
    out = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
    if out.returncode != 0:
        pytest.skip("no git checkout")
    texts = {}
    for name in out.stdout.split("\0"):
        path = ROOT / name
        if name and path.is_file():
            try:
                texts[name] = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
    return texts


def test_no_name_that_version_90_replaced_is_left():
    left = {}
    for name, text in _tracked_text_files().items():
        if not name.startswith(_MAY_NAME_THEM) and (found := {*_NAMES_BEFORE_V90.findall(name + "\n" + text)}):
            left[name] = sorted(found)
    assert left == {}, ("these files have names from before data version 90; the new ones are in "
                        f"flextool/update_flextool/db_migration/v90_names.py: {left}")
