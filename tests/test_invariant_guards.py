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
* Names that data versions 90 and 91 replaced (``co2_max_period`` is ``co2_max_annual``, ...): every run upgrades its database
  first, so an old name in the engine, a plot setting, a document or a fixture matches nothing.  It lives in the steps
  that wrote it, in the step that renames it and its tests, and in the inputs of an older data version.
* Tests that cannot fail (``tests/CLAUDE.md`` "A test must be able to fail"), in the forms that the source shows: an
  upgrade that starts at the current version, a comparison with the newest version number, a skip where a file of the
  repository is missing, and an absent constraint under a name that no constraint of the model has.
* Reads of the input database in a run outside the loader: ``flextool.input_data.spine.load_input`` reads the scenario once and
  closes the database; the rest of the run takes its input from the ``InputData`` it gives.  Another read is slow, and it is
  one more place to change for another database format.  The AI assistant reads its input databases the same way.
* A test on the suffix of an input source in the FlexTool window, the project package or the AI assistant: what a file is, and
  what can be done with it, is said in ``flextool/source_kinds.py``, so that a new kind of source is one new entry.
* pandas or pyarrow in the program, which works on polars and requires neither (``pyproject.toml``).
* ``from flextool.x import name`` where ``flextool.x`` has no ``name``: many modules import inside functions, so a rename
  that misses one shows only when a run gets there.
"""
from __future__ import annotations

import ast
import fnmatch
import functools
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
    "flextool/engine/solve/_orchestration/_cascade.py": 1842,
    # One function (native_run_model, the ordered per-roll emits); a phased refactor is planned separately (item 1048).
    "flextool/engine/solve/_run_model/_native_run_model.py": 1589,
    # One topic (the reserve requirements and what their providers can hold); three parts of the n-1 rows are functions of their own now
    # because N-1 security of the DC power flow (_n_1_injection) counts the same loss, and the largest failure of each process is there because its bounds need it.
    "flextool/engine/model/_reserve.py": 1595,
    # One topic (the texts of the solve-side warning codes, in the order of their codes); it grows with each code.
    "flextool/run_warnings/_engine_specs.py": 1548,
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
                         if rel != "tests/test_invariant_guards.py"})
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


def _call_name(node: ast.AST) -> str:
    func = node.func if isinstance(node, ast.Call) else None
    return func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else ""


def _assigned(body: ast.AST, *, deep: bool) -> dict[str, ast.expr]:
    """``{name: value}`` of the plain assignments ``name = value`` in *body* (with *deep* at any depth); for a loop
    ``for name in (…)`` all its values."""
    out = {}
    for n in ast.walk(body) if deep else body.body:
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
            out[n.targets[0].id] = n.value
        elif isinstance(n, ast.For) and isinstance(n.target, ast.Name) and isinstance(n.iter, ast.Tuple):
            out[n.target.id] = n.iter
    return out


def _written_out(node: ast.AST, names: dict[str, ast.expr], depth: int = 3) -> str:
    """The source of *node*, with the source of the values of its names (*names*) after it."""
    text = ast.unparse(node)
    if depth:
        used = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
        text += "".join(f" {_written_out(names[u], names, depth - 1)}" for u in sorted(used & names.keys()))
    return text


#: A question to the system about a file.  The open files of the process (``/proc``) are no file of the repository.
_FILE_IS_THERE = re.compile(r"(?<!\w)(?:exists|is_file|is_dir|isfile|isdir)\(")
#: A test module of one upgrade step.
_UPGRADE_TEST = re.compile(r"/test_v\d+_\w+\.py$")


def _starts_at_the_current_version(rel: str, tree: ast.Module) -> list[str]:
    """In the test module of an upgrade step: a database of ``new_db``, or a committed fixture, that is upgraded."""
    if not _UPGRADE_TEST.search(rel):
        return []
    top, out = _assigned(tree, deep=False), []
    for function in (n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)):
        names = top | _assigned(function, deep=True)
        calls = sorted((n for n in ast.walk(function) if isinstance(n, ast.Call)), key=lambda n: (n.lineno, n.col_offset))
        built = [n for n in calls if _call_name(n) == "new_db" or _call_name(n) == "json_to_db" and n.args
                 and re.search(r"\bfixtures\b", _written_out(n.args[0], names))
                 and "tmp_path" not in ast.unparse(n.args[0])]
        if built and any(_call_name(n) == "migrate_database" and n.lineno >= built[0].lineno for n in calls):
            out.append(f"{rel}:{built[0].lineno}: a database at the current version is upgraded, so no step runs; start "
                       "below the step (tests.update_flextool._rerun.at_version) and assert that version first")
    return out


def _skips_for_a_missing_file(rel: str, tree: ast.Module) -> list[str]:
    """A skip that depends on a file, or that names a fixture as its reason."""
    top, out = _assigned(tree, deep=False), []
    nodes = [n for n in ast.walk(tree) if isinstance(n, (ast.If, ast.Call))]
    skips = [n.lineno for n in nodes if _call_name(n) == "skip"]
    for node in nodes:
        if isinstance(node, ast.If) and any(node.body[0].lineno <= line <= node.body[-1].end_lineno for line in skips):
            asked = _written_out(node.test, top)
        elif _call_name(node) == "skipif" and node.args:
            asked = _written_out(node.args[0], top)
        elif _call_name(node) == "skip" and node.args and "fixture" in ast.unparse(node.args[0]).lower():
            asked = "exists("
        else:
            continue
        if _FILE_IS_THERE.search(asked) and "/proc/" not in asked:
            out.append(f"{rel}:{node.lineno}: a missing committed file fails the test, it does not skip it")
    return out


def _names_in(node: ast.expr, names: dict[str, ast.expr]) -> list[str]:
    """The texts that *node* stands for: a literal, a name assigned one, or a tuple of them.  The parts of an f-string
    that are filled in are ``*``."""
    if isinstance(node, ast.Tuple):
        return [text for part in node.elts for text in _names_in(part, names)]
    if isinstance(node, ast.Name) and isinstance(names.get(node.id), (ast.Constant, ast.Tuple)):
        return _names_in(names[node.id], {})
    if isinstance(node, ast.JoinedStr):
        return ["".join(part.value if isinstance(part, ast.Constant) else "*" for part in node.values)]
    return [node.value] if isinstance(node, ast.Constant) and isinstance(node.value, str) else []


def _said_to_be_empty(node: ast.AST) -> ast.expr | None:
    """What ``not x``, ``x == []`` (``{}``, ``set()``, ``0``) or ``x is None`` says that is empty."""
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return node.operand
    if isinstance(node, ast.Compare) and isinstance(node.ops[0], (ast.Eq, ast.Is)) \
            and ast.unparse(node.comparators[0]) in ("[]", "{}", "set()", "0", "None"):
        return node.left
    return None


#: The calls that read the rows of an LP by the name of the constraint, their second argument.
_ROW_READERS = frozenset({"row_terms", "row_bounds", "cstr_over", "assert_cstr_absent", "_rows"})


def _absent_constraints(tree: ast.Module) -> list[tuple[int, str]]:
    """``(line, name)`` of the constraints that an assert says an LP does not have; ``name*`` for a beginning,
    ``*name*`` for a part (not of a row's name, which holds the names of the entities too).  Seen are the names of the
    LP (``cstr_names()``, ``row_names``) and the calls that take the LP and a name (``row_terms(pb, "maxFlow")``,
    ``pb.cstrs_named("maxFlow")``)."""
    top, out = _assigned(tree, deep=False), []
    for function in (n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)):
        tests = [n.test if isinstance(n, ast.Assert) else ast.UnaryOp(ast.Not(), n, lineno=n.lineno) for n in ast.walk(function)
                 if isinstance(n, ast.Assert) or _call_name(n) == "assert_cstr_absent"]
        names = top | _assigned(function, deep=True) if tests else {}

        def of_the_lp(node: ast.AST) -> bool:
            return re.search(r"\bcstr_names\(|\.row_names\b", _written_out(node, names)) is not None

        for test in tests:
            lp, constraints = of_the_lp(test), "cstr_names(" in _written_out(test, names)
            for node in ast.walk(test):
                if isinstance(node, ast.Compare) and isinstance(node.ops[0], ast.NotIn):
                    if of_the_lp(node.comparators[0]):
                        out += [(test.lineno, text) for text in _names_in(node.left, names)]
                    elif constraints:       # one name of them: "x" not in n for n in …
                        out += [(test.lineno, f"*{text}*") for text in _names_in(node.left, names)]
                empty = _said_to_be_empty(node)
                for part in ast.walk(empty) if empty is not None else ():
                    if isinstance(part, ast.Compare) and isinstance(part.ops[0], ast.In) and constraints:
                        out += [(test.lineno, f"*{text}*") for text in _names_in(part.left, names)]
                    if not isinstance(part, ast.Call) or not part.args:
                        continue
                    if _call_name(part) == "startswith" and lp:
                        out += [(test.lineno, f"{text}*") for text in _names_in(part.args[0], names)]
                    elif _call_name(part) in ("cstrs_named", "cstr_row_count"):
                        out += [(test.lineno, text) for text in _names_in(part.args[0], names)]
                    elif len(part.args) > 1 and _call_name(part) in _ROW_READERS \
                            and re.match(r"(pb|lp)\w*$|build\(", ast.unparse(part.args[0])):
                        out += [(test.lineno, text) for text in _names_in(part.args[1], names)]
    return sorted(set(out))


def _names_no_constraint(rel: str, tree: ast.Module, constraints: frozenset[str]) -> list[str]:
    """An absent constraint whose name (without ``[index]``) no equation header of the model has."""
    return [f"{rel}:{line}: no constraint of the model is called {name!r} (the EQ. headers), so it is always absent"
            for line, name in _absent_constraints(tree)
            if not any(fnmatch.fnmatchcase(c, re.sub(r"\[.*", "", name)) for c in constraints)]


@functools.cache
def _constraint_names() -> frozenset[str]:
    from flextool.docs_build.formulation import all_headers

    return frozenset(name for header in all_headers() if header.kind == "EQ" for name in header.names)


_NEWEST_VERSION_COMPARED = re.compile(r"\bFLEXTOOL_DB_VERSION\s*[<>]|[<>]=?\s*(?:\w+\.)*FLEXTOOL_DB_VERSION\b")


def _cannot_fail(rel: str, text: str) -> list[str]:
    """``path:line: why`` of the tests in the module *text* that cannot fail, or not when they should."""
    out = [f"{rel}:{text.count(chr(10), 0, m.start()) + 1}: the newest data version only grows; assert the version of "
           "the database, or what the step does" for m in _NEWEST_VERSION_COMPARED.finditer(text)]
    absent = re.search(r"cstr|\brow_(?:names|terms|bounds)\b", text)
    skips = re.search(r"\bskip(?:if)?\(", text)
    if absent or skips or _UPGRADE_TEST.search(rel):
        tree = ast.parse(text)
        out += _starts_at_the_current_version(rel, tree)
        out += _skips_for_a_missing_file(rel, tree) if skips else []
        out += _names_no_constraint(rel, tree, _constraint_names()) if absent else []
    return out


def test_no_test_is_written_so_that_it_cannot_fail():
    found = [hit for rel, text in _sources("tests").items() if rel != "tests/test_invariant_guards.py"
             for hit in _cannot_fail(rel, text)]
    assert not found, "tests/CLAUDE.md, 'A test must be able to fail':\n" + "\n".join(found)


_UPGRADES = "tests/update_flextool/test_v91_new.py"


@pytest.mark.parametrize(("rel", "text"), [
    (_UPGRADES, 'FIX = Path(__file__).parents[1] / "fixtures"\ndef test_a(tmp_path):\n    url = json_to_db(FIX / "tests.json", '
                'tmp_path / "a.sqlite")\n    with open_database_mapping(url) as db:\n        add(db)\n    migrate_database(url)\n'),
    (_UPGRADES, "def test_a(tmp_path):\n    url = new_db(tmp_path / 'a.sqlite')\n    add(url)\n    migrate_database(url)\n"),
    ("tests/test_new.py", "def test_a():\n    assert int(FLEXTOOL_DB_VERSION) == 90 or FLEXTOOL_DB_VERSION >= 90\n"),
    ("tests/test_new.py", "def test_a():\n    assert 90 <= FLEXTOOL_DB_VERSION\n"),
    ("tests/test_new.py", 'FIX = ROOT / "tests" / "fixtures" / "a.json"\ndef test_a():\n    if not FIX.exists():\n'
                          '        pytest.skip("no data")\n'),
    ("tests/test_new.py", 'pytestmark = pytest.mark.skipif(not (ROOT / "a.json").is_file(), reason="no data")\n'),
    ("tests/test_new.py", 'def test_a(db):\n    if not values(db):\n        pytest.skip("not in the fixture")\n'),
    ("tests/test_new.py", 'def test_a(pb):\n    assert "ramp_load" not in pb.cstr_names()\n'),
    ("tests/test_new.py", 'def test_a(pb):\n    names = set(pb.cstr_names())\n'
                          '    assert not any(n.startswith("ramp_load") for n in names)\n'),
    ("tests/test_new.py", 'def test_a(pb):\n    assert all("ramp_load" not in n for n in pb.cstr_names())\n'),
    ("tests/test_new.py", 'def test_a(pb):\n    assert not row_terms(pb, "maxFlows", "coal,")\n'),
    ("tests/test_new.py", 'OLD = "maxFlows"\ndef test_a(step):\n    assert row_terms(build(step.flex_data), OLD) == {}\n'),
    ("tests/test_new.py", 'def test_a(pb):\n    for fam in ("maxFlow", "maxFlows"):\n        assert not row_terms(pb, fam)\n'),
    ("tests/test_new.py", 'def test_a(pb):\n    assert pb.cstr_row_count("maxFlows") == 0\n'),
    ("tests/test_new.py", 'def test_a(pb):\n    assert_cstr_absent(pb, "maxFlows")\n'),
], ids=["fixture_upgraded", "new_db_upgraded", "newest_version", "newest_version_right", "skip_file", "skipif_file",
        "skip_fixture", "not_in", "startswith", "all_not_in", "row_terms", "row_terms_constant", "row_terms_loop",
        "row_count", "helper"])
def test_a_test_that_cannot_fail_is_found(rel, text):
    assert len(_cannot_fail(rel, text)) == 1


@pytest.mark.parametrize(("rel", "text"), [
    (_UPGRADES, 'def test_a(tmp_path):\n    url = json_to_db(tmp_path / "old.json", tmp_path / "a.sqlite")\n    migrate_database(url)\n'),
    (_UPGRADES, "def test_a(tmp_path):\n    url = at_version(tmp_path, 90)\n    migrate_database(url)\n    new_db(tmp_path / 'b')\n"),
    ("tests/test_new.py", "def test_a(url):\n    assert version_of(url) == FLEXTOOL_DB_VERSION\n"),
    ("tests/test_new.py", 'pytestmark = pytest.mark.skipif(not Path("/proc/self/fd").is_dir(), reason="Linux")\n'),
    ("tests/test_new.py", 'def test_a():\n    if sys.platform == "win32":\n        pytest.skip("no links")\n'),
    ("tests/test_new.py", 'def test_a(pb, kind):\n    assert not row_terms(pb, "maxFlow", "coal,")\n'
                          '    assert "maxFlow[coal,west,p1,t1]" not in pb.canonicalise().row_names\n'
                          '    assert not row_terms(pb, f"online_fix_eq_{kind}")\n'
                          '    assert not any(n.startswith("maxFl") for n in pb.cstr_names())\n'
                          '    assert not [r for r in pb.canonicalise().row_names if "coal" in r]\n'),
    ("tests/test_new.py", 'def test_a(db):\n    assert "ramp_load" not in names_of(db)\n    cstr_names = 0\n'),
], ids=["older_data", "older_version", "stamped", "proc", "system", "real_names", "other_names"])
def test_a_test_that_can_fail_is_not_refused(rel, text):
    assert not _cannot_fail(rel, text)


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
        text = path.read_text(encoding="utf-8")
        for node in ast.walk(ast.parse(text)) if "DatabaseMapping" in text else ():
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


#: The code of a run, of the representative-period tools and of the workbook export that takes its input from ``InputData``, and
#: what the writer of input data shares between formats: it uses neither a database nor a value type of spinedb-api.
_RUN_CODE = ("flextool/engine", "flextool/input_derivation", "flextool/input_data", "flextool/input_writer", "flextool/spinedb_backend",
             "flextool/cli/cmd_run_flextool.py", "flextool/representative_periods/netload_inputs.py",
             "flextool/representative_periods/_built_in_storages.py", "flextool/export_to_tabular")
#: The AI assistant: neither, too.  Its own ``InputDB`` has methods named like those of a ``DatabaseMapping``, so only the
#: imports and the openers count; without them there is no mapping to read.
_ASSISTANT = "flextool/assistant"
_WRITES = "writes input data of an old version, and reads what it needs for that"
_EXTENSIONS = "shows the extensions of a database, also of an older one, which the loader refuses"
_COPIES = "copies a database file whole, without reading it"
_SETTINGS = "reads the output settings database"
_RESULTS = "reads or writes the results database or Output info"
#: The files, and the folders with all their files, that open a database themselves, each with the reason.  Everything else in
#: ``flextool/`` takes an input database from ``load_input``.
_MAY_OPEN_A_DATABASE = {
    "flextool/input_data/spine.py": "the input loader",
    "flextool/input_data/_time_series_maps.py": "the input loader",
    "flextool/input_data/_database_checks.py": "the input loader",
    "flextool/input_data/nodal.py": "the input loader of nodal-db files",
    "flextool/input_writer/spine.py": "the writer of input data",
    "flextool/update_flextool/": "the migration and the other tools that change a database; the probes of the data version, the "
                                 "frozen marker and the extensions; the check of the migration history (W-0490, until 5.0.0)",
    "flextool/gui/db_version_check.py": "the upgrade in the window, with its probe of the version",
    "flextool/cli/cmd_repair_value_list.py": "the repair for W-0490, until 5.0.0",
    "flextool/cli/cmd_extensions.py": _EXTENSIONS,
    "flextool/gui/dialogs/extensions_dialog.py": _EXTENSIONS,
    "flextool/gui/dialogs/source_properties_dialog.py": _EXTENSIONS,
    "flextool/docs_build/parameters.py": "lists the parameters that a database uses, also an older one, which the loader refuses",
    "flextool/process_inputs/workbook_import.py": "checks the version of the database that it imports into, and puts a finished database "
                                                  "into the place of another",
    "flextool/process_inputs/write_to_input_db.py": f"checks the version of the database that it imports into; {_WRITES}",
    "flextool/process_inputs/write_old_flextool_to_db/": f"checks the version of the database that it imports into; {_WRITES}",
    "flextool/cli/cmd_time_runs.py": _COPIES,
    "flextool/project_package/_export.py": _COPIES,
    "flextool/cli/cmd_scenario_results.py": _SETTINGS,
    "flextool/process_outputs/_output_settings.py": _SETTINGS,
    "flextool/cli/cmd_open_results_db.py": _RESULTS,
    "flextool/cli/cmd_write_outputs.py": _RESULTS,
    "flextool/process_outputs/write_spinedb.py": _RESULTS,
    "flextool/scenario_comparison/db_reader.py": _RESULTS,
    "flextool/scenario_key.py": _RESULTS,
}
_OLD_FORMATS = "writes an old data version into a work file, which replaces the target only when all went well"
#: The files, and the folders with all their files, that write to a Spine database, each with the reason.  Everything else in
#: ``flextool/`` gives its changes to ``write_input``, which writes them whole or not at all.
_MAY_WRITE_A_DATABASE = {
    "flextool/input_writer/spine.py": "the writer of input data",
    "flextool/update_flextool/": "the migration and the other tools that change a database's schema, version or extensions",
    "flextool/process_outputs/write_spinedb.py": "the results database",
    "flextool/scenario_key.py": "Output info",
    "flextool/process_inputs/write_to_input_db.py": _OLD_FORMATS,
    "flextool/process_inputs/write_old_flextool_to_db/": _OLD_FORMATS,
}
#: What a write to a Spine database cannot do without: nothing gets there without a commit, and these two commit or write much.
#: What only adds items to an open mapping needs no rule.
_DB_WRITERS = frozenset({"commit_session", "purge_items", "import_data", "purge_url"})
#: Packages for databases, and FlexTool's own modules that read values from one.
_DB_MODULES = ("spinedb_api", "sqlalchemy", "sqlite3", "duckdb", "nodal_db", "flextool.scenario_solves")
#: Functions that open a database or read an open one.
_DB_OPENERS = frozenset({"DatabaseMapping", "database_mapping", "open_database_mapping", "open_read_only", "create_engine",
                         "_connect_ro", "db_data_version", "stored_data_version", "read_data_version_ro", "export_data",
                         "read_database_uri"})
#: Methods of a ``DatabaseMapping``.  (Its ``item`` and ``entities`` are left out: a frame and the input object have them too.)
_DB_READ = re.compile(r"find_[a-z_]+|get_[a-z_]*items?|fetch_all|query|entity|parameter_value")
#: The one load of a run and of an export, the function itself, and the load of each function that a caller without the run's input may call.
_LOADS_THE_INPUT = frozenset({
    "flextool/engine/solve/_orchestration/_entry.py", "flextool/input_data/__init__.py", "flextool/input_derivation/__init__.py",
    "flextool/engine/input/_db_loader.py", "flextool/engine/input/_solve_config.py", "flextool/engine/input/_timeline.py",
    "flextool/engine/input/_spinedb_reader/__init__.py", "flextool/export_to_tabular/db_reader.py",
    "flextool/assistant/inputs/_db.py", "flextool/input_data/_when_free.py"})


def _called(node: ast.Call) -> str:
    return getattr(node.func, "attr", None) or getattr(node.func, "id", "")


def _loads(text: str) -> int:
    return sum(isinstance(node, ast.Call) and _called(node) in ("load_input", "load_when_free") for node in ast.walk(ast.parse(text)))


def _database_uses(text: str, *, modules: tuple[str, ...] = _DB_MODULES, methods: bool = True) -> list[str]:
    """What in the source *text* touches a database: imports of the *modules* (also by name) and of what reads one, each
    mention of an opener (``read_database`` of polars has the name of a function of ours, so only as ``pl.read_database``), and
    with *methods* calls of its read methods."""
    def of_a_database(name: str) -> bool:
        return any(name == module or name.startswith(f"{module}.") for module in modules)

    uses = []
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.Import):
            found = [alias.name for alias in node.names if of_a_database(alias.name)]
        elif isinstance(node, ast.ImportFrom):
            found = [alias.name for alias in node.names
                     if alias.name in _DB_OPENERS or of_a_database(f"{node.module}.{alias.name}")]
        elif isinstance(node, ast.Attribute):
            found = [node.attr] if node.attr in _DB_OPENERS or node.attr == "read_database" else []
        elif isinstance(node, ast.Call):
            called = _called(node)
            if called in ("import_module", "__import__"):
                found = [text.value for text in node.args[:1] if isinstance(text, ast.Constant) and of_a_database(str(text.value))]
            else:
                found = [called] if methods and isinstance(node.func, ast.Attribute) and _DB_READ.fullmatch(called) else []
        else:
            continue
        uses += [f"{node.lineno}: {name}" for name in found]
    return uses


def _in(file: str, *places: str) -> bool:
    return any(file == place or file.startswith(f"{place.rstrip('/')}/") for place in places)


def _refused_uses(file: str, text: str) -> list[str]:
    """What *file* may not do outside the loader: no use of a database at all in the code of a run and in the assistant; no
    opening of one elsewhere, where the value types and errors of spinedb-api are allowed."""
    if _in(file, *_RUN_CODE):
        return _database_uses(text)
    if _in(file, _ASSISTANT):
        return _database_uses(text, methods=False)
    return _database_uses(text, modules=("sqlite3", "duckdb", "nodal_db"), methods=False)


def test_nodal_db_is_imported_only_by_the_loader_of_its_files_and_duckdb_nowhere():
    """``nodal_db`` is an optional package, and a file must not be opened in two ways at a time.  ``duckdb`` is for tests only."""
    def importing(module: str) -> list[str]:
        return [path.relative_to(ROOT).as_posix() for path in _tracked_python("flextool")
                if any(use.split(": ")[1].split(".")[0] == module for use in
                       _database_uses(path.read_text(encoding="utf-8"), modules=(module,), methods=False))]

    assert importing("nodal_db") == ["flextool/input_data/nodal.py"]
    assert importing("duckdb") == []


def test_an_input_database_is_read_only_in_the_loader():
    uses = {file: found for path in _tracked_python("flextool")
            if (found := _refused_uses(file := path.relative_to(ROOT).as_posix(), path.read_text(encoding="utf-8")))}
    outside = {file: found for file, found in uses.items() if not _in(file, *_MAY_OPEN_A_DATABASE)}
    assert not outside, (
        f"A database is opened, or in the code of a run and the assistant a type of spinedb-api used, outside the loader: {outside}.  "
        "Everything that needs an input database takes it from flextool.input_data.load_input, with options for how much is read "
        "(docs/dev/architecture.md); a run has loaded it already, the window keeps its facts in gui/input_facts.py and the "
        "assistant in its InputDB.  Let the loader add what it does not have yet.  Something else than reading input data: "
        "_MAY_OPEN_A_DATABASE, with the reason.")
    idle = sorted(place for place in _MAY_OPEN_A_DATABASE if not any(_in(file, place) for file in uses))
    assert not idle, f"Nothing here opens a database: take them off _MAY_OPEN_A_DATABASE: {idle}"


def _database_writes(text: str) -> list[str]:
    """Each mention of :data:`_DB_WRITERS` in the source *text*: imported, called or handed on."""
    writes = []
    for node in ast.walk(ast.parse(text)):
        names = ([alias.name for alias in node.names] if isinstance(node, ast.ImportFrom)
                 else [node.attr] if isinstance(node, ast.Attribute) else [])
        writes += [f"{node.lineno}: {name}" for name in names if name in _DB_WRITERS]
    return writes


def test_an_input_database_is_written_only_by_the_writer():
    writes = {path.relative_to(ROOT).as_posix(): found for path in _tracked_python("flextool")
              if (found := _database_writes(path.read_text(encoding="utf-8")))}
    outside = {file: found for file, found in writes.items() if not _in(file, *_MAY_WRITE_A_DATABASE)}
    assert not outside, (
        f"A Spine database is written outside the writer of input data: {outside}.  Give the changes to "
        "flextool.input_writer.write_input: it replaces a value as a whole (import_data joins maps and arrays), checks them as a run "
        "does, and writes all or nothing (docs/dev/architecture.md).  Something else than input data: _MAY_WRITE_A_DATABASE, with "
        "the reason.")
    idle = sorted(place for place in _MAY_WRITE_A_DATABASE if not any(_in(file, place) for file in writes))
    assert not idle, f"Nothing here writes a database: take them off _MAY_WRITE_A_DATABASE: {idle}"


@pytest.mark.parametrize(("text", "found"), [
    ("def f(db):\n    db.commit_session('x')\n", ["2: commit_session"]),
    ("def f(db):\n    db.purge_items('entity')\n", ["2: purge_items"]),
    ("def f():\n    from spinedb_api import import_data as put\n", ["2: import_data"]),
    ("import spinedb_api as api\n\n\ndef f(db):\n    return api.import_data(db)\n", ["5: import_data"]),
    ("from flextool.input_writer import write_input\n\n\ndef f(db):\n    # No import_data.\n    db.add_entity(name='a')\n", []),
])
def test_a_write_to_a_database_is_found(text, found):
    assert _database_writes(text) == found


@pytest.mark.parametrize(("file", "text", "refused"), [
    ("flextool/gui/new.py", "from flextool.update_flextool.db_handle import open_database_mapping\n", True),
    ("flextool/input_writer/new.py", "from spinedb_api import Map\n", True),
    ("flextool/gui/new.py", "def f(path):\n    import sqlite3\n", True),
    ("flextool/cli/new.py", "import spinedb_api as api\n\n\ndef f(url):\n    return api.DatabaseMapping(url)\n", True),
    ("flextool/gui/new.py", "from flextool.update_flextool.frozen import _connect_ro\n", True),
    ("flextool/gui/new.py", "import functools\nimport spinedb_api as api\nopener = functools.partial(api.DatabaseMapping)\n", True),
    ("flextool/gui/new.py", "import spinedb_api\nOpen = spinedb_api.DatabaseMapping\n", True),
    ("flextool/gui/new.py", "import spinedb_api\n\n\ndef f(url):\n    return spinedb_api.export_data(url)\n", True),
    ("flextool/gui/new.py", "import polars as pl\n\n\ndef f(q, con):\n    return pl.read_database(q, con)\n", True),
    ("flextool/gui/new.py", "import polars as pl\n\n\ndef f(q, url):\n    return pl.read_database_uri(q, url)\n", True),
    ("flextool/gui/new.py", "from flextool.input_data import load_input\nfrom spinedb_api import Map, SpineDBAPIError\n", False),
    ("flextool/gui/new.py", "from flextool.update_flextool.frozen import read_db_version_ro\n", False),
    ("flextool/engine/new.py", "from spinedb_api import Map\n", True),
    ("flextool/assistant/new.py", "from spinedb_api import Map\n", True),
    ("flextool/assistant/new.py", "def f(db):\n    return db.entity('node', ('west',))\n", False),
    ("flextool/assistant_window.py", "from spinedb_api import Map\n", False),
])
def test_what_is_refused_where(file, text, refused):
    assert bool(_refused_uses(file, text)) == refused


def test_the_input_is_loaded_in_one_place():
    loads = {path.relative_to(ROOT).as_posix(): _loads(path.read_text(encoding="utf-8"))
             for path in _tracked_python(*_RUN_CODE, _ASSISTANT)}
    assert {file: count for file, count in loads.items() if count} == {
            **dict.fromkeys(_LOADS_THE_INPUT, 1), "flextool/input_data/__init__.py": 3}, (     # (load_input, for two formats, and load_when_free)
        "load_input reads the whole database again: a function of a run takes the InputData that the run has.  Only the files of "
        "_LOADS_THE_INPUT call it, once each.")


@pytest.mark.parametrize("text", [
    "import spinedb_api as api\n",
    "def f():\n    from spinedb_api.parameter_value import Map\n",
    "import sqlite3\n",
    "from flextool.update_flextool.db_handle import open_database_mapping\n",
    "def f(db):\n    return db.find_entities(entity_class_name='node')\n",
    "def f(db):\n    return db.get_parameter_value_items()\n",
    "def f(db):\n    db.fetch_all('entity')\n",
    "def f(db_handle, url):\n    return db_handle.open_database_mapping(url)\n",
    "from flextool.scenario_solves import read_scenario_solves\n",
    "from flextool import scenario_solves\n",
    "from flextool.update_flextool.data_version import db_data_version\n",
    "def f(db):\n    return db.get_item('entity', id=1)\n",
    "def f(db):\n    return db.entity(entity_class_name='node', name='west')\n",
    "def f(db):\n    return db.parameter_value(entity_class_name='node')\n",
    "import importlib\napi = importlib.import_module('spinedb_api.filters')\n",
])
def test_a_read_of_the_database_is_found(text):
    assert _database_uses(text)


def test_without_its_methods_only_the_imports_and_openers_of_a_database_count():
    text = "def f(db, handle):\n    db.entity('node', ('west',))\n    from spinedb_api import Map\n    handle.open_read_only('a.sqlite')\n"
    assert _database_uses(text, methods=False) == ["3: Map", "4: open_read_only"]


def test_code_that_reads_the_input_object_is_not_refused():
    assert not _database_uses(
        '"""Uses no spinedb_api."""\nfrom flextool.input_data import load_input\n\n\ndef f(data):\n'
        "    # not db.find_entities()\n    return data.values('node', 'inflow'), data.entities('node')\n")
    assert not _database_uses(
        "from flextool.update_flextool.data_version import newer_version_message\nimport_module('polars')\n"
        "def f(value, frame):\n    return value.entity[0], frame.item(), frame.get_column('entity')\n")


#: pandas and pyarrow, and what of polars needs one of them (its conversions, and the readers and writers that use them).
_NOT_OURS = ("pandas", "pyarrow")
_POLARS_WITH_THEM = frozenset({"to_pandas", "from_pandas", "to_arrow", "from_arrow", "use_pyarrow", "pyarrow_options", "from_dataframe",
                               "write_database", "scan_pyarrow_dataset", "read_delta", "scan_delta", "write_delta",
                               "sink_delta", "read_database", "read_database_uri", "scan_iceberg", "write_iceberg"})
_MAY_USE_THEM = re.compile("|".join(sorted({*_NOT_OURS, *_POLARS_WITH_THEM})))


def _uses_of_pandas(tree: ast.Module) -> list[tuple[int, str]]:
    """(line, what) of each import of pandas or pyarrow, also inside a function or by name, and of each name of
    :data:`_POLARS_WITH_THEM`, also in a ``getattr``.  Comments and other texts may name them; code in a text (``exec``, a
    child process) is not looked at."""
    hits = []
    importers = {"import_module", "__import__"} | {
        alias.asname for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module == "importlib"
        for alias in node.names if alias.name == "import_module" and alias.asname}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            of_polars = (node.module or "").split(".")[0] == "polars"      # (FlexTool has a read_database of its own)
            names = [node.module or "", *(alias.name for alias in node.names if of_polars and alias.name in _POLARS_WITH_THEM)]
        elif isinstance(node, ast.Call):
            called = getattr(node.func, "attr", None) or getattr(node.func, "id", None)
            texts = (node.args[:1] + [keyword.value for keyword in node.keywords if keyword.arg == "name"] if called in importers
                     else node.args[1:2] if called == "getattr" else [])
            names = [text.value for text in texts if isinstance(text, ast.Constant) and isinstance(text.value, str)]
        elif isinstance(node, ast.Attribute):
            names = [node.attr]
        elif isinstance(node, ast.keyword):
            names = [node.arg or ""]
        else:
            continue
        hits += [(node.lineno, name) for name in names if name.split(".")[0] in _NOT_OURS or name in _POLARS_WITH_THEM]
    return hits


_SOURCE_SUFFIX = re.compile(r"\*?\.(sqlite|xlsx|xlsm|xls|ods|duckdb)( \*\.\w+)*")


def _suffix_tests(tree: ast.AST) -> list[int]:
    """The lines that compare with the suffix (or the ``file_type``) of an input source, keep a list of them or look files up by one."""
    lines = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare):
            parts = [node.left, *node.comparators]
            if any(isinstance(part, ast.Attribute) and part.attr == "file_type" for part in parts):
                lines.add(node.lineno)
        elif isinstance(node, (ast.Set, ast.Tuple, ast.List)):
            parts = node.elts
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in ("endswith", "glob", "rglob"):
            parts = node.args
        else:
            continue
        lines |= {part.lineno for part in parts if isinstance(part, ast.Constant) and isinstance(part.value, str)
                  and _SOURCE_SUFFIX.fullmatch(part.value)}
    return sorted(lines)


def test_only_source_kinds_tests_the_suffix_of_an_input_source():
    texts = _sources("flextool/gui") | _sources("flextool/assistant") | _sources("flextool/project_package")
    texts["flextool/project_paths.py"] = (ROOT / "flextool/project_paths.py").read_text(encoding="utf-8")
    hits = [f"{rel}:{line}" for rel, text in texts.items() for line in _suffix_tests(ast.parse(text))]
    assert not hits, (f"The suffix of an input source is tested at {hits}.  Ask what the source can do: `source.kind` or "
                      "`source_kinds.kind_of(path)`, with a new field of SourceKind when none says it.")


@pytest.mark.parametrize("line, found", [
    ('name.endswith(".sqlite")', True), ('name.endswith((".xlsx", ".ods"))', True), ('path.suffix != ".sqlite"', True),
    ('ext in {".ods"}', True), ('source.file_type == "sqlite"', True), ('folder.glob("*.sqlite")', True), ('[("Excel files", "*.xlsx *.ods")]', True),
    ('f"{stem}.sqlite"', False), ('path.with_suffix(".xlsx")', False), ('name.endswith(".opt")', False)])
def test_a_test_on_the_suffix_of_an_input_source_is_found(line, found):
    assert bool(_suffix_tests(ast.parse(line))) is found


def test_the_program_does_not_use_pandas_or_pyarrow():
    """``test_run_without_pandas`` runs the program without them: that finds a table of theirs used without an import."""
    hits = []
    for path in _tracked_python("flextool", "flextool_run_supervisor.py", "flextool_assistant_entry.py", "update_flextool.py"):
        text = path.read_text(encoding="utf-8")
        if _MAY_USE_THEM.search(text):
            hits += [f"{path.relative_to(ROOT).as_posix()}:{line} {name}" for line, name in _uses_of_pandas(ast.parse(text))]
    assert not hits, (
        f"pandas or pyarrow used at {hits}.  FlexTool requires neither: a table is a polars frame or a ResultTable "
        "(flextool/result_table.py, read from a file with lean_parquet.read_lean_parquet), a sheet a list of rows "
        "(process_inputs/cell_workbook.py).")


@pytest.mark.parametrize("line", [
    "import pandas as pd", "def f():\n    from pandas import DataFrame", "import pyarrow.parquet as pq", "pd = importlib.import_module('pandas')",
    "pa = __import__('pyarrow')", "frame.to_pandas()", "pl.from_pandas(x)", "from polars import from_arrow", "a = t.to_arrow()",
    "pl.read_parquet(p, use_pyarrow=True)", "frame.write_database('t', url)", "importlib.import_module(name='pandas.api')",
    "from importlib import import_module as load\nload('pyarrow')", "getattr(frame, 'to_pandas')()", "pl.read_database_uri(q, uri)",
    "pl.read_database(q, connection)", "pl.scan_iceberg(t)", "frame.write_iceberg(t, mode='append')", "frame.sink_delta(t)"])
def test_the_pandas_check_finds(line):
    assert _MAY_USE_THEM.search(line) and _uses_of_pandas(ast.parse(line))


def test_the_pandas_check_leaves_other_names_alone():
    assert not _uses_of_pandas(ast.parse(
        "from flextool.export_to_tabular.db_reader import read_database\nread_database(url)\ngetattr(frame, 'to_dicts')\n"
        "import_module('polars')\nmeta['pandas']"))


_DEFINITIONS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


def _statements(body: list[ast.stmt], *, inside_definitions: bool):
    """The statements of ``body`` and of the blocks in it; those of functions and classes with ``inside_definitions``.
    Expressions are not walked (statement blocks only: the whole package in a few seconds)."""
    for stmt in body:
        yield stmt
        if isinstance(stmt, _DEFINITIONS) and not inside_definitions:
            continue
        for part in ("body", "orelse", "finalbody", "handlers", "cases"):
            block = getattr(stmt, part, None) or []
            if part in ("handlers", "cases"):
                block = [inner for clause in block for inner in clause.body]
            yield from _statements(block, inside_definitions=inside_definitions)


def _bound_names(tree: ast.Module) -> set[str]:
    """The names that a module binds when it is imported (``*`` for a star import), and those a function declares
    ``global``."""
    names = {n for stmt in _statements(tree.body, inside_definitions=True) if isinstance(stmt, ast.Global) for n in stmt.names}
    for stmt in _statements(tree.body, inside_definitions=False):
        if isinstance(stmt, _DEFINITIONS):
            names.add(stmt.name)
        elif isinstance(stmt, (ast.Import, ast.ImportFrom)):
            names |= {alias.asname or alias.name.split(".")[0] for alias in stmt.names}
        else:
            targets = [*getattr(stmt, "targets", []), getattr(stmt, "target", None),
                       *(item.optional_vars for item in getattr(stmt, "items", []))]
            names |= {node.id for t in targets if t is not None for node in ast.walk(t) if isinstance(node, ast.Name)}
    return names


def _missing_imports(files: dict[str, str]) -> list[str]:
    """``path:line: module.name`` of every name that a module of ``files`` (path → text) imports from another of them, at
    the top or inside a function, and that is neither bound there nor a module of it."""
    modules = {path.removesuffix(".py").removesuffix("/__init__").replace("/", "."): path for path in files}
    bound: dict[str, set[str]] = {}
    imports: dict[str, list[ast.ImportFrom]] = {}
    for name, path in modules.items():      # one tree at a time: thousands of live nodes slow the garbage collector
        tree = ast.parse(files[path])
        bound[name] = _bound_names(tree)
        imports[name] = [s for s in _statements(tree.body, inside_definitions=True) if isinstance(s, ast.ImportFrom)]
    missing = []
    for name, path in modules.items():
        package = name if path.endswith("/__init__.py") else name.rpartition(".")[0]
        for node in imports[name]:
            base = package.split(".")[:len(package.split(".")) - node.level + 1] if node.level else []
            source = ".".join([*base, *([node.module] if node.module else [])])
            if source.split(".")[0] != "flextool":
                continue
            if source not in modules:
                missing.append(f"{path}:{node.lineno}: module {source}")
            elif not bound[source] & {"*", "__getattr__"}:
                missing += [f"{path}:{node.lineno}: {source}.{alias.name}" for alias in node.names
                            if alias.name != "*" and alias.name not in bound[source] and f"{source}.{alias.name}" not in modules]
    return missing


def test_every_name_imported_from_a_flextool_module_exists():
    files = {p.relative_to(ROOT).as_posix(): p.read_text(encoding="utf-8") for p in _tracked_python("flextool")}
    missing = _missing_imports(files)
    assert not missing, "Imports of names that the module does not have (renamed or removed?):\n" + "\n".join(missing)


def test_an_import_of_a_renamed_function_inside_a_function_is_found():
    files = {"flextool/__init__.py": "", "flextool/a.py": "def expand_steps(): ...\nif True:\n    LIMIT = 1\n",
             "flextool/b.py": "def f():\n    from flextool.a import _expand\n    from flextool import a\n"
                              "    from .a import LIMIT, expand_steps\n    from flextool.gone import x\n"}
    assert _missing_imports(files) == ["flextool/b.py:2: flextool.a._expand", "flextool/b.py:5: module flextool.gone"]


#: The one module that reads FlexTool's version from the package metadata.
_VERSION_HELPER = "flextool/update_flextool/install_info.py"


def test_flextool_version_is_read_only_through_the_helper():
    hits = []
    for path in _tracked_python("flextool", "tests", "tools"):
        rel = path.relative_to(ROOT).as_posix()
        text = path.read_text(encoding="utf-8")
        if rel == _VERSION_HELPER or "flextool" not in text or not re.search(r"\bversion\s*\(", text):
            continue
        for node in ast.walk(ast.parse(text)):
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
#: Choices of data version 90 and before (``db_migration/v91.py``).
_NAMES_BEFORE_V91 = re.compile(r"dc_power_flow_with_angles|non_synchronous_dc_power_flow")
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


@pytest.mark.parametrize("names, module", [(_NAMES_BEFORE_V90, "v90_names"), (_NAMES_BEFORE_V91, "v91")],
                         ids=["v90_names", "v91"])
def test_no_name_that_an_upgrade_replaced_is_left(names, module):
    left = {}
    for name, text in _tracked_text_files().items():
        if not name.startswith(_MAY_NAME_THEM) and (found := {*names.findall(name + "\n" + text)}):
            left[name] = sorted(found)
    assert left == {}, ("these files have names that an upgrade step replaced; the new ones are in "
                        f"flextool/update_flextool/db_migration/{module}.py: {left}")
