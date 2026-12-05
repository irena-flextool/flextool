"""pytest fixtures for FlexTool scenario tests.

CWD notes (Task 1 findings)
---------------------------
FlexToolRunner writes several files relative to CWD:
  solve_data/          — auto-created by __init__; holds intermediate
                         per-solve CSVs and timings.csv (the unified
                         phase-timing log; replaces the legacy
                         solve_progress.csv files)
  output_raw/          — created by glpsol Phase 3; holds raw solver output CSVs
  HiGHS.log            — written by HiGHS

Intermediate solver files go to root_dir (not CWD):
  flextool.mps, flextool.sol, glpsol_solution.txt

The workdir fixture uses monkeypatch.chdir() to isolate each test's CWD.
root_dir is set to workdir so intermediate files also stay in the temp dir.

solver_config_dir must contain highs.opt (+ solver binaries).
A session-scoped test_solver_config_dir fixture creates a temp dir with the test
highs.opt and symlinks to the actual solver binaries.
"""
from __future__ import annotations

import os
# Skip the per-cascade solver license probe in tests.  The probe calls
# xpress.problem() (among others), which emits a FICO Community
# LicenseWarning; the production solve uses HiGHS anyway.  Must be set
# before any flextool / polar_high import.
os.environ.setdefault("FLEXTOOL_SKIP_SOLVER_PROBE", "1")
# The suite runs single-threaded: each xdist worker and every FlexTool run a
# test starts as a subprocess (it inherits this environment) uses one thread
# for polars and the solver (HiGHS, and a commercial solver's thread count).
# The workers already fill the cores, so more threads per worker only
# oversubscribe the machine (subprocess timeouts on CI).
# polars reads POLARS_MAX_THREADS only when it is imported, and the first
# import in a worker is the constraints conftest loaded below, so this must
# stay above it.  setdefault: a developer may set other values.  Tests of
# the thread budget set their own environment (monkeypatch / subprocess env).
os.environ.setdefault("FLEXTOOL_THREADS", "1")
os.environ.setdefault("POLARS_MAX_THREADS", "1")
# A missing autoscale registry entry makes a solve fall back to the unscaled LP
# silently; strict mode makes it an error, locally as in the CI Tests workflow.
# Export FLEXTOOL_AUTOSCALE_STRICT=0 to see the lenient behaviour.
os.environ.setdefault("FLEXTOOL_AUTOSCALE_STRICT", "1")

import importlib.util
import json
import re
import shutil
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

# No test touches the real user folders of FlexTool, the real home's config folders or the system keyring: this
# process (each xdist worker too) keeps FlexTool's user files under its own temp folder, HOME, XDG_* and
# APPDATA/LOCALAPPDATA point into a temp folder of the session, and so do they for every process a test starts (it
# inherits the variables); a flextool.user_dirs call that would still give a real folder raises.  Set before any
# flextool import; ``tests/user_dirs_guard.py`` explains, and the session check in ``pytest_sessionfinish`` fails a
# run that changed the real folders anyway.
if str(Path(__file__).parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).parent))
import user_dirs_guard  # noqa: E402

_REAL_USER_DIRS = user_dirs_guard.real_user_dirs()
_TEST_USER_HOME, _TEST_SANDBOX = user_dirs_guard.redirect()
_REDIRECTED_ENV = user_dirs_guard.redirected_environment()
# The first process of the session keeps the keyring log; the xdist workers inherit its path.
_KEYRING_LOG_DIR = user_dirs_guard.keyring_log_dir()
user_dirs_guard.forbid_system_keyring(_KEYRING_LOG_DIR)
user_dirs_guard.forbid_real_user_dirs()
user_dirs_guard.patch_subprocess_env()

TEST_DIR = Path(__file__).parent
FIXTURES_DIR = TEST_DIR / "fixtures"

# ---------------------------------------------------------------------------
# Re-export the engine constraint conftest as a top-level plugin so
# the engine/objective conftest can reuse its fixtures.  pytest 8.x
# forbids ``pytest_plugins`` in non-top-level conftests, so the registration
# lives here.  The constraint conftest itself is loaded by file path because
# ``tests/`` is not a package.  pytest also tries to import the plugin by
# the same name during its plugin-discovery phase; pre-registering in
# ``sys.modules`` short-circuits that lookup.  (The "Module already imported
# so cannot be rewritten" warning is benign — the constraints conftest is
# fixtures, not assertion-heavy test code.)
# ---------------------------------------------------------------------------
_CONSTRAINTS_CONFTEST = (
    TEST_DIR / "engine" / "constraints" / "conftest.py"
)
if _CONSTRAINTS_CONFTEST.exists() and (
    "_engine_constraints_conftest" not in sys.modules
):
    _spec = importlib.util.spec_from_file_location(
        "_engine_constraints_conftest", _CONSTRAINTS_CONFTEST,
    )
    _constraints_module = importlib.util.module_from_spec(_spec)
    sys.modules["_engine_constraints_conftest"] = _constraints_module
    _spec.loader.exec_module(_constraints_module)

# ``coded_log``: the coded warnings of a test (tests/_support/coded_warnings.py).
pytest_plugins = ["_engine_constraints_conftest", "tests._support.coded_warnings", "tests._support.watchdog"]
REPO_ROOT = TEST_DIR.parent

# Make db_utils importable from this directory
if str(TEST_DIR) not in sys.path:
    sys.path.insert(0, str(TEST_DIR))

from db_utils import json_to_db, round_for_comparison  # noqa: E402

__all__ = ["round_for_comparison"]  # re-export for test modules


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--regenerate",
        metavar="SCENARIO",
        default=None,
        help=(
            "Regenerate expected CSVs for the given scenario name instead of comparing. "
            "Example: pytest test/ --regenerate coal"
        ),
    )
    parser.addoption(
        "--run-gui",
        action="store_true",
        default=False,
        help=(
            "Run the opt-in GUI tests that open a real interactive Tk window. "
            "Skipped by default (they steal focus locally and have no display in "
            "CI); pass this — ideally under 'xvfb-run -a' — to exercise them."
        ),
    )
    parser.addoption(
        "--gui-only",
        action="store_true",
        default=False,
        help=(
            "Keep only the GUI display tests (the modules listed in "
            "_GUI_DISPLAY_MODULES and the tests marked 'gui'); everything else "
            "is deselected.  The 'gui-tests' CI job runs tests/gui with "
            "--run-gui --gui-only, so the Tk-free tests/gui modules, which the "
            "sharded job runs, are not run twice."
        ),
    )
    parser.addoption(
        "--shard",
        metavar="K/N",
        default=None,
        help=(
            "Run only shard K of N: a module-atomic, time-balanced slice of the "
            "selected tests (weights in tests/ci_durations.json; see "
            "tests/_ci_shard.py). The N shards partition the unsharded selection."
        ),
    )


_REAL_USER_DIRS_KEY = pytest.StashKey[user_dirs_guard.Snapshot]()


def _runs_the_session(config: pytest.Config) -> bool:
    """This process is the one that runs the session (not an xdist worker)."""
    return not hasattr(config, "workerinput")


def pytest_sessionstart(session: pytest.Session) -> None:
    if _runs_the_session(session.config):
        session.config.stash[_REAL_USER_DIRS_KEY] = user_dirs_guard.snapshot(_REAL_USER_DIRS)


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    """The guard of ``tests/user_dirs_guard.py``: a run that changed FlexTool's real user folders fails."""
    before = session.config.stash.get(_REAL_USER_DIRS_KEY, None)
    if before is None:
        return
    changed = user_dirs_guard.changes(before, user_dirs_guard.snapshot(_REAL_USER_DIRS))
    if changed:
        shown = "\n  ".join(changed[:40]) + ("\n  ..." if len(changed) > 40 else "")
        sys.stderr.write(
            "\nERROR: the tests changed FlexTool's real user folders (every test must keep its user files under "
            f"FLEXTOOL_USER_HOME; a FlexTool window used during the run changes them too):\n  {shown}\n")
        session.exitstatus = pytest.ExitCode.TESTS_FAILED
    touched = user_dirs_guard.keyring_violations()
    if touched:
        shown = "\n  ".join(touched[:40]) + ("\n  ..." if len(touched) > 40 else "")
        sys.stderr.write(
            "\nERROR: the tests reached the system keyring, wrote to the default keyring, or asked flextool.user_dirs "
            "for a real user folder (a test that needs a keyring installs a fake one, tests/assistant/conftest.py "
            f"fake_keyring; user files go under FLEXTOOL_USER_HOME):\n  {shown}\n")
        session.exitstatus = pytest.ExitCode.TESTS_FAILED


def pytest_unconfigure(config: pytest.Config) -> None:
    user_dirs_guard.remove(_TEST_USER_HOME)
    if _TEST_SANDBOX is not None:
        user_dirs_guard.remove(_TEST_SANDBOX)
    if _KEYRING_LOG_DIR is not None:
        user_dirs_guard.remove(_KEYRING_LOG_DIR)


def pytest_configure(config: pytest.Config) -> None:
    # Materialize canonical example/template SQLites (templates/examples.sqlite,
    # how to example databases/*.sqlite, ...) from their JSON sources so tests
    # that reference these paths directly work on a fresh clone.  Idempotent —
    # skips files already present in the working tree at the current FlexTool
    # version, and rebuilds an older one (the engine refuses it).  Tests that need a
    # guaranteed-current SQLite (e.g. after a ``FLEXTOOL_DB_VERSION`` bump
    # invalidates the on-disk copy) should build their own from the JSON
    # source under ``tmp_path`` rather than mutating these user-facing files.
    from flextool.update_flextool.canonical_databases import materialize
    materialize(overwrite=False)

    config.addinivalue_line(
        "markers", "smoke: fast Layer-1 scenarios for the per-commit gate"
    )
    config.addinivalue_line(
        "markers", "solver: tests that invoke a real solver (glpsol/HiGHS)"
    )
    config.addinivalue_line(
        "markers", "slow: tests that take more than ~30 seconds"
    )
    config.addinivalue_line(
        "markers", "decomposition: Tier 8 obj-decomposition parity tests"
    )
    config.addinivalue_line(
        "markers", "perturbation: Tier 6 single-multiplier perturbation tests"
    )
    config.addinivalue_line(
        "markers", "emission: Tier 7 MPS row-count emission tests"
    )
    config.addinivalue_line(
        "markers",
        "gui: opens a real interactive Tk window; opt-in via --run-gui "
        "(deselected by default)",
    )

    shard = config.getoption("--shard", default=None)
    if shard:
        from _ci_shard import ShardPlugin, parse_shard

        try:
            k, n = parse_shard(shard)
        except ValueError as exc:
            raise pytest.UsageError(str(exc)) from None
        config.pluginmanager.register(ShardPlugin(k, n), "flextool_ci_shard")


# GUI test modules that open a real Tk window and therefore need an interactive
# display. Opt-in only (see --run-gui): skipped by default both locally (they
# steal focus / pop up windows) and in the sharded CI job (no display); the
# 'gui-tests' CI job runs them under xvfb with a window manager (--run-gui
# --gui-only). Test modules can also opt in with `pytestmark = pytest.mark.gui`
# (the tests/gui/assistant modules do). Add new display-driving GUI test
# modules here.
_GUI_DISPLAY_MODULES = frozenset({
    "test_calibrate_dialog",
    "test_check_tree",
    "test_main_window_calibrate_entry",
    "test_plot_canvas",
    "test_plot_canvas_perf",
    "test_plot_settings_picker",
    "test_result_viewer_dispatch_tree",
    "test_result_viewer_recolor",
})


def _is_gui_display_test(item: pytest.Item) -> bool:
    stem = getattr(getattr(item, "path", None), "stem", "")
    return stem in _GUI_DISPLAY_MODULES or item.get_closest_marker("gui") is not None


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    """Skip opt-in GUI display tests by default; keep only them with
    --gui-only; skip ``release_only`` tests unless ``-m`` names the marker;
    honor --regenerate filtering."""
    # The addopts ``-m`` deselects release_only, but a command-line ``-m`` replaces it (CI's ``-m smoke``, the
    # shards' ``-m``), so they are also skipped unless the expression names ``release_only``.
    if not re.search(r"\brelease_only\b", config.getoption("markexpr", "") or ""):
        skip_release = pytest.mark.skip(reason="release_only: run at a minor release with -m release_only")
        for item in items:
            if item.get_closest_marker("release_only") is not None:
                item.add_marker(skip_release)
    if config.getoption("--gui-only", default=False):
        kept = [item for item in items if _is_gui_display_test(item)]
        dropped = [item for item in items if not _is_gui_display_test(item)]
        if dropped:
            config.hook.pytest_deselected(items=dropped)
        items[:] = kept
    if not config.getoption("--run-gui", default=False):
        skip_gui = pytest.mark.skip(
            reason="GUI display test — pass --run-gui (ideally under 'xvfb-run -a') to run"
        )
        for item in items:
            if _is_gui_display_test(item):
                item.add_marker(skip_gui)

    regenerate = config.getoption("--regenerate", default=None)
    if not regenerate:
        return
    selected, deselected = [], []
    for item in items:
        params = getattr(item, "callspec", None) and item.callspec.params
        if params and params.get("scenario") == regenerate:
            selected.append(item)
        else:
            deselected.append(item)
    if deselected:
        config.hook.pytest_deselected(items=deselected)
    items[:] = selected


@pytest.fixture(scope="session")
def schema_db_url(tmp_path_factory: pytest.TempPathFactory) -> str:
    """Build a fresh SQLite from ``schemas/spinedb_schema.json`` once per
    session.

    The schema JSON is the source of truth for the parameter / entity-class
    / value-list contract.  Tests that need to enumerate "every parameter
    FlexTool declares" must read it from a DB built off this JSON rather
    than a checked-in template (``templates/input_data_template.sqlite``),
    which lags the schema between regenerations and silently under-covers
    (the v56 ``is_enabled`` add was missing from the on-disk template while
    present in the schema).  Building here also exercises the real
    schema→DB ``import_data`` path.  Session-scoped: the ~50 ms
    ``initialize_database`` call runs once for the whole suite.
    """
    from flextool.update_flextool.initialize_database import initialize_database

    schema_json = (
        TEST_DIR.parent / "flextool" / "schemas" / "spinedb_schema.json"
    )
    db_path = tmp_path_factory.mktemp("schema_db") / "schema.sqlite"
    initialize_database(str(schema_json), str(db_path))
    return f"sqlite:///{db_path}"


@pytest.fixture(scope="session")
def test_db_url(tmp_path_factory: pytest.TempPathFactory) -> str:
    """Import JSON fixture → fresh SQLite DB once per test session.

    The ``migrate_database`` call is defensive — idempotent at the
    current schema and only does work if the committed JSON lags the
    code's ``FLEXTOOL_DB_VERSION``.  Without it, a code-side rename
    (e.g. commit 109bd689) goes silent until someone reruns
    ``test_fixtures migrate-all``.  Mirrors the pattern used by all
    other DB fixtures below.
    """
    from flextool.update_flextool.db_migration import migrate_database

    db_path = tmp_path_factory.mktemp("db") / "tests.sqlite"
    url = json_to_db(FIXTURES_DIR / "tests.json", db_path)
    migrate_database(url)
    return url


@pytest.fixture(scope="session")
def stochastic_db_url(tmp_path_factory: pytest.TempPathFactory) -> str:
    """Stochastic-feature scenarios DB.

    Built from ``tests/fixtures/stochastics.json`` (a JSON dump of the
    user-facing ``how to example databases/stochastics.sqlite``).  The
    committed JSON is kept current with ``FLEXTOOL_DB_VERSION`` via
    ``python -m flextool.update_flextool.test_fixtures migrate-all``
    (see CONTRIBUTING.md), so the ``migrate_database`` call below is
    defensive — it is idempotent at the current schema and only does
    work if someone bumps the schema without re-running migrate-all.
    Kept in place to future-proof the fixture against that window.
    """
    from flextool.update_flextool.db_migration import migrate_database

    db_path = tmp_path_factory.mktemp("db_stoch") / "stochastics.sqlite"
    url = json_to_db(FIXTURES_DIR / "stochastics.json", db_path)
    migrate_database(url)
    return url


@pytest.fixture(scope="session")
def lh2_db_url(tmp_path_factory: pytest.TempPathFactory) -> str:
    """Three-region LH2 fixture DB.

    Built from ``tests/fixtures/lh2_three_region.json``.  Like
    :func:`stochastic_db_url`, the migration is defensive — idempotent
    at the current schema, only doing work if the schema is bumped
    without re-running ``migrate-all``.
    """
    from flextool.update_flextool.db_migration import migrate_database

    db_path = tmp_path_factory.mktemp("db_lh2") / "lh2.sqlite"
    url = json_to_db(FIXTURES_DIR / "lh2_three_region.json", db_path)
    migrate_database(url)
    return url


@pytest.fixture(scope="session")
def lh2_trade_invest_db_url(tmp_path_factory: pytest.TempPathFactory) -> str:
    """Benders Phase-0 greenfield-trade LH2 fixture DB.

    Built from ``tests/fixtures/lh2_three_region_trade_invest.json`` — a
    2-day / 48h sibling of the LH2 fixture whose pipes are greenfield
    investable, exercising the greenfield-trade decomposition bug.
    Defensive migration as in :func:`stochastic_db_url`.
    """
    from flextool.update_flextool.db_migration import migrate_database

    db_path = tmp_path_factory.mktemp("db_lh2ti") / "lh2_trade_invest.sqlite"
    url = json_to_db(
        FIXTURES_DIR / "lh2_three_region_trade_invest.json", db_path
    )
    migrate_database(url)
    return url


@pytest.fixture(scope="session")
def lh2_trade_invest_retuned_db_url(tmp_path_factory: pytest.TempPathFactory) -> str:
    """Re-tuned sibling of the trade-invest LH2 fixture (cycle c15b review F3).

    Derived IN-MEMORY from ``lh2_three_region_trade_invest.json`` (same
    single-source-of-truth rationale as :func:`lh2_master_build_db_url`).
    Since every electrolyser hour consumes electricity (c15b, coarse
    groups sum their hourly flows), region A's base 800 MW wind / 250 MW
    electrolyser / 200 MW liquefier cannot ship LH2 on to C, so the base
    fixture builds pipe_AB only and Benders converges in 2 iterations.
    Here region A's chain is enlarged (wind_A 1 500 MW, electrolyser_A
    1 000 MW, liquefier_A 800 MW), in the scenario's own alternative:
    the monolith builds BOTH pipes, ships A→B→C (C's LH2 demand served,
    no lh2_C slack) and λ = 0 Benders needs several iterations.
    """
    import base64

    from flextool.update_flextool.db_migration import migrate_database

    spec = json.loads(
        (FIXTURES_DIR / "lh2_three_region_trade_invest.json").read_text(encoding="utf-8")
    )
    alt = "lh2_three_region_trade_invest"

    def _val(v: float) -> list:
        return [base64.b64encode(json.dumps(v).encode()).decode(), "float"]

    spec["parameter_values"] += [
        ["unit", "wind_A", "existing", _val(1500.0), alt],
        ["connection", "electrolyser_A", "existing", _val(1000.0), alt],
        ["unit", "liquefier_A", "existing", _val(800.0), alt],
    ]
    root = tmp_path_factory.mktemp("db_lh2tir")
    json_path = root / "lh2_trade_invest_retuned.json"
    json_path.write_text(json.dumps(spec), encoding="utf-8")
    url = json_to_db(json_path, root / "lh2_trade_invest_retuned.sqlite")
    migrate_database(url)
    return url


@pytest.fixture(scope="session")
def lh2_master_build_db_url(tmp_path_factory: pytest.TempPathFactory) -> str:
    """Master-hosted build-through sibling of the trade-invest LH2
    fixture (Benders C7).

    Derived IN-MEMORY from ``lh2_three_region_trade_invest.json`` —
    deriving (rather than committing a JSON sibling) keeps the
    trade-invest fixture the single source of truth and auto-inherits
    its migrations.  Three additions, all in the scenario's own
    ``lh2_three_region_trade_invest`` alternative:

    * node invest on ``lh2_B`` — a master-hosted STORAGE node invest,
      so the reduced master build must emit ``v_invest_n``;
    * unit invest on ``liquefier_B`` — a master-local UNIT invest;
    * a second ``liquefier_B`` output arc (→ ``lh2_A``), which flips its
      fork classification to INDIRECT (``method_1way_nvar``) so the
      master-local-unit build-through test exercises the post-cf08c082
      ``maxFlow`` output-arc RHS (plan F4, the shipping-composition
      case).
    """
    import base64

    from flextool.update_flextool.db_migration import migrate_database

    spec = json.loads(
        (FIXTURES_DIR / "lh2_three_region_trade_invest.json").read_text(encoding="utf-8")
    )
    alt = "lh2_three_region_trade_invest"

    def _val(v: "str | float") -> list:
        return [base64.b64encode(json.dumps(v).encode()).decode(),
                "float" if isinstance(v, float) else "str"]

    spec["entities"].append(
        ["unit__outputNode", ["liquefier_B", "lh2_A"], None])
    spec["entity_alternatives"].append(
        ["unit__outputNode", ["liquefier_B", "lh2_A"], alt, True])
    spec["parameter_values"] += [
        ["storage", "lh2_B", "invest_method", _val("invest_no_limit"), alt],
        ["storage", "lh2_B", "invest_cost_energy", _val(40.0), alt],
        ["unit", "liquefier_B", "invest_method", _val("invest_no_limit"),
         alt],
        ["unit", "liquefier_B", "invest_cost", _val(25.0), alt],
        ["storage", "lh2_B", "lifetime_technical", _val(20.0), alt],
        ["unit", "liquefier_B", "lifetime_technical", _val(20.0), alt],
        # The lifetime_method default before data version 86.
        ["storage", "lh2_B", "lifetime_method", _val("reinvest_automatic"), alt],
        ["unit", "liquefier_B", "lifetime_method", _val("reinvest_automatic"), alt],
    ]
    root = tmp_path_factory.mktemp("db_lh2mb")
    json_path = root / "lh2_master_build.json"
    json_path.write_text(json.dumps(spec), encoding="utf-8")
    db_path = root / "lh2_master_build.sqlite"
    url = json_to_db(json_path, db_path)
    migrate_database(url)
    return url


@pytest.fixture(scope="session")
def lh2_master_hourly_db_url(tmp_path_factory: pytest.TempPathFactory) -> str:
    """Same-resolution (pure hourly) master-hosted driver sibling of the
    trade-invest LH2 fixture (Benders C8).

    Derived IN-MEMORY from ``lh2_three_region_trade_invest.json`` (same
    single-source-of-truth rationale as :func:`lh2_master_build_db_url`).
    Two changes, both in the scenario's own alternative:

    * node invest on ``lh2_B`` and unit invest on ``liquefier_B`` — so a
      Benders master hosting the B carrier chain invests in a hosted
      STORAGE node (``v_invest_n``) and in a master-local UNIT;
    * every ``daily_group`` membership row (nodes, units, connections)
      and its ``new_stepduration`` parameter are REMOVED, putting the
      whole model on the plain hourly grid.  Region↔master coupling
      arcs must join SAME-resolution nodes — the driver hard-errors on
      a mixed-resolution boundary (the C9 handover pattern mirrors the
      hosted node's time-aggregation groups for exactly this reason) —
      so the C8 exactness/driver tests run on this all-hourly sibling.
    """
    import base64

    from flextool.update_flextool.db_migration import migrate_database

    spec = json.loads(
        (FIXTURES_DIR / "lh2_three_region_trade_invest.json").read_text(encoding="utf-8")
    )
    alt = "lh2_three_region_trade_invest"

    def _val(v: "str | float") -> list:
        return [base64.b64encode(json.dumps(v).encode()).decode(),
                "float" if isinstance(v, float) else "str"]

    spec["parameter_values"] += [
        ["storage", "lh2_B", "invest_method", _val("invest_no_limit"), alt],
        ["storage", "lh2_B", "invest_cost_energy", _val(40.0), alt],
        ["unit", "liquefier_B", "invest_method", _val("invest_no_limit"),
         alt],
        ["unit", "liquefier_B", "invest_cost", _val(25.0), alt],
        ["storage", "lh2_B", "lifetime_technical", _val(20.0), alt],
        ["unit", "liquefier_B", "lifetime_technical", _val(20.0), alt],
        # The lifetime_method default before data version 86.
        ["storage", "lh2_B", "lifetime_method", _val("reinvest_automatic"), alt],
        ["unit", "liquefier_B", "lifetime_method", _val("reinvest_automatic"), alt],
        # Small DISTINCT flow costs on the (potential) coupling
        # connections: the pure-hourly storage coupling is otherwise
        # heavily degenerate (flat optimal-flow faces), which gives the
        # Benders exactness gate a very long convergence tail.  Pricing
        # each boundary flow uniquifies the optimal flows without
        # changing the exactness property (monolith and Benders share
        # the data).
        ["connection", "electrolyser_A", "other_operational_cost",
         _val(0.7), alt],
        ["connection", "electrolyser_B", "other_operational_cost",
         _val(0.9), alt],
        ["connection", "electrolyser_C", "other_operational_cost",
         _val(0.8), alt],
        ["connection", "pipe_AB", "other_operational_cost", _val(0.3), alt],
        ["connection", "pipe_BC", "other_operational_cost", _val(0.4), alt],
    ]

    def _mentions_daily(byname) -> bool:
        if isinstance(byname, str):
            return byname == "daily_group"
        return "daily_group" in list(byname)

    spec["entities"] = [
        e for e in spec["entities"]
        if not (e[0].startswith("group") and _mentions_daily(e[1]))
    ]
    spec["entity_alternatives"] = [
        r for r in spec["entity_alternatives"]
        if not (r[0].startswith("group") and _mentions_daily(r[1]))
    ]
    spec["parameter_values"] = [
        r for r in spec["parameter_values"]
        if not (r[0].startswith("group") and _mentions_daily(r[1]))
    ]

    root = tmp_path_factory.mktemp("db_lh2mh")
    json_path = root / "lh2_master_hourly.json"
    json_path.write_text(json.dumps(spec), encoding="utf-8")
    db_path = root / "lh2_master_hourly.sqlite"
    url = json_to_db(json_path, db_path)
    migrate_database(url)
    return url


@pytest.fixture(scope="session")
def lh2_rp_invest_db_url(tmp_path_factory: pytest.TempPathFactory) -> str:
    """Benders Phase-3b representative-period invest LH2 fixture DB.

    Built from ``tests/fixtures/lh2_three_region_rp_invest.json`` — a
    2-day / 48h sibling of the LH2 fixture with two representative
    periods carrying NON-UNIT ``representative_period_weights`` (the
    RP-weight regression vehicle).  Three scenarios share the base
    topology (base / swapped / uniform weights).  Defensive migration as
    in :func:`stochastic_db_url`.
    """
    from flextool.update_flextool.db_migration import migrate_database

    db_path = tmp_path_factory.mktemp("db_lh2rp") / "lh2_rp_invest.sqlite"
    url = json_to_db(
        FIXTURES_DIR / "lh2_three_region_rp_invest.json", db_path
    )
    migrate_database(url)
    return url


@pytest.fixture(scope="session")
def h2_trade_parity_db_url(tmp_path_factory: pytest.TempPathFactory) -> str:
    """``h2_trade_parity`` fixture DB.

    Built from ``tests/fixtures/h2_trade_parity.json``.  Defensive
    migration as in :func:`stochastic_db_url`.
    """
    from flextool.update_flextool.db_migration import migrate_database

    db_path = tmp_path_factory.mktemp("db_h2tp") / "h2_trade_parity.sqlite"
    url = json_to_db(FIXTURES_DIR / "h2_trade_parity.json", db_path)
    migrate_database(url)
    return url


@pytest.fixture(scope="session")
def stochastics_pbt_inflow_db_url(
    tmp_path_factory: pytest.TempPathFactory,
) -> str:
    """``stochastics_pbt_inflow`` fixture DB.

    Built from ``tests/fixtures/stochastics_pbt_inflow.json``.
    Defensive migration as in :func:`stochastic_db_url`.
    """
    from flextool.update_flextool.db_migration import migrate_database

    db_path = (
        tmp_path_factory.mktemp("db_spbti") / "stochastics_pbt_inflow.sqlite"
    )
    url = json_to_db(FIXTURES_DIR / "stochastics_pbt_inflow.json", db_path)
    migrate_database(url)
    return url


@pytest.fixture(scope="session")
def stoch_two_period_db_url(tmp_path_factory: pytest.TempPathFactory) -> str:
    """``stoch_two_period`` fixture DB — multi-period stochastic
    continuation fan-out (design
    ``specs/step05_continuation_fanout_design.md`` §5.1).

    Built from ``tests/fixtures/stoch_two_period.json`` (generated by
    ``tests/fixtures/build_stoch_two_period.py``).  Defensive migration
    as in :func:`stochastic_db_url`.
    """
    from flextool.update_flextool.db_migration import migrate_database

    db_path = tmp_path_factory.mktemp("db_stp") / "stoch_two_period.sqlite"
    url = json_to_db(FIXTURES_DIR / "stoch_two_period.json", db_path)
    migrate_database(url)
    return url


@pytest.fixture(scope="session")
def stoch_two_period_invest_db_url(
    tmp_path_factory: pytest.TempPathFactory,
) -> str:
    """``stoch_two_period_invest`` fixture DB — Slice D per-scenario
    (wait-and-see) stochastic-investment gate (design
    ``specs/sliceD_recourse_invest_design.md`` §15.1).

    Built from ``tests/fixtures/stoch_two_period_invest.json`` (generated
    by ``tests/fixtures/build_stoch_two_period_invest.py``).  Defensive
    migration as in :func:`stochastic_db_url`.
    """
    from flextool.update_flextool.db_migration import migrate_database

    db_path = (tmp_path_factory.mktemp("db_stpi")
               / "stoch_two_period_invest.sqlite")
    url = json_to_db(FIXTURES_DIR / "stoch_two_period_invest.json", db_path)
    migrate_database(url)
    return url


@pytest.fixture(scope="session")
def stoch_two_period_invest_na_db_url(
    tmp_path_factory: pytest.TempPathFactory,
) -> str:
    """``stoch_two_period_invest_na`` fixture DB — Slice D variant B
    (cross-scenario coupling; design §15.6).

    Built from ``tests/fixtures/stoch_two_period_invest_na.json``
    (generated by ``tests/fixtures/build_stoch_two_period_invest_na.py``):
    the proven ``stochastics.json`` storage shape extended with a
    ``recourse_na`` scenario that makes the stochastic-group storage node
    investable under ``recourse``.  Defensive migration as in
    :func:`stochastic_db_url`.
    """
    from flextool.update_flextool.db_migration import migrate_database

    db_path = (tmp_path_factory.mktemp("db_stpina")
               / "stoch_two_period_invest_na.sqlite")
    url = json_to_db(
        FIXTURES_DIR / "stoch_two_period_invest_na.json", db_path)
    migrate_database(url)
    return url


@pytest.fixture(scope="session")
def stoch_two_period_hedge_db_url(
    tmp_path_factory: pytest.TempPathFactory,
) -> str:
    """``stoch_two_period_hedge`` fixture DB — Slice E hedged two-stage
    (mid-horizon reveal) gate (design ``specs/sliceE_invest_na_design.md``
    §8).

    Built from ``tests/fixtures/stoch_two_period_hedge.json`` (generated
    by ``tests/fixtures/build_stoch_two_period_hedge.py``): two scenarios
    (``hedge`` = mid-horizon reveal at p2040 → RP 165 000; ``hedge_ws`` =
    wait-and-see fan-at-p2035 → WS 150 000) on identical scenario data.
    Defensive migration as in :func:`stochastic_db_url`.
    """
    from flextool.update_flextool.db_migration import migrate_database

    db_path = (tmp_path_factory.mktemp("db_stph")
               / "stoch_two_period_hedge.sqlite")
    url = json_to_db(FIXTURES_DIR / "stoch_two_period_hedge.json", db_path)
    migrate_database(url)
    return url


@pytest.fixture(scope="session")
def stoch_two_period_free_ops_db_url(
    tmp_path_factory: pytest.TempPathFactory,
) -> str:
    """``stoch_two_period_free_ops`` fixture DB — Slice G configurable
    non-anticipativity gate (design
    ``specs/sliceG_configurable_nonanticipativity_design.md`` §7).

    Built from ``tests/fixtures/stoch_two_period_free_ops.json`` (generated
    by ``tests/fixtures/build_stoch_two_period_free_ops.py``): one scenario
    ``free_ops``, an investment solve whose operations branch from the
    reveal at t0.  Defensive migration as in :func:`stochastic_db_url`.
    """
    from flextool.update_flextool.db_migration import migrate_database

    db_path = (tmp_path_factory.mktemp("db_stpf")
               / "stoch_two_period_free_ops.sqlite")
    url = json_to_db(FIXTURES_DIR / "stoch_two_period_free_ops.json", db_path)
    migrate_database(url)
    return url


@pytest.fixture(scope="session")
def stoch_two_period_nreal0_db_url(
    tmp_path_factory: pytest.TempPathFactory,
) -> str:
    """``stoch_two_period_nreal0`` fixture DB — n_real=0 forecast-to-forecast
    non-anticipativity witness (R-NA re-grounding).

    Built from ``tests/fixtures/stoch_two_period_nreal0.json`` (generated by
    ``tests/fixtures/build_stoch_two_period_nreal0.py``): the Slice G
    ``free_ops`` topology with all three branches as FORECASTS
    (``realized: no``, nonzero weight ⟹ ``n_real = 0``) in a dispatch
    solve, tied over its committed window (p2035, p2040).  Exercises the
    forecast star re-ground with NO realised/trunk anchor.  Defensive
    migration as in :func:`stochastic_db_url`.
    """
    from flextool.update_flextool.db_migration import migrate_database

    db_path = (tmp_path_factory.mktemp("db_stpn0")
               / "stoch_two_period_nreal0.sqlite")
    url = json_to_db(FIXTURES_DIR / "stoch_two_period_nreal0.json", db_path)
    migrate_database(url)
    return url


@pytest.fixture(scope="session")
def stoch_two_period_midhorizon_nreal0_db_url(
    tmp_path_factory: pytest.TempPathFactory,
) -> str:
    """``stoch_two_period_midhorizon_nreal0`` fixture DB — a mid-horizon
    forecasts-only fan and the pre-reveal data witnesses (item 250).

    Built from ``tests/fixtures/stoch_two_period_midhorizon_nreal0.json``
    (generated by ``build_stoch_two_period_midhorizon_nreal0.py``): a
    mid-horizon reveal (at ``p2040``) with a genuine forecasts-only
    ``{high, low}`` fan (both ``realized: no``, nonzero weight ⟹
    ``n_real = 0``) on the DEFAULT ``invest_solve_branching_method``
    (``operations_only``); ``p2035`` is a lone PRE-REVEAL trunk.  ``midhorizon`` has a plain
    wind profile; ``midhorizon_stoch_profile`` a stochastic one (an error:
    no realized branch provides p2035's data); ``midhorizon_realized`` adds
    the realized branch ``real`` that does.  Defensive migration as in
    :func:`stochastic_db_url`.
    """
    from flextool.update_flextool.db_migration import migrate_database

    db_path = (tmp_path_factory.mktemp("db_stpmn0")
               / "stoch_two_period_midhorizon_nreal0.sqlite")
    url = json_to_db(
        FIXTURES_DIR / "stoch_two_period_midhorizon_nreal0.json", db_path)
    migrate_database(url)
    return url


@pytest.fixture(scope="session")
def branch2_parent_period_db_url(
    tmp_path_factory: pytest.TempPathFactory,
) -> str:
    """``branch2_parent_period`` fixture DB.

    Built from ``tests/fixtures/branch2_parent_period.json``.  Defensive
    migration as in :func:`stochastic_db_url`.
    """
    from flextool.update_flextool.db_migration import migrate_database

    db_path = (
        tmp_path_factory.mktemp("db_b2pp") / "branch2_parent_period.sqlite"
    )
    url = json_to_db(FIXTURES_DIR / "branch2_parent_period.json", db_path)
    migrate_database(url)
    return url


@pytest.fixture(scope="session")
def case14_db_url(tmp_path_factory: pytest.TempPathFactory) -> str:
    """PGLib IEEE case-14 DC OPF fixture DB.

    Built from ``tests/fixtures/case14_dc_power_flow.json``, which is a
    one-shot export of the MATPOWER-derived test DB used by
    ``test_flex_dc_power_flow.py``.  Defensive migration as in
    :func:`stochastic_db_url`.
    """
    from flextool.update_flextool.db_migration import migrate_database

    db_path = tmp_path_factory.mktemp("db_case14") / "case14_dc_power_flow.sqlite"
    url = json_to_db(FIXTURES_DIR / "case14_dc_power_flow.json", db_path)
    migrate_database(url)
    return url


@pytest.fixture(scope="session")
def examples_db_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Session-scoped ISOLATED copy of ``templates/examples.sqlite``.

    Several test files read the checked-in ``templates/examples.sqlite``
    directly.  Under ``-n auto --dist loadfile`` those files run on
    DIFFERENT xdist workers, so multiple worker PROCESSES open the SAME
    sqlite file concurrently.  On Windows, sqlite lock contention on a
    shared file can block indefinitely, and ``pytest-timeout`` (900s,
    ``thread`` method) cannot interrupt a native lock wait — the job then
    hangs until GitHub's 6h cap cancels it (observed:
    ``test_parameter_group_coverage`` hung ~3h48m on windows-3.12).  It
    also violates CLAUDE.md invariant #3 (tests must not read a
    checked-in ``.sqlite``).

    This fixture copies the materialized template to a per-worker temp
    path so no two workers ever touch the same file.  Session scope +
    ``tmp_path_factory`` yields exactly one copy per xdist worker (the
    factory's basetemp is made unique per worker by pytest-xdist), which
    removes all cross-worker contention while copying only once per
    worker; a copy is byte-identical, so every reader's assertions are
    unchanged.  Session scope also lets module-scoped consumer fixtures
    depend on it without a ScopeMismatch.
    """
    src = REPO_ROOT / "templates" / "examples.sqlite"
    if not src.is_file():
        # pytest_configure normally materializes this from JSON; be
        # defensive in case a caller invokes the fixture without that
        # hook, or the file was removed mid-session.
        from flextool.update_flextool.canonical_databases import materialize
        materialize(overwrite=False)
    if not src.is_file():
        pytest.skip(f"templates/examples.sqlite not available at {src}")
    dest = tmp_path_factory.mktemp("examples_db_copy") / "examples.sqlite"
    shutil.copy(src, dest)
    return dest


@pytest.fixture(scope="session")
def examples_db_url(examples_db_path: Path) -> str:
    """SQLite URL for the isolated :func:`examples_db_path` copy."""
    return f"sqlite:///{examples_db_path}"


# Map scenarios.yaml ``db_fixture`` values to fixture names — kept in
# conftest so adding a new fixture requires touching exactly two
# places: the fixture definition above and this map.
_DB_FIXTURE_NAMES: dict[str, str] = {
    "main": "test_db_url",
    "stochastic": "stochastic_db_url",
    "lh2": "lh2_db_url",
    "lh2_trade_invest": "lh2_trade_invest_db_url",
    "lh2_master_build": "lh2_master_build_db_url",
    "lh2_master_hourly": "lh2_master_hourly_db_url",
    "lh2_rp_invest": "lh2_rp_invest_db_url",
    "h2_trade_parity": "h2_trade_parity_db_url",
    "stochastics_pbt_inflow": "stochastics_pbt_inflow_db_url",
    "stoch_two_period": "stoch_two_period_db_url",
    "stoch_two_period_invest": "stoch_two_period_invest_db_url",
    "stoch_two_period_invest_na": "stoch_two_period_invest_na_db_url",
    "stoch_two_period_hedge": "stoch_two_period_hedge_db_url",
    "stoch_two_period_free_ops": "stoch_two_period_free_ops_db_url",
    "stoch_two_period_nreal0": "stoch_two_period_nreal0_db_url",
    "stoch_two_period_midhorizon_nreal0":
        "stoch_two_period_midhorizon_nreal0_db_url",
    "branch2_parent_period": "branch2_parent_period_db_url",
    "case14": "case14_db_url",
}


@pytest.fixture
def scenario_db_url(request: pytest.FixtureRequest, db_fixture: str) -> str:
    """Resolve the per-scenario DB url according to ``db_fixture`` field
    in scenarios.yaml.  Defaults to ``main`` (== ``test_db_url``)."""
    fixture_name = _DB_FIXTURE_NAMES.get(db_fixture)
    if fixture_name is None:
        raise ValueError(
            f"Unknown db_fixture {db_fixture!r}; "
            f"valid: {sorted(_DB_FIXTURE_NAMES)}"
        )
    return request.getfixturevalue(fixture_name)


@pytest.fixture(scope="session")
def test_solver_config_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Temp dir containing the deterministic test highs.opt.

    Using tests/highs.opt instead of the project-root solver_config/highs.opt
    ensures tight-precision, deterministic solves for golden file comparisons.
    """
    solver_config_dir = tmp_path_factory.mktemp("solver_config")
    shutil.copy(TEST_DIR / "highs.opt", solver_config_dir / "highs.opt")
    return solver_config_dir


@pytest.fixture(scope="session")
def _scenario_run_factory(
    test_db_url,
    stochastic_db_url,
    lh2_db_url,
    lh2_trade_invest_db_url,
    lh2_trade_invest_retuned_db_url,
    lh2_master_build_db_url,
    lh2_master_hourly_db_url,
    lh2_rp_invest_db_url,
    h2_trade_parity_db_url,
    stochastics_pbt_inflow_db_url,
    stoch_two_period_db_url,
    stoch_two_period_invest_db_url,
    stoch_two_period_invest_na_db_url,
    stoch_two_period_hedge_db_url,
    stoch_two_period_free_ops_db_url,
    stoch_two_period_nreal0_db_url,
    stoch_two_period_midhorizon_nreal0_db_url,
    branch2_parent_period_db_url,
    case14_db_url,
    test_solver_config_dir,
    tmp_path_factory,
):
    """Session cache behind ``scenario_run`` and ``scenario_workdir``: one cascade per
    ``(scenario, db_fixture)``, kept as a :class:`tests._support.load.ScenarioRun`."""
    from tests._support.load import run_scenario

    url_by_fixture = {
        "main": test_db_url,
        "stochastic": stochastic_db_url,
        "lh2": lh2_db_url,
        "lh2_trade_invest": lh2_trade_invest_db_url,
        "lh2_trade_invest_retuned": lh2_trade_invest_retuned_db_url,
        "lh2_master_build": lh2_master_build_db_url,
        "lh2_master_hourly": lh2_master_hourly_db_url,
        "lh2_rp_invest": lh2_rp_invest_db_url,
        "h2_trade_parity": h2_trade_parity_db_url,
        "stochastics_pbt_inflow": stochastics_pbt_inflow_db_url,
        "stoch_two_period": stoch_two_period_db_url,
        "stoch_two_period_invest": stoch_two_period_invest_db_url,
        "stoch_two_period_invest_na": stoch_two_period_invest_na_db_url,
        "stoch_two_period_hedge": stoch_two_period_hedge_db_url,
        "stoch_two_period_free_ops": stoch_two_period_free_ops_db_url,
        "stoch_two_period_nreal0": stoch_two_period_nreal0_db_url,
        "stoch_two_period_midhorizon_nreal0":
            stoch_two_period_midhorizon_nreal0_db_url,
        "branch2_parent_period": branch2_parent_period_db_url,
        "case14": case14_db_url,
    }

    cache: dict = {}

    def factory(scenario_name: str, db_fixture: str = "main"):
        key = (scenario_name, db_fixture)
        if key in cache:
            return cache[key]
        try:
            url = url_by_fixture[db_fixture]
        except KeyError:
            raise ValueError(
                f"Unknown db_fixture {db_fixture!r}; valid: "
                f"{sorted(url_by_fixture)}"
            ) from None
        # The work folder keeps its exact ``work_<scenario>`` name (the reload
        # tests in ``tests/csv_reload/`` check that a ``work_<scenario>`` folder
        # holding ``tests.sqlite`` is not discovered).  ``tmp_path_factory.mktemp`` appends a
        # numeric suffix, so nest it in a uniquely-named parent; the parent also
        # holds the empty ``load_<scenario>`` folder ``load_scenario`` loads from.
        parent = tmp_path_factory.mktemp(f"_root_{scenario_name}_{db_fixture}")
        run = run_scenario(
            url, scenario_name, parent / f"work_{scenario_name}",
            solver_config_dir=test_solver_config_dir, db_fixture=db_fixture,
        )
        cache[key] = run
        return run

    return factory


@pytest.fixture(scope="session")
def scenario_run(_scenario_run_factory):
    """Factory: ``scenario_run(scenario, db_fixture="main") -> ScenarioRun``.

    Runs the full cascade once per ``(scenario, db_fixture)`` per session
    (shared with ``scenario_workdir``) and returns the
    :class:`tests._support.load.ScenarioRun`: every step's post-solve
    provider, the handoff each step consumed, the objectives and the last
    step's FlexData.  Rebuild a step's FlexData with the production loader
    call through :func:`tests._support.load.load_scenario`::

        def test_foo(scenario_run):
            run = scenario_run("base")
            data = load_scenario(run)

    The run's providers, handoffs and ``last_flex_data`` are shared by every
    test in the session: never mutate them (``clone_provider`` first).

    ``db_fixture`` selects the JSON fixture backing the DB; valid values are
    the keys of :data:`_DB_FIXTURE_NAMES`.
    """
    return _scenario_run_factory


@pytest.fixture(scope="session")
def scenario_workdir(_scenario_run_factory):
    """Factory: ``scenario_workdir(scenario, db_fixture="main") -> Path``.

    Returns the ``work_<scenario>`` folder of the cached
    :class:`tests._support.load.ScenarioRun` (see ``scenario_run``; one
    cascade per ``(scenario, db_fixture)`` per session, so calling it twice
    returns the same ``Path``).  The folder holds the cascade's own outputs
    (``output_raw/`` …), a CSV snapshot of the last sub-solve's
    :class:`FlexDataProvider` under ``input/`` + ``solve_data/`` (for tests
    that read those files) and a ``tests.sqlite`` copy of the DB the cascade
    ran on.

    The cascade runs with ``csv_dump=False`` and ``keep_solutions=True``
    (``keep_solutions`` keeps every step's provider for ``load_scenario``).

    To get a sub-solve's FlexData, use ``scenario_run`` +
    :func:`tests._support.load.load_scenario` (the production loader call:
    the step's provider + a DB reader).  ``load_flextool(work)`` alone raises,
    and the loader never reads the snapshot CSVs.
    """
    def factory(scenario_name: str, db_fixture: str = "main") -> Path:
        return _scenario_run_factory(scenario_name, db_fixture).work_folder

    return factory


@pytest.fixture(autouse=True)
def _user_folders_stay_redirected() -> Iterator[None]:
    """A test leaves ``FLEXTOOL_USER_HOME``, ``HOME``, ``XDG_*`` and ``APPDATA``/``LOCALAPPDATA`` as
    ``tests/user_dirs_guard.py`` set them (``monkeypatch`` undoes its changes before this check): one changed for
    good would send the later tests of this process, and the processes they start, to another folder.  A changed
    variable is put back and the test fails."""
    yield
    changed = {name: os.environ.get(name, "") for name, value in _REDIRECTED_ENV.items()
               if os.environ.get(name, "") != value}
    if changed:
        for name in changed:
            os.environ[name] = _REDIRECTED_ENV[name]
        pytest.fail(f"the test left the redirected user-folder variables changed: {changed}")


@pytest.fixture(autouse=True)
def _normal_build_by_default() -> Iterator[str]:
    """Each test runs in-process as a normal build: ``project_paths.TEST_BUILD_TAG`` empty and the test-build switch
    (``project_paths.ENV_VAR``) unset, on every branch; a test of the test-build mode sets the tag and the switch
    itself.  A command the test runs in-process (``flextool-assistant``'s ``main``) may switch the mode on for its
    own process, which here is the test process: both are put back after the test, so the later tests never see the
    test build's names.  Processes a test starts read the build's own tag from the source."""
    from flextool import project_paths

    build_tag = project_paths.TEST_BUILD_TAG
    project_paths.TEST_BUILD_TAG = ""
    os.environ.pop(project_paths.ENV_VAR, None)
    yield build_tag
    project_paths.TEST_BUILD_TAG = build_tag
    os.environ.pop(project_paths.ENV_VAR, None)


@pytest.fixture
def source_build_tag(_normal_build_by_default: str) -> str:
    """The ``project_paths.TEST_BUILD_TAG`` of the source: the tag of a FlexTool process the test starts (in the
    test process it is empty)."""
    return _normal_build_by_default


@pytest.fixture(autouse=True)
def _reset_global_axis_enums() -> None:
    """Reset the cascade-wide axis_enums ContextVar before every test.

    ``flextool.engine.preprocess.flex_data.load_flextool`` sets the global
    ``axis_enums`` ContextVar on success (the ``finally`` block of
    ``flex_data/_load.py::load_flextool``).  The ContextVar persists into the next test in the
    same pytest worker, pinning Enum dtypes that may differ from the
    next test's fixture vocabulary — surfacing as "enum on left does
    not match enum on right" SchemaError in joins, OR (more subtly)
    as test-order-dependent flakes where a downstream test inherits
    a polluted vocabulary and silently produces wrong-shape output.

    The ``tests/engine/conftest.py`` already has a local
    ``autouse=True`` version of this fixture covering tests in that
    subtree.  SCEN-3 (``test_examples_scenario_solves[test_a_lot]``
    passes alone, fails in full sweep) hypothesised that polluters
    from OUTSIDE ``tests/engine/`` (e.g. ``test_scenarios_*.py``,
    ``test_xlsx_workflow.py``, ``model/test_examples_e2e.py``) leak
    axis_enums state into subsequent tests because the local fixture
    didn't cover them.  Lifting the reset to the top-level conftest
    closes that gap for ALL tests, not just the engine
    subtree.

    Cheap (a single ContextVar assignment) and harmless to run
    between every test.
    """
    from flextool.engine.input._axis_enums import set_global_axis_enums
    set_global_axis_enums(None)
    yield
    set_global_axis_enums(None)


@pytest.fixture
def workdir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Per-test isolated working directory.

    FlexToolRunner writes to CWD (solve_data/, output_raw/, HiGHS.log).
    monkeypatch.chdir ensures each test gets a clean CWD and leaves no
    files in the repo root.
    """
    monkeypatch.chdir(tmp_path)
    return tmp_path


