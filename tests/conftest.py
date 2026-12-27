"""pytest fixtures for FlexTool scenario tests.

CWD notes (Task 1 findings)
---------------------------
FlexToolRunner writes several files relative to CWD:
  solve_data/          — auto-created by __init__; holds intermediate
                         per-solve CSVs and timings.csv (the unified
                         phase-timing log; replaces the legacy
                         solve_progress.csv files)
  output_raw/          — created by the solve; holds raw solver output files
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
from collections.abc import Callable, Iterator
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

from tests.db_utils import b64, new_db, round_for_comparison  # noqa: E402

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
        "--platform-set",
        action="store_true",
        default=False,
        help=(
            "Keep what Windows and macOS run on a pull request and at night: "
            "every folder but tests/engine and tests/model, and of those two "
            "the tests marked 'platform'."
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
    # The canonical example SQLites of the checkout (templates/examples.sqlite, how to example databases/*.sqlite)
    # are the user's: the suite never materializes or rebuilds them.  A test builds its copy from the JSON source in
    # tmp_path (``examples_db_path``).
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
# --gui-only). They get the 'gui' marker here; other modules set
# `pytestmark = pytest.mark.gui` themselves (the tests/gui/assistant modules do).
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


def pytest_itemcollected(item: pytest.Item) -> None:
    if item.path.stem in _GUI_DISPLAY_MODULES:
        item.add_marker(pytest.mark.gui)


def _keep_only(
    config: pytest.Config, items: list[pytest.Item], wanted: Callable[[pytest.Item], bool]
) -> None:
    dropped = [item for item in items if not wanted(item)]
    if dropped:
        config.hook.pytest_deselected(items=dropped)
    items[:] = [item for item in items if wanted(item)]


def _in_platform_set(item: pytest.Item) -> bool:
    return (not item.nodeid.startswith(("tests/engine/", "tests/model/"))
            or item.get_closest_marker("platform") is not None)


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    """Skip opt-in GUI display tests by default; keep only them with
    --gui-only; keep only the platform set with --platform-set; skip
    ``release_only`` tests unless ``-m`` names the marker; honor --regenerate
    filtering."""
    # The addopts ``-m`` deselects release_only, but a command-line ``-m`` replaces it (CI's ``-m smoke``, the
    # shards' ``-m``), so they are also skipped unless the expression names ``release_only``.
    if not re.search(r"\brelease_only\b", config.getoption("markexpr", "") or ""):
        skip_release = pytest.mark.skip(reason="release_only: run at a minor release with -m release_only")
        for item in items:
            if item.get_closest_marker("release_only") is not None:
                item.add_marker(skip_release)
    if config.getoption("--gui-only", default=False):
        _keep_only(config, items, lambda item: item.get_closest_marker("gui") is not None)
    if config.getoption("--platform-set", default=False):
        _keep_only(config, items, _in_platform_set)
    if not config.getoption("--run-gui", default=False):
        skip_gui = pytest.mark.skip(
            reason="GUI display test — pass --run-gui (ideally under 'xvfb-run -a') to run"
        )
        for item in items:
            if item.get_closest_marker("gui") is not None:
                item.add_marker(skip_gui)

    regenerate = config.getoption("--regenerate", default=None)
    if not regenerate:
        return

    def is_the_scenario(item: pytest.Item) -> bool:
        params = getattr(item, "callspec", None) and item.callspec.params
        return bool(params) and params.get("scenario") == regenerate

    _keep_only(config, items, is_the_scenario)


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


TRADE_INVEST_JSON = FIXTURES_DIR / "lh2_three_region_trade_invest.json"
_TRADE_INVEST = "lh2_three_region_trade_invest"     # its scenario, and the scenario's own alternative


def _trade_invest_retuned() -> dict:
    """Region A's chain enlarged (wind_A 1 500 MW, electrolyser_A 1 000 MW, liquefier_A 800 MW).

    With the fixture's 800 MW of wind, 250 MW electrolyser and 200 MW liquefier region A cannot ship LH2 on to C, as
    every electrolyser hour consumes electricity: only pipe_AB is built and Benders converges in 2 iterations.  Here
    the monolith builds both pipes and ships A→B→C (C's LH2 demand is served without slack), and λ = 0 Benders needs
    several iterations."""
    return {"source": TRADE_INVEST_JSON, "parameter_values": [
        ["unit", "wind_A", "existing", b64(1500.0), _TRADE_INVEST],
        ["connection", "electrolyser_A", "existing", b64(1000.0), _TRADE_INVEST],
        ["unit", "liquefier_A", "existing", b64(800.0), _TRADE_INVEST]]}


def _hosted_investments() -> list:
    """Investments that a Benders master hosts: the storage ``lh2_B`` (the reduced master build must emit
    ``v_invest_n``) and the unit ``liquefier_B`` (local to the master)."""
    return [[entity_class, entity, name, b64(value), _TRADE_INVEST] for entity_class, entity, name, value in (
        ("storage", "lh2_B", "invest_method", "invest_no_limit"),
        ("storage", "lh2_B", "invest_cost_energy", 40.0),
        ("storage", "lh2_B", "lifetime_technical", 20.0),
        ("storage", "lh2_B", "lifetime_method", "reinvest_automatic"),
        ("unit", "liquefier_B", "invest_method", "invest_no_limit"),
        ("unit", "liquefier_B", "invest_cost", 25.0),
        ("unit", "liquefier_B", "lifetime_technical", 20.0),
        ("unit", "liquefier_B", "lifetime_method", "reinvest_automatic"))]


def _master_build() -> dict:
    """:func:`_hosted_investments`, and a second output of ``liquefier_B`` (to ``lh2_A``): the fork makes the unit
    indirect (``method_1way_nvar``), so the build of a unit local to the master covers the right side of ``maxFlow``
    of an output arc."""
    arc = ["unit__outputNode", ["liquefier_B", "lh2_A"]]
    return {"source": TRADE_INVEST_JSON, "entities": [[*arc, None]],
            "entity_alternatives": [[*arc, _TRADE_INVEST, True]], "parameter_values": _hosted_investments()}


def _master_hourly() -> dict:
    """:func:`_hosted_investments` on the plain hourly grid: every row of ``daily_group`` (its members and its
    ``new_stepduration``) is removed.  Region↔master coupling arcs must join nodes of the same resolution (the driver
    refuses a mixed boundary), so the exactness and driver tests run on this one."""
    data = json.loads(TRADE_INVEST_JSON.read_text(encoding="utf-8"))
    data["parameter_values"] += [
        *_hosted_investments(),
        # Small, distinct flow costs on the (potential) coupling connections: the pure-hourly storage coupling has
        # flat optimal-flow faces otherwise, which gives the Benders exactness gate a very long convergence tail.
        # Pricing each boundary flow makes the optimal flows unique; the monolith and Benders share the data.
        *(["connection", name, "other_operational_cost", b64(cost), _TRADE_INVEST] for name, cost in (
            ("electrolyser_A", 0.7), ("electrolyser_B", 0.9), ("electrolyser_C", 0.8), ("pipe_AB", 0.3),
            ("pipe_BC", 0.4)))]

    def of_daily_group(row: list) -> bool:
        names = [row[1]] if isinstance(row[1], str) else row[1]
        return row[0].startswith("group") and "daily_group" in names

    for section in ("entities", "entity_alternatives", "parameter_values"):
        data[section] = [row for row in data[section] if not of_daily_group(row)]
    return {"source": data}


#: The databases that several tests run scenarios on, by the name that a test or ``scenarios.yaml`` (``db_fixture``)
#: gives: a file of ``tests/fixtures``, or a sibling of one as the arguments of ``tests.db_utils.new_db`` (derived
#: here, not committed, so that it follows the migrations of its fixture).
_FIXTURE_DATABASES: dict[str, str | Callable[[], dict]] = {
    "main": "tests.json",
    "stochastic": "stochastics.json",
    "lh2": "lh2_three_region.json",
    # 48 h of the three regions, the pipes are new investments; and three siblings.
    "lh2_trade_invest": "lh2_three_region_trade_invest.json",
    "lh2_trade_invest_retuned": _trade_invest_retuned,
    "lh2_master_build": _master_build,
    "lh2_master_hourly": _master_hourly,
    # 48 h with two representative periods whose weights are not 1 (base, swapped and uniform weights).
    "lh2_rp_invest": "lh2_three_region_rp_invest.json",
    "h2_trade_parity": "h2_trade_parity.json",
    # A fan over several periods; the script tests/fixtures/build_<name>.py of each describes its model.
    "stoch_two_period": "stoch_two_period.json",
    "stoch_two_period_invest": "stoch_two_period_invest.json",
    "stoch_two_period_invest_na": "stoch_two_period_invest_na.json",
    "stoch_two_period_hedge": "stoch_two_period_hedge.json",
    "stoch_two_period_free_ops": "stoch_two_period_free_ops.json",
    "stoch_two_period_nreal0": "stoch_two_period_nreal0.json",
    "stoch_two_period_midhorizon_nreal0": "stoch_two_period_midhorizon_nreal0.json",
    # PGLib IEEE case 14 (DC power flow).
    "case14": "case14_dc_power_flow.json",
}


@pytest.fixture(scope="session")
def fixture_db(tmp_path_factory: pytest.TempPathFactory) -> Callable[[str], str]:
    """``fixture_db(name) -> URL`` of a database of :data:`_FIXTURE_DATABASES`, built when a test of this process first
    asks for it.  Tests only read it (copy it before writing)."""
    urls: dict[str, str] = {}

    def url_of(name: str) -> str:
        if name not in urls:
            if name not in _FIXTURE_DATABASES:
                raise ValueError(f"Unknown db_fixture {name!r}; valid: {sorted(_FIXTURE_DATABASES)}")
            how = _FIXTURE_DATABASES[name]
            stem = Path(how).stem if isinstance(how, str) else name
            made_of = {"source": FIXTURES_DIR / how} if isinstance(how, str) else how()
            urls[name] = new_db(tmp_path_factory.mktemp(f"db_{name}") / f"{stem}.sqlite", **made_of)
        return urls[name]

    return url_of


@pytest.fixture(scope="session")
def test_db_url(fixture_db) -> str:
    return fixture_db("main")


@pytest.fixture(scope="session")
def stochastic_db_url(fixture_db) -> str:
    return fixture_db("stochastic")


@pytest.fixture(scope="session")
def lh2_db_url(fixture_db) -> str:
    return fixture_db("lh2")


@pytest.fixture(scope="session")
def examples_db_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Session-scoped ``examples.sqlite`` built from its canonical JSON (``templates_examples.json``) in tmp.

    One per xdist worker (``tmp_path_factory``'s basetemp is unique per worker), so no two workers open one SQLite
    file (a Windows lock wait that ``pytest-timeout`` cannot interrupt hung a shard for hours), and the checkout's
    ``templates/examples.sqlite`` is never read or written (invariant 3).  Session scope also lets module-scoped
    consumer fixtures depend on it without a ScopeMismatch.
    """
    from flextool._resources import package_data_path
    from flextool.update_flextool.initialize_database import initialize_database

    src = package_data_path("schemas/canonical_databases/templates_examples.json")
    dest = tmp_path_factory.mktemp("examples_db_copy") / "examples.sqlite"
    initialize_database(str(src), str(dest))
    return dest


@pytest.fixture(scope="session")
def examples_db_url(examples_db_path: Path) -> str:
    """SQLite URL for the isolated :func:`examples_db_path` copy."""
    return f"sqlite:///{examples_db_path}"


@pytest.fixture
def scenario_db_url(fixture_db, db_fixture: str) -> str:
    """The database of a ``scenarios.yaml`` entry (its ``db_fixture``, else ``main``)."""
    return fixture_db(db_fixture)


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
def _scenario_run_factory(fixture_db, test_solver_config_dir, tmp_path_factory):
    """Session cache behind ``scenario_run`` and ``scenario_workdir``: one cascade per
    ``(scenario, db_fixture, results)``, kept as a :class:`tests._support.load.ScenarioRun`."""
    from tests._support.load import run_scenario

    cache: dict = {}

    def factory(scenario_name: str, db_fixture: str = "main", *, results: bool = False):
        key = (scenario_name, db_fixture, results)
        if key in cache:
            return cache[key]
        # The work folder keeps its exact ``work_<scenario>`` name (the reload
        # tests in ``tests/csv_reload/`` check that a ``work_<scenario>`` folder
        # holding ``tests.sqlite`` is not discovered).  ``tmp_path_factory.mktemp`` appends a
        # numeric suffix, so nest it in a uniquely-named parent; the parent also
        # holds the empty ``load_<scenario>`` folder ``load_scenario`` loads from.
        parent = tmp_path_factory.mktemp(f"_root_{scenario_name}_{db_fixture}")
        run = run_scenario(
            fixture_db(db_fixture), scenario_name, parent / f"work_{scenario_name}",
            solver_config_dir=test_solver_config_dir, db_fixture=db_fixture, results=results,
        )
        cache[key] = run
        return run

    return factory


@pytest.fixture(scope="session")
def scenario_run(_scenario_run_factory):
    """Factory: ``scenario_run(scenario, db_fixture="main", results=False) -> ScenarioRun``.

    Runs the full cascade once per set of arguments per session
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
    the names of :data:`_FIXTURE_DATABASES`.  ``results=True``: the test reads the
    result files; without it none are written and ``run.work_folder / "output_raw"``
    raises (``tests/_support/result_files.py``).
    """
    return _scenario_run_factory


@pytest.fixture(scope="session")
def scenario_workdir(_scenario_run_factory):
    """Factory: ``scenario_workdir(scenario, db_fixture="main", results=False) -> Path``.

    Returns the ``work_<scenario>`` folder of the cached
    :class:`tests._support.load.ScenarioRun` (see ``scenario_run``; the same
    arguments give the same folder).  The folder holds a CSV snapshot of the
    last sub-solve's :class:`FlexDataProvider` under ``input/`` +
    ``solve_data/`` (for tests that read those files), a ``tests.sqlite`` copy
    of the DB the cascade ran on and, with ``results=True`` only, the result
    files (``output_raw/``).

    The cascade runs with ``csv_dump=False`` and ``keep_solutions=True``
    (``keep_solutions`` keeps every step's provider for ``load_scenario``).

    To get a sub-solve's FlexData, use ``scenario_run`` +
    :func:`tests._support.load.load_scenario` (the production loader call:
    the step's provider + a DB reader).  ``load_flextool(work)`` alone raises,
    and the loader never reads the snapshot CSVs.
    """
    def factory(scenario_name: str, db_fixture: str = "main", *, results: bool = False):
        return _scenario_run_factory(scenario_name, db_fixture, results=results).work_folder

    return factory


@pytest.fixture(scope="module", autouse=True)
def _free_cached_runs() -> Iterator[None]:
    """The runs that a module kept in a ``tests.engine._unit_db.RunCache`` are freed when it ends."""
    yield
    unit_db = sys.modules.get("tests.engine._unit_db")
    if unit_db is not None:
        unit_db.RunCache.free_all()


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
    subtree.  Tests outside ``tests/engine/`` that solve a model (e.g.
    ``test_scenarios_*.py``, ``test_xlsx_workflow.py``) leave the state
    behind too; the reset here covers ALL tests, not just the engine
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


