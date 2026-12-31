# Testing

FlexTool has a multi-layer test pyramid: fast unit/integration tests on
the `engine` building blocks, scenario goldens built on demand
from JSON fixtures, and end-to-end scenario runs that compare output
CSVs against committed reference files. This page is a developer
pointer — where the tests live, how the JSON-fixture architecture
works, how the CI verify chain enforces drift detection, and how the
markers gate CI.

For the high-level test-layout inventory see
[`architecture.md`](architecture.md) ("Test layout and fixture
architecture"). For the engine internals being tested see
[`engine.md`](engine.md). For the JSON-fixture rollout
narrative see the `CHANGELOG.md` entry for v3.47.0.

## Layer 1 — engine unit & integration

Lives under `tests/engine/`. Covers the LP build path, derived
parameter expansion, writer port, scaling pipeline (see
[`scaling.md`](scaling.md)), decomposition (see
[`decomposition.md`](decomposition.md)), warm-start handoff, fast load,
stochastic / PBT pieces, and the Surface A audit subdirectories:

- `loaders/` — A-tier loader tests (`test_a01_a02_temporal_node.py`,
  `test_a03_a11_a12_process_topology.py`, …) covering temporal-node,
  topology, online-ramp, storage-handoff, invest, costs/CO2,
  user-cstr/stochastic, groups/reserve/ladder, delay/dc loaders.
- `constraints/` — B-tier constraint tests
  (`test_b01_b02_balance_storage.py` …
  `test_b09_b10_b11_dc_co2_user.py`, plus emission / storage-handoff
  wiring).
- `objective/` — B16–B20 objective-term tests (varcost, invest cost,
  slack & reserve penalties, delay/DR/ladder).

Each subdirectory has its own `conftest.py` and a
`test_fixtures_solve.py` that exercises the shared fixture solve
fixtures.

Tests range from millisecond-class unit tests (block layout, derived
params) to solver-touching parity tests. Synthetic flextool-flavoured
fixtures live in `tests/engine/fixtures/` and are auto-added to
`sys.path` by `tests/engine/conftest.py` so test modules can
`from flex_toy_<feature> import …` directly.

**Meta-provider invariants.**
`tests/engine/test_meta_provider_invariants.py` enforces the
Provider-only cascade contract as executable tests, not convention:

- `test_no_disk_csv_reads_in_cascade` — fails if a cascade module
  re-introduces a `csv.reader` / `open(...).read()` against a CSV path
  without an explicit justification entry in the allowlist.
- `test_no_photocopier_lru_cache` — fails on module-level
  `@lru_cache` over frame-returning helpers (cross-test contamination
  trap).
- `test_no_module_level_frame_globals` — fails on module-level
  `pl.DataFrame` / `pl.LazyFrame` globals.
- `test_provider_or_shims_have_justification` — every disk read still
  in the cascade must be accompanied by a documented reason.
- `test_allowlists_cover_only_existing_files` — the allowlists
  themselves cannot drift past the files they reference.

A cascade module that reads from disk silently is a meta-test failure,
not a code-review catch.

## Layer 2 — scenario fixtures, goldens, and parity

### `tests/fixtures/*.json` is the single authoritative source

Every SQLite DB used by tests is built on demand from a JSON fixture.
The previous ~521 MB of tracked / gitignored SQLite + CSV fixtures has
collapsed to ~5 KB of JSON plus the on-demand cascade. Schema
migration covers the fixture set via
`flextool.update_flextool.test_fixtures.migrate_all`, and the CI
verify chain (see below) fails the build if any fixture drifts from
the current `FLEXTOOL_DB_VERSION`.

Canonical fixtures currently in `tests/fixtures/`:

| Fixture | Role |
|---|---|
| `tests.json` | Main fixture; `tests/scenarios.yaml` and most engine tests build their work-folders from here. Also the source for the generated `templates_examples.json` canonical DB. |
| `stochastics.json` | Stochastic / forecast-branch scenarios. Source for the generated `howto_stochastics.json` canonical DB. |
| `lh2_three_region.json` | LH2 three-region monolithic + Benders parity fixture (see [`decomposition.md`](decomposition.md)). |
| `h2_trade_parity.json` | H2-trade Benders parity fixture. |
| `case14_dc_power_flow.json` | PGLib IEEE case14 MATPOWER export (~8200 lines), used by `test_flex_dc_power_flow.py`. |

The `_augment_*.py`, `build_*.py` and `regen_lh2_three_region.py` scripts
alongside these JSONs are builders / overlays kept for provenance, not
runtime dependencies.  They take the schema sections from
`spinedb_schema.json` (`fixture_schema.schema_sections`), and
`tests/update_flextool/test_fixture_builders.py` checks that each still
reproduces the data of its committed fixture.  Every fixture carries
exactly the schema's sections (`test_fixture_schema_drift.py`).

### `scenario_workdir` — on-demand cascade fixture

`scenario_workdir(scenario_name, db_fixture="main")`, defined in
`tests/conftest.py`, is the session-scoped fixture that
replaced the historical `tests/engine/data/work_*/` snapshot
pattern. It shares one cached run with `scenario_run` (which returns the
`tests._support.load.ScenarioRun` instead of the folder). For a requested
`(scenario, db_fixture)` pair it:

1. Asks `fixture_db(name)` for the database, which is built from its JSON
   when a test of the process first needs it.
2. Runs the full cascade (`tests._support.load.run_scenario`:
   `csv_dump=False`, `keep_solutions=True`) in a `tmp_path_factory`
   work folder.
3. Copies the DB to `tests.sqlite` and snapshots the last step's
   provider into `input/` + `solve_data/`, for tests that read those
   files. Nothing in a run reads them back: to get a sub-solve's
   `FlexData`, use `scenario_run` + `load_scenario` (the production
   loader call: the step's provider + a DB reader).
4. Caches the result per `(scenario, db_fixture)` —
   each scenario pays its ~2 s cascade cost once per test session
   regardless of how many tests consume it.

The names are the keys of `_FIXTURE_DATABASES` in `tests/conftest.py` (`main`,
`stochastic`, `lh2`, `case14`, ...), which gives the JSON of each and what is
changed in it. A test that starts its own runs takes the URL from
`fixture_db("lh2_rp_invest")`; `test_db_url` is `fixture_db("main")`.

```python
def test_foo(scenario_workdir):
    work = scenario_workdir("coal_ladder_annual", db_fixture="main")
    # work is a Path to a populated workdir with input/output CSVs.
```

### `extend_tests_fixture` — agent-friendly append-only edits

`flextool.update_flextool.extend_tests_fixture` is a YAML-delta
workflow for *append-only* additions to `tests/fixtures/*.json` —
new entities, alternatives, scalar parameter values, and scenarios.
It exists because rewriting authoritative JSON by hand is risky:

- Validates every name against `spinedb_schema.json` with did-you-mean
  suggestions.
- Rejects edits to existing entries (append-only enforcement).
- Rejects structured (`Map` / time-series) values, pointing the caller
  at the SpineDB editor for those.
- Eight unit tests under `tests/spinedb_backend/` lock the contract.

Agents add to fixtures without rewriting them; structured / curated
edits remain a human-with-SpineDB-editor job.

### `generate_canonical` — projected canonical DBs

`flextool.update_flextool.generate_canonical` projects authoritative
fixtures into derived canonical JSONs. The recipes in
`flextool/schemas/canonical_databases/_recipes.yaml` declare two
projections today:

- `tests/fixtures/tests.json` → `templates_examples.json`
- `tests/fixtures/stochastics.json` → `howto_stochastics.json`

The remaining `howto_*.json` files plus
`templates_time_settings_only.json` stay individually authoritative —
purpose-specific minimal teaching examples whose curation goals
differ from test-coverage curation. `generate_canonical --verify`
fails when a projected canonical drifts from its source.

`exclude_alternatives` also leaves out the alternatives that are only for
the tests: 21 scenarios of `tests.json` end with data that gives them one
optimum (next section), and the shipped scenarios of the same names do not
have it. So a result of such a scenario differs between the two databases.

### Golden objectives & scenario goldens

`tests/scenarios.yaml` defines a parametrised end-to-end scenario
set that runs in `tests/test_scenarios_<group>.py` (one module per
`group` of the entries; the shared driver is `tests/_scenario_cases.py`):

1. Build the session-scoped SQLite DB from
   `tests/fixtures/<fixture>.json`.
2. Run `FlexToolRunner` for the scenario in an isolated tmp workdir.
3. Compare selected output CSVs against
   `tests/expected/<scenario>/*.csv`.
4. If the scenario YAML entry sets `expected_objective`, assert that
   `summary_solve.csv` lands within `expected_objective_tolerance`
   (default `1e-3`, often tightened to `1e-5` for stable scenarios).
5. `test_obj_decomposition` reads the same run: the cost table sums to the
   total, the objective of a single solve is that total, and the last
   objective of a chain is the entry's `expected_last_objective`, when set.

**A golden scenario has one optimum.** When several solutions cost the same,
another HiGHS version, option or row order picks another one, and the golden
fails without an error in FlexTool. The usual causes: free energy (the hour of
charging costs nothing), a cap over many hours of equal value, a minimum run
time longer than the need. Give the scenario a difference that a modeller would
write (a running cost, a standby loss, an hourly efficiency or price), in an
alternative of its own at the end of the scenario; not a tiny cost, which a
solver ignores below 1e-7 in the units of the LP. If the difference is not for
the users' example, name the alternative in `_recipes.yaml`.

Standalone golden integration tests live alongside (e.g.
`tests/test_lh2_three_region.py` pins the LH2 three-region monolithic
objective against `tests/expected/lh2_three_region/objective.json` at
relative tolerance `1e-4`). The same fixture also backs the native
Benders gap-to-monolithic check — see
[`decomposition.md`](decomposition.md) and
[`slack_convention.md`](slack_convention.md).

## Layer 3 — full integration

The `tests/_scenario_cases.py` driver above covers Layer 3 for the
in-tree scenarios (`tests/scenarios.yaml` parametrises it, goldens
live in `tests/expected/<scenario>/`). The separate `execution_tests/`
directory contains Spine Toolbox workflow execution tests
(`test_execution.py`, `tool.py`) that exercise the same scenarios
through the Toolbox DAG rather than the Python runner directly.

**Three-tier gate cadence** (matches the
[`architecture.md`](architecture.md) wording so contributors converge
on the same loop):

- **Inner loop** — module-specific tests after every edit, typically
  `pytest tests/engine/<area>/`. Run continuously while
  iterating.
- **Broader gate** — `pytest tests/engine/` full sweep, once
  per commit batch (~27 minutes on a recent reference run).
- **Activation truth** — `pytest tests/` (Layer 1 + scenario
  integration suite + `tests/model/` + `tests/gui/` +
  `tests/spinedb_backend/`), run rarely
  (overnight / pre-release).

Inner loop ≠ confidence to merge; activation truth is the only gate
that signals end-to-end health.

## CI verify chain

`.github/workflows/tests.yml::template-check` enforces four drift
checks on every pull request and merge. The same
commands are valid as pre-push sanity locally:

| Step | Command | What it checks |
|---|---|---|
| Master template parity | `python -m flextool.update_flextool.sync_master_json_template --verify` | `schemas/spinedb_schema.json` matches the migration chain (see [`db_schema.md`](db_schema.md)). |
| Test fixtures schema | `python -m flextool.update_flextool.test_fixtures verify` | All `tests/fixtures/*.json` are at the current `FLEXTOOL_DB_VERSION`. |
| Generated canonicals | `python -m flextool.update_flextool.generate_canonical --verify` | Generated canonical JSONs (`templates_examples.json`, `howto_stochastics.json`) match what `generate_canonical` would emit from the current authoritative sources. |
| Canonical schema | `python -m flextool.update_flextool.canonical_databases verify` | The authoritative canonical JSONs themselves are at the current schema. |

A drift in any of the four is a failed workflow, not a code-review
catch. See the [`architecture.md`](architecture.md) "verify hooks"
tail for the same chain in the higher-level inventory and
[`db_schema.md`](db_schema.md) for the migration-chain side of the
contract.

## Markers and gating

Defined in `pyproject.toml` and re-asserted in `tests/conftest.py`:

| Marker          | Meaning                                                       |
|-----------------|---------------------------------------------------------------|
| `smoke`         | Layer-1 + scenarios on the per-commit CI gate (<1 min)        |
| `solver`        | Touches a real solver (HiGHS), 5–60 s each                    |
| `nightly_heavy` | The nightly tier: at night on the latest Linux only (see "What CI runs, and when") |
| `platform`      | The platform list: a test of `tests/engine` or `tests/model` that Windows and macOS run on a pull request too |
| `dev_tools`     | Static guards of the repository and tests of the developer tools: on the latest Linux only |
| `release_only`  | Fringe, expensive tests run locally at each minor release — opt-in |
| `gui`           | Opens a real Tk window — opt-in with `--run-gui` (see "GUI tests" below) |

The `smoke` marker is attached automatically to scenarios in
`scenarios.yaml` that set `smoke: true`.

`release_only` marks tests that are expensive and guard behaviour that shows only under rare circumstances: the
rerun-convergence kill and restamp grids, kills inside one migration step, FlexTool 3.x shipped files other than
v3.22.0, hash-seed determinism probes beyond the `main` cascade, 72-roll twins of rules that a short rolling twin
checks per commit, random models against a model of the test's own (`tests/_random_seeds.py`).  No CI job runs them.  The default `addopts` deselects them, and `tests/conftest.py` skips them
unless the `-m` expression names `release_only` (a command-line `-m` replaces the addopts one).  At each minor
release (x.Y.0) the release procedure runs them locally:
`pytest -m release_only -n 8`.  Mark a test `release_only`
only when a cheaper test of the same behaviour stays in the per-commit run.

`.github/workflows/ci.yml` gates every push and PR:

- **changes** — on a pull request: does it change only `CHANGELOG.md`? Then the
  other jobs are skipped.
- **smoke** — `ruff check .` and `pytest -m smoke` (5-minute timeout).
- **docs-check** — `tests/docs` and a strict mkdocs build.
- **gui-tests** — the Tk tests under xvfb (see "GUI
  tests" below).
- **enum-mode** — nightly and on a manual run, non-gating: the axis-Enum
  mode LP parity and the switch that turns the mode on.

### What CI runs, and when

The suite runs in shards (`.github/workflows/test-shards.yml`), called by one workflow per event. A shard holds whole
modules, balanced by the seconds in `tests/ci_durations.json`, which `tools/ci_durations.py` rebuilds from CI runs
(CONTRIBUTING.md "Running Tests").

| Event | Workflow | System, Python | Shards | Tests |
|---|---|---|---|---|
| Pull request; manual run on a branch | `tests.yml` | Linux 3.14 | 6 | all but the nightly tier |
| | | Windows 3.14, macOS 3.14 | 3, 2 | the platform set |
| Merge to `main` | `tests.yml` | Linux 3.14 | 6 | all but the nightly tier |
| Every night | `tests-nightly.yml` | Linux 3.14 | 6 | all, the nightly tier included |
| | | Linux 3.13 | 4 | all but the nightly tier and `dev_tools` |
| | | Windows 3.14, macOS 3.14 | 3, 2 | the platform set |
| Every Saturday | `tests-weekly.yml` | Windows 3.14, macOS 3.14 | 4, 4 | all but the nightly tier and `dev_tools` |
| 1st and 15th of the month | `tests-old-python.yml` | Linux 3.11, 3.12 | 4, 4 | all but the nightly tier and `dev_tools` |

- *All* leaves out the opt-in groups `release_only`, `commercial_shim` and `axis_enums` (the last has its
  own nightly job, `enum-mode` in `ci.yml`). The `gui` tests run in the `gui-tests` job of `ci.yml`.
- *The platform set* (`--platform-set`) is every folder but `tests/engine` and `tests/model`, and of those two the tests
  marked `platform`; without the nightly tier and `dev_tools`. The scenario goldens are in it. What only a test of the
  two folders covers fails on Windows and macOS in the weekly run, and on the older Python the next morning.
- The scheduled runs test `main`, and skip when it has no new commits since their last successful scheduled run.
  GitHub starts them late, by hours at times.
- A failed nightly or weekly run opens or updates an issue (label `scheduled-tests`, `.github/scripts/ci_issue.py`)
  with the failed jobs and tests; the next clean run closes it. When all that is wrong is that GitHub had no runner for
  some jobs, the issue stays as it is; the run still does not count as successful, so the next night tests again.
- `main` requires one check, `Smoke (per-commit gate)` of `ci.yml`. A path filter or another job name would leave it
  pending, and then a pull request cannot be merged. A pull request that changes only `CHANGELOG.md` skips every check
  and can be merged: the `changes` job of `ci.yml` finds that out, and a job that its own `if:` skips counts as passed.
  When `changes` fails or cannot tell, the checks run.

`tests/test_ci_shape.py` holds this table and checks it against the workflow files. It also collects the suite and fails
for a test that is in no run. Change the table there, here and in the workflow together.

**Marking a test.** By default a test runs on the latest Linux on every pull request and, outside `tests/engine` and
`tests/model`, on Windows and macOS too. To change that, mark a module (`pytestmark = pytest.mark.<marker>`, or a list
with its other markers), a test (`@pytest.mark.<marker>`) or one case
(`pytest.param(..., marks=pytest.mark.<marker>)`):

- `nightly_heavy`, the nightly tier: only when a faster test of the same behaviour stays on the pull request, and only
  when the move saves about 10 s or more. To find that faster test, break the code in a scratch copy and see it fail.
  `STAND_INS` of `tests/test_ci_shape.py` names these tests; the check fails when one of them leaves the pull request.
  A golden scenario takes `tier: nightly` (or `tier: release_only`) in `tests/scenarios.yaml` instead.
- `platform`, the platform list: only when the outcome can depend on the system, as with solver processes, command
  lines, file locks or solver results at a tolerance. Keep the list short: Windows takes about 1.6 times as long as
  Linux. A module that is skipped off Linux gains nothing from it.
- `dev_tools`: a test that reads the repository's source, or that tests a tool only developers run.

The nightly tier holds:

| What | On a pull request instead |
|---|---|
| The database upgrade steps up to version 84: each step alone, run again, stopped half-way | The stored values of the old steps followed to the current version, the schema of the oldest template, the newest step run again and killed; steps 85 and later in full |
| The files of FlexTool 3.0 to 3.5, a very large database, the markers and notices an old step prints or stores, the tool that repairs databases of 2024 (its command line, the real upgrades) | Nothing for the first three; the repair itself |
| FlexTool 2 import: twelve solves against the FlexTool 2 equations | The imported values, and one solve |
| The full-year goldens `fullYear_roll` and two of the three nested ones (the third is `release_only`) | Smaller runs of the storage carry, the nested end levels and the output tables |
| The evaluation tool of the assistant, and its scenario view on 88 of 92 scenarios | The scoring, grading and question set; four scenarios |
| Second variants of slow engine tests (`marks=pytest.mark.nightly_heavy` in the parameter lists) | The first variant |

**A branch that touches these runs the tier by hand**, since otherwise the break shows on `main` the next morning: the
old steps (`flextool/update_flextool/db_migration/v01_v25.py` to `v84_branching.py`, among them `v77.py`), their shared
helpers (`common.py`), and the `spinedb-api` version in `pyproject.toml`, on which every step runs:

```bash
gh workflow run tests-nightly.yml --ref <branch> -f tier_only=true
```

It takes one Linux job; `gh run list --workflow tests-nightly.yml --branch <branch>` shows it. A run on a branch opens
no issue.

### GUI tests

The tests that open a real Tk window are marked `gui`: by `tests/conftest.py`
for the modules listed in its `_GUI_DISPLAY_MODULES`, else in the module
(`pytestmark = pytest.mark.gui`, e.g. every module of `tests/gui/assistant/`).
A test without the marker that opens a window fails (`tests/gui/conftest.py`): no
CI job would run it on a display. They are skipped unless `--run-gui` is given;
`--gui-only` deselects everything else.  Never run them on your own display — they move windows
and the keyboard focus. Run them under xvfb, with openbox as the window
manager as the CI job does (mapping, focus, grabs and the work area then
behave as on a desktop):

```bash
xvfb-run -a sh -c 'openbox & sleep 1; python -m pytest tests/gui --run-gui --gui-only -n 0'
```

The `gui-tests` job of `ci.yml` runs exactly this on Linux (Python 3.14,
`--timeout 300`), with `xdotool` installed: the tests of popup menus send real clicks
and keys, and are skipped without it (on CI they fail). It runs serially: the focus is one per display, so tests
in parallel processes on one display take it from each other. A test that
checks where the focus went asks the window (`focus_lastfor()`), not the
display (`focus_get()`). A dialog is transient to its parent, and a window
manager never maps a transient of a withdrawn window: open dialogs over a
mapped window. The Tk-free modules of `tests/gui/` run in the sharded
Tests workflow. Windows and macOS Tk are checked by hand.

A test of the main window takes it from the fixture `open_window` (`tests/gui/conftest.py`): the real window on a
small project, without its start-up and without any process it would start. `tests/gui/window_kit.py` makes the
project and presses the controls as a user does: mouse events on buttons, rows and headings, entries of the menu
that a right click posted, buttons of the boxes and dialogs that open. Such a test presses the control and reads
what the window shows. A test that calls the handler passes when nothing is connected to the button. A new control gets its
press in `test_main_window_controls.py`, `test_main_window_lists.py`, `test_result_viewer_controls.py` or
`test_project_dialog.py`.

### Test-suite environment variables

Opt-in switches read by the test suite only (registered with audience `test` in `ENV_KNOBS`,
`flextool/run_options.py`). The runtime developer switches the suite also uses, such as
`FLEXTOOL_AUTOSCALE_STRICT` and `FLEXTOOL_SKIP_SOLVER_PROBE`, are in
[Environment variables (developer)](env_vars.md).

| Variable | Default | Set to | What it does |
|---|---|---|---|
| `FLEXTOOL_WRITE_SOLVER_HANDOFF_GOLDEN` | unset | `1` | Rewrite `tests/engine/data/solver_handoff_golden.json` from the current code (`tests/engine/test_solver_handoff_golden.py`; the test then skips). Only when a change to what the solvers are handed is intended. |
| `FLEXTOOL_TEST_RESULT_FILES` | `where_read` | `all` | Every run of a model writes its result files, not only those whose test reads them (see "Result files" below). The scheduled CI runs set it. |
| `FLEXTOOL_RESET_SEEDS` | `8` | number | How many random databases `tests/update_flextool/test_reset_defaults.py::test_random_databases` tries. |
| `FLEXTOOL_TEST_WATCHDOG_DIR` | `<temp>/flextool_test_watchdog` | folder | Where each test process writes its watchdog file (see "Hang watchdog" below). The CI workflows set it under `$RUNNER_TEMP` and upload the folder. |
| `FLEXTOOL_TEST_SOLVER_OPTION_FILES` | unset | folder | The `*.opt` files of this folder are copied into the session's solver option folder when the suite starts, so every run of the tests takes them (default: none, FlexTool's packaged files). For a diagnostic run, e.g. a `highs.opt` that writes the solver's log and model; the CI probe sets it (see "Probing a test on one CI runner" below). |
| `FLEXTOOL_TEST_KEYRING_LOG` | set by the suite | file | Set by the root `conftest.py` in the first process of a session and inherited by the xdist workers: every process appends a call that reached a system keyring backend, or a store or removal on the default keyring, to this file, and the session fails when it is not empty (`tests/user_dirs_guard.py`). Not for use by hand. |
| `FLEXTOOL_TEST_SANDBOX` | set by the suite | folder | Set by the root `conftest.py` in the first process of a session and inherited by the xdist workers and the processes the tests start: `HOME` (`USERPROFILE` on Windows), `XDG_CONFIG_HOME`, `XDG_CACHE_HOME`, `XDG_DATA_HOME`, `XDG_STATE_HOME`, `APPDATA` and `LOCALAPPDATA` point into this temp folder, so a fallback to the platform's user folder stays inside it (`tests/user_dirs_guard.py`). Not for use by hand. |
| `FLEXTOOL_TEST_REAL_HOME`, `FLEXTOOL_TEST_REAL_USER_DIRS` | set by the suite | folders | The real home folder and the real FlexTool user folders, as the first process of the session found them before it redirected `HOME` and `XDG_*`. In every pytest process a `flextool.user_dirs` call that would give a folder under one of these, or under the real home's `.config`, `.cache`, `.local`, `Library` or `AppData`, is recorded in `FLEXTOOL_TEST_KEYRING_LOG` (the session fails) and raises. Not for use by hand. |
| `FLEXTOOL_SHIM_RECORD` | set by the tests | file | Set by `tests/engine/commercial_shim/test_commercial_solver_shims.py` (opt-in, `-m commercial_shim`): each commercial-CLI shim in `tests/engine/commercial_shim/shims/` appends one JSON line per call to this file (arguments, stdin script, the parameters as the solver package reports them after the solve, status, MIP gap); the tests assert on it. Not for use by hand. |

### Hang watchdog

Every test runs under pytest-timeout (`timeout = 900`, `timeout_method = "thread"` in `pyproject.toml`;
`@pytest.mark.timeout(N)` or `--timeout=N` change it), which fails an ordinary hang: at the timeout its Python timer
writes the stacks to the worker's terminal and ends the process.  Under xdist that output is lost (xdist does not
forward a worker's output), and the timer cannot run while a test is stuck in C code that holds the GIL (a highspy
or polars call that never returns).  `tests/_support/watchdog.py` arms with pytest-timeout, with its timeout *T*:

- at `T - lead` (a quarter of *T*, at most 30 s), in an xdist worker, a Python timer writes every Python thread's
  stack to the file; pytest-timeout then ends the test at *T*;
- at `T + 60 s` (ini `flextool_watchdog_grace`) `faulthandler`'s watchdog, a C thread, writes every Python thread's
  stack (after `Timeout (h:mm:ss)!`) and ends the process without the GIL: the case pytest-timeout cannot reach;
- a process that runs no tests (the xdist controller; without xdist a child process) watches the files: when a test
  passes `T - lead` it writes the native stacks of the stuck process with a memory and process snapshot to
  `<worker>-<pid>.native.txt` (macOS `sample` and `vm_stat` / `top`; Linux `gdb`, `free` and `top`; Windows the
  process list only).  A worker on Linux allows any process of its user to trace it (Yama).  Where the tool needs
  more rights, `sudo -n` is tried (the CI runners have it).

Either way xdist replaces a killed worker and reports the test as failed (`node down: Not properly terminated`).
No timeout (`--timeout=0`) arms nothing.

Without xdist, as the window tests run, the watchdog starts no Python thread beside the tests: the garbage collector
runs in whichever thread allocates, and Tk aborts the process when its objects are freed outside their thread.

The files are `<worker>-<pid>.log` (`main-<pid>.log` without xdist) in `FLEXTOOL_TEST_WATCHDOG_DIR`, else
`<temp>/flextool_test_watchdog`.  The `.log` starts with the node id of the test, the armed delay and the deadlines;
a process that ends cleanly deletes its files, so a file left behind names the test of a killed worker, with the
stacks.  In CI, the shards and the `enum-mode` job of `ci.yml` print these files in a "Watchdog dumps" step and
upload them as the artifact `watchdog-<system>-<python>-shard<K>` or `watchdog-enum-mode` (on the run's summary page),
both also when the tests failed or the job was cancelled; a job with no killed worker uploads nothing.

### Probing a test on one CI runner

A manual run of `tests.yml` with the `only` input (space-separated node ids) runs only the `probe` job, on the
`os` (default `macos-15`) and `python` (default `3.14`) inputs: each test `repeat` times (default 5) alone without
xdist workers, then their modules once under `-n logical` as a shard runs them, with the shards' environment and a
300 s per-test timeout (`.github/scripts/probe_tests.py`).  The artifact `probe-<os>-<python>` holds the runner's
facts (system, processor, memory, the CPUs Python sees, `pip freeze`, the highspy and polars builds), and per run
the pytest log, the HiGHS log of every solve (`highs.log`), the model of the last solve that started
(`last_model.mps`: after a hang, the one that hung) and the watchdog files.  The HiGHS options reach the tests
through `FLEXTOOL_TEST_SOLVER_OPTION_FILES`: a folder whose `*.opt` files the session's solver option folder starts
with (`tests/user_dirs_guard.py`).

```bash
gh workflow run tests.yml --ref <branch> \
  -f only="tests/engine/test_x.py::test_y[integer]" -f os=macos-15 -f python=3.14 -f repeat=5
```

## Running the tests

```bash
pytest -m smoke              # the CI smoke gate, fast
pytest -m "not solver"       # everything that doesn't touch a solver
pytest tests/engine/  # broader gate — engine layer
pytest tests/                # activation truth (slow)
```

Regenerate a single scenario's golden CSVs in place:

```bash
pytest tests/test_scenarios_*.py --regenerate coal
```

This runs only the matching `scenario` parametrize-case, writes fresh
CSVs into `tests/expected/coal/`, and lets you commit the diff.

## Determinism guards

`engine` emitters keep cross-solve determinism through explicit
polars sort keys on every set / parameter frame before it enters the
`polar_high.Problem`. The downstream LP row / column IDs are then
assigned in canonical order regardless of Python hash randomisation.

The autouse fixture `_reset_global_axis_enums` in `tests/conftest.py`
clears the axis vocabulary that a run leaves behind, around every test.

## Small databases

A test of a small model builds its own database, solves it and reads it back
with three shared modules.  The data and the hand values stand in the test.
`tests/test_invariant_guards.py` (`SHARED_TEST_HELPERS`) refuses the copies
that a text pattern can tell from other code: packing, building, the scenario's
alternatives, the way through a workbook and the LP matrix in their usual form.
A copy written in another way passes it.

| What | Function |
|---|---|
| A fixture with a few rows on top (one alternative, one scenario) | `tests.engine._unit_db.make_db` |
| A database from a fixture, changed fixture data, or rows on the shipped schema | `tests.db_utils.new_db` |
| Values as the fixtures pack them | `tests.db_utils.b64(value)`, `b64_map({"p2020": 5.0})`, `b64_map(steps, "time")` |
| The alternatives of a scenario | `tests.db_utils.scenario_chain` |
| Run it; share the run of one model within a module | `tests.engine._unit_db.run`, `RunCache` |
| The written results | `tests.engine._unit_db.write_run_outputs` |
| Rows, bounds and costs of the LP by name; two LPs are the same | `tests.engine._lp_rows`: `row_terms`, `row_bounds`, `lp_by_name`, `assert_same_lp` |
| Several cases in one model, their names apart; two entities, or two systems of them, have the same rows and columns | `tests.db_utils.named_apart`; `tests.engine._lp_rows.assert_same_part` |
| Whole models of N-1 security or split units side by side in one solve; a case with each `n_1_solve_method`, of which a pull request has only some | `tests.model._split_units.side_by_side`; `tests.model._n_1_db`: `with_methods`, `ONE_METHOD` |
| The cost of one of several systems in a solved model | `tests.engine._lp_rows.cost_of_part` |
| More units like coal_plant in one model; the full-year solves with fewer periods, in rolls of a day | `tests.engine._unit_db.beside_coal_plant`; `fullyear_first_periods` and `FULLYEAR_DAY_ROLLS` |
| Through a workbook and back; stored values; values to compare | `tests.db_utils`: `round_trip`, `db_of_workbook`, `stored_values`, `plain` |
| An empty database at an old data version | `tests.update_flextool._rerun.at_version` |

The schema and the fixtures are built once per process and copied, which saves
about 0.4 s per database. `new_db` writes the new rows straight into the tables of the
copy, another 0.4 s; what is more than new rows is left to `spinedb_api.import_data`.  None of the three modules loads the engine when it is
imported, so tests of workbooks, upgrades and the window can use them.  The strict
autoscale mode is on for every test (`tests/conftest.py`); a test never sets it.

## Result files

A run writes its results to `output_raw/rolls.arrows`. In the tests it also writes
the files of `--csv-dump`, about 115 per solve (`<table>__<solve>.parquet`,
`roll_store.FILES_IN_EVERY_RUN`), which many tests read; that takes up to a fifth
of its time, and most tests read the solution in memory. So `run`, `RunCache.get`,
`scenario_run` and `scenario_workdir` leave them out. A test that reads them
says so:

```python
steps, folder, scenario = _RUNS.get(tmp_path_factory, alt=..., values=..., base_chain=..., results=True)
folder = scenario_workdir("base", results=True)
```

Without `results=True` the run's folder raises when its `output_raw` is used,
with the name of the switch, so that no test finds an empty folder and passes.
A test that calls `run_chain_from_db` itself, and the goldens, always get their
files. At night CI writes the files of every run
(`FLEXTOOL_TEST_RESULT_FILES=all`), to see that the writers take every model of
the tests; the folder still raises. `tests/_support/result_files.py` does it.

**Results as pandas tables.** Tests may use pandas and pyarrow (the `dev` extra); the program may not.
`tests/_support/result_frames.py` turns a pandas table into the `ResultTable` that a function of the program takes and back
(`table`, `frame`), and reads and writes result files as pandas (`read_lean_parquet`, `write_lean_parquet`).
`tests/test_run_without_pandas.py` runs commands of FlexTool with both libraries blocked
(`python -m tests._support.without_pandas flextool.cli.<command> ...`).

## Adding a new test

- **Engine unit test.** Drop a `test_*.py` file into
  `tests/engine/` (or the matching `loaders/` / `constraints/`
  / `objective/` subdirectory) — pytest auto-discovers.
- **New scenario golden.** Append a scenario entry to
  `tests/scenarios.yaml` (with its `group`), then
  `pytest tests/test_scenarios_*.py --regenerate <name>` and commit the
  resulting `tests/expected/<name>/` directory.
- **New fixture content (append-only).** Use
  `flextool.update_flextool.extend_tests_fixture` with a YAML delta
  rather than editing the JSON by hand.
- **Marker discipline.** Mark fast tests with `smoke` only if they
  belong in the per-commit gate; mark anything that builds and solves
  an LP with `solver`.  Which CI run a test is in: see "What CI runs,
  and when".
- **It must be able to fail.** `tests/test_invariant_guards.py`
  (`_cannot_fail`) refuses four forms that never do: an upgrade test that
  starts at the current data version, a comparison with
  `FLEXTOOL_DB_VERSION` by `>=`, a skip where a file of the repository is
  missing, and an absent constraint whose name no `EQ.` header of the model
  has (a typing error, or an old name).

## Recorded provider replies

The AI assistant's backend tests run on synthetic payloads (`tests/assistant/llm/payloads/`). The real answers of
each AI service are kept as recordings under `tests/assistant/llm/recorded/<preset>/<case>.json`, made by hand with
`tools/record_llm_replies.py` and checked in CI by `tests/assistant/llm/test_recorded_replies.py`.
A recording is made **only** against the synthetic test project that the tool builds itself
(`tests/fixtures/tests.json` with the runs of the assistant tests), never against a user's project.

To record one service:

1. Make its key findable as the chat finds it: the preset's environment variable (`GEMINI_API_KEY`, …) or
   `flextool-assistant --set-key --provider <preset>`. The key is never given on the command line. For a local
   server, start it with the model loaded the way users run it (for Ollama, `OLLAMA_CONTEXT_LENGTH=16384`).
2. Run, from the repository root:
   ```bash
   python tools/record_llm_replies.py --preset gemini --model <a model from flextool-assistant --list-models>
   python tools/record_llm_replies.py --preset ollama --model <a pulled model that supports tools>
   python tools/record_llm_replies.py --preset openai_compatible --base-url http://localhost:8000/v1 --model <name>
   ```
   The tool asks two fixed questions (one about input data, one about a result) through the real session, so the
   service is billed for a few requests. It writes the file only when both questions were answered, the model made
   at least two rounds of tool calls, the scrubbed recording passes the scrub check and it replays to the same
   answers; otherwise it says why and writes nothing (exit 1).
3. Look through the file before committing it. Write the tools that the model called in it, and which calls FlexTool
   answers, into `CALLS` of `tests/assistant/llm/test_recorded_replies.py`, by hand from the arguments and the test
   project. Then run `pytest tests/assistant/llm/test_recorded_replies.py`.

A replay gives the recorded answers whatever FlexTool sends. So the test also checks what FlexTool did: the tools it
offered in each request, the calls it answered and refused, that a result reaches the next request, and that an
answered question has text.

What the scrub does before writing: no request header is recorded; message, call, response and request ids
(`chatcmpl-…`, `msg_…`, `toolu_…`, `gen-…`, `call_…`, `req_…`) become placeholders of the same format, the same
everywhere in the file; organisation and project ids, run ids, e-mail addresses and the key are replaced; the
FlexTool redaction removes the project folder, the home folder, user and host names and other absolute paths; the
address of a custom endpoint becomes `https://endpoint.example.test/v1`. Any other address than the preset's own
or one on this computer keeps its scheme, port and route kind with a placeholder host (`192.0.2.1` or
`[2001:db8::1]` on the local network, `endpoint.example.test` elsewhere) and the preset's path; a `remote_host`
outside the known services becomes `forwarded.example.test`. In every text, the top-level fields included, an IP
address outside loopback and the documentation ranges becomes a numbered documentation address (`192.0.2.N`,
`2001:db8::N`, never the endpoint's), and a host name of the local network (`*.lan`, `*.local`, `*.home`,
`*.internal`, `*.intranet`, `*.corp`, `*.localdomain`, `*.home.arpa`, or a one-label host after `://`) becomes
`host-N.example.test`; a one-label endpoint host is replaced only as a host (`://gpu`, `gpu:11434`), never inside a
word. Public host names in texts stay. Of the model server's own answers only the fields the probe reads are
recorded (Ollama `/api/show`: capabilities, `remote_host`, parameter size, architecture and context length;
`/api/ps`: the recorded model's name, context, size and graphics memory, no digest; LM Studio: the recorded model's
context, load state and capabilities), and a model list keeps only the recorded model. Signatures and thinking text stay, because the replay needs them. Response headers are kept only from an
allow-list (`content-type`, `retry-after`, `retry-after-ms`, `x-ratelimit-*`, `anthropic-ratelimit-*`).

What the scrub check (in the tool and in CI) refuses: a key-like text (`sk-`, `sk-ant-`, `sk-or-`, `AIza…`), a run
of 32 or more letters and digits outside a signature field, an absolute path, an e-mail address, a request header,
`x-stainless-*`, `openai-organization` or `openai-project` anywhere, a project name other than the fixture's, an
IP address outside loopback and the documentation ranges, a host name of the local network or a one-label host
after `://`, a `base_url` or `remote_host` outside the known services, and (in the tool) the endpoint's own host
left anywhere — a one-label one as a whole word. The check's patterns are its own and looser than the scrub's, and
it also reads each streamed answer joined, so an address the scrub missed, or one split over two pieces, is
refused rather than written.

When a recording settles a point the design marked unverified (for example the shape of Ollama's `remote_host`
or of LM Studio's model list), correct the code and its tests in the same change.

## Related pages

- [`architecture.md`](architecture.md) — pipeline end-to-end,
  Repository layout, verify-hook inventory
- [`engine.md`](engine.md) — the core under Layer 1
- [`db_schema.md`](db_schema.md) — schema migration chain that
  `sync_master_json_template --verify` enforces
- [`decomposition.md`](decomposition.md) — Benders parity context
- `CHANGELOG.md` 3.47.0 entry — the JSON-fixture architecture rollout
- `CHANGELOG.md` 3.33.0 entry — the original test-pyramid rollout
