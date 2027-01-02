# FlexTool Architecture

The whole system: data flow, packages, run-time contracts and the
cross-cutting invariants. Engine internals (pipeline, model building,
emitters, solve orchestration, handoff) are in [engine.md](engine.md).

**Where to read**

| Task | Sections |
|---|---|
| Orientation: data flow, packages | [Top-level data flow](#top-level-data-flow), [Repository layout](#repository-layout), [Key architectural patterns](#key-architectural-patterns) |
| Add a model parameter | [Parameter shapes](#parameter-shapes-dt-broadcasting), [Solve-step aggregation](#solve-step-aggregation-new_stepduration-of-a-solve), [autoscale registry](#layers-bottom-up), engine [Where to start when…](engine.md#where-to-start-when) |
| Read the input, add an input check or a derived frame, another database format | [The input of a run](#flextoolinput_data-the-input-of-a-run), [input_derivation](#flextoolinput_derivation-once-per-run-input-checks-and-derivations) |
| Add a constraint / variable | engine [LP build](engine.md#lp-build-modelcore-and-the-feature-modules), [Equation headers](engine.md#equation-headers), [autoscale registry](#layers-bottom-up) |
| Change preprocess emit | engine [Emitters](engine.md#emitters), [Vectorized per-roll emit](engine.md#vectorized-per-roll-emit) |
| Change solve orchestration / rolling / stochastic handoff | engine [Solve modes](engine.md#solve-modes), [Solve-to-solve handoff](engine.md#solve-to-solve-handoff), [Stochastic branches](engine.md#stochastic-branches) |
| Schema change & migration | [update_flextool](#flextoolupdate_flextool-migration-and-updates), CONTRIBUTING.md "Updating the Data Structure" |
| Outputs | [process_outputs](#flextoolprocess_outputs-solution-parquet-downstream), [Output writers read only memory](#output-writers-read-only-memory-one-run-per-work-folder), [Solution extraction](#solution-extraction), [Run record](#run-record) |
| Scaling / solve acceptance | [Numerical scaling](#numerical-scaling), [Scaling range guard](#scaling-range-guard), [Solve acceptance](#solve-acceptance) |
| Options, env vars, threads, solver files | [Runtime options](#runtime-options), [Solver layout](#solver-layout), [solver option trust](../solvers/option_trust_internals.md) |
| Tests and fixtures | [Test layout](#test-layout-and-fixture-architecture), [testing.md](testing.md) |
| Add a warning | [Run warnings: when to warn](#run-warnings-when-to-warn) |
| GUI / AI assistant | [gui](#flextoolgui-tkinter-desktop-application), [assistant.md](assistant.md) |

## Project Purpose

IRENA FlexTool is an energy and power systems optimization model. It reads
input data from a Spine database, derives preprocessing tables in
polars, builds a linear/MIP program in memory via `polar_high`, solves it
with HiGHS in-process via `highspy`, and writes results to parquet (with
optional CSV, Excel, and plot renderings on top of the parquets).
Inputs can be authored directly in the Spine database, populated from
tabular input files (Excel / ODS / CSV), or imported from old FlexTool v2
`.xlsm` files. A Tkinter desktop application and a Spine Toolbox workflow
provide the two user-facing GUIs.

## Top-level data flow

```mermaid
flowchart LR
  excel["Excel / ODS / CSV<br/>+ old FlexTool .xlsm"] --> spdb
  manual["Spine DB editor"] --> spdb[("Spine input DB")]
  spdb --> input["InputData<br/>(the scenario's input)"]
  input --> derive["input_derivation<br/>(once per run)"]
  derive --> provider["FlexDataProvider<br/>(in-memory transport)"]
  provider --> solvetime["per-solve emit + FlexData<br/>(engine.preprocess)"]
  solvetime --> build["engine.build_flextool<br/>(polar_high.Problem)"]
  build --> solve["HiGHS via highspy<br/>(Problem / WarmProblem)"]
  solve --> handoff["SolveHandoff<br/>(Provider keys)"]
  handoff -->|next roll / sub-solve| solvetime
  solve --> outputs["process_outputs<br/>(read solution → calc_* → out_*)"]
  outputs --> parquet[("output_parquet/<scenario>/")]
  parquet --> renderers["CSV mirrors / Excel /<br/>PNG plots / GUI ResultViewer /<br/>scenario_comparison"]
```

Key invariants:

- **One input, read once.** A run reads the scenario from a Spine DB at its
  start into one object, `InputData`. Everything upstream (Excel, ODS, CSV,
  old `.xlsm`) is converted to a Spine DB before that.
- **Lazy polars, in-memory.** Frames stay as `LazyFrame` until they reach
  `polar_high`, which assembles the HiGHS matrix. Solver variables / duals
  are read back from the `polar_high.Solution` of the solve, in memory.
- **Parquet is the canonical output.** CSV / Excel / PNG / GUI plots all
  read from the parquets the cascade just wrote. Scenario comparison loads
  multi-scenario parquet sets and emits combined renderings.

## CLI surface

```mermaid
flowchart LR
  root["Root wrapper scripts<br/>run_flextool.py, write_outputs.py,<br/>scenario_results.py, ..."] --> cli["flextool/cli/cmd_*"]
  cli --> engine["flextool/engine<br/>cascade + LP build + HiGHS solve"]
  cli --> input["flextool/input_data"]
  cli --> derive["flextool/input_derivation"]
  cli --> inputs["flextool/process_inputs"]
  cli --> outputs["flextool/process_outputs"]
  cli --> plots["flextool/plot_outputs"]
  cli --> compare["flextool/scenario_comparison"]
  cli --> export["flextool/export_to_tabular"]
  cli --> update["flextool/update_flextool"]
  cli --> gui["flextool/gui"]
```

Each `cmd_*.py` is a thin argparse wrapper; the work lives in the linked
packages. The installed entry points are `[project.scripts]` (and `[project.gui-scripts]`) in
`pyproject.toml`; two modules have none: `cmd_open_results_db` (the Spine Toolbox tool that opens
`results.sqlite`, run as `open_results_db.py`) and `cmd_solve_mps` (the `--save-memory` HiGHS child).

| CLI module | Entry point | Purpose |
|---|---|---|
| `cmd_run_flextool` | `flextool-run` (the supervisor runs it as a child) | Run the cascade (`run_chain_from_db` / `run_orchestration`) plus output processing for a scenario. |
| `cmd_write_outputs` | `flextool-write-outputs` | Replay `process_outputs.write_outputs` over an existing parquet folder. |
| `cmd_scenario_results` | `flextool-scenario-results` | Combine parquets from multiple scenario folders into comparison plots / Excel. |
| `cmd_read_tabular_input` | `flextool-read-tabular-input` | Replace an input DB by a workbook of any format at the current version (`process_inputs/workbook_import.py`, shared with the window's conversion). |
| `cmd_read_self_describing_tabular_input` | `flextool-read-self-describing-tabular-input` | Self-describing Excel (embedded metadata) → Spine DB. |
| `cmd_read_old_flextool` | `flextool-read-old` | Import old FlexTool v2 `.xlsm` files → Spine DB. |
| `cmd_read_matpower` | `flextool-read-matpower` | Import a MATPOWER case → Spine DB. |
| `cmd_import_sensitivities` | `flextool-import-sensitivities` | Import FlexTool v2 sensitivity scenarios into a version-56 import (`flextool-read-old --master` does both in one run). |
| `cmd_export_to_tabular` | `flextool-export-to-tabular` | Export Spine DB → Excel (`.xlsx`). |
| `cmd_execute_flextool_workflow` | `flextool-execute-workflow` | Two-phase workflow runner: optional input-prep (auto-triggered by `--tabular-file-path` / `--csv-directory-path`) followed by the fused model-run + output-write phase. |
| `cmd_migrate_database` | `flextool-migrate-database` | Upgrade an input DB to the current schema version. |
| `cmd_flatten_storages` | `flextool-flatten-storages` | Convert old *node_is_the_storage* storages into built-in ones in a copy, with a report (`update_flextool/flatten_storages.py`). |
| `cmd_update_flextool` | `flextool-update` | `git pull` + project-side migration in one step. |
| `cmd_extensions` | `flextool-extensions` | Create a database with a choice of extensions, list and add extensions (`update_flextool/extensions.py`). |
| `cmd_freeze_database` | `flextool-freeze` | Freeze / unfreeze a released database. |
| `cmd_repair_value_list` | `flextool-repair-value-list` | Repair a database that W-0490 names. |
| `cmd_project_package` | `flextool-project` | Export / import a project package (`project_package/`). |
| `cmd_time_runs` | `flextool-time-runs` | Time scenario runs phase by phase. |
| `cmd_trust_workspace` | `flextool-trust-workspace` | Trust a workspace's or project's solver option files on this computer. |
| `flextool.gui.__main__` | `flextool-gui`, `flextool` (gui-scripts) | Launch the Tkinter desktop application. |

Two entry points are top-level modules outside `flextool/cli/` (`[tool.setuptools] py-modules`), because they
must act before `import flextool`: `flextool_run_supervisor` (`flextool-run`, see "Run record") and
`flextool_assistant_entry` (`flextool-assistant`, see [assistant.md](assistant.md)).

### Runtime options

`flextool/run_options.py` holds the one resolver for every operator option that has more than one form, and
the registry of every environment variable FlexTool reads. Where a setting belongs:

- **database** — what changes the model or its answer (a solve's `scaling`, `solver_mip_gap`,
  `benders_in_out_weight`, ...);
- **CLI flag** — a choice for one run (threads, time limit, log level, `--save-memory`, `--benders-workers`);
- **environment variable** — process-level settings that must exist before import (allocator, polars build),
  developer / CI switches, and the twin of a flag for callers without a command line (Spine Toolbox, a Python
  console, tests).

The contract:

1. Several forms of one option resolve in the order **flag > environment variable > database > default**,
   through `resolve()` / `RunOptions`, one `OptionSpec` per option in `OPTIONS`.
2. Flags of registry options default to `None` (a `store_true` flag gives `True` or `None`), so an unset flag
   lets the environment variable through.
3. Nothing writes `os.environ` to carry an option. `cmd_run_flextool` builds `RunOptions.from_cli(args)` and
   passes it to `run_chain_from_db(..., run_options=)`, which stores it on `RunnerState.run_options`; a library
   caller that passes none gets `RunOptions.from_env()`, resolved once per run. The database tier is added per
   solve with `RunOptions.with_db` (e.g. `scaling`).
4. A child FlexTool process (GUI job, calibration iteration, workflow run) gets the parent's flag-given choices
   as flags (`RunOptions.to_argv()`) and inherits the parent's environment untouched. Benders region workers are
   threads and read the same `RunOptions`. The launcher label is a flag too (`--run-launcher`; the outermost one
   is kept). **One exception:** a *pipe owner* — the GUI's `_run_job` and the `flextool-run` supervisor
   (`flextool_run_supervisor.py`), which read the engine's output pipe and write `_run.log` — adds
   `FLEXTOOL_RUN_LOG_OWNER=1`, `PYTHONIOENCODING=utf-8` and `PYTHONUNBUFFERED=1` to the `env=` copy of its
   **direct** child. They describe the pipe, not a run choice. The engine reads and removes
   `FLEXTOOL_RUN_LOG_OWNER`, so no process it starts inherits it; the owner's own `os.environ` is not changed.
   The calibrator, the representative-period iteration and the workflow runner start the supervisor with
   `env=None`. **A second exception:** `FLEXTOOL_RUN_STOP_FILE` is set only by the GUI, in the `env=` of an
   auxiliary job's process (a calibration, a representative-period iteration), passed on by inheritance and read
   by the `flextool-run` supervisor, which drops it from the engine's `env=`, and by the calibrator's loop. It is
   the job's stop channel (see "Run record"), never a run choice.
5. Process-level variables (`MALLOC_ARENA_MAX`, `_RJEM_MALLOC_CONF`, `POLARS_*`) keep `setdefault` semantics: a
   value already in the environment wins.  The exception is `POLARS_MAX_THREADS` while `flextool/__init__.py`
   imports polars: see "Thread budget" below.
6. Solver options keep their own stack, the same for every solver (HiGHS: baseline < `highs.opt`; a commercial
   solver: `<solver>.opt`; then `solve.solver_mip_gap` < `solve.solver_arguments` < operator layer); the registry
   supplies only the operator layer (`_operator_highs_overrides`; `_solver_dispatch._operator_native_overrides`
   maps `--solver-time-limit` / `--solver-mip-gap` to the native names of `_PARAM_MAP`).
   - **Where the files come from.** One ladder of folders per run, read FILE BY FILE (each solver's file from the
     first folder that has it, else the packaged template), `flextool/_solver_config_source.py` (engine-free; not
     `flextool/solver_config.py`, which would shadow the template data folder). `resolve_solver_config_source`
     builds the ladder from the first tier that applies — explicit argument > `--workspace-solver-config-dir`
     (repeatable, found by a launcher) above `--solver-config-dir` (repeatable) > `FLEXTOOL_SOLVER_CONFIG_DIR`
     (`os.pathsep` list), a closed ladder > the bounded database layout (next to the database, alone; else
     `[<P>/solver_config, <workspace>/solver_config]` for a `projects/<P>/input_sources/` database) > the Toolbox
     project folder > cwd > packaged templates. A GUI project's folder never gives an unedited template (it would
     hide the workspace's file). `snapshot_solver_option_files` reads them once at run start into
     `PathConfig.solver_option_files` (every solve reads its layer from there, never from disk) and writes the record
     `<work_folder>/solve_data/solver_config/`. The GUI and the calibrator pass the ladder explicitly
     (`gui_solver_config_flags`: the project's folder when it exists, then the workspace's, as
     `--workspace-solver-config-dir`; the folders of `FLEXTOOL_SOLVER_CONFIG_DIR` as `--solver-config-dir`, below
     the project's).
   - Which names are allowed, which folders are trusted, the solver wrapper and the per-user settings file:
     [solvers/option_trust_internals.md](../solvers/option_trust_internals.md).
7. The run header prints `RunOptions.summary_lines()` — each option set by a flag or an environment variable,
   with its source — and the thread budget (`Threads:`), with polars' and HiGHS' thread counts.

Every other variable is an `EnvKnob` in `ENV_KNOBS` with its audience (`user`, `dev`, `test`) and page:
[user page](../env_vars.md), [developer page](env_vars.md), [testing](testing.md#test-suite-environment-variables).
`tests/test_env_knob_registry.py` fails on an unregistered read, an undocumented registered variable, or a
documented variable that is no longer read.

## Repository layout

```
flextool/                          The installed Python package
├── __init__.py                    Env check, thread budget, allocator, polars;
│                                    write_outputs, migrate_database,
│                                    initialize_database imported on first use
├── cli/                           Argparse wrappers (cmd_*.py) +
│                                    cli/_timing.py (TimingRecorder)
├── spinedb_backend/               Axis contract and names (axis-Enum mode).
├── input_data/                    The loader: Spine DB or nodal-db file → `InputData`, once per run.
├── input_writer/                  The writer of input data: checked changes, one commit.
├── input_derivation/              Once-per-run input checks and derivations.
├── engine/                        Optimization engine + cascade coordinator
│                                    (engine.md; folder map in its README.md).
├── engine_polars/                 Old name of flextool.engine: an alias of
│                                    its public API and _provider_keys only.
├── calibrate/                     Energy-margin calibrator (iterates
│                                    flextool-run solves).
├── run_record/                    _run_status.json / _run.log ("Run record").
├── run_warnings/                  Coded, grouped run warnings and notices
│                                    (registry → reference/warnings.md).
├── common_utils/                  Cross-package helpers (precision rounding).
├── process_inputs/                Tabular / Excel / old-format readers →
│                                    Spine DB writers.
├── process_outputs/               Solution → parquet + downstream CSV /
│                                    Excel rendering pipeline.
├── plot_outputs/                  PNG / SVG plot rendering + plot-plan
│                                    persistence (viewer-readable parquets).
├── scenario_comparison/           Multi-scenario parquet load + dispatch
│                                    & summary comparison rendering.
├── export_to_tabular/             Spine DB → Excel (.xlsx) exporter.
├── update_flextool/               DB schema migration chain, canonical-DB
│                                    generation, settings-DB initialisation,
│                                    repo self-update.
├── model_builder/                 Synthetic / mock-up scenario generator.
├── representative_periods/        Greedy convex-hull representative-period
│                                    clustering.
├── assistant/                     The AI assistant: read-only tools, the
│                                    connection server for agents, the chat.
├── docs_build/                    Generated docs pages (formulation, results
│                                    catalogue) and the assistant's docs index.
├── gui/                           Tkinter desktop application (gui/assistant/:
│                                    the AI assistant's chat window).
├── solver_config/                 Solver option templates (*.opt.template,
│                                    shipped in the wheel).
├── schemas/                       Schema JSONs, YAML templates,
│                                    canonical-database JSONs, the axis
│                                    contract (flextool_axis_contract.json).
├── run_options.py                 Option resolver + env-variable registry.
├── scenario_key.py                The identity of a result folder (<scenario>_<source
│                                    number>, read with its run record), its settings
│                                    key (<source>|<scenario>), an input source's
│                                    identity (its project-relative path) and a run's
│                                    Output-info record.
├── result_table.py                The one form of a result table (labels as
│                                    polars frames beside the values) and its
│                                    calculations.
└── lean_parquet.py                Writer and reader of every result table's
                                     parquet (polars only; reads older files too).

Top-level modules that run before `import flextool` (py-modules):
  flextool_run_supervisor.py (flextool-run), flextool_assistant_entry.py
  (flextool-assistant); build-time only: _flextool_build.py.

Root wrapper scripts (kept for Spine Toolbox workflow compatibility):
  run_flextool.py, write_outputs.py, scenario_results.py,
  migrate_database.py, read_tabular_input.py,
  execute_flextool_workflow.py, update_flextool.py

solver_config/                     Workspace solver options (highs.opt and
                                     the commercial *.opt; gitignored, each
                                     seeded from its template on first run).
templates/                         Example databases and project assets.
tests/                             Test suite (single root; "Test layout").
execution_tests/                   Spine Toolbox subprocess execution tests.
tools/                             Developer tools (lp_snapshot.py and its
                                     lp_snapshot_fixtures/, message_snapshot.py
                                     and its message_snapshot_cases/, ...).
docs/                              MkDocs site: docs/dev/ developer reference,
                                     the rest user-facing.
.spinetoolbox/                     Spine Toolbox project integration.
.github/workflows/                 CI/CD (tests + verify hooks).
pyproject.toml, mkdocs.yml,        Build config, doc config, citation,
CITATION.cff, LICENSE.txt,         license, readme, release notes.
README.md, CHANGELOG.md
```

## Module details

### `flextool/spinedb_backend/` — axis names

`_axis_enums.py` has the axis contract, the names of each axis in a run's input
(axis-Enum mode) and the casts.

### `flextool/input_data/` — the input of a run

A run reads its input database once. `run_chain_from_db` calls
`load_input(source, scenario)` before anything else asks for input. The loader
opens the database read-only and without the scenario and alternative filters of
the URL (it takes the scenario from them), checks the Spine schema, the data version
and the defaults (`_database_checks.py`), reads the scenario and closes the
database. A value that cannot be read and a key that stands twice in one map
stop the run here. The result, `InputData`, knows nothing of Spine, and all
later code takes the input from it.

**Which module reads which format.** `load_input` (`__init__.py`) tells the format by the content of the file
(`source_kinds.is_nodal_file`), not by its name:

| Input | Module |
|---|---|
| Spine database: a SQLite file, a database server, the address of a Spine DB server | `spine.py`, with `_database_checks.py` and `_time_series_maps.py` |
| nodal-db file (a DuckDB database; experimental, [how-to](../how_to/nodal_db.md)) | `nodal.py`, the only module that imports `nodal_db` (the extra `nodal`) |

What both share is in `_request.py` (options, the wording of errors, the longest wait) and `_scenario_rules.py` (which alternative's
value wins). `nodal.py` takes tables from the reading functions of the package `nodal_db` and knows nothing of how the file is stored: the package
refuses a file of another version of its format, and `nodal.py` one of another FlexTool data version. Such a file is not upgraded but
made again. While `nodal.py` has the file open, nothing in FlexTool may open it in another way, not even to copy it: on Linux that
ends the lock that keeps other programs from writing. The reads of one file in different threads take turns there. Before the load, `run_input.RunInput` says what the input of a run is; a command that writes to its
input database calls `run_input.refuse_nodal_file`.

Spine Toolbox gives a tool the address of a Spine DB server (`http://127.0.0.1:50123`)
that stands before the URL with the filters. `db_handle.database_url` asks the server
for that URL; code that looks at the form of a URL (its file, its filters) calls it first.
The filters that change data work for both forms, on the whole database: a renamer
acts in the queries of the loader, and the loader applies a value transformer to each value
that it reads. The folders of the results and of the solver options follow from the URL
as it was given, so a server address leads to none.

One other read of the file is left in a run: the W-0490 check of the migration
history (`update_flextool/value_list_history.py`), which must speak also for a
database that the loader refuses. It goes in 5.0.0. `tests/input_data/test_run_input.py`
counts the opens of a run.

The rest of FlexTool reads an input database with `load_input` too, with options for how
much of it: the representative-period tools (`representative_periods/_scenario_input.py`),
the calibration, the workbook export, the AI assistant (its `InputDB`), and the window, which
keeps small facts for each state of a file (`gui/input_facts.py`). A static guard
(`tests/test_invariant_guards.py`) refuses code that opens a database anywhere else in
`flextool/`. Its list `_MAY_OPEN_A_DATABASE` names the exceptions with the reason of each:

- `update_flextool/`: migration and the tools that change a database, and the probes of the
  version, the frozen marker and the extensions, which must work for a database that the loader refuses;
- the writer of input data and, until they use it, the tools that write by themselves, with what they read for that;
- the data dictionary (`docs_build/parameters.py --input-db`), which takes older databases too;
- copies of a whole file, the settings database, *Output info* and the results database.

The code of a run, the export and the assistant uses no type of spinedb-api either, and
the guard holds the list of the files among them that call `load_input`.

**Writing** (`flextool/input_writer/`). `write_input(target, changes, message)` takes the changes in
FlexTool's names and values (`_changes.py`: alternatives, scenarios, entities, activity, values, removals)
and writes them in one commit or not at all: all are checked first, by the rules and in the words of a run
(`_checks.py`, which knows no format), and one error lists everything that does not fit. A value replaces the
stored one as a whole. `spine.py` is the only module there that knows Spine; it writes new values by id without
the checks of spinedb-api, so whatever that would refuse has to be found in `_checks.py`. The workbook import gives each
change its cell (`where`), asks the user about the refused ones (`process_inputs/refused_items.py`) and gives the changes
again, `without` what was refused. A command asks with `cli/_console.ask` and never with `input`, in which polars keeps Ctrl+C from
being heard; a command that runs another one that may ask uses `run_step` there. A database that another
program is using is waited for 30 s, or as long as the tool says (the calibration: 10 minutes, as its solves may
have taken hours). These tools read with `load_when_free`, which is `load_input` with the waiting time and the
messages of the writer. All waiting is in `input_data/_when_free.py`, in turns of a second, as Python hears Ctrl+C
only between two calls of SQLite; a tool gives a `Wait` with a function that ends it. A calibration or a net-load
iteration that ends early goes through `calibrate/_ending.py`: it saves what its solves gave in a file
(`margins_not_written.csv`, `iterations_not_finished.csv`), then puts the database right, for 5 s after a stop, and
tells what the database holds; margins that could not be put back go to `margins_before.csv`. After a full disk the writer takes the
unfinished change back itself (`left_journal.py`) and says "not changed" only when that worked. The guard's list `_MAY_WRITE_A_DATABASE` names
who else writes to a database, with the reason; the tools move to the writer one by one.

A database without a version stamp is one of FlexTool 3.0–3.2 (version 0, to be upgraded) only if it has
FlexTool's `model` class and time structure and nothing of a later version. With something of a later version
it has lost its stamp and is refused, also by the migration: the steps from 0 on would write old defaults as
values. Another tool's Spine database is refused as no FlexTool database (`update_flextool/data_version.py`).

**The object** (`_data.py`)

- `entities(cls)` gives the active entities, `definition(cls, par)` the default
  and value list, `values(cls, par)` the explicit values as a `ValueTable`, without
  defaults. An unknown name raises. Classes and definitions of the shipped schema
  that the database lacks are there too, with `installed=False`.
- A `ValueTable` has a row per value (entity, alternative, stored type), the
  numbers of all values in one flat array, and the keys of each map as a `KeyList`
  that all values with the same keys share, over all tables. An hourly series
  costs its numbers only.
- Iterating a table gives one `StoredValue` per value, with a number, a text, a
  boolean, a `MapValue` or an `ArrayValue`, made for the call. `frame()` and
  `key_lists()` read the columns without making them. A reader that keeps values
  holds a `MapView` per map (`held`), never a `MapValue`.
- A null has a row, which hides the value of a lower alternative and which
  iterating leaves out (`stored()` gives it). A value of a type that no parameter
  takes is an `UnreadValue`; the value-type check words its error. One with a `problem` could not be
  read at all, and only a load of every alternative keeps it (below).
- `whole` has the facts of the whole database, for the checks that ask about more
  than the scenario: metadata, scenarios, all entity names, the alternatives in which
  a profile or a storage has a value, and the `WHOLE_PARAMETERS` (those that hold
  periods and time steps) in every alternative.
- `whole.details` (`SourceDetails`) has what no run asks for, only the workbook export and
  the AI assistant: the data version, the metadata as rows (a name can stand twice), the
  descriptions of alternatives, scenarios and entities, the stored names of entities
  with several dimensions, the activity that each alternative gives an entity, the type
  lists, and the parameter groups. It is `None` after the load of a scenario.

**Options of `load_input`.** `parameters=[...]` reads the values of these classes
and `(class, parameter)` pairs only, `parameters="names"` none;
`alternatives="all"` reads every entity, every alternative and the `details`, without a
scenario and without the check of the defaults. `classes=[...]` reads the entities of these
classes and of the classes they are made of only (`[]`: none), and the values of these; asking for others raises
`KeyError`. `lock_timeout` is how many seconds a locked file is waited for (Spine's own: half an hour).

A value that would stop a run (it does not decode, or a key stands twice in it) does not
stop a load of every alternative. It is an `UnreadValue` whose `problem` is the message of the run, and so is
such a default or member of a value list. Whoever would use the value calls `refuse()`, which raises
the message; `frame()` does so itself. Whole numbers in the defaults are floats in this
load, as in the values.

**The steps.** The engine models a storage as a node, hides some arcs and adds
solves of its own. Each of these is a function that takes an `InputData` and gives
a new one, made with `InputChange` (`_change.py`): unchanged tables are the same
objects, and a changed parameter is a `SharedRows`, rows of the old tables under
other entities. A step carries an engine rule, so it is in `engine/input/`, not in
this package.

| Input | Made by | Read by |
|---|---|---|
| As loaded | `load_input` | The checks of the names and values that the user gave, the behaviour-change notices |
| ... with `period_timeset` and `years_represented` of the solves in the order of their period arrays | `_period_order.with_ordered_periods` (the rule: `flextool/period_order.py`), after the input checks | `SolveConfig`, `TimelineConfig`, `SpineDbReader` |
| Storages as nodes and connections | `_storage_step.with_storages` | The checks that ask what a storage is in the model, the axis names |
| ... and without the `startup_only` arcs | `_input_steps.without_startup_only_arcs` | The input frames, DC power flow with N-1 security, process method, part-load curves, commodity ladders, `SpineDbReader` |
| ... and with FlexTool's own solves | `_input_steps.with_derived_solves`, `without_solve_values` | `SpineDbReader`, once the run has made them (the solves of a 2-D period map, the realization solve) |

A hidden arc is no active entity, but its two start-up parameters keep their values
(`SpineDbReader.startup_arcs()` lists the arcs). When the run adds solves, the reader takes
the new object and drops its `solve` frames only.

Errors, messages and names that the user must recognise come from the input as
loaded: a later one has internal names such as `S|state`. The rules of the storage
step are in engine.md, [Data sources](engine.md#data-sources).

**To read a parameter.** The loader reads every parameter, so it needs no change.
In the engine, ask `SpineDbReader` through the shape resolver
([Parameter shapes](#parameter-shapes-dt-broadcasting)); in the solve and timeline
configurations, use `_input_steps.given_values` / `plain_values`, for which a null or
empty value is no value, and add the parameter to `SOLVE_CONFIG_PARAMETERS` or
`TIMELINE_CONFIG_PARAMETERS`. A check that needs a parameter in other alternatives
too adds it to `WHOLE_PARAMETERS` (`_builder.py`).

**To add an input check or a derived frame**, see
[`input_derivation`](#flextoolinput_derivation-once-per-run-input-checks-and-derivations).

**Another database format** needs a module beside `spine.py` and `nodal.py` that fills an
`InputBuilder` (`_builder.py`), and the choice of the module in `load_input` of
`__init__.py`. It adds, in this order:

1. every class and every entity, in the order of the source, with `active=False` for
   the entities that the scenario leaves out; the value lists and the definitions;
2. the one value of each active entity and parameter that the scenario's ranking
   gives (`add_value`), as a number, a text, a boolean, `None`, a `MapValue`, an
   `ArrayValue` or an `UnreadValue`, with its stored type;
3. for the whole database, `note_stored` for each stored value and `add_whole_value`
   for the `WHOLE_PARAMETERS`.

For a load of every alternative it adds all values in step 2, an `UnreadValue` with the
message for one that cannot be read (also where `add_value` raises for a repeated key),
and calls `add_details` once with the `SourceDetails`; what the format does not have is
left out there.

`build()` applies the rules that hold for every format: order, shared key lists, the
error of a repeated key, the shipped definitions that the source lacks. The module
itself must refuse data of another version or with other defaults, give the index
labels of the maps as FlexTool's parameters expect them, and give a time series as a
map (`_time_series_maps.py` for Spine). `spine.py` is the example: it picks the
values by rank and activity before it reads any, and parses a few at a time, since
the stored texts take far more memory than the numbers. Tests fill the builder by
hand (`tests/input_data/`).

### `flextool/input_derivation/` — once-per-run input checks and derivations

Runs once per run, before the first solve (the per-solve work is
`engine/preprocess/emit/_solve_time.py`). Each module is a focused
preprocessing step (commodity ladder, DC power flow, process methods,
period sets, ...). The package's `run` in `__init__.py`:

1. The value-type check (every value against the shipped schema's `parameter_types`,
   `update_flextool/shipped_schema.py`; first and alone, because the other checks read values by
   their schema types; the storage view's own input errors follow, alone, as it is made), the spec-driven
   entity / default-value loops over the `InputData`,
   then the checks of the user's data (time structure and keys, names, node pairs, constraint
   keys, period keys, profile links, value ranges: before any derivation, reporting together in
   one `FlexToolConfigError`, `_raise_together`), then the parameter spec loop.  The
   period-key check reads its parameters from `_param_shapes.PERIOD_AXIS_PARAMS`.
2. The derivations: DC power flow (with N-1 security) and process method (each stops the run alone, the
   later steps read their frames), then every remaining check (those that need the process
   method, and the group, membership and unit-of-measure checks), reporting together, then the
   commodity ladders.
3. The input-frame emitters (the run's sets).

Its output is the frames it puts into a `FlexDataProvider`; the engine builds
each solve's `FlexData` from that Provider. Which input each part reads is in the
table [above](#flextoolinput_data-the-input-of-a-run).

**To add an input check**: a function in the module of its topic in `_validators/`,
which takes the `InputData` and raises `FlexToolConfigError` or gives a coded
warning ([when to warn](#run-warnings-when-to-warn)).

- Read values with the helpers of `_validators/_common.py` (`with_value`, `texts`,
  `chosen`, `with_default`, `numbers_of`, `first_bad`, `linked`): they look at the
  number column and settle what a null and an empty map mean. For the keys of maps use
  `table.key_lists()`, which gives each list of keys once. Periods, time steps and the
  solves that run are in `TimeFacts`.
- Call it in `run` in the first group of checks, or in the second one if it needs the
  process method or the DC lines. A group reports all of its errors in one message.
- Add a case to the corpus of `tools/message_snapshot.py` (CONTRIBUTING.md "Message
  snapshot gate").

**To add a derived frame**: a frame that only lists entities, values or defaults is an
entry in `_specs.py`, which `_input_frames.InputFrames` lays out as text. A computed one
is a function of its own that takes the `InputData` without the hidden arcs
(`ordinary` in `run`) and the Provider, and is called in step 2.

### `flextool/engine/` — the optimization engine

The dominant package: it builds a `polar_high.Problem` from `FlexData`,
solves it with HiGHS and threads cross-solve state through `SolveHandoff`
(investments, nested plans) and the run's realized timeline (what was realized
before each sub-solve), all in memory. Its internals are [engine.md](engine.md): the pipeline,
`FlexData` and `FlexDataProvider` (the in-memory transport and its key
families), the LP build and its feature flags, the emitters, the solve
modes, the solve-to-solve handoff and the
[public API](engine.md#public-api). `flextool/engine/README.md` is the
folder map and the import direction. Below are the engine contracts other
packages rely on.

#### Output writers read only memory; one run per work folder

The output cascade has the same contract as the loader: every writer —
`flextool/process_outputs/read_highs_solution/`,
`flextool/process_outputs/{handoff_writers,read_variables,roll_store,persist_realized_slice,write_outputs}.py`
and `engine/output/_writer.py` — sources its values from the sub-solve's
`FlexData`, `FlexDataProvider` or `OutputWriterState` (cross-solve writer
scratch: `divested`, `existing` / `invested`, `mirrors_written`), never from `input/` or `solve_data/` on the
work folder. A file read there is one a normal run does not write, so the
output it feeds is silently empty: the entity-class split of
`v_dual_invest_{unit,connection,node}` comes from the provider's
`input/process_unit` / `input/process_connection` / `input/node` frames
(`_entity_class_members`), and `group_entity_invest` from
`solve_data/group_entity` ⋉ `solve_data/group_invest`. Rule 5 of
`tests/engine/test_meta_provider_invariants.py`
(`test_output_writers_read_no_work_folder_inputs`) pins it: none of those
files may call `pd.read_csv` / `pl.read_csv` / `pl.scan_csv`, or build an
`input/` / `solve_data/` path alongside a disk-read call. The four
handoff-mirror CSVs under `solve_data/` (`p_entity_divested`,
`fix_storage_quantity`, `fix_storage_usage`, `p_roll_continue_state`) are
write-only `--csv-dump` debug output.

Because nothing reads the work folder back, **FlexTool supports exactly one run per work folder at a time**: a
second concurrent cascade into the same folder is not supported (the first one stops at its next write to
`rolls.arrows`, or in its output stage, because the file is no longer its own). `run_orchestration`'s `_bootstrap_dirs` clears the
*previous* run's own leftovers at the start of every cascade — `output_raw/` (`rmtree` + recreate: `rolls.arrows` and the
files of a `--csv-dump` run) and the `solve_data/` handoff-mirror basenames
(`handoff_writers.MIRROR_FILES`) — so a reused folder (the CLI-in-cwd rerun case, e.g. after a failed run or a
`--csv-dump` run) cannot leak a prior run's output into this one
(the new results would be added after the old ones).
`input/` and every other `solve_data/*` file (dump / debug output) are left alone. A symlinked `output_raw/` is
refused rather than followed. The GUI and Spine Toolbox give each job / execution a fresh work folder, so
this clearing is a no-op there. `ExecutionManager` starts at most one job per output folder ("Run record").

#### Results of the solves (`rolls.arrows`)

Every solve or roll adds its results as one block to `output_raw/rolls.arrows`
(`process_outputs/roll_store.py`: variables, duals, the realized parameter and set slices, the reports), and
`write_outputs` reads the file once at the end, so the results of the rolls are never all in memory. The order of
the blocks is the order of the solves. A block is a row of parts of limited size, each with a checksum, so a large
solve is not in memory twice and a file that was cut off, damaged or lost a solve is an error, never a wrong table;
`write_outputs(roll_store=...)` checks that the file holds every block of this run. The file is closed after each
write, so Windows has no open handle between the solves. A new result of a solve
goes through `RollBlock` (`.variable_cells`, `.parameter`, `.set`, `.report`), never into a file of its own. A run of one
solve writes no parameters and sets: the output stage has them in memory. The file is deleted after a
successful run. With `--csv-dump` every block is also unpacked into `output_raw/<table>__<roll>.parquet`, for
looking at single solves; no program reads these files.

#### CSV dump

`--csv-dump` / the GUI "Full" debug level, `FlexData.dump_csvs` and
`FlexDataProvider.snapshot_processed_inputs` write a CSV dump for inspection. Both writers stamp the folder with
`_dump_meta.json` (`dump_format`, FlexTool version, schema version, git hash; `preprocess/_dump_stamp.py`).
Nothing reads a dump back. The loader is provider-only: it never reads `input/` or
`solve_data/` on disk, so a dump or stale CSVs in a reused work folder cannot change a run
(`test_loader_and_model_have_no_disk_arms` in `tests/engine/test_meta_provider_invariants.py`). A new `FlexData` field
is written by the dump or says why not (`tests/engine/test_flexdata_field_routes.py`).

#### Parameter shapes & `(d,t)` broadcasting

`engine/input/_param_shapes/` is the authoritative resolver for how a DB-authored parameter maps onto the model
axes. **Never detect a parameter's period / time axis by column name.** Spine writes a Map's index column under the
author's `index_name`, defaulting to the silent `"x"` when unset — so a column-name check like `("t","time","step")`
misclassifies a time series as a scalar and broadcasts it with a `how="cross"` Cartesian product against the full
`(d,t)` grid. On long timelines that overflows polars' 2³² row index; on short ones it silently flattens the time
variation via a downstream `unique([...])`. Route every param→`(d,t)` broadcast through `resolve_param_shape`
(DB-metadata shape, unnamed levels named by their keys) → `broadcast_to_period_time` (keeps the Param at its authored shape, no
cross-product) → `promote_param_to_dt` (narrowing inner-join on the carried axis). A new parameter that needs this
must be added to `PARAM_ALLOWED_SHAPES` (scalar, `1d_map[period]`, `1d_map[time]`, `2d_map[period,time]`, …); a
mismatch raises `FlexToolConfigError`.

`_param_shapes` is the **I/O contract only** — it validates user-authored DB shapes and errors to the user on
mismatch. Model-internal axes (e.g. the rolling-solve `roll` axis) are deliberately excluded; they are never
DB-authored, never reach the resolver, and a stray one already fails loudly via `_UnrecognisedIndex`. Document such
internal axes in `flextool/schemas/flextool_axis_contract.json`, not in the resolver's allow-lists.

##### Limits: `inf` is "no limit", a missing period is an error

A period-map limit read through `require_period_coverage` / `require_period_coverage_time` must cover every period
it applies to; a gap raises.  "No limit in this period" is written as `inf` (`-inf` for a lower limit).  The readers
pass `limit_side` (`"upper"` / `"lower"`): `check_limit_values` refuses the opposite infinity and warns, once per
(parameter, entity) and run, about a finite value of `HUGE_LIMIT_VALUE` (1e15) or more (kept as given: a huge
right-hand side wrecks the scaling).  Two ways to drop the no-limit rows:

- `drop_no_limit=True` drops them at the reader, for a limit whose missing row already means no limit (the flow
  group limits, whose rows come from the Param; a minimum whose 0 sets no floor: `inertia_limit`,
  `invest_min_period`, `retire_min_period`, `cumulative_min_capacity`).
- Otherwise the Param keeps them and the consumer leaves the row out with `without_no_limit_rows(domain, param,
  side)` and passes `drop_no_limit_rows(param, side)` as the right-hand side — for a family whose row domain does
  not come from the Param (`co2_max_annual` → `group_d_co2_capped`, the investment maxima,
  `non_synchronous_limit` → `non_sync_rows`, `capacity_margin_absolute` / `capacity_margin_relative` →
  `capacity_margin_rows`, the user constraint constant → `cdt_le` / `cdt_ge`).  The variable bounds of an entity
  investment read an unlimited `invest_max_period` / `cumulative_max_capacity` period as the no-limit bound
  (`max_flow_for_unconstrained_variables`).

A solve with `new_stepduration` aggregates a time map before these checks, and the four time-series limits
(`_solve_step_aggregation.NO_LIMIT_SIDE`: `max_instant_flow`, `min_instant_flow`, `inertia_limit`,
`non_synchronous_limit`) are MEANs: a solve step that combines a no-limit time step with finite ones is itself
`inf` (`-inf`), so the limit is dropped for the whole solve step — on purpose (a partial limit has no single right
step value). `_warn_mixed_no_limit_steps` warns once per (parameter, entity) and run, naming the `period/step`s (5
shown, then "and N more"), and refuses a step that combines `inf` and `-inf` (its mean would be NaN). Gated by
`tests/engine/test_limit_inf_no_limit.py` (LP with `inf` = LP with a non-binding value minus that period's rows,
single / rolling / stochastic).

##### Unnamed map levels are named first, each value by itself

Spine stores a Map level without an `index_name` as `"x"` (or empty). The reader places a named level by its name and an
unnamed one by position, so `resolve_param_shape` reads the parameter from a view in which every level has a name
(`_param_shapes/_unnamed.py`, `named_view`; `with_index_names` of the readers). A level takes the only name that the
allow-list has for it at its value's depth; the one level of a map that may be over periods or over time is named by its
own keys (`_axis_by_keys`): `time` when a key is a step of a timeline, else `period`; keys that are both a period (of any
solve of the scenario) and a step raise `FlexToolConfigError`, naming the entity. An entity never decides another
entity's shape, and neither does the order in the database, the roll or the solve: an unnamed map gives what the same map with
the name gives, coverage errors of limits and coarse steps (`new_stepduration`) included. A source without a timeline
(`InMemoryReader` in tests) has the active solve's periods and steps only: there a map without a key in the solve has no
value. Parameters with one shape per depth and maps of one depth are read by position as they are. Tests:
`tests/engine/test_mixed_shape_dual_axis.py`, `tests/engine/test_param_shapes_silent_per_entity.py`,
`tests/engine/test_silent_label_params.py`.

##### Every entity's index path is checked

Before any shape is resolved, `_check_entity_label_paths` checks each entity's own raw label path
(`parameter_entity_label_paths`): a depth that is not the `shape_rank` of an allowed shape, or an explicit name that
no allowed shape of that depth has on that level (`period` / `time`; for the price ladders, level 1 of a 3-level
ladder is the period and the tier and price / quantity levels may not be named `period` / `time`), raises
`FlexToolConfigError` in plain words (`allowed_shapes_in_words`): *"commodity 'coal', parameter 'price': the value
has 2 index levels; this parameter takes a constant, or a map over periods or over time (1 level)"*. A depth that
stays ambiguous between allowed shapes is accepted; the keys decide it (`_axis_by_keys`). `shape_rank(shape)` =
`len(_SHAPE_LABELS[shape])` is the one source of a shape's depth (also the schema's map rank,
`tests/engine/test_schema_shape_consistency.py`).

When an unnamed map's shape was read from its depth or keys, `resolve_param_shape` prints one coded note per (class,
parameter) and run (`run_warnings`); ladders are left out.

##### Solve-step aggregation (`new_stepduration` of a solve)

A solve with `new_stepduration` combines the time steps of its timeline into longer steps, each labelled by its
first original (base) step. Every time series then needs one value per new step, and the rule is a property of the
parameter: `TIME_AGGREGATION` in `engine/input/_solve_step_aggregation.py` maps each `(entity_class, parameter)`
that can vary in time to `MEAN` (duration-weighted mean: prices, costs, limits, availability, min load, penalties,
reserves, self-discharge, weights, profiles, instant-flow limits), `HARMONIC` (mean of 1/v: `efficiency`,
`efficiency_at_min_load`, so the fuel use of a constant flow is exact), `SUM` (`inflow`, `energy_margin_adder`:
energy per base step) or `LAST` (`storage_state_reference_value`: the state at the step's end). `NOT_TIME_SERIES`
lists the schema's other map parameters; every map parameter of the schema is in exactly one of the two
(`tests/engine/test_time_aggregation_registry.py`). **A new time-series parameter needs a `TIME_AGGREGATION`
entry**; while a solve's steps are active, a broadcast of a key without one raises.

One vectorised function, `aggregate_to_solve_steps`, does the arithmetic (a step whose base values are all equal
keeps the value itself; the means are exact, only the profile keeps its 6-decimal rounding (`ROUND6_KEYS`); `SUM`
is `math.fsum`, so n equal values give n·v like a constant; `LAST` follows the timeline position); `combine` is
its per-step reference (`test_vectorised_kernel_equals_combine`). A roll aggregates only the base steps of its own
solve steps (`aggregate_if_active(steps=...)`). It serves three places:

- the provider's frames: `TimelineConfig.create_averaged_timeseries` writes `solve_data/pt_*`, `pbt_*`,
  `pdt_process`, `pdt_node`, `pdt_energy_margin_adder` and (verbatim) `pd_energy_margin_adder` (kinds by (file,
  parameter)) and `solve_data/new_step_base_steps` (base step, new step, count, duration, position); without
  `new_stepduration` the `input/` frames pass through verbatim. **The per-solve emit folds read these
  `solve_data/` frames, never `input/`** (engine.md [Vectorized per-roll emit](engine.md#vectorized-per-roll-emit)),
  and `_run_model` mirrors every key the aggregation wrote onto the sub-solve provider;
- the DB-direct readers: `broadcast_to_period_time` aggregates the rows that carry `t`, keyed by
  `ResolvedShape.key`, after the null filter and before `filter_zero` and the axis cast;
- the readers outside the resolver (the period+time profile reader, `timeset_weights`).

`load_flextool` arms the base steps in a contextvar (`activate_solve_step_aggregation`) next to the stochastic-time
source; with no `new_stepduration` the frame is empty and nothing is aggregated, so the LP of every uncoarsened
solve is unchanged. `t` stays the I/O axis and only the values are grouped. The `SUM` kinds are scaled by their own
readers (a constant counts once per base step: the inflow scaling, the energy-margin adder), so a `SUM` key
reaching the generic broadcast raises.

##### Silent-default `"x"` index — readers outside the resolver

Not every DB read goes through `resolve_param_shape`. The **per-entity cascades** in `params/_derived/` /
`_existing.py` / `_lifetime_inputs.py` read raw entity params (`source.parameter(...)`) and must detect the period
axis themselves. The failure mode is the resolver's: spinedb_api's default `index_name` is the literal string
`"x"` (real 2-D maps carry `index_name='x'`, see `_spinedb_reader._unroll._ValueUnroll._discover_index_cols`), so an
`if "period" in cols` gate misfires and the code drops the row or collapses it via a downstream
`.unique(subset=["e"], keep="last")` — for a *retiring* `existing` map (nameplate → 0 at expiry) that keeps the
last period's `0`, defaulting `unitsize` to `1000` and making `existing_count = capacity / unitsize` a spurious
fraction (caps continuous online below 1; forbids integer online entirely).

**Safe idioms** (use one of these for any raw per-entity map read):

- period-agnostic aggregate — `group_by("e").agg(pl.col("value").max())` (`_entity_unitsize_lf`,
  `_node_unitsize_lf`: the cascade only needs "non-zero", and the per-period MAX is non-zero iff any period is);
- explicit dual check — `period_col = "period" if "period" in cols else "x"` / `for cand in ("period","x")`
  (`_per_solve_sets`);
- per-row scalar detection — treat any single non-`name`/`value` column as the period dim and classify
  scalar-vs-map by that column's *per-row* null-ness, so a constant value sharing a class with period-Map siblings
  (surfaces as `x = null`) broadcasts instead of zeroing (`params/_lifetime_inputs._per_entity_param_lf`).

**Coverage** (`tests/engine/test_silent_default_index_pdt.py`):

- *Safe* — `availability`, `inflow`, `other_operational_cost`, `reservation` (resolver-routed); the `existing` /
  `lifetime` / `virtual_unitsize` per-period chains (`_per_entity_param_lf`); `_per_solve_sets`; `profile` in real solves (reads the engine-written canonical `pt_profile` / `pbt_profile`).
- *Profile tiers* — `_profiles._classify_profile_rows` reads a 1-D profile Map without an index name by its keys
  against the solve's `_param_shapes._period_time_vocab(dt)` (`_silent_map_tier`): periods only → period tier
  (`_profile_period_only_lf` reads `x` as the period), else time tier; the `InMemoryReader` column fallback uses
  the same rule. Unlike the resolver's silent drop, `validate_period_keys` warns once per run about a profile
  period map that misses periods of the scenario's solves and stops on keys that are both periods and time steps.
  `_profile_time_lf`'s raw fallback also reads `x`. A 2-D Map whose outer level has no index name is `period_time`
  by the same rule on its outer keys (`_profile_period_time_lf` reads `x` as the period and `x_2` / `t` as the
  time step; under an outer level labelled `period` the unnamed inner level `x` is the time step); other unnamed
  2-D Maps stay `stochastic` (only 3-level Maps fill `pbt_profile`), and `validate_period_keys` stops the run on
  them. Gap: the CSV `pdtProfile` seed has no period tier.
- *Guarded by schema* — `invest_max_total` and `virtual_unitsize` are `float`-only in `parameter_types`, and the
  input derivation's value-type check refuses any other type, so the `keep="last"` collapse in `_e_explicit_param`
  and in the `virtual_unitsize` sub-branch of `_entity_unitsize_lf` never sees a map.

### `flextool/process_inputs/` — tabular → Spine DB

Reads tabular data and writes Spine DB. The output of this package is the
Spine DB the engine consumes.

| File | Purpose |
|---|---|
| `read_tabular_with_specification.py` (`TabularReader`) | JSON-spec-driven reader for Excel / ODS / CSV: a sheet as a table in the layout of the template; its contents to the database. |
| `sheet_mapping.py` (`extract`) | What one mapping of the specification takes out of such a table. |
| `cell_workbook.py` | A workbook opened for its cells, or for its sheets as tables (plain Python lists). |
| `read_self_describing_excel.py` | Self-describing Excel with embedded metadata. |
| `read_old_flextool.py` | Parse old FlexTool v2 `.xlsm` → `OldFlexToolData`. |
| `read_matpower.py` | MATPOWER case → a new database, written by `flextool.input_writer` beside the target and then put into its place. |
| `write_to_input_db.py` (`write_to_flextool_input_db`) | Tabular → Spine DB. |
| `write_self_describing_to_db.py` | Self-describing Excel → Spine DB. |
| `write_old_flextool_to_db/` (package) | Old FlexTool data → Spine DB (`import_old_flextool_xlsm`, sensitivities, import report). |
| `import_old_excel_input.json` | The import specification of FlexTool 3.x workbooks and CSV folders. |

### `flextool/process_outputs/` — solution → parquet → downstream

Three-layer architecture:

```
Solution extraction (in-memory, from polar_high.Solution):
  read_highs_solution/           VARIABLE_SPECS (_specs.py) — variables, row duals,
                                 column duals of the solve.

Post-processing (parquet-backed calculations):
  drop_levels.py                 Strip 'solve' level from time-indexed objects.
  calc_capacity_flows.py         Capacity, online status, flow_dt, ramps.
  calc_connections.py            Connection flows and losses.
  calc_storage_vre.py            Storage state changes and VRE potential.
  calc_slacks.py                 Reserve, slack, inertia quantities.
  calc_costs.py                  All cost aggregates.
  calc_group_flows.py            Group-level flow aggregations.
  process_results.py             Coordinator: calls calc_* in order.
  handoff_writers.py             SolveHandoff CSV mirrors (csv_dump only).
  roll_store.py                  The results of all solves in one file (rolls.arrows): writer, reader.
  _solve_parameters.py           The parameters that vary by solve, one list for the whole solve and its realized part.
  _solve_sets.py                 The sets that vary by solve, in the same way.
  _solve_tables.py               Places the cells of those parameters (polars frames -> matrices).
  persist_realized_slice.py      Each solve's realized parameters and sets, and those of all solves.
  solve_order.py                 The solve of each row of a table.

Output formatting:
  out_capacity.py                Unit / connection / node capacity tables.
  out_flows.py                   Unit flow, capacity-factor, VRE, ramp.
  out_group.py / out_flowgroup.py NodeGroup flow, inflow, VRE-share, indicators.
  out_node.py                    Node summary and additional-results outputs.
  out_storage.py                 storage_* tables (re-keyed from the state node to the
                                 storage), hiding of built-in storages' internal entities.
  out_costs.py                   Cost summary, CO2, generic outputs.
  out_ancillary.py               Connection, reserve, inertia, slack, dual.
  write_outputs.py               ALL_OUTPUTS list + orchestrator.
  _run_order.py                  Periods and steps of the tables in the order of the run.
  _csv_tables.py                 The CSV file of a table.
  _excel_writer.py               The result workbooks of a scenario and of a comparison.
  write_spinedb.py               The results database; spinedb_replay.py: its sets, from the parquet files alone.
```

The cascade produces `output_parquet/<scenario>/`. CSV / Excel / plot
renderers all consume those parquets — no separate solver-output
extraction step.

### `flextool/plot_outputs/` — PNG / SVG plots and plot plans

Static plots (lines, bars, stacked area) plus a persistence layer that
saves precomputed *plot plans* (a JSON + parquet pair per plot and file member) so the GUI's
`ResultViewer` can re-render without recomputing pivots / pagination.

| File | Purpose |
|---|---|
| `orchestrator.py` | `compute_all_plot_plans` (every plan, computed once: saved for the viewer, returned for the images), `write_plot_files` (the image files, drawn from those plans). |
| `config.py` | `PlotConfig`, `DIMENSION_RULES`, `PLOT_FIELD_NAMES`. |
| `plan/` | `config_plans`, `save_plot_plan`, `load_plot_plan` (with `schema_version` invalidation); `_model` (the `PlotPlan` dataclass, save / load), `_members` (the plans of a result, one per file member), `_time_plan` / `_bar_plan` (the planners), `_render` (`build_figure_from_plan`), `_compute` (saved and live plans, recolour). |
| `long_table.py`, `dimension_rules.py`, `ordering.py` | A result as the plots read it: labels of the rows and columns, and a matrix (`PlotTable`, made by `plot_table` of a `ResultTable`: `read_wide_table` from its parquet file, `plot_tables` for those of a run); the plot's rules applied to it; the one order of the labels. |
| `plot_lines.py` | Line and stacked-area rendering. |
| `plot_bars.py` / `plot_bars_detail.py` | Bar figures: layout and axes; the bars of one subplot. |
| `axis_helpers.py`, `legend_helpers.py`, `subplot_helpers.py`, `format_helpers.py` | Layout, formatting, filename generation. |
| `color_template.py` | Stable color assignment across scenarios. |
| `shared_manifest.py` | The value ranges of the plots across scenarios. |
| `unit_labels.py` | Axis labels whose unit follows the nodes' `unit_of_measure`. |
| `fit_area.py`, `plan_join.py` | The result viewer only: a plan fitted to its plot area, the files of an 'f' plot joined into one plan. |

Rules that hold across these modules:

- **One producer.** A plot is planned once (`compute_all_plot_plans`); the image files and the viewer both draw that
  plan (`build_figure_from_plan`), so they show the same. The viewer computes a plan itself (`compute_live_plan`, the
  same planners) for a comparison, for an edited order of the entities, and when no saved plan can be used.
- **Polars inside.** A table comes in as a `ResultTable`,
  from its parquet file or from the run; an empty cell is null (NaN in a matrix) all the way, never 0.
- **Order.** `ordering.py` alone orders labels: those listed in `plot_settings.yaml` (or `subplot_order`) first; then
  periods, steps and solves in the order of the result table, FlexTool's own categories likewise, and entities
  alphabetically without regard to case, numbers as numbers. Planners and renderers never sort.
- **Compared scenarios** keep their own timelines, merged into one (`ordering.merged_rows`, through
  `plan_union.RowMerges`): a common step has one place, a step that only some scenarios have stands at its place among
  them; where the scenarios give no common order, the first seen comes first. The combined tables and the workbook of
  a comparison use the same row order.
- **Legends.** `legend_helpers.legends_shown` says which subplots have one: with `right`, the last of each row and every
  one with other items than its neighbour. The layout functions reserve the room for them, on screen too (`fit_area`).
- **Shared value axes.** `_axis_bounds.json` (`shared_manifest.py`) holds the ranges of each scenario's time plots by
  subplot, with the items of a part of a split subplot, and the plan version. A plan's own range always counts; those of
  the ticked scenarios widen it. A bound of the plot configuration (`axis_bounds`, also `shared`) wins over both.
- **Failures cost what failed.** Each plot, plan and file is an item of `ViewerFailures`: logged at once, raised at the
  end, after every other output is written.
- **Units.** A label is a template filled from the nodes of each subplot; without a configured label the table's unit
  stands on the value axis, and only where every drawn value has it.
- **Saved plans have a version** (`PLAN_SCHEMA_VERSION`). Raise it when the saved form changes, or what a plan shows. A
  plan with another version is ignored without a message, and the viewer computes the plot from the result table; the
  file is replaced when the scenario's outputs are written again.

### `flextool/scenario_comparison/` — multi-scenario analysis

Loads parquets from multiple scenario folders, builds combined views, and
renders comparison plots.

| File | Purpose |
|---|---|
| `data_models.py` | `TimeSeriesResults`: a `ResultTable` per result, the scenario as the first column level. `DispatchMappings`: the sets that say what a dispatch plot stacks. `DISPATCH_TABLES`: the tables that the dispatch and ramp plots read, and the only ones read for them. |
| `db_reader.py` | Load scenario parquet files into `TimeSeriesResults`. |
| `plan_union.py` | The comparison form of a plot configuration; the scenarios' tables side by side (`side_by_side`) on the merged rows (`RowMerges`), for the comparison's files and (`union_raw_data`) for the plots. |
| `step_frames.py` | Time window, timeline gaps and drawn data of the tables of the dispatch and ramp plots. |
| `dispatch_mappings.py` | Load dispatch-mapping parquets. |
| `config_builder.py` | Discover dispatch entity/scenario names + assign palette colors (seeded into `plot_settings.yaml`). |
| `input_entity_colors.py` | Seed the colors of the entities of the input sources, from names that the window read. |
| `dispatch_data.py` / `dispatch_plots.py` | What the dispatch plot of a nodeGroup or node stacks (a `ResultTable`) with its demand line, and the stacked-area rendering. |
| `ramp_plots.py` | Ramp envelope and ramp frequency plots. |
| `constants.py` | Colors and special column-name lists. |
| `orchestrator.py` | Top-level `run()` function. |

### `flextool/export_to_tabular/` — Spine DB → Excel

Exports a Spine input DB to `.xlsx` in the self-describing (v2) format.

| File | Purpose |
|---|---|
| `export_to_excel.py` | Orchestrator: reads the DB, builds the sheet specs, writes and saves the workbook. |
| `db_reader.py` | `DatabaseContents`, filled by `read_database()` from one `load_input(..., alternatives="all")`; the sheet writers take its values as `input_data` has them (`MapValue` read in place, `ArrayValue`). |
| `sheet_config.py` | `SheetSpec`, `build_sheet_specs()`. |
| `workbook_check.py` | `WorkbookCheck`: reads each written sheet back as the import does; a value that does not come back stops the export and is named. |
| `excel_writer/` | Sheet writers, one module per layout (`_constant`, `_periodic`, `_transposed`, `_ladder`, `_meta_sheets`), the v2 metadata (`_v2_metadata`) and shared value helpers (`_common`). |
| `formatting.py` | Cell formatting / type conversion. |
| `export_settings.yaml` | Export configuration. |

### `flextool/gui/` — Tkinter desktop application

Runs scenarios, outputs and comparisons as CLI subprocesses; it imports only the engine's database readers
(`gui/input_facts.py` → `scenario_solves.py`) and its behaviour-change notices (`engine._behaviour_changes`).

```
__main__.py                      Entry point → MainWindow.
main_window/                     MainWindow (tkinter.Tk root): __init__ builds the widgets; one mixin
                                 per topic (_startup, _project, _settings, _trees, _source_tree,
                                 _source_actions, _conversion, _scenario_lists, _execution, _outputs);
                                 _helpers holds the shared constants.  The window imports the Result
                                 viewer, the Calibrate and Png settings dialogs when first opened (not the
                                 engine, matplotlib or networkx before it shows); _startup runs
                                 ensure_runtime_files on a worker once the window is shown.
project_utils.py                 Create / list / rename projects (names: safe_names.typed_name_problem).
settings_io.py                   Load / save GlobalSettings + ProjectSettings: atomic writes under one
                                 SETTINGS_LOCK (every thread that saves takes it); an unreadable file is
                                 kept as <name>.damaged-<time> and reported (on_unreadable).
data_models.py                   Settings + ScenarioInfo dataclasses.
input_sources.py                 InputSourceManager (file selection).
scenario_lists.py                Available / executed scenario managers.
execution_manager/               ExecutionManager (threaded subprocess pool): __init__ holds the queue,
                                 scheduler, workers and controls; _jobs the job model; _memory_guard the
                                 subprocess wrap, warmed detection and MemoryWatchdog; _aux_stop stops an
                                 auxiliary job; _commands (mixin) the run and comparison command lines.
execution_window.py              ExecutionWindow (progress).
output_actions.py                Plot / export action wiring.
output_log_window.py             Log display.
db_editor_integration.py         Spine DB editor launcher.
db_version_check.py              Input-DB version validation + auto-upgrade.
error_handling.py                safe_callback decorator.
platform_utils.py                Platform-specific file/app opening.
result_viewer/                   ResultViewer (parquet → plot canvas): __init__ builds the window and keeps
                                 the scenario list, refresh and close; one mixin per topic (_layout,
                                 _plot_tree, _variants, _navigation, _render, _view_state, _plot_load,
                                 _comparison, _dispatch); _helpers holds the shared helpers.
plot_canvas.py                   Matplotlib canvas with downsampling.
plot_cache.py                    Plot cache.
plot_config_reader.py            Plot-config YAML parser (flextool/_yaml_file.load_yaml_file: libyaml, once
                                 per file version, for every plot-config reader outside plot_outputs/).
input_facts.py                   What the window knows of an input database, read by the loader once per file state.
network_graph.py                 Network-topology figure builder (NetworkGraphUnavailable says why not).
check_tree.py                    CheckTreeController.
hover_tooltip.py / tree_reorder.py / downsampling.py / cli_format.py / config_parser.py
dialogs/                         Add / project / plot / file-picker dialogs.
dialogs/_modal_base.py           ModalBase + ModalGrab: the shared modal base (deferred grab, shield).
dialogs/message_box.py           The one FlexTool box: tell / ask / ask_with_option / name_list (no native messagebox).
dialogs/plot_settings_picker/    PlotSettingsPicker (colours and order of plot_settings.yaml; written only
                                 after an edit); _discovery (mixin) seeds entities on open, on a worker
                                 thread, from the mapping files; _color_picker the colour dialog.
dialogs/message_list_window.py   Non-modal message list window + MessageListController (indicator, auto-show).
messages.py                      Tk-free message list core: specs, per-user store, MessageCenter.
message_sources.py               The list's sources (W-0490, upgraded, unreadable, solver settings, update).
```

### `flextool/update_flextool/` — migration and updates

| File | Purpose |
|---|---|
| `self_update.py` (`update_flextool`) | `git pull` + project-side migration. |
| `db_migration/` (`migrate_database`) | Walk the version chain to the current `FLEXTOOL_DB_VERSION`: `runner.py` walks, one module per step (`v01_v25` .. `v90`), `common.py` the shared helpers, `head.py` the rerunnable step of the current version and its read-only schema check. |
| `migration_backup.py` | The pre-migration copy (`<db>.premigration.bak`) and its atomic restore on failure; shared by `migrate_database` and the window's upgrade. |
| `other_programs.py` | `State`: what an upgrade that did not complete finds in the database file (only its own saves, those of another program, none of its own, another file) and what becomes of the file and the copy. The sign is `PRAGMA data_version`; also the write lock around the restore. |
| `database_copy.py` | `copy_whole`: a database comes into a project byte for byte with all that was saved, or is refused (`gui/source_copy.py` calls it for every copy that the window makes of a source). `snapshot` and the others: for the tools that repair a database. |
| `left_journal.py` | A `-journal` that a killed program or a full disk left beside a database: both read-only openings (`db_handle.open_read_only`, `frozen._connect_ro`) let SQLite take the unfinished change back, once; `being_written` asks SQLite's lock whether a running program holds a journal. No code deletes the journal of a database in use, or takes its presence for a writer. Where the user may not write the file and its folder, nothing is tried (`may_write`). |
| `initialize_database.py` (`initialize_database`) | Create new DB from JSON template. |
| `ensure_settings_db.py` | Idempotent settings-DB creation. |
| `test_fixtures.py` | Migrate `tests/fixtures/*.json` to current schema and sync their schema sections. |
| `shipped_schema.py` | The shipped `spinedb_schema.json` read once: classes, parameters (descriptions with the extension variants resolved), `parameter_types`, value lists; `ranks_in_words`. Read by the value-type check, the assistant and the docs build. |
| `fixture_schema.py` | Schema sections of fixture / canonical JSONs generated from `spinedb_schema.json`; sync rules and drift listing. |
| `extensions.py` | Database extensions: the rules (`EXTENSIONS`) that tag each class, definition and value-list entry with one extension (untagged = core), expanded by `sync_master_json_template` into the `extensions` section of `spinedb_schema.json` (never imported into a database); the installed list (`flextool_extension:<name>` metadata, written by `initialize_database` and step 88); `add_extensions` (`flextool-extensions add`); the shipped defaults the engine readers fall back to. |
| `canonical_databases.py` | Materialise / migrate canonical example DBs from JSON. |
| `generate_canonical.py` | Project authoritative fixtures into derived canonical DBs. |
| `extend_tests_fixture.py` | Agent-friendly YAML-delta workflow for append-only fixture additions. |
| `install_info.py` | How FlexTool is installed (editable git checkout or wheel), its self-upgrade commands, and FlexTool's own version (below). |
| `addons.py` | The programs an extra of FlexTool installs beside it (Spine Toolbox; nodal-editor is listed, not available yet): the table `ADDONS`, their states and versions, and `run`, which installs and removes them. `flextool-update --list / --add / --remove` calls it, and the Update FlexTool dialog starts that command as a job. |
| `environment_packages.py` | The installed packages by their metadata, and `removal_plan`: which of them only an add-on needed (in doubt a package stays); `leftovers`: the `~` folders of a stopped pip, which are no packages. |
| `open_programs.py` | The programs that are open and run from this Python environment, whatever their names, without the window's own helpers: pip waits for them unless the user goes on all the same. |

**FlexTool's own version** is read only by `install_info.flextool_version()` (a static guard in
`tests/test_invariant_guards.py` refuses `version("flextool")` elsewhere): in an editable git checkout it reads
`[project] version` from the checkout's `pyproject.toml`, because the package metadata is frozen at the last
`pip install -e .`; otherwise (a wheel, or a checkout without a readable version) the package metadata; `None` when
neither can be read.  Compare and store this plain version (update checks, the docs cache key, project packages,
dump stamps, `serverInfo.version`, a run record's `versions.flextool`).  Show people
`flextool_version_label()`, which adds `" (test build <tag>)"` while `project_paths.TEST_BUILD_TAG` is set; a run
record keeps the tag in `versions.test_build` and `run_record.writer_version_label(status)` labels the writer the same
way.  Between releases `main` carries the next version with `.dev0` (`4.8.0.dev0`); the release sets the real number.

CI-enforced verify chain (`tests.yml::template-check`):

- `sync_master_json_template --verify` — schema parity.
- `test_fixtures verify` — `tests/fixtures/*.json` at current schema.
- `generate_canonical --verify` — generated canonical files in sync.
- `canonical_databases verify` — authoritative canonical files at current schema.

### `flextool/model_builder/` and `flextool/representative_periods/`

- **`model_builder`** — synthetic scenario generator used for benchmarking
  and stress-testing the engine. `build_model.py` is the entry point;
  `encoding.py`, `names.py`, `profiles.py` are helpers.  A grid's demand profile
  gives the demand's shape (written as a negative inflow, whatever its sign); fuel
  nodes are `commodity` nodes; the spec's `periods` (`{name: years_represented}`,
  default one year of `p2025`) are all invest and realized periods of the one
  solve.  It writes through `flextool.input_writer`: a second build into the same
  database replaces its values and leaves everything else.  `tests/test_model_builder_end_to_end.py` checks a built model against a hand derivation.
- **`representative_periods`** — greedy convex-hull clustering used at the
  input-preparation stage to pick representative weeks / days.
  `preprocess.preprocess_representative_periods` is the entry point.  It writes the selection, the extension
  *complex solves* and, when asked (`--add-to-scenario`, `--new-scenario`, the iteration), the place in the scenario in one commit.
  `scenario_stack.place_on_top` gives that place: on top, also when the scenario has the alternative.  It refuses when an alternative above sets
  the same and is not a selection of the tools (all its `period_timeset` name the timeset of its own name, which has its weights there).

#### Net-load clustering mode

By default the greedy hull clusters on the per-series normalized profile/inflow feature stack
(`preprocess._build_clustering_matrix`). `--netload-clustering` (DB read in
`representative_periods/netload_inputs.py`, the math in `netload.py`) instead clusters on a real-MW **net-load**
signal per aggregation unit `g`:

    net_load[g, h] = Σ_{demand node in g} demand_h
                     − Σ_{VRE unit in g} cap[u] · avail[profile(u)][h]

Demand is a *negative* inflow (the `force_include` convention), so `demand_h = −inflow_h + |scalar demand level|`.
**VRE** is any `unit__node__profile` arc whose `profile_method` is `upper_limit` — the schema default, so an arc
without a `profile_method` row counts as VRE. Each unit's series is min-max normalized to `[0, 1]` like the default
features.

An **aggregation unit** is a **region group** — the groups with `group.use_for_representative_periods = yes`, whose
member nodes' net load is summed — or, when no group has the flag, each **node**. A database without that parameter
definition also gets the per-node signals; a read failure on a *defined* flag surfaces rather than degrade.

The iteration-0 VRE capacities are the **demand-match** default: the investable VRE of each unit is sized so its
energy plus the existing VRE energy covers the unit's demand energy (energy balance, curtailment ignored);
`--vre-penetration` scales that target (1.0 = full match).

#### Net-load iteration driver

`representative_periods/netload_iterate.py` (`run_netload_iteration`, `NetloadIterConfig`; also a CLI) loops the
net-load selector until the selection is stable, sizing each iteration's VRE fleet from the previous solve's
realised investments (sharper than the demand-match default about which periods are net-load-critical).

- **Invest-only loop.** Iteration `k` in `range(iterations + 1)`. `k = 0` selects on the demand-match caps and runs
  an INVEST-ONLY solve; its dispatch is skipped (default-cap investments are known-bad). `k = 1..n` select on the
  prior iteration's invested caps; an unchanged representative set stops the loop before solving.
- **Keep-best (opt-in).** With `--keep-best`, each `k ≥ 1` also runs the full-year DISPATCH and the loop keeps the
  set with the **lowest full-year dispatch cost**, re-materialised deterministically by re-running the selector on
  that iteration's input caps; a final dispatch runs on the chosen set for output.
- **Stable alternative name.** The full `alternative_name` is pinned once and passed to the selector every
  iteration, so the selector never derives a per-iteration name (whose force-suffix could shift) and orphans
  timesets: its write replaces the single net-load timeset, so N iterations leave exactly one.
- **Subset runs via `model.solves`.** `cmd_run_flextool` has no `--solves` flag; the driver writes a dedicated
  `model.solves` OVERRIDE alternative at the top of the stack (as `calibrate._db_alt` does) — the invest solve(s)
  for an invest-only pass, the dispatch solves (or the scenario's full chain) for a dispatch pass.  The override
  alternative is removed at the end (also on a failure): afterwards the scenario runs its own chain.  A killed run leaves
  it; the next one removes it first (`_remove_left_overrides`): its description says that the tool made it.  One without a
  description (FlexTool 4.9.0) is in doubt and stops the start.
- **Fail-closed guards.** `_guard_no_timed_energy_margin` refuses a node whose `energy_margin_method` is
  `inflow_adder` with a timed (2-D) `energy_margin_adder` (exclusive with the cap feedback). Every iteration solve is
  `assess_solve`-gated (exit 0, a run record that says succeeded with its parquet written, the required outputs
  present); an untrusted solve raises `NetloadIterError`. Basis caches are cold
  per solve (the LP columns change with the set); `--warm-start` opts into one shared cache when the grid is stable.

## Public API surface

Package-level entry points (the engine's own API is
[engine.md Public API](engine.md#public-api)):

```python
from flextool import (            # imported on first use; also re-exported from their packages
    write_outputs,
    migrate_database,
    initialize_database,
)
from flextool.engine import (
    FlexData, SolveHandoff, build_flextool, load_flextool,
    run_chain_from_db, run_orchestration,
)
from flextool.engine.input._db_loader import FlexToolRunner
from flextool.input_data import InputData, load_input
from flextool.process_inputs import TabularReader, write_to_flextool_input_db
from flextool.process_outputs.write_outputs import write_outputs
from flextool.process_outputs.process_results import post_process_results
from flextool.plot_outputs import compute_all_plot_plans, write_plot_files
from flextool.scenario_comparison import get_scenario_results
from flextool.export_to_tabular import export_to_excel
from flextool.update_flextool import (
    migrate_database,
    initialize_database,
    update_flextool,
)
```

## Solver layout

HiGHS is a regular Python dependency (`highspy`). The solver options files:

| Path | Tracked? | Role |
|---|---|---|
| `flextool/solver_config/<solver>.opt.template` | Yes (package data) | Templates shipped in the wheel (HiGHS, `gurobi`, `cplex`, `xpress`, `copt`). |
| `solver_config/<solver>.opt` | No (gitignored) | User-editable workspace copy; `ensure_runtime_files` (GUI start, `flextool-update`) seeds it from the template if absent. |

A run reads the files once ("Runtime options" item 6) and `_solve_highs_options` layers the solve's settings and
the CLI overrides on them (`flextool._resources.package_data_path(...)` finds a template).

**`--save-memory`** (or `FLEXTOOL_SAVE_MEMORY=1`) is an opt-in peak-RSS strategy: it disables warm reuse of the LP and
round-trips each sub-solve through an on-disk MPS file solved in a HiGHS child process, trading ~5-10 GB peak RSS
for slower per-solve build time. Note W-0551 says so once per run. The basis cache of `--warm-start` works
with it: the child reads and writes the basis (`.bas` files, `_highs_subprocess`).

**Solver hand-off.** A subprocess solve gets its merged options as a list of `(name, value text)` pairs, never
through a file it reads back: a commercial script builder (`_subprocess_solve._SCRIPTS`) takes
`commercial_params(options)` and emits one argument or script line per pair; the `--save-memory` HiGHS child
(`cmd_solve_mps --options-json`) sets each pair with `setOptionValue`, refusing an empty value as HiGHS' option-file
reader does. `<solve>.opt` next to the MPS is the record only. `tests/engine/test_solver_handoff_golden.py` pins
argv, scripts and HiGHS' resulting options for a corpus and compares seeded random option lists with a
write-and-read-back chain.

**Memory: polars allocator.** polars links jemalloc statically, and its decay settings in polars 1.x
(`dirty_decay_ms:500,muzzy_decay_ms:-1`) leave freed pages resident for good, which roughly doubles peak RSS on
large models (2.x returns them after ~2 s). FlexTool wants `dirty_decay_ms:1000,muzzy_decay_ms:0`
(`flextool/_allocator.py`, called first thing in `flextool/__init__.py`). jemalloc reads `_RJEM_MALLOC_CONF` once,
when `import polars` loads the runtime library, so measure resident private memory, and:

- polars not loaded yet (CLI, GUI, a fresh Toolbox run): `setdefault` the variable; a value from the shell wins as
  a whole.
- polars loaded first (a Toolbox console, a notebook, a script): append FlexTool's values to the variable for child
  processes and write the two decay values at runtime with jemalloc's `mallctl` (`arenas.*` and every initialised
  `arena.<i>.*`), which also returns pages freed before flextool was imported. `_rjem_mallctl` is a local symbol,
  so its address comes from the library's ELF `.symtab` and the load base of its exported `PyInit_*`; the
  function's first bytes in memory must equal those in the file before it is called. A value set before polars was
  imported was already read by jemalloc and is left alone. Any failure (macOS Mach-O, stripped symbol table, a
  mismatch, a failing call) prints one warning on stderr with the remedy: import flextool before polars, or start
  Python with `_RJEM_MALLOC_CONF=dirty_decay_ms:1000,muzzy_decay_ms:0`. Windows (mimalloc) and builds without
  jemalloc are a silent no-op.

**Thread budget.** One number B per run (`--threads` > `FLEXTOOL_THREADS` > the available cores, by CPU affinity)
limits FlexTool's processing and the solver (`flextool/_thread_budget.py`).

- A Spine Toolbox run takes 1 instead of the cores (`is_toolbox_run`: `sys.argv[0]` is the `cmd_run_flextool.py`
  file and no `-m` of a FlexTool command; Toolbox sets no environment variable and runs its tools in parallel), for
  polars and every solver: `solver_budget` gives HiGHS `threads=1`, the commercial thread count over the option file
  (operator layer "Spine Toolbox run's default") and at most one Benders region solve at once.
- polars reads `POLARS_MAX_THREADS` only at import, and `import flextool` imports it, so `flextool/__init__.py`
  runs, in order: the thread budget (`apply_before_polars`), the allocator config, `import polars` and
  `restore_env`, which puts `POLARS_MAX_THREADS` back exactly as it was. `apply_before_polars` reads
  `--threads` (full name only) from the command line when the process is a FlexTool command that accepts it —
  `sys.orig_argv` holds `-m flextool.cli.cmd_run_flextool` (also the engine `flextool-run` supervises) /
  `cmd_solve_mps` / `cmd_execute_flextool_workflow` / `flextool.calibrate`, or `sys.argv[0]` is a
  `flextool-run[.exe]` installed before the supervisor existed or the `cmd_run_flextool.py` file Spine Toolbox
  runs — and sets `POLARS_MAX_THREADS = min(B, the user's POLARS_MAX_THREADS, else 8)`. The assistant
  (`flextool-assistant`, `-m flextool_assistant_entry`) reads its `--threads` the same way; without it its budget
  is 1 (`command_default_threads`: it reads files while a model may be running; `FLEXTOOL_THREADS` does not raise
  it).
- The environment therefore never carries B: a child gets `--threads` on its command line (workflow, calibrator,
  GUI jobs, the `--save-memory` solve child). When polars was imported before flextool, its pool cannot change; the
  header says so.
- HiGHS: a caller-set B (or a Toolbox run's 1) gives `threads=B` with the `parallel=off` determinism pin kept
  (`highs_thread_options`, `solve/_determinism.py`); `--highs-threads N>1` keeps its parallel-simplex opt-in, at
  most B. Benders: without `--benders-workers`, at most B region solves at once.

## Solver outputs: folder layout

```
work_folder/
├── input/, solve_data/        Debug-only mirrors of cascade state
│                                (csv_dump=True path). Not load-bearing.
├── output_parquet/<scenario>/ Canonical results — one parquet per output.
├── output_csv/<scenario>/     Optional CSV mirror of the parquets.
├── output_excel/              Optional summary workbook.
└── output_plots/              Optional PNG / SVG plots (default_plots.yaml).
```

Cross-solve state moves through `FlexDataProvider` keys; the `solve_data/`
CSVs exist only as a debugging aid.

## Run record

Every engine run (`cmd_run_flextool.main`, once its scenario and output folder are known) writes two files into
`output_parquet/<subdir>/` (`flextool/run_record/`):

- **`_run_status.json`** (schema `flextool.run_status`) — written by the **engine**, the only process that knows
  the verdicts: `RunRecorder` (`_status.py`) creates it as `running`, rewrites it atomically as solves start and
  are classified, and finishes it in `main()`'s `finally` (`succeeded` / `failed` / `interrupted`). It records each
  solve's model status and acceptance, its `reduced` detail levels (`reduce_*_detail_method`), the error, the input, the options and threads, the solver option folder and a hash of each option file
  (`solver_config`: `SolverOptionFiles.record()`), and `outputs.parquet_state`:
  a failed run keeps the earlier run's parquet, marked `previous_run`. `write_outputs` keeps both files when it
  empties the folder.
- **`_run.log`** — written by the **pipe owner**, the process that reads the engine's stdout + stderr pipe and so
  also sees native solver output and crash dumps: the GUI job thread (`ExecutionManager._run_job`) or the
  `flextool-run` supervisor (`flextool_run_supervisor.py`, also used by the workflow runner, the calibrator and the
  representative-period iteration). The owner sets `FLEXTOOL_RUN_LOG_OWNER=1` in its child's `env=` (the first
  exception in "Runtime options" item 4; `FLEXTOOL_RUN_STOP_FILE` below is the second); the engine then prints one marker line with the folder and `run_id`, and
  the owner (`RunLogOwner`, `_owner.py`) writes the log from there, hiding the marker. Without an owner (Spine
  Toolbox, `python -m flextool.cli.cmd_run_flextool`, a Python console) the engine copies its own Python streams
  (`_tee.py`, `log_capture: "python"`). The log keeps its first 64 KiB and last `FLEXTOOL_RUN_LOG_MAX_BYTES`.
  A line for the log only (the scaling guard's report under its coded line: `run_warnings.warn_grouped(...,
  run_log=True)`) goes through `run_record.write_log_only`: printed with `LOG_ONLY_PREFIX` for an owner, which
  writes it without the prefix and does not show it; written to the `RunLogWriter` directly without one.
- When the engine dies without finishing its status (a crash, a kill, a signal), the owner finishes it from the
  exit code (`classify_exit`: `killed`, `interrupted`, `crashed`). Without an owner a reader derives `abandoned` from
  a stale `running` (`effective_state`).
- A run the GUI stops is `killed` with the reason (`ExecutionManager._stop_job_locked`: the job is KILLED with its
  `kill_reason` before its process is killed). A calibration or representative-period job runs its engines under
  `flextool-run` supervisors, which own those records, so the GUI does not kill them with the rest: it gives the
  job's process `FLEXTOOL_RUN_STOP_FILE` (a file in a private temp folder, inherited by each supervisor), writes
  the reason into that file, kills the job's process and everything not under a supervisor, gives the
  supervisors 10 s to kill their engines and record `killed`, then kills what is left (`stop_aux_tree`).  A
  calibration's own process is not killed first (`ExecutionJob.graceful_stop`): it reads the same file, ends
  through its restore (the database keeps the latest calibration that finished) and gets 20 s for that after its
  supervisors stopped.  Calibrations and representative-period runs wait their turn one at a time; each is listed
  PENDING when queued and started only through `ExecutionManager.start_auxiliary_job`, so "Kill all" and a
  project switch stop the queued ones too.
  The stop thread is the file's only owner and removes its folder at the end. A job's worker finishes the record
  before the job's output folder is free for the next job, and closing FlexTool waits (at most 15 s) for those
  records.
- A GUI job whose engine ends before it starts its record (an early error, a kill in its first seconds) would leave
  the folder's previous `succeeded` record, and its results would still be offered. The GUI then writes a minimal
  `failed` / `killed` record (`record_run_without_marker`, `_owner.py`) whose `outputs` carry the previous ones
  (`carried_outputs`, the same rule the engine uses), with the engine's early output in `_run.log`. It writes only
  over an older finished record or a folder with parquet from before run records; never into a missing folder, over a record that
  cannot be read, over another run's `running` record, or over a run that started at or after the launch. The run
  id on disk is read again just before the replace, and the log is written after the status, only while the status
  is still the GUI's.

The supervisor is a top-level module that never imports `flextool` (that imports polars): it loads `_owner.py` and
`env_check.py` by path, so `_owner.py` stays stdlib-only with no relative imports.

**Whether a folder's results may be offered** is one pure rule, `run_record.results_usable(status)` (with
`unusable_reason` / `unusable_code`): no record (a folder from before run records) → usable; otherwise only
`succeeded` with `parquet_state == "written"` and `outputs.results_format` at least `run_record.OLDEST_READABLE_FORMAT`
(stamped whenever `parquet_state` becomes `written`; a record without it is format 1, every release before 4.8.0;
code `earlier_version`, "FlexTool cannot plot results from an earlier FlexTool version" naming both versions).
Bump `RESULTS_FORMAT` (and add its first release to `RESULTS_FORMAT_RELEASES`) when an earlier FlexTool would read the
new result files wrongly (it then warns), and `OLDEST_READABLE_FORMAT` when this one can no longer read older results
rightly; neither for a change readers take in their stride. Every consumer calls it and none restates it:

- the GUI executed list (`ExecutedScenarioManager.scan_executed` → `ExecutedScenarioInfo.status` /
  `run_state` / `checkable`): a row that is not usable shows its state in the check column (✗ / … / –) with a
  tooltip, cannot be checked, is unchecked on a rescan, and its ▶ opens `_run.log`. The timestamp is the run's
  `finished_at` (else `started_at`), so sorting is unchanged. The list is refreshed once when a job's engine has
  written its record;
- the result viewer (`ResultViewer._scan_scenarios` drops such folders after the ordering merge) and the
  comparison (`OutputActionManager._build_comparison_cmd`; after a batch `ExecutionManager._run_post_execution`
  leaves out folders whose latest job failed). A new reader of run folders calls it too;
- a reader given a folder rather than offered one — `write_outputs(read_parquet_dir=True)` and
  `scenario_comparison.run` — calls `run_record.check_results_format(folder)` (`EarlierResultsError`; the CLIs
  log it and exit 1) and logs the warning it returns for a later format.

Results of a later format (`outputs.results_format` above `RESULTS_FORMAT`) are usable, with the warning
`run_record.later_version_warning(status)` naming both versions: the result viewer shows it in a dialog once per
folder in a session (`scenario_lists.later_results_warnings`), the assistant's run entry carries it as
`results_warning` and `run_notes` adds it to every result read, and the two readers above log it.

`ExecutionManager` also starts at most one job per output folder at a time (`_pick_next_pending`).

## Run warnings: when to warn

A check of the input or of a solve has four outcomes.  `flextool/run_warnings/registry.py` holds the codes (its
docstring says where each range lives and how to add one); retired codes stay in `RETIRED`.

| Outcome | How | The user sees |
|---|---|---|
| Error | `FlexToolConfigError` (no code) | the run stops with the message |
| Shown warning | a code in `CHANGES_MODEL` (with why) | the scenario name is orange in Executed scenarios; the hover lists it |
| Log warning | a code, not in `CHANGES_MODEL` | the line in the run log only |
| No warning | nothing | nothing |

Pick the outcome by these rules (agreed with the owner, December 2026):

- **A default that is not FlexTool's → error**, before every other check (`input_data/_database_checks.check_defaults`): the
  readers do not take a parameter's default in one way (engine.md, "The defaults").
- **A value of a method the entity does not use → no warning.**  Values kept for another method (a curve on a
  constant-efficiency unit, flow parameters on a `startup_only` arc, the efficiency of a one-variable connection)
  are the user's way to switch methods.
- **An explicit choice → no warning; the same effect from a missing input → shown warning.**  Read whether the
  method or flag has an authored value (`find_parameter_values` with `type` not None), not only its effective
  value: a limit whose switch is not set at all is a forgotten switch (W-0101, W-0103, W-0109, W-0231).
- **A method without a value it needs → error**, where the value would act on the run (`_validators._limits`: a model that
  runs right is never stopped for a setting without effect), unless a natural default exists (then no warning: a flat part-load
  curve) or the default is 0 and changes the results (then a shown warning: W-0206).
- **A 0 in a limit is a value, never "no limit"** (that is `inf`, or no value where the limit is optional).  A limit that is
  switched on and 0 throughout → log (W-0112), the exception to "an explicit choice → no warning".
- **Input that matches nothing → error**: keys that are no period or time step of any timeline in the database,
  a reference node outside its group, a value that cannot be read in its documented shape.  Keys of another
  scenario's periods or timelines are normal: no warning.
- **Something the user defined is left out → shown** (a connection without nodes, a process without a method, a
  storage without a node).  **Only slack can balance a node → shown.**  **Missing data read as 0 where it changes
  the results → shown.**
- **A combination that cannot have an effect → shown** when the fix is easy and makes the model clearer (W-0213,
  W-0224, W-0505, W-0522).
- **A natural consequence of the time structure or horizon → log** (an investment that would start after the
  horizon, forecasts no solve fans out at, a look-back cut at a solve start).
- **Inputs that contradict each other numerically → shown.**  **A solve that did not deliver what was asked →
  shown** (a capacity margin paid as penalty, a Benders final solve that failed).
- **Advice** (a likely mistake that the model follows as given, units of measure, plots, numerics) → log.
- A message says what the run does now, never what an earlier FlexTool did.  A warning that exists only because a
  default is impractical is a reason to change the default at the next schema change.

## AI assistant tools

The AI assistant (`flextool/assistant/`, `flextool/gui/assistant/`): [assistant.md](assistant.md).

## Solve-to-solve handoff

`SolveHandoff` (the investment chain and the nested plans: one handoff per sub-solve, its nesting parent's or its
sequential predecessor's), the realized timeline (running totals, end states, window / holding / delay history), the
unit-commitment continuity rule and the recipe for a new handoff carrier are in
[engine.md Solve-to-solve handoff](engine.md#solve-to-solve-handoff).

## Solution extraction

`process_outputs.read_highs_solution._specs.VARIABLE_SPECS` declares every
variable and dual to harvest from the solve's `polar_high.Solution`:
`v_flow`, `v_state`, `v_invest`, `v_divest`, `vq_*`, period / total /
cumulative invest-cap duals, `co2_max_*` duals, the discount-factor-adjusted
`v_dual_node_balance`, and so on. Each `VariableSpec` carries a
`value_scale` multiplier (for duals the solve's `1 / scale_the_objective`, read at write time) so the
objective scaling is undone before the parquet is written.

Values, reduced costs and constraint duals are read as polars frames with
the index columns of the variable or constraint (`engine/output/_solution_frames.py`),
not by LP names.

To add a new variable or dual: append a `VariableSpec` to `VARIABLE_SPECS`.
No other changes required.

## Numerical scaling

FlexTool's LP/MIP can accumulate coefficients spanning many decades when users combine entities of different
physical scale (10 kW heat pump alongside 10 GW continental grid). The scaling pipeline is layered so each mechanism
targets one source of spread; every transform is reversible and reversed in the output writer, so scaling never
changes the optimum. User-facing guide (modes, the guard's thresholds and messages, the YAML audit sections):
[scaling.md](scaling.md); slack semantics: [slack_convention.md](slack_convention.md).

### Layers (bottom up)

1. **Unitsize column normalisation.** Every variable is written in units of `p_entity_unitsize` per entity, so the
   raw values stay near `O(1)`.
2. **Single-variable slack convention.** Every `vq_*` is a single non-negative variable, relative to its
   row's requirement where one applies (`slack_convention.md`).
3. **Autoscale package** (`engine/autoscale/`, on top of `polar_high.autoscale`), on by default; `--scaling` /
   `FLEXTOOL_SCALING` = `off` | `solver_only` | `basic` | `full` (default):
   - **Layer 1 — detect** (`polar_high.autoscale.detect_ranges`). Matrix / cost / bound / RHS log10 ranges plus a
     cross-group max-ratio; always written to the YAML audit; its `trigger` tells the orchestrator whether Layers
     2/3 run. The readout uses polar-high's `bounded_coefficient_walk`: the constraint / column spine is iterated
     in fixed row-batches, so the wide coefficient product is never materialised and every family's range is
     counted.
   - **Layer 2 — semantic per-type scaling** (`_layer2.py`, `_quantity_types.py`). Buckets matrix columns by
     quantity type (energy, capacity, monetary, …) and applies a power-of-2 scaler per type to bring the
     median-of-type onto O(1), from the same bounded walk (log2-magnitude histogram). It cannot compress
     within-type spread, and a guard prevents over-shrinking columns with mixed-magnitude coefficients on a single
     row.

     **Registry contract — read this before adding any `add_var` / `add_cstr`.** Layer 2 looks up the
     quantity type of every variable (`VARIABLE_FAMILIES`) and constraint (`CONSTRAINT_FAMILIES` via `lookup_cstr`)
     in `_layer2_types.py`. These registries refuse to default
     — an unregistered name raises `KeyError` in `bucket_coefficients`. That `KeyError` is **caught** in
     `_orchestration._autoscale_hooks._autoscale_apply_layer2_pre_solve` and the solve silently reverts to an **un-scaled LP**
     ("autoscale Layer 2 apply failed … reverting"), so a missing registration does not crash — it quietly disables
     autoscaling. So: every new `add_var(...)` / `add_cstr(...)` literal MUST get a registry entry. `lookup_cstr`
     resolves dynamic (f-string) constraint names by exact-match → `_linear`/`_integer` suffix strip → `_p`/`_n`
     strip (group-capacity families) → longest registered key `K` with `name.startswith(K + "_")`; dynamic names
     are invisible to the static-literal grep in `test_registry_coverage`, so pin them in
     `test_dynamic_constraint_names_resolve`. The prefix step resolves any name that extends a registered key, so a
     new row named that way (`maxFlow_new` → `maxFlow`) takes that family's type silently: register it under its own
     name. `PARAMETER_TYPES` (`_quantity_types.py`, one quantity type per schema parameter, flags / `yes_no` gates →
     `DIMENSIONLESS`) is not read by Layer 2: the docs build (unit words of the parameter reference) and the
     assistant read it, and `test_parameter_registry_covers_schema` keeps it complete. Run autoscale-exercising tests with `FLEXTOOL_AUTOSCALE_STRICT=1` to
     turn the silent degrade into a loud failure (off in production so a gap never blocks a user solve). A new
     period-level constraint family and a new step-linking FlexData frame also need their registry entries
     (engine.md [Realization rolls](engine.md#realization-rolls)).
   - **Layer 3 — HiGHS native** (polar-high). Picks the power-of-two `user_bound_scale` / `user_objective_scale`
     exponents from the post-Layer-2 readout (the *meaningful* bound / RHS pool: continuous-column bounds and row
     bounds below HiGHS' `infinite_bound`, float residue below 10 × the primal tolerance left out). The exponent is
     clipped into the tolerance window `[10·tol, 1e18·tol]`; where the range forces a choice (tag `smallest-side`)
     the small end aims at 100 × tol, else at 10 × tol, and the large end takes the excess — so the exponent
     depends on `primal_feasibility_tolerance`. When no exponent fits, the tag is `unscalable+smallest-side` and the
     scaling guard decides. When Layer 2 did not run, Layer 3 reuses the Layer 1 readout.
4. **YAML audit** (`engine/autoscale/_report.py`): `solve_data/autoscale_<solve>.yaml`, written before the solve (so
   it exists when the guard stops a solve and on the `--save-memory` path) and again after it. A one-line console
   summary (`format_console_summary`) ends with `guard=ok|warn|error` (`off` when not checked); the non-optimal hint
   (`format_nonoptimal_hint`) fires only when a *rejected* solve's **post-autoscale** LP is still wide-ranged, and
   is framed as a possibility, never as the certified cause. Accept / reject is decided by
   `engine/solve/_acceptance.py` from the solver's diagnostics ("Solve acceptance"), not by the range report.
5. **Manual override.** `--user-bound-scale N` (or `FLEXTOOL_USER_BOUND_SCALE`) is an operator HiGHS option
   (clamped to `[-10, 0]`); Layer 3 keeps it (an external option) and picks no bound scale of its own.
6. **Output un-scaling.** The Layer 2 factors are undone (`autoscale.unscale_solution`) before the writers read the
   solution, and HiGHS undoes Layer 3, so downstream consumers see absolute units regardless of which layers fired.

### Scaling range guard

`engine/autoscale/_guard.py` judges, before any solver runs, whether the LP the solver gets can be solved
accurately after Layers 2 and 3 (polar-high `assess_scaling`, a pure verdict; FlexTool holds the policy). The
thresholds per group (bound / RHS: warn above 13 decades, error when no power-of-two exponent fits the 17-decade
window `[10·tol, 1e18·tol]` or a manual / external exponent leaves it; cost: warn only; matrix: warn on a term HiGHS
drops ≤ 1e-9 or refuses ≥ 1e15) and the message format are in scaling.md "The scaling guard".

* The verdict is taken after Layer 2, so in full mode a lone `1e18` placeholder next to `0.5` usually only
  **warns**; it **stops** under `--scaling basic` or when Layer 2 cannot shrink it. A warning whose pre-Layer-2
  spread (`decades_pre`) exceeds 17 decades adds "under --scaling basic this would stop".
* `--scaling-guard error|warn|off` (`FLEXTOOL_SCALING_GUARD`, default `error`, no database tier; the GUI's Solver
  options → Scaling guard sends the flag): an error raises `ScalingRangeError` (a `FlexToolConfigError`, so
  `cmd_run_flextool` prints it without a traceback); `warn` shows it as W-0544 and solves; `off` checks nothing
  (Layer 3's window clip still applies). Warnings W-0543..W-0546 are one console line naming the solve; the full
  report goes to `_run.log` (`run_warnings.warn_grouped(..., run_log=True)`, "Run record") and the debug log. They
  show once per run, keyed by base solve, Benders region, group, level and the roll's own exponent
  (`_behaviour_changes.mark_once`, also used for the once-per-run log of an adjusted exponent; reset by
  `start_run`), so a later roll's error or new exponent still shows.
* Commercial solvers get no `user_*_scale`: judged at `N = 0` with the solver's own feasibility parameter (Gurobi
  `FeasibilityTol`, CPLEX `simplex tolerances feasibility`, Xpress `FEASTOL`, COPT `FeasTol`; default 1e-6), and
  every error only warns.
* `FLEXTOOL_AUTOSCALE_STRICT=1` raises also under `warn` / `off`, but only for an error Layer 2 caused (the
  pre-Layer-2 pool fitted). A failure of the check itself (or of the range readout, monolith or Benders region)
  shows "scaling guard could not run" (W-0547) once per run and the solve goes on (re-raised under strict).
* Where it runs: after Layer 3 on the first solve of each LP shape (cold and warm paths; the verdict is cached in
  `_AutoscaleShapeCacheEntry` and replayed on a hit without a walk), and on every later roll that is built again,
  from the ranges of the LP actually built: polar-high's `pre_run_check` (`Problem.solve`, the first
  `WarmProblem.solve`, and `Problem.write_mps` on the `--save-memory` path, whose returned options go into the
  child's option file; when the hook or the call after it raises, the pre-solve YAML is rewritten with that roll's
  verdict). A roll whose smallest limit leaves the cached exponent's window gets its own exponent (Layer 3 on its
  ranges); when none fits the policy applies, with the roll named. A WarmProblem reuse solves the LP already
  checked and is not rechecked. Each Benders region subproblem is judged after its Layer 3, outside the best-effort
  `except` around it. `--scaling off|solver_only` runs no autoscaler and therefore no guard.

### Solve acceptance

The cascade does **not** gate on a bare `kOptimal`. An interior-point solve without crossover (the model
generator's `run_crossover` choice) can return a genuinely feasible, in-practice-optimal *primal* that HiGHS refuses
to *certify* — post-solve leaves the dual objective slightly inconsistent, so HiGHS reports `kUnknown`. FlexTool
consumes the primal for every output, so such a solve is usable.

`engine/solve/_acceptance.py::classify_acceptance` decides from the solver's own diagnostics
(`polar_high.Solution.solve_diagnostics()`, a snapshot of `getModelStatus()` + `getInfo()`):

- `kOptimal` → accept.
- a genuine failure status (`kInfeasible`, `kUnbounded`, `kTimeLimit`, `kSolveError`, …) → reject, naming the
  precise cause.
- `kUnknown` → accept as **near-optimal** iff the primal is feasible (HiGHS' own verdict + a scale-invariant
  relative check + a tolerance-derived absolute backstop) *and* `primal_dual_objective_error` is within the accepted
  optimality gap; otherwise reject.

Thresholds follow the solve's own `primal_feasibility_tolerance` (the option value HiGHS ran with, read from the
live handle; the Layer-2 unscale resets status and info, not options): primal-relative ceiling `max(1e-6, 10 ×
tolerance)`, absolute margin `10×` the tolerance, and P-D gap `1e-2` (the same order as the `mip_rel_gap` models
routinely accept). The dual side is judged by the P-D gap only.

The infeasibility count and the absolute check are made in the space HiGHS solved. Layer 3's `user_bound_scale = N`
makes HiGHS solve a problem whose bounds are `2^N` times the ones it was given and judge feasibility there; it then
removes the scaling and recomputes its info counters without rescaling its tolerance, so with `N = -26` a residual
of `1e-7` in the solved problem reads `6.7` afterwards and is counted as an infeasibility (and HiGHS's verdict flips
with it). With user scaling applied, the count, the absolute maximum and the verdict therefore come from
polar-high's solved-space counters (`SolveDiagnostics.user_scaled_*`, rebuilt exactly from the unscaled solution, as
the scaling is by powers of two); the relative check stays on HiGHS's unscaled numbers. The trade-off: the absolute
check mirrors HiGHS's own tolerance and no longer limits the residual in the units of the problem passed to HiGHS
(with `N = -26`, up to `2^26 × 10 × tolerance` there); the relative check is the guard in those units. Without user
scaling the unscaled counters decide. The messages say which space each number is in. A MIP stopped by a limit is
kept on the same solved-space verdict, also from the `--save-memory` HiGHS child (`cmd_solve_mps
--primal-feasible`, read in place of the solution file's Feasible line). Commercial solvers never get the HiGHS
user-scaling options.

Each threshold has a `FLEXTOOL_ACCEPT_*` env override ([env_vars.md](env_vars.md)); a set (positive)
`FLEXTOOL_ACCEPT_PRIMAL_REL` replaces the derived relative ceiling outright. `FLEXTOOL_ACCEPT_NEAR_OPTIMAL=0` gives
a hard fail on anything but `kOptimal` (a MIP kept at a limit included). A solve accepted above a fixed `1e-6`
ceiling prints the `acceptance_ceiling_follows_tolerance` behaviour-change notice. The subprocess / commercial path
exposes no queryable handle, so `solve_diagnostics()` returns `None`; the result file's parsed status
(`Solution.shim_status`) decides, except for a `--save-memory` HiGHS child that ends `kUnknown`: the child writes the
`SolveDiagnostics` fields of its live handle (not the user-scaled dual counters: with user scaling the accept message then omits "the dual solution is also feasible"; the verdict is the same) and its `primal_feasibility_tolerance` (`cmd_solve_mps --diagnostics`,
the user-scaled primal counters from `solved_space_primal_infeasibilities`), and the parent judges them as the
in-process check does (`Solution.shim_diagnostics`), so the same LP gets the same verdict on both paths.

The Benders master (`_benders/_master.py::_BendersMaster.accept`: the loop's solve, the in-out pinned solve and the
autarky solve) is judged by the same rule; a near-optimal master is noted once per solve (W-0542, shared with the
final solve's note), and its primal-dual error (`Acceptance.pd_error`, the largest over the loop) widens the final
solve's check against the Benders bounds (W-0572), as a near-optimal final solve's own does.  Its objective is the
loop's lower bound, so that bound can be high by up to that error.  The region subproblems stay strict (any status
but `kOptimal` stops the loop): a cut is built from the region's duals, and the rule judges the primal and the P-D
error, not dual feasibility, so a near-optimal region's cut may cut off the optimum; regions also run with crossover
pinned on, so `kUnknown` there is a real failure.

A solve stopped by a search limit (time, work, node, leaf, solution-count, iteration) or at an objective target or
bound, on any solver, goes through `_limit_verdict`: no feasible primal → reject; an LP → reject; a MIP → keep with
a WARNING naming the stop, its option (`_LIMIT_OPTIONS`) and the gap (`Acceptance.limit_stopped`). A memory limit,
an interrupt and the other uncertified statuses stay rejected. Benders master and region solves raise on any
non-optimal status, outside this check.

## Test layout and fixture architecture

The test layout, the `scenario_workdir` / `scenario_run` fixtures, the markers and the CI verify chain are in
[testing.md](testing.md). The invariants:

### JSON-fixture single source of truth

`tests/fixtures/*.json` is the only authoritative source for test data and
canonical example databases. Schema migration covers them via
`flextool.update_flextool.test_fixtures.migrate_all`, and the CI verify
chain enforces drift detection.

**No test reads a checked-in `.sqlite`.** A test that needs a DB builds
one from its JSON / schema source under `tmp_path_factory` at session
start (e.g. `json_to_db(...)` for fixtures, or the `schema_db_url`
fixture which runs `initialize_database` on `spinedb_schema.json` once
per session). Checked-in DBs (`templates/*.sqlite`) are user-facing and
lag the schema between regenerations, so a test reading one silently
under-covers (a registry-coverage test stayed green through a schema
addition because the on-disk template had not caught up). Build from the
source of truth so a schema change is caught the moment it lands — and
never mutate a user-facing DB from a test. A test that must read one
(e.g. `templates/examples.sqlite`) opens it read-only or from a
`tmp_path` copy: concurrent xdist opens of a shared SQLite file can hang
a Windows CI shard until the job cap. Some downstream JSONs (e.g.
`templates_examples.json`, `howto_stochastics.json`) are *generated
projections* of authoritative fixtures via
`flextool.update_flextool.generate_canonical`; the remaining `howto_*.json`
files are individually authoritative.

For append-only edits to fixtures (entities / alternatives / scalar
parameter values / scenarios), use
`flextool.update_flextool.extend_tests_fixture` — it validates against
`spinedb_schema.json` with did-you-mean suggestions and rejects edits to
existing entries.

### Three-tier gate

- **Inner loop** — module-specific tests, run after every edit
  (typically `tests/engine/<area>/`).
- **Broader gate** — `tests/engine/` full sweep, once per commit
  batch.
- **Activation truth** — full `tests/` including the integration scenario
  suite, run rarely (overnight / release).

## Key architectural patterns

- **CLI → core delegation.** Every user-facing entry point (CLI script or
  GUI) is a thin wrapper that delegates to a core library module. The
  Tkinter GUI is special: it spawns CLI commands as subprocesses rather
  than calling library functions directly, so user runs stay isolated.
- **State containers.** `RunnerState`, `SolveConfig`, `TimelineConfig`,
  `PathConfig` bundle related state for the cascade. The Provider is the
  transport surface between phases.
- **Dataclass-driven module boundaries.** `FlexData`, `SolveHandoff`,
  `DatabaseContents`, `TimeSeriesResults`, `DispatchMappings`, `SheetSpec`
  define data shapes where packages meet.
- **Multi-format I/O at the edges only.** Inputs (Excel / ODS / CSV / old
  `.xlsm` / MATPOWER) convert to Spine DB; outputs render from parquets.
  The engine itself is single-source / single-sink.
- **polars, numpy and plain Python; no pandas, no pyarrow.** Results are `ResultTable`s, engine data polars frames,
  the sheets of a workbook rows of cells. spinedb-api installs both libraries, FlexTool requires neither: a static guard
  finds their use (`tests/test_invariant_guards.py`), and `tests/test_run_without_pandas.py` runs the program where they
  cannot be imported.
- **Verify hooks instead of conventions.** CI verifies that schemas,
  canonical DBs, and test fixtures stay in sync — drift is a failed
  workflow, not a code-review catch.
