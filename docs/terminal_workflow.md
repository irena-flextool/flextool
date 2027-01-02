# Running IRENA FlexTool from the terminal

IRENA FlexTool can be run directly from the command line without Spine Toolbox or a web browser. This is useful for scripting, automation, running on servers, or when you prefer a terminal-based workflow.

## Prerequisites

- **Python 3.11+** with a virtual environment (e.g. `~/venv-spi/`)
- **HiGHS** solver, called from Python via the `highspy` bindings (installed automatically with the FlexTool package)
- **FlexTool** installed: `pip install -e .` (add `[toolbox]` for Spine Toolbox integration)
- See the [install page](https://irena-flextool.github.io/flextool/install_toolbox/) for full setup instructions

Activate the virtual environment before running any commands:

```bash
source ~/venv-spi/bin/activate
```

## Quick start

Run the example scenario `base` from the bundled example database:

```bash
python execute_flextool_workflow.py \
    templates/examples.sqlite \
    output_info.sqlite \
    base
```

The database already exists, so the input-preparation phase is skipped automatically (it runs only when `--tabular-file-path` or `--csv-directory-path` is given). An input database older than this FlexTool is migrated first (a frozen one stops the workflow; see [Migrate database schema](#migrate-database-schema)). Phase 2 then runs the model and writes outputs in one pass. Results land in `output_plots/base/` and `output_parquet/base/`.

## Scripts overview

Root-level scripts are backward-compatible wrappers that delegate to modules under `flextool/cli/`. To run the
model, use the `flextool-run` console script:

```bash
# Console script (preferred for model runs)
flextool-run ...

# Root-level script (backward compat)
python run_flextool.py ...

# Module invocation
python -m flextool.cli.cmd_run_flextool ...
```

`flextool-run` runs the engine (`flextool.cli.cmd_run_flextool`) as a child process and writes everything the
engine prints into the run's log, `output_parquet/<scenario>/_run.log`, including the solver's own lines and a
crash dump. It takes the same arguments and exits with the engine's exit code. The other two forms run the engine
in the same process; their `_run.log` holds only FlexTool's own console output.

### Workflow and execution

| Script | CLI module | Purpose |
|---|---|---|
| `execute_flextool_workflow.py` | `flextool.cli.cmd_execute_flextool_workflow` | Unified entry point &mdash; runs the full workflow |
| `run_flextool.py` | `flextool.cli.cmd_run_flextool` (run it with `flextool-run`) | Runs the optimization model and writes outputs |
| `write_outputs.py` | `flextool.cli.cmd_write_outputs` | (Re-)generates plots, parquet, CSV, or Excel from results |
| `scenario_results.py` | `flextool.cli.cmd_scenario_results` | Compares results across multiple scenarios |

### Input preparation

| CLI module | Purpose |
|---|---|
| `flextool.cli.cmd_read_tabular_input` | Replace an input database by a workbook of any FlexTool format (or a folder of 3.x CSV files), at the current data version |
| `flextool.cli.cmd_read_self_describing_tabular_input` | Read self-describing Excel with embedded metadata &rarr; Spine DB |
| `flextool.cli.cmd_read_old_flextool` | Import old FlexTool v2 .xlsm files &rarr; Spine DB |

### Export and maintenance

| Script | CLI module | Purpose |
|---|---|---|
| `migrate_database.py` | `flextool.cli.cmd_migrate_database` | Upgrade DB schema to latest version |
| &mdash; | `flextool.cli.cmd_extensions` (`flextool-extensions`) | Create a new database with a choice of extensions, list and add extensions ([Database extensions](#database-extensions)) |
| &mdash; | `flextool.cli.cmd_export_to_tabular` | Export Spine DB &rarr; Excel (.xlsx) |
| `update_flextool.py` | `flextool.cli.cmd_update_flextool` | Git pull + project migration |
| &mdash; | `flextool.cli.cmd_time_runs` (`flextool-time-runs`) | Time scenario runs phase by phase ([Check that exercises run fast enough](#check-that-exercises-run-fast-enough)) |

### Installed entry points

After `pip install -e .` or `pip install .`, these commands are available directly:

| Command | Entry point |
|---|---|
| `flextool-gui`, `flextool` | `flextool.gui.__main__:main` (the FlexTool window) |
| `flextool-run` | `flextool_run_supervisor:main` (runs `flextool.cli.cmd_run_flextool` as a child process and writes `_run.log`) |
| `flextool-execute-workflow` | `flextool.cli.cmd_execute_flextool_workflow:cli` |
| `flextool-write-outputs` | `flextool.cli.cmd_write_outputs:cli` |
| `flextool-scenario-results` | `flextool.cli.cmd_scenario_results:cli` |
| `flextool-read-tabular-input` | `flextool.cli.cmd_read_tabular_input:main` |
| `flextool-read-self-describing-tabular-input` | `flextool.cli.cmd_read_self_describing_tabular_input:main` |
| `flextool-read-old` | `flextool.cli.cmd_read_old_flextool:cli` |
| `flextool-import-sensitivities` | `flextool.cli.cmd_import_sensitivities:cli` (FlexTool v2 sensitivities into an imported database; `flextool-read-old --master` does both) |
| `flextool-read-matpower` | `flextool.cli.cmd_read_matpower:main` (import a MATPOWER case) |
| `flextool-export-to-tabular` | `flextool.cli.cmd_export_to_tabular:main` |
| `flextool-migrate-database` | `flextool.cli.cmd_migrate_database:main` |
| `flextool-extensions` | `flextool.cli.cmd_extensions:main` (create a new database with core only or a choice of extensions, list and add extensions: [Database extensions](#database-extensions)) |
| `flextool-freeze` | `flextool.cli.cmd_freeze_database:main` |
| `flextool-repair-value-list` | `flextool.cli.cmd_repair_value_list:main` (repair a database that warning W-0490 names: [Repairing a value list](#repairing-a-value-list-w-0490)) |
| `flextool-reset-defaults` | `flextool.cli.cmd_reset_defaults:main` (put a database right that a run stops for its changed defaults: [Resetting changed defaults](#resetting-changed-defaults)) |
| `flextool-flatten-storages` | `flextool.cli.cmd_flatten_storages:main` (convert old storages, a storage node with one connection or with a charging and / or a discharging unit, into built-in storages in a copy of the database: [Converting existing storages](reference/storages.md#converting-existing-storages)) |
| `flextool-project` | `flextool.cli.cmd_project_package:main` |
| `flextool-time-runs` | `flextool.cli.cmd_time_runs:main` |
| `flextool-trust-workspace` | `flextool.cli.cmd_trust_workspace:main` (trust a workspace's or project's solver option files on this computer: [Which option folders are trusted](solvers/index.md#which-option-folders-are-trusted)) |
| `flextool-update` | `flextool.cli.cmd_update_flextool:main` |
| `flextool-assistant` | `flextool_assistant_entry:main` (the read-only tools for AI assistants: [AI assistant](ai_assistant.md)) |

---

## `execute_flextool_workflow.py` &mdash; full workflow

This is the recommended entry point. It orchestrates two phases:

1. **Input preparation** (optional) &mdash; convert tabular data (Excel/ODS/CSV) into a Spine database. Runs only when `--tabular-file-path` or `--csv-directory-path` is given; otherwise the existing input database is used as-is.
2. **Model execution + output write** &mdash; run the FlexTool optimization model and write results in the requested formats. Parquet is always produced; `--write-methods` selects which additional formats (plot, csv, excel, spinedb) to generate alongside.

The two phases are fused because the in-memory `FlexData` + HiGHS solution are gone once the solver exits &mdash; there is no separate standalone "write outputs" step. (Use `python run_flextool.py` followed by `python write_outputs.py --read-parquet-dir ...` if you need to re-render artefacts from a previous run's parquets without re-solving.)

### Usage

```
python execute_flextool_workflow.py INPUT_DB_URL OUTPUT_DB_URL SCENARIO_NAME [options]
```

### Positional arguments

| Argument | Description |
|---|---|
| `INPUT_DB_URL` | Input database URL or file path (e.g. `sqlite:///input.sqlite` or `input.sqlite`) |
| `OUTPUT_DB_URL` | Output database URL for storing result metadata |
| `SCENARIO_NAME` | Name of the scenario to execute |

### Options

| Flag | Description |
|---|---|
| `--tabular-file-path PATH` | Path to Excel/ODS input file (mutually exclusive with `--csv-directory-path`). Triggers Phase 1. |
| `--csv-directory-path PATH` | Path to directory containing CSV input files. Triggers Phase 1. |
| `--write-methods METHOD [...]` | Output formats to generate (default: those of `run_flextool.py`, `plot parquet`, or the settings database's). Choices: `plot`, `parquet`, `excel`, `csv`, `spinedb`. Parquet is the canonical output: the plots, the FlexTool window and the scenario comparison read it. `spinedb` dumps the processed results into a SpineDB using the FlexTool results schema (one Spine alternative per run, named after the scenario, so multiple runs coexist in one file). |
| `--output-subdir DIR` | Subdirectory for output files (default: scenario name) |
| `--output-config PATH` | Path to output configuration YAML (default: bundled `flextool/schemas/default_plots.yaml`); as in `run_flextool.py`, a file that does not exist stops the run |
| `--debug [LEVEL]` | Passed on to the model run: `off` (default), `basic` (bare `--debug`) or `full`; see `--debug` of `run_flextool.py` |
| `--threads N` | Threads for the model run, passed on as its `--threads` (default: the available cores) |

### Input sources

**From an Excel or ODS file:**

```bash
python execute_flextool_workflow.py \
    input.sqlite output_info.sqlite my_scenario \
    --tabular-file-path my_input.xlsx
```

**From a directory of CSV files:**

```bash
python execute_flextool_workflow.py \
    input.sqlite output_info.sqlite my_scenario \
    --csv-directory-path input_data/
```

**From an existing Spine database** (no `--tabular-file-path` / `--csv-directory-path` &rArr; Phase 1 is skipped automatically):

```bash
python execute_flextool_workflow.py \
    sqlite:///input.sqlite output_info.sqlite my_scenario
```

## `run_flextool.py` &mdash; model execution

Runs the FlexTool optimization model directly. This is called internally by `execute_flextool_workflow.py` but can also be used standalone. After solving, it writes outputs and records scenario information in the output database.

### Usage

```
flextool-run INPUT_DB_URL [OUTPUT_DB_URL] [options]
```

`python run_flextool.py` and `python -m flextool.cli.cmd_run_flextool` take the same arguments.

Each run writes two files into its `output_parquet/<subdir>/` folder: `_run_status.json` (running, succeeded,
failed, ...; each solve's outcome; the solver option files used: folder, and a SHA-256 of each; whether the
parquet files there belong to this run) and `_run.log` (the run's
console output). Under `flextool-run`, the GUI, the workflow runner and the calibrator the log also holds the
solver's native output and any crash dump.

### Positional arguments

| Argument | Description |
|---|---|
| `INPUT_DB_URL` | Input database: its path or URL. It can also be the path of a [nodal-db file](how_to/nodal_db.md) (experimental) |
| `OUTPUT_DB_URL` | Output database URL for result metadata (optional) |

### Options

**Run control and I/O paths:**

| Flag | Description |
|---|---|
| `--scenario-name NAME` | Scenario name to execute (if omitted, uses the active DB filter) |
| `--settings-db-url URL` | Settings DB consulted for post-processing defaults |
| `--migrate` | Migrate the input database to the current FlexTool version before the run, if it is older (see [Migrate database schema](#migrate-database-schema)). A frozen database is not migrated: the run stops with exit code 2. Without the flag, an older database is refused. |
| `--write-methods METHOD [...]` | Output formats: `plot`, `parquet`, `excel`, `csv`, `spinedb` (default: `plot parquet`, or the settings database's `output-*` values) |
| `--results-db-url URL` | Target SpineDB for the `spinedb` write-method (default: `<output-location>/results.sqlite`) |
| `--output-config PATH` | Path to output configuration YAML (default: the bundled `flextool/schemas/default_plots.yaml`; a relative `default_plots.yaml` or `templates/default_plots.yaml`, as earlier settings databases have it, also names the bundled file). A file that does not exist stops the run (exit code 1) with its path |
| `--active-configs NAME [...]` | Which plot configuration sets to use (default: `default`) |
| `--plot-rows START END` | First and last row to plot in time series (default: `0 167`) |
| `--output-location DIR` | Override output location path |
| `--output-subdir NAME` | Subdirectory under `output_parquet/` etc. (default: scenario name). With an Output-info database (the second positional argument) the run's record there is named after this folder (a `scenario` entity, its `output_location` in the scenario's alternative), where `write_outputs.py --output-locations-db-url` and `scenario_results.py` find the run's results; runs of one scenario into different folders keep a record each. |
| `--flextool-location PATH` | Spine Toolbox shim: directs outputs to the FlexTool repo root rather than the work directory |
| `--work-folder DIR` | Working directory for intermediate files (default: CWD). Enables parallel scenario execution by isolating each run |
| `--only-first-file-per-plot` | Only produce the first file for each plot (quick overview mode) |
| `--write-plot-data` | Also write the data drawn in each plot as a CSV file next to it (same name, `.csv`); see [Results](results.md#plotted-data-as-csv) |
| `--input-source-file PATH` | The file the input database was made from (e.g. an Excel file), recorded in `_run_status.json` |
| `--run-launcher NAME` | Who started the run, recorded in `_run_status.json` (default `direct`; `flextool-run` adds `flextool-run` unless one is given) |

**Debug and diagnostics:**

| Flag | Description |
|---|---|
| `--debug [LEVEL]` | `off` (default): user-facing messages only. `basic` (bare `--debug`): DEBUG log level and a memory checkpoint trace. `full`: `basic` plus tracemalloc-backed memory diagnostics, `solve_data/memory_diagnostics.csv`; it slows allocation-heavy phases 2-5 times |
| `--csv-dump` | Preserve cascade debug artefacts on disk: `input/`, `solve_data/`, `cross_solve/`, and `output_raw/` with the results of every solve or roll, one parquet file per table and solve (`<table>__<solve>.parquet`). Off by default (these directories are normally cleaned up after the run). A run that fails without it leaves the results of its finished solves in one file, `output_raw/rolls.arrows`, which only FlexTool reads; repeat the run with `--csv-dump` to look at them |

**Scaling and solver tuning:**

Each of these flags has an environment-variable twin for runs without a command line (Spine Toolbox, a
script); a given flag wins over the variable, and the variable over the solve's database value. See
[Environment variables](env_vars.md). `flextool-run` passes them to the engine unchanged.

| Flag | Description |
|---|---|
| `--scaling {off,solver_only,basic,full}` | FlexTool autoscaler strategy (see [scaling.md](dev/scaling.md)). `off` disables all scaling including HiGHS' internal equilibration; `solver_only` keeps only HiGHS' default matrix scaling; `basic` adds FlexTool's Layer-1 range detection and Layer-3 `user_*_scale` recommendation without LP mutation; `full` (default) adds Layer-2 semantic per-type column/row/cost scaling. Env fallback: `FLEXTOOL_SCALING` |
| `--scaling-guard {error,warn,off}` | What to do when a solve's limits and bounds span more than the solver enforces accurately after FlexTool's scaling (more than 17 decades for HiGHS): `error` (default) stops before the solve with a message naming the largest and smallest values; `warn` shows a coded warning (the full message in the run log `_run.log`) and solves; `off` does not check. Spreads above 13 decades and cost / coefficient problems only warn, and so does everything for a commercial solver. See [The scaling guard](dev/scaling.md#the-scaling-guard). Env fallback: `FLEXTOOL_SCALING_GUARD` |
| `--user-bound-scale N` | Pin HiGHS' `user_bound_scale` exponent (multiplies all column bounds and RHS by `2**N`). Use the value HiGHS suggests in its scaling warning; clamped to `[-10, 0]` (with a warning). Overrides the Layer-3 auto-pick and `user_bound_scale` in `highs.opt` / `solver_arguments`. Env fallback: `FLEXTOOL_USER_BOUND_SCALE` |
| `--presolve {on,off,choose}` | HiGHS `presolve` override. Default keeps the determinism-pinned `on`; `off` disables presolve (slower but useful for memory or numerical diagnostics). Env fallback: `FLEXTOOL_HIGHS_PRESOLVE` |
| `--threads N` | Threads for one FlexTool run: FlexTool's data processing and the solver. FlexTool's own processing (polars) uses at most N and at most 8 (`POLARS_MAX_THREADS` sets another limit below N); the solver gets N threads (HiGHS `threads=N` with its parallel simplex off; Gurobi, CPLEX, Xpress and COPT their thread count, over the option file and `solver_arguments`, with one printed line when a different value is replaced); a Benders solve runs at most N region solves at once. Default: the available cores, with the solvers' own thread settings and Benders as before; a run that Spine Toolbox starts (the `cmd_run_flextool.py` file run as a script) defaults to 1 thread for all of it, since Toolbox runs its tools in parallel. When you run several FlexTool runs at once (for example an AI agent or a script starting them in parallel), give each about cores / runs, e.g. `flextool-run input.sqlite --scenario-name base --threads 4`. Env fallback: `FLEXTOOL_THREADS` |
| `--highs-threads N` | Number of HiGHS solver threads (default `1`). Values >1 enable HiGHS parallel mode and trade determinism for wall-clock speedup; at most `--threads` when that is given. Env fallback: `FLEXTOOL_HIGHS_THREADS` |
| `--solver-time-limit SECONDS` | Time limit of each solve, on every solver (HiGHS `time_limit`, Gurobi `TimeLimit`, CPLEX `timelimit`, Xpress `MAXTIME`, COPT `TimeLimit`), a positive number (default: none; 0 or a negative value is ignored with a warning). Wins over a time limit in the solve's `solver_arguments` and in the solver's option file. A MIP stopped at the limit keeps its solution with a warning; an LP, or a solve without a solution, stops the run (see [Time and other limits](solvers/index.md#time-and-other-limits)). Env fallback: `FLEXTOOL_SOLVER_TIME_LIMIT` (`FLEXTOOL_HIGHS_TIME_LIMIT`: HiGHS only) |
| `--solver-mip-gap GAP` | MIP relative gap for every solve of the run, on every solver (HiGHS `mip_rel_gap`, Gurobi `MIPGap`, CPLEX `mip tolerances mipgap`, Xpress `MIPRELSTOP`, COPT `RelGap`). Unset: each solve's `solver_mip_gap`, else the gap in the solver's option file. Env fallback: `FLEXTOOL_SOLVER_MIP_GAP` (`FLEXTOOL_HIGHS_MIP_GAP`: HiGHS only) |
| `--solver-config-dir PATH` | A folder of the solver option files (`highs.opt`, `gurobi.opt`, ...); repeat the flag for several folders, highest first: each solver's file comes from the first folder that has it, else FlexTool's default, and only the folders given are read. Unset: `solver_config/` next to the input database; for a GUI project database the project's `solver_config/`, then the workspace's, file by file; then the Spine Toolbox project folder (`--project-folder-file`), then the current folder; FlexTool's defaults with a warning when none has an option file. The run header's `Solver config:` line names the folder of each file; the run copies the files to `<work folder>/solve_data/solver_config/` (see [Where the option files come from](solvers/index.md#where-the-option-files-come-from)). The files of a folder named here are trusted; a folder found by itself is trusted only in a workspace or project this computer set up ([Which option folders are trusted](solvers/index.md#which-option-folders-are-trusted)). Env fallback: `FLEXTOOL_SOLVER_CONFIG_DIR` (several folders separated by `:`, on Windows `;`) |
| `--workspace-solver-config-dir PATH` | A solver option folder the launcher found, as the FlexTool window passes them (the project's `solver_config/` when it has one, then the workspace's); repeat for several, highest first. Read file by file like `--solver-config-dir`, but each folder's files are trusted only when its workspace or project is one this computer set up. Given with `--solver-config-dir` or `FLEXTOOL_SOLVER_CONFIG_DIR`, these folders come first. No environment variable |
| `--solver-log-level {silent,normal,verbose}` | Solver log output (default `normal`); `silent` also hides a commercial solver's log (still saved as `solve_data/subprocess/<solve>.log`); `verbose` is HiGHS only. Env fallback: `FLEXTOOL_SOLVER_LOG_LEVEL` |
| `--save-memory` | Opt-in peak-RSS reduction: after the LP matrix is built, drop polar-high's polars/numpy source, write the LP to a temp MPS file, and solve it in a separate HiGHS subprocess (via `cmd_solve_mps`) so the solver's working set lives outside the FlexTool address space. Frees ~5-10 GB on large models at ~30-60 s of file I/O per sub-solve. Also disables warm-LP reuse across cascade iterations. See [architecture.md](dev/architecture.md). Env fallback: `FLEXTOOL_SAVE_MEMORY=1` |
| `--warm-start` | Reuse a cached HiGHS basis for solves of the same model structure, in-process and with `--save-memory` (Benders solves excepted); any mismatch falls back to a cold solve. Env fallback: `FLEXTOOL_WARM_START=1` |
| `--basis-cache-dir PATH` | Folder of the `--warm-start` basis cache (default `<work folder>/basis_cache`); share one folder to reuse bases between runs. Env fallback: `FLEXTOOL_BASIS_CACHE_DIR` |
| `--benders-workers N` | Threads for the region solves of a Benders solve (default, or `0`: the number of regions, at most cores minus one). Env fallback: `FLEXTOOL_BENDERS_WORKERS` |
| `--benders-final-solve {on,off}` | After a Benders solve, solve the whole model once with the Benders investments fixed (default `on`); that solve writes every result table of the Benders solve, its investment marginal values included, and hands the full results on to the next solve. `off` skips it, for a model whose undecomposed LP does not fit in memory: the Benders solve then writes only its investments, their costs and its objective (the dispatch comes from the solves after it), or no result tables when it is the last solve. Env fallback: `FLEXTOOL_BENDERS_FINAL_SOLVE` |

**Decomposition (Benders):**

Benders decomposition is selected **per solve from the database**, not
via a CLI flag: set `solve.decomposition = benders` (plus the optional
`solve.benders_max_iter` / `benders_tolerance` knobs) and declare at
least two `group.decomposition_method = benders_regional` region groups in
the scenario (the value layers over the scenario's alternatives like any
other parameter, so a scenario can switch a region off with `none`).
A single chain can mix schemes. See
[decomposition.md](dev/decomposition.md). The CLI flags of a Benders solve
are `--benders-workers` and `--benders-final-solve` above.

### Example

```bash
flextool-run \
    sqlite:///templates/examples.sqlite \
    sqlite:///output_info.sqlite \
    --scenario-name base
```

Return codes: `0` = success, `1` = the run stopped before its results (an infeasible or unbounded model, an error in the input or a solve, or an unexpected error), `2` = a frozen database (`--migrate`), `3` = the solves finished but writing the results failed (the log says "The solves finished, but writing the results failed" and the error), `5` = the results are complete, but the output database (`OUTPUT_DB_URL`) could not be updated (the log says "The results are complete in ..., but the Output-info database ... could not be updated" and why; the run record says the run succeeded, so its results are offered as usual).

## `write_outputs.py` &mdash; output generation

Generates plots, parquet files, CSV, or Excel outputs from existing model results. Useful for re-plotting with different settings without re-running the model.

### Usage

```
python write_outputs.py [options]
```

All arguments are optional. When run from the terminal, you typically provide `--scenario-name`.

### Key options

| Flag | Description |
|---|---|
| `--scenario-name NAME` | Scenario whose run has parquet results (when re-plotting a single scenario from the terminal) |
| `--output-locations-db-url URL` | Output-locations DB holding paths of existing outputs (re-plotting from Toolbox): each run of a scenario is a `scenario` entity named after its result folder, with its `output_location` in the scenario's alternative |
| `--settings-db-url URL` | Settings DB consulted for unset parameters |
| `--read-parquet-dir DIR` | The result folder to read, `<output location>/output_parquet/<folder>`: it gives the output location and the folder. With `--output-location` or `--subdir` as well, they must name the same folder; a folder not inside an `output_parquet/` folder is refused |
| `--config-path PATH` | Output configuration YAML (default: the bundled `flextool/schemas/default_plots.yaml`); a file that does not exist stops the command with its path |
| `--active-configs NAME [...]` | Which plot configuration sets to use (default: `default`) |
| `--write-methods METHOD [...]` | Output formats: `plot`, `parquet`, `excel`, `csv`, `spinedb` (default: `plot parquet`, or the settings database's) |
| `--results-db-url URL` | Target SpineDB for the `spinedb` write-method (default: `<output-location>/results.sqlite`). Note: `spinedb` needs the native solve path, so it is skipped (with a warning) when re-rendering via `--read-parquet-dir`. |
| `--plot-rows START END` | First and last row to plot in time series (default: `0 167`) |
| `--subdir DIR` | The result folder under `output_parquet/` (and the other output folders) (default: scenario name) |
| `--output-location DIR` | The folder that holds `output_parquet/` and the other output folders (default: the current folder); overridden by `--output-locations-db-url` |
| `--plot-file-format {png,svg}` | File format for plots (default: `png`) |
| `--only-first-file-per-plot` | Only produce the first file for each plot (quick overview mode) |
| `--write-plot-data` | Also write the data drawn in each plot as a CSV file next to it (same name, `.csv`); see [Results](results.md#plotted-data-as-csv) |
| `--single-result KEY CSV_NAME PLOT_NAME PLOT_TYPE SUBPLOTS_PER_ROW LEGEND_POSITION` | Process a single result (overrides `--config-path`). Use `"null"` for None values |
| `--debug` | Enable debug output |

### Examples

**Re-plot a run's results** (`output_parquet/base/` in the current folder):

```bash
python write_outputs.py --scenario-name base
```

**Re-plot from a result folder elsewhere** (the plots go to that project's `output_plots/base_2/`):

```bash
python write_outputs.py \
    --scenario-name base \
    --read-parquet-dir ../other_project/output_parquet/base_2
```

**Generate only Excel output:**

```bash
python write_outputs.py \
    --scenario-name base \
    --write-methods excel
```

**Plot a different time range (rows 0 to 500):**

```bash
python write_outputs.py \
    --scenario-name base \
    --plot-rows 0 500
```

## `scenario_results.py` &mdash; cross-scenario comparison

Reads results from multiple scenarios and generates comparison plots and optional spreadsheets.

### Usage

```
python scenario_results.py [DB_URL] [options]
```

### Options

| Flag | Description |
|---|---|
| `--parquet-base-dir DIR` | Base directory containing per-scenario parquet subdirectories (instead of `DB_URL`; needs `--alternatives`) |
| `--parquet-subdir DIR` | The parquet folder of each result location (default: `output_parquet`) |
| `--settings-db-url URL` | Settings database that fills in the options not given on the command line |
| `--alternatives NAME [...]` | Specify scenario/alternative names manually |
| `--dispatch-plots` | Generate dispatch area plots for nodes and node groups |
| `--write-to-xlsx` | Write combined results to Excel file |
| `--write-dispatch-xlsx` | Write dispatch data to Excel in the plot directory |
| `--output-config-path PATH` | Plot configuration YAML (default: the bundled `flextool/schemas/default_plots.yaml`, which also holds the comparison plots); a file that does not exist stops the comparison (exit code 1) with its path |
| `--active-configs NAME [...]` | Which plot configuration sets to use (default: `default`) |
| `--plot-rows START END` | First and last row to plot in time series (default: `0 167`) |
| `--plot-dir DIR` | Directory for comparison plots (default: `output_plot_comparisons/` of the project when the compared results share one, else of the current folder) |
| `--excel-dir DIR` | Directory for comparison Excel files (default: the `--plot-dir`) |
| `--plot-file-format FORMAT` | File format for plots: `png` or `svg` |
| `--shared-legend` | Use shared legend across subplots |
| `--only-first-file-per-plot` | Only produce the first file for each plot |
| `--write-plot-data` | Also write the data drawn in each plot, dispatch plots included, as a CSV file next to it; see [Results](results.md#plotted-data-as-csv) |
| `--comparison-parquet-dir DIR` | Also write the combined comparison parquet files here (the result viewer's comparison mode reads them) |
| `--debug [LEVEL]` | `off` (default); any other level also draws dispatch plots for every node, not only the node groups |

### Examples

**Generate dispatch plots for specific alternatives:**

```bash
python scenario_results.py sqlite:///output_info.sqlite \
    --dispatch-plots --alternatives base high_RE
```

**Compare scenarios from parquet directories (without output DB):**

```bash
python -m flextool.cli.cmd_scenario_results \
    --parquet-base-dir output_parquet \
    --alternatives base network_all_tech \
    --dispatch-plots --write-to-xlsx
```

---

## Input preparation commands

These commands convert tabular input data into a Spine database. They are called automatically by `execute_flextool_workflow.py` and by the GUI, but can also be run manually.

### Import self-describing Excel

The self-describing format embeds metadata (entity classes, parameter names, data types) directly in the Excel sheet headers. This is the recommended input format.

```bash
python -m flextool.cli.cmd_read_self_describing_tabular_input \
    my_input.xlsx sqlite:///input.sqlite
```

| Argument | Description |
|---|---|
| `xlsx_path` | Path to the self-describing Excel file |
| `target_db_url` | Target database URL |
| `--keep-entities` | Keep existing entities during purge (default: purge all) |
| `--no-purge` | Do not purge existing data before importing: a value that the database has is kept |
| `--skip-refused` | When the database refuses some items of the workbook, write the rest without asking |

The workbook must be at the data version of the database: otherwise the command changes nothing and says what to do
(`flextool-read-tabular-input`, below, takes a workbook of any version).
A sheet that is not a FlexTool sheet (a calculation sheet of your own, say) is left out and named in one line of the
log.  When the database refuses some items, they are listed with their cells, and in a terminal the command asks whether to
write the rest.  Without a yes, and where it cannot ask, nothing is written and it exits with status 3 (see
[Excel interface](excel_interface.md#from-the-terminal)).

### Import a workbook of any format

`flextool-read-tabular-input` replaces the data of an input database by a workbook, as the FlexTool window converts
one: it reads a self-describing workbook of any version, a FlexTool 3.x specification workbook (or a folder of its
CSV files) and a FlexTool 2.x `.xlsm`, builds the database from the matching template, migrates it to the current
data version and only then puts it in place of the target (a missing target is created; after a failed step the
target is unchanged; a frozen target is refused).  When the database refuses
items of a self-describing workbook, the command lists them and asks in a terminal whether to write the rest; elsewhere it exits with
status 3, unless `--skip-refused` is given.  In FlexTool 3.x and 2.x inputs a value that cannot be imported is a failed step.  Spine Toolbox's **Read input spreadsheet** step and `flextool-execute-workflow
--tabular-file-path` run it.

```bash
python -m flextool.cli.cmd_read_tabular_input \
    sqlite:///input.sqlite \
    --tabular-file-path my_input.xlsx
```

| Argument | Description |
|---|---|
| `target_db_url` | The input database (a local sqlite file) |
| `--tabular-file-path PATH` | A FlexTool workbook (xlsx, ods, or a FlexTool 2.x xlsm) |
| `--csv-directory-path PATH` | A folder of input CSV files in the FlexTool 3.x format |
| `--skip-refused` | When the database refuses some items of a self-describing workbook, write the rest without asking |
| `--migration-follows` | For the FlexTool window: the target is a prepared v25 database that the caller migrates after; only the 3.x specification reader runs |

### Import old FlexTool v2 files

Converts an old-format FlexTool 2 input data file (`.xlsm`, 18 fixed sheets) to a new FlexTool database. With `--master`, the sensitivities of the FlexTool 2 master workbook (the one with the run buttons and the `Sensitivity definitions` sheet) are imported in the same run, as alternatives and scenarios on top of `base`.

```bash
python -m flextool.cli.cmd_read_old_flextool \
    InputData/old_model.xlsm sqlite:///input.sqlite \
    --master flexTool.xlsm
```

| Argument | Description |
|---|---|
| `xlsm_path` | Path to the FlexTool 2 input data file (one of the master workbook's `InputData/*.xlsm`) |
| `target_db_url` | Target database URL. A new file is created. An existing FlexTool database is accepted only at version 56 (see below) |
| `--master PATH` | FlexTool 2 master workbook: import its sensitivities too |
| `--alternative-name NAME` | Name for the alternative (default: `base`) |
| `--no-purge` | Do not purge existing data before importing |
| `--no-migrate` | Leave the database at version 56 instead of migrating it |
| `--strict` | Stop with an error, and leave no database, when a value cannot be written (default: list it in the report and exit with status 1) |
| `--verbose`, `-v` | Debug logging |

The importer writes the data at a fixed database version (56) and then migrates the database to the current version. The sensitivities are written before the migration, so give `--master` in the same command. A database that is already at another version is refused: writing version-56 data into it would lose every value whose name or meaning changed since. So is a database that has data but is not a FlexTool database. `flextool.cli.cmd_import_sensitivities MASTER BASE.xlsm sqlite:///db.sqlite` adds sensitivities later only to a database left at version 56 with `--no-migrate`; migrate it afterwards with `flextool-migrate-database db.sqlite`. Giving the master workbook as the input file stops with a message that names the right files. A database the command migrates carries no behaviour-change notices: they describe changes between FlexTool 4 versions, which an imported FlexTool 2 model never ran on. A database left at version 56 with `--no-migrate` and migrated later with `flextool-migrate-database` does carry them; they can be ignored for an imported FlexTool 2 model.

**Import report.** The run ends with a report written for a reader who is not a modeller: what was written, every value the database refused, and, grouped by topic (time and costs, units, nodes and connections, sensitivities), every FlexTool 2 input that was not carried over or works differently in FlexTool 4, with the entities that use it and what to do. Check it before using the model. The inputs it lists:

| FlexTool 2 input | What differs |
|---|---|
| master `time_in_years` that differs (by more than 1 %) from the hours the time series covers / 8760 | FlexTool 2 scales the operating costs by the time the series *represents* (`time_in_years`); FlexTool 4 scales them by the hours the time steps cover, to a full year, and has no input to change that. The ratio of operating to investment costs then differs by the factor the line gives (e.g. 365 for 24 one-hour steps with `time_in_years` = 1), and so do the investments. Listed first. To keep FlexTool 2's balance, multiply the investment and fixed costs by that factor. |
| cf and inflow series with steps not in use | FlexTool 2 scales each series so that its mean over the steps in use equals its mean over the whole series (separately for the investment and the dispatch run); FlexTool 4 uses the values as they are. The line gives the factor. |
| unit_type `availability` < 1 | In FlexTool 2 it enters only the capacity margin; it does not reduce generation. In FlexTool 4 `availability` limits generation and derates the unit in the capacity margin together, so it is not imported: generation is as in FlexTool 2, and in a capacity margin the units count with their full capacity. |
| master `curtailment_penalty` | FlexTool 4 has no curtailment cost. |
| master `reserve_duration` | FlexTool 4 has `reserve__upDown__group.reserve_duration`, which the version-56 importer cannot write. Set it after the import. |
| unit_type `conversion eff` | The output / input ratio of a unit that takes its input from a node (e.g. a heat pump COP). Set the unit's `efficiency` to it, where the unit has no efficiency time series. |
| units `use min online` (with its `ts_unit` `min_online`) | FlexTool 4 has no time-series floor on the online capacity. The series of a unit whose flag is 0 is not listed: FlexTool 2 ignores it too. |
| units `fueluse increase eq x output2` | FlexTool 2's fuel-use equation adds this fuel only when output2 is on the unit's own output node, so in a normal workbook it adds nothing in FlexTool 2 either; the import ignores it. |
| gridNode `import (MWh)` | The import series is not added to the node. |
| a generation-limit flag on a storage unit | Not carried over (the unit becomes a charger and a discharger). |
| a formula cell without a stored value (a workbook saved without Excel calculating it, e.g. written by a script) | Read as empty; the report names each cell and its formula. Open and save the workbook in Excel, then import again. FlexTool 2's own `annuity` formula (of the row's `interest` and `lifetime`) and the `ts_time` time jump columns are not listed: the import does not need their values. |
| any other non-zero column the importer does not read | Listed with a note to check whether it matters. |

Sensitivity overrides that the sensitivity import does not translate are listed too, with their scenario (alternative), where the value can be set by hand.

**Must-run and generation limits.** In FlexTool 2, the `units` flags `fix unit generation`, `use min generation` and `use max generation` use the `ts_unit` series `fix_generation`, `min_generation` and `max_generation` of the same grid / node / unit: the share (0-1) of the unit's capacity it must generate, at least or at most. Each becomes a FlexTool 4 profile `<unit>_<series>` (a time series) and a `unit__node__profile` (unit, output node, profile) with `profile_method` `fixed`, `lower_limit` or `upper_limit`. The limit is on the primary output only; an output2 follows through the CHP constraints. A flag of 0 ignores the series, as in FlexTool 2. The report lists a flag without its series, a `use max generation` on a unit with a cf profile (FlexTool 2 ignores it there) and a flag on a conversion unit (FlexTool 2 bounds its input flow). FlexTool 2's `max_generation` also caps the online capacity of a unit with online variables; the FlexTool 4 profile caps only the generation, so the minimum load and start-ups of such a unit can differ a little where the series is below 1 (the report notes these units).

**CHP (output2).** FlexTool 2's output2 (e.g. the heat of a CHP unit) uses no fuel and is outside the unit's capacity, minimum load and ramp limits; it is tied to the primary output only by the `output2 eq / gt / lt` rows and `output2_max_capacity_ratio`. In FlexTool 4 the output2 edge gets `conversion_flow_coeff` 0 (out of the conversion equation and of the capacity limits), and each FlexTool 2 row becomes a user `constraint` `<unit>_eq`, `_gt`, `_lt` or `_output2_max`: output2 − coeff × output1 {=, ≥, ≤} constant × capacity, where the capacity is the unit's capacity in service in each solve: `constraint_cumulative_pre_built_capacity_coeff` (existing capacity, including what an earlier solve invested) plus `constraint_invested_capacity_coeff` (what the solve invests), both on the unit. So an invested CHP keeps its output2 in the dispatch solve that follows the investment solve. In older workbooks, which have the column `output2 max capacity (MW)` in place of `output2 max capacity ratio`, the eq / gt / lt constants are MW: the rows are output2 − coeff × output1 {=, ≥, ≤} constant, with no capacity term, `output2 max capacity (MW)` becomes a plain upper limit in MW, and the report says the constants were read as MW. The report also lists an output2 without any row: its output2 is free (no fuel, no limit), as in FlexTool 2.

**Capacity.** In FlexTool 2, `invested capacity (MW)` and `invested storage (MWh)` are capacity already built: they count in every capacity limit, in every mode, and are not part of the investment decision. So `existing` is `capacity (MW)` + `invested capacity (MW)` (units, chargers and dischargers, connections; for a connection the larger direction) and `storage (MWh)` + `invested storage (MWh)` (storage nodes). `max invest (MW)` / `max invest (MWh)` is the investment limit (`invest_max_total`). A sensitivity of either column changes the sum. FlexTool 2 also adds the investment annuity of the invested capacity to its total cost as a fixed amount; FlexTool 4 does not, so the report lists these entities (those with an investment cost, also when a sensitivity gives the capacity). The `fixed kW/kWh ratio` ties the invested MW to the invested MWh (MW = ratio × MWh), as in FlexTool 2; when only one `max invest` is given, the other is derived through the ratio, as FlexTool 2 does. A storage node stays a storage while it has capacity or can invest in it; a sensitivity that leaves it neither (e.g. `invested storage (MWh)` and `max invest (MWh)` 0, no `storage (MWh)`) makes it a balance node.

**Time steps.** The steps with `in_use` 1 on the `ts_time` sheet form the dispatch timeset, those with `in_use_invest` 1 the investment timeset (as FlexTool 2's model). A workbook whose solves have no step in use is refused with a message, before any database is written: FlexTool 2 would solve nothing either. (A FlexTool 2 master workbook can take `ts_time` from its time series folder, `ts/<input file name>/ts_time.csv`; the importer reads only the workbook, so copy the column into it.)

**Storage start and finish.** A non-zero `storage start` / `storage finish` fixes the first / last storage state at that share of the storage capacity (`storage_start_end_method` `fix_start`, `fix_end` or `fix_start_end`); 0 or empty fixes nothing (`fix_nothing`). The storage state wraps from the last step to the first (`bind_within_solve`), except when both are set (`bind_forward_only`), as in FlexTool 2.

**Online variables and minimum load.** With `use online` 1, a unit with a `min load`, a `startup cost` or a min up / down time gets online variables, as in FlexTool 2: `startup_method` linear, its `min_load` and `startup_cost`, and `minimum_time_method` for its times. Its `conversion_method` is `min_load_efficiency` (with `efficiency_at_min_load`) when `eff at min load` is set and differs from `efficiency`, else `constant_efficiency`; the minimum load applies either way. With `use online` 0 FlexTool 2 has no online variables and ignores `eff at min load`, and so does the import (min up / down times are kept with `minimum_time_method` none). A storage unit gets these on its discharger. FlexTool 2 leaves online variables, minimum load, start-ups and reserves out of its investment run; FlexTool 4 keeps them in the investment solve too, so the investments take them into account (the report names the units and reserves). A sensitivity of `use online` or of a unit type's `min load`, `eff at min load`, `efficiency`, `startup cost`, `min uptime (h)` or `min downtime (h)` sets the unit's online parameters for that scenario in the same way. So does a `min load` or `efficiency` sensitivity on the `units` sheet, which FlexTool 2 ignored (it reads them only from `unit_type`); the report lists these.

**Storage units.** A unit with `eff charge` becomes a charger (grid to a storage node), the storage node and a discharger (storage node to grid). The upgrade to the current data version makes each storage node a *node_is_the_storage* storage of the same name (the storage size moves to its `unit_size_energy` and `number_of_existing_storages`); `flextool-flatten-storages` can then convert a charger and discharger pair into a built-in storage when the two are one flow capacity with one efficiency (see [Storages](reference/storages.md#converting-existing-storages)). FlexTool 2 limits the charge from the grid to the unit's capacity; a FlexTool 4 unit's capacity is on its output side, so the charger's output gets `max_share_of_capacity` = `eff charge`, below or above 1 (the grid-side charge is then at most the capacity, and so is its ramp). The `fixed cost/kW/year` goes to the discharger, which has the unit's capacity and investment. Only a storage with an inflow series may spill (`penalty_down` 0), as in FlexTool 2; other storage nodes get the loss of load penalty.

**Unit groups.** A unitGroup becomes a group with its units (`group__unit`); its `max invest MW` / `min invest MW` become the group's `invest_max_total` / `invest_min_total` (`invest_method` *invest_total*; FlexTool 2's empty or 0 maximum is `inf`). A storage unit counts once, by its discharger (the charger invests the same). The `max invest MWh` / `min invest MWh` go to a group `<unitGroup>_storage` with the storage nodes of the unitGroup's storage units and reservoirs (inflow units with a storage), since a FlexTool 4 group has one limit for its units and storages alike; the group is made for every unitGroup with such a unit (without limits it limits nothing), so that a sensitivity can set them. A member without its own `max invest (MW)` (or `(MWh)`, for its storage) has no limit of its own when the unitGroup has that maximum (`invest_max_total` `inf`; the group bounds it), as in FlexTool 2; without a group maximum it does not invest. The report lists MWh limits of a unitGroup without a unit with a storage, and those that a group of the workbook with the name `<unitGroup>_storage` keeps out.

**Node-level capacity margin and non-synchronous share.** A gridNode `capacity margin (MW)` or `non synchronous share` goes to a group `<node>_group` with that one node (FlexTool 2's node equations are its nodeGroup equations over one node), with the same settings as a nodeGroup's. If the workbook already has a grid or nodeGroup of that name, the report says the values were not carried over. A gridNode sensitivity of either goes to that group; for a node without a value in the workbook it is reported.

---

## Export and maintenance commands

### Export database to Excel

Exports a Spine database back to Excel (.xlsx) in self-describing format.

```bash
python -m flextool.cli.cmd_export_to_tabular \
    sqlite:///input.sqlite output.xlsx
```

| Argument | Description |
|---|---|
| `db_url` | URL to FlexTool input database |
| `output_path` | Output Excel file path (.xlsx) |
| `--include-advanced` | Include advanced sheets (solve sequences, stochastic data) |

### Migrate database schema

Upgrades a database to the latest FlexTool schema version using the templates bundled under `flextool/schemas/`.
A database newer than this FlexTool, or one whose data version (`model.version`) cannot be read, is not changed: the
command says so and exits with code 1.

```bash
flextool-migrate-database input.sqlite
# or: python -m flextool.cli.cmd_migrate_database input.sqlite
```

| Argument | Description |
|---|---|
| `filepath` | Path to the database file (absolute, or relative to the current folder) |
| `--copy-to PATH` | Copy the database to `PATH` and migrate the copy; the original is not changed. For a frozen database. |
| `--allow-migrate-frozen` | Migrate a frozen database in place; its frozen marker is kept with the new version. |
| `--new-database` | For a database a program has just built from another file (FlexTool's window uses it after importing an Excel file): no safety copy and no kept copy of the old version. A failure leaves the database half migrated, to be built again. |

The command prints each step as it starts ("Migrating from data version 84 to 85") and the notes of the steps that
change or remove values.

A migration is all or nothing. Before the first step it copies the database to `<database>.premigration.bak` in the same folder, so that folder needs free space as large as the database (without it the database is not migrated, and the message says so). When a step fails or the migration is cancelled (Ctrl+C), that copy is moved back over the database in one rename, so the database is exactly as it was; after a completed migration the copy is deleted. The same holds for `flextool-run --migrate`, `execute_flextool_workflow.py`, `flextool-update` and the FlexTool window. Only a migration that is killed outright, or a restore that fails, leaves the copy: the console names it and says how to put it back (close the programs that use the database, move the database and, if they are there, `<database>-journal` and `<database>-wal` to another folder, and rename the `.premigration.bak` file to the database's name). The copy has this name only when it is complete; a migration that is killed while it writes the copy leaves the database as it was, and the next one goes on. The next migration of that database refuses to start while the copy is there (the commands exit with code 1), names the copy and when it was made, and says how to go on, so the original is never overwritten: put the copy back as above, or delete it once the database is known to be good. A database already at the current version has nothing to migrate and is not held up by a leftover copy. On Windows, when another program holds the database open, the copy is written over it instead of renamed (the console says so); so it is for a database with several hard links, on every system.

Another program can save in the database while it is migrated, for example Spine DB Editor. After a completed migration those changes are in it. When the migration does not complete, they would be lost with the restore: then neither file is replaced, and the message says what each holds (the database is half migrated and has the changes, the `.premigration.bak` file is the whole database from before, without them) and what to do. The same holds when another program is writing just then, and when another file has taken the name of the database meanwhile (a program that synchronises files can do that). When FlexTool had saved nothing in the database yet, it is not half migrated: it stays as it is, with the changes of the other program, and the copy is deleted. If another program keeps the database locked so long that FlexTool cannot see who has saved in it, both files stay, and the message says that the database may be half migrated and how to go on without losing either. A database in SQLite's WAL mode that another program has open is not migrated, nor copied with `--copy-to`, while changes are only in `<database>-wal`: close the program first.

When the database is a symbolic link, the file behind it is migrated and the link stays as it is. The copy from before the migration is then beside that file, not beside the link, and the messages name it with its whole path. A database that you may not write, or whose folder you may not write, is not migrated, and the message says which of the two it is.

The model run (`flextool-run`, `run_flextool.py`, `python -m flextool.cli.cmd_run_flextool`) does not run a database that is not at the current FlexTool version: it stops with a message naming this command. With `--migrate` it migrates the database first, the same way as this command: a frozen database is not migrated, and the run stops with the frozen message and exit code 2. Runs started at the same time with `--migrate` on one database migrate it once: the migration holds a lock on `<database>.migrate.lock` next to the database (the file is removed when the migration ends; the FlexTool window also removes one left by a crash or by FlexTool 4.7 and older when no one holds it), and the other runs print "Waiting for another migration of <database> ...", wait for it and then find the database current. Every in-place migration takes this lock: this command, the Toolbox **Migrate database** tool, the FlexTool window's refresh, `--migrate` and `execute_flextool_workflow.py`. A database that is already current does not wait for the lock and gets no lock file. On Windows a run waits for the lock at most 10 minutes (set `FLEXTOOL_MIGRATION_LOCK_TIMEOUT` to a number of seconds to change it; it is not read on Linux or macOS) and then stops with a message naming the lock file. A file system without file locks (some network mounts) stops the migration with a message: copy the database to a local folder. On a network folder that several machines share, the lock may only coordinate runs on one machine (CIFS, NFS mounted with `local_lock`): start the migration from one machine first. The settings databases (`--settings-db-url`, the output database) are not migrated. `execute_flextool_workflow.py` migrates the input database before it runs the model, the FlexTool window migrates its input sources when it refreshes them, and the Spine Toolbox workflow runs its **Migrate database** tool before FlexTool.

A frozen database older than this FlexTool (or at the current version but with an older SpineDB schema) is refused with exit code 2 and a message naming the two options: `--copy-to NEW.sqlite` migrates a copy (the copy is not frozen; it records the label, the old version and the SHA-256 of the frozen file it was made from) and `--allow-migrate-frozen` migrates the frozen file itself. A frozen database that is already current, or newer than this FlexTool, is left unchanged, also with `--allow-migrate-frozen`. If FlexTool cannot read the file to check for the marker (another program holds a lock on it), it does not migrate it and says so. `flextool-update` skips frozen databases older than this FlexTool and lists them (a newer database is listed as not migrated), and `execute_flextool_workflow.py` stops on one.

### Database extensions

Some parts of the data structure are extensions: a database has them only when it uses them, so that it lists fewer
classes and parameters. A database without an extension runs as a database with it in which none of its parameters
has a value. The extensions:

| Extension | What it holds |
|---|---|
| `user_constraints` | The `constraint` class with its parameters, and every `constraint_*_coeff` parameter of units, connections, storages and their flows |
| `reserves` | The `reserve` and `upDown` classes, the `reserve__upDown__group`, `reserve__upDown__unit__node`, `reserve__upDown__connection__node` and `reserve__upDown__storage` classes with their parameters, `large_failure_method` of units and storages, and the non-synchronous limits (`has_non_synchronous`, `non_synchronous_limit`, `penalty_non_synchronous`, `is_non_synchronous`) |
| `complex_investments` | Complex investments and retirements: the *retire_…*, *invest_retire_…* and *cumulative_limits* entries of `invest_method`, the retirement limits, `cumulative_max_capacity` / `cumulative_min_capacity`, `lifetime_method`, `end_of_life_method`, `life_extension_cost` / `life_extension_years`, `net_salvage_value`, `construction_lead_time` / `construction_lead_time_method`, `payback_time`, the age of existing capacity (`age_at_model_start`, `build_year` and the model's `start_year`), the group's `invest_method` and investment, retirement and cumulative limits, the capacity margin and the energy margin (plain investment, `lifetime_technical` and the discount rates are core; without the extension a constant `existing` is new at the model start, and a period map of `existing` describes a declining fleet) |
| `stochastics` | Stochastics: the solve's `stochastic_branches`, `dispatch_realization_method` and `invest_solve_branching_method`, and the group's `include_stochastics` (without it a stochastic-time value is not read per forecast) |
| `complex_solves` | Complex solves: Benders decomposition (`decomposition`, `benders_max_iter`, `benders_tolerance`, `benders_in_out_weight`, the group's `decomposition_method`), representative periods (`representative_period_weights`, `representative_period_storage_window`, the group's `use_for_representative_periods`, the `*_blended_weights` entries of `storage_binding_method`), the detail reduction of a solve (`reduce_unit_detail_method`, `reduce_system_detail_method`), market stages (the `market_design` entry of `solve_mode`, `market_stages`, `decision_offset`, `lead_time`, `fixing_duration`, `fixes`) (rolling and nested solves are core, with the storage and CO2 plans an upper solve hands down: `plans_to_lower_solve_periods`). The representative-periods tool installs it |
| `transfer_physics` | DC power flow: the connection's `reactance`, the group's `transfer_method`, `base_MVA` and `reference_node`, N-1 security (the group's `n_1_monitored_lines`, `n_1_outage_method` and `penalty_n_1_overload`, the connection's `post_outage_rating_ratio`), and the solve's `reduce_network_detail_method` and `n_1_solve_method` (the connection's `transfer_method`, `is_DC` and `large_failure_method` are core) |

A database upgraded from an earlier FlexTool, and the example databases, have every extension. A new database has
every extension unless it is created with fewer:

```bash
flextool-extensions new input.sqlite                                  # every extension
flextool-extensions new input.sqlite --core-only                      # no extension
flextool-extensions new input.sqlite --extensions user_constraints    # these (and the ones they need)
flextool-extensions list input.sqlite                                 # [x] installed, [ ] not
flextool-extensions add input.sqlite user_constraints                 # add later
```

`add` writes the extension's classes, parameters and value-list entries as this FlexTool has them, and records the
extension in the database (a `flextool_extension:<name>` row of its `metadata` table, which travels with the file).
A parameter the database already has keeps its fields; only a description that mentions the added extension's parameters is updated, and only where it is still FlexTool's text. The database must be at this FlexTool's version (migrate
it first) and not frozen. An extension cannot be removed. `python -m flextool.update_flextool.initialize_database
flextool/schemas/spinedb_schema.json NEW.sqlite` and `flextool-read-matpower` (with its default template) take the same
`--core-only` and `--extensions` options (they apply only to FlexTool's schema, not to another template;
`flextool-read-matpower` always adds `transfer_physics`, since the case is a DC power flow); the
other imports create databases with every extension, except a FlexTool Excel workbook, which keeps the extensions
of the database it was exported from and adds any extension whose data it holds ([Excel as input/output](excel_interface.md#round-trip-and-version-control)). A later upgrade of the database changes only the extensions it
has. A description that mentions parameters of an extension reads differently in a database without it, and adding
the extension updates it (unless it was edited). The AI assistant's tools say when a class or parameter belongs to
an extension the input source does not have. The GUI does the same: see [Database extensions in the GUI](flextool_gui_interface.md#database-extensions).

### Freeze a released database

A released model (a reference case, a study's final input) can be frozen so that this FlexTool and later versions do not migrate it in place without being told to (older FlexTool versions do not know the marker). The marker is a row in the database's `metadata` table, so it travels with the file; it does not change the model. Only a database at the current version can be frozen.

```bash
flextool-freeze input.sqlite --label "Reference case 1.0"
flextool-freeze input.sqlite --status
flextool-freeze input.sqlite --unfreeze
```

| Argument | Description |
|---|---|
| `database` | The `.sqlite` file (a path or a `sqlite:///` URL) |
| `--label LABEL` | Freeze with this label (at most 170 characters, no vertical bar) |
| `--status` | Print the data version, the frozen marker and, for a migrated copy, what it was migrated from |
| `--unfreeze` | Remove the frozen marker |

Freezing writes into the file, so take the SHA-256 of the released file after freezing it. Editing a frozen database (in the database editor, or by importing data into it) is not prevented.

### Resetting changed defaults

A run stops when a parameter's default in the database is not FlexTool's, or when the *active by default* setting of an entity class is not. `flextool-reset-defaults` puts such a database right:

```
flextool-reset-defaults my_model.sqlite
```

- **Each changed default becomes a value.** Every entity that has no value of its own in some scenario gets the old default as its value, and the default is set back to FlexTool's. A changed *active by default* setting becomes an entity alternative of each entity that has none, so every scenario keeps its entities.
- **The values go into one alternative**, the lowest of every scenario, so a value in any other alternative wins. If your scenarios share no such alternative, the command makes a new one, `former_defaults`, and adds it to all of them. Add it to scenarios you make later, too.
- **An empty default** is set back to FlexTool's. Nothing is written, unless a run read the empty default as something else.
- **Left out** are values that an entity cannot take, for example `efficiency` on a storage whose `storage_method` is `node_is_the_storage`. The report names them. A storage that has that method in some scenarios only gets no value either, because the value would stand in every scenario; the report names the scenarios that had the old default for it.

The command changes the database in place. Before that it makes a backup, `my_model.sqlite.before_defaults_reset.bak`, which it keeps. It writes a report, `my_model.sqlite.defaults_reset.txt`, that lists every value it wrote. Earlier backups and reports are never overwritten: the next ones get `-1`, `-2`, ... before the suffix. If something fails, the database stays as it was.

**Results can change.** Earlier FlexTool versions used a changed default for some parameters, for others only while no entity had a value of its own, and for others never. Now every entity gets it. The report lists the parameters concerned. It also names the entities that keep their own value but can still read the default: those whose map leaves out a period or a time step, and the node and connection inside a built-in storage. To keep the results of such a map, add the missing entries. If a run then stops with an input error that names one of the written values, remove that value or complete the input as the message says.

| Exit code | Meaning |
|---|---|
| 0 | The defaults were set back, or they were FlexTool's already |
| 1 | Nothing was changed: the database is at another data version (migrate it first), it may have the fault of warning W-0490 ([repair it](#repairing-a-value-list-w-0490) first), it has [a value list that is not FlexTool's](#a-value-list-that-is-not-flextools), it is in use, or an error occurred |
| 2 | Nothing was changed: the database is [frozen](#freeze-a-released-database). The message gives the two commands that reset a copy |

#### A value list that is not FlexTool's

A method parameter takes its values from a list that is stored in the database. If the database's own list does not have FlexTool's default, the default cannot be set back, and `flextool-reset-defaults` changes nothing. The message of the run and of the command names the parameter, the list and the value that is missing. No FlexTool command repairs such a list, and upgrading the same file again does not either. Do one of these:

- **Upgrade an older copy**, if you have one, with this FlexTool, and run that. If its list is not FlexTool's either, the message comes again.
- **Move the data to a new database** through an Excel file:

    ```
    flextool-export-to-tabular sqlite:///my_model.sqlite my_model.xlsx
    flextool-read-tabular-input sqlite:///my_new_model.sqlite --tabular-file-path my_model.xlsx
    ```

    If the workbook has a parameter or a value that a FlexTool database does not take, the second command names it and makes no database. Correct it in the workbook and run the command again. The new database has FlexTool's defaults: give the entities that should have another value a value of their own.

Do not add the missing value to the list by hand. The database can have other names that FlexTool does not know, and a run would leave their values out without a message; the import names them.

### Repairing a value list (W-0490)

Warning [W-0490](reference/warnings.md#w-0490) says that an old Spine library may have overwritten the `not_allowed` member of the `invest_methods` value list when the database was upgraded (with it, the method parameter defaults and values that were `not_allowed` now read `cumulative_limits`; a run stops until the method parameter defaults are FlexTool's, and for each value `cumulative_limits` without a `cumulative_max_capacity`). `flextool-repair-value-list` repairs such a database.

*Method parameters* are the parameters whose value is chosen from a list (methods, yes/no flags, the solver ...); a *method parameter default* is the default value of such a parameter in the database, and *FlexTool's default* is the value FlexTool ships for it.

```bash
flextool-repair-value-list "C:\models\my_model.sqlite"
# or, with the Python of FlexTool's environment:
python -P -m flextool.cli.cmd_repair_value_list "C:\models\my_model.sqlite"
```

In PowerShell, quote with single quotes: `flextool-repair-value-list 'C:\models\my_model.sqlite'` (a full path to `python.exe` needs `&` in front: `& 'C:\FlexTool\venv\Scripts\python.exe' -P -m flextool.cli.cmd_repair_value_list 'C:\models\my_model.sqlite'`). In Command Prompt, a path that contains `%NAME%` of an existing environment variable is expanded by cmd even inside quotes; use PowerShell for such a path.

**The database itself is never changed.** The tool works on a private copy and writes the repaired copy `<name>_repaired.sqlite` next to the database (`--output PATH` for another name; an existing file is never overwritten), with two side files: `<name>_repaired.sqlite.value_list_repair.csv` (the answers it applied) and `<name>_repaired.sqlite.value_list_repair.txt` (a report of every change). Close Spine Toolbox and the FlexTool window before running it on a database they have open.

**Questions.** The tool asks one question for all method parameter defaults (Enter / `e` / `x` / `q`, with one of two closings), then one per group of similar items, where **Enter** takes the suggestion:

- the **method parameter defaults** (`invest_method` of unit, connection and storage that read `cumulative_limits`) come first, in one block. It says once why they are asked and lists each default with the number of entities that rely on it (that have no value of their own in at least one scenario). If Enter changes no result, it says so; otherwise it lists the entities to check afterwards (those that relied on such a default, split by whether they have a cumulative cap). Enter restores FlexTool's defaults. A default can be skipped but not kept, because FlexTool is meant to run with its own defaults: a value that should hold for many entities is given to the entities;
- a **value** saved before the upgrade that read `not_allowed`: the suggestion is `not_allowed` (marked "certain");
- a **value** saved after the upgrade: there is no suggestion, because nobody can tell from the file whether `cumulative_limits` was meant. Check it against your notes or Excel input.

The keys of the block: **Enter** takes each suggestion, `e` goes through the defaults one by one, `x` skips them all (they stay as they are: W-0490 stays until a run answers them, and FlexTool does not run the database), `q` quits. The keys of the other questions: `k` keeps the current value, `set:<member>` sets that member (a number works too where the question lists the members), `x` skips, `e` answers each item of a group one by one, `q` quits. A summary and a confirmation come before anything is written. If you quit, the answers so far go to `<name>_repaired.sqlite.value_list_answers.csv` (next to the database, or in the current folder if that folder cannot be written): finish them there and run the tool with `--answers` (see below).

**Answering in a file (dry run, answers, apply).** Without a terminal, or to think the answers over:

```bash
flextool-repair-value-list my_model.sqlite --dry-run --write-answers answers.csv
# fill in the "answer" column: keep (values only), set:<member> or skip (empty = skip)
flextool-repair-value-list my_model.sqlite --answers answers.csv
```

The file is UTF-8 with `,` between columns. Excel with a Finnish (or other `;`) locale opens it as one column on a double-click; open it instead from Excel's **Data → From Text/CSV** (choose "65001: Unicode (UTF-8)" and the comma delimiter, then **Load**), or edit it in any text editor. Save it as **CSV UTF-8**: the tool reads `,` and `;`. Edit only the `answer` column. The `file_key` column ties the file to this database: a file made for another copy (even a copy of the same database with more changes) is refused. A row of a method parameter default that this run does not ask about gives a warning and is left as it is. `--accept-certain` answers only the items marked "certain" with their suggestion; method parameter defaults are always asked.

**An older copy as evidence.** If you have a copy of the database from before the upgrade (data version 21 or older), add `--archive "<old copy>"`: where the old copy proves what a value was, the tool marks it "certain". A copy the tool cannot use is refused, and the message says why.

**Exit codes.**

| Code | Meaning |
|---|---|
| 0 | The repaired copy was written (with or without a repair record), or there was nothing to do, or the file has no migration history (W-0490 does not apply), or the copy was already repaired, or a dry run finished |
| 1 | You quit (the answers so far are in the answers file) or did not confirm `--checked-by-hand`, or the file, the answers file, the archive or `--checked-by-hand` was refused; the message says why |
| 2 | The command line was wrong |
| 3 | Answers are needed, but there is no terminal and no `--answers` file (the message gives the three steps above), or `--checked-by-hand` without a terminal and without `--yes` |
| 4 | The list matches no pattern the tool knows: nothing was written; use the checklist of [W-0490](reference/warnings.md#w-0490), then `--checked-by-hand` (below) |

**The repair record ends the warning.** When every item has an answer (`keep` counts as an answer; `skip` does not), the copy holds a record of the repair, and W-0490 and the GUI's "Please check this database" message stop for that copy. A run with a skipped item still writes the other answers, but no record: the warning stays until every item has an answer. Running the tool again on a repaired copy asks nothing and lists the items you kept. To change the decisions, run it again on the original database. A database you fixed by hand (for example by renaming the member back to `not_allowed`) needs one tool run to record the repair; it asks only about what the hand fix does not settle.

**A list the tool cannot read (exit code 4).** First go through the checklist of [W-0490](reference/warnings.md#w-0490) on the database. If the tool still gives exit code 4, run it with `--checked-by-hand`: you confirm that you have checked every item of the checklist by hand (type `yes` at the question; without a terminal, add `--yes`). The tool then changes no value for W-0490: it only writes the repair record into the repaired copy, so W-0490 ends for that copy. The option is refused for a database the tool can read (run it without the option), while the list still lacks a member (steps 2-3), and for a database with several W-0490 sessions (please report such a file).

**Swapping the repaired copy in.** Check the report, run a scenario on the repaired copy and compare the investments with earlier results. Then close Spine Toolbox and the FlexTool window, move the original out of the way (keep it as the backup) and rename `<name>_repaired.sqlite` to the original name. In a FlexTool GUI project the database is in the project's `input_sources/` folder, so the repaired copy appears there as one more input source until you swap it in; keep the backup outside `input_sources/`, or it is listed as an input source too.

**Limits.** An `invest_method` default that was changed by hand after the last upgrade (FlexTool's own refresh and repair commits do not count) is not asked about: the tool names it and leaves it as it is (`flextool-reset-defaults` [sets it back](#resetting-changed-defaults)). The GUI upgrades input databases by itself, so a `cumulative_limits` default you chose before the 4.7.0 upgrade is offered `not_allowed`: if you chose it yourself, give `cumulative_limits` to the entities as their own value. Removing the database's metadata (for example with a Spine Toolbox purge) removes the repair record, and the warning comes back: run the tool again. A database whose `invest_methods` list was cut down on purpose (a shipped member deleted) cannot get a repair record, so the warning stays. The tool repairs `.sqlite` files only.

### Sharing a project

`flextool-project` writes a project to one file, checks such a file and imports it (the FlexTool window does the same from **Projects… → Export… / Verify… / Import…**).

```bash
flextool-project export my_project --results base_1,wind_1 -o my_project.flextool.zip
flextool-project verify my_project.flextool.zip
flextool-project import my_project.flextool.zip --name my_project_received
```

| Command / argument | Description |
|---|---|
| `export PROJECT` | The project folder, or the name of a project in `./projects` |
| `-o FILE` | The package file (default `./<Name>_<YYYYMMDD>.flextool.zip`) |
| `--results none\|all\|RUN,RUN` | The result runs (folders of `output_parquet/`) to include; default `none` |
| `--no-external` | Do not copy the input files that the project reads from outside its folder |
| `--keep-run-records` | Ship each run's `_run_status.json` and `_run.log` as they are (default: this computer's folder paths, user name and host name are replaced in the record and the log is left out) |
| `--force` | Replace the package file when it exists (without it, an existing file stops the export) |
| `--solver-config-dir DIR` | Where the `.opt` files are read from; repeat for several folders, highest first (per solver the first folder's file is shipped). Default: the project's `solver_config/`, then `$FLEXTOOL_SOLVER_CONFIG_DIR`, else `./solver_config`, as a FlexTool window run of the project reads them |
| `verify FILE` | Check every checksum and the versions, unpacking nothing; exit code 1 on a problem |
| `import FILE` | Unpack into `./projects/` (`--projects-dir DIR` for another folder) under the package's name or `--name NAME`; exit code 3 when the name is taken (the message suggests `<Name>_2`), 2 when the package is refused |

The package holds the input sources (external input files copied in under their own source numbers), `settings.yaml` without the machine-specific settings (`execution_limits`, `max_workers`, `scenario_resource_history`, `external_refs`), `plot_settings.yaml`, the solver option files the project's runs use (per solver the project's `solver_config/<solver>.opt`, else the workspace's; only the five solver files, and no unedited FlexTool template), and the chosen result runs, with `output_parquet/_axis_bounds.json` cut to those runs. `--results all` leaves out a run that is still being written, and naming such a run stops the export. A run's record (`_run_status.json`) and log (`_run.log`) show this computer's folder paths, user name and host name: by default the record has them replaced by `<project>`, `~`, `<path>/`, `<host>` and `<user>` and the log is left out (`--keep-run-records` keeps both as they are). Plots, CSV and Excel outputs, `results.sqlite` and the scratch folders are left out; `flextool-write-outputs` re-creates them from the results (`--write-methods spinedb` for `results.sqlite`). A `.sqlite` input with a `-journal` or `-wal` file next to it (a program may be writing to it) is copied through SQLite as a consistent database, others byte for byte; `-journal`, `-wal` and `-shm` files are never packaged, and a file that changes while it is copied stops the export. Names Windows cannot hold (`CON`, `NUL`, `COM1`…, `< > : " | ? *`, a trailing dot or space, names that differ only in case) stop the export, because a package must unpack on every system. `plot_settings.yaml` travels as it is, folder paths in it included. A solver `.opt` file with an option that names a file or folder by its path, or that connects the solver to another computer (a server, cloud or licence service, or its password), or that sets a CPLEX name starting with `set` (which a run refuses), is left out of the package, with a warning that names the file and its lines (a server option's value shown as `<hidden>`); remove those lines to ship it. Its `manifest.json` records the FlexTool, polar-high, HiGHS, polars, spinedb_api and Python versions, the data version and frozen marker of each input database, the runs whose input changed after the run (`stale_runs`) and the SHA-256, size and modification time of each file. Export reads the databases read-only: nothing is migrated, and a frozen database stays frozen.

Import refuses member names that would leave the project folder or that Windows cannot hold, refuses a package
that holds solver option files anywhere but its top-level `solver_config/` (a `solver_config` folder elsewhere,
in any spelling; export leaves such a folder inside the project out),
refuses a package that does not fit on the disk, checks every checksum before it writes anything, unpacks into a hidden `projects/.<name>.partial/` folder, gives each file its recorded modification time back and then renames the folder into place. A database newer than this FlexTool is refused; an older one is migrated when the project is first opened, with the usual consent for a frozen one. The shipped `.opt` files go to `solver_config/` in the project, where its runs use them ahead of the workspace's, file by file; the workspace's own are never overwritten. The imported project is not one this computer set up, so its runs give those files the input database's rules (only plain file names, placed in the work folder; no server or licence settings; only parameter names in FlexTool's list) until you tick "Trust this project's solver option files" in the FlexTool window (Solver options → On this computer), run `flextool-trust-workspace projects/<name>` (it shows the files and asks), or pass the folder with `--solver-config-dir`. A shipped file with a line those rules refuse (a path, another computer, a parameter name not in FlexTool's list, a CPLEX name starting with `set`) is kept as `<solver>.opt.review`, which no run reads; to use it as it is, read it, rename it to `<solver>.opt` and trust the project's files. The import message names its lines and says whether the shipped files differ from the workspace's (with the lines that differ). A file you copy into the workspace's `solver_config/` (or a folder named by `--solver-config-dir` / `FLEXTOOL_SOLVER_CONFIG_DIR`) is trusted there: read it first. It names any input left out of the package: its scenarios cannot be run again until that file is added. Errors such as a full disk or a folder that cannot be written are reported as one message (exit code 2); a stopped import leaves a hidden `projects/.<name>.partial/`, which the GUI does not list and the next import of that name removes. The checksums detect a file damaged on the way, not a deliberate change: the manifest is not signed.

**Reproducing a delivered run.** Send a project with the inputs and the one scenario run to be reproduced (`--results base_1`). The receiver runs `flextool-project verify`: it prints the versions the run was made with and one line, `pip install flextool==X polar-high==Y highspy==Z polars==W`, that installs the same FlexTool, solver interface, HiGHS and polars (the results depend on all four; import warns when the installed polar-high or highspy differs). The receiver then imports the package, makes the shipped solver options active as above, runs the scenario again, and compares the new results with the shipped `base_1` (whose `_run_status.json` records the verdict, the solver and the input data version). Because the source number is kept, the re-run writes to the same `base_1` folder name, so first move the shipped folder **outside** `output_parquet/` (a renamed folder inside it shows up as another run), or compare against a copy of it kept elsewhere.

### Check that exercises run fast enough

For a course, `flextool-time-runs` runs scenarios one after another on the trainer's (or a participant's)
computer and shows where each run's time goes. It prints the computer first (processor, cores, memory, system and
FlexTool version), so the tables of different laptops can be compared. Before each run it prints the run's number
and scenario, and the time when the run ends; the whole default set of examples takes several minutes.

```bash
flextool-time-runs                                  # every example and how-to scenario that comes with FlexTool
flextool-time-runs --source templates_examples --scenario coal "network_*"
flextool-time-runs --db projects/Course/input_sources/exercises.sqlite --scenario Ex1 Ex2 --target 30 --strict
```

Put a pattern in double quotes, as above: that works in bash, PowerShell and the Windows Command Prompt (which
keeps single quotes as part of the name). On Windows, open the terminal with the FlexTool environment active
(`.venv\Scripts\activate`, see [Installation](install_gui.md)) so that `flextool-time-runs` is found.

The table has one row per run, slowest first, in seconds; `!` marks a run over the target (default 60 s):

| Column | What it covers |
|---|---|
| `wall` | The whole run, started with the command and thread count the FlexTool window uses by default (see `--threads`) |
| `start-up` | Starting Python and loading FlexTool |
| `read input` | Reading the input database, preparing the input data and setting up the run |
| `preprocess` | Building each solve's data and its optimisation problem |
| `solve` | The solver |
| `outputs` | Writing the results (parquet) |
| `viewer` | The data the result viewer needs (also written with plots off) |
| `plots` | The scenario plots (png); zero with plots off |
| `untimed` | The rest. The Benders loop of a Benders solve (its master and region solves) writes no problem-building, solving or result-writing times, so those land here; its final solve is counted as any other solve |

| Argument | Description |
|---|---|
| `--db PATH` | Run the scenarios of this `.sqlite` input database (a path or a `sqlite:///` URL; can be given several times) instead of the examples. The runs read a copy of it made in the temporary folder, so the file itself is never opened by a run |
| `--source JSON` | Build and run a JSON database: a file, or a shipped one by name (`templates_examples`, `howto_demand`, …) |
| `--scenario NAME [...]` | Scenario names or patterns (`*`, `?`); default every scenario. A name that matches nothing is an error |
| `--plots off\|on\|both` | Write the scenario plots in the runs (default `off`); `both` runs each scenario twice |
| `--threads N` | Threads for each run, as **Threads per run** in the FlexTool window (default 1, the window's default). Give the value the course project uses |
| `--target SECONDS` | Mark runs longer than this (default 60) |
| `--strict` | Exit code 2 when a run is over the target. A failed run always gives exit code 1 |
| `--keep DIR` | Keep the runs' work folders, results and logs in `DIR` (default: a temporary folder that is removed) |
| `--csv FILE` | Also write the table to a CSV file |

The runs go one after another, because runs in parallel slow each other down. The run times come from each run's
`timings.csv` (in `output_csv/<scenario>/`), which every run writes. With `--plots on`, the runs draw the
default plot set, not only the output configurations a project has made active, so the `plots` and `viewer`
times can differ a little from that project's runs in the window.

Plots are off in the timed runs by default because they are the slowest part of a small model's run and an
exercise does not need them: participants see every plot in the result viewer, which draws them from the results.
Switch them off for an exercise project with the **Auto-gen** tick of **Scenario pngs** in the FlexTool window
(see [File outputs](flextool_gui_interface.md#file-outputs); the tick is saved in the project's
`settings.yaml`, so a shared project keeps it), with `--write-methods parquet` on `flextool-run`, or with
`output-plot` in the Spine Toolbox settings database.

### Update FlexTool

In an editable git checkout, pulls the latest version from GitHub (`git pull --ff-only`; your edits to FlexTool's
files stay) and reinstalls; elsewhere it says how to upgrade FlexTool. Then it seeds the folder's runtime files and
migrates its input databases.

```bash
python -m flextool.cli.cmd_update_flextool
```

---

## Worked examples

These examples use the bundled `templates/examples.sqlite` database and the `base` scenario.

### 1. Run a full workflow from an existing database

```bash
# Run model and generate outputs (plots and parquet, the default --write-methods)
# No --tabular-file-path / --csv-directory-path → Phase 1 is skipped automatically
python execute_flextool_workflow.py \
    templates/examples.sqlite \
    output_info.sqlite \
    base

# Output plots are saved to output_plots/base/
# Parquet files are saved to output_parquet/base/
# (add --write-methods plot parquet csv for CSV files in output_csv/base/)
```

### 2. Import from Excel and run

```bash
# Self-describing format (recommended)
python execute_flextool_workflow.py \
    input.sqlite output_info.sqlite my_scenario \
    --tabular-file-path my_input.xlsx
```

### 3. Re-plot outputs from parquet files

After running the model at least once, you can regenerate plots from the saved parquet files without re-running the model:

```bash
python write_outputs.py \
    --scenario-name base \
    --read-parquet-dir output_parquet/base \
    --write-methods plot
```

### 4. Compare multiple scenarios

First, run two scenarios to populate the output database:

```bash
# Run first scenario
python execute_flextool_workflow.py \
    templates/examples.sqlite output_info.sqlite base

# Run second scenario
python execute_flextool_workflow.py \
    templates/examples.sqlite output_info.sqlite network_all_tech
```

Then compare them:

```bash
python scenario_results.py sqlite:///output_info.sqlite --dispatch-plots
```

Comparison plots are saved to `output_plot_comparisons/`.

### 5. Import and convert an old FlexTool v2 model

```bash
# Import the old-format file (creates converted.sqlite; --master adds the sensitivities)
python -m flextool.cli.cmd_read_old_flextool InputData/old_model.xlsm sqlite:///converted.sqlite \
    --master flexTool.xlsm

# Run a scenario from the converted database
python execute_flextool_workflow.py \
    converted.sqlite output_info.sqlite my_scenario
```

### 6. Export a database to Excel and re-import

```bash
# Export
python -m flextool.cli.cmd_export_to_tabular sqlite:///input.sqlite exported.xlsx

# Edit exported.xlsx in a spreadsheet editor...

# Re-import
python -m flextool.cli.cmd_read_self_describing_tabular_input \
    exported.xlsx sqlite:///input.sqlite
```

### 7. Run several scenarios in a batch

To run a set of scenarios (for example the sensitivities of
[How to run a sensitivity](how_to/basics.md#how-to-run-a-sensitivity-one-alternative-on-top-of-a-scenario)) without
the FlexTool window, loop over their names with `flextool-run`. Activate FlexTool's virtual environment first so
that `flextool-run` is found.

**Migrate the database first.** `flextool-run` refuses an input database that is not at the current FlexTool
version and names the command to run. Migrate it once before the loop:

```bash
flextool-migrate-database input.sqlite
```

or add `--migrate` to the `flextool-run` command; runs started at the same time then migrate it once.

**Bash (Linux, macOS):**

```bash
for s in coal coal_co2_price coal_fuel_price_high; do
    flextool-run sqlite:///input.sqlite sqlite:///output_info.sqlite --scenario-name "$s" --output-location results --work-folder "work/$s" --threads 2
    status=$?
    if [ "$status" -ne 0 ]; then
        echo "Scenario $s did not finish (return code $status)"
    fi
done
```

**PowerShell (Windows):**

```powershell
foreach ($s in @("coal", "coal_co2_price", "coal_fuel_price_high")) {
    flextool-run "sqlite:///input.sqlite" "sqlite:///output_info.sqlite" --scenario-name "$s" --output-location "results" --work-folder "work\$s" --threads 2
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Scenario $s did not finish (return code $LASTEXITCODE)"
    }
}
```

**Quoting.** Put each scenario name and path in double quotes: a name with spaces then stays one argument in both
shells. In a database URL, use forward slashes also on Windows, for example
`"sqlite:///C:/Users/me/flextool/input.sqlite"` (three slashes, then the drive).

**Return codes.** `0` is success, `1` a run that stopped before its results (an infeasible or unbounded model, an
error in the input or a solve, or an unexpected error), `2` a frozen database (`--migrate`), `3` solves that finished
but whose results could not be written, `5` complete results whose record in the output database could not be
written. The loop goes on to the next scenario; each
run's log is `_run.log` in its `output_parquet/<scenario>/` folder, next to `_run_status.json`.

**Runs at the same time.** The loop above runs one scenario after another. To start several at once (for example
from several terminals), give each run its own `--work-folder` and about cores / runs `--threads` (see the
[`run_flextool.py` options](#run_flextoolpy-model-execution)). Runs that start at the same time can share one output
database: each run writes its record there in turn (a lock file `<database>.record.lock` beside it while it writes).
You can also compare them from their parquet folders, as below.

**Compare the results** with `scenario_results.py`, from the output database or from the parquet folders:

```bash
python -m flextool.cli.cmd_scenario_results --parquet-base-dir results/output_parquet --alternatives coal coal_co2_price coal_fuel_price_high --write-to-xlsx
```

The plots and the workbook are written to `output_plot_comparisons/` next to the parquet folder (`results/` here),
and the colours come from `plot_settings.yaml` in that folder, as for a project; `--excel-dir` and `--plot-dir` choose
other folders.  A scenario whose latest run is still running, failed or wrote no results is left out with its reason;
when none is left the command ends with an error.

To check that the runs are fast enough for a course, time them with
[`flextool-time-runs`](#check-that-exercises-run-fast-enough).

## Output directory structure

After running the workflow, outputs are organized as follows:

```
<output location>/
  output_plots/<scenario>/          # PNG plot files
  output_parquet/<scenario>/        # Parquet data files
  output_csv/<scenario>/            # CSV data files (--write-methods csv)
  output_excel/output_<scenario>.xlsx  # Excel workbook, one per result folder (--write-methods excel)
  output_plot_comparisons/          # Cross-scenario comparison plots
  solve_data/                       # Solver progress and timing (in the --work-folder, default the current folder)
```

The output location is the current directory, or the path given with `--output-location`. The FlexTool GUI writes into the project folder (`projects/<Name>/`), and its folder names carry the input source number (`<scenario>_<src#>`).

## Configuration

Output plots are controlled by YAML configuration files:

- `flextool/schemas/default_plots.yaml` &mdash; the bundled plot configuration, for single-scenario plots and cross-scenario comparison plots alike (each plot's `scenario_rule` decides where it is drawn)

The file defines which results to plot, plot types, layout, and styling. You can create custom configuration files and pass them via `--output-config` or `--output-config-path`. An old setting that points to `templates/default_plots.yaml` or `default_comparison_plots.yaml` uses the bundled file.

Dispatch plot colors and stacking order are defined in the project's `plot_settings.yaml` (`projects/<Name>/plot_settings.yaml`), which is created from the bundled `flextool/schemas/default_plot_settings.yaml` and can be edited via the GUI or any text editor. The GUI's *Colors, order...* window writes the file only after an edit, and then without its comments; it does not change a file it cannot read, but says why. The colours of the ramp envelope bands are under `categories: ramp_envelope_bands:` (keys `units`, `storage`, `vre`, `connections`); see [Ramp envelope](results.md#ramp-envelope).
