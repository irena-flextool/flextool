# Contributing to IRENA FlexTool

## Development Setup

1. Clone the repository and create a virtual environment:
   ```bash
   git clone https://github.com/irena-flextool/flextool.git
   cd flextool
   python -m venv venv
   source venv/bin/activate  # Linux/macOS
   venv\Scripts\activate     # Windows
   ```

2. Install in editable mode with dev dependencies, with the library versions CI tests:
   ```bash
   pip install -e ".[dev]" -c .github/constraints.txt
   ```
   The `[dev]` extra pulls in `pytest` (pinned to the 9.x series), `pytest-xdist`,
   `pytest-timeout`, `ruff`, `setuptools`, `networkx` (the network view's tests draw
   with it), and `pandas` with `pyarrow` (tests compare results as pandas tables; the program uses
   neither). The CI workflows install the same
   `.[dev]` extra with the same constraints file, so a local run uses the test tools
   and the polars / pandas / numpy versions CI uses (a result can depend on them:
   row order, `-0` in a written table). `pyproject.toml` keeps the wider ranges users
   install from. When the constraints file changes (`git pull`), run the command again.

   A venv shared with other tools that cannot move to these versions: make a second
   venv for CI's versions and run a version-dependent test there:
   ```bash
   python -m venv ~/venv-flextool-ci
   ~/venv-flextool-ci/bin/pip install -e ".[dev]" -c .github/constraints.txt
   ~/venv-flextool-ci/bin/python -m pytest tests/<module>.py
   ```

3. Verify the setup by running the tests:
   ```bash
   pytest tests/
   ```

## Project Structure

See [docs/dev/architecture.md](docs/dev/architecture.md) for the whole system and its invariants, and
[docs/dev/engine.md](docs/dev/engine.md) for the engine internals; each starts with a "Where to read" table.

## Running Tests

Run the full test suite:
```bash
pytest tests/
```
The suite runs one worker process per physical core by default (`-n auto`, via
`pytest-xdist`). Pass `-n 0` to disable parallelism when you need `-s` / `--pdb`
for interactive debugging.
The suite and every FlexTool run it starts are single-threaded (`tests/conftest.py`
and the CI workflows set `FLEXTOOL_THREADS=1` and `POLARS_MAX_THREADS=1` unless
they are already set); thread-budget tests set their own environment.

The experimental axis-Enum LP parity run (`docs/dev/engine.md` "Enum-dtype axis
convention") is deselected by default; run it with
`pytest -m axis_enums tests/engine/axis_enums -n 8`.

Tests of the nightly tier carry the `nightly_heavy` marker. A local `pytest tests/`
runs them like any other test; CI runs them only at night, on the latest Linux
(`tests-nightly.yml`). Mark a test `nightly_heavy` only when a faster test of the
same behaviour stays in the pull request's run.

**Before you merge a pull request that touches an old database upgrade step**, run the
tier on its branch: the tests of the single steps are in the nightly tier only, so a
break would show on `main` the next morning. This holds for
`flextool/update_flextool/db_migration/v01_v25.py` to `v84_branching.py` (`v77.py`
among them), for `common.py` in the same folder, and for the `spinedb-api` version in
`pyproject.toml`:

```bash
gh workflow run tests-nightly.yml --ref <branch> -f tier_only=true
gh run list --workflow tests-nightly.yml --branch <branch>     # its run, one Linux job
```

[docs/dev/testing.md](docs/dev/testing.md) "What CI runs, and when" lists what else the
nightly tier holds.

Fringe, expensive tests (kill and restamp grids, old shipped files, determinism
probes) carry the `release_only` marker: no CI job runs them, the default
`addopts` deselects them, and the release procedure runs them locally at each
minor release (x.Y.0) with `pytest -m release_only -n 8`.  Mark a test
`release_only` only when a cheaper test of the same behaviour stays per commit.

The tests that compare random networks and plants with a model of their own (N-1 security, lines
in whole units, reserve for a failure) are `release_only` too. Run them with a series of networks
that nobody has run, about weekly while this code changes and before a minor release:

```bash
RANDOM_SERIES=$(date +%Y%m%d) pytest -m release_only -n 8 \
    tests/model/test_*random*.py tests/engine/test_reserve_full_subunit.py
```

`20270104-20270107` runs four series, no value the fixed networks. A failure names its seed or
series, and the same series gives it again; what it finds becomes a hand case in the ordinary
suite, not a fixed seed. `tests/_random_seeds.py` has the rules for a new test of this kind.

On a pull request the "Tests" workflow runs the suite on Linux with Python 3.14, and
on Windows and macOS every folder but `tests/engine` and `tests/model`, of which only
the tests marked `platform`. LP results on Windows and macOS are tested once a week, the
older Pythons at night (3.13) and twice a month (3.11 and 3.12, still supported,
`requires-python >= 3.11`); test them locally when a change touches version-specific code.
[docs/dev/testing.md](docs/dev/testing.md) "What CI runs, and when" has the whole table and the markers that change
where a test runs.
Each job has one xdist worker per logical core (`-n logical`: 4 on the Linux /
Windows runners, whose 4 vCPUs are 2 SMT cores — the default `-n auto` counts
physical cores — and 3 on macOS); `.github/scripts/peak_mem.py` prints each
job's cores and peak memory.
CI splits the run of each OS/Python cell into shards with
`--shard K/N` (`tests/_ci_shard.py`): module-atomic (a module's tests stay in
one shard, so module-scoped fixtures are built once) and balanced by the
worker seconds in `tests/ci_durations.json`. The shards partition
exactly what the same command selects unsharded (`tests/test_ci_shard.py`).
Reproduce a CI shard locally with e.g.
`pytest tests/ --shard 2/6 -m "not nightly_heavy and not release_only and not axis_enums and not commercial_shim"`
(a command-line `-m` replaces the `addopts` one, so it names the opt-in groups too).
Only the tool writes that file, from the logs of at least three runs. Do it at a
release, and when the shard times drift apart:
```bash
gh run list --workflow tests.yml --status success --limit 10
python tools/ci_durations.py <run id> <run id> <run id>   # reads GitHub, writes tests/ci_durations.json
```
A new test module needs no entry (it weighs a default per test); delete the entry
of a module that you delete. Before the first run of a branch with many new modules,
`python tools/ci_durations.py --local <log of pytest --durations=0>` adds estimates.

Run a specific test file:
```bash
pytest tests/test_scenarios_basic.py -v
```

Run a single scenario test:
```bash
pytest tests/ -k "coal" -v
```

### LP snapshot gate (model-layer refactors)

A change to `flextool/engine/model/core/` or its feature modules that should not change the model is checked with `tools/lp_snapshot.py`: it builds the LP of a fixed fixture set and writes named MPS files, then compares two snapshots byte for byte (or, with `--canonical`, up to row/column order). Emit order is part of the LP, so this also shows what reordering steps does. The fixture set (`FIXTURES`) and the JSON patches that make a patched fixture (`PATCHES`) are in `tools/lp_snapshot_fixtures/`: a new patch goes into the module of its family, next to the helpers in `_common.py`.

```bash
python tools/lp_snapshot.py snapshot -j 8 _audit_reports/lp_base   # before the change
python tools/lp_snapshot.py snapshot -j 8 _audit_reports/lp_new    # after
python tools/lp_snapshot.py compare _audit_reports/lp_base _audit_reports/lp_new
```

A persistent "current" corpus holds the most recent plain snapshot of every fixture, outside the repository (`$FLEXTOOL_LPSNAP_CURRENT`, else `<FlexTool user cache folder>/lpsnap/current`, e.g. `~/.cache/flextool/lpsnap/current`; `--current-dir` overrides both). `snapshot --update-current` installs each fixture it ran into the corpus, replacing that fixture's old entry, so a partial snapshot keeps the corpus current for the fixtures it covers. Each fixture folder has a `provenance.json`: the commit, whether the tree was dirty (and which LP paths), the hash of the fixture JSON and the polar-high / highspy versions. `compare --against-current NEW` compares NEW's fixtures with the corpus and first prints `STALE BASE` for each entry that may not be the LP of HEAD: an LP-path commit (`LP_PATHS` in `tools/lp_snapshot_current.py`: the engine and the code that shapes its input or solves, the schema templates, migration, fixture patches, `json_to_db`) since its commit, uncommitted LP-path changes when it was taken, a changed fixture JSON or definition, or another library version. A difference in such a fixture may come from those, not from your change. `current` shows the corpus state (commit per entry, how many are stale); `current --install OUT` installs a plain snapshot after it was compared. Take the snapshot on a committed tree: an entry taken with uncommitted LP-path changes stays flagged.

```bash
python tools/lp_snapshot.py snapshot -j 8 _audit_reports/lp_new --fixtures base,multi_year   # after committing
python tools/lp_snapshot.py compare --against-current --canonical _audit_reports/lp_new     # no "before" run needed
python tools/lp_snapshot.py current --install _audit_reports/lp_new                         # then keep it as current
```

### Message snapshot gate (input reading and checks)

A change to `flextool/input_data/`, `flextool/input_derivation/`, `flextool/engine/input/` or `flextool/spinedb_backend/` that should not change what a run says is checked with `tools/message_snapshot.py`: it runs each case up to the first LP build and records, in order, every warning and note (code, names, values, details), every other log line and the class and text of the error. Only folders and the time and memory figures of the progress rows are masked. Each case runs with the scenario name and with a Spine Toolbox filter URL. The cases are the scenarios of the test and example databases, the patched fixtures of `lp_snapshot`, and an error corpus (`tools/message_snapshot_cases/*.json`): a few rows on a fixture per message.

```bash
python tools/message_snapshot.py snapshot _audit_reports/msg_base --fast -j 4   # before the change: 106 cases, 3 to 4 min with 4 processes
python tools/message_snapshot.py snapshot _audit_reports/msg_new --fast -j 4    # after
python tools/message_snapshot.py compare _audit_reports/msg_base _audit_reports/msg_new
python tools/message_snapshot.py snapshot _audit_reports/msg_base -j 4          # every case (958), before a merge: about 35 min
python tools/message_snapshot.py tally _audit_reports/msg_base -v               # which codes, raise statements and texts no case reached
```

- **A message changed on purpose** goes into `tools/message_snapshot_cases/accepted.toml` with its reason. An entry that matches no difference any more fails the comparison: delete it once the change is in both snapshots. An exception class that only moved to another module needs none.
- **A new check or message** gets a case in the error corpus. `tally` fails for a `raise` or a code of these packages that no case reaches, unless `not_reached.toml` gives the reason.
- **Not covered**: messages of the LP build, of later solves and of the outputs; and a wrong value that no message shows, which `lp_snapshot` is for.

### Plot snapshot gate (plot code)

A change to `flextool/plot_outputs/` or its consumers that should not change the plots is checked with `tools/plot_snapshot.py`: it runs a fixed set of fixtures and scenario comparisons and keeps every plot plan (in a form that does not depend on how plans are stored), PNG and plot-data CSV. `compare` checks the plans within `rtol 1e-12` and in the order they are drawn, the PNGs pixel by pixel and the CSVs byte by byte, and writes a picture of the differing pixels. Each difference gets its kind: content, palette (colours moved with the legend order) or order. For the comparisons it also keeps the plans the result viewer computes in memory. The solved results are kept with the snapshot, so the snapshot after the change needs no solver.

```bash
python tools/plot_snapshot.py snapshot _audit_reports/plots_base                                               # before the change
python tools/plot_snapshot.py snapshot _audit_reports/plots_new --solved _audit_reports/plots_base/solved      # after
python tools/plot_snapshot.py compare _audit_reports/plots_base _audit_reports/plots_new
python tools/plot_snapshot.py order _audit_reports/plots_new   # where the plots break the ordering rule of labels
```

A change to the result code (`flextool/process_outputs/` after the solves, `lean_parquet.py`, the comparison) that should not change the results is checked with `tools/result_snapshot.py`: it solves a fixed set of fixtures once and keeps what `write_outputs` gets from them, so old and new code write every format from the same solves. `compare` checks names, types, empty cells and the stored order exactly, allows only the last digits of numbers to differ, and lists a cell that is 0 on one side only.

```bash
python tools/result_snapshot.py keep _audit_reports/kept                                   # solve once
python tools/result_snapshot.py write _audit_reports/kept _audit_reports/results_base      # before the change
python tools/result_snapshot.py write _audit_reports/kept _audit_reports/results_new       # after
python tools/result_snapshot.py compare _audit_reports/results_base _audit_reports/results_new
```

### Shape-equivalence tests for parameters

A parameter that accepts more than one shape (constant, period map, time map, period×time, stochastic) must have a test that a constant and the equivalent map produce the same model — in a single solve, a rolling solve and a stochastic solve. Most shape bugs found so far (a constant silently dropped, a map on one entity wiping another entity's value, period values lost in rolls or branch periods) would have been caught by this one test type.

### Golden File Tests

Scenario tests compare solver outputs against golden files in `tests/expected/<scenario>/`. To regenerate golden files after intentional changes to the model or output processing:

```bash
# Regenerate one scenario
pytest tests/ --regenerate coal

# Regenerate all scenarios
for s in $(grep "^- scenario:" tests/scenarios.yaml | sed 's/- scenario: //'); do
  pytest tests/ --regenerate "$s"
done
```

Always inspect the changes in `tests/expected/` before committing to make sure the differences are expected.

## Updating the Data Structure

When the FlexTool database schema needs to change (new parameters, renamed entities, new value lists, etc.), follow this process:

1. **Add the step to `flextool/update_flextool/db_migration/`** — a new module `v<N>.py` with `_migrate_v<N>_schema_batch(db)`, and its `elif next_version == N:` at the end of the chain in `runner._apply_step` (shared helpers are in `common.py`). Increment the version number in `flextool/update_flextool/__init__.py`.

   While a version is unreleased, schema entries (definitions, value lists and members, descriptions) may be appended to the tables of its step instead of a new version: `sync_master_json_template` reruns the unreleased steps (`RERUNNABLE_HEAD_STEP`; empty now, as 91 was released with 4.9.0: the next schema change is version 92, which stands there until its release), and the repository databases are regenerated from their sources (`materialize` rebuilds a canonical file whose schema differs). A database already stamped with that version by a development build is not repaired: only copies are migrated with branch code (below).

   **Unreleased versions never touch real databases.** While a data version is being implemented, only copies made in
   a temporary folder are migrated with branch code: never open a real database with a development build (use a
   separate environment with the released FlexTool for that). The repository's databases (fixtures, canonical JSONs,
   seeds) are regenerated with the finished step before the release, so a database stamped with a half-done version
   never exists outside the developer's machine, and no release needs code that repairs one.

2. **Regenerate the master template** — this ensures `schemas/spinedb_schema.json` matches the latest schema:
   ```bash
   python -m flextool.update_flextool.sync_master_json_template
   ```
   This creates a temporary database from the current master template, runs all migrations on it, and exports the result back to JSON.

3. **Migrate the canonical example/template databases** — the `templates/` and `how to example databases/` SQLites live in git as JSON (`schemas/canonical_databases/*.json`). After bumping the schema, round-trip every JSON through the current migration chain; the command also replaces each JSON's schema sections (entity classes, value lists, parameter groups, definitions with their defaults and descriptions, parameter types) with those of `schemas/spinedb_schema.json`:
   ```bash
   python -m flextool.update_flextool.canonical_databases migrate-all
   ```
   This step is idempotent when no schema change is pending. The on-disk `.sqlite` files in `templates/` and `how to example databases/` are recreated on next `update_flextool()` call (or `pytest_configure` for tests) — you don't need to commit them; they're gitignored.  CI runs `python -m flextool.update_flextool.canonical_databases verify` to catch drift between committed canonical JSONs and the current schema.

4. **Migrate the test fixtures** — `tests/fixtures/*.json` use a base64-packed value format (consumed by `tests/db_utils.py`) and are migrated separately from the canonical databases.  Every fixture JSON with `parameter_definitions` is migrated and then gets the schema sections of `schemas/spinedb_schema.json` (a fixture without a `model.version` definition is only synced):
   ```bash
   python -m flextool.update_flextool.test_fixtures migrate-all
   ```
   Idempotent when no schema change is pending.  CI runs `python -m flextool.update_flextool.test_fixtures verify` to catch drift between committed fixtures and the current schema.

   A fixture's schema sections are never edited by hand and never copied from another fixture: a migration step only adds what is absent, so a copy that skips a change never catches up.  `tests/update_flextool/test_fixture_schema_drift.py` fails, naming each (class, parameter, field) difference, when a fixture or canonical JSON differs from the schema.  A migration that fails here with "not in the schema" or "not in the value list" left data the new schema cannot hold: fix the migration, not the fixture.  Fixture builder scripts (`tests/fixtures/build_*.py`, `regen_lh2_three_region.py`, `_augment_*.py`) take their sections from `flextool.update_flextool.fixture_schema.schema_sections` and write through `test_fixtures.write_built_fixture` / `migrate_fixture`; `tests/update_flextool/test_fixture_builders.py` checks that each still reproduces the data of its committed fixture.

5. **Verify** (optional, also run by CI):
   ```bash
   python -m flextool.update_flextool.sync_master_json_template --verify
   python -m flextool.update_flextool.test_fixtures verify
   python -m flextool.update_flextool.canonical_databases verify
   ```

6. **Regenerate user-facing example databases from test fixtures**:
   ```bash
   python -m flextool.update_flextool.generate_canonical
   ```
   This produces `flextool/schemas/canonical_databases/*.json` files
   that are *derivations* of a `tests/fixtures/*.json` source, per
   the recipes in `_recipes.yaml`.  Currently:
   `templates_examples.json` (broad subset of tests.json) and
   `howto_stochastics.json` (full mirror of stochastics.json).

   The remaining `canonical_databases/howto_*.json` and
   `templates_time_settings_only.json` files are *authoritative for
   themselves* — purpose-specific minimal examples curated per how-to
   doc, with no derivation relationship to tests/fixtures.  This is
   intentional: how-to scenarios are curated for teaching one concept,
   while tests.json scenarios are curated for test coverage; mixing
   the two curation goals would muddy both.  These files are kept in
   sync with schema migrations via step 3 (`canonical_databases
   migrate-all`).

   CI runs `python -m flextool.update_flextool.generate_canonical --verify`
   to catch drift on the generated files.

7. **Sweep the release tags** (before a release that bumps the data version):
   `python tools/migration_sweep.py --large` migrates the shipped schema of every release tag of your clone to the
   new version and must report no error, drift or already-applied record; it also lists the descriptions that differ
   from `spinedb_schema.json`.  `python tools/make_release_seeds.py --check` confirms that the committed release
   seeds of the migration tests (`tests/update_flextool/data/release_seeds/`) still match their tags.

8. **Make the stored nodal-db file again** — `tests/input_data/nodal_files/case.duckdb.xz`.  First the head template of the converter has to be brought
   to the new data version (its `sync_head_template.py`), then `tests/input_data/nodal_files/make_case.py` makes the file; its first lines say
   how.  CI cannot do this, and the converter is not public yet: without it, ask the maintainers.  `tests/input_data/test_nodal_loader.py` fails
   until it is done.  The same holds for a new schema version of nodal-db (`SCHEMA_VERSION` in `flextool/input_data/nodal.py`).

9. **Commit all files together** — the migration code, the regenerated master template, the stored nodal-db file, and any canonical-database / test-fixture JSON diffs should land in the same commit or pull request.

### Adding a new scenario via YAML delta

For small additions (a new alternative + scenario, a few scalar
parameter values), the SpineDB editor workflow can be heavy.  An
alternative path: write a YAML delta and apply it with
`extend_tests_fixture`:

```bash
python -m flextool.update_flextool.extend_tests_fixture path/to/delta.yaml
```

The delta describes new entities, alternatives, parameter values, and
scenarios; the script validates against `schemas/spinedb_schema.json`
and against the target fixture (append-only — name collisions are
rejected) before any write.  See examples in `tests/fixtures/_addenda/`
(TBD) for the YAML format.  Use `--validate` to dry-run.

Scope: **append-only, scalar parameter values only**.  Edits to
existing entries (rename, value change) go through a `db_migration`
step.  Complex value types (time-series, maps, arrays) go through the
SpineDB editor — the script will surface a clear error pointing you
there.

If the YAML sets `regenerate_canonical: true` and the target appears
as a `source:` in `schemas/canonical_databases/_recipes.yaml`, the
relevant canonical files are regenerated as part of the same run.

### Files involved

| File | Role |
|------|------|
| `flextool/update_flextool/__init__.py` | `FLEXTOOL_DB_VERSION` — bump by 1 for each migration |
| `flextool/update_flextool/db_migration/` | Migration steps: one module per data version (`v<N>.py`), the walk over them in `runner.py` (one `elif next_version == N:` per version), shared helpers in `common.py` |
| `schemas/spinedb_schema.json` | Auto-generated — **never edit by hand** |
| `schemas/canonical_databases/*.json` | Canonical examples + templates — `templates_examples.json` is generated from `tests/fixtures/tests.json` by `generate_canonical` (per `schemas/canonical_databases/_recipes.yaml`); the rest are regenerated by `canonical_databases migrate-all` |
| `schemas/canonical_databases/_recipes.yaml` | Recipes mapping `tests/fixtures/*.json` sources to `canonical_databases/*.json` outputs |
| `tests/fixtures/*.json` | Test-suite database fixtures — regenerated by `test_fixtures migrate-all` |

### Migration code examples

The migration block uses the SpineDB API (`db` is a `DatabaseMapping`). Key imports already available in the file: `import_data`, `from_database`, `to_database`, `SpineDBAPIError`.

**Add a new parameter** (no value list):
```python
elif next_version == N:
    db.add_update_item("parameter_definition",
        entity_class_name="connection", name="reactance",
        parameter_type_list=("float",),
        description="[p.u.] Per-unit reactance of the transmission line.")
    db.commit_session("Added reactance parameter")
```

**Add a new parameter_value_list and use it on a parameter** (enum/dropdown):
```python
elif next_version == N:
    # 1. Add the value list entries (list name + each allowed value)
    add_value_list_manual(db, [
        ["my_methods", "option_a"],
        ["my_methods", "option_b"],
        ["my_methods", "option_c"],
    ])
    # 2. Create or update the parameter definition to use the list.
    #    default_value must be in database format — use to_database().
    default_val, default_type = to_database("option_a")
    db.add_update_item("parameter_definition",
        entity_class_name="group", name="my_param",
        default_value=default_val, default_type=default_type,
        parameter_value_list_name="my_methods",
        description="Choose one of: option_a, option_b, option_c.")
    db.commit_session("Added my_methods value list and my_param parameter")
```

Note: `add_value_list_manual` commits internally, so the value list is available when `add_update_item` references it.

**Add an entry to an existing parameter_value_list:**
```python
elif next_version == N:
    add_value_list_manual(db, [["existing_list_name", "new_value"]])
```

**Rename a parameter:**
```python
elif next_version == N:
    parameter_definitions = db.mapped_table("parameter_definition")
    param = db.item(parameter_definitions, entity_class_name="unit", name="old_name")
    if param:
        db.update_parameter_definition(id=param["id"], name="new_name",
            description="Updated description.")
    db.commit_session("Renamed old_name to new_name")
```

**Update only the description of an existing parameter:**
```python
elif next_version == N:
    db.update_item("parameter_definition",
        entity_class_name="node", name="penalty_up",
        description="[CUR/MWh] Updated description text.")
    db.commit_session("Updated penalty_up description")
```

### Common pitfalls

- **`NothingToCommit` error** — `db.commit_session()` raises this if nothing changed. This can happen when `add_update_item` silently finds no difference (e.g., `default_value` was passed as a plain string instead of using `to_database()`). Always convert default values with `to_database()`.
- **Value list must exist before referencing** — call `add_value_list_manual()` before `add_update_item()` that uses `parameter_value_list_name`.
- **`add_value_list_manual` commits internally** — don't call `db.commit_session()` right after it unless you have other uncommitted changes.
- **Description layout** — a description reminds the user how to use the parameter; the explanation is in the user docs. The `storage` class follows the short convention, and the other classes follow it as they are rewritten (`SHORT_CLASSES` in `tests/docs/test_description_layout.py`, which checks both conventions):
  - **First line**: the unit bracket (the tools parse it), then a short description of what the parameter is. Where an example value helps (mostly without a unit), it comes after the description: `[-] Round-trip efficiency of the storage, e.g. 0.81.` At most 160 characters.
  - **Bullets right after it**, no blank line and no paragraph, each a full sentence with a verb (`- **Works only** if ... is constant.`), at most 120 characters, ordered by importance. A `[choice]` parameter has one bullet per option (`` - `round_trip_combined_limit` (default): ... ``). No `;`-joined sentences. Name another parameter only when it must be set with this one; leave out mechanics, equations, edge cases, history and warning codes.
  - **Markdown subset**: parameter and value names in backticks, one or two key words per bullet in `**bold**`, `- ` bullets; nothing else. The parameter catalogue renders it; the Excel workbooks show it as rich text in the reference section (a row per line) and the data dictionary (bold, names in a code font one point smaller, bullets as "• ", `export_to_tabular.formatting.description_cell_value`), only the unit bracket in the description row of a data sheet (`description_unit_field`), and the full text plain with "• " bullets in the notes (`plain_description`); the assistant gets the text as it is.
  - **Shapes bullet last** (`- Constant or period.`), or for a map over other names the index bullet (`- Index: constraint name, value: coefficient.`), or for a list of names `- Array.`; the catalogue reads it. `[choice]`, `[yes/no]` and `[text]` parameters have none.
  - **At most 400 characters** in all (the option bullets of a `[choice]` parameter not counted), counted without the backticks and `**`.
  - **The earlier convention** (classes not yet rewritten): plain text, the summary line, then blocks separated by one blank line (a bullet list or a one-line paragraph), the first line at most 300 characters, every line ending with `.`, `:`, `?` or `!`.
- **Entity classes** — the main entity classes are: `model`, `solve`, `node`, `unit`, `connection`, `commodity`, `group`, `constraint`, `profile`. Relationship classes include `unit__node`, `connection__node`, `reserve__upDown__group`, etc.

## Documentation style

The user docs live in `docs/` and are built with MkDocs Material (`mkdocs build --strict`). Write them like this:

- **Plain English.** Use short sentences and everyday words. Say what the model does, not how the code is organised.
- **Exact names.** Write parameter, method and table names exactly as in the data, in backticks (`conversion_flow_coeff`, `new_stepduration`). Link to a long parameter description instead of repeating it.
- **Short paragraphs.** Split a paragraph longer than 3–5 sentences. Start each new paragraph with a few **bolded words** that say what it is about.
- **Long list items.** Keep the bullet itself to one line, then continue in paragraphs indented by 4 spaces under it. Where breaking the item would mess up the indentation, use an admonition (`!!! note` or `!!! tip`) instead.
- **Blank line before a list.** A list that follows a paragraph line directly renders as part of that paragraph. Always leave a blank line between them, also before a nested list.
- **No version history.** Describe what the current version does. Mention an older version or data version only when it still matters to a current user, for example when the database migration silently changed a behaviour.

## Pull Requests

### Branching

- Create a feature branch from `main` for your work.
- Use descriptive branch names: `fix-reserve-output`, `add-ramp-cost`, `update-excel-export`.

### What a PR Should Contain

- **Focused changes** — one feature, one bug fix, or one refactoring per PR. Don't mix unrelated changes.
- **Tests** — add or update tests for any new or changed functionality. If you're fixing a bug, add a test that would have caught it.
- **Emit changes** — a changed derive in `flextool/engine/preprocess/emit/` keeps its hand-derived tests (`tests/engine/test_emit_<family>.py`) green and, for a refactor, a byte-identical `tools/lp_snapshot.py` ([engine.md "Vectorized per-roll emit"](docs/dev/engine.md#vectorized-per-roll-emit)).
- **Updated golden files** — if your change affects solver outputs, regenerate the affected golden files and include them in the PR.
- **Updated master template** — if your change modifies the database schema, include the regenerated `schemas/spinedb_schema.json`.
- **Clear description** — explain what the PR does and why. Reference any related issues.

### PR Checklist

- [ ] Lint passes (`ruff check .`; `ruff check --fix .` applies safe autofixes)
- [ ] Tests pass locally (`pytest tests/`)
- [ ] No unintended changes to golden files
- [ ] Master template is up-to-date (If schema changed. Check [CONTRIBUTING.md updating the data structure](#updating-the-data-structure))
- [ ] Code follows existing patterns and style
- [ ] A new schema map parameter is in `TIME_AGGREGATION` (how a solve's `new_stepduration` combines it: mean, harmonic mean, sum or last) or in `NOT_TIME_SERIES` (`flextool/engine/input/_solve_step_aggregation.py`); `tests/engine/test_time_aggregation_registry.py` checks it.
- [ ] New `add_var` / `add_cstr` / schema parameter is registered in the autoscale registries (`flextool/engine/autoscale/_layer2_types.py`, `_quantity_types.py`); ran the affected tests with `FLEXTOOL_AUTOSCALE_STRICT=1`. A missing entry silently degrades the solve to an un-scaled LP — see [architecture.md "Numerical scaling"](docs/dev/architecture.md#layers-bottom-up).
- [ ] Any parameter broadcast over `(d,t)` goes through `_param_shapes` (`resolve_param_shape` / `broadcast_to_period_time` / `promote_param_to_dt`), never column-name axis detection — see [architecture.md "Parameter shapes & (d,t) broadcasting"](docs/dev/architecture.md#parameter-shapes-dt-broadcasting).
- [ ] New / changed tests build their DB from JSON or schema under `tmp_path` (no checked-in `.sqlite` dependency).
- [ ] A new `FlexData` field is written by the CSV dump (`flextool/engine/output/_dump_csvs.py`) or says why not (`tests/engine/test_flexdata_field_routes.py`).
- [ ] A changed `preprocess/emit/` derive has a hand-derived test of the changed branch; a refactor shows a byte-identical `tools/lp_snapshot.py` (see "What a PR Should Contain").

### Review Process

- PRs to `main` trigger CI tests on Linux, Windows, and macOS.
- At least one review approval is recommended before merging.
- Prefer merge commits over squash to preserve commit history.

## Release-candidate test builds

Testers run a release candidate next to the released FlexTool on the same projects.  On the candidate's branch set
`TEST_BUILD_TAG` in `flextool/project_paths.py` to `v<data version>test` (e.g. `"v85test"`); `main` and releases keep
it `""`.  With the tag set, the FlexTool window (and the runs it starts, through `FLEXTOOL_TEST_BUILD`) works on a
copy `<name>.<tag>.<ext>` of each input source, made once next to it, keeps its settings in `settings.<tag>.yaml`
and writes its results to `output_*.<tag>/` and `results.<tag>.sqlite`; command-line runs use the names they are
given.  Every build leaves `*.v<NN>test.*` files out of a project's input sources.  A copy that an earlier build of
the candidate left at the current data version with another schema (`db_migration.head.schema_differs_ro`) is kept
as `<copy>.v<version>.bak` and copied again; an original
in that state gets a warning and a message instead (`project_paths.stale_original`).  The canonical example
databases are rebuilt from their JSON in the same state, and when a newer FlexTool upgraded them
(`canonical_databases.rebuild_if_stale`).

All per-project names (result folders, results database, settings file, input copies) come from
`flextool/project_paths.py`; never write those names as literals.  Tests that depend on the tag set it themselves
(`tests/gui/test_test_build_copies.py`), so they hold on every branch.

## Releasing

A release is a version tag pushed to GitHub; `publish.yml` builds it and uploads it to PyPI.  Checklist:

1. **Version** — set `version` in `pyproject.toml` (the tag must match it).
2. **CHANGELOG** — rename `## Unreleased` to `## Release X.Y.Z (D.M.YYYY) — <short title>`.
3. **Behaviour-change registry** — in `flextool/engine/_behaviour_changes.py`, set `since="X.Y.Z"` and
   `published="D.M.YYYY"` (the heading's version and date) on every entry still `None`.  Runs on databases upgraded
   across a behaviour change print a notice naming that version and date.
   `tests/engine/test_behaviour_change_registry.py` fails while an entry is unfilled under a released CHANGELOG,
   or names a version/date with no matching heading; `publish.yml` runs it before building, so such a release
   never reaches PyPI.
4. **Test-build tag** — `TEST_BUILD_TAG` in `flextool/project_paths.py` is `""`, and the notes for testers of the
   release candidate (marked "Test version only" in the CHANGELOG and the user docs) are removed.
   `publish.yml` refuses to build while the tag is set (`.github/scripts/check_test_build_tag.py`), and
   `tests/test_project_paths.py` fails the suite while the tag is set under a released CHANGELOG.
5. **Release-only tests** — at a minor release (x.Y.0), run the `release_only` group locally
   (`pytest -m release_only -n 8`; no CI job runs it) and fix its failures before tagging.
6. **Tag** — an annotated tag `vX.Y.Z` on the release commit, pushed.
7. **polar-high** — the lower bound of the `polar-high` requirement in `pyproject.toml` must be on PyPI, or CI
   installs fail: release polar-high first when it moved past the last release.  Its upper cap is the next minor
   version; to ship a new minor, raise the cap ([Dependency caps and the canary](#dependency-caps-and-the-canary)).
8. **Solver parameter lists** — after a `highspy` pin bump, or when a newer Gurobi, CPLEX, Xpress or COPT is
   reported, run `python tools/solver_catalogue.py --write` in a virtual environment with the solver packages
   (none needs a licence).  It merges the new names into `flextool/engine/solve/solver_catalogue/*.json` (names
   are never removed) and stops on every name without a reviewed class in `tools/solver_catalogue_review.json`:
   add each one there (a note for every text parameter and every class other than the name rules'), then write
   again.  `tests/engine/test_solver_catalogue.py` fails while the installed packages and the lists differ.

A change that alters what an existing model does gets a registry entry (summary, how to silence it) and a marker
(`metadata` named `flextool_behaviour_change:<id>`) written by the database migration on upgraded databases only;
the engine calls `_behaviour_changes.notice(...)` with the entities whose results change.  When the upgrade writes
values that keep the old results (rather than the change altering them), add the id to `RESULTS_UNCHANGED`
(`run_warnings/_behaviour_specs.py`): the GUI's "database upgraded" message lists it under the other notes, not
under the changes that affect results.

## Solver

FlexTool uses the HiGHS solver, called via the `highspy` Python package (installed automatically via pip).
The input database may set only the parameters in FlexTool's list of each solver's parameters
(`flextool/engine/solve/solver_catalogue/`, written by `tools/solver_catalogue.py`; see Releasing, step 8).

## CI Workflows

Which tests run on which system, and when: [docs/dev/testing.md](docs/dev/testing.md) "What CI runs, and when".

- **`tests.yml`** — pull request to `main`: the suite on Linux (6 shards), the platform set on Windows (3) and macOS (2),
  all Python 3.14 (within the free plan's 20 concurrent jobs / 5 macOS jobs). Merge to `main`: the Linux run alone. Both
  verify that the master template is up to date. *Run workflow* on a branch does what a pull request does, or probes
  single tests.
- **`tests-nightly.yml`** — every night on `main`: the suite with the nightly tier on Linux 3.14, without it on Linux
  3.13, the platform set on Windows and macOS. **`tests-weekly.yml`** — every Saturday: the suite on Windows and macOS.
  **`tests-old-python.yml`** — on the 1st and 15th of the month: the suite on Linux 3.11 and 3.12. All three also run on
  *Run workflow*; a scheduled run skips its tests when `main` has no commits since the workflow's last successful
  scheduled run (`.github/scripts/new_commits.sh`). A failed nightly or weekly run opens or updates an issue, "nightly:
  tests fail on main" or "weekly: tests fail on Windows or macOS" (label `scheduled-tests`,
  `.github/scripts/ci_issue.py`); the next clean run closes it, and a run that only lacked runners leaves it as it is.
  None is a required check.
- **`test-shards.yml`** — the sharded run that these four call; it has no trigger of its own.
- **`ci.yml`** — on every pull request and push to `main`: the smoke gate (`Smoke (per-commit gate)`, the only check
  `main` requires: keep its name, and no path filter on pull requests), the docs check and the Tk tests, all skipped
  when only `CHANGELOG.md` changed; the axis-Enum mode LP parity run (`enum-mode`) nightly, non-gating. All on Python 3.14, like `canary.yml`, `docs.yml`,
  `publish.yml` and `old-cpu.yml`.
- **`canary.yml`** — weekly dependency canary (see below).
- **`toolbox-flextool-bundle.yml`** — manual (*Run workflow*, inputs: the Spine Toolbox ref, empty for its latest
  release; the FlexTool ref; and a release tag to attach the zip to, empty for none), and called by `publish.yml`
  after it has created the GitHub release of a tag, which then gets
  `FlexTool-<version>-SpineToolbox-<toolbox version>-win64.zip` (a failed bundle leaves the release without it; re-run
  it by hand with the tag as both FlexTool ref and release tag). It builds the Windows zip with a frozen Spine Toolbox and FlexTool. The runner's Python (3.14) only builds the
  frozen Toolbox; the Python embedded in the bundle (`_internal/Python/python.exe`, same 3.14.x, which Toolbox runs
  the FlexTool tools with) gets FlexTool and all its dependencies installed with its own pip, and
  `update_flextool.py` runs with it. FlexTool is an editable install of the bundled clone (`<bundle>/flextool`);
  setuptools writes the clone's absolute path, so `flextool/update_flextool/bundle_install.py` rewrites the
  `__editable__.flextool-*.pth` to the path relative to site-packages (`../../../../flextool`) and deletes
  setuptools' finder module, and the bundle keeps working wherever it is unzipped or moved. The workflow runs it as
  a script after moving the clone into the bundle, and "Update FlexTool" (`self_update._reinstall_if_needed`) calls
  it after every editable reinstall; it acts only when the running Python is the bundle's `_internal/Python` next to
  the clone, so venvs are untouched (tests: `tests/update_flextool/test_bundle_install.py`). The job
  ends with smoke steps: imports and `flextool.env_check` in the bundled Python, a solve of the `base` example, and
  `spinetoolbox.exe --list-items flextool` (headless). The embedded Python has no tkinter, so the FlexTool GUI does
  not run from the bundle. It also gets both polars runtimes (`polars[rtcompat]` of the installed polars, when the
  bundled FlexTool selects the default runtime on AVX2 processors); smoke steps check that the default runtime loads
  on the runner and that the compatible one imports and runs. No Visual C++ runtime is copied in: the libraries that
  need `msvcp140.dll` (highspy >= 1.15, numpy, pandas, pyarrow) carry their own, and the two that import the system
  one (pywin32's MAPI, debugpy) are removed. The bundle is slimmed before the smoke steps, which then test the slim
  bundle: FlexTool's `tests/` is left out of the clone (sparse checkout, so the self-update's `git restore` /
  `git pull` keep it out); in the bundled Python, debugpy is uninstalled (ipykernel's optional debugger; `pip check`
  is allowed to report it), and the step "Slim the bundled Python" deletes the packages' `tests`/`test` folders,
  `*.lib` import libraries and C headers, jedi's third-party stubs, unused pyarrow parts (Flight, Substrait, S3, C++
  tests), matplotlib's sample data and unused pywin32 parts (Pythonwin, help file, demos, ADO, ISAPI, MAPI); the
  frozen Toolbox is built without ipykernel, debugpy, jedi and parso (the spec's `excludes`, patched in the workflow;
  kernels run in the bundled Python) and loses Qt's software OpenGL renderer (`opengl32sw.dll`) and the same pyarrow
  parts. Kept on purpose: pip and setuptools (self-update reinstall, env_check fixes), ipykernel (Toolbox's Jupyter
  Console; FlexTool's tools run in the Basic Console, which needs only the standard library), jill (Toolbox's
  "Install Julia") and both polars runtimes. "Size report" steps print the total and the 20 largest entries before
  and after slimming, and the zipped size, also to the job summary. A smoke step starts a Jupyter kernel with the
  bundled Python and imports FlexTool in it.
- **`old-cpu.yml`** — nightly and manual, non-gating: FlexTool under qemu user-mode emulation of processors without
  AVX2 (`-cpu Nehalem`, `-cpu SandyBridge`), driven by `.github/scripts/old_cpu_emulation.sh`. It checks that polars'
  default runtime crashes there, that `env_check` and `import flextool` refuse it with the fix, that
  `update_flextool.py --skip-git` installs the compatible runtime, that the `base` example then solves, and that the
  AVX2 host still selects the default runtime. Locally (no root needed): `apt-get download qemu-user-static`,
  `dpkg-deb -x` it, then `QEMU=<dir>/usr/bin/qemu-x86_64-static bash .github/scripts/old_cpu_emulation.sh Nehalem
  <venv with FlexTool, default runtime only> <FlexTool source> <work dir>`.

## Dependency caps and the canary

Dependencies whose new releases have broken FlexTool before carry an upper
cap in `pyproject.toml`; so does polar-high, which builds every LP. The rest
(openpyxl, xlsxwriter, matplotlib, pyyaml, the GUI helpers) are uncapped.

| package | cap | why |
|---|---|---|
| `polars` | `<3` (next major) | majors change behaviour silently (2.0 broke the rolling warm-start) |
| `pandas` | `<4` (next major) | the `dev` extra only: tests use it, the program does not; floor `>=2.2.3` is spinedb-api's own requirement |
| `spinedb-api` | `<0.37` (next minor) | 0.x: minor releases break the API (0.33, 0.34, 0.36); `>=0.36.5` for the `parameter_group` table |
| `highspy` | `<1.16` (next minor) | patch releases allowed; `>=1.15.1`: from 1.15 the Windows wheel ships its own `msvcp140.dll` (1.14.0 import-crashes on Windows 10 1809 / Server 2019, HiGHS#2964) |
| `polar-high` | `<3.18` (next minor) | fixes (3.17.x) need no FlexTool release; a new minor comes with one that was tested with it |

When an older highspy crashes natively, `flextool/env_check.py` offers
`pip install "highspy>=1.15.1,<1.16"` (FlexTool's own requirement).

FlexTool also runs with a polar-high past the cap, such as a checkout you
develop: install it after FlexTool (`pip install -e ../polar-high`; pip warns
about the requirement). Each run log and `python -m flextool.env_check` then
say that this version is not tested. "Update FlexTool" and `pip install -e .`
put a version from PyPI back, so install your checkout again after them.

The weekly **canary** (`.github/workflows/canary.yml`, also runnable by hand
with *Run workflow*) lifts the caps with `.github/scripts/dependency_caps.py
lift`, installs the newest versions of everything, prints the installed
versions against the caps, and runs the whole test suite. When the
tests fail, or a capped package has a release past its cap, it opens (or
updates) the single issue **"canary: dependency drift"** (label `canary`);
a later clean run closes it. To raise a cap: wait for (or trigger) a green
canary with the new version installed, bump the cap in `pyproject.toml`, and
mention it in the CHANGELOG.

CI's other workflows install with `.github/constraints.txt`, which pins the
versions of polars, pandas and numpy CI tests (the canary ignores it), so CI
does not move to a new release between two commits. To move CI to a newer
version: a green canary with it installed, then raise the pin in its own
commit and reinstall the development venv with the constraints file.
