# Database schema and migration

FlexTool's input data lives in **Spine databases** (SQLite plus a thin
Python layer from `spinedb_api`). The schema — entity classes, parameter
definitions, value lists, alternatives — is **template-driven**: every
JSON file under [`flextool/schemas/`](https://github.com/irena-flextool/flextool/tree/main/flextool/schemas)
(consolidated from the older top-level `version/` and `textual_templates/`
directories) represents one snapshot of the schema. Migrations chain
those snapshots forward, so a user's database can always be brought up
to the latest version without losing data.

This page is a pointer for developers who need to read or modify the
schema. For the user-facing meaning of individual parameters, see
[Model parameters](../reference/index.md). For where this DB sits in the
overall data flow, see [`architecture.md`](architecture.md).

## The current schema

The canonical, fully-populated snapshot is:

```
schemas/spinedb_schema.json
```

It lists every entity class, parameter definition, default value, value
list, alternative, and parameter-group assignment that FlexTool knows
about at the current version. New empty input databases are built from
this file. The GUI's parameter-group picker (see
[`excel_interface.md`](../excel_interface.md) for the same groupings
used in the Excel layer) reads its categorisation from here.

Its `extensions` section tags each class, definition, value-list entry and parameter group that belongs to a
database extension (one extension per item; untagged items are core) and lists each extension's dependencies.  It
is generated from the rules in `flextool/update_flextool/extensions.py` (`EXTENSIONS`: classes, definition name
patterns, single `(class, name)` definitions, whole value lists and single entries) and never imported into a
database (`extensions.import_sections`).  The extensions: `user_constraints`, `reserves`, `transfer_physics`, `complex_investments`, `stochastics`, `complex_solves`.

A database records its extensions as `flextool_extension:<name>` metadata (value: the data version they were
written at).  `initialize_database(schema, db, extensions=None)` writes core and the chosen extensions (`None`:
every one, `()`: core only) with that list; `extensions.add_extensions` (`flextool-extensions add`) adds the missing
items of an extension from this file to a database at the current version.  Data version 88 marks every extension
installed in every upgraded database.  From 88 on the list decides: a step part of an extension runs only under
`common.extension_installed(db, name, requires=...)` (which stops the migration when an installed extension lacks a
required definition), the shared adders of `common.py` skip the items of extensions the database lacks, and
`head.schema_differs_ro` compares a database with core plus its installed extensions.
`tests/update_flextool/test_extension_install.py` runs every step after 88 and a migration on a
core-only database and checks that its schema does not grow.

A description that names an item of an extension has variants: in this file the description is
`{"base": text, "variants": {"<ext>+<ext>": text}}` (keys sorted, joined by `+`; the base is the text for none of
the extensions it names).  The rule is `extensions.DESCRIPTION_VARIANTS` (the texts of every combination but the full
one, which is the text the migration writes and the sync takes from the migrated template).  Every reader of the
description column resolves it (`extensions.resolve_description`; `import_sections(template, installed)` for a
whole template); `install_into` rewrites a present description that still has the variant of the old list.
`tests/update_flextool/test_extension_descriptions.py` checks, for every combination of the extensions, that no
description a database gets names (in backticks) an item that database lacks.

A self-describing workbook of data version 88 or later keeps its extensions on import whatever the import path:
the import plan tells the importer its target is new (`--new-target`), and
`write_self_describing_to_db.import_sheets` installs what the workbook lists or holds data of into a
target at the current version, and leaves the rest out of a target the v25 template and the pre-migration through 88
gave every extension (`extensions.leave_out_of_new`, which refuses an extension whose items hold data).  Without
`--new-target` the importer refuses a workbook that is not at the data version of its target
(`workbook_import.refuse_other_version`).

The current target version is the integer constant `FLEXTOOL_DB_VERSION`
in [`flextool/update_flextool/__init__.py`](https://github.com/irena-flextool/flextool/blob/main/flextool/update_flextool/__init__.py).
The same constant is read at write time by
`flextool/process_inputs/write_to_input_db.py`, so the schema version a
fresh write announces matches the migration target.

Output-side settings databases are seeded from their own templates:

- `output_settings_template.json`, `output_info_template.json` — output config seeds
- `comparison_settings_template.json` — scenario-comparison config seed

## Migrations

`flextool/update_flextool/db_migration/` walks a user's database
forward through versioned steps (`runner.py`; one module per step, e.g.
`v79.py`, shared helpers in `common.py`). Each step either:

- imports a small `flextool_template_v<N>.json` snapshot (e.g.
  `flextool_template_rolling_window.json`,
  `flextool_template_lifetime_method.json`), or
- runs a hand-written Python step that adds/removes/renames specific
  entity classes, parameter definitions, value lists, or alternatives.

The chain is **forward-only** — there are no down-migrations. Each
step commits its own changes, but `model.version` is stamped **once, at
the end of the chain**: a chain that stops part way leaves the database
at its old version with the earlier steps committed, and the next run
repeats every step from there.

**All or nothing.** `migrate_database` copies a local file to
`<db>.premigration.bak` before the first step and moves that copy back
(one atomic `os.replace`) when any step fails or the migration is
cancelled (`flextool/update_flextool/migration_backup.py`; the window's
upgrade in `gui/db_version_check.py` holds the same copy and passes
`backup=False`).  When another program has saved in the file meanwhile,
both files stay, or the file alone when the migration has saved nothing
in it yet (`State` in `other_programs.py` lists the cases; code of a migration that writes by
its own `sqlite3` connection wraps it in `own_connection`, or it counts as
another program). Only a killed process bypasses the restore; then the
copy stays, and the next migration of the file refuses to start until
it is put back or deleted.

**Every step must converge on a rerun.** Because a kill can stop the
chain anywhere, a step rerun on its own partial result must give what
one clean run gives (reruns compare equal in
`tests/update_flextool/test_interrupted_migration_steps.py`):

- recompute from what is still in the database and skip keys already
  written; never overwrite a value an earlier run of the step wrote;
- a step that removes many rows uses `_remove_items_bounded` (one
  `DELETE` is limited to 400 runs of ids: SQLite's expression depth and
  bound-variable limits). It commits in batches when the removal is
  large, so the step must also converge from **any batch**: write what
  replaces the removed rows before the first removal (the v56 yes/no
  stage), decide what to remove before a rename that hides it (v70), and
  recognise its own half-done state (v58's same-name flowGroup).

!!! note "Idempotent commits"
    Migration steps wrap their `commit_session` calls in `_commit_step`,
    which swallows `spinedb_api.exception.NothingToCommit`. A step that
    was already applied by an earlier partial run is treated as a
    no-op rather than a fatal abort, so later steps run normally.

Skim `_apply_step` in `db_migration/runner.py` to see the full chain;
each step is in its version's module.

### Recent schema versions

A few recent steps worth knowing about (the chain in `db_migration/runner.py`
is the authoritative inventory):

- **v52 — multi-solver selection parameters.** Adds the
  `solve_advanced` parameter group on the `solve` entity (`solver`,
  `solver_io_api`, `solver_options`, `solver_time_limit`,
  `solver_mip_gap`, `solver_threads`, `solver_log_level`) so each
  solve can dispatch to a different LP / MIP solver. (Several of these
  were later folded or removed at v56 — see below.) See
  [Solver selection](../solvers/index.md) for the user-facing story.
- **v54 — `storage_binding_method` array → scalar.** The previously
  array-valued parameter is collapsed to a single scalar via a
  priority-based reduction. Array values were previously summed
  silently in `nodeBalance_eq`; the v54 step rejects that pattern at
  ingestion and the single scalar enforces the one-method-per-storage
  invariant (per node before v85).
- **v55 — `storage_binding_method` rename + value_list extension.**
  Renames the three legacy members (`bind_within_timeset` →
  `bind_within_timeblock`, `bind_using_blended_weights` →
  `bind_within_solve_blended_weights`, `bind_within_model` →
  `bind_within_solve`) and adds two new variants
  (`bind_within_period_blended_weights`,
  `bind_forward_only_blended_weights`) plus the orthogonal
  aggregation method `bind_intraperiod_blocks`. The migration also
  refreshes the parameter description text. See
  [Model parameters](../reference/index.md) for the user-facing enumeration
  and silent-degrade behaviour.
- **v56 — solver-knob consolidation.** Retypes `solve.solver_arguments`
  to a 1d-map (solver option name → value) and folds the v52-era
  per-solve solver knobs into it or onto CLI flags: `solver_options`
  folds into `solver_arguments`; `highs_method` / `highs_parallel` /
  `highs_presolve` fold into the `solver` / `parallel` / `presolve`
  keys of `solver_arguments`; `solver_threads` → `--highs-threads`,
  `solver_log_level` → `--solver-log-level`, `solver_time_limit` →
  `--solver-time-limit`, `solver_io_api` → `--matrix-file-format` (since removed: it had no effect), and
  `use_row_scaling` → the `--scaling` CLI flag (env `FLEXTOOL_SCALING`).
  The surviving `solve_advanced` DB parameters are `solver`,
  `solver_arguments`, `solver_mip_gap`, and `solver_precommand` (not used: never run, kept only so that
  older databases still read; item 236). See
  [Solver selection](../solvers/index.md).
- **v85 — the storage class.** Adds the `storage` class with `storage__node`,
  `storage__profile`, `group__storage`, `reserve__upDown__storage` and `flowGroup__storage`; moves the
  storage parameters from `node` / `node__profile` to it (`existing` → `number_of_existing_storages`,
  `virtual_unitsize` → `unit_size_energy`, `invest_cost` / `fixed_cost` → `_energy`), removes
  `storage` from `node_type` and renames the connection `transfer_method` *exact* to
  *exclusive_mip*. Each storage node becomes a *node_is_the_storage* storage of the same name
  (per scenario where sizes differ); the migrated database is kept as `<name>.v84.bak`.
  See [Storages](../reference/storages.md).
- **v86 — lifetime_method default, nested plans.** `lifetime_method` (unit, connection, storage)
  defaults to *reinvest_choice*; the step writes *reinvest_automatic* in each alternative that holds a
  `lifetime_technical` without a method, unless a scenario ranks a method of the entity below that
  alternative (printed and left undecided; notice W-0642), and marks databases with a period map of
  `existing` plus a lifetime, age or salvage (notice W-0644). `storage_nested_fix_method` (and its value
  list) is `storage_nested_method`, with the member *follow_quantity* and
  `storage_nested_shortfall_penalty`; `fix_storage_periods` is `plans_to_lower_solve_periods`; new
  group parameter `co2_max_nested_method`.

A separate hand-coded step (independent of the numbered chain)
migrates legacy databases that carried `has_storage = yes` without
`has_balance = yes`, retagging the node as `node_type = storage` so
the v4 single-`node_type` convention takes hold; v85 then turns such a node into a
*node_is_the_storage* storage (`storage` is no longer a `node_type` value).

## CLI: `flextool-migrate-database`

```
flextool-migrate-database path/to/input_data.sqlite
```

Implemented in [`flextool/cli/cmd_migrate_database.py`](https://github.com/irena-flextool/flextool/blob/main/flextool/cli/cmd_migrate_database.py).
Runs the migration chain idempotently against the given SQLite file.
Re-running on an already-current DB is safe — every step is a no-op.

## `initialize_database`

`flextool/update_flextool/initialize_database.py` creates a fresh empty
database from a JSON template (defaults to
`schemas/spinedb_schema.json`). Used by:

- the GUI's *Add empty input DB* action,
- `update_flextool` when `input_data.sqlite` is missing,
- session-scoped pytest fixtures that need a clean DB.

## `update_flextool` / `self_update.py`

The user-facing updater is implemented in
[`flextool/update_flextool/self_update.py`](https://github.com/irena-flextool/flextool/blob/main/flextool/update_flextool/self_update.py).
On each run it:

1. In an editable git checkout (not with `--skip-git`): put back the shipped
   tracked files under `.spinetoolbox/` that Spine Toolbox rewrote (the tool
   specifications; `project.json` only when the update runs in the checkout, the
   user's copy is merged back afterwards) and `git pull --ff-only` (a branch
   that follows the unrelated FlexTool 3.x `master` gets the `git switch main`
   instruction); then
   `pip install --upgrade [-e]` to refresh the dependencies.  Elsewhere (a PyPI
   install) it says how to upgrade FlexTool and goes on with the folder's files.
2. Seed the missing runtime files and rebuild stale template and example
   databases (`ensure_runtime_files`)
3. Run `migrate_database` against `input_data.sqlite` and the Spine Toolbox
   project's *Input data* database; one that cannot be migrated is listed and
   the update exits with 1

The window's *Update FlexTool* button runs `addons.update_steps` (`install_info.upgrade_steps` with the installed add-ons) instead.

## Adding a schema change

A typical workflow when introducing a new parameter or entity class:

1. Pick the next free version number `N` (one above the current
   `FLEXTOOL_DB_VERSION`).
2. Either add a small `schemas/pre_v26/flextool_template_v<N>.json` snapshot
   that imports cleanly via `spinedb_api.import_data`, or write a
   hand-coded `add_parameters_manual` / `remove_parameters_manual` /
   `add_value_list_manual` / `add_relationships_manual` step. Recent
   steps in `db_migration/` (e.g. `v83.py`) are good templates; put the
   step in a new module `db_migration/v<N>.py`.
3. Append the new step to the `while next_version <= new_version:`
   chain in `db_migration/runner.py` (`_apply_step`).
4. Bump `FLEXTOOL_DB_VERSION` in
   `flextool/update_flextool/__init__.py`.
5. Mirror the change into `schemas/spinedb_schema.json` so freshly
   initialised DBs land at the new schema directly. The
   `sync_master_json_template.py` helper (CI runs it with `--verify`)
   checks that master is consistent with the migration chain.
   An item that belongs to an extension needs a rule in `EXTENSIONS`
   (`flextool/update_flextool/extensions.py`) before you regenerate; a
   new definition on an extension's class is tagged by the class rule.
   A step part that adds or changes an extension's items runs under
   `if extension_installed(db, "<name>", requires=[...]):` (`common.py`).
   A core description that names an extension's item gets a rule in
   `DESCRIPTION_VARIANTS` (the guard test names the ones that need it).
6. Add a test if the migration is non-trivial — see
   [`testing.md`](testing.md) for where to put it.

**A new value in a value list** (for example a new combination of `reduce_system_detail_methods`) also needs a
migration step and a version bump: value lists live in each database, so existing databases only get the value
through `add_value_list_manual`. No data is rewritten. The engine side must accept the value too (for the three
detail-reduction lists: `REDUCE_UNIT_DETAIL_METHODS` / `REDUCE_SYSTEM_DETAIL_METHODS` /
`REDUCE_NETWORK_DETAIL_METHODS` in `engine/input/_solve_accessors.py`, and `UNIT_PARTS` / `SYSTEM_TOKENS` /
`NETWORK_FIELDS` in `engine/preprocess/_reduce_detail.py`).

!!! tip
    Steps that touch existing rows should be tolerant of partial state:
    use `update_item` / `add_update_item` so re-applying the step on a
    DB that has already been migrated is a no-op.

## Related pages

- [`architecture.md`](architecture.md) — overall data flow from input
  DB through the engine to outputs
- [Model parameters](../reference/index.md) — user-facing parameter docs that
  follow the schema groupings
- [`excel_interface.md`](../excel_interface.md) — where the
  parameter-group picker also surfaces
