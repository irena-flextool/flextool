# Data-structure and migration rules (`flextool/update_flextool/`)

- **Migration from any past version must work.** A step that crashes on a valid database is a bug and is fixed,
  even in a released step (hot-patch) — with a migration test.  A step is never loosened to tolerate a malformed
  source file (e.g. one hand-edited to carry both old and new names): fix that file instead.
- **A null or an empty map is a value**; a step never filters it out (a null can cancel a value of a lower alternative).
- **One data version per release.** The version under development has one step (`_migrate_v<N>_schema_batch`),
  edited and extended in place until the release ships; never add a second step or a later version for the same
  release, and no code that repairs development-stamped databases.  Branch code migrates only copies in tmp
  folders, never a real database.  Repository databases (fixtures, canonical JSONs, seeds) are regenerated with the
  finished step before the release (`CONTRIBUTING.md` "Updating the Data Structure").
- **A schema rename** updates the engine readers, `PARAMETER_TYPES` (the new name only: every run migrates first,
  so no reader meets the old one), the migration step in `db_migration/`, and — for a parameter on an exported
  class — `split_params` in `flextool/export_to_tabular/export_settings.yaml` (or its exempt list;
  `TestSplitParamsSchemaSync` in `tests/test_export_to_tabular.py` catches drift).
- Versions ≤ 24 use the `_pre_v26_template` JSON path, ≥ 25 the add_update_item path; the one canonical v25 template
  is `flextool/schemas/pre_v26/flextool_template_v25.json`.
- `db_migration/` is a package: one module per data-version step (`v01_v25` .. `v83`, `v84_branching`, `v85`, `v86`, `v87`, `v88` with its part `v88_separate_dispatch`, `v89`, `v90` with its part `v90_names`, `v91`; `v87_layout` combines the descriptions v87 lays out from its parts `v87_layout_units`, `v87_layout_connections`, `v87_layout_system`), shared
  helpers in `common.py`, the walk over the steps in `runner.py` (one `elif next_version == N:` per version), the
  rerunnable step of the current version and its read-only checks in `head.py`; the public names in `__init__.py`.  A new version is a
  new `v<N>.py` and one elif in `runner.py`.  A module split is proved with `tools/split_check.py`.
- **Extensions** (`extensions.py`): every schema item is core or in ONE extension.  A new class, definition or
  list entry of an extension gets a rule in `EXTENSIONS` (a class tags its definitions and the relationship classes
  that have it as a dimension); `sync_master_json_template` writes the `extensions` section of `spinedb_schema.json`.
  That section never goes into a database: a new `import_data(**template)` site uses `extensions.import_sections`.
  From data version 88 the database's installed list decides, never the items it happens to have: a step part
  that adds or changes an extension's items runs under `common.extension_installed(db, name, requires=...)`; new
  definitions and list members go through the shared adders of `common.py` (they skip uninstalled extensions).
  `test_extension_install.py` runs every step after 88 and a migration on a core-only database: its schema
  must not grow.  A description naming an extension's item gets variants (`DESCRIPTION_VARIANTS`; the shipped JSON
  then holds `{"base", "variants"}` in place of the text): read the description column of the shipped schema only
  through `resolve_description` / `import_sections`; `test_extension_descriptions.py` is the guard.  A step that
  writes or replaces such a description writes the variant of the database's list (`resolve_description(text,
  read_installed(db))`), never the full text into a database without the extension.
