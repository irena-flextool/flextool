# CLAUDE.md

FlexTool: an energy-system optimisation model.  The engine (`flextool/engine/`) reads a Spine database, builds an LP
with polar-high and solves it with HiGHS.  Folder-level `CLAUDE.md` files (engine, model, emit, solve,
update_flextool, process_outputs, gui, tests) load when you work in that folder and hold that area's rules.

## Read only what the task needs
- `docs/dev/architecture.md` (whole system, cross-cutting invariants) and `docs/dev/engine.md` (engine internals)
  start with a "Where to read" table: read the sections it names for your kind of task, not the whole file.
- Large modules: `~/venv-spi/bin/python tools/code_index.py <file>` (or `--find <name>`), then read the line range.
  The LSP tool (pyright) gives go-to-definition, find-references and hover without reading whole files.
- `CONTRIBUTING.md`: dev setup, schema changes and migrations, the PR checklist.

## Tools
- Python: `~/venv-spi/bin/python`.  `ruff check .` (rules in `pyproject.toml`; CI runs it).
- Tests of a task: your new tests, the test files that directly cover the functions you changed, and ruff.  No sweep at
  the end; the full gate (whole suite, LP corpus, message snapshot) is a task of its own, after a whole feature.
- `tools/related_tests.py` (without `--run`): lists the test modules that import what you changed or name its equations.
  They are candidates to choose from, not a list to run.
- `tools/lp_snapshot.py`: proves what a change does to the LP (byte-identical for refactors; every diff explained).
  It builds the engine of the checkout it sits in (it sets `PYTHONPATH` and checks the import); run the tool of the
  tree you changed.  Other `tools/*.py` and `python -c` in a worktree still need `PYTHONPATH=<worktree>`.
- `tools/message_snapshot.py`: the same for what a run says up to its first LP (warnings, log lines, errors), for a
  change of the input reading or checks; in a task only the cases of the changed message (`--cases a,b`).
- Hooks (`.claude/settings.json`): a Stop hook runs ruff and the static guard tests on the dirty tree you work in; a
  Bash hook refuses full-suite pytest runs and more than 8 workers (pass `-n 8` or fewer: the addopts default is
  `-n auto`); deny rules block destructive git.  A refusal explains itself.

## Rules for every change
- No shortcuts.  Nothing deferred to TODOs or later phases; a real blocker is reported, not worked around.
- Grep for an existing helper before writing one; never duplicate a helper across modules.
- Module size (ratchet in `tests/test_invariant_guards.py`): put code where it belongs by topic; when that module
  is over its limit, raise its `LARGE_MODULES` entry and say why in the commit.  Never split code out just to get
  under the limit; an oversized module is refactored as a planned task.
- Delete what a change makes obsolete — the old code path, its helpers, tests and docs — in the same change.  An old
  database name lives only in the migration step that renames it: every run migrates first, so no reader meets it.
- No new dependencies: polars / numpy only, also for packages that arrive transitively (scipy via spinedb-api).
- Never make a test pass by loosening it (tolerance, skip / xfail, deleted assert, golden regenerated "to match");
  report instead.  Expected values are derived by hand from the fixture and the docs, never copied from new output.
- Windows (CI runs it, local runs don't): no file names built from reprs or free text; compare `Path` objects, not
  path strings; close sqlite / DatabaseMapping handles in `finally`; replace an existing file with
  `flextool._atomic_write.write_text_atomic` (temp file, `os.replace`, sharing retry); `encoding="utf-8"` on text
  I/O and subprocess (ruff checks `open()`).
- User-facing text (docs, CHANGELOG, messages, templates): a CHANGELOG entry under the release being built; no
  private model names (a local pre-commit hook checks); no session labels ("critique #2", "fix 4(b)") in code,
  comments or test names — describe the behaviour.  Questions and decisions for the owner never go in commits, PRs,
  CHANGELOG or code.
- Git: the owner edits in parallel.  A dirty file outside your working set is their work: leave it alone, never
  revert or stash it; stop only if a file you must edit is dirty.  Stage explicit paths.  `specs/`, `projects/` and
  `_audit_reports/` are local folders (gitignored).
- Terms: *scenario* = one model instance (never a roll, level or branch); *forecast* = a stochastic branch;
  *solve / roll* = one LP run of a solve hierarchy; `full_dt` = the union of `(d,t)` over the rolls of a solve.

## Invariants (detail in the folder CLAUDE.md; checked where noted)
1. New `add_var` / `add_cstr` are registered in the autoscale variable / constraint registries, which Layer 2
   reads on every solve; new schema parameters get a `PARAMETER_TYPES` entry, which serves the docs build and the
   assistant (Layer 2 never reads it) — `engine/model/CLAUDE.md`; `test_registry_coverage`, strict mode on in tests.
2. A parameter's `(d,t)` shape comes from `_param_shapes`, never from column names — `engine/CLAUDE.md`;
   `tests/test_invariant_guards.py`.
3. Tests build their DB from JSON, never read a template `.sqlite` — `tests/CLAUDE.md`; invariant guards.
4. Schema renames update readers, `PARAMETER_TYPES`, the migration and `split_params` — `update_flextool/CLAUDE.md`.
5. An emit refactor leaves the LP byte-identical — `engine/preprocess/emit/CLAUDE.md`; `tools/lp_snapshot.py`, the scenario
   goldens (`tests/expected/`) and the hand-derived emit tests.
6. A new FlexData field is written by the CSV dump or says why not — `tests/engine/test_flexdata_field_routes.py`.
7. All of FlexTool reads an input database only through the loader (`load_input`, `flextool/input_data/spine.py`), a run once:
   everything after it takes the run's `InputData`.  The exceptions, each with its reason (migration, version probes, writers,
   the W-0490 check of a run until 5.0.0), are the list `_MAY_OPEN_A_DATABASE` in `tests/test_invariant_guards.py`;
   `tests/input_data/test_run_input.py` (one open).
   Input data is written only by `flextool/input_writer/` (`write_input`: one commit, all or nothing; exceptions: `_MAY_WRITE_A_DATABASE`).
