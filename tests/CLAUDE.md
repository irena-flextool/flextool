# Test rules (`tests/`)

- **Which tests:** your new tests and the test files that directly cover the functions you changed
  (`tools/related_tests.py` without `--run` lists candidates), and `tools/lp_snapshot.py` for the few fixtures that a model
  change can affect; `-n` ≤ 8.  No directory, `-k` keyword or `related_tests.py --run` sweeps, no "baseline before
  edits" runs, never a whole `tests/test_scenarios_*.py` module (name the scenarios by node id).  The full gate is a task of
  its own, after a whole feature (a hook refuses full-suite runs).  `release_only` tests (fringe, expensive) run only at a minor release,
  `pytest -m release_only -n 8`.  Anything that opens Tk windows (`tests/gui`) runs under `xvfb-run -a`, never on the owner's
  display.
- **Random models** compared with a model of the test's own (`tests/_random_seeds.py`, `@random_models`) are `release_only`: about weekly
  while the code that they check changes, and before a minor release, with new networks: `RANDOM_SERIES=$(date +%Y%m%d) pytest
  -m release_only -n 8 tests/model/test_*random*.py tests/engine/test_reserve_full_subunit.py`.  A fault that one finds gets a hand case in
  the ordinary suite.
- **Databases come from JSON** in `tmp_path`: `make_db` (a fixture plus a few rows) or `new_db` (a model of the test's
  own).  Pack values, find chains, compare LPs and read back with the shared helpers (`docs/dev/testing.md` "Small
  databases"), never with a copy (guarded).  Data and hand values stay in the test.  A shared run (`RunCache`,
  `scenario_run`) writes result files only with `results=True`.  Never read a
  template `.sqlite` in place: it lags the schema, and concurrent xdist opens of one SQLite file can hang a Windows
  shard.  If one must be read, open it read-only or from a `tmp_path` copy (`tests/test_invariant_guards.py`).
  The one stored database is the nodal-db file `tests/input_data/nodal_files/case.duckdb.xz`, since CI cannot make such files;
  `make_case.py` beside it makes it again, with every new data version.
  Open a mapping with `open_database_mapping`, never `with DatabaseMapping(...)`: that block leaves the engine's
  SQLite connection open, and its finalisation fails whichever later test the garbage collector runs in (guarded).
- **An input without a database**: a test of a check, a derivation or a step fills an `InputBuilder` (`tests/input_data/`).  A bare
  database needs a data version (`tests.db_utils.add_class(db, "model")`, or the shipped schema), or the loader refuses it.
- **Expected values are derived independently** — from the fixture JSON, the docs and the EQ headers, written down in
  a comment — never copied from the new code's output.  Prefer relational assertions (twin == case, warm == cold,
  constant == map, conservation).  A regression test fails before the fix and passes after.
- **A test must be able to fail:**
  - One that compares two runs of the current code names the one-sided code it guards; otherwise it compares with a
    hand value.
  - Expected counts and values are literals, never an attribute of the object under test.
  - It asserts one value a user would read; "it runs" is allowed once per command.  A replay checks what was sent.
  - Absence is asserted against the full list of names.  A missing committed file fails the test, never skips it.
  - An upgrade test starts below its step and asserts that version first.
  - A shape test gives each period its own value; a unit rule is tested with two different units in one model.
  - A window test presses the control.
  - Before calling a test redundant, break the code and see the other test fail.
- **Test economy:** add tests for result correctness (one regression test per fix that changes LP results or
  invested amounts).  Validation-only and reader fixes are proven by `lp_snapshot`; other test ideas go to
  `specs/test_proposals.md`.  Keep finer-grained tests that localise a failure even when a broader gate covers it.
- **Where a test runs** (`docs/dev/testing.md` "What CI runs, and when"; `tests/test_ci_shape.py` fails for a test in no
  run): on Linux 3.14 on every pull request; outside `tests/engine` and `tests/model` on Windows and macOS too.
  `nightly_heavy`: at night on Linux 3.14 only, when a faster test of the same behaviour stays on the pull request.
  `platform`: a test of those two folders whose outcome can depend on the system.  `dev_tools`: static guards and tests
  of our tools, Linux 3.14 only.
- **Goldens** change only with an explanation: `tests/expected/REGEN_LOG.md` entry, named scenarios only.
- **Folders** are named by what is tested (`tests/model/`, `tests/engine/<area>/`), never by implementation layer;
  avoid a basename that already exists elsewhere under `tests/` (collection clash).
- **Flakes:** check across separate processes (a loop of single pytest runs), since hash order differs per process.
- **`tests/ci_durations.json`** (the seconds that balance the CI shards) is written by `tools/ci_durations.py` from CI
  runs (`--local`: estimates of new modules), never by hand: a new module needs no entry, a deleted module loses its line (`test_ci_shard.py`).
