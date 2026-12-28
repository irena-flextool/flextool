# Removed features

Features removed or shelved on purpose. Restore from git if ever needed; do not revive without the owner.

Each line: name — what it did — why removed — commit to restore from (the removal commit's parent, `<sha>^`).

- `--write-to-ods` (comparison, with its comparison-settings key) — was to write the combined results as an `.ods`
  file — it did nothing; LibreOffice opens the `.xlsx` — `00528df5a^`.
- `--show-plots` (comparison, with its comparison-settings key) — was to show the plots on screen as well — the
  figures are drawn without a display (Agg), so it could show nothing — `00528df5a^`.
- `_dispatch_metadata.json` — a per-result-folder file the output writer and the comparison wrote for the dispatch
  plots — no reader used it (the viewer's reader was never called) — `7dbd9b2e5^`.
- `--output-spreadsheet` (run) — a workbook path option — no code read it; `--write-methods excel` writes the
  workbook — `e7726fbef^`.
- `flextool-write-outputs` raw-CSV mode and its `--input-db-url` — wrote outputs from the engine's raw CSV files
  instead of the parquet results — it always crashed; the command now always replays parquet — `e7726fbef^`.
- `--over-build-tightness` (calibrator) — a tolerance for over-building in the calibration guard — replaced by
  `--stall-fraction` in the guard redesign, nothing read it and the window never sent it — `28b3f309a^`.
- `--region` (run) and `flextool/decomposition/` — wrote one Benders region's inputs to `input_region_<group>/` and
  stopped — its region rules differed from the regions the Benders solve builds, so it did not show what a region
  solves; the Benders run log lists the regions — `22c626d6c^`.
- `combine_scenario_parquets` (`flextool.scenario_comparison`) — combined the parquet results of several scenarios
  into comparison files — no caller but tests; the comparison command builds those files — `eb1e7880a^`.
- `imported_solver_config/` adoption — the window renamed a 4.4 development build's `imported_solver_config/`
  folder of an imported project to `solver_config/` — compatibility for a development build only — `f97887955^`.
- `execution_limits` / `max_workers` in `projects.yaml` — global execution limits — loaded and saved but never
  read (the project's own limits apply); an existing key is ignored and dropped on the next save — `23488fbab^`.
- CSV reload (`flextool/engine/_csv_reload/`, tests in `tests/csv_reload/`) — rebuilt a model from a CSV dump without
  the database, and wrote a solve's outputs from an MPS file and a solution file — nothing used it and it had fallen
  behind the engine; the CSV dump stays — `9fecdadcb`.
- Files of `--csv-dump` that nothing read: the entity lists `entity`, `node`, `process_unit` and `process_connection` of
  `FlexData.dump_csvs` (a run's dump has the run's own tables of the same names), the wide unit sizes
  `input/p_entity_unitsize.csv` (`solve_data/p_entity_unitsize.csv` has them, one row each) and the
  always empty `solve_data/solve__p_entity_pre_existing.csv` — duplicates — `9fecdadcb`.
- `include_existing_fixed_cost` (`build_flextool`, with the FlexData fields `ed_existing_salvage_credit` and
  `ed_existing_replacement`) — added the fixed cost, the replacements and the salvage credits of existing capacity to
  the objective, a constant — no run set it, only tests did; the cost tables report the same amounts — `8f343bd61`.
