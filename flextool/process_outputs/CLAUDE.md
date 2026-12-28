# Output rules (`flextool/process_outputs/`)

- **Vectorized, set-based calculations.** Build the column set first (`Index.intersection`, membership in
  `s.process_unit` / `s.process_connection` / `s.node_state`), then one vector op (`.mul`,
  `.groupby(level=...).sum()`).  No Python loops over entities, periods or time steps; the only accepted loop is over
  the small fixed list of named cost categories.  Output units come from `_output_meta`.
- **Unrealized cells are empty, never 0.** The `invested` / `divested` cells of an (entity, period) that was
  invest-eligible but not realized (e.g. a rolling slice superseded by another roll) are empty: 0 would mean "the
  model decided zero".  Don't `fillna(0)` them; a golden with 0 there is wrong (regenerate, note it in
  `tests/expected/REGEN_LOG.md`).
- **Comparison / dispatch identity is the output-folder name** (e.g. `S2_Dry_1`), applied at the load boundary
  (`combine_parquet_files`, `plan_union.union_raw_data`, `combine_dispatch_mappings`, the viewer's
  `_load_dispatch_data`), not the model scenario name in the parquet.  The run-index suffix flows to legends and file names on purpose.
- **Row and column order is kept as built.** The plots show periods, steps and FlexTool's own categories in the order
  of the result table, so write them in timeline order (and categories in the order to show), never in text order.
- **Plots read polars.** `flextool/plot_outputs/` does not import pandas; `_plot_frames.py` is the one adapter from the
  pandas results of a run.  A change of what a plot shows or of the saved plan raises `PLAN_SCHEMA_VERSION`; prove a
  change of the plot code with `tools/plot_snapshot.py`.
- **Raw results of a solve go into its block.** A parameter or set that varies by solve is one entry in
  `_solve_parameters.py` / `_solve_sets.py`; a report goes to `RollBlock.report`.  They are read through `StoredRolls`
  (`roll_store.py`, one file per run), never written to a file of their own.  The files per table and roll exist only with
  `--csv-dump` and in the tests; no program reads them.
