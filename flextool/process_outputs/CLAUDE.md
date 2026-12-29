# Output rules (`flextool/process_outputs/`)

- **A result is a `ResultTable`** (`flextool/result_table.py`, whose docstring is the reference): text labels of the rows and
  columns as polars frames, the values beside them; an empty cell is null, never NaN.  `write_outputs` puts it in the order
  of the run and writes every file from it.  The calculations (`calc_*`) and the output functions (`out_*`) get `par`, `s`, `v`, `r` from
  `post_process_results`: a parameter, variable or result is a `ResultTable` (a series: a total), a set a polars frame of its labels.
  They are so from `read_*` on: a column level of whole numbers (a tier) is text too.
  - **A new table:** the engine hands `RollBlock.report` a long polars frame; an `out_*` function returns
    `[(ResultTable.from_long(report, rows=["period", "time"], columns=["node"], value="value", name=NAME), NAME)]`.  Then
    `ALL_OUTPUTS`, `OUTPUT_DIMS` / `OUTPUT_TRANSFORM`, `_output_descriptions`, a field of `TimeSeriesResults`
    (`scenario_comparison/data_models.py`: without it the comparison leaves the table out), and
    `reduced_cells.FEATURE_TABLES` when a solve can leave the feature out.  Text (the name of an outage) goes into a table
    of its own.
  - Labels are never null: a frame with a null label, or with a value outside `all_rows` / `all_columns`, is refused.
  - **Say what a missing partner means:** `missing="error"` (default), `"empty"` or `0`, in `times`, `ratio`, `plus`, `minus`,
    `on_rows`, `times_column`, `pick`.  An empty cell of a partner that is there makes the result empty; sums skip empty cells.
    A ratio to 0 is empty (`by_zero=0`: 0).
  - **Two step tables need not have the same rows.**  A run of one solve has its parameters (and what is made of them alone) for every step the solve
    sees, its variables and flows for the realized ones; with several solves both are cut.  So `on_rows` before `plus` / `minus`; a cost table has the other
    steps as empty rows, and their period is 0 in the period tables.  Try `look_ahead_periods` of `tools/result_snapshot.py`.
  - **A new cost** goes into `OPERATING_COSTS` or `PENALTY_COSTS` of `calc_costs.py`, whose docstring names the other two places.
  - **From steps to a year** only with `_annualize.annualized`; a period with a share of a year but no realized step is an empty row.
  - polars leaves out `+ 0.0`: use `without_negative_zero()`.  `group_by` and joins need `maintain_order`.
  - Prove a change that should not change results with `tools/result_snapshot.py`.
  - **Text tables** go through every writer; a results-database parameter of one is a line in `SPINEDB_OUTPUT_SPEC` as any other.
  - Code that creates millions of objects (cells, map values) runs under `common_utils.garbage.no_cycle_collection`.
- **A solve with integers has no duals:** a writer of duals in `write_all_variables` gets the block `duals`, never `block`, and its variable is named `v_dual_*`
  (`_no_duals.py`): its cells are then empty, never 0.
- **A yearly value counts the time step weights** (`_annualize.annualized`): energy, capacity factors, averages of units online.
- **Vectorized, set-based calculations.** Build the frame of the column labels first (a join of the table's `columns` with the sets), then
  `pick` them and use one operation of `ResultTable`.  No Python loops over entities, periods or time steps; the only accepted loop is over
  the small fixed list of named cost categories.  Output units come from `_output_meta`.
- **Unrealized cells are empty, never 0.** The `invested` / `divested` cells of an (entity, period) that was
  invest-eligible but not realized (e.g. a rolling slice superseded by another roll) are empty: 0 would mean "the
  model decided zero".  Don't `fillna(0)` them; a golden with 0 there is wrong (regenerate, note it in
  `tests/expected/REGEN_LOG.md`).
- **Comparison / dispatch identity is the output-folder name** (e.g. `S2_Dry_1`), applied at the load boundary
  (`plan_union.side_by_side`, `combine_dispatch_mappings`), not the model scenario name in the parquet.  The run-index suffix flows to legends and file names on purpose.
- **Row and column order is kept as built.** The plots show periods, steps and FlexTool's own categories in the order
  of the result table, so write them in timeline order (and categories in the order to show), never in text order.
- **No pandas and no pyarrow, here or anywhere in the program** (guarded; a test's pandas tables go through
  `tests/_support/result_frames.py`).
- **Plots, the comparison, the window, the assistant and the calibration read result tables:** `long_table.plot_tables` takes
  the result tables of a run, `lean_parquet.read_lean_parquet` reads one from its file.  A table that a dispatch or ramp plot
  reads is in `data_models.DISPATCH_TABLES`.  A change of what a plot shows or of the saved plan raises `PLAN_SCHEMA_VERSION`; prove a
  change of the plot code with `tools/plot_snapshot.py`.
- **Raw results of a solve go into its block.** A parameter or set that varies by solve is one entry in
  `_solve_parameters.py` / `_solve_sets.py`; a report goes to `RollBlock.report`.  They are read through `StoredRolls`
  (`roll_store.py`, one file per run), never written to a file of their own.  The files per table and roll exist only with
  `--csv-dump` and in the tests; no program reads them.
