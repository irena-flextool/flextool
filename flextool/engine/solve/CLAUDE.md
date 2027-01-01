# Solve rules (`flextool/engine/solve/`)

- **Acceptance** (`_acceptance.py::classify_acceptance`): kOptimal is accepted; kUnknown (crossover-off IPM) is
  accepted as near-optimal only when primal feasible and the primal-dual gap is small (`FLEXTOOL_ACCEPT_*` knobs,
  `docs/dev/env_vars.md`).  Without diagnostics (commercial solvers) only kOptimal or a limit-stopped MIP passes;
  the `--save-memory` HiGHS child sends its diagnostics for a kUnknown end (`cmd_solve_mps --diagnostics`).
  A problem with integers is solved once more with them fixed, for the prices (`_orchestration/_fixed_integers.py`), in the same
  HiGHS model: in process, or in the child (`cmd_solve_mps --second-solve`), which says when the integer solve is complete, so that
  its result stands whatever happens to the child after that.  `flextool/_highs_fixed_integers.py` makes the changes in both.  It comes
  before the unscaling and its model is not used again (engine.md "The second solve"); ask `integer_variables(sol)`, not `Var.integer`.  The
  Benders master uses the same rule (`_BendersMaster.accept`); the region subproblems stay strict (their cuts come
  from duals the rule does not judge).
  `run_crossover` is the model author's choice; never hard-code it on.
- **Console markers around the solve** use `print(..., flush=True)`, not the logger: stdout is redirected there so
  HiGHS' banner owns fd 1, and the GUI execution window parses these printed lines.
- Only HiGHS for anything beyond toy size: the commercial solvers here are licensed for tiny test models only.
- **The per-solve loop** is `_orchestration/` (a package): `_cascade._drive_cascade` runs every sub-solve
  (`_run_one`), `_entry` holds `run_chain_from_db` / `run_orchestration`; the HiGHS options, autoscale steps,
  guards, step records and memory diagnostics each have their own module (map in `_orchestration/__init__.py`).
  `_lp_solver.LpSolver.solve(data, settings)` builds, scales, solves, unscales and judges one LP and returns an accepted
  or rejected `SolveOutcome`; a sub-solve may call it again with other data.  It knows nothing of why it is called.
  `_repeated_solves.solve_until_done` repeats it (messages of all solves but the last go to `_run.log` only; the outcome is
  dropped before the next LP is built, so keep no reference to it, its solution or its acceptance), `_n_1_rounds.N1Rounds` says with
  which data: the N-1 rows the last solution breaks.  Every round checks all outages.  The driver knows no N-1.  A problem with integers gets most rows from
  solves without them, to a first solution or with fixed ones (`SolveOutcome.partial`): only a full solve, or a fixed one within the
  gap that a full one proved (`CostBound`), or after one that stopped at a limit, is the last.  The driver keeps the best solution and
  the bound, and it alone says "within the gap": a solver status is never renamed.
  HiGHS compares an objective value (`objective_target`, `objective_bound`, `mip_abs_gap`, its default too) after `user_objective_scale`
  **and** `user_bound_scale`: `_objective_options.before_highs_runs` goes with every HiGHS solve of a problem with integers.
  Tests patch `classify_acceptance` and the autoscale steps on `_lp_solver`.
  Patch a name on the submodule whose code reads it, not on the package.
- **The cascade walk** is `_run_model/` (a package): `_native_run_model.native_run_model` expands the solve tree
  and sets up each sub-solve; the storage steps it calls live in `_rolling_storage`, `_nested_storage`,
  `_rp_methods` and `_storage_frames`, the run-scoped timelines in `_run_timelines` (map in
  `_run_model/__init__.py`).  Tests patch the seams (`_roll_tail_plans`, `make_step_jump`) on `_native_run_model`.
- **The Benders region split** is `_region_filter/` (a package): `_split.split` slices a whole-system `FlexData`
  into regions (`_region_data` builds one region and injects its half-flows), `_master_network.master_network_data`
  builds the master's reduced `FlexData`; arcs, master side, checks and region membership have their own modules
  (map in `_region_filter/__init__.py`).  `_benders` reads the public names through the package, so tests patch
  `master_network_data` on the package (or `_benders._master._region_filter`); private names live on their submodule.
- **The Benders driver** is `_benders/` (a package): `_loop.solve_benders` and the loop around the polar-high
  coordinator, `_master._BendersMaster`, the region autoscale and invest assembly in `_regions`, arcs in
  `_coupling`, run options in `_options`, self-checks and failure messages in `_diagnostics` (map in
  `_benders/__init__.py`).  Patch a name on the submodule whose code reads it (`WarmProblem` on `_loop` and
  `_master`); `solve_benders` on the package (`_cascade` imports it from there).
- **The subprocess solve** is `_subprocess_solve/` (a package): `_entry.solve_via_subprocess` sends a solve to the
  HiGHS `--save-memory` child (`_highs_subprocess`: warm-start A/B gate, option files, `.sol` reader) or to a
  commercial program (`_commercial_subprocess`: binary lookup, live log, watchdog); the per-solver scripts and native
  `.opt` files are in `_commercial_scripts`, the result parsers in `_commercial_results`, the shared names, errors
  and `_SolHighsShim` in `_common` (map in `_subprocess_solve/__init__.py`).  Tests patch `_find_solver_binary`,
  `_run_solver_process` and `_READER_JOIN_S` on `_commercial_subprocess`, `_solve_commercial_subprocess` on
  `_entry`, `_WARM_AB_MARGIN` and `_write_highs_option_files` on `_highs_subprocess`.
- **The solver options and dispatch** are `_solver_dispatch/` (a package): `_dispatch.run_one_solve` sends a solve
  to in-process HiGHS or to `_subprocess_solve`; the option checks of every source are in `_option_checks`, the
  effective HiGHS options in `_highs_option_values`, the commercial option stack, its watchdog and its once-per-run
  notes in `_commercial_options`, the checks a run makes before its first solve and `reset_run_warnings` in
  `_run_checks` (map in `_solver_dispatch/__init__.py`).  A warned-once set is cleared, never rebound, so
  `reset_run_warnings` and its readers share one object; `_warned_ignored_highs_opt_keys` and
  `_LICENSE_PROBE_CACHE` are rebound with `global` and stay unexported.  Tests patch `_WATCHDOG_GRACE_S` and
  `_warned_thread_overrides` on `_commercial_options`, `run_one_solve` on the package (`_cascade` imports it there).
