# Decomposition

Decomposition in FlexTool means splitting a monolithic LP into smaller
solvable pieces, then recombining their solutions. FlexTool supports
three independent flavours, all implemented natively in
`engine`:

- **Spatial / Benders** — partition the network into regions joined
  only by the inter-regional trade flows; a coordinating master holds
  those trade flows plus the trade-connection investment, and each
  region is an operational subproblem whose duals become optimality
  cuts the master accumulates until the optimality gap closes. Selected
  **per solve** from the database (`solve.decomposition = benders`); see
  [§2.8](#28-selecting-the-scheme-per-solve).
- **Flex-temporal** — balance some nodes at a coarser step than the
  solve (hourly power, daily hydrogen, …) in one LP; every flow stays on
  the solve's steps. Configured per node via `group.new_stepduration`.
- **Sequential / rolling / nested** — split a long horizon into
  overlapping windows (rolling) or into an outer long-horizon solve
  whose decisions feed an inner short-horizon solve (nested). The user
  configuration is in `solve.solve_mode` / `solve.contains_solves`; the
  engine wiring is in `solve/_recursive_solve.py` + `solve/_handoff.py`.

Spatial and flex-temporal are LP-level decompositions (one solve, many
sub-problems). Rolling / nested is a *meta*-level decomposition (one
chain of solves, each with its own LP). They compose, with one
exception noted in [§6](#6-where-they-compose).

The engine-side overview of the per-solve pipeline and warm-start /
Benders / cascade solve modes lives in
[engine.md](engine.md); this page focuses on the
decomposition mechanics themselves.

## 1. Picking a decomposition

| Symptom | Use |
|---|---|
| Monolithic LP slow, but the system has clear regional structure (multi-country grid, sparse interconnections) | Spatial / Benders |
| Power demand needs hourly resolution but some commodities (long-duration storage, hydrogen, district heat) only need daily / weekly resolution | Flex-temporal |
| Long horizon (decades, full reanalysis years) that does not fit one solve | Rolling |
| Long-term storage needs a multi-year view, but dispatch needs intra-week resolution | Nested |
| Capacity-expansion at coarse resolution + intra-week dispatch at fine resolution | Nested |
| Multiple operational scenarios sharing the same realised path | Nested + stochastic branches |

The three flavours are **orthogonal in intent** (a decomposition along
the geography axis, the time-resolution axis, and the horizon axis).
[§6](#6-where-they-compose) covers which combinations are actually
wired today.

## 2. Spatial / Benders decomposition

### 2.1 Concept

Benders decomposition splits the LP into a coordinating **master** and a
set of operational **subproblems**, one per region. The complicating
decisions — the inter-regional trade flows and the trade-connection
investment — live in the master; everything inside a region (its own
network, generators, storage, demand) is a subproblem solved with the
master's trade schedule **pinned**. Each subproblem returns the duals of
its pinned trade columns; the master accumulates those as **optimality
cuts** and re-solves. The master objective is a **valid lower bound** on
the true optimum; the incumbent feasible cost is the upper bound; the loop
stops when the optimality gap `(UB − LB) / |UB|` drops below tolerance.

This **replaces** the earlier dual-subgradient (Lagrangian) scheme, which
severed each cross-region arc into invest-less half-flows bounded near zero
and collapsed greenfield trade to an autarkic solution with an *invalid*
bound above the true optimum. Benders puts the trade investment and the
trade flow / capacity coupling in the master, feeds each region the
master's chosen flow as a pinned boundary injection, and returns a
certified lower bound and the true optimum.

The master is built by `build_flextool` over a **network-only reduced
`FlexData`** (`_region_filter.master_network_data`) — the SAME emit the
monolith uses — so the master picks up the trade `maxFlow` capacity
coupling, the invest annuity, and the connection flow cost natively and
**RP-weight-consistently**: the master's trade flow cost and the regions'
recourse costs are both weighted by the same representative-period /
timestep weights `build_flextool` applies everywhere, so summing them is
arithmetically the monolithic objective (no hand-rolled annuity, no
weight mismatch). One **recourse** variable `η_r` per region carries that
region's operational cost in the master objective.

```mermaid
flowchart TD
    A[FlexData whole system] --> B[_region_filter.split<br/>regions + half-flows]
    A --> M0[_region_filter.master_network_data<br/>network-only reduced FlexData]
    M0 --> M[Master = build_flextool + WarmProblem<br/>trade flow f, invest C, recourse η_r]
    B --> C[Per-region Problem<br/>build_flextool, trade pinned to f̄]
    M --> C
    C --> D[subproblem duals<br/>col_dual of pinned trade cols]
    D --> E[master.add_cut_row<br/>optimality cut per region]
    E --> M
    M --> F{gap ≤ tol?}
    F -- iterate --> C
    F -- stop --> G[BendersResult<br/>region_costs, LB/UB, gap]
```

### 2.2 Region declaration

Regions are `group` entities whose `decomposition_method` parameter
equals the string ``benders_regional``. The group's
`group__node` / `group__unit` / `group__connection` memberships list
the entities belonging to that region; a built-in storage's state node joins its node's regions through the
storage view's `group__follow_node` (`structural_group_node`), so its internal connection is region-local.
Listing units and connections is optional: `load_region_membership` puts a process that no region lists in the
region of its nodes (`process_region_by_nodes`); one with nodes in two regions is cut into half-flows or held by
the master, and a process without a region node or a master node is refused (`_validate_processes_have_a_side`):
a copy in every region would count its costs once per region. A cut process (its flows, capacity and investment)
is the master's: no region keeps its rows, only the half-flows of its arcs. The
coordinator requires at
least two such groups in the active scenario; one is treated as an
error (use the monolithic path instead).  The regions are the groups whose
scenario value is `benders_regional` (`_region_filter.benders_regions`, sorted by
name): the alternatives layer it like any other parameter, so a value in an
unused alternative is ignored and `none` in a higher alternative switches a
region off (its nodes become master-hosted).

Every `FlexData` field has a region rule (`_region_filter/_field_rules.py`, `REGION_FIELD_RULES`, pinned by
`test_every_flexdata_field_has_a_region_rule`): the columns whose values must be in the region's keep sets —
its nodes, its processes (without the cut arcs), its entities, its groups (a membership row in the region) and its
user constraints (a term in the region; a constraint without any entity term is kept everywhere) — or `()` for a
field carried whole (time and solve data, lookup tables by commodity, profile or reserve). A reserve requirement is
in the region of its group's nodes; the master has none (master-hosted mode: the groups whose nodes are all
master-hosted). A group whose requirement or limit sums over members on two sides (two regions, or a region and the
master) is refused before any solve (`_checks._validate_feature_groups_in_one_region`): a capacity margin, inertia,
non-synchronous, reserve-requirement or storage-window group by its nodes, a CO2 cap by the processes of its capped
flows and start-up draws, a flowGroup flow limit by the processes of its member flows, a commodity with a limited
tier in its price ladder by the processes trading at any of its nodes, an investment limit group by its entities. A user constraint over two sides is
held by the master (§2.3); one that a node term keeps on two sides is refused (`_validate_user_constraints`).

```python
# Spine input DB fixture sketch.
entities += [("group", "region_A"), ("group", "region_B")]
parameter_values += [
    ("group", "region_A", "decomposition_method", "benders_regional", ALT),
    ("group", "region_B", "decomposition_method", "benders_regional", ALT),
]
for r in ("A", "B"):
    for node in [f"elec_{r}", f"h2_{r}", f"battery_{r}"]:
        entities.append(("group__node", (f"region_{r}", node)))
```

The reference catalogue entry is `group.decomposition_method` in
[Groups](../reference/groups.md#decomposition-spatial-benders); the only accepted value is
`benders_regional` (the `_region` suffix makes the geographic flavour
explicit, leaving naming room for any future temporal variant). The
source of truth is
`flextool/engine/solve/_region_filter/_regions.py:benders_regions`, which
reads the sub-solve provider's `input/p_group_decomposition` frame (the
scenario's values; the work folder is never read).

### 2.3 Half-flow rewriting

Every connection whose endpoints straddle two region groups is
rewritten into a pair of **import / export half-flows** through a
virtual commodity node, one per region:

```
hf_<pipe>__export__<region_A>     (in region A, virtual sink node)
hf_<pipe>__import__<region_B>     (in region B, virtual source node)
```

Inside a region's standalone LP each half-flow is an ordinary `v_flow`
column. The export and import sides of an arc carry the **same flow** at
optimality. In the Benders scheme that consensus is enforced by the
master: each iteration **pins** every region's forward cross-region
half-flow to the master's current `f̄` per `(d, t)` (reverse pinned to 0)
before solving the region. The cut slope for `(arc, d, t)` is then the
reduced cost of the pinned forward column
(`Solution.col_dual[pin_col_id]` = `∂cost_r / ∂f̄`, basis-correct, no
monolith reference). The rewriter / half-flow metadata structure is in
`_region_filter` (`HalfFlow`, `split`) and `_benders.Coupling`; the arc / pin
bookkeeping for the master lives in `_benders._build_arcs`.

A one-variable connection (`process_source_sink_2way_1var`: one arc, signed
flow `v_flow − v_flow_back`) keeps that form on both sides of the cut: its
half-flows (`HalfFlow.one_var`) are one-variable arcs too, so each region's
`v_flow_back` on the half-flow is the reverse direction with the monolith's
balance terms (the slope at the source, a unit conversion). The severed arc
itself is in no region's `process_source_sink_2way_1var`, and the master's
holds only the coupling arcs. Each such arc gets a second coupling
(`Coupling.var` / `_ArcMaster.var` = `v_flow_back`) pinned and cut like the
forward one; the master holds both directions and the capacity
(`maxFlow` / `maxFlow_back`). A back arc's `_ArcMaster.key` is its direction
of travel `(p, sink, source)` (so `BendersResult.trade_flow` reads as for a
`regular` connection's reverse arc), its `dim_tuples` the original arc (the
master's `v_flow_back` index). The pin diagnostic refuses back arcs. A DC power-flow line between regions is refused by `split`: the
half-flows cannot carry its voltage angles.

A unit with an arc through itself (`(u, n, u)` input, `(u, u, n)` output: several inputs or outputs, or a
piecewise curve) whose nodes or start-up nodes are on more than one side — two regions, or a region and the
master-hosted nodes — is held whole by the master (`_region_filter.master_units`), whether a region group lists it
or not. So is every unit and connection with a flow, capacity or online term in a user constraint whose terms are on
two sides (`_arcs._constraint_processes`, repeated until no constraint gains a side): the constraint then has all its
terms in the master, which keeps it (`_master_side_constraint_ids`). An arc of a held process is classified by the
process (`_classify_arcs`): with one region end it is a region↔master coupling, with both ends in regions it gets two
half-flows (both in one region for a process inside a region, coupled to the same master `v_flow`), with none it is
master-local; the master keeps every such arc whole, its CO2 rows included (`held_arc_split`). A per-step constraint
couples each step's flows, so convergence can need many iterations (a 168-step test case: gap 4.4 % at 50
iterations, 1.4 % at 400; as `period_total` it converges in one); the user docs recommend a period total or one
constraint per region. It counts as a master-side endpoint in `_classify_arcs`: each of its arcs at a region node is a
region↔master coupling (one half-flow in that region, keeping the arc's unitsize and eff/noEff class, pinned per
`(d, t)` to the master's `v_flow`), its other arcs are master-local, it joins the master-local processes (no region
carries its rows; `master_network_data` keeps its arcs, conversion, capacity, invest, costs and online rows), and its
investment rides the master's invest frames. Its arcs are not capacity-clamped (`_ArcMaster.capacity_bounded`): an
input arc has no `existing + invested` bound. `_validate_master_units` refuses what a region would have to read
besides the flows (reserve, a start-up draw at a region node, a capacity margin / inertia / non-synchronous
group at one of its region nodes, a flowGroup flow limit) and integer online variables. The run log
line `Benders master: …` gives `_region_filter.master_arc_counts`. Without any balance node in the master (the
plain path) the master builds with no balance rows.

Star topologies (more than two regions sharing one pipeline) are not
supported; the rewriter asserts bilateral arcs only.

### 2.4 Algorithm — master + multi-cut Benders loop

The master is a single `polar_high.Problem` wrapped in a
`polar_high.WarmProblem`, built ONCE and grown by appended optimality cut
rows. The loop:

1. **Bootstrap** `f̄ = 0`, solve every region, harvest the first cuts.
2. **Master solve** → new trade schedule `f̄` and invest `C`; the master
   objective is the lower bound `LB` (a *valid* global under-estimate —
   the whole point versus the old scheme).
3. **Subproblems**: pin each region's forward trade columns to `f̄`,
   solve, read `col_dual` of the pinned columns.
4. **Cuts**: append one optimality cut per region via
   `WarmProblem.add_cut_row`, bounding that region's recourse `η_r`.
   `_BendersMaster.add_cut` divides each row by a power of two
   (`_cut_row_scale`): the one nearest `sqrt(hi · lo)`, `hi` the largest
   of η's 1, the cut's cost, right-hand side and slopes, `lo` the smallest
   of η's 1 and the slopes above a noise threshold (1e-9 · `hi`), so a
   cut in raw objective units
   (`scale_the_objective` near 1, right-hand sides near 1e10) stays above
   double precision for HiGHS's absolute 1e-7 primal tolerance and η's
   coefficient stays far from the solver's small-coefficient drop.  The
   division is exact.  Each cut has its own divisor, except with the
   dominance compaction (`FLEXTOOL_BENDERS_CUT_POLICY=dominance`): polar-high
   ranks the cuts of one η assuming the same η coefficient, so the region's
   first cut fixes the divisor of all its cuts.  The master is not
   autoscaled otherwise.
5. **Upper bound**: `UB = master invest cost(C) + Σ_r cost_r(f̄)`;
   incumbent = best (min) `UB`.
6. Repeat from 2 until `gap = (best_UB − LB) / |best_UB| ≤ tol` or the
   iteration cap is hit.

The recourse vars and cut rows are appended through the polar-high
primitives `WarmProblem.add_recourse_col` and `WarmProblem.add_cut_row`;
each region subproblem is solved with `WarmProblem.solve(retry_on_unknown=
…)` so a transient HiGHS `kUnknown` is retried rather than aborting the
run; a region that still ends other than optimal stops the loop (its cut
would come from uncertified duals).  The master is judged by the run's
acceptance rule (architecture.md "Solve acceptance"): a `kUnknown` with a
feasible primal and a small primal-dual error is used near-optimal (W-0542); its objective, and with it the
lower bound and the gap, can be off by up to that error, so the run log's summary then labels the bound "from
a near-optimal master" with the largest such error instead of "valid". Each `η_r` is lower-bounded by a large-NEGATIVE finite floor (NOT a
hard `η ≥ 0`): FlexTool region costs can be negative, so a blind zero floor
could cut off the optimum; the finite floor is a provably valid global
under-estimate that keeps the cut-less iter-0 master optimal.

The two knobs:

| DB parameter (`solve` entity) | Default | Meaning |
|---|---|---|
| `benders_max_iter` | `50` | Outer-loop iteration cap |
| `benders_tolerance` | `1e-3` | Relative optimality-gap threshold (gap normalised by the incumbent UB) |

They are resolved per solve by `SolveConfig.benders_config_for`; a solve
that authors neither falls back to these defaults.

### 2.5 Existing vs investable trade capacity

The master handles existing and investable trade connections in ONE
build. An existing-only arc (`existing > 0`, no `invest_method`) carries
no invest variable; its flow is bounded by the existing unit count (`existing_count` = capacity / unitsize) through
the FlexTool `maxFlow` RHS (`p_flow_upper_existing`). An investable arc
gets a `v_invest` var and its capacity is bounded by `existing +
invested`. A greenfield arc (`existing = 0`) is unchanged — all its trade
capacity is invested `C`. Because the master is the SAME emit as the
monolith, the existing-capacity term and the invest annuity drop in with
no rescale, and the per-region half-flows are left **uncapped**
(`benders_uncap_cross_region=True`) so a positive master pin is always
feasible in the region.

### 2.6 Validity guard

A monolith-free **sandwich guard** is always on: `LB ≤ optimum ≤ best_UB`
must hold (`best_UB` is itself an upper bound on the optimum). An
`LB > best_UB` is the genuine invalid-lower-bound pathology — exactly the
bug this scheme fixes — and raises `RuntimeError` rather than reporting a
wrong-but-plausible optimum. No external big-`M` is needed.

### 2.7 Diagnostics

Every outer iteration logs the iteration index, the master `LB`, the
incumbent `UB`, and the current gap; the orchestrator also prints a final
convergence + LB/UB sandwich summary. The same data is available on the
returned `BendersResult`:

- `BendersResult.iterations` — the number of outer iterations
- `BendersResult.lower_bound` / `upper_bound` / `gap` — final values
- `BendersResult.region_costs` — per-region recourse cost at the
  incumbent
- `BendersResult.converged` — True iff the gap dropped below `tol`
  before the iteration cap

Look for:

- the gap closing monotonically (LB rising, UB falling toward each
  other); a stalled gap usually means `benders_max_iter` is too low or
  the cut slopes are degenerate (a region whose pinned trade column is
  basic returns a zero reduced cost)
- region objectives broadly similar magnitude — one region dominating
  often means the cut placement is wrong (a major load centre ended
  up in a region with too little generation)

### 2.8 Selecting the scheme per solve

Decomposition is chosen **per solve, from the database** — there is no
CLI flag. Set `solve.decomposition = benders` on the solve(s) you
want decomposed, optionally overriding the two `benders_*` knobs:

| `solve` parameter | Value list / type | Default | Effect |
|---|---|---|---|
| `decomposition` | `decomposition_schemes` = {`none`, `benders`} | `none` | `benders` routes this solve through `solve_benders`; `none` solves it monolithically |
| `benders_max_iter` | float | `50` | Outer-loop iteration cap |
| `benders_tolerance` | float | `1e-3` | Relative optimality-gap threshold |

Because the decision is per solve, a single chain can mix schemes — for
example a Benders investment solve followed by a monolithic
full-resolution dispatch solve. The orchestrator
(`engine.solve._orchestration`) reads each solve's resolved
`decomposition` value as it iterates `model.solves`. This is distinct
from the group-level `group.decomposition_method`
(`none` / `benders_regional`), which declares *which groups are
regions*; `solve.decomposition` declares *whether a given solve
decomposes*. Benders still requires at least two `benders_regional`
groups.

**Invest → dispatch handoff.** A Benders investment solve assembles the
owner-selected invested trade + in-region capacity into a whole-system
`SolveHandoff` (the TIER-1 invest→dispatch chain) so a downstream rolling
or monolithic dispatch solve consumes the realised capacity exactly as it
would after any other invest solve. With the final solve on (§2.9) the
final solve's full handoff replaces this TIER-1 one. The orchestrator
records which Benders solves produced an invest handoff
(`_benders_invest_handoff_names`) and threads it forward; a downstream
solve that would consume a Benders solve which produced none is rejected
loudly rather than silently dropping the link.

### 2.9 Outputs: the final solve

The master and the regions are never assembled into whole-system results
(their prices would not be the whole model's, and there would be no
investment marginal values). Instead, after the loop
(`_PolarHighCascadeSolver._run_one`, Benders branch) the solve **falls
through to the monolithic path** under the same solve name and the same
`FlexData`, with the `BendersResult` as `_bfinal`:

- `final_solve_on(run_options)` reads `--benders-final-solve` /
  `FLEXTOOL_BENDERS_FINAL_SOLVE` (`on` default; no DB setting). The final
  solve runs when it is on, the Benders rc is 0 and there is a finite
  incumbent; a model without investments runs it too (nothing is pinned).
- Before the build: `gc.collect()` + `_try_malloc_trim()` (the master /
  region `WarmProblem`s are gone) and two console lines,
  `[benders <s>] final solve: the whole model with these investments fixed`
  and the `--benders-final-solve off` hint.
- Cold build only (`SolveSettings.reuse` is off), solved on the solve's own path:
  in process, or with `--save-memory` (HiGHS) in the MPS subprocess, where a
  killed or out-of-memory child is a failed final solve, not a lost run;
  commercial solvers take their normal cold path with the solve's own
  options.
- `pin_invest_decisions(pb, bres.invest_solution_vars)`
  (`engine/solve/_benders_final.py`) right after `build_flextool`, before
  Layer 2: `v_invest` / `v_divest` / `v_divest_built` / `v_extend` (`_p`,
  `_n`) get the bounds `value ± PIN_BAND · max(1, |value|)` (`PIN_BAND`
  = 1e-6) in real units, the value first clamped into the column's bounds
  (an integer family: fixed at the rounded value). The band absorbs a
  Benders value a solver tolerance outside a row bound of the whole model
  (a floor, a group or cumulative limit whose columns are all pinned),
  which fixed exactly would make presolve call the final LP infeasible. The aggregates
  `v_divested_built_*` / `v_extended_*` are defined by equalities and not
  pinned. A column without a value, a value without a column, a duplicate
  or a family the model lacks is an internal `RuntimeError`.
- Acceptance: the run record gets `solve_benders_final(accepted,
  model_status, objective)` (`benders.final_solve` in `_run_status.json`)
  instead of `solve_classified`, so the solve's `acceptance` / `state`
  stay the Benders verdict (a non-converged solve stays `not_converged`).
  Accepted → `check_final_objective(obj, LB, UB)` (slack
  `1e-6 · max(|obj|, |LB|, |UB|)`; a non-finite bound is not checked); outside →
  W-0572, results still written. Not accepted, a solve outcome raised by
  the solver path (`_subprocess_solve.SolveOutcomeError` /
  `_solver_dispatch.FlexToolSolveOutcomeError`: a status without a
  solution, the watchdog's stop, a HiGHS child that crashed or was killed)
  or a `MemoryError` in the solve step (`_lp_solver.LpSolver.solve`: build, scaling, MPS file, solver, solution) →
  W-0572, return 0 (the Benders step and its TIER-1 handoff stay). Any
  other exception (an option the solver refuses, a missing binary or
  licence, an internal error) propagates: the run fails as without
  Benders.
- Accepted: `write_outputs_for_solve` and `build_handoff_from_solution` as
  for any monolithic solve. The final step overwrites the Benders
  `OrchestrationStep` but keeps `is_benders = True`, the gap / tolerance /
  iterations, `optimal = converged`, `near_optimal = False` (so the
  non-convergence banner of `_scan_cascade_optimality` still fires), and
  sets `benders_results = "full"`.
- `_dump_solve_inputs` and the `output_horizon` dump run once, from the
  final solve; `warn_benders_no_dump` only with the final solve off.

`OrchestrationStep.benders_results` records what the Benders solve wrote:

| Value | When | Written under the solve's name |
|---|---|---|
| `full` | Final solve accepted | Every table, the full handoff |
| `invest_slice` | Final solve off (W-0571) or not accepted (W-0572) | `write_benders_invest_slice` (`engine/output/_benders_slice.py`): `v_obj` = UB, the invest / divest / extend decisions, `cohort_capacity`, the per-solve realized param / set slices, through a `SnapshotSolution` of `invest_solution_vars`. No dispatch, duals, investment marginals, reserve / capacity-margin reports or handoff CSVs. TIER-1 handoff. |
| `none` | No incumbent (a failed slice write stops the run) | Nothing. As the last step, the CLI records `outputs_skipped` (`parquet_state = "skipped"`), exit 0 |

The slice and, as the last step, the step's `flex_data` realize no dispatch
(`_benders_slice.without_dispatch`: `realized_dispatch` emptied), so the
result readers treat the Benders solve as one that reports its realized
investment periods only.  As the last step, an `invest_slice` Benders step
makes the CLI call `write_outputs(..., last_solve_investment_only=True)`
(with the final solve off, and for a `none` step too, W-0570).
The slice also writes a marker of its realized investment periods
(`_no_dispatch_periods.write_benders_marker`, the report
`benders_no_dispatch`); everything below keys on these Benders periods, never on
a missing dispatch (a stochastic fan without a realization solve also
realizes no dispatch, but its LP computed its investment marginal values,
capacity-margin penalties and operation and penalty costs, and they are
reported).  `process_outputs/_no_dispatch_periods.apply_no_dispatch_periods`
drops the rows of the Benders periods that no solve realizes the dispatch
of from every table outside `INVESTMENT_ONLY_OUTPUTS` and empties their
operation and penalty cost cells; the solve label of such a period is its
investment solve (`period_solve_labels`).  When those Benders periods are
the run's only realized periods (no dispatch period): `read_variables` does
not require `v_flow`, only `INVESTMENT_ONLY_OUTPUTS` run (input sets,
costs, capacities, cohorts), the operation and penalty categories, the
dispatch plot groups and every table with a `time` level are left out, and
`summary_solve_text(..., investment_only=True)` writes the objective (the
Benders upper bound) with the investment and fixed cost lines only.  A run
without such Benders periods writes every table, empty ones too.

### 2.10 Reference implementation

| Symbol | Module |
|---|---|
| `solve_benders(data, *, ...)` — top-level entry | `flextool/engine/solve/_benders/_loop.py` (the package `_benders/` re-exports it) |
| `BendersResult` — return type | same |
| `pin_invest_decisions`, `check_final_objective`, `final_solve_on` (final solve, §2.9) | `flextool/engine/solve/_benders_final.py` |
| `write_benders_invest_slice` (investment-only results, §2.9) | `flextool/engine/output/_benders_slice.py` |
| `Coupling`, `_build_arcs` | `flextool/engine/solve/_benders/_coupling.py` |
| `_BendersMaster`, the cut row scale, the capacity clamp | `flextool/engine/solve/_benders/_master.py` |
| the cut loop around the coordinator (`_solve_benders_inner`) | `flextool/engine/solve/_benders/_loop.py` |
| region autoscale, `_Region`, the invest assembly | `flextool/engine/solve/_benders/_regions.py` |
| run options / env knobs; self-checks and failure messages | `flextool/engine/solve/_benders/_options.py`; `_diagnostics.py` |
| `master_network_data` (network-only reduced FlexData for the master) | `flextool/engine/solve/_region_filter/_master_network.py` |
| `RegionSplit`, `HalfFlow` | `flextool/engine/solve/_region_filter/_regions.py` |
| `split` | `flextool/engine/solve/_region_filter/_split.py` |
| `benders_regions` (the scenario's `benders_regional` groups, from the provider's `input/p_group_decomposition`) | `flextool/engine/solve/_region_filter/_regions.py` |
| `WarmProblem.add_cut_row` / `add_recourse_col` / `solve(retry_on_unknown=…)` | `polar_high` (external) |

The per-solve routing lives in `flextool/engine/solve/_orchestration/_cascade.py`
(`_PolarHighCascadeSolver._run_benders_solve`, driven by
`SolveConfig.decomposition_for`). The Benders path is also surfaced
as a "Solve modes" entry in
[engine.md § Solve modes](engine.md#solve-modes).

## 3. Flex-temporal decomposition

### 3.1 Concept

Mixed-resolution scheduling: some nodes (power demand, VRE, batteries)
need fine timesteps; others (long-duration storage, hydrogen, district
heat) only need a coarser energy balance.  A node of a group whose
`new_stepduration` is longer than the solve's step is a *coarse node*:
it is balanced once per coarse step by summing its fine balance terms
(`nodeBalanceCoarse_eq`), and a coarse storage node keeps one state per
coarse step (`stateConstantCoarse_eq`).  An arc between a fine and a
coarse node stays on the solve's steps and enters both balances, so it
conserves energy at both ends without any per-arc weights or filters.

A unit or connection whose every balance node is coarse is a *coarse
process* (`params._coarse.coarse_process_frames` → `processCoarse`,
`process_coarse_step`): its flows, units online, start-ups / shut-downs,
reserve and the direction of an exclusive_mip connection have one column per
coarse step (`model/_coarse_flows`, §3.6).  Only a process with a delay
keeps the solve's steps (`flex_data.coarse_process_exclusions`), plus
Benders cross-region arcs and master flows (§3.5), stochastic processes
whose coarse step a forecast tie covers in part
(`flex_data.coarse_tie_straddles`) and realization-solve processes whose
pin varies within a step (`flex_data.coarse_pin_varies`); an info line
names each with its reason.

This is structurally different from the Benders path: there is one
LP, one HiGHS run, no outer loop.

### 3.2 Schema surface

| Parameter | Entity | Effect |
|---|---|---|
| `solve.new_stepduration` | `solve` | Solve-wide step (aggregates the solve's timeline) |
| `group.new_stepduration` | `group` | The group's balance / storage nodes are balanced per coarse step of this length (when longer than the solve's step) |
| `group.decomposition_method` | `group` | Benders region groups |
| `group__node` | (relation) | The coarse nodes |
| `group__unit` / `group__connection` | (relation) | No effect on time resolution (a warning names a listed process that touches a node outside the group — Q-c15-A) |

Validation in `validate_group_membership`:

- every entity may belong to at most one resolution-group
- every entity may belong to at most one decomposition-group (the
  Benders region groups counted here too)
- reserve participants may sit in a resolution-group (a coarse provider
  holds one reserve per coarse step; the requirement stays per solve step)

Validation in `params._coarse.coarse_node_frames`: a group step that is
not a multiple of the solve's step, a fine step crossing the end of a
coarse step, a coarse step that would straddle a representative period,
and a `bind_intraperiod_blocks` node in a coarse group raise
`FlexToolConfigError`; a group step shorter than the solve's step is
ignored with a warning.

### 3.3 Block layout and coarse steps

`emit/_blocks.py` emits the per-solve block frames, and
`params/_block_layout.BlockLayout.load_from_solve_data` loads them:

- `entity_block` — `(entity, block)`: each node's group, else `default`
- `block_duration` — `(block, step_duration)`: each block's nominal step
- `block_step_duration` — `(block, period, step, step_duration)`: the
  default block's steps (the solve's own)
- `block_period_time_last` — the default block's last step of each period

The model reads the node → group map and the group step durations from
these frames and the default block's period boundaries
(`nodeState_last_dt`).  No per-group timeline is written: a coarse node's
steps are cut from the solve's own steps (below).

The coarse steps come from one place, `params._coarse.coarse_node_frames`,
called at the end of `load_flextool` for every solve, roll, nested and
stochastic sub-solve.  It takes the solve's own steps (`dt` in order, step
durations, `dtttdt`), splits each period into runs of consecutive steps — a
run ends where `t_previous_within_timeset` is not the step before (a gap, a
timeset block start, a period or roll start), at every representative-block
start (`rp_block_first`) and after the period's last realized step (a roll's
realized end, so the state a roll hands over excludes look-ahead flows) — and
chunks each run from its start: a coarse step closes once its fine durations
add up to the group step (a run that is not a multiple ends with a shorter
step).  Result: `nodeCoarse (n)`, `node_coarse_step (n, d, b_first, t)` and
`node_coarse_interior (n, d, t, t_previous)`.

### 3.4 The coarse balance

`nodeBalanceCoarse_eq[n, d, b]` is `nodeBalance_eq` summed over the fine
steps `t ∈ b`: flows, slacks, the state change of the node's binding
method, the `fix_start` and roll-continuation start terms and
self-discharge, with the summed `−inflow` as RHS.  With the state constant
inside the coarse step the state terms telescope to
`v_state[b⁻] − v_state[b]`, so every storage binding method applies.
Same orientation and units as `nodeBalance_eq`: its dual is the node's
price over the coarse step.  `bind_intraperiod_blocks` nodes have the
same summed row per timeset block (`nodeBalanceBlock_eq`) with the block
lag `dtttdt_block_lag` (the blocks of a period form a loop; in a rolling
solve the blocks also end at the roll's realized end, and in a period the
roll holds only in part — `period_block_chain`, from
`solve_data/roll_period_whole` — the lag is the `bind_forward_only` lag,
so the blocks chain forward and the roll carry starts the chain).

### 3.5 Paths

- **Rolling / nested / stochastic:** every sub-solve builds its own
  coarse frames from its own steps; nested `fix_price` reads the coarse
  row's dual for a coarse parent node.
- **Benders:** region subproblems and the master filter the coarse frames
  by node; half-flows enter coarse rows like any arc, so a region↔master
  boundary may join nodes of different resolutions.  Cross-region arcs and
  master flows stay on the solve's steps (`_region_filter`); a process
  inside one region may be coarse in its subproblem.
- **Warm start:** the coarse frames are in the fingerprint.

### 3.6 Coarse processes and the row rule

`model/_coarse_flows` (module docstring is the reference):

- **Levels** (`v_flow(_back)`, `v_online_*`, `v_reserve`,
  `v_exact_forward`; `v_angle` of a coarse-angle node, `vq_inertia` /
  `vq_non_synchronous` of an averaged row) are registered at each coarse
  step's first fine step `b_first` and read through `alias`, which maps
  every fine row to its step's column.
- **Events** (`v_startup_*`, `v_shutdown_*`) live at `b_first` only and are
  not aliased; minimum up / down times count whole coarse steps.
- **Arc-local rows** (capacity, conversion, profiles, online capacity,
  minimum load, start-up / shut-down reduction, reserve limits) are written
  once per coarse step as the twin family `<family>_coarse`, the
  Δt-weighted average of the fine row (`add_cstr`).
- **Row rule** (`add_row_rule_cstr`, `row_partition`;
  `flex_data.coarse_row_members` / `COARSE_ROW_FAMILIES`): a row coupling
  several entities (capacity margin, inertia, non-synchronous, flow-group
  instant flow, user constraint, forecast storage-use tie, DC power flow)
  whose every member is coarse is one averaged `<family>_coarse` row per
  coarse step; a row with a fine member stays per solve step and reads the
  coarse terms at their constant value.  The reserve requirement
  (`reserveBalance_*`) is always per solve step.
- Ramps run between coarse steps (`ramp_rows`, `reserve_room_rows`).
- The behaviour notice `coarse_process_flows` (upgraded databases only)
  names coarse processes whose result can differ from the fine model
  (`flex_data.coarse_process_reasons`).

### 3.7 Outputs

Every reader of a coarse variable expands it to the solve's steps through
`engine/output/_coarse_flows` (`COARSE_VARS`: `copy` for levels, `first`
for events — the whole start-up at the step's first fine step, 0 at the
others, so totals and costs are the LP's); a grep gate in the tests keeps
direct reads out.  A coarse storage state is constant within its coarse
step.  Coarse-node prices are the `nodeBalanceCoarse_eq` duals broadcast
to the fine steps of each coarse step
(`engine/output/_prices.node_prices`).

### 3.8 Caveats

- A process with a delay keeps the solve's steps (its flow is shifted by
  solve steps).
- An averaged row sees step means: a capacity margin covers the mean net
  demand of the step, not its peak.

The engine-side overview of flex-temporal lives in
[engine.md § Flex-temporal decomposition](engine.md#flex-temporal-decomposition).

## 4. Rolling / nested solves

These are user-facing patterns documented in
[Solve sequences, rolling and nested solves](../how_to/solve_sequences.md); this section covers the engine wiring.

### 4.1 Rolling

A long horizon is split into overlapping optimisation windows. Each
window ("roll") is its own LP; the next window starts at the previous
window's "jump" point with the storage state at that point fixed.

Schema:

- `solve.solve_mode = rolling_window`
- `solve.rolling_solve_jump` — interval between roll start points
  (also the output interval per roll)
- `solve.rolling_solve_horizon` — length of the roll's optimisation
  horizon (`> jump`; the overlap is `horizon - jump`)
- `solve.rolling_duration` — optional total horizon length;
  ``-1`` (or unset) means "until the active time list is exhausted"

Engine wiring:

- `RecursiveSolveBuilder.create_rolling_solves` in
  `_recursive_solve.py` expands the parent solve into a sequence
  ``solve_roll_0, solve_roll_1, …`` with per-roll active-time and
  realized-time lists.
- Per-roll storage carry-over rides the roll's realized end
  (`RealizedEnd.roll_end_state`), which the run's realized timeline
  (`solve/_realized_timeline.py`, `state_at`) carries to the sub-solve
  that continues from it.
- Every roll builds its own LP: the in-process `polar_high.WarmProblem`
  is reused only for an identical sub-solve (every `FlexData` field,
  labels included, and the solver configuration), and a roll's `dt`
  labels always shift. See
  [engine.md § Warm-start cascade](engine.md#warm-start-cascade-polar_highwarmproblem).

### 4.2 Nested

An outer long-horizon solve fixes long-term decisions (capacity, long-
term storage state at chosen anchor periods); an inner short-horizon
solve dispatches within those decisions.

Schema:

- `solve.contains_solves` — array of child solves run after the parent
  using the parent's realised data
- `solve.plans_to_lower_solve_periods` — periods where the parent's last
  storage value becomes a target for the child
- `storage.storage_nested_method` — how the child handles the
  fix-storage target (`fix_quantity` / `fix_price` / etc.; `fix_price`
  requires `storage_state_reference_price`)

Engine wiring:

- The `RecursiveSolveBuilder` walks the solve tree at
  ``define_solve_recursive`` time and threads `ParentSolveInfo` into
  nested children.  A rolling child of a rolling parent rolls over the
  child's steps in the time that the parent's roll realizes
  (`_steps_in_roll`, by hours, so the step lengths may differ); a
  single child runs once (`_check_runs_once` stops the run otherwise).
- Before the first solve, `_realized_overlap.unrealized_steps` compares
  all steps of each solve of the run with those that the sub-solves
  realize, and W-0560 reports what the results will lack of its
  `realized_periods`.
- After the last tree, `check_shared_time` stops the run when solves
  share a period of the rolling solve they contain and its runs would
  not continue from each other (a part of the period, or not in the
  order of time).
- The parent's realised capacity / storage state rides
  `SolveHandoff.realized_cohort` / `realized_retire` /
  `fix_storage` / `plan_timesteps`.
- The child's preprocessing reads from `state.handoffs[parent_name]`
  (in memory; there is no disk fallback).

The single-matching-period rename quirk: when a child solve's period
set intersects its parent's by exactly one period, the child is
renamed ``solve + "_" + period`` and `SolveConfig.derive_solve` gives
the new name a copy of every per-solve setting of the child
(`PER_SOLVE_FIELDS`, solver settings included). Preserved verbatim
from the legacy preprocessor.

### 4.3 Stochastic branches

Each branch is itself a sub-solve in the chain. `solve.stochastic_branches`
is a 4-D map that decorates affected periods with branch-suffixed
clones (`y2025` → `y2025`, `y2025_low`, `y2025_high`). Only the
realised branch contributes to `realized_time_lists` and
`plan_time_lists`; the other branches' LP variables exist for
the optimisation but do not enter the realised outputs.

The wiring lives in `_stochastic.StochasticSolver` (called from
`RecursiveSolveBuilder`); non-anticipativity constraints are emitted
by `_non_anticipativity.py` (`add_dispatch_constraints`, `add_invest_constraints`). See
[engine.md § Stochastic branches](engine.md#stochastic-branches).

## 5. RELEASE notes context

The 3.29.0–3.33.0 release cycle is the relevant window for these
features. Quick map (full text in
[release.md](../release.md) or `CHANGELOG.md`):

- **3.29.0** — Flex-temporal decomposition lands. `v50` migration
  moves `new_stepduration` from `timeset` to `solve`. `v51` adds
  group-level `new_stepduration` + `decomposition_method`.
- **3.30.0–3.32.0** — Block-aware emitters complete (then known as writer ports); output
  expansion stabilises.
- **4.0.0 (`v60` migration)** — spatial decomposition becomes DB-driven
  and per-solve: `solve.decomposition` plus per-solve knobs. The global
  `--decomposition` CLI flags are removed; the orchestrator routes each
  solve from its DB value.
- **4.0.0 (`v62` migration)** — the spatial scheme switches from the
  dual-subgradient (Lagrangian) coordinator to **Benders**. The
  `decomposition_schemes` value `lagrangian` → `benders` and the group
  method `lagrangian_region` → `benders_regional`; the old
  `lagrangian_alpha` / `lagrangian_max_iter` / `lagrangian_tolerance`
  knobs are dropped and replaced by `benders_max_iter` (50) /
  `benders_tolerance` (1e-3). Existing DBs are auto-migrated (breaking
  schema change, DB version 62). The Benders invest solve threads its
  realised capacity into a downstream dispatch solve (TIER-1
  invest→dispatch handoff).

## 6. Where they compose

| Combination | Supported | Notes |
|---|---|---|
| Benders + flex-temporal | Yes | Region subproblems and the master filter the coarse-step frames by node; a region↔master boundary may join nodes of different resolutions (the half-flows are hourly on both sides). |
| Benders + rolling | No | One Benders solve is the unit of work for the outer rolling loop. Not currently wired; would require per-roll cut warm-start. The TIER-1 invest→dispatch handoff threads a Benders *invest* solve into a downstream *rolling dispatch* solve, which is the supported pattern. |
| Benders + nested | Partial | The outer (parent) solve can be Benders. With the final solve on (default, §2.9) the children get the full handoff of the parent's final solve, as from an undecomposed parent (storage quotas / prices, cumulative carriers); with `--benders-final-solve off` only the invest→dispatch capacity (TIER-1). Treat as untested beyond the invest→dispatch chain. |
| Flex-temporal + rolling | Yes | Each roll cuts its own coarse steps; a coarse step ends at the roll's realized end, and the roll carry reaches the first coarse row. |
| Flex-temporal + nested | Yes | Each parent / child solve builds its own coarse steps; `fix_price` reads a coarse parent node's coarse-row dual. |
| Flex-temporal + stochastic | Yes | Every branch period gets its own coarse steps; a branch's first coarse row starts from the trunk's state. |
| Rolling + nested | Yes | The legacy "more than one solve in a rolling solve" raise still trips for unsupported sibling-rolling-children patterns. |
| Rolling + stochastic | Yes | Each roll can carry branches; the realised branch chains forward. |

## 7. See also

- [engine.md](engine.md) — the engine guide; Solve modes
  section covers monolithic / warm / Benders and Flex-temporal
  decomposition section covers the coarse-group frames.
- [architecture.md](architecture.md) — top-level architecture; how the
  decomposition pieces fit into the larger pipeline.
- [scaling.md](scaling.md) — auto-scaling pipeline; runs per
  sub-problem, so each region / each roll / each block gets its own
  scaling pass.
- [Model parameters](../reference/index.md) — the parameters touched here:
  `solve.solve_mode`, `solve.rolling_solve_jump`,
  `solve.rolling_solve_horizon`, `solve.contains_solves`,
  `solve.plans_to_lower_solve_periods`, `solve.stochastic_branches`,
  `solve.new_stepduration`, `group.new_stepduration`,
  `group.decomposition_method`, `storage.storage_nested_method`.
- [How-to recipes](../how_to/index.md) — practical recipes for setting up
  Benders regions, rolling windows, nested solves, and stochastic
  branches.
