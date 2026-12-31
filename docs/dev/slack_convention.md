# Slack convention

Reference for how every `vq_*` slack variable in `flextool.mod` is
declared, bounded, penalised in the objective, and written to output
CSV.

This document is the single source of truth when adding a new slack or
editing an existing one.

## One-line summary

**Single-variable slacks; the user-supplied penalty is the valve.**
Every `vq_*` is a single non-negative variable (with a `<= 1` upper
bound where the slack is a fraction of its row's requirement).  The
penalty coefficient already keeps the slack quiescent on well-posed
inputs and also lets the solver absorb pathological inputs without
returning false infeasibility.  Outputs write every slack in absolute
units.

## Rationale

An earlier design split each slack into a bounded primary (`<= K_rel`)
plus an unbounded escape at 1000x penalty, with the idea that the
primary tier kept the LP matrix bounded and the escape tier absorbed
pathological input.  In practice the existing high penalty already
performs both roles on its own: a large penalty is preferred over
infeasibility, and the solver will drive slack to zero when there is
any feasible alternative.  Two columns with identical constraint
coefficients but different objective weights are also a degeneracy
generator; removing the escape tier eliminates that.

## Convention

For a slack `vq_foo` whose row appears in constraint `R[i, ...]` with
scaler `S[i, ...]` (the row's requirement for a slack measured as a
fraction of it; 1 for a slack in absolute units):

```ampl
# Declaration — single variable
var vq_foo {...indices...} >= 0;                # unbounded
# or, where historically bounded ``<= 1`` makes physical sense
var vq_foo {...indices...} >= 0, <= 1;

# In the constraint row
s.t. R {...indices...}:
    ...
    + vq_foo[...] * S[..., d] * step_duration[...]
    ...
    ;

# In the objective — single sum
  + sum {...} pdt_branch_weight[d, t]
            * vq_foo[...]
            * S[..., d]
            * pdGroup[..., 'penalty_foo', d]
            * step_duration[...]
            * p_rp_cost_weight[d, t]
            * p_inflation_factor_operations_yearly[d]
            / complete_period_share_of_year[d]
```

## The slack roster

Seven `vq_*` slacks.  "No t" means period-only indexing (no time
dimension).

| Slack | Index set | Scaler | Upper bound |
|---|---|---|---|
| `vq_state_up`        | `(n, d, t)` for `n` in `nodeBalance ∪ nodeBalancePeriod` | 1 (MW) | none |
| `vq_state_down`      | `(n, d, t)` for `n` in `nodeBalance ∪ nodeBalancePeriod` | 1 (MW) | none |
| `vq_reserve`         | `(r, ud, ng, d, t)` for `(r, ud, ng)` in `reserve__upDown__group` | `pdtReserve_upDown_group[r, ud, ng, 'reservation', d, t]` | `<= 1` |
| `vq_inertia`         | `(g, d, t)` for `g` in `groupInertia` | `pdtGroup_inertia_limit[g, d, t]` | `<= 1` |
| `vq_non_synchronous` | `(g, d, t)` for `g` in `groupNonSync` | 1 (MW) | none |
| `vq_capacity_margin` | `(g, d)` for `g` in `groupCapacityMargin` — no t | 1 (MW) | none |
| `vq_n_1_overload_{forward,back}` | `(p, d, t)` for the protected lines `p` with a row in `rows_to_write` (`model/_n_1_security.py`) or in `InjectionPlan.rows` (`model/_n_1_injection.py`) | 1 (MW) | none |

## Output CSV convention

For every slack, the written value per row is the single-variable value
expressed in **absolute units** — multiplied by its scaler and
step duration where the writer does so.  The autoscaler's Layer 2
factors (`flextool/engine/autoscale/`) are undone before the writers
read the solution.

## Editing checklist when adding a new slack

1. **Declaration** — one `var` line, `>= 0` and optionally `<= 1` where
   the historic row structure justifies a relative cap.
2. **Every constraint row** that includes the slack — add a term
   multiplied by its scaler.
3. **Objective** — one sum term with the user-supplied penalty.
4. **Output writer** — write `vq_foo.val` multiplied by its scaler so
   the CSV stays in absolute units.
5. **Parquet registry** — add a `VariableSpec` in
   `flextool/process_outputs/read_highs_solution/_specs.py`.
6. **Baseline comparison** — run the engine gate and confirm
   no material delta on objective, slack totals, matrix range.
