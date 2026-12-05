"""Build ``tests/fixtures/stoch_two_period_free_ops.json`` — the Slice G
operations-branch-at-the-reveal fixture (design
``specs/sliceG_configurable_nonanticipativity_design.md`` §7).

Goal: a two-period, t0-branching stochastic investment solve whose
forecasts operate each on their own from the reveal (an investment solve
ties no operations) on a stochastic-group storage node, with a UNIQUE
per-branch storage optimum so the "operations differ across branches"
assertion is deterministic (design §7 / F6).

Structure
---------
Two 3-step periods ``p2035`` (t0001-t0003) / ``p2040`` (t0004-t0006),
step duration 1 h.  Three branches ``mid`` / ``up`` / ``low`` declared at
**t0001** (the first step of the first period) — a wait-and-see-from-start
(t0-branching) topology, so EVERY period is per-branch.  ``mid`` is the
realized branch (weight 2); ``up`` / ``low`` carry weight 1 each
(probabilities 0.5 / 0.25 / 0.25).

* node ``elec`` — balance, constant demand 12 MW/step.
* unit ``wind`` — free (cost 0), existing 100 MW, in ``stoch_g`` (so its
  branch-varying profile is stochastic).  The profile share of the 100 MW
  cap is BRANCH-VARYING and asymmetric in TIMING, engineered so each
  branch's cost-optimal storage trajectory is strictly distinct:
    - ``up``  — surplus early (steps 1-3 share 0.20 -> wind 20, +8 over
      demand), deficit late (steps 4-6 share 0.00 -> deficit 12).
    - ``low`` — the mirror: deficit early, surplus late.
    - ``mid`` — flat 0.10 -> wind 10, a steady 2 MW deficit every step.
  Total wind per branch = 60 MWh < demand 72 MWh, so a net 12 MWh must
  come from the investable ``base`` unit in EVERY branch (a shared,
  deterministic capacity floor).
* node ``resv`` — in ``stoch_g`` (via ``group__node``), with its storage
  ``resv`` (one unit of 1000 MWh, ``node_type`` balance in ``stoch``),
  start fixed at 0.5 (500 MWh), reference end 0.5.  NO inflow
  (deterministic) — so the ONLY driver of the storage state is the
  controllable charge/discharge, which is exactly what the storage NA
  family pins.  ``charge`` (elec->resv) and ``discharge`` (resv->elec) are
  free existing 100 MW units; a tiny 0.01 CUR/MWh discharge cost breaks
  degenerate cycling so the per-branch optimum is unique.
* unit ``base`` — investable peaker -> elec, ``invest_solve_branching_method``
  at its default ``operations_only`` so there is exactly ONE shared
  ``v_invest`` (R-O6: invest stays realized-only, never fans to the branch
  copies).  ``other_operational_
  cost`` 5 CUR/MWh so wind + stored energy is preferred to fresh base.

Behaviour (scenario ``free_ops``): ZERO ``non_anticipativity_*`` rows ->
each branch charges/discharges to its own optimum, so ``v_state[resv]``
DIVERGES across branches.  (Before data version 84 the unset
``shared_operation_periods`` tied the operations over the committed
window; an investment solve no longer does.)

Run:  ~/venv-spi/bin/python tests/fixtures/build_stoch_two_period_free_ops.py
"""
from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from flextool.update_flextool.fixture_schema import schema_sections  # noqa: E402
from flextool.update_flextool.test_fixtures import write_built_fixture  # noqa: E402
from tests.db_utils import storage_rows  # noqa: E402
from tests.engine._unit_db import b64_auto  # noqa: E402

FIXTURES = Path(__file__).resolve().parent

STEPS = [f"t{i:04d}" for i in range(1, 7)]
P1_STEPS = STEPS[:3]
P2_STEPS = STEPS[3:]


def _pack(value: object, value_type: object) -> list:
    return [
        base64.b64encode(json.dumps(value).encode()).decode("ascii"),
        value_type,
    ]


def _map(pairs: list[tuple[str, object]]) -> dict:
    return {"index_type": "str", "data": [[k, v] for k, v in pairs]}


def _nested(pairs: list[tuple[str, object]]) -> dict:
    return {"type": "map", "index_type": "str",
            "data": [[k, v] for k, v in pairs]}


#: The storage of node ``resv`` (named as the node): 1000 MWh, start 50 %, each horizon ends at 50 %.
RESV = storage_rows("resv", unit_size_energy=1000.0, number_of_existing_storages=1.0, pack=b64_auto,
                    alternative="stoch", described=True, storage_state_start=0.5,
                    storage_start_end_method="fix_start", storage_solve_horizon_method="use_reference_value",
                    storage_state_reference_value=0.5)


def build() -> dict:
    spec: dict = schema_sections("packed")

    spec["alternatives"] = [
        ["init", "Model, solve and time structure"],
        ["base", "System data (elec demand + wind + investable base)"],
        ["stoch", "include_stochastics + branch-varying wind + t0 branches "
                  "+ stochastic-group storage (investments shared)"],
    ]
    spec["scenarios"] = [
        ["free_ops", False,
         "Operations branch from the reveal (t0); shared invest, "
         "divergent v_state"],
    ]
    spec["scenario_alternatives"] = [
        ["free_ops", "init", "base"],
        ["free_ops", "base", "stoch"],
        ["free_ops", "stoch", None],
    ]

    spec["entities"] = [
        ["group", "stoch_g", None],
        ["model", "flextool", None],
        ["node", "elec", None],
        ["node", "resv", None],
        ["profile", "wprof", None],
        ["solve", "stoch_2p_free", None],
        ["timeline", "y6h", None],
        ["timeset", "ts1", None],
        ["timeset", "ts2", None],
        ["unit", "base", None],
        ["unit", "wind", None],
        ["unit", "charge", None],
        ["unit", "discharge", None],
        ["group__unit", ["stoch_g", "wind"], None],
        ["group__node", ["stoch_g", "resv"], None],
        ["unit__outputNode", ["base", "elec"], None],
        ["unit__outputNode", ["wind", "elec"], None],
        ["unit__inputNode", ["charge", "elec"], None],
        ["unit__outputNode", ["charge", "resv"], None],
        ["unit__inputNode", ["discharge", "resv"], None],
        ["unit__outputNode", ["discharge", "elec"], None],
        ["unit__node__profile", ["wind", "elec", "wprof"], None],
        *RESV[0],
    ]
    spec["entity_alternatives"] = [
        ["node", ["elec"], "base", True],
        ["unit", ["base"], "base", True],
        ["unit", ["wind"], "base", True],
        ["node", ["resv"], "stoch", True],
        ["storage", ["resv"], "stoch", True],
        ["unit", ["charge"], "stoch", True],
        ["unit", ["discharge"], "stoch", True],
    ]

    # ---- init: model / solve / time structure --------------------------
    # t0 branching: all three branches declared at p2035 / t0001.  ``mid``
    # is realized (yes, weight 2); ``up`` / ``low`` weight 1 each.
    stochastic_branches = _map([
        ("p2035", _nested([
            ("mid", _nested([("t0001", _nested([("yes", 2.0)]))])),
            ("up", _nested([("t0001", _nested([("no", 1.0)]))])),
            ("low", _nested([("t0001", _nested([("no", 1.0)]))])),
        ])),
    ])

    # Deterministic profile (base alternative) — matches the realized
    # ``mid`` branch: flat 0.10 (wind 10, a steady 2 MW deficit / step).
    profile_base = _map([(t, 0.10) for t in STEPS])

    # Branch-varying wind profile (stoch alternative).  Keyed
    # branch -> analysis time -> per-step share of the 100 MW cap.
    # t0-branching, so BOTH periods are per-branch.  ``up`` = surplus early / deficit late;
    # ``low`` = the mirror; ``mid`` = flat (byte-parity trunk).
    def _branch_profile(early: float, late: float) -> dict:
        # One forecast per branch, made at the fan's analysis time t0001 and covering both periods: the
        # solve decides at t0001 and reads no forecast made later (item 255).
        return _nested([
            ("t0001", _nested([(t, early) for t in P1_STEPS] + [(t, late) for t in P2_STEPS])),
        ])

    profile_stoch = _map([
        ("mid", _branch_profile(0.10, 0.10)),
        ("up", _branch_profile(0.20, 0.00)),
        ("low", _branch_profile(0.00, 0.20)),
    ])

    # Deterministic elec demand: 12 MW at every step.
    inflow = _map([(t, -12.0) for t in STEPS])

    spec["parameter_values"] = [
        ["model", "flextool", "solves",
         _pack({"value_type": "str", "data": ["stoch_2p_free"]}, "array"),
         "init"],
        ["timeline", "y6h", "timestep_duration",
         _pack(_map([(t, 1.0) for t in STEPS]), "map"), "init"],
        ["timeset", "ts1", "timeline", _pack("y6h", "str"), "init"],
        ["timeset", "ts1", "timeset_duration",
         _pack(_map([(t, 1.0) for t in P1_STEPS]), "map"), "init"],
        ["timeset", "ts2", "timeline", _pack("y6h", "str"), "init"],
        ["timeset", "ts2", "timeset_duration",
         _pack(_map([(t, 1.0) for t in P2_STEPS]), "map"), "init"],
        ["solve", "stoch_2p_free", "period_timeset",
         _pack(_map([("p2035", "ts1"), ("p2040", "ts2")]), "map"), "init"],
        ["solve", "stoch_2p_free", "realized_periods",
         _pack({"value_type": "str", "data": ["p2035", "p2040"]}, "array"),
         "init"],
        ["solve", "stoch_2p_free", "invest_periods",
         _pack({"value_type": "str", "data": ["p2035"]}, "array"),
         "init"],
        ["solve", "stoch_2p_free", "solve_mode",
         _pack("single_solve", "str"), "init"],
        ["solve", "stoch_2p_free", "years_represented",
         _pack(_map([("p2035", 1.0), ("p2040", 1.0)]), "map"), "init"],
        # ---- base: system data ----------------------------------------
        ["node", "elec", "node_type", _pack("balance", "str"), "base"],
        ["node", "elec", "penalty_up", _pack(10000.0, "float"), "base"],
        ["node", "elec", "penalty_down", _pack(10000.0, "float"), "base"],
        ["node", "elec", "inflow", _pack(inflow, "map"), "base"],
        ["unit", "wind", "existing", _pack(100.0, "float"), "base"],
        ["unit", "wind", "efficiency", _pack(1.0, "float"), "base"],
        ["unit__node__profile", ["wind", "elec", "wprof"], "profile_method",
         _pack("upper_limit", "str"), "base"],
        ["profile", "wprof", "profile", _pack(profile_base, "map"), "base"],
        ["unit", "base", "efficiency", _pack(1.0, "float"), "base"],
        ["unit", "base", "existing", _pack(0.0, "float"), "base"],
        ["unit", "base", "virtual_unitsize", _pack(1.0, "float"), "base"],
        ["unit", "base", "invest_method",
         _pack("invest_total", "str"), "base"],
        ["unit", "base", "invest_cost", _pack(20.0, "float"), "base"],
        ["unit", "base", "discount_rate", _pack(0.05, "float"), "base"],
        ["unit", "base", "lifetime_technical", _pack(1.0, "float"), "base"],
        ["unit", "base", "lifetime_method", _pack("reinvest_automatic", "str"), "base"],  # the default before data version 86
        ["unit", "base", "invest_max_total", _pack(150.0, "float"),
         "base"],
        ["unit__outputNode", ["base", "elec"], "other_operational_cost",
         _pack(5.0, "float"), "base"],
        # ---- stoch: branches + branch-varying profile + storage --------
        ["group", "stoch_g", "include_stochastics", _pack("yes", "str"),
         "stoch"],
        ["profile", "wprof", "profile", _pack(profile_stoch, "map"),
         "stoch"],
        ["solve", "stoch_2p_free", "stochastic_branches",
         _pack(stochastic_branches, "map"), "stoch"],
        ["solve", "stoch_2p_free", "dispatch_realization_method",
         _pack("within_solve", "str"), "stoch"],
        ["node", "resv", "node_type", _pack("balance", "str"), "stoch"],
        *RESV[1],
        ["unit", "charge", "efficiency", _pack(1.0, "float"), "stoch"],
        ["unit", "charge", "existing", _pack(100.0, "float"), "stoch"],
        ["unit", "discharge", "efficiency", _pack(1.0, "float"), "stoch"],
        ["unit", "discharge", "existing", _pack(100.0, "float"), "stoch"],
        ["unit__outputNode", ["discharge", "elec"], "other_operational_cost",
         _pack(0.01, "float"), "stoch"],
    ]
    return spec


def main() -> None:
    spec = build()
    out = FIXTURES / "stoch_two_period_free_ops.json"
    write_built_fixture(spec, out)
    print(f"Wrote {out} "
          f"({len(spec['parameter_values'])} parameter values)")


if __name__ == "__main__":
    main()
