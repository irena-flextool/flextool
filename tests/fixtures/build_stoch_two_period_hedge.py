"""Build ``tests/fixtures/stoch_two_period_hedge.json`` — the Slice E
hedged two-stage (mid-horizon reveal) fixture (design
``specs/sliceE_invest_na_design.md`` §8).

Two 3-step periods ``p2035`` (t0001-t0003) / ``p2040`` (t0004-t0006).  The
lever that makes hedging valuable: a period-Map ``invest_cost``
``{p2035: 2, p2040: 6}`` of a plant whose ``lifetime_technical`` (2 years)
spans both periods, so the FIRST-STAGE (p2035) capacity is cheaper per
delivered p2040-MW than the recourse (p2040) capacity — the p2035 plant is
still in service at p2040, so pre-positioning under uncertainty pays off.

Two scenarios drive the WS < RP < EEV proof on IDENTICAL scenario data,
differing ONLY in WHERE the branches are declared:

  * ``hedge``     — reveal at **p2040** (mid-horizon).  ``v_invest[base,
    p2035]`` is a single SHARED first-stage decision (Option B: the shared
    trunk, NA by construction).  Hand-calc objective **165 000** (RP).
  * ``hedge_ws``  — reveal at **p2035** (fan-at-first-step, the Slice-D
    wait-and-see topology).  ``v_invest`` is scenario-specific; each
    scenario builds all-first-stage.  Hand-calc objective **150 000** (WS).

``RP − WS = 15 000 = EVPI > 0`` — a direct behavioural proof that the
mid-horizon first stage is genuinely shared (§8.3).

Effective demand seen by the investable ``base`` unit (design §8.1: p2035 =
40 shared; p2040 high = 120, low = 60) is produced supply-side —
NO stochastic NODE, so the LP stays separable / storage-free and the
hand-calc is tractable (mirrors ``build_stoch_two_period_invest`` §8's
mechanism note).  A free existing ``wind`` unit with a branch-varying
``upper_limit`` profile carves the residual that ``base`` must cover:

  * node ``elec`` demand = 120 MW at every step (deterministic inflow).
  * wind existing 100 MW, cost 0; profile (share of 100 MW):
      - p2035 (pre-reveal, SHARED across branches): 0.8 → wind 80 →
        base residual 40 (= D1).  In ``hedge`` the realized branch ``real``
        (``realized: yes``, not a weighted forecast) gives it at the solve's
        start: a forecasts-only fan has no series before the reveal (item 250).
      - p2040 high:            0.0 → wind  0 → base residual 120 (= D2 high).
      - p2040 low:             0.6 → wind 60 → base residual  60 (= D2 low).
  * unit ``base`` → ``elec`` — the investable peaker (virtual_unitsize 1,
    invest_total, discount_rate 0, lifetime_technical 2 = payback time →
    straight-line annuity per MW and year = cost·1000 / 2, at every
    discount_offset_investment; the plant built in p2035 serves p2035 and
    p2040 (one plant, no replacement inside the horizon) → K1 = 2·(2·1000/2)
    = 2000, the plant built in p2040 serves p2040 → K2 = 6·1000/2 = 3000),
    ``invest_max_total`` 150 (non-binding; the per-path cap witness §8.3).

**No inflation / no solve-level discount** (design §8.1 F3): the exact
165 000 golden requires ``inv_factor ≡ 1.0``, i.e. the SOLVE-level
inflation scalar = 0.  This builder authors NO ``model.social_discount_rate``,
NO ``discount_offset_investment/operations``, and NO solve-level
``discount_rate`` — all left at their 0.0 default.  The entity
``discount_rate`` on ``base`` drives ONLY the CRF (the annuity), a
distinct knob (here 0: the straight-line annuity).

Hand calculation (design §8.2), ``x = v_invest[base, p2035]``,
``r_s = v_invest[base, p2040_s]``, weights ``w_high = 0.25`` (D2 = 120),
``w_low = 0.75`` (D2 = 60):

    RP  = min_x 2000·x + Σ_s w_s·3000·(D2_s − x)^+
        → x* = 60 (hedge between 60 and 120, above D1 = 40)
        → 2000·60 + 0.25·3000·60 = 120 000 + 45 000 = 165 000.
    WS  = 0.75·(2000·60) + 0.25·(2000·120) = 90 000 + 60 000 = 150 000.

Run:  ~/venv-spi/bin/python tests/fixtures/build_stoch_two_period_hedge.py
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


def _pack(value: object, value_type: str) -> list:
    return [
        base64.b64encode(json.dumps(value).encode()).decode("ascii"),
        value_type,
    ]


def _map(pairs: list[tuple[str, object]]) -> dict:
    return {"index_type": "str", "data": [[k, v] for k, v in pairs]}


def _nested(pairs: list[tuple[str, object]]) -> dict:
    return {"type": "map", "index_type": "str",
            "data": [[k, v] for k, v in pairs]}


#: The storage of node ``resv`` (named as the node) in alternative ``storage``: 1000 MWh, start 50 %, each horizon
#: ends at 50 %.
RESV = storage_rows("resv", unit_size_energy=1000.0, number_of_existing_storages=1.0, pack=b64_auto,
                    alternative="storage", described=True, storage_state_start=0.5,
                    storage_start_end_method="fix_start", storage_solve_horizon_method="use_reference_value",
                    storage_state_reference_value=0.5)


def build() -> dict:
    spec: dict = schema_sections("packed")

    spec["alternatives"] = [
        ["init", "Model, solve and time structure"],
        ["base", "System data (base invest + wind + elec demand)"],
        ["stoch", "include_stochastics + branch-varying wind + investments_at_reveal_period"],
        ["rp", "stochastic_branches at p2040 (mid-horizon reveal)"],
        ["ws", "stochastic_branches at p2035 (wait-and-see / fan-at-first)"],
        ["na_window", "investments_after_reveal_period: the p2035 "
                      "investment shared (the standard two-stage mode)"],
        ["divest", "base invest_retire_total + existing 50 so v_divest "
                   "exists (T-Divest: divest tied too, F2)"],
        ["invest_none", "invest_solve_branching_method operations_only "
                        "(T-None: every investment shared)"],
        ["storage", "stochastic-group storage node (T-S: storage NA + "
                    "mid-horizon predecessor linkage)"],
    ]
    spec["scenarios"] = [
        ["hedge", False, "Mid-horizon reveal at p2040 (RP = 165 000)"],
        ["hedge_ws", False,
         "Wait-and-see fan-at-p2035 control (WS = 150 000)"],
        ["hedge_storage", False,
         "Mid-horizon reveal + stochastic-group storage node (T-S)"],
        ["hedge_na_window", False,
         "Invest-NA window main mode: fan-at-t0 + "
         "investments_after_reveal_period (RP = 165 000)"],
        ["hedge_na_divest", False,
         "T-Divest: divest-eligible base under recourse+window — "
         "non_anticipativity_divest_p ties first-period divest too (F2)"],
        ["hedge_na_none", False,
         "T-None: operations_only over the na_window layers "
         "— every investment one plan (no invest-NA rows)"],
    ]
    spec["scenario_alternatives"] = [
        ["hedge", "init", "base"],
        ["hedge", "base", "stoch"],
        ["hedge", "stoch", "rp"],
        ["hedge", "rp", None],
        ["hedge_ws", "init", "base"],
        ["hedge_ws", "base", "stoch"],
        ["hedge_ws", "stoch", "ws"],
        ["hedge_ws", "ws", None],
        # Main mode: the fan-at-t0 (ws) topology PLUS the invest-NA window.
        ["hedge_na_window", "init", "base"],
        ["hedge_na_window", "base", "stoch"],
        ["hedge_na_window", "stoch", "ws"],
        ["hedge_na_window", "ws", "na_window"],
        ["hedge_na_window", "na_window", None],
        ["hedge_na_divest", "init", "base"],
        ["hedge_na_divest", "base", "stoch"],
        ["hedge_na_divest", "stoch", "ws"],
        ["hedge_na_divest", "ws", "na_window"],
        ["hedge_na_divest", "na_window", "divest"],
        ["hedge_na_divest", "divest", None],
        ["hedge_na_none", "init", "base"],
        ["hedge_na_none", "base", "stoch"],
        ["hedge_na_none", "stoch", "ws"],
        ["hedge_na_none", "ws", "na_window"],
        ["hedge_na_none", "na_window", "invest_none"],
        ["hedge_na_none", "invest_none", None],
        ["hedge_storage", "init", "base"],
        ["hedge_storage", "base", "stoch"],
        ["hedge_storage", "stoch", "rp"],
        ["hedge_storage", "rp", "storage"],
        ["hedge_storage", "storage", None],
    ]

    spec["entities"] = [
        ["group", "stoch_g", None],
        ["model", "flextool", None],
        ["node", "elec", None],
        ["node", "resv", None],
        ["profile", "wprof", None],
        ["solve", "stoch_2p_hedge", None],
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
        ["node", ["elec"], "init", True],
        ["unit", ["base"], "init", True],
        ["unit", ["wind"], "init", True],
        ["node", ["resv"], "storage", True],
        ["storage", ["resv"], "storage", True],
        ["unit", ["charge"], "storage", True],
        ["unit", ["discharge"], "storage", True],
    ]

    # ---- init: model / solve / time structure --------------------------
    # Mid-horizon reveal (scenario ``hedge``): branches declared at p2040.
    # ``real`` (realized: yes, not a weighted forecast) provides the shared
    # p2035 data before the reveal and the realization dispatch.
    stochastic_branches_rp = _map([
        ("p2040", _nested([
            ("high", _nested([("t0004", _nested([("no", 1.0)]))])),
            ("low", _nested([("t0004", _nested([("no", 3.0)]))])),
            ("real", _nested([("t0004", _nested([("yes", 0.0)]))])),
        ])),
    ])
    # Wait-and-see (scenario ``hedge_ws``): branches declared at p2035.
    stochastic_branches_ws = _map([
        ("p2035", _nested([
            ("high", _nested([("t0001", _nested([("no", 1.0)]))])),
            ("low", _nested([("t0001", _nested([("no", 3.0)]))])),
        ])),
    ])
    # Deterministic profile (base alternative) — matches the high branch:
    # 0.8 at p2035 (wind 80 → residual 40), 0.0 at p2040 (residual 120).
    profile_base = _map(
        [(t, 0.80) for t in P1_STEPS] + [(t, 0.0) for t in P2_STEPS]
    )
    # Branch-varying wind profile (stoch alternative).  Keyed
    # branch → period-first-step → per-step share of the 100 MW wind cap.
    # One forecast per branch, made at the ws fan's analysis time t0001 and
    # covering both periods (the solve reads no forecast made later, item
    # 255).  p2035 is SHARED (0.8 in BOTH branches); p2040: high 0.0
    # (residual 120), low 0.6 (residual 60).
    profile_stoch = _map([
        ("high", _nested([
            ("t0001", _nested([(t, 0.80) for t in P1_STEPS]
                              + [(t, 0.0) for t in P2_STEPS])),
        ])),
        ("low", _nested([
            ("t0001", _nested([(t, 0.80) for t in P1_STEPS]
                              + [(t, 0.60) for t in P2_STEPS])),
        ])),
    ])
    # Mid-horizon reveal (rp alternative): before the reveal p2035 reads the
    # realized branch ``real`` at the solve's start t0001 (0.8, as above); the
    # forecasts give p2040 only; ``real`` realizes the low forecast at p2040.
    profile_rp = _map([
        ("high", _nested([("t0004", _nested([(t, 0.0) for t in P2_STEPS]))])),
        ("low", _nested([("t0004", _nested([(t, 0.60) for t in P2_STEPS]))])),
        ("real", _nested([
            ("t0001", _nested([(t, 0.80) for t in P1_STEPS])),
            ("t0004", _nested([(t, 0.60) for t in P2_STEPS])),
        ])),
    ])
    # Deterministic demand: 120 MW at every step (both periods).
    inflow = _map([(t, -120.0) for t in STEPS])
    # Period-Map invest_cost of a 2-year plant at discount_rate 0: 1000 a year for a p2035 plant (first stage
    # cheap), 3000 a year for a p2040 plant (recourse dear).
    invest_cost = _map([("p2035", 2.0), ("p2040", 6.0)])

    spec["parameter_values"] = [
        ["model", "flextool", "solves",
         _pack({"value_type": "str", "data": ["stoch_2p_hedge"]}, "array"),
         "init"],
        ["timeline", "y6h", "timestep_duration",
         _pack(_map([(t, 1.0) for t in STEPS]), "map"), "init"],
        ["timeset", "ts1", "timeline", _pack("y6h", "str"), "init"],
        ["timeset", "ts1", "timeset_duration",
         _pack(_map([("t0001", 3.0)]), "map"), "init"],
        ["timeset", "ts2", "timeline", _pack("y6h", "str"), "init"],
        ["timeset", "ts2", "timeset_duration",
         _pack(_map([("t0004", 3.0)]), "map"), "init"],
        ["solve", "stoch_2p_hedge", "period_timeset",
         _pack(_map([("p2035", "ts1"), ("p2040", "ts2")]), "map"), "init"],
        ["solve", "stoch_2p_hedge", "realized_periods",
         _pack({"value_type": "str", "data": ["p2035", "p2040"]}, "array"),
         "init"],
        ["solve", "stoch_2p_hedge", "invest_periods",
         _pack({"value_type": "str", "data": ["p2035", "p2040"]}, "array"),
         "init"],
        ["solve", "stoch_2p_hedge", "realized_invest_periods",
         _pack({"value_type": "str", "data": ["p2035", "p2040"]}, "array"),
         "init"],
        ["solve", "stoch_2p_hedge", "solve_mode",
         _pack("single_solve", "str"), "init"],
        ["solve", "stoch_2p_hedge", "years_represented",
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
        ["unit", "base", "invest_cost", _pack(invest_cost, "map"), "base"],
        ["unit", "base", "discount_rate", _pack(0.0, "float"), "base"],
        ["unit", "base", "lifetime_technical", _pack(2.0, "float"), "base"],
        ["unit", "base", "lifetime_method", _pack("reinvest_automatic", "str"), "base"],  # the default before data version 86
        ["unit", "base", "invest_max_total", _pack(150.0, "float"),
         "base"],
        ["unit__outputNode", ["base", "elec"], "other_operational_cost",
         _pack(0.0, "float"), "base"],
        # ---- stoch: branches + branch-varying profile + recourse -------
        ["group", "stoch_g", "include_stochastics", _pack("yes", "str"),
         "stoch"],
        ["profile", "wprof", "profile", _pack(profile_stoch, "map"),
         "stoch"],
        # The investments before the reveal are shared, each branch invests on its own from the reveal on (the
        # wait-and-see after the reveal).  A per-branch period cannot be realized: under the
        # mid-horizon reveal (rp) only p2035 is realized.
        ["solve", "stoch_2p_hedge", "invest_solve_branching_method",
         _pack("investments_at_reveal_period", "str"), "stoch"],
        ["solve", "stoch_2p_hedge", "realized_periods",
         _pack({"value_type": "str", "data": ["p2035"]}, "array"), "stoch"],
        ["solve", "stoch_2p_hedge", "realized_invest_periods",
         _pack({"value_type": "str", "data": ["p2035"]}, "array"), "stoch"],
        # ---- rp: mid-horizon reveal at p2040 ---------------------------
        ["solve", "stoch_2p_hedge", "stochastic_branches",
         _pack(stochastic_branches_rp, "map"), "rp"],
        ["solve", "stoch_2p_hedge", "dispatch_realization_method",
         _pack("within_solve", "str"), "rp"],
        ["profile", "wprof", "profile", _pack(profile_rp, "map"), "rp"],
        # ---- ws: wait-and-see reveal at p2035 --------------------------
        ["solve", "stoch_2p_hedge", "stochastic_branches",
         _pack(stochastic_branches_ws, "map"), "ws"],
        ["solve", "stoch_2p_hedge", "dispatch_realization_method",
         _pack("within_solve", "str"), "ws"],
        # The reveal at the first period: every investment is per branch, nothing can be realized.
        ["solve", "stoch_2p_hedge", "realized_periods",
         _pack({"value_type": "str", "data": []}, "array"), "ws"],
        ["solve", "stoch_2p_hedge", "realized_invest_periods",
         _pack({"value_type": "str", "data": []}, "array"), "ws"],
        # ---- na_window: invest-NA window main mode (v72) ---------------
        # Layered on ``ws`` (fan-at-t0): investments_after_reveal_period
        # ties v_invest/v_divest at the reveal p2035 across branches (shared
        # first stage) while p2040 invests per-branch; operations branch
        # from t0.  The tie reproduces the Option-B hedge RP = 165 000 by
        # CONSTRAINT (vs the mid-horizon ``hedge`` scenario's shared trunk
        # by construction).  p2035 is shared, so it is realized.
        ["solve", "stoch_2p_hedge", "invest_solve_branching_method",
         _pack("investments_after_reveal_period", "str"), "na_window"],
        ["solve", "stoch_2p_hedge", "realized_periods",
         _pack({"value_type": "str", "data": ["p2035"]}, "array"), "na_window"],
        ["solve", "stoch_2p_hedge", "realized_invest_periods",
         _pack({"value_type": "str", "data": ["p2035"]}, "array"), "na_window"],
        # ---- divest: base divest-eligible (T-Divest, F2) ---------------
        # invest_retire_total is in BOTH the invest- and divest-allowed
        # method sets; a non-zero salvage_value makes the divest annuity
        # (eead) structurally non-zero so the entity enters ed_divest and
        # v_divest_p exists at every fanned invest period.  Existing 50
        # gives it capacity to retire.  Under recourse+window the invest
        # AND divest ties both fire, so the NET first-stage capacity
        # (existing + invest − divest) is shared across branches.
        ["unit", "base", "invest_method",
         _pack("invest_retire_total", "str"), "divest"],
        ["unit", "base", "existing", _pack(50.0, "float"), "divest"],
        ["unit", "base", "net_salvage_value", _pack(1.0, "float"), "divest"],
        # invest_retire_total reads retire_max_total: inf, no limit (what a missing one gave before it became an
        # input error)
        ["unit", "base", "retire_max_total", _pack(float("inf"), "float"), "divest"],
        # ---- invest_none: none composition (T-None) --------------------
        ["solve", "stoch_2p_hedge", "invest_solve_branching_method",
         _pack("operations_only", "str"), "invest_none"],
        ["solve", "stoch_2p_hedge", "realized_periods",
         _pack({"value_type": "str", "data": ["p2035", "p2040"]}, "array"), "invest_none"],
        ["solve", "stoch_2p_hedge", "realized_invest_periods",
         _pack({"value_type": "str", "data": ["p2035", "p2040"]}, "array"), "invest_none"],
        # ---- storage: a stochastic-group storage node (T-S) ------------
        # ``resv`` (a node with its storage) is in ``stoch_g`` (via group__node), so
        # under recourse mid-horizon the dispatch NA net-charge pinning
        # (``non_anticipativity_storage_use``) fires on (p2040, p2040_low),
        # and the storage-continuity linkage couples the branch copy's
        # v_state to the shared pre-reveal trunk's end-state.  It is idle
        # (base+wind already meet demand) so the RP objective is unchanged;
        # this scenario is structural-only.
        ["node", "resv", "node_type", _pack("balance", "str"), "storage"],
        *RESV[1],
        ["unit", "charge", "efficiency", _pack(1.0, "float"), "storage"],
        ["unit", "charge", "existing", _pack(100.0, "float"), "storage"],
        ["unit", "discharge", "efficiency", _pack(1.0, "float"), "storage"],
        ["unit", "discharge", "existing", _pack(100.0, "float"), "storage"],
    ]
    return spec


def main() -> None:
    spec = build()
    out = FIXTURES / "stoch_two_period_hedge.json"
    write_built_fixture(spec, out)
    print(f"Wrote {out} "
          f"({len(spec['parameter_values'])} parameter values)")


if __name__ == "__main__":
    main()
