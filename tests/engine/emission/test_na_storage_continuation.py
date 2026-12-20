"""Tier-7: ``non_anticipativity_storage_use`` composes with
continuation cohort names (design
``specs/step05_continuation_fanout_design.md`` §5 / round-2 review
finding 1).

Fixture: an in-memory storage-bearing variant of
``tests/fixtures/stoch_two_period.json`` — a storage node
``reservoir`` (fed by inflow, drained by a free ``hydro`` unit into
``city``) is added to the stochastic group via ``group__node``.  The
variant is derived in-memory so the committed hand-calc fixture stays
the single source of truth (mirrors the ``lh2_master_build_db_url``
pattern); no hand calculation is needed — this is a structural
constraint-domain test.

Forecast-to-forecast ground: the base ``stoch_two_period`` fixture has a
SINGLE forecast (``low``) per reveal, which under the corrected model makes
non-anticipativity vacuous (a single forecast has nothing to tie).  This
structural continuation test therefore adds a SECOND forecast (``high``,
``realized: no``) to its in-memory variant so the NA family fires
forecast-to-forecast and the continuation composition can still be
witnessed.  (This is a self-contained addition to the test's own derived
variant; the committed hand-calc fixtures the degenerate-fixture slice R3
targets are untouched.)

Post-fix, ``period_branch_full`` gains the continuation pairs and
``period_in_use`` gains ``p2035_high`` / ``p2040_low`` / ``p2040_high``.  The
raw ``db_pairs`` (``model/core/`` NA dispatch: ``d != b``, ``b ∈
period_in_use``) anchors every forecast to the trunk; the re-ground turns
each anchor group into a FORECAST star keyed on the first forecast in
solve order, i.e. in ``stochastic_branches`` order (never by name).  The
variant lists ``rlz`` (``yes``, the realised designation, not a forecast),
``low``, ``high``: the reference is ``p2035_low`` / ``p2040_low`` and
``high`` is tied to it (with two forecasts any reference gives the same
tie):

    1 stoch node x [(p2035_low, p2035_high) x 3 t
                    + (p2040_low, p2040_high) x 3 t]
    = 6 LP rows.

DEFECT PIN: pre-fix the continuation cohort had no active time, so
``period_in_use`` lacked the p2040 forecast copies, ``dt_non_anticipativity``
had no p2040 rows, and the constraint collapsed to the branching-period
rows only (3), with no p2040 continuation domain row at all.
"""
from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
TESTS_DIR = REPO_ROOT / "tests"
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

from tests.engine.emission._helpers import (  # noqa: E402
    assert_cstr_absent,
    assert_cstr_row_count,
    build,
)
from tests.db_utils import storage_rows  # noqa: E402
from tests.engine._unit_db import is_realization  # noqa: E402


def _val(v: "str | float") -> list:
    return [
        base64.b64encode(json.dumps(v).encode()).decode("ascii"),
        "float" if isinstance(v, float) else "str",
    ]


def _nested(pairs):
    return {"type": "map", "index_type": "str",
            "data": [[k, v] for k, v in pairs]}


@pytest.fixture(scope="module")
def storage_variant_run(tmp_path_factory, test_solver_config_dir):
    """Build + cascade-run the storage-bearing variant's ``stoch``
    scenario; returns the finished run (:class:`tests._support.load.ScenarioRun`)."""
    from db_utils import json_to_db

    from flextool.update_flextool.db_migration import migrate_database

    from tests._support.load import run_scenario

    spec = json.loads(
        (TESTS_DIR / "fixtures" / "stoch_two_period.json").read_text()
    )
    # reservoir: one storage of 5000 MWh, fix_start 0.5, reference value 0.5.
    s_ents, s_vals = storage_rows(
        "reservoir", unit_size_energy=5000.0, number_of_existing_storages=1.0,
        storage_start_end_method="fix_start", storage_state_start=0.5,
        storage_solve_horizon_method="use_reference_value",
        storage_state_reference_value=0.5, pack=_val, alternative="base",
        described=True)
    spec["entities"] += [
        ["node", "reservoir", None],
        *s_ents,
        ["unit", "hydro", None],
        ["group__node", ["stoch_g", "reservoir"], None],
        ["unit__inputNode", ["hydro", "reservoir"], None],
        ["unit__outputNode", ["hydro", "city"], None],
    ]
    spec["entity_alternatives"] += [
        ["node", ["reservoir"], "init", True],
        ["storage", ["reservoir"], "init", True],
        ["unit", ["hydro"], "init", True],
    ]
    spec["parameter_values"] += [
        *s_vals,
        ["node", "reservoir", "inflow", _val(50.0), "base"],
        ["unit", "hydro", "existing", _val(100.0), "base"],
        ["unit", "hydro", "efficiency", _val(1.0), "base"],
    ]

    # Forecast-to-forecast: add a SECOND forecast ``high`` (realized: no)
    # alongside ``low`` so each reveal has >=2 forecasts and the NA family
    # fires (a single forecast would be vacuous under the corrected model).
    # ``rlz`` stays the realised designation (keeps the trunk period name).
    branches_2fc = {
        "index_type": "str",
        "data": [[
            "p2035",
            _nested([
                ("rlz",  _nested([("t0001", _nested([("yes", 1.0)]))])),
                ("low",  _nested([("t0001", _nested([("no", 1.5)]))])),
                ("high", _nested([("t0001", _nested([("no", 1.5)]))])),
            ]),
        ]],
    }
    replaced = False
    for row in spec["parameter_values"]:
        if (row[0] == "solve" and row[2] == "stochastic_branches"):
            row[3] = [
                base64.b64encode(json.dumps(branches_2fc).encode())
                .decode("ascii"),
                "map",
            ]
            replaced = True
    assert replaced, "stoch_two_period.json has no stochastic_branches row"

    # The realization dispatch that ``rlz: yes`` adds reads the wind profile of branch ``rlz``, which the
    # fixture's ``wprof`` (forecasts ``high`` / ``low`` made at t0001) does not give: it read 0 at every step,
    # an input error since item 307.  ``rlz`` gets the ``high`` series (the actual wind equals the high forecast).
    (wprof,) = [row for row in spec["parameter_values"]
                if row[:3] == ["profile", "wprof", "profile"] and row[4] == "stoch"]
    wind = json.loads(base64.b64decode(wprof[3][0]))
    (high,) = [series for branch, series in wind["data"] if branch == "high"]
    wind["data"].append(["rlz", high])
    wprof[3] = [base64.b64encode(json.dumps(wind).encode()).decode("ascii"), "map"]

    root = tmp_path_factory.mktemp("_root_na_storage_continuation")
    json_path = root / "stoch_two_period_storage.json"
    json_path.write_text(json.dumps(spec))
    db_path = root / "stoch_two_period_storage.sqlite"
    url = json_to_db(json_path, db_path)
    migrate_database(url)

    return run_scenario(
        url, "stoch", root / "work_stoch",
        solver_config_dir=test_solver_config_dir,
    )


@pytest.mark.emission
def test_na_storage_use_composes_with_continuation_cohorts(
    storage_variant_run,
) -> None:
    # The ``rlz: yes`` designation adds a realization solve after the stochastic one; the NA rows
    # live in the stochastic solve.
    stochastic = [s.solve_name for s in storage_variant_run.steps if not is_realization(s.solve_name)]
    pb, data = build(storage_variant_run, step=stochastic[-1])

    # Fixture invariants — the continuation structures are populated.
    assert data.dt_non_anticipativity is not None
    assert data.period_branch_full is not None
    assert data.groupStochastic is not None
    assert data.period_in_use_set is not None
    piu = set(str(v) for v in data.period_in_use_set["d"].to_list())
    assert {"p2035", "p2035_low", "p2035_high",
            "p2040", "p2040_low", "p2040_high"} <= piu

    # dtna == the 6 realized (d, t) rows.
    assert data.dt_non_anticipativity.height == 6

    # Domain: forecast-to-forecast star keyed on d_ref=p2035_low /
    # p2040_low (first forecast in the stochastic_branches list rlz, low,
    # high; rlz is the realised designation), tying high to it.  1 stoch
    # node x [(p2035_low, p2035_high) x 3 + (p2040_low, p2040_high) x 3]
    # = 6 rows (DEFECT PIN — pre-fix the p2040 continuation
    # pair was absent, collapsing to 3; the trunk p2035/p2040 is NOT a hub).
    assert_cstr_row_count(pb, "non_anticipativity_storage_use", 6)

    recs = pb.cstrs_named("non_anticipativity_storage_use")
    assert len(recs) == 1
    over = recs[0].over
    assert set(over.columns) >= {"n", "d", "b", "t"}
    rows = sorted(
        (str(r["n"]), str(r["d"]), str(r["b"]), str(r["t"]))
        for r in over.rows(named=True)
    )
    assert rows == sorted(
        [("reservoir", "p2035_low", "p2035_high", t)
         for t in ("t0001", "t0002", "t0003")]
        + [("reservoir", "p2040_low", "p2040_high", t)
           for t in ("t0004", "t0005", "t0006")]
    )
    # The realised trunk is tied to nothing (forecast-to-forecast).
    d_vals = {str(r["d"]) for r in over.rows(named=True)}
    b_vals = {str(r["b"]) for r in over.rows(named=True)}
    assert not ({"p2035", "p2040"} & (d_vals | b_vals)), (d_vals, b_vals)

    # No online / reserve providers in this fixture.
    assert_cstr_absent(pb, "non_anticipativity_online_integer")
    assert_cstr_absent(pb, "non_anticipativity_online_linear")
    assert_cstr_absent(pb, "non_anticipativity_reserve")
