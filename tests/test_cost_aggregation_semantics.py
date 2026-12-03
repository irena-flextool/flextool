"""Cost-aggregation semantic tests (P3b audit).

Purpose
-------
These tests pin down the exact factors the Python post-processing in
``flextool/process_outputs/calc_costs.py`` and
``flextool/process_outputs/calc_slacks.py`` must apply so that the
period-level and horizon-level cost totals it publishes match the LP
objective value reported by the solver.

Each test runs an existing small scenario, reads the CSV outputs that the
normal pipeline produces (``summary_solve.csv``, ``costs__dt.csv``,
``slack__*__d.csv``, etc.), and compares them to hand-derived expected
values computed from the inputs and the variable values.

Running
-------
.. code-block:: bash

   pytest tests/test_cost_aggregation_semantics.py -v

Do NOT run the full ``tests/`` suite from here -- another agent is working
on scenario golden files concurrently.

Variables covered
-----------------
* ``vq_state_up / vq_state_down``         — per-timestep node slack (MW)
* ``vq_capacity_margin``                  — per-period group slack (MW)
* ``vq_inertia``                          — per-timestep dimensionless slack
* ``vq_non_synchronous``                  — per-timestep group slack (MW)
* ``p_timestep_weight``                   — per-(period, timestep) weight
* Pre-existing fixed cost / divest fixed cost (constants)

Semantic classes
----------------
The mod objective for each cost term uses a characteristic scaling set.
After aggregation, the Python side must apply the same set exactly:

================================  =================================================
term                              Python factors that must appear
================================  =================================================
commodity/co2/varCost/reserve     flow  x step_duration x rp_weight x inflation
startup                           startup x unitsize x rp_weight x inflation
node-state slack                  q x capacity x step_duration x rp_weight
                                  x penalty x inflation
inertia slack                     q x inertia_limit x step_duration x rp_weight
                                  x penalty_inertia x inflation
non-sync slack                    q x group_capacity x step_duration x rp_weight
                                  x penalty_non_sync x inflation
reserve slack                     q x reservation x step_duration x rp_weight
                                  x penalty_reserve x inflation
capacity-margin slack             q x group_capacity x penalty x 1000 x inflation
                                  (NO step_duration, NO rp_weight — period event)
================================  =================================================
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import pandas as pd
import pytest
from flextool.update_flextool.db_handle import open_database_mapping

TEST_DIR = Path(__file__).parent
REPO_ROOT = TEST_DIR.parent
OUTPUT_CONFIG = str(REPO_ROOT / "flextool" / "schemas" / "default_plots.yaml")

if str(TEST_DIR) not in sys.path:
    sys.path.insert(0, str(TEST_DIR))

from flextool.engine import run_chain_from_db  # noqa: E402  # imports after sys.path manipulation above
from flextool.engine.preprocess.params._cost_lines import COST_LINES, PRE_EXISTING_LINES  # noqa: E402
from flextool.engine.preprocess._flex_data_provider import FlexDataProvider  # noqa: E402
from flextool.process_outputs.write_outputs import write_outputs  # noqa: E402  # imports after sys.path manipulation above


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _run_scenario(
    scenario: str,
    test_db_url: str,
    test_solver_config_dir: Path,
    workdir: Path,
) -> Path:
    """Run the FlexTool pipeline end-to-end for a scenario. Returns the
    ``output_csv/<scenario>`` directory produced by ``write_outputs``.

    Δ.22 migration: ``SolverRunner.run`` was deleted, so the legacy
    ``runner.run_model()`` path raises :class:`NotImplementedError`.
    The native cascade replacement is
    :func:`flextool.engine.run_chain_from_db`.  ``csv_dump=True``
    triggers the per-solve snapshot to ``solve_data/`` so the
    cost-aggregation hand-derivations below can read
    ``p_step_duration.csv`` / ``p_rp_cost_weight.csv`` /
    ``pdProcess_*.csv``.  ``keep_solutions=True`` retains the
    flex_data_provider on every step so we can snapshot the derived
    ``input/`` frames to disk (``p_entity_unitsize.csv`` etc.).
    """
    import os
    os.chdir(workdir)

    steps = run_chain_from_db(
        test_db_url,
        scenario,
        work_folder=workdir,
        csv_dump=True,
        keep_solutions=True,
    )
    assert steps, f"run_chain_from_db returned no steps for scenario '{scenario}'"
    last_step = next(reversed(steps.values()))
    assert last_step.solution is not None and last_step.solution.optimal, (
        f"Last sub-solve for scenario '{scenario}' did not produce an "
        f"optimal solution"
    )
    # Materialise the cascade's derived input/ frames to disk so
    # downstream pandas reads (e.g. ``p_entity_unitsize.csv``) work
    # unchanged.
    provider = getattr(last_step, "flex_data_provider", None)
    if provider is not None:
        provider.snapshot_processed_inputs(workdir)
    # A stochastic solve followed by its realization solve: the solve_data of
    # the stochastic solve (its own Provider) under solve_data_<solve>/.
    for step in steps.values():
        if step is not last_step and step.flex_data_provider is not None \
                and step.flex_data_provider is not provider:
            step.flex_data_provider.snapshot_processed_inputs(workdir / f"provider_{step.solve_name}", stamp=False)

    write_outputs(
        scenario_name=scenario,
        output_location=str(workdir),
        subdir=scenario,
        output_config_path=OUTPUT_CONFIG,
        write_methods=["csv"],
        fallback_output_location=str(workdir),
        raw_output_dir=str(workdir / "output_raw"),
        solution=last_step.solution,
        solve_name=last_step.solve_name,
        solve_steps=[
            (s.solve_name, s.flex_data, s.effective_solution)
            for s in steps.values()
        ],
        # In-memory path requires a Provider; this harness asserts on cost
        # aggregation, not group flows, so an empty Provider keeps its
        # output (empty group sets) identical while satisfying the contract.
        flex_data_provider=FlexDataProvider(),
    )
    return workdir / "output_csv" / scenario


def _read_pdt_process_param_for(
    csv_path: Path, *, process: str, solve: str,
) -> pd.Series:
    """Load a long-format ``pdtProcess_<param>.csv``
    (columns: ``process,period,time,value``) and return a Series of the
    ``value`` for the given ``process``, indexed by
    ``(solve, period, time)``.

    The native cascade writes these as long format (matching the .mod
    input schema).  The legacy mod also wrote a wide-format dump to
    ``solve__pdtProcess_<param>.csv`` post-solve; that file is not
    produced by the cascade because the values are time-invariant for a
    single-solve dispatch and identical to the long-format input.
    """
    df = pd.read_csv(csv_path)
    sub = df[df["process"] == process]
    assert not sub.empty, (
        f"{csv_path.name} contains no rows for process={process!r}; "
        f"available processes: {sorted(df['process'].unique().tolist())}"
    )
    out = pd.Series(
        sub["value"].astype(float).to_numpy(),
        index=pd.MultiIndex.from_arrays(
            [
                [solve] * len(sub),
                sub["period"].astype(str).to_numpy(),
                sub["time"].astype(str).to_numpy(),
            ],
            names=["solve", "period", "time"],
        ),
        name=process,
    )
    return out


def _read_entity_unitsize(workdir: Path, entity: str) -> float:
    """Read the per-entity unitsize from ``solve_data/p_entity_unitsize.csv``.

    Layout written by the cascade is long-format ``entity,value`` (one
    row per entity).  Returns the value for ``entity``.  The legacy
    pipeline emitted a wide-transposed ``input/p_entity_unitsize.csv``
    (``entity,e1,e2,…`` / ``value,v1,v2,…``); the cascade's
    ``snapshot_processed_inputs`` writes the same long form to
    ``workdir/p_entity_unitsize.csv`` and the per-solve
    ``DIRECT_WRITES`` dumps it under ``solve_data/``.  Both have the
    same ``entity,value`` schema.
    """
    for path in (
        workdir / "solve_data" / "p_entity_unitsize.csv",
        workdir / "p_entity_unitsize.csv",
        workdir / "input" / "p_entity_unitsize.csv",
    ):
        if path.exists():
            df = pd.read_csv(path)
            if "entity" in df.columns and "value" in df.columns:
                # Long format.
                row = df.loc[df["entity"] == entity]
                assert not row.empty, (
                    f"Entity {entity!r} not in {path}; "
                    f"available: {df['entity'].tolist()}"
                )
                return float(row["value"].iloc[0])
            # Legacy wide-transposed: index_col=0 → row "value" carries
            # per-entity unitsize columns.
            df = pd.read_csv(path, index_col=0)
            return float(df.loc["value", entity])
    raise FileNotFoundError(
        f"p_entity_unitsize.csv not found in {workdir} (checked "
        f"solve_data/, root, and input/)."
    )


def _read_pdt_step_duration(
    solve_data: Path, *, solve: str,
) -> pd.Series:
    """Return per-(solve, period, time) ``step_duration`` as a Series.

    The native cascade emits ``solve_data/steps_in_use.csv`` with
    columns ``period,step,step_duration`` (no ``solve`` column — single
    solve per workdir).  Broadcast ``solve`` across rows so the Series
    aligns with the (solve, period, time) MultiIndex used elsewhere.
    The legacy mod printf wrote ``p_step_duration.csv`` as
    ``solve,period,time,value``; the cascade replaces that with this
    sparse handoff CSV.
    """
    p = solve_data / "steps_in_use.csv"
    df = pd.read_csv(p)
    n = len(df)
    return pd.Series(
        df["step_duration"].astype(float).to_numpy(),
        index=pd.MultiIndex.from_arrays(
            [
                [solve] * n,
                df["period"].astype(str).to_numpy(),
                df["step"].astype(str).to_numpy(),
            ],
            names=["solve", "period", "time"],
        ),
        name="step_duration",
    )


def _read_pdt_timestep_weight(
    solve_data: Path, *, solve: str, periods: list[str], times: list[str],
) -> pd.Series:
    """Return per-(solve, period, time) ``timestep_weight`` Series.

    The cascade emits ``solve_data/timestep_weight.csv`` sparsely
    (header-only when all weights default to 1.0).  Fill missing rows
    with 1.0 to match the .mod default, then index by
    (solve, period, time).
    """
    p = solve_data / "timestep_weight.csv"
    df = pd.read_csv(p)
    weights: dict[tuple[str, str], float] = {}
    if not df.empty and "period" in df.columns and "time" in df.columns:
        for _, row in df.iterrows():
            weights[(str(row["period"]), str(row["time"]))] = float(row["weight"])
    values = [
        weights.get((str(d), str(t)), 1.0)
        for d, t in zip(periods, times)
    ]
    return pd.Series(
        values,
        index=pd.MultiIndex.from_arrays(
            [
                [solve] * len(periods),
                [str(d) for d in periods],
                [str(t) for t in times],
            ],
            names=["solve", "period", "time"],
        ),
        name="timestep_weight",
    )


def _solve_objectives(csv_dir: Path) -> dict[str, float]:
    """``{solve: LP objective}`` from the ``Solve,Objective`` block of ``summary_solve.csv``."""
    out: dict[str, float] = {}
    in_block = False
    with open(csv_dir / "summary_solve.csv", encoding="utf-8") as f:
        for row in csv.reader(f):
            if row and row[0] == "Solve":
                in_block = True
                continue
            if in_block:
                if len(row) < 2 or row[0].startswith("Total cost"):
                    break
                out[row[0]] = float(row[1])
    return out


def _read_summary_solve(csv_dir: Path) -> dict:
    """Parse ``summary_solve.csv`` into a flat dict of the top-level totals.

    Returns keys like ``objective`` (M CUR, from solver), ``total_calc`` (M
    CUR, Python full-horizon calculated total), ``penalty_total`` (M CUR),
    etc.  Values past the first comma-separated tokens are ignored.
    """
    rows = []
    with open(csv_dir / "summary_solve.csv", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            if row:
                rows.append(row)

    out: dict[str, float] = {}
    for row in rows:
        if not row:
            continue
        label = row[0]
        if label.startswith('"Solve"'):
            continue
        # The solver objective is on the line after '"Solve",...' — scan all
        # rows and pick any numeric second column that isn't another label.
        if "Total cost (calculated) full horizon" in label:
            out["total_calc"] = float(row[1])
        elif "Operational costs for realized periods" in label:
            out["operational"] = float(row[1])
        elif "Total cost counted in the objective" in label:
            out["objective_total"] = float(row[1])
        elif label.endswith(" (M CUR)") and label[:-len(" (M CUR)")].lower() in COST_LINES:
            out.setdefault("lines", {})[label[:-len(" (M CUR)")].lower()] = float(row[1])
        elif "Fixed costs for pre-existing entities" in label:
            out["fixed_pre_existing"] = float(row[1])
        elif "Fixed costs for invested entities" in label:
            out["fixed_invested"] = float(row[1])
        elif "Fixed cost removal" in label:
            out["fixed_divested"] = float(row[1])
        elif "Penalty (slack) costs" in label:
            out["penalty"] = float(row[1])

    # The solver objective line is the 5th line (row index 4 after header blanks)
    # matching the pattern '<solve_name>,<value>'.  Pick the first such line.
    for row in rows:
        if (
            len(row) >= 2
            and not row[0].startswith('"')
            and not row[0].startswith("Created")
            and not row[0].startswith("CapMargin")
            and not row[0].startswith("Period")
            and "objective" not in row[0].lower()
            and row[0]  # non-empty
        ):
            try:
                out["objective"] = float(row[1])
                break
            except (ValueError, IndexError):
                continue
    return out


def _read_costs_dt(csv_dir: Path) -> pd.DataFrame:
    return pd.read_csv(csv_dir / "costs__dt.csv", index_col=[0, 1, 2])


def _read_slack_up_dt(csv_dir: Path) -> pd.DataFrame:
    return pd.read_csv(csv_dir / "slack__upward__node_state__dt.csv", index_col=[0, 1, 2])


def _read_slack_capacity_margin_d(csv_dir: Path) -> pd.DataFrame:
    return pd.read_csv(csv_dir / "slack__capacity_margin__d.csv", index_col=[0, 1])


def _read_co2_model_total(csv_dir: Path) -> float:
    """Read the ``model`` entity ``CO2`` total [Mt] from ``co2.csv``."""
    with open(csv_dir / "co2.csv", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader)  # header: param_CO2,model_wide
        row = next(reader)
    return float(row[1])


def _read_unit_input_node_dt(csv_dir: Path, *, unit: str) -> pd.Series:
    """Read ``unit__inputNode__dt.csv`` flow (MW, negative = into the unit)
    for a single ``unit`` column. Index: (solve, period, time)."""
    df = pd.read_csv(csv_dir / "unit__inputNode__dt.csv", header=[0, 1], index_col=[0, 1, 2])
    col = [c for c in df.columns if c[0] == unit][0]
    return df[col].astype(float)


# ---------------------------------------------------------------------------
# Known inputs (copied from tests/test_vq_penalties.py — same fixture)
# ---------------------------------------------------------------------------

# ``west`` node inflow for the 48 timesteps of the 2day timeset (alternative
# ``west`` in the JSON fixture).  Negative = demand.
WEST_INFLOW_48 = [
    -589, -537, -506, -482, -472, -454, -423, -438,
    -474, -518, -538, -558, -572, -564, -553, -541,
    -534, -567, -689, -696, -670, -627, -550, -458,
    -436, -446, -436, -452, -469, -507, -549, -594,
    -682, -730, -774, -802, -807, -793, -780, -768,
    -755, -767, -872, -865, -808, -735, -669, -597,
]
PENALTY_UP_WEST = 900.0          # CUR/MWh
PENALTY_DOWN_WEST = 800.0        # CUR/MWh
STEP_DURATION_H = 1.0            # 1-hour timesteps in the y2020 timeline
PERIOD_SHARE_2DAY = 48.0 / 8760  # 48h / year

# Weighted-timeset (used by ``base_weighted``): raw weights 0.5/1.0/1.5/2.0
# for the four consecutive 12-h blocks.  Total = 60, scaled by 48/60 so
# every block ends up at 0.4/0.8/1.2/1.6 (mean 1.0, preserving period
# share).
WEIGHTED_2DAY = [0.4] * 12 + [0.8] * 12 + [1.2] * 12 + [1.6] * 12

# ``capacity_margin`` scenario: group penalty and margin.
CAP_MARGIN_PENALTY = 1_000_000.0   # CUR/kW (→ × 1000 in objective to reach CUR/MW)
CAP_MARGIN_VALUE = 100.0           # MW (group capacity margin target)


# ===========================================================================
# Control: ``base`` — no rp_weight, no capacity margin, no invest.
#
# This control test is expected to PASS both before and after the fixes
# because no weighting mismatch is triggered.  If it ever fails, we know
# the aggregation got broken in an unrelated way.
# ===========================================================================

class TestBaseControl:
    @pytest.fixture(scope="class")
    def csv_dir(
        self, test_db_url: str, test_solver_config_dir: Path, tmp_path_factory: pytest.TempPathFactory
    ) -> Path:
        workdir = tmp_path_factory.mktemp("ctrl_base")
        return _run_scenario("base", test_db_url, test_solver_config_dir, workdir)

    def test_solver_obj_matches_python_total(self, csv_dir: Path) -> None:
        s = _read_summary_solve(csv_dir)
        # Solver objective is reported in M CUR (already divided).  The
        # Python total should match within the solver's tolerance (this
        # is a pure-penalty problem, no presolve-dropped constant).
        assert s["objective"] == pytest.approx(s["total_calc"], rel=1e-4), (
            f"objective={s['objective']} vs total_calc={s['total_calc']}"
        )

    def test_hand_derived_penalty_matches(self, csv_dir: Path) -> None:
        """Penalty = Σ |demand| * penalty_up / period_share (annualized).

        With uniform weights and 1-h steps, timestep_weight == 1 everywhere
        and ``step_duration`` is 1, so the hand-calc is just
        Σ demand * penalty / period_share.
        """
        s = _read_summary_solve(csv_dir)
        total_mwh = sum(abs(x) for x in WEST_INFLOW_48) * STEP_DURATION_H
        expected_M = total_mwh * PENALTY_UP_WEST / PERIOD_SHARE_2DAY / 1e6
        assert s["penalty"] == pytest.approx(expected_M, rel=1e-4), (
            f"penalty={s['penalty']} vs expected={expected_M}"
        )
        assert s["objective"] == pytest.approx(expected_M, rel=1e-4)


# ===========================================================================
# Target: ``base_weighted`` — non-uniform timestep_weight.
#
# EXPECTED TO FAIL on current code (missing timestep_weight in Python
# aggregation).  PASSES after calc_slacks and calc_costs are fixed.
# ===========================================================================

class TestTimestepWeightSlackPenalty:
    @pytest.fixture(scope="class")
    def csv_dir(
        self, test_db_url: str, test_solver_config_dir: Path, tmp_path_factory: pytest.TempPathFactory
    ) -> Path:
        workdir = tmp_path_factory.mktemp("rpw_base_weighted")
        return _run_scenario("base_weighted", test_db_url, test_solver_config_dir, workdir)

    def test_solver_matches_python(self, csv_dir: Path) -> None:
        """The decisive test.  LP objective (from HiGHS) must equal the
        full-horizon calculated total.  Delta on current code is the
        missing ``timestep_weight`` factor on the slack penalty.
        """
        s = _read_summary_solve(csv_dir)
        assert s["objective"] == pytest.approx(s["total_calc"], rel=1e-4), (
            f"Objective {s['objective']} != Python total {s['total_calc']} "
            f"(delta = {s['objective'] - s['total_calc']:+.4f} M CUR)"
        )

    def test_weighted_hand_calc(self, csv_dir: Path) -> None:
        """Penalty = Σ |demand[t]| * penalty_up * step_duration *
        timestep_weight[t] / period_share.
        """
        s = _read_summary_solve(csv_dir)
        weighted_mwh = sum(
            abs(x) * w * STEP_DURATION_H
            for x, w in zip(WEST_INFLOW_48, WEIGHTED_2DAY)
        )
        expected_M = weighted_mwh * PENALTY_UP_WEST / PERIOD_SHARE_2DAY / 1e6
        assert s["penalty"] == pytest.approx(expected_M, rel=1e-4), (
            f"penalty={s['penalty']} vs expected (weighted)={expected_M}"
        )


# ===========================================================================
# Target: ``capacity_margin`` — vq_capacity_margin slack.
#
# EXPECTED TO FAIL on current code (missing `× penalty_capacity_margin ×
# 1000` on the capacity margin penalty).  PASSES after calc_slacks is fixed.
# ===========================================================================

class TestCapacityMarginPenalty:
    @pytest.fixture(scope="class")
    def csv_dir(
        self, test_db_url: str, test_solver_config_dir: Path, tmp_path_factory: pytest.TempPathFactory
    ) -> Path:
        workdir = tmp_path_factory.mktemp("cm_cap_margin")
        return _run_scenario("capacity_margin", test_db_url, test_solver_config_dir, workdir)

    def test_solver_matches_python(self, csv_dir: Path) -> None:
        s = _read_summary_solve(csv_dir)
        # Huge delta expected here on current code: capacity_margin_penalty
        # is (1577.6 × 1 × 1_000_000 × 1000) / 1e6 ≈ 1.58e9 M CUR, but
        # Python only reports (1577.6 × 1 × 1) / 1e6 ≈ 0.0016 M CUR.
        assert s["objective"] == pytest.approx(s["total_calc"], rel=1e-4), (
            f"Objective {s['objective']} != Python total {s['total_calc']} "
            f"(delta = {s['objective'] - s['total_calc']:+.2f} M CUR)"
        )

    def test_capacity_margin_hand_calc(self, csv_dir: Path) -> None:
        """cap-margin penalty = vq * group_cap * penalty * 1000 * inflation.

        ``group_capacity_for_scaling`` = 1.0 (default when no cap present).
        ``inflation_factor_operations_yearly`` = 1.0 (single 2020 period,
        inflation = 0).

        In this scenario the capacity_margin group has three nodes
        (west, east, north).  Instead of enumerating their individual
        demands, we read the total upward-slack MWh from the
        ``slack__upward__node_state__dt.csv`` output and annualize it
        exactly the way the objective does.
        """
        s = _read_summary_solve(csv_dir)
        slack_cm = _read_slack_capacity_margin_d(csv_dir)
        vq = slack_cm["capacity_margin"].iloc[0]  # MW
        expected_cap_margin_penalty_M = vq * 1.0 * CAP_MARGIN_PENALTY * 1000.0 * 1.0 / 1e6

        slack_up = _read_slack_up_dt(csv_dir)
        total_mwh = slack_up.sum().sum()  # MW × 1-h steps sums to MWh
        upward_penalty_M = total_mwh * PENALTY_UP_WEST / PERIOD_SHARE_2DAY / 1e6

        expected_total = upward_penalty_M + expected_cap_margin_penalty_M
        assert s["penalty"] == pytest.approx(expected_total, rel=1e-4), (
            f"penalty={s['penalty']} vs expected cap_margin "
            f"+ upward = {expected_total} "
            f"(cap_margin_alone={expected_cap_margin_penalty_M}, "
            f"upward_alone={upward_penalty_M}, total_slack_mwh={total_mwh})"
        )


# ===========================================================================
# Target: ``coal`` — control for commodity + variable operational cost.
#
# Expected to PASS both before and after; no rp weighting and no
# capacity-margin slack are involved.
# ===========================================================================

class TestCoalControl:
    @pytest.fixture(scope="class")
    def csv_dir(
        self, test_db_url: str, test_solver_config_dir: Path, tmp_path_factory: pytest.TempPathFactory
    ) -> Path:
        workdir = tmp_path_factory.mktemp("ctrl_coal")
        return _run_scenario("coal", test_db_url, test_solver_config_dir, workdir)

    def test_solver_matches_python(self, csv_dir: Path) -> None:
        s = _read_summary_solve(csv_dir)
        assert s["objective"] == pytest.approx(s["total_calc"], rel=1e-4), (
            f"Objective {s['objective']} != Python total {s['total_calc']}"
        )


# ===========================================================================
# Target: ``coal_wind_inertia`` — inertia group present.
#
# Not forcing a violation, but still verifying that the python total
# matches the solver.  If the group has no violation, vq_inertia = 0 and
# the missing step_duration on the inertia penalty does not manifest.
# This test is a regression guard for the inertia column rather than a
# new-bug detector.
# ===========================================================================

class TestCoalWindInertiaControl:
    @pytest.fixture(scope="class")
    def csv_dir(
        self, test_db_url: str, test_solver_config_dir: Path, tmp_path_factory: pytest.TempPathFactory
    ) -> Path:
        workdir = tmp_path_factory.mktemp("ctrl_inertia")
        return _run_scenario("coal_wind_inertia", test_db_url, test_solver_config_dir, workdir)

    def test_solver_matches_python(self, csv_dir: Path) -> None:
        s = _read_summary_solve(csv_dir)
        assert s["objective"] == pytest.approx(s["total_calc"], rel=1e-4), (
            f"Objective {s['objective']} != Python total {s['total_calc']}"
        )

    def test_physical_co2_reported_without_priced_or_capped_group(
        self, csv_dir: Path,
    ) -> None:
        """``coal`` has a ``co2_content`` row (0.34 t/MWh), but
        ``coal_wind_inertia``'s alternative chain
        (init < west < coal < wind < inertia) never pulls in the
        ``co2_price`` / ``co2_limit`` alternatives that hold
        ``group.co2_price`` / ``group.co2_max_period`` — so no group
        prices or caps CO2 in this scenario.  Physical CO2 is still being
        emitted (``coal_plant`` is dispatched, drawing fuel from
        ``coal_market``), and the ``model`` ``CO2`` total must report it;
        it is not conditioned on a priced/capped group existing.

        Regression for ``read_sets._CO2_EMISSION_FLOW_ATTRS`` being the
        only source of ``process__commodity__node_co2`` — those frames
        are empty whenever no group prices/caps CO2, which silently
        zeroed the model-wide and per-process CO2 outputs even though
        the commodity's ``co2_content`` was set and fuel was consumed.
        """
        # Positive control: coal_plant must actually draw coal fuel,
        # otherwise a 0 CO2 total would be correct and the assertion below
        # would be vacuous.
        coal_flow = _read_unit_input_node_dt(csv_dir, unit="coal_plant")
        assert (coal_flow != 0).any(), (
            "coal_plant has zero coal_market flow in every timestep — "
            "fixture no longer exercises coal dispatch, test is vacuous"
        )

        total_co2 = _read_co2_model_total(csv_dir)
        assert total_co2 > 0, (
            f"model CO2 total = {total_co2} Mt, expected > 0: coal has "
            "co2_content and coal_plant is dispatched, so physical "
            "emissions exist even though no group prices or caps CO2 "
            "in this scenario"
        )


# ===========================================================================
# TODO items documented as xfail markers (user-decisions).
# ===========================================================================

class TestDivestSalvageIncludedInObjective:
    """The salvage settlement (``ed_divest_salvage`` × v_divest × unitsize)
    is in the objective as a variable term alongside the lifetime-fixed-cost
    savings term.  In ``coal_retire`` (tests.json init / west / coal /
    retire: one 1-year period p2020, social_discount_rate 0, coal_plant
    reinvest_automatic with net_salvage_value 200 CUR/kW, fixed_cost 100,
    retire_max_total 1000 MW) the retirement earns the full net salvage
    value at the start of p2020 (the existing capacity's investment is
    sunk), 200 · 1000 CUR/MW discounted by (1 + 0)^0 = 1, and gives back
    the existing plant's level salvage credit of its one year in the model:
    the plant (lifetime_technical 30, age 0) holds its salvage value at its
    end of life as the credit a_x = 200 000 · 1.05^−30 · 0.05 / (1 −
    1.05^−30) / 1.05 = 2 866.94 CUR/MW a year (discount_rate 5 %, offset 0;
    its life ends past the horizon, so the credit is levelled over the 30
    years).  The retirement's cost lines: *salvage economic* −200 000 ·
    1000 MW = −200 M CUR (received at p2020) and *salvage replaced* +2 866.94
    · 1000 MW = 2.866940 M CUR (the credit given back where the plant's end of
    life is reported: its life passes the horizon end, so the last period,
    p2020; a reinvest_automatic plant is replaced at its end of life), together
    −197.133060 M CUR, the objective's term.

    Solver objective ≈ Python total - pre-existing fixed cost constant.
    Any other residual means the salvage term is mis-accounted.
    """

    @pytest.fixture(scope="class")
    def csv_dir(
        self, test_db_url: str, test_solver_config_dir: Path, tmp_path_factory: pytest.TempPathFactory
    ) -> Path:
        workdir = tmp_path_factory.mktemp("divest_coal_retire")
        return _run_scenario("coal_retire", test_db_url, test_solver_config_dir, workdir)

    def test_salvage_bucket_numerically_nonzero(self, csv_dir: Path) -> None:
        """Positive control.  ``retirement`` bucket must be non-zero so
        the solver-vs-python assertion distinguishes the salvage algebra
        from the trivial no-divest case."""
        s = _read_summary_solve(csv_dir)
        assert abs(s["lines"]["salvage economic"]) > 1e-6, (
            "retirement bucket is zero — fixture did not exercise salvage, "
            "test below is vacuous"
        )

    def test_retirement_receives_the_net_salvage_value(self, csv_dir: Path) -> None:
        """The retirement of the 1000 MW retired at the cap: salvage economic
        −200 000 CUR/MW · 1000 MW, salvage replaced a_x · 1000 MW, no contract
        settlement (the existing plant's investment is sunk) (class docstring)."""
        a_x = 200_000.0 * 1.05 ** -30 * 0.05 / (1.0 - 1.05 ** -30) / 1.05
        assert a_x == pytest.approx(2_866.94, abs=0.01)
        lines = _read_summary_solve(csv_dir)["lines"]
        assert lines["salvage economic"] == pytest.approx(-200_000.0 * 1000.0 / 1e6, rel=1e-9)
        assert lines["salvage replaced"] == pytest.approx(a_x * 1000.0 / 1e6, rel=1e-9)
        assert lines["retirement"] == pytest.approx(0.0, abs=1e-9)

    def test_solver_matches_python_minus_preexisting(self, csv_dir: Path) -> None:
        """Solver objective excludes the pre-existing-fixed constant;
        Python's full sum (operational + penalty + invest + divest +
        fixed_invested + fixed_divested) must equal the solver
        objective.  The pre-existing bucket — which HiGHS drops in
        presolve — is excluded from the comparison.
        """
        s = _read_summary_solve(csv_dir)
        python_sum = (
            s["operational"]
            + s["penalty"]
            + sum(v for k, v in s["lines"].items() if k not in PRE_EXISTING_LINES)
            + s["fixed_invested"]
            + s["fixed_divested"]
        )
        assert s["objective_total"] == pytest.approx(s["objective"], rel=1e-9)
        residual = python_sum - s["objective"]
        assert abs(residual) < max(1.0, 1e-4 * abs(s["objective"])), (
            f"Residual {residual:+.6f} M CUR — salvage term may be "
            f"mis-accounted.  python_sum={python_sum} "
            f"objective={s['objective']} "
            f"(components: oper={s['operational']} "
            f"penalty={s['penalty']} lines={s['lines']} "
            f"fix_inv={s['fixed_invested']} "
            f"fix_div={s['fixed_divested']})"
        )


# ===========================================================================
# Target: ``coal_min_load_wind`` with a varCost added on the source
# (coal_plant, coal_market).  The mod objective for pssdt_varCost_eff_unit_source
# adds both a flow-slope term AND a section term when the process uses
# ``min_load_efficiency`` (flextool.mod ~line 2352-2367; GMPL subtracted the
# term, the engine adds it like the other O&M terms):
#
#     + sum {(p,source,sink,d,t) in pssdt_varCost_eff_unit_source}
#         ( + pdtProcess_source[p, source, 'other_operational_cost', d, t]
#             * ( v_flow * unitsize * slope * (sink_coef / source_coef)
#                 + online * section * unitsize   (if min_load_efficiency)
#               )
#             * step_duration * rp_cost_weight * inflation / period_share
#             * branch_weight
#         )
#
# The Python aggregation in calc_costs.py line 113-115 intersects
# ``r.flow_dt`` with ``par.process_source_sink_varCost``.  The source-side
# entry of ``r.flow_dt`` already contains ``slope*v_flow*unitsize +
# section*online*unitsize`` (set up in calc_capacity_flows.py line 49-59),
# so multiplying by varCost recovers BOTH terms.  Multiply by
# ``step_duration * rp_cost_weight`` to match the objective.
#
# This test is the regression guard for that algebra: we add a non-zero
# ``other_operational_cost`` on (coal_plant, coal_market) inside the
# existing ``coal_min_load`` alternative of the test fixture DB, run the
# ``coal_min_load_wind`` scenario, and verify the ``other operational``
# bucket in ``costs__dt.csv`` matches the exact hand-derived formula.
# ===========================================================================

class TestMinLoadEfficiencySectionTerm:
    """When a min_load_efficiency process has an ``other_operational_cost``
    on its source (fuel) edge, the Python ``other operational`` bucket must
    include BOTH the slope (variable, proportional to output) AND the
    section (no-load, proportional to online hours) terms to match the LP
    objective.

    The hand-derivation (per (d, t), for coal_plant):

        bucket_dt = (flow_source_dt * varCost) * step * rp_weight
                  = ( slope * v_flow * unitsize
                    + section * online * unitsize ) * varCost * step * rp_weight

    where ``slope`` and ``section`` are piecewise-linear conversion curve
    parameters (``pdtProcess_slope``, ``pdtProcess_section``), derived in
    flextool.mod lines 1548-1560 from ``efficiency``, ``min_load``, and
    ``efficiency_at_min_load``.
    """

    VAR_COST = 5.0   # CUR/MWh on the coal_plant <- coal_market input edge

    @pytest.fixture(scope="class")
    def patched_db_url(
        self, test_db_url: str, tmp_path_factory: pytest.TempPathFactory
    ) -> str:
        """Clone the session DB and add ``other_operational_cost`` on
        ``unit__inputNode (coal_plant, coal_market)`` in the existing
        ``coal_min_load`` alternative.  All downstream scenarios that
        inherit that alternative (including ``coal_min_load_wind``) pick
        up the new value without having to modify the JSON fixture.
        """
        import shutil
        from spinedb_api import import_data

        src_path = Path(test_db_url.replace("sqlite:///", ""))
        dst_dir = tmp_path_factory.mktemp("min_load_section_db")
        dst_path = dst_dir / "tests_patched.sqlite"
        shutil.copy(src_path, dst_path)
        url = f"sqlite:///{dst_path.resolve()}"

        with open_database_mapping(url) as db:
            count, errors = import_data(
                db,
                parameter_values=[
                    (
                        "unit__inputNode",
                        ("coal_plant", "coal_market"),
                        "other_operational_cost",
                        self.VAR_COST,
                        "coal_min_load",
                    ),
                ],
            )
            assert not errors, f"Import errors: {errors}"
            db.commit_session("Add other_operational_cost on coal_plant source")
        return url

    @pytest.fixture(scope="class")
    def csv_dir(
        self,
        patched_db_url: str,
        test_solver_config_dir: Path,
        tmp_path_factory: pytest.TempPathFactory,
    ) -> Path:
        workdir = tmp_path_factory.mktemp("min_load_section_run")
        return _run_scenario(
            "coal_min_load_wind", patched_db_url, test_solver_config_dir, workdir,
        )

    def test_other_operational_matches_hand_derived(self, csv_dir: Path) -> None:
        """Hand-derive the expected ``other operational`` bucket from the
        output flow and online CSVs, and compare with the Python pipeline's
        published value in ``costs__dt.csv``.
        """
        # Actual Python-published value of the "other operational" bucket.
        costs_dt = pd.read_csv(csv_dir / "costs__dt.csv", index_col=[0, 1, 2])
        actual = costs_dt["other operational"]

        # Inputs needed for the hand calc:
        #   - v_flow (MW output at sink, via unit__outputNode__dt.csv)
        #   - v_online (unit_online__dt.csv)
        #   - slope, section (pdtProcess_slope, pdtProcess_section)
        #   - unitsize, step_duration, rp_cost_weight
        # All live under the solver/work dir -- work folder is csv_dir's
        # parent-parent (``output_csv/<scenario>`` inside workdir).
        workdir = csv_dir.parent.parent
        solve_data = workdir / "solve_data"

        # v_flow output at west (1-unit-scaled -- we multiply by unitsize below).
        # unit__outputNode__dt.csv has a 2-row header: [unit, node].
        flow_out = pd.read_csv(
            csv_dir / "unit__outputNode__dt.csv",
            header=[0, 1],
            index_col=[0, 1, 2],
        )
        flow_out.index.names = ["solve", "period", "time"]
        # Series indexed by (solve, period, time) giving MW output of coal_plant.
        flow_coal = flow_out[("coal_plant", "west")].astype(float)

        # v_online for coal_plant (0..1 linear variable in coal_min_load_wind).
        online = pd.read_csv(
            csv_dir / "unit_online__dt.csv", index_col=[0, 1, 2],
        )
        online.index.names = ["solve", "period", "time"]
        online_coal = online["coal_plant"].astype(float)

        # pdtProcess_slope and pdtProcess_section (per (d, t)).  The native
        # cascade writes these as long-format ``process,period,time,value``
        # CSVs (matching the .mod input schema; the legacy post-solve
        # ``.mod`` print of the wide ``solve__pdtProcess_*`` dump is not
        # produced by the cascade since the values are time-invariant for a
        # single-solve dispatch).  Filter to ``coal_plant`` and broadcast
        # to the (solve, period, time) index by reusing the unique solve
        # label from the output flow.
        solve_label = flow_out.index.get_level_values(0).unique()[0]
        slope = _read_pdt_process_param_for(
            solve_data / "pdtProcess_slope.csv",
            process="coal_plant",
            solve=solve_label,
        )
        section = _read_pdt_process_param_for(
            solve_data / "pdtProcess_section.csv",
            process="coal_plant",
            solve=solve_label,
        )

        # Entity unitsize (virtual_unitsize).  Read from the cascade's
        # ``solve_data/p_entity_unitsize.csv`` (long-format ``entity,value``).
        unitsize_coal = _read_entity_unitsize(workdir, entity="coal_plant")

        # Per-step scaling factor used by compute_costs.  Cascade-native:
        # ``steps_in_use.csv`` carries (period, step, step_duration);
        # ``timestep_weight.csv`` is sparse with implicit 1.0 default.
        step_duration = _read_pdt_step_duration(solve_data, solve=solve_label)
        periods = step_duration.index.get_level_values("period").tolist()
        times = step_duration.index.get_level_values("time").tolist()
        timestep_weight = _read_pdt_timestep_weight(
            solve_data, solve=solve_label, periods=periods, times=times,
        )

        # Align everything on the actual cost index.
        idx = actual.index

        # Source-side fuel flow at each timestep:
        #   slope * v_flow_output + section * online * unitsize
        # v_flow_output at west is already in physical MW (= v_flow*unitsize),
        # so dividing by unitsize recovers per-unit v_flow for the mod's
        # ``v_flow * unitsize * slope`` term.  Since sink_coef = source_coef
        # = 1 here, the mod's ``sink_coef/source_coef`` multiplier is 1.
        flow_source = (
            slope.reindex(idx).mul(flow_coal.reindex(idx), fill_value=0.0)
            + section.reindex(idx).mul(online_coal.reindex(idx), fill_value=0.0)
              * unitsize_coal
        )

        # Hand-derived bucket:
        expected = (
            flow_source
            * self.VAR_COST
            * step_duration.reindex(idx)
            * timestep_weight.reindex(idx)
        )

        # The bucket should be non-trivially non-zero somewhere (sanity).
        assert expected.abs().sum() > 0.0, (
            "Hand-derived expected bucket is identically zero -- "
            "the scenario is not exercising the min_load_efficiency path."
        )

        # Assert elementwise match.  rtol 1e-4 = same precision as goldens.
        pd.testing.assert_series_equal(
            actual.rename("expected"),
            expected.rename("expected"),
            check_names=False,
            rtol=1e-4,
            atol=1e-6,
        )

    def test_solver_matches_python(self, csv_dir: Path) -> None:
        """The LP objective counts the input-side O&M as a cost, like the outputs do."""
        s = _read_summary_solve(csv_dir)
        assert s["objective"] == pytest.approx(s["total_calc"], rel=1e-4), (
            f"Objective {s['objective']} != Python total {s['total_calc']}"
        )

    def test_section_term_actually_contributes(self, csv_dir: Path) -> None:
        """Positive control: without the section term, the hand-derived
        bucket would be ``slope*v_flow * varCost * step * rpw`` only.
        Verify that the section contribution (section*online*unitsize *
        varCost * step * rpw) is numerically non-negligible -- so the
        main assertion above actually exercises the section path and is
        not vacuously satisfied by section = 0.
        """
        workdir = csv_dir.parent.parent
        solve_data = workdir / "solve_data"

        online = pd.read_csv(
            csv_dir / "unit_online__dt.csv", index_col=[0, 1, 2],
        )["coal_plant"].astype(float)
        online.index.names = ["solve", "period", "time"]
        solve_label = online.index.get_level_values(0).unique()[0]
        section = _read_pdt_process_param_for(
            solve_data / "pdtProcess_section.csv",
            process="coal_plant",
            solve=solve_label,
        )
        step_duration = _read_pdt_step_duration(solve_data, solve=solve_label)
        periods = step_duration.index.get_level_values("period").tolist()
        times = step_duration.index.get_level_values("time").tolist()
        timestep_weight = _read_pdt_timestep_weight(
            solve_data, solve=solve_label, periods=periods, times=times,
        )

        unitsize_coal = _read_entity_unitsize(workdir, entity="coal_plant")

        idx = online.index
        section_contrib = (
            section.reindex(idx)
            * online.reindex(idx)
            * unitsize_coal
            * self.VAR_COST
            * step_duration.reindex(idx)
            * timestep_weight.reindex(idx)
        )
        # Sanity: section term must be a meaningful share of the bucket --
        # otherwise the main assertion doesn't actually exercise the code
        # path.  Empirically ~9200 CUR for coal_min_load_wind + VAR_COST=5.
        assert section_contrib.abs().sum() > 100.0, (
            f"Section contribution is negligible ({section_contrib.abs().sum()}); "
            "scenario does not reliably exercise the section path."
        )

    def test_coal_plant_present_in_outputs(self, csv_dir: Path) -> None:
        """Regression guard for bug A3 — the cascade's
        ``unit__outputNode__dt.csv`` must carry the ``coal_plant``
        column for the ``coal_min_load_wind`` fixture even after the
        ``other_operational_cost`` patch is applied on
        ``(coal_plant, coal_market)``.  Earlier triage suspected a
        cascade-side regression where the patched-DB run dropped the
        ``coal_plant`` column; the real defect was on the cost
        aggregation side, but having a direct sanity check on the LP
        output catches any future regression that elides coal-plant
        flows from the output writer.
        """
        flow_out = pd.read_csv(
            csv_dir / "unit__outputNode__dt.csv",
            header=[0, 1],
            index_col=[0, 1, 2],
        )
        units = flow_out.columns.get_level_values(0)
        assert "coal_plant" in set(units), (
            "unit__outputNode__dt.csv is missing the 'coal_plant' "
            "column; cascade-side regression in v_flow per-unit emission."
            f"  Columns present: {sorted(set(units))}"
        )
        # And the column must carry non-trivial flow somewhere — a
        # silently-zero column would also indicate a regression.
        coal_col = flow_out[("coal_plant", "west")].astype(float)
        assert coal_col.abs().sum() > 0.0, (
            "coal_plant→west output flow is identically zero; the LP "
            "is not producing through coal_plant on the patched DB."
        )


def test_pre_existing_fixed_uses_user_existing() -> None:
    """``calc_costs.cost_entity_fixed_pre_existing`` charges the fixed cost of existing capacity on the user's
    existing capacity aged over its lifetime (``par.entity_user_existing``), not on ``entity_all_existing``.

    For a single solve the two are equal (``p_entity_all_existing == p_entity_pre_existing``, mod:1933), so the
    reported cost matches the objective term at flextool.mod:2395-2398.  Over several solves
    ``p_entity_all_existing`` also holds the capacity invested in earlier solves (and subtracts their
    retirements), whose fixed cost is already in the fixed-cost lump of the investment (the retirement's saving
    in its own lump), so charging it again double counts (owner decision "Chained costs", 2026-11-04).  The
    numeric guards are ``tests/engine/test_chain_costs.py`` (chain, nested and retirement runs equal to the
    single solve).
    """
    import inspect
    import flextool.process_outputs.calc_costs as cc
    src = inspect.getsource(cc.compute_costs)
    assert "par.entity_user_existing * par.entity_fixed_cost" in src
    assert "entity_all_existing * par.entity_fixed_cost" not in src


def test_storage_state_reference_price_credit() -> None:
    """Sentinel: the reference-price credit IS now implemented in Python
    in ``model._obj_storage_reference_price`` (storage-state
    reference-price objective term).  The wiring is exercised by
    ``tests/engine/constraints/test_storage_handoff_wiring.py``
    (Sc B: ``test_storage_handoff_wiring_sc_b_fix_price``) which proves
    the term fires with the correct sign and unitsize scaling.

    Kept as a documentation pointer.  Delete if the wiring test
    is renamed or split.
    """
    pass


def test_stochastic_branch_weight(
    stochastic_db_url: str,
    test_solver_config_dir: Path,
    workdir: Path,
) -> None:
    """The LP objective applies ``pdt_branch_weight`` to every per-(d, t)
    operational + slack cost term; the Python ``Total cost (calculated)``
    adds up realized rows only.

    For ``2_day_stochastic_dispatch`` (a genuine 4-forecast fan at
    ``period1``, each forecast ``pd_branch_weight = 0.25``, plus the
    weight-0 period label) the LP objective is the probability-weighted
    expectation 67.3517305373 (grounded below).  The fan is forecasts-only
    (no ``realized: yes`` branch, so no realization solve): it realizes no
    step, so the calculated total is 0 — the forecast-branch costs are not
    results (normal outputs hold realized rows only; with ``output_horizon``
    they are in the raw dump).  Before, the forecast-branch rows were summed
    with their weights and the total equalled the LP objective.

    Tripwire on the LP side: if the LP stops applying the weight, the
    objective jumps up (the label's free slack re-enters it).
    """
    csv_dir = _run_scenario(
        "2_day_stochastic_dispatch",
        stochastic_db_url,
        test_solver_config_dir,
        workdir,
    )
    summary = _read_summary_solve(csv_dir)

    # Pull pd_branch_weight from solve_data — the writer's own output, so the
    # file is guaranteed to exist for any solve.  Assert the fixture is
    # genuinely stochastic (a real multi-forecast fan with a weight-0
    # period label), otherwise the identity below is vacuous (deterministic runs
    # weight by 1.0 and trivially reconcile).
    weights: dict[str, float] = {}
    with open(workdir / "solve_data" / "pd_branch_weight.csv", encoding="utf-8") as f:
        next(f)  # header
        for row in csv.reader(f):
            if len(row) >= 2 and row[0]:
                weights[row[0]] = float(row[1])

    forecast_weights = {b: w for b, w in weights.items() if w > 0.0}
    phantom_weights = {b: w for b, w in weights.items() if w == 0.0}
    assert len(forecast_weights) >= 2, (
        f"Fixture must produce ≥ 2 weighted forecast branches to exercise "
        f"stochastic weighting; got {weights}"
    )
    assert phantom_weights, (
        f"Fan-at-first fixture must carry a weight-0 phantom self-row "
        f"(forecasts-only R2); got {weights}"
    )
    assert all(w < 1.0 for w in forecast_weights.values()), (
        f"Forecast weights should normalise to < 1 per branch; got "
        f"{forecast_weights}"
    )

    # The fan is forecasts-only (no realized: yes branch), so the run is the
    # stochastic solve alone.
    objectives = _solve_objectives(csv_dir)
    assert set(objectives) == {"2day_dispatch"}, objectives
    # The stochastic solve's objective, the forecast expectation: the parent LP (before the period label lost its
    # dispatch, objective 66.9291187913) with the label's rows and columns removed and each forecast's first-step
    # storage balance in the label's solve-start form (a forecast of a fan in the solve's first period starts the
    # solve), solved on its own from the edited MPS: 67.3517305373.  Dropping the fixture's former weight-0
    # realized: yes branch leaves this LP byte-identical (lp_snapshot), so the value stands.
    assert objectives["2day_dispatch"] == pytest.approx(67.3517305373, rel=1e-6)
    assert summary["total_calc"] == 0.0, summary
