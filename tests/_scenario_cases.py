"""The end-to-end scenario tests of ``tests/scenarios.yaml``, shared by the ``tests/test_scenarios_<group>.py`` modules.

Each scenarios.yaml entry names its ``group``; the module of that group runs it (:data:`GROUPS`), so no single
module holds every solve (the CI shards and the xdist workers place whole modules).  Per scenario:

``test_scenario``:
  1. Uses the session-scoped SQLite DB of its ``db_fixture`` (imported from tests/fixtures/*.json)
  2. Runs the cascade for the given scenario in an isolated tmp workdir
  3. Calls write_outputs(write_methods=['csv'])
  4. Compares selected CSVs against golden files in tests/expected/<scenario>/

``test_obj_decomposition``: the per-category objective breakdown (``costs_discounted.csv``) sums to the
full-horizon total of ``summary_solve.csv``.  It reads the outputs ``test_scenario`` wrote for the scenario in the
same module (one solve per scenario and module; ``--dist loadfile`` keeps the module on one worker) and solves only
when that run is missing (the test selected alone).

Scenario definitions live in tests/scenarios.yaml — edit that file to add or modify scenarios. See tests/README.md
for the full workflow.
"""
from __future__ import annotations

import math
import os
import re
import shutil
import sys
import time
import warnings
from pathlib import Path

import pandas as pd
import pytest
import yaml

TEST_DIR = Path(__file__).parent
EXPECTED_DIR = TEST_DIR / "expected"
REPO_ROOT = TEST_DIR.parent
OUTPUT_CONFIG = str(REPO_ROOT / "flextool" / "schemas" / "default_plots.yaml")

if str(TEST_DIR) not in sys.path:
    sys.path.insert(0, str(TEST_DIR))

from db_utils import round_for_comparison  # noqa: E402  # imports after sys.path manipulation above

from flextool.engine import run_chain_from_db  # noqa: E402  # imports after sys.path manipulation above
from flextool.process_outputs.write_outputs import write_outputs  # noqa: E402  # imports after sys.path manipulation above


#: The scenario groups of tests/scenarios.yaml, one test module each (``tests/test_scenarios_<group>.py``).
GROUPS = ("basic", "multi_period", "combined")


def _load_scenarios(group: str) -> list:
    """Load the scenarios of *group* from YAML, applying ``smoke`` marker where requested.

    Every entry names its ``group`` (one of :data:`GROUPS`); a missing or unknown group fails the collection, so
    no scenario drops out of every module.

    Each entry may set ``smoke: true`` to be included in the per-commit
    smoke gate (``pytest -m smoke``). Returns a list of ``pytest.param``
    objects so markers can be attached per-parametrize-case.

    Optional ``expected_objective`` and ``expected_objective_tolerance``
    fields enable hand-derived objective-value assertions: a regression
    that produces a consistently-wrong objective (but still writes
    self-consistent CSVs that the golden-comparison would lock in) is
    caught here.

    Optional ``expected_solver_objective`` pins the solver objective: the sum
    of the per-solve ``<solve>,<Objective>`` rows of ``summary_solve.csv``
    (same tolerance key).  It is the check for a run whose calculated total
    is zero by construction (a forecasts-only fan realizes nothing).

    Optional ``time_budget_seconds`` field enables a per-scenario timing
    assertion: the test body (write_input → run_model → write_outputs)
    must finish within the given budget. Catches large performance
    regressions in the writer/runner/post-process layers.
    """
    with open(TEST_DIR / "scenarios.yaml", encoding="utf-8") as f:
        entries = yaml.safe_load(f)
    unknown = [e["scenario"] for e in entries if e.get("group") not in GROUPS]
    if unknown:
        raise ValueError(f"tests/scenarios.yaml: give these scenarios a group of {GROUPS}: {unknown}")
    params = []
    for e in entries:
        if e["group"] != group:
            continue
        marks = []
        if e.get("smoke"):
            marks.append(pytest.mark.smoke)
        if e.get("skip_reason"):
            # Scenario deliberately excluded from the golden comparison (e.g. a
            # non-unique LP optimum that isn't bit-portable across platforms).
            marks.append(pytest.mark.skip(reason=e["skip_reason"]))
        params.append(
            pytest.param(
                e["scenario"],
                e["csvs"],
                e.get("expected_objective"),
                e.get("expected_objective_tolerance", 1e-3),
                e.get("expected_solver_objective"),
                e.get("time_budget_seconds"),
                e.get("db_fixture", "main"),
                marks=marks,
                id=e["scenario"],
            )
        )
    return params


def _parse_summary_solver_objective(summary_path: Path) -> float:
    """Sum the per-solve solver objectives of ``summary_solve.csv``.

    The rows between the ``"Solve","Objective",...`` header and the first
    ``"Total cost (calculated)`` row are ``<solve>,<objective>``, one per
    solve (and roll).
    """
    total, in_block, rows = 0.0, False, 0
    for raw in summary_path.read_text(encoding="utf-8").splitlines():
        if raw.startswith('"Solve","Objective"'):
            in_block = True
            continue
        if not in_block:
            continue
        if raw.startswith('"Total cost (calculated)') or not raw.strip():
            break
        total += float(raw.split(",")[1])
        rows += 1
    if rows == 0:
        raise ValueError(f"No per-solve objective rows found in {summary_path}")
    return total


def _periods_not_realized(out_dir: Path, raw_dir: Path) -> set[str]:
    """The periods of ``summary_solve.csv``'s ``Period`` row (every period a solve of the run optimises) that no
    solve realizes (``output_raw`` ``d_realized_period`` / ``d_realize_invest``): a look-ahead period whose operation
    the solver objective counts but no cost table reports."""
    import csv
    import polars as pl
    with (out_dir / "summary_solve.csv").open() as f:
        periods = next((set(row[1:]) for row in csv.reader(f) if row and row[0] == "Period"), set())
    realized: set[str] = set()
    for name in ("d_realized_period", "d_realize_invest"):
        for path in raw_dir.glob(f"{name}__*.parquet"):
            realized |= set(pl.read_parquet(path)["period"].to_list())
    return periods - realized


def _solver_objectives_and_counted_total(summary_path: Path) -> tuple[list[float], float]:
    """``(the solver objective of each solve, "Total cost counted in the objective")`` of ``summary_solve.csv``
    (the solve rows follow its ``"Solve","Objective"`` header up to the first labelled row)."""
    import csv
    objectives: list[float] = []
    counted = None
    in_solves = False
    with summary_path.open(encoding="utf-8") as f:
        for row in csv.reader(f):
            if not row:
                continue
            if row[0] == "Solve":
                in_solves = True
                continue
            if row[0].startswith("Total cost counted in the objective"):
                counted = float(row[1])
            if in_solves:
                if row[0].startswith("Total cost"):
                    in_solves = False
                else:
                    objectives.append(float(row[1]))
    if counted is None:
        raise ValueError(f"No 'Total cost counted in the objective' row in {summary_path}")
    return objectives, counted


def _parse_summary_solve_objective(summary_path: Path) -> float:
    """Extract the full-horizon total cost from ``summary_solve.csv``.

    The file's format (see tests/expected/base/summary_solve.csv) is a
    free-form CSV with this row near the top:

        "Total cost (calculated) full horizon (M CUR)",4780.16775,...

    This row is the most stable single-number summary across single-
    and multi-solve scenarios — for rolling/multi-solve runs the
    ``Solve,Objective`` rows are per-roll while this row aggregates the
    full horizon.
    """
    label = "Total cost (calculated) full horizon"
    for raw in summary_path.read_text(encoding="utf-8").splitlines():
        if label in raw:
            # Format: "<label> (M CUR)",<value>,...
            parts = raw.split(",")
            for part in parts[1:]:
                cleaned = part.strip().strip('"')
                if not cleaned:
                    continue
                try:
                    return float(cleaned)
                except ValueError:
                    continue
            raise ValueError(
                f"Could not parse objective value from row: {raw!r}"
            )
    raise ValueError(
        f"No '{label}' row found in {summary_path}"
    )


def _parse_costs_discounted(path: Path) -> float:
    """Sum all numeric values in ``costs_discounted.csv`` (M CUR).

    The first column is the category label; every remaining column is a period (or the single ``0`` column the
    writer emits for the horizon total).  ``out_costs`` divides every entry by 1e6 before writing, so the total is
    in M CUR like the ``summary_solve.csv`` row ``_parse_summary_solve_objective`` reads: no unit conversion.
    """
    df = pd.read_csv(path)
    if df.columns[0] != "category":
        # Defensive: if the writer's header ever changes, error loudly.
        raise ValueError(
            f"Unexpected header in {path}: expected first column 'category', "
            f"got {df.columns[0]!r}"
        )
    total = 0.0
    for col in df.columns[1:]:
        series = pd.to_numeric(df[col], errors="coerce")
        total += float(series.fillna(0.0).sum())
    return total


# CSVs with non-standard formatting that pd.read_csv cannot parse.
# These are compared as plain text instead.
_FREEFORM_CSVS = {"summary_solve.csv"}


def _is_freeform_csv(csv_name: str) -> bool:
    return csv_name in _FREEFORM_CSVS


def _header_row_count(path: Path) -> int:
    """Detect 1-, 2- or 3-row CSV header.

    FlexTool emits CSVs with 1-row headers (most outputs), 2-row headers
    (per-entity outputs like ``unit__outputNode__dt.csv``: outer = process,
    inner = source/sink node), or 3-row headers (group_flows__dt.csv:
    group / parameter / item).  Continuation header rows begin with empty
    fields aligned with the leading index columns (``,,,...``) or with
    pandas' ``Unnamed: N_level_N`` placeholders when round-tripped through
    ``pd.read_csv`` + ``to_csv``.  A genuine data row never begins with
    either signal.
    """
    with open(path, encoding="utf-8") as f:
        first = f.readline()
        second = f.readline()
        third = f.readline()
    if not second or second.count(",") != first.count(","):
        return 1
    looks_header_two = second.startswith(",") or second.startswith("Unnamed:")
    if not looks_header_two:
        return 1
    if third and third.count(",") == first.count(","):
        if third.startswith(",") or third.startswith("Unnamed:"):
            return 3
    return 2


def _has_two_row_header(path: Path) -> bool:
    """Backwards-compatible helper — True for both 2- and 3-row headers.

    Older callers only distinguished single vs multi-row headers; keep
    that surface area while the new :func:`_header_row_count` drives the
    actual header parsing in :func:`_read_csv`.
    """
    return _header_row_count(path) >= 2


_DEDUP_SUFFIX = re.compile(r"\.\d+$")


def _read_csv(path: Path) -> pd.DataFrame:
    """Read a golden/actual CSV, auto-detecting multi-row headers.

    For multi-row-header CSVs we strip pandas-style ``.N`` dedup suffixes
    from every header level.  Some pre-existing goldens were last
    regenerated under a code path that dedup'd duplicate outer labels
    (``west`` → ``west``, ``west.1``…) before round-tripping through
    ``to_csv``; the current writer leaves outer duplicates intact and
    pandas instead dedups the inner level on read.  Stripping both sides
    keeps the actual/golden comparison meaningful without touching the
    goldens.
    """
    nh = _header_row_count(path)
    if nh >= 2:
        df = pd.read_csv(path, header=list(range(nh)))
        df.columns = pd.MultiIndex.from_tuples(
            [tuple(_DEDUP_SUFFIX.sub("", lvl) for lvl in t) for t in df.columns]
        )
        return df
    return pd.read_csv(path)


def _strip_timestamps(text: str) -> str:
    """Remove run-specific timestamps so freeform CSVs can be compared across runs."""
    return re.sub(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d+\+\d{2}:\d{2}", "<TIMESTAMP>", text)


def _solve_and_write(scenario: str, db_fixture: str, scenario_db_url: str, test_solver_config_dir: Path,
                     workdir: Path, solved: dict[tuple[str, str], Path]) -> None:
    """Run ``scenario`` and write its CSV outputs to ``workdir/output_csv/<scenario>/``; record the folder in
    *solved*."""
    # Run the model via the engine cascade (the legacy GMPL
    # ``FlexToolRunner.run_model`` path was removed in Δ.22 — see
    # ``flextool/engine/solve/_solver_base.py``).  ``run_chain_from_db``
    # writes ``input/`` + ``solve_data/`` and drives the per-solve
    # cascade end-to-end; the post-process CSVs are then written by
    # ``write_outputs`` below (which needs the last sub-solve's
    # ``flex_data`` + ``solution`` after Δ.31).
    steps = run_chain_from_db(
        input_db_url=scenario_db_url,
        scenario_name=scenario,
        work_folder=workdir,
        solver_config_dir=test_solver_config_dir,
        warm=True,
        # Phase C.5 — the ``solve_steps`` block below consumes every
        # sub-solve's ``flex_data`` + ``solution`` to union par/s over
        # the full dt axis.  Opt out of the slim-step cascade.
        keep_solutions=True,
    )
    assert steps, f"run_chain_from_db returned no steps for scenario '{scenario}'"
    last_step = next(reversed(steps.values()))
    assert last_step.solution is not None and last_step.solution.optimal, (
        f"Last sub-solve for scenario '{scenario}' did not produce an "
        f"optimal solution"
    )

    # Write CSV outputs.  Post-Δ.31 the in-memory readers need each
    # sub-solve's flex_data; ``solve_steps`` bundles every roll's
    # ``(solve_name, flex_data)`` so ``par`` / ``s`` are unioned over
    # the FULL dt axis — matching the union ``v`` carries from the
    # per-sub-solve parquets read by ``write_outputs_for_solve``.
    # ``solution`` is the last step's; downstream consumers
    # (entity_all_capacity, etc.) only read post-solve cumulative
    # state which is invariant across rolls of a single cascade.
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
            # ``effective_solution`` returns the live polar-high
            # Solution when its ``_vars`` is still populated, else a
            # :class:`SnapshotSolution` over the per-sub-solve captured
            # decision-variable frames.  Polar-high releases earlier
            # sub-solves' ``_vars`` internally between sub-solves
            # (memory optimisation on ``polar-high-opt``), so the
            # snapshot is needed for ``_entity_all_capacity`` to see
            # each roll's own ``v_invest`` / ``v_divest``.
            (s.solve_name, s.flex_data, s.effective_solution)
            for s in steps.values()
        ],
        # SCEN-1 #11 — the writer→emitter refactor keeps
        # ``input/nodeGroup*`` + ``solve_data/nodeGroupDispatch__*``
        # in the per-sub-solve Provider rather than on disk.  The
        # last step's Provider carries them; pass it through so
        # ``_backfill_group_indicator_sets`` can populate the sets
        # that ``out_group.nodeGroup_flows`` needs for
        # ``group_flows__dt.csv`` / ``flowGroup__*.csv``.
        flex_data_provider=last_step.flex_data_provider,
    )
    solved[(scenario, db_fixture)] = workdir


def scenario_tests(group: str) -> tuple:
    """``(_forget_solved, test_scenario, test_obj_decomposition)`` over the scenarios of *group*; the test module of
    the group binds them under these names.  ``_forget_solved`` (module scope, autouse) empties the module's record
    of the runs ``test_scenario`` wrote (scenario, db_fixture) -> work folder, which ``test_obj_decomposition``
    reads."""
    scenarios = _load_scenarios(group)
    solved: dict[tuple[str, str], Path] = {}

    @pytest.fixture(scope="module", autouse=True)
    def _forget_solved():
        yield
        solved.clear()

    @pytest.mark.parametrize(
        "scenario,csvs,expected_objective,expected_objective_tolerance,expected_solver_objective,time_budget_seconds,"
        "db_fixture",
        scenarios,
    )
    def test_scenario(
        scenario: str,
        csvs: list[str],
        expected_objective: float | None,
        expected_objective_tolerance: float,
        expected_solver_objective: float | None,
        time_budget_seconds: float | None,
        db_fixture: str,
        scenario_db_url: str,
        test_solver_config_dir: Path,
        workdir: Path,
        request: pytest.FixtureRequest,
    ) -> None:
        regenerate = request.config.getoption("--regenerate")

        t_start = time.perf_counter()
        _solve_and_write(scenario, db_fixture, scenario_db_url, test_solver_config_dir, workdir, solved)
        elapsed_seconds = time.perf_counter() - t_start

        # Compare (or regenerate) each expected CSV
        if regenerate == scenario:
            for csv_name in csvs:
                actual_path = workdir / "output_csv" / scenario / csv_name
                assert actual_path.exists(), (
                    f"Expected output not found: {actual_path}\n"
                    f"Check that '{csv_name}' is a valid filename from flextool/schemas/default_plots.yaml"
                )
                expected_path = EXPECTED_DIR / scenario / csv_name
                expected_path.parent.mkdir(parents=True, exist_ok=True)
                if _is_freeform_csv(csv_name):
                    shutil.copy2(actual_path, expected_path)
                else:
                    round_for_comparison(_read_csv(actual_path)).to_csv(expected_path, index=False)
            pytest.skip(f"Regenerated {len(csvs)} file(s) for scenario '{scenario}'")
        else:
            for csv_name in csvs:
                actual_path = workdir / "output_csv" / scenario / csv_name
                expected_path = EXPECTED_DIR / scenario / csv_name

                assert actual_path.exists(), (
                    f"Expected output not found: {actual_path}\n"
                    f"Check that '{csv_name}' is a valid filename from flextool/schemas/default_plots.yaml"
                )
                assert expected_path.exists(), (
                    f"No golden file at {expected_path.relative_to(REPO_ROOT)}\n"
                    f"Generate it with: pytest test/ --regenerate {scenario}"
                )

                if _is_freeform_csv(csv_name):
                    actual_text = _strip_timestamps(actual_path.read_text())
                    expected_text = _strip_timestamps(expected_path.read_text())
                    assert actual_text == expected_text, (
                        f"{scenario}/{csv_name} content differs from expected"
                    )
                else:
                    actual = round_for_comparison(_read_csv(actual_path))
                    expected = round_for_comparison(_read_csv(expected_path))
                    # rtol=1e-4 + atol=1e-4: rtol handles large values
                    # (millions of EUR ± 100), atol absorbs the ±5e-5
                    # rounding step introduced by round_for_comparison(4)
                    # for small values close to 1 where a tight rtol-only
                    # bound is mathematically tighter than the round step
                    # (see TODO in tests/db_utils.py::round_for_comparison
                    # for the longer-term tighten-and-regen plan).
                    pd.testing.assert_frame_equal(
                        actual,
                        expected,
                        check_exact=False,
                        rtol=1e-4,
                        atol=1e-4,
                        obj=f"{scenario}/{csv_name}",
                    )

            # Optional hand-derived objective check. Catches a class of bugs
            # where outputs are self-consistent (golden CSV diff passes) but
            # the underlying objective is wrong.
            if expected_objective is not None:
                summary_path = workdir / "output_csv" / scenario / "summary_solve.csv"
                assert summary_path.exists(), (
                    f"summary_solve.csv missing for scenario '{scenario}' "
                    f"— required for expected_objective check"
                )
                actual_objective = _parse_summary_solve_objective(summary_path)
                denom = max(abs(expected_objective), 1e-9)
                rel_err = abs(actual_objective - expected_objective) / denom
                assert rel_err <= expected_objective_tolerance, (
                    f"objective drift: scenario={scenario} "
                    f"expected={expected_objective} got={actual_objective} "
                    f"rel_err={rel_err:.3e} tolerance={expected_objective_tolerance:.3e}"
                )
            if expected_solver_objective is not None:
                summary_path = workdir / "output_csv" / scenario / "summary_solve.csv"
                actual_solver = _parse_summary_solver_objective(summary_path)
                rel_err = abs(actual_solver - expected_solver_objective) / max(abs(expected_solver_objective), 1e-9)
                assert rel_err <= expected_objective_tolerance, (
                    f"solver objective drift: scenario={scenario} "
                    f"expected={expected_solver_objective} got={actual_solver} "
                    f"rel_err={rel_err:.3e} tolerance={expected_objective_tolerance:.3e}"
                )

        # Optional timing budget. Budgets are ~1.5x the observed max over a small
        # sample of clean runs (see tests/README.md), so they are only meaningful
        # without CPU contention. Under xdist (``-n>0`` — the default ``addopts`` and
        # CI both run ``-n 8``) many solves execute concurrently and inflate
        # wall-clock time far past the budget, which is not a real regression. So
        # enforce the budget only when running serially; under parallel workers it
        # is downgraded to a warning (it is a perf canary, not a correctness gate).
        # Placed last so a CSV/objective regression is reported first.
        if time_budget_seconds is not None and elapsed_seconds > time_budget_seconds:
            msg = (
                f"timing regression: scenario={scenario} "
                f"observed={elapsed_seconds:.2f}s budget={time_budget_seconds:.2f}s "
                f"(set in tests/scenarios.yaml; bump if the increase is intended)"
            )
            if os.environ.get("PYTEST_XDIST_WORKER"):
                warnings.warn(f"{msg} [not failing: parallel CPU contention]", stacklevel=2)
            else:
                raise AssertionError(msg)


    # Each scenario entry re-wrapped to carry just (scenario_name, db_fixture); ``-k '<scenario>'`` still selects the
    # same case as in test_scenario because the ``id`` is preserved.
    _DECOMP_PARAMS = [
        pytest.param(p.values[0], p.values[-1], marks=p.marks, id=p.id)
        for p in scenarios
    ]


    @pytest.mark.decomposition
    @pytest.mark.parametrize("scenario,db_fixture", _DECOMP_PARAMS)
    def test_obj_decomposition(
        scenario: str,
        db_fixture: str,
        scenario_db_url: str,
        test_solver_config_dir: Path,
        workdir: Path,
    ) -> None:
        """Tier 8 obj-decomposition parity: ``sum(costs_discounted.csv)`` equals the
        "Total cost (calculated) full horizon (M CUR)" row of ``summary_solve.csv`` to ``1e-6`` relative, and for one
        deterministic solve "Total cost counted in the objective (M CUR)" is the solver objective.

        A failure pinpoints the obj writer summing something twice, dropping a term, or getting a sign wrong — the
        diagnostic gap that the golden-CSV comparison cannot localise on its own.  The outputs are the ones
        ``test_scenario`` wrote for the scenario (solved here only when that run is missing).  A scenario that does not
        emit ``costs_discounted.csv`` (pure-dispatch runs where the writer drops it) is skipped.
        """
        run = solved.get((scenario, db_fixture))
        if run is None:
            _solve_and_write(scenario, db_fixture, scenario_db_url, test_solver_config_dir, workdir, solved)
            run = workdir

        out_dir = run / "output_csv" / scenario
        costs_path = out_dir / "costs_discounted.csv"
        summary_path = out_dir / "summary_solve.csv"

        if not costs_path.exists():
            pytest.skip(
                f"costs_discounted.csv not emitted for {scenario!r} "
                f"(pure-dispatch / writer drops it)"
            )

        assert summary_path.exists(), (
            f"summary_solve.csv missing for scenario '{scenario}' "
            f"— required for decomposition check"
        )

        decomposition_total = _parse_costs_discounted(costs_path)
        obj_total = _parse_summary_solve_objective(summary_path)
        # One deterministic solve that realizes every period it optimises: the total the objective counts (the
        # calculated total without the constants of existing capacity) is the solver objective.  A look-ahead period
        # the solve does not realize is in the objective but in no cost table.
        objectives, counted = _solver_objectives_and_counted_total(summary_path)
        if len(objectives) == 1 and "stoch" not in scenario and "stoch" not in db_fixture \
                and not _periods_not_realized(out_dir, run / "output_raw"):
            assert math.isclose(counted, objectives[0], rel_tol=1e-6, abs_tol=1e-6), (
                f"{scenario}: total counted in the objective {counted!r} != solver objective {objectives[0]!r}")

        assert math.isclose(
            decomposition_total, obj_total, rel_tol=1e-6, abs_tol=1e-9
        ), (
            f"obj decomposition mismatch: scenario={scenario} "
            f"sum(costs_discounted.csv)={decomposition_total!r} "
            f"summary_solve obj={obj_total!r} "
            f"abs_err={abs(decomposition_total - obj_total)!r}"
        )

    return _forget_solved, test_scenario, test_obj_decomposition
