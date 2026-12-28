"""End-to-end test for the external override provider path.

The ``override/*`` Provider namespace + the ``read_handoff_frame`` override-
aware lookup, and the orchestrator invoking
``state.override_provider`` at iteration start and fanning the returned
dict into the ``override/*`` keys.  This test demonstrates that the
override actually shadows the natural handoff value when preprocessing
builds the LP inputs — i.e., the full override mechanism delivers
external data into the per-solve cascade without code changes to any
consumer.

Strategy
========

1. Run the 4-solve invest+lifetime-renew cascade once unmodified.
   Capture solve 1 (``y2020_5week``)'s post-solve ``handoff.realized_cohort``
   — this is the natural ``prior_handoff`` solve 2+ would consume.

2. Run the cascade again with ``override_provider`` returning a SCALED
   copy of that frame (sizes ×1e3) keyed by ``K.HANDOFF_REALIZED_COHORT``.
   The override fires for every iteration after the first; on the
   first sub-solve it returns ``{}`` so behaviour matches baseline.

3. Assert that the override propagated all the way into the per-solve
   preprocessing output: solve 2's
   ``solve_data/p_entity_previously_invested_capacity`` Provider entry
   reflects the inflated values, NOT the natural handoff values.

The assertion target — ``p_entity_previously_invested_capacity`` — is
the frame emitted by ``_chain_params.emit_existing_capacity``
after reading the handoff via ``read_handoff_frame``.  This proves the
full chain: external dict → ``translate_overrides_to_provider``
→ ``override/realized_cohort`` Provider key → ``read_handoff_frame``
shadow lookup → ``_chain_params.compute_existing_capacity`` → preprocessing emit
→ Provider's ``solve_data/p_entity_previously_invested_capacity``.

Why this assertion shape (vs. comparing objectives)
---------------------------------------------------

The objective is an indirect signal: an inflated
``p_entity_previously_invested_capacity`` only shifts the optimum if
the corresponding constraint is binding, which depends on the fixture's
LP topology.  The Provider entry assertion is the direct signal that
the override mechanism delivered the data — independent of whether the
LP happens to be sensitive to that particular parameter in this
fixture.
"""
from __future__ import annotations

import polars as pl
import pytest

from flextool.engine import run_chain_from_db
from flextool.engine.preprocess import _provider_keys as K

pytestmark = pytest.mark.solver


SCENARIO_NAME = "wind_battery_invest_lifetime_renew_4solve"
SECOND_SOLVE = "y2025_5week"

# Scale factor applied to the natural ``realized_cohort`` sizes to produce the
# override frame.  Large enough that the resulting
# ``p_entity_previously_invested_capacity`` is unambiguously distinct
# from the natural value but small enough not to overflow / produce
# nonsense.
OVERRIDE_SCALE = 1_000.0


def _read_prev_inv(prov) -> dict[tuple[str, str], float]:
    """Read ``solve_data/p_entity_previously_invested_capacity`` from
    a step's Provider into a ``(entity, period) → value``
    dict for easy comparison.
    """
    assert prov is not None, (
        "the step's provider is missing — keep_solutions=True is required "
        "for the assertion path; without it earlier steps are slimmed."
    )
    # No K constant for this key; use the literal.
    _key = "solve_data/p_entity_previously_invested_capacity"
    frame = prov.get(_key)
    assert frame is not None, (
        f"Provider missing {_key!r} — preprocessing should always emit "
        f"this key for cascade solves."
    )
    # ``_ed_value_frame`` emits ``(entity, period, value)`` with ``value``
    # as Utf8 (the legacy CSV-roundtrip contract); consumers cast on
    # read.
    out: dict[tuple[str, str], float] = {}
    for r in frame.iter_rows(named=True):
        out[(str(r["entity"]), str(r["period"]))] = float(r["value"])
    return out


@pytest.fixture(scope="module")
def baseline(scenario_run) -> dict:
    """``{solve: its inputs}`` of the scenario without an override."""
    steps = {step.solve_name: step for step in scenario_run(SCENARIO_NAME).steps}
    assert list(steps) == ["y2020_5week", "y2025_5week", "y2030_5week", "y2035_5week"]
    return steps


@pytest.fixture(scope="module")
def overridden(baseline, scenario_workdir, tmp_path_factory) -> tuple:
    """``(steps, calls of the override, work folder)`` of the scenario with ``FLEXTOOL_AUDIT_SOURCES=1`` and an override that
    returns, from the second sub-solve on, the first solve's ``realized_cohort`` with its sizes times OVERRIDE_SCALE."""
    # Solve 1's natural realized_cohort carrier, as solve 2 got it — the override base.
    natural = baseline[SECOND_SOLVE].prior_handoff.realized_cohort
    assert natural is not None and natural.height > 0, (
        "fixture invariant: y2020_5week handoff.realized_cohort should be "
        "populated; the override test depends on a non-empty prior carrier."
    )
    scaled = natural.with_columns((pl.col("size") * OVERRIDE_SCALE).alias("size"))
    invocations: list[int] = []

    def _override() -> dict[str, pl.DataFrame]:
        invocations.append(len(invocations))
        # First sub-solve has no prior carrier; skip the override.
        return {} if len(invocations) == 1 else {K.HANDOFF_REALIZED_COHORT: scaled}

    work = tmp_path_factory.mktemp("override")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("FLEXTOOL_AUDIT_SOURCES", "1")
        steps = run_chain_from_db(scenario_workdir(SCENARIO_NAME) / "tests.sqlite", scenario_name=SCENARIO_NAME,
                                  work_folder=work, keep_solutions=True, override_provider=_override)
    return steps, invocations, work


def test_external_override_shadows_handoff_realized_cohort(baseline, overridden) -> None:
    # Baseline solve-2 ``p_entity_previously_invested_capacity`` — the
    # expected DENOMINATOR for the override-effect comparison.
    baseline_prev_inv = _read_prev_inv(baseline[SECOND_SOLVE].provider)
    # At least one (entity, p2025) row should be non-zero (battery /
    # wind_plant were realised in solve 1).  Without this the override
    # comparison is vacuous.
    baseline_nonzero = [
        ((e, d), v) for (e, d), v in baseline_prev_inv.items() if v > 0.0
    ]
    assert baseline_nonzero, (
        f"fixture invariant: {SECOND_SOLVE} should have at least one non-zero "
        f"p_entity_previously_invested_capacity row (battery + wind_plant "
        f"realised in solve 1); got all-zeros."
    )

    steps, invocations, _work = overridden

    # ── Assertion 1: override callable was invoked per sub-solve ───────
    assert len(invocations) == 4, (
        f"override_provider should be invoked once per sub-solve iteration; "
        f"got {len(invocations)} invocations (expected 4 for the 4-solve "
        f"fixture)."
    )

    # ── Assertion 2: chain still completes optimally ───────────────────
    for solve_name, step in steps.items():
        assert step.optimal, (
            f"{solve_name}: solve did not return optimal status — the override "
            f"inflated prior-invested capacity but should not have broken "
            f"feasibility (the LP can only build more, not less)."
        )

    # ── Assertion 3: override propagated to solve 2's preprocessing ────
    # ``p_entity_previously_invested_capacity`` is emitted by
    # ``_chain_params.emit_existing_capacity``, which reads
    # ``realized_cohort`` via ``read_handoff_frame`` — i.e. the
    # override-aware lookup.  Inflating the override by OVERRIDE_SCALE
    # should produce a proportionally inflated capacity row for the
    # entities the override touched.
    overridden_prev_inv = _read_prev_inv(steps[SECOND_SOLVE].flex_data_provider)

    for (entity, period), baseline_v in baseline_nonzero:
        override_v = overridden_prev_inv.get((entity, period), 0.0)
        # Allow modest fp slack (we're scaling, no precision loss expected).
        expected = baseline_v * OVERRIDE_SCALE
        assert abs(override_v - expected) < 1e-6 * max(abs(expected), 1.0), (
            f"({entity}, {period}): override should have scaled "
            f"p_entity_previously_invested_capacity by ×{OVERRIDE_SCALE}; "
            f"baseline={baseline_v}, expected_override={expected}, "
            f"observed_override={override_v}.  Either the override did "
            f"not reach _chain_params.compute_existing_capacity "
            f"(override plumbing gap) or the scale was lost in "
            f"transit."
        )


def test_audit_sources_dump_records_external_override(overridden, scenario_workdir) -> None:
    """When ``FLEXTOOL_AUDIT_SOURCES=1`` is set, the
    orchestrator dumps every source-tagged Provider key to
    ``<work_folder>/audit_sources.log``:

    * The log file exists in the work folder (and not in that of the run without the variable).
    * It contains at least one row tagged ``external_override``.
    * The tagged key is the override slot for
      ``K.HANDOFF_REALIZED_COHORT`` (``K.OVERRIDE_REALIZED_COHORT``).
    * The ``solve_name`` column matches one of the post-first sub-solves
      (the first iteration has no prior carrier and the override
      provider returned ``{}``).
    """
    audit_work = overridden[2]
    assert not (scenario_workdir(SCENARIO_NAME) / "audit_sources.log").exists()

    # ── Audit log assertions ───────────────────────────────────────
    audit_log = audit_work / "audit_sources.log"
    assert audit_log.exists(), (
        f"FLEXTOOL_AUDIT_SOURCES=1 was set but {audit_log} was not "
        f"created — orchestrator wire missing or work_folder mismatch."
    )

    lines = [
        ln for ln in audit_log.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert lines, f"audit log {audit_log} is empty; expected at least one row."

    rows = [ln.split("\t") for ln in lines]
    for r in rows:
        assert len(r) == 3, (
            f"audit row {r!r} does not have 3 tab-separated fields "
            f"(solve_name, key, source)."
        )

    override_rows = [
        r for r in rows
        if r[1] == K.OVERRIDE_REALIZED_COHORT and r[2] == "external_override"
    ]
    assert override_rows, (
        f"expected at least one row tagged external_override under "
        f"key {K.OVERRIDE_REALIZED_COHORT!r}; observed rows: {rows!r}."
    )

    # The override returns {} on the first call, so the first sub-solve
    # (``y2020_5week``) must NOT appear as an external_override row.
    assert all(r[0] != "y2020_5week" for r in override_rows), (
        f"override returned {{}} for the first sub-solve, so "
        f"y2020_5week should not appear with an external_override "
        f"tag; observed: {override_rows!r}."
    )
