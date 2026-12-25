"""The inflow of a solve is the one the run's inputs give (``pdtNodeInflow``), not a second reading of the database.

``apply_derived_a`` once replaced ``p_inflow`` with raw per-hour values of the database, without scaling by
``step_duration``: a model with ``step_duration = 8760`` got a wrong LP.  The override is switched off (see
``specs/native_inflow_pathway_disabled.md``); these tests fail if it comes back.
"""
from __future__ import annotations

import polars as pl
import pytest

from flextool.engine.preprocess._flex_data_provider import FlexDataProvider
from tests._support.load import ScenarioRun, clone_provider, load_scenario


pytestmark = pytest.mark.solver

_STEP_DURATION_KEYS = ("solve_data/steps_in_use", "solve_data/block_step_duration")
_INFLOW_KEY = "solve_data/pdtNodeInflow"


def _scale_value_column(p: FlexDataProvider, key: str, col: str, scale: float) -> None:
    """Multiply ``col`` of provider frame ``key`` by ``scale``, keeping the frame's schema (the dtype the
    loader reads; the snapshot frames carry String value columns)."""
    frame = p.get(key)
    p.put(key, frame.with_columns(
        (pl.col(col).cast(pl.Float64) * scale).cast(frame.schema[col]).alias(col)))


def _step_duration_provider(run: ScenarioRun, scale: float) -> FlexDataProvider:
    """A clone of ``run``'s last provider with every step_duration scaled by ``scale`` and every per-step
    inflow scaled by ``scale`` to match.

    On the production load only the inflow scaling reaches the LP:
    with a DB reader, ``apply_derived`` re-derives ``p_step_duration``
    from the DB timeline (1 h steps, no ``solve.new_stepduration``), so
    the loaded LP has ×``scale`` inflow on 1 h steps — not an internally
    consistent model, and not meant to be solved.  The scaled
    step_duration seed is kept so the provider looks like a
    ``step_duration = scale`` timeline to any reader of the seed frames.

    Only the provider's seed frames are modified — the DB the load
    reads is the run's own.  Under the ``p_inflow`` cascade disable
    this means ``flex_data.p_inflow`` carries the ×``scale`` values.
    If a future regression re-enables the override and reads raw
    per-hour values from the DB, the seed survives only at 1× and the
    ``test_step_duration_3_…`` assertion below fails.
    """
    p = clone_provider(run.last.provider)
    for key in _STEP_DURATION_KEYS:
        assert p.has(key), f"{run.scenario}: provider has no {key}"
        _scale_value_column(p, key, "step_duration", scale)
    assert p.has(_INFLOW_KEY), f"{run.scenario}: provider has no {_INFLOW_KEY}"
    _scale_value_column(p, _INFLOW_KEY, "value", scale)
    return p


def _sum(frame: pl.DataFrame) -> float:
    return float(frame["value"].cast(pl.Float64).sum())


def test_step_duration_3_keeps_seed_intact(scenario_run):
    """``step_duration > 1`` regression guard for the ``p_inflow`` seed.

    Load ``base`` from a provider whose step_duration seed frames are
    scaled ×3 and whose ``pdtNodeInflow`` seed is scaled ×3 to match.
    Under the current code (``p_inflow`` override disabled), the inflow
    seed survives and ``flex_data.p_inflow`` carries the ×3 scaled
    values verbatim.  ``p_step_duration`` does not keep the ×3 seed: the
    DB re-derives it (1 h steps, see the trailing comment), so the
    loaded LP is ×3 inflow on 1 h steps.

    If a future change re-enables the cascade override path and the
    override is still ``step_duration``-unaware (the lt_rp bug
    class), it will silently replace the seed's ×3 values with the
    raw per-hour values from the DB — i.e. divide demand
    by 3.  The assertion below catches that.
    """
    run = scenario_run("base")
    unscaled_sum = _sum(run.last.provider.get(_INFLOW_KEY))
    provider = _step_duration_provider(run, scale=3.0)

    # The seed frame after scaling
    scaled_sum = _sum(provider.get(_INFLOW_KEY))
    assert scaled_sum != 0.0, "seed frame must have non-zero rows for this test"
    assert scaled_sum == pytest.approx(3.0 * unscaled_sum, rel=1e-12)

    # Load and confirm the seed survived end-to-end
    d = load_scenario(run, provider=provider)
    fr = d.p_inflow.frame if hasattr(d.p_inflow, "frame") else d.p_inflow
    loaded_sum = float(fr["value"].sum())

    rel = abs(loaded_sum - scaled_sum) / max(1.0, abs(scaled_sum))
    assert rel < 1e-9, (
        f"step_duration=3 seed did not survive into flex_data.p_inflow.  "
        f"Scaled seed sum={scaled_sum}, loaded sum={loaded_sum}, "
        f"rel={rel:.3e}.  Most likely cause: the native p_inflow "
        f"cascade override in apply_derived_a has been re-enabled — "
        f"see specs/native_inflow_pathway_disabled.md."
    )

    # p_step_duration is NOT the scaled seed on the production path: with a DB reader,
    # ``apply_derived`` (params/_derived/_time.py, the dt / step-duration override) replaces it with the DB
    # timeline's durations unless ``solve.new_stepduration`` is set.  Only the old reader-less CSV reload
    # kept the scaled ``steps_in_use`` seed (reload gap, c24 stage 1 S1-5), so the rebuild carries the
    # solved FlexData's step durations; the p_inflow guard above is unaffected (the bug class it catches
    # replaces the ×3 seed with the DB's ×1 values).
    def _sorted(param) -> pl.DataFrame:
        return param.frame.select("d", "t", "value").cast({"d": pl.Utf8, "t": pl.Utf8}).sort("d", "t")

    assert _sorted(d.p_step_duration).equals(_sorted(run.last_flex_data.p_step_duration)), (
        "p_step_duration must be the DB timeline's (the solved FlexData's) on the production path"
    )


def test_inflow_seed_survives_under_cascade(scenario_run):
    """Regression guard for the ``p_inflow`` lt_rp bug.

    The native ``p_inflow`` override in ``apply_derived_a`` is
    hard-disabled (see ``specs/native_inflow_pathway_disabled.md``);
    this test confirms the disable holds by checking that loading
    a fixture without the gate still leaves ``flex_data.p_inflow``
    equal to the provider's ``pdtNodeInflow`` seed (its sum).  If a
    future patch re-enables the override and it diverges from the
    seed, this test catches it.
    """
    run = scenario_run("coal_ladder_cumulative")
    assert run.last.provider.has(_INFLOW_KEY), f"no {_INFLOW_KEY} in the coal_ladder_cumulative provider"
    seed_sum = _sum(run.last.provider.get(_INFLOW_KEY))

    d = load_scenario(run)
    fr = d.p_inflow.frame if hasattr(d.p_inflow, "frame") else d.p_inflow
    loaded_sum = float(fr["value"].sum())

    rel = abs(loaded_sum - seed_sum) / max(1.0, abs(seed_sum) or 1.0)
    assert rel < 1e-9, (
        f"p_inflow diverged from the seed: seed_sum={seed_sum}, "
        f"loaded_sum={loaded_sum}, rel={rel:.3e}.  This means the "
        f"native cascade override re-entered apply_derived_a — see "
        f"specs/native_inflow_pathway_disabled.md")
