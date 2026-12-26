"""Rolling online-commitment carry.

In a rolling unit-commitment solve the units online at a step are compared with the units online at the step's
predecessor (``online_change``).  Each step takes its predecessor from exactly one of three sources:

* a ramp link (``dt_ramp_link``): the step directly before it on the timeline, inside this roll;
* the carry (``dt_online_carry``): at the first step of a continuation roll whose predecessor was realized by the
  previous roll, the previous roll's committed-jump-end ``v_online`` (``RealizedEnd.roll_end_online`` overlaid
  as ``FlexData.p_roll_continue_online``) enters as a constant, so a unit that stays committed across the roll
  boundary pays no start-up and a genuine OFF to ON start still does;
* none (a free start, ``online_free_start_cells``): the first step of the solve and of a period that does not
  continue the previous one chooses its units online freely, with no start-up or shut-down there.

Driven witness: a ``min_load_efficiency`` coal unit on the fullYear timeline, ``rolling_solve_horizon=8``,
``rolling_solve_jump=4``, over the first two of its four years (p2020 and p2025, 72 h each: 36 rolls), so that a roll
window with two periods is exercised.  The years hold the same data, so each further year repeats the 18 rolls of the
first.

The periods reuse the fullYear timeset, so the first roll of p2025 starts a new year that does not continue the
previous roll's last realized step on the timeline.  Like ramp limits and the minimum up / down time carry, the
commitment carry stops there: that roll takes no carry and its first step starts free.  The realized start-up total
is checked against the re-derivation Sum max(0, online[t] - predecessor[t]) over every step of every roll, with each
roll's first-step predecessor being the carried value, or none at a free start (no start-up there).
"""
from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from flextool.engine import run_chain_from_db
from tests.engine._unit_db import fullyear_first_periods, make_db

pytestmark = [pytest.mark.solver]

CHAIN = ["init", "west", "coal", "coal_min_load", "wind", "fullYear", "dispatch_fullYear_roll"]
UNIT = "coal_plant"
# Driven baseline (see module docstring): with the cyclic wrap re-charged at every roll boundary the realized start-ups
# of the four years were 7.284; the years are alike, so half of it in two.
PREFIX_TOTAL_STARTUP = 7.284 * 2 / 4
ROLLS = 36            # 2 years * 72 h / 4 h
NEW_YEAR_ROLLS = 1    # the first roll of p2025
# coal_plant: efficiency 0.4 at full load, 0.3 at min_load 0.5.  Fuel = slope * output + section * units online with
# slope = (1 / 0.4 - 0.5 / 0.3) / (1 - 0.5) = 5 / 3 and section = 1 / 0.4 - 5 / 3 = 5 / 6.
SECTION = 5 / 6


@pytest.fixture(scope="module")
def rolling_uc(tmp_path_factory: pytest.TempPathFactory) -> dict:
    """Drive the witness ONCE with ``keep_solutions=True`` so the per-roll
    ``OrchestrationStep`` (``handoff`` producer + ``flex_data`` consumer)
    and the realized ``output_raw`` parquets are both available."""
    url, scenario = make_db(tmp_path_factory, alt="two_years", base_chain=CHAIN,
                            values=fullyear_first_periods(2, ("dispatch_fullYear_roll",)))
    workdir = tmp_path_factory.mktemp("rolling_uc")
    steps = run_chain_from_db(url, scenario, work_folder=workdir, keep_solutions=True)
    return {"steps": steps, "workdir": workdir}


def _roll_index(name: str) -> int:
    return int(name.split("roll_")[-1])


def _ordered_steps(result: dict):
    return sorted(result["steps"].items(), key=lambda kv: _roll_index(kv[0]))


def _per_roll_frame(workdir: Path, key: str) -> dict[int, pl.DataFrame]:
    raw = workdir / "output_raw"
    out: dict[int, pl.DataFrame] = {}
    for f in raw.glob(f"{key}__*.parquet"):
        out[_roll_index(f.stem)] = pl.read_parquet(f).sort(["period", "time"])
    return out


def _carried_value(step, unit: str) -> float | None:
    """The committed value this roll CONSUMED (overlaid carrier), or None."""
    p = getattr(step.flex_data, "p_roll_continue_online", None)
    if p is None:
        return None
    row = p.frame.filter(pl.col("p").cast(pl.Utf8) == unit)
    return float(row["value"][0]) if row.height else 0.0


def _produced_value(step, unit: str) -> float | None:
    """The committed jump-end value this roll PRODUCED, or None."""
    end = getattr(step, "realized_end", None)
    frame = None if end is None else end.roll_end_online
    if frame is None:
        return None
    row = frame.filter(pl.col("process").cast(pl.Utf8) == unit)
    return float(row["value"][0]) if row.height else 0.0


def _first_step_predecessor(step, unit: str) -> tuple[str, float | None]:
    """The online predecessor of the roll's first step: ``("carry", carried value)`` when the step takes the carry
    (it is in ``dt_online_carry``), else ``("free", None)``: the step must then be a free start (the first step of a
    period that does not continue the previous one), with no predecessor."""
    from flextool.engine.preprocess.params._ramp_links import online_free_start_cells

    fd = step.flex_data
    first = fd.dt.select(pl.col("d").cast(pl.Utf8), pl.col("t").cast(pl.Utf8)).row(0)
    oc = fd.dt_online_carry
    if oc is not None and first in oc.select(pl.col("d").cast(pl.Utf8), pl.col("t").cast(pl.Utf8)).rows():
        return "carry", _carried_value(step, unit)
    assert first in online_free_start_cells(fd.dt, fd.dt_online_wrap, fd.rp_block_first).rows(), (
        f"first step {first} has neither a carry nor a free start")
    return "free", None


def test_all_rolls_optimal(rolling_uc):
    """Every roll of the rolling UC solve reaches optimality with the carry."""
    steps = rolling_uc["steps"]
    assert len(steps) == ROLLS
    assert all(s.optimal for s in steps.values()), {
        n: s.optimal for n, s in steps.items() if not s.optimal
    }


def test_every_roll_has_the_section_of_the_min_load_unit(rolling_uc):
    """The fuel that a unit online burns whatever its output (:data:`SECTION`) is there at every step of every roll.
    A roll's name is not a solve of the database, so ``flex_data._db_overrides`` makes ``p_section`` for it apart."""
    for name, step in rolling_uc["steps"].items():
        section = step.flex_data.p_section.frame.filter(pl.col("p").cast(pl.Utf8) == UNIT)
        assert section.height == step.flex_data.dt.height, name
        assert section["value"].to_list() == pytest.approx([SECTION] * section.height, rel=1e-12), name


def test_carrier_produced_and_consumed(rolling_uc):
    """The online carrier is produced by each roll and consumed by the next.

    Producer-level (HEAD has no ``roll_end_online`` / ``p_roll_continue_online``
    field).  The first roll consumes NO carrier (byte-identical baseline);
    every continuation roll consumes exactly the prior roll's committed
    jump-end ``v_online``.
    """
    ordered = _ordered_steps(rolling_uc)

    # Roll 0 consumes nothing (no prior handoff) and still produces a carrier.
    first_step = ordered[0][1]
    assert _carried_value(first_step, UNIT) is None, (
        "first roll must consume no online carrier (byte-identical path)"
    )
    assert _produced_value(first_step, UNIT) is not None, (
        "first roll must still PRODUCE a roll_end_online carrier for roll 1"
    )

    # Each continuation roll consumes exactly the prior roll's produced value.
    for i in range(1, len(ordered)):
        prior = _produced_value(ordered[i - 1][1], UNIT)
        consumed = _carried_value(ordered[i][1], UNIT)
        assert consumed is not None, (
            f"roll {_roll_index(ordered[i][0])} consumed no carrier"
        )
        assert consumed == pytest.approx(prior, abs=1e-9), (
            f"roll {_roll_index(ordered[i][0])}: consumed carrier {consumed} "
            f"!= prior roll's committed jump-end {prior}"
        )


def test_total_startup_equals_the_online_increments(rolling_uc):
    """The yearly realized startup equals the honest increments of the realized online trajectory (the
    Delta-online re-derivation of the module docstring): per roll, max(0, online_first - carried) at a carried
    first step (0 at a free start: roll 0 and the new-year roll) plus max(0, online[k] - online[k-1]) at its other
    realized steps.  After roll 0 only the new-year roll takes no carry, and the total stays below the every-boundary
    re-charge."""
    ordered = _ordered_steps(rolling_uc)
    on = _per_roll_frame(rolling_uc["workdir"], "v_online_linear")
    su = _per_roll_frame(rolling_uc["workdir"], "v_startup_linear")
    total = sum(float(df[UNIT].sum()) for df in su.values())
    expected, frees = 0.0, 0
    for i, (name, step) in enumerate(ordered):
        o = on[_roll_index(name)][UNIT].to_list()
        kind, prev = _first_step_predecessor(step, UNIT)
        if i == 0:
            assert kind == "free", "roll 0 starts free"
        else:
            frees += kind == "free"
        expected += (0.0 if kind == "free" else max(0.0, o[0] - prev)) + sum(max(0.0, b - a) for a, b in zip(o, o[1:]))
    assert frees == NEW_YEAR_ROLLS
    assert total == pytest.approx(expected, abs=5e-3), (
        f"realized yearly v_startup={total} != the online increments {expected}")
    assert total < PREFIX_TOTAL_STARTUP


def test_boundary_startup_equals_increment(rolling_uc):
    """At every continuation-roll first step the startup equals the honest
    increment ``max(0, v_online_first - carried)`` — NOT the full online
    (which the cyclic-wrap bug charged).  This single invariant encodes
    both suppression (committed → carried>0 → little/no startup) and the
    cold-start charge (carried≈0 → full startup).  A new-year roll's first
    step is a free start: no start-up and no shut-down there."""
    ordered = _ordered_steps(rolling_uc)
    on = _per_roll_frame(rolling_uc["workdir"], "v_online_linear")
    su = _per_roll_frame(rolling_uc["workdir"], "v_startup_linear")

    committed_suppressed = 0
    for i in range(1, len(ordered)):
        r = _roll_index(ordered[i][0])
        online_first = float(on[r][UNIT][0])
        startup_first = float(su[r][UNIT][0])
        kind, carried = _first_step_predecessor(ordered[i][1], UNIT)
        if kind == "free":
            sd = _per_roll_frame(rolling_uc["workdir"], "v_shutdown_linear")
            assert startup_first == 0.0 and float(sd[r][UNIT][0]) == 0.0, (r, startup_first)
            continue
        expected = max(0.0, online_first - carried)
        assert startup_first == pytest.approx(expected, abs=1e-2), (
            f"roll {r}: startup_first={startup_first} != "
            f"max(0, online_first={online_first} - {kind}={carried})={expected}"
        )
        # Suppression witness: a unit committed into this roll (carried>0)
        # whose first step keeps it on must NOT be re-charged the full online.
        if carried > 0.1 and online_first > carried + 1e-6:
            assert startup_first < online_first - 1e-3, (
                f"roll {r}: committed unit re-charged a full startup "
                f"({startup_first} ≈ online {online_first})"
            )
            committed_suppressed += 1
    assert committed_suppressed > 0, (
        "no committed-across-boundary roll witnessed — witness fixture changed?"
    )


def test_genuine_cold_start_still_charged(rolling_uc):
    """The fix is surgical to the roll boundary: a genuine OFF→ON start
    (predecessor ≈ 0) still pays its full startup.  Witnessed by a mid-roll
    off→on step, whose cyclic lag the carry never touches."""
    on = _per_roll_frame(rolling_uc["workdir"], "v_online_linear")
    su = _per_roll_frame(rolling_uc["workdir"], "v_startup_linear")

    found = False
    for r in sorted(on):
        o = on[r][UNIT].to_list()
        s = su[r][UNIT].to_list()
        for k in range(1, len(o)):  # mid-roll steps only
            if o[k - 1] < 1e-3 and o[k] > 0.05:
                # off→on within the roll → full startup charged.
                assert s[k] == pytest.approx(o[k], abs=1e-2), (
                    f"roll {r} step {k}: genuine cold start not fully charged "
                    f"(startup {s[k]} vs online {o[k]})"
                )
                found = True
    assert found, "no mid-roll cold start witnessed — witness fixture changed?"
