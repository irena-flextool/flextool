"""A ``reinvest_automatic`` replacement takes the ``lifetime_technical`` of the period it comes online in
(``units.md``); a period map without that period is an input error naming the entity and the period, like the
other period maps where a missing period is an error.  Before, the replacement had no lifetime: it was the last
one, to +inf, and priced 0 (its annuity was null), without a word.

Database: ``tests/fixtures/tests.json``, chain ``init, west, coal, retire, 5weeks``: coal_plant existing 2000,
invest_cost 1200, ``lifetime_method reinvest_automatic`` (``retire``); solve ``y2020_5week`` with periods p2020 and
p2025, 5 years each (``5weeks``), so p2025 starts at run year 5.  Override: ``age_at_model_start`` 25, so with a
lifetime of 30 the existing plant ends at year 30 − 25 = 5 and its replacement comes online in p2025.

* ``lifetime_technical {p2020: 30}``: no value for p2025 → error naming coal_plant and p2025, whether coal_plant can
  retire (``retire_total``, the ``retire`` alternative) or not (``not_allowed``).
* ``{p2020: 30, p2025: 30}``: solves.
Also on the nested investment sub-solves (``invest_5weeks_<period>``, periods p2020 … p2035; coal_plant
``not_allowed`` to invest): the replacement of an existing plant ending at year 5 comes online in p2025.
"""
from __future__ import annotations

import pytest

from flextool.engine.input._solve_state import FlexToolConfigError
from tests.engine._unit_db import b64, make_db, run

CHAIN = ["init", "west", "coal", "retire", "5weeks"]
NESTED_CHAIN = ["init", "west", "coal", "coal_invest", "wind", "battery", "5weeks", "invest_solveSequence_5weeks",
                "invest_allYears_5weeks", "invest_oneYear4Times_5weeks", "invest_twoYears4Times_5weeks"]


def _life(periods: dict[str, float]) -> list:
    return b64({"index_type": "str", "index_name": "period", "data": [[p, v] for p, v in periods.items()]}, "map")


def _values(life: dict[str, float], invest_method: str | None = None) -> list:
    values = [["unit", "coal_plant", "age_at_model_start", b64(25.0, "float")],
              ["unit", "coal_plant", "lifetime_technical", _life(life)]]
    if invest_method is not None:
        values.append(["unit", "coal_plant", "invest_method", b64(invest_method, "str")])
    return values


MESSAGE = "lifetime_technical is missing or not above 0 for the reinvest_automatic replacement .*unit 'coal_plant' in period p2025"


@pytest.mark.parametrize("invest_method", [None, "not_allowed"], ids=["retire_total", "not_allowed"])
def test_replacement_without_lifetime_of_its_period_is_an_error(tmp_path_factory, invest_method) -> None:
    url, scen = make_db(tmp_path_factory, alt=f"gap_{invest_method or 'retire'}", base_chain=CHAIN,
                        values=_values({"p2020": 30.0}, invest_method))
    with pytest.raises(FlexToolConfigError, match=MESSAGE):
        run(tmp_path_factory, url, scen)


def test_replacement_with_lifetime_of_its_period_solves(tmp_path_factory) -> None:
    url, scen = make_db(tmp_path_factory, alt="gap_full", base_chain=CHAIN,
                        values=_values({"p2020": 30.0, "p2025": 30.0}))
    assert run(tmp_path_factory, url, scen)


def test_replacement_without_lifetime_of_its_period_nested(tmp_path_factory) -> None:
    # not_allowed: coal_invest lets coal_plant invest, and the investment's own annuity check would name the gap
    # (as payback_time) first.
    values = _values({"p2020": 30.0}, "not_allowed") + [
        ["unit", "coal_plant", "lifetime_method", b64("reinvest_automatic", "str")],
        ["solve", "invest_5weeks", "contains_solves",
         b64({"type": "array", "value_type": "str", "data": []}, "array")]]
    url, scen = make_db(tmp_path_factory, alt="gap_nested", base_chain=NESTED_CHAIN, values=values)
    with pytest.raises(FlexToolConfigError, match=MESSAGE):
        run(tmp_path_factory, url, scen)


def test_replacement_gap_names_a_storage_once(tmp_path_factory) -> None:
    """A built-in storage is replaced as its internal parts; the error names the storage, once."""
    values = [["storage", "battery_built_in", "age_at_model_start", b64(25.0, "float")],
              ["storage", "battery_built_in", "lifetime_method", b64("reinvest_automatic", "str")],
              ["storage", "battery_built_in", "lifetime_technical", _life({"p2020": 30.0})]]
    url, scen = make_db(tmp_path_factory, alt="gap_storage", values=values,
                        base_chain=["init", "west", "coal", "battery_round_trip", "5weeks"])
    with pytest.raises(FlexToolConfigError) as err:
        run(tmp_path_factory, url, scen)
    msg = str(err.value)
    assert ": storage 'battery_built_in' in period p2025.  A replacement" in msg, msg


START_MESSAGE = (r"lifetime_technical has no value above 0 for the first period of the run \(p2020\) for the existing "
                 r"capacity of: unit 'coal_plant'")


@pytest.mark.parametrize("method", ["reinvest_automatic", "no_reinvestment"])
def test_existing_plant_without_lifetime_of_the_first_period_is_an_error(tmp_path_factory, method) -> None:
    """The existing plant takes the ``lifetime_technical`` of the run's first period (p2020).  A map ``{p2025: 30}``
    without it gave the plant no lifetime: ``reinvest_automatic`` kept it to +inf unpriced, ``no_reinvestment``
    retired it at once, without a word.  Now an input error naming coal_plant and p2020."""
    values = [["unit", "coal_plant", "lifetime_technical", _life({"p2025": 30.0})],
              ["unit", "coal_plant", "lifetime_method", b64(method, "str")]]
    url, scen = make_db(tmp_path_factory, alt=f"start_gap_{method}", base_chain=CHAIN, values=values)
    with pytest.raises(FlexToolConfigError, match=START_MESSAGE):
        run(tmp_path_factory, url, scen)


def test_existing_plant_with_lifetime_of_the_first_period_solves(tmp_path_factory) -> None:
    values = [["unit", "coal_plant", "lifetime_technical", _life({"p2020": 30.0})]]
    url, scen = make_db(tmp_path_factory, alt="start_full", base_chain=CHAIN, values=values)
    assert run(tmp_path_factory, url, scen)


def test_scheduled_existing_reads_no_first_period_lifetime(tmp_path_factory) -> None:
    """A period map of ``existing`` is a schedule that never ends; with ``reinvest_choice`` it reads no lifetime at
    the first period (only ``no_reinvestment``'s investment window does), so ``{p2025: 30}`` is no error."""
    values = [["unit", "coal_plant", "existing", _life({"p2020": 100.0, "p2025": 50.0})],
              ["unit", "coal_plant", "lifetime_technical", _life({"p2025": 30.0})],
              ["unit", "coal_plant", "lifetime_method", b64("reinvest_choice", "str")]]
    url, scen = make_db(tmp_path_factory, alt="start_schedule", base_chain=CHAIN, values=values)
    assert run(tmp_path_factory, url, scen)
