"""Values that make no sense or are almost surely typing mistakes (#170).

``validate_basic_sanity`` (``input_derivation.run``, before the parameter read) stops the run on values the model
cannot use sensibly and warns about values that are likely entered in the wrong unit.  Before the check:
``efficiency 0`` turned coal_plant off, ``efficiency -0.4`` paid it to run, ``max_share_of_capacity -1`` and a minimum
above its maximum ended "infeasible on presolve" without a hint, and ``availability 95`` made more capacity than
there is, all without a word; a negative ``virtual_unitsize`` (reported as ignored) still multiplied the
capacity.  A negative ``existing`` is supported (anti-energy) but warned about.  (``existing`` as a time series or keyed by time steps or numbers is
``validate_period_keys``': ``test_period_key_checks.py``.)

The cases of one kind stand in one database, each on an entity named after the case: those that must be refused
(:data:`REFUSED`, one message with exactly their lines) and those that must not (:data:`FINE`, no error and no warning),
once with a solve that dispatches and once with one that invests, as a limit counts only where it would act.

Databases: ``tests/fixtures/tests.json`` + one override alternative on ``init, west, coal`` (coal_plant: input
coal_market, output west, efficiency 0.4, existing 500; model period p2020, timeline t0001..t0072).  Messages are the
expected text, written by hand.
"""
from __future__ import annotations

import json

import polars as pl
import pytest

from flextool.engine.input._solve_state import FlexToolConfigError
from tests._support.coded_warnings import capture_coded
from tests.db_utils import new_db, storage_rows
from tests.engine._unit_db import BASE_FIXTURE_JSON, PLANT_CHAIN, b64, make_db, run, utf8

PREFIX = "Input values out of range:\n  "


def _map(data: list, index_type: str = "str") -> list:
    return b64({"index_type": index_type, "data": data}, "map")


def _validate(url: str, scenario: str) -> None:
    from flextool.input_data import load_input
    from flextool.input_derivation._validators import TimeFacts, validate_basic_sanity
    from flextool.spinedb_backend import SpineDBBackend

    from flextool.spinedb_backend._storage_view_mapping import StorageViewMapping

    with SpineDBBackend(url, scenario) as backend:
        backend._db = StorageViewMapping(backend._db)  # the storages as the run reads them (input_derivation)
        validate_basic_sanity(backend, TimeFacts(load_input(url, scenario)).solves)


def _error(db: tuple[str, str]) -> str:
    with pytest.raises(FlexToolConfigError) as err:
        _validate(*db)
    return str(err.value)


# ---------------------------------------------------------------------------
# The cases: values of the entity named after them

ALT = "sane"
#: The one solve of the base chain invests in its period.
_INVESTS = ["solve", "y2020_2day_dispatch", "invest_periods",
            b64({"value_type": "str", "data": ["p2020"], "index_name": "period"}, "array")]
_EMPTY = b64({"index_type": "str", "index_name": "period", "data": []}, "map")

#: The maxima that an ``invest_method`` reads, in the order of the errors.  Before the check a missing invest_max_period /
#: invest_max_total read as 0 (no investment, silently; with a minimum the problem was infeasible), a missing retire or
#: cumulative maximum, or a group's, as no limit.  Now it is an input error: 0 forbids, inf sets no limit.
_READS = {
    "invest_period": ("invest_max_period",),
    "invest_total": ("invest_max_total",),
    "invest_period_total": ("invest_max_period", "invest_max_total"),
    "retire_period": ("retire_max_period",),
    "retire_total": ("retire_max_total",),
    "retire_period_total": ("retire_max_period", "retire_max_total"),
    "invest_retire_period": ("invest_max_period", "retire_max_period"),
    "invest_retire_total": ("invest_max_total", "retire_max_total"),
    "invest_retire_period_total": ("invest_max_period", "invest_max_total", "retire_max_period", "retire_max_total"),
    "cumulative_limits": ("cumulative_max_capacity",),
}
#: What a 0 does, by the first word of the maximum.
_ZERO = {"invest": "forbids the investment", "retire": "forbids the retirement",
         "cumulative": "allows no capacity in service"}


def _missing(cls: str, name: str, method: str) -> list[str]:
    return [f"{cls} '{name}' has invest_method {method}, which reads {limit}, but the scenario gives no {limit}. "
            f"Give it a value: 0 {_ZERO[limit.split('_')[0]]}, inf sets no limit." for limit in _READS[method]]


#: A group's limit that is switched on must be given.  Before, a capacity margin or a non-synchronous limit without its
#: value read as 0 and inertia as no requirement, with a warning.
_SWITCHES = {
    "capacity_margin_absolute": ("capacity_margin_method", "absolute", "0 asks for capacity to cover the demand "
                                 "without a margin, -inf sets no requirement"),
    "capacity_margin_relative": ("capacity_margin_method", "relative_of_peak_demand", "0 asks for capacity to cover "
                                 "the demand without a margin, -inf sets no requirement"),
    "inertia_limit": ("has_inertia", "yes", "0 sets no requirement"),
    "non_synchronous_limit": ("has_non_synchronous", "yes", "0 allows no non-synchronous supply without the penalty, "
                              "inf sets no limit"),
}


def _switch(limit: str) -> dict:
    switch, on, _values = _SWITCHES[limit]
    return {switch: on}


def _switched(name: str, *limits: str) -> list[str]:
    return [f"group '{name}' has {switch} {on}, which reads {limit}, but the scenario gives no {limit}. Give it a value: "
            f"{values}." for limit in limits for switch, on, values in (_SWITCHES[limit],)]


def _above(name: str, low: str, high: str, value: str, method: str, where: str = "") -> list[str]:
    minimum, maximum = value.split(" > ")
    return [f"unit '{name}' {low} = {minimum} is above {high} = {maximum}{where} (alternatives '{ALT}', '{ALT}'; "
            f"invest_method {method}): no capacity can meet both, so the problem is infeasible. Lower {low} or raise {high}."]


_NO_LIFE = {"lifetime_method": "reinvest_automatic"}           # the default before data version 86
_INVESTED = {"invest_method": "invest_no_limit", "invest_cost": 400.0}
_FREE_METHODS = ("invest_no_limit", "retire_no_limit", "invest_retire_no_limit")
_ALL_MAXIMA = _READS["invest_retire_period_total"]

#: (class, name) -> (values, the lines of the error).  A dispatch run: an entity's own method with nothing stored for the
#: limit is an error in every run.
REFUSED: dict[tuple[str, str], tuple[dict, list[str]]] = {
    ("unit", "no_output"): ({"efficiency": 0.0}, [
        f"unit 'no_output' efficiency = 0 (alternative '{ALT}'): efficiency must be above 0 (0 gives no output, "
        "a negative value pays the unit to run). Use a fraction such as 0.4."]),
    ("connection", "paid_line"): ({"efficiency": _map([["p2020", 0.9], ["p2030", -0.9]])}, [
        f"connection 'paid_line' efficiency = -0.9 (alternative '{ALT}', at p2030): efficiency must be above 0 (0 gives no "
        "output, a negative value pays the unit to run). Use a fraction such as 0.4."]),
    ("unit", "min_load_150"): ({"min_load": 1.5}, [
        f"unit 'min_load_150' min_load = 1.5 (alternative '{ALT}'): min_load is a share of the online capacity "
        "and must lie in [0, 1] (e.g. 0.3 for 30 %)."]),
    ("unit", "available_below_0"): ({"availability": -0.1}, [
        f"unit 'available_below_0' availability = -0.1 (alternative '{ALT}'): availability must be 0 or above."]),
    ("unit__outputNode", "share_below_0"): ({"max_share_of_capacity": -1.0}, [
        f"unit__outputNode 'share_below_0, west' max_share_of_capacity = -1 (alternative '{ALT}'): max_share_of_capacity "
        "must be 0 or above (it is the share of the capacity this output may use)."]),
    ("unit", "total_900"): ({"invest_method": "invest_total", "invest_min_total": 900.0, "invest_max_total": 800.0},
                            _above("total_900", "invest_min_total", "invest_max_total", "900 > 800", "invest_total")),
    # before, this ended 'infeasible on presolve' (FlexToolSolveError) without a hint
    ("unit", "period_200"): ({"invest_method": "invest_period", "invest_min_period": _map([["p2020", 200.0]]),
                              "invest_max_period": 100.0},
                             _above("period_200", "invest_min_period", "invest_max_period", "200 > 100", "invest_period",
                                    " in period p2020")),
    ("unit", "cumulative_900"): ({"invest_method": "cumulative_limits", "cumulative_min_capacity": _map([["p2020", 900.0]]),
                                  "cumulative_max_capacity": _map([["p2020", 100.0], ["p2030", 1000.0]])},
                                 _above("cumulative_900", "cumulative_min_capacity", "cumulative_max_capacity", "900 > 100",
                                        "cumulative_limits", " in period p2020")),
    **{("unit", f"zero_{name}"): ({"invest_method": "invest_no_limit", name: 0.0, **_NO_LIFE}, [
        f"unit 'zero_{name}' {name} = 0 (alternative '{ALT}'): {name} must be above 0 when the unit can invest or retire; "
        f"with 0 the investment is charged for no years. Give the {name} in years."])
       for name in ("lifetime_technical", "payback_time")},
    # before v79 a discount_rate ≤ 0 was read as 5 %; 0 is now 0 % and a negative rate is refused
    ("unit", "discount_below_0"): ({"discount_rate": -0.01}, [
        f"unit 'discount_below_0' discount_rate = -0.01 (alternative '{ALT}'): discount_rate must be 0 or above "
        "(0 gives the straight-line annuity invest_cost / payback_time)."]),
    ("unit", "no_lifetime"): (_INVESTED, [
        "unit 'no_lifetime' has no lifetime_technical, but it can invest (invest_method invest_no_limit) and has "
        "an invest_cost. Give the lifetime_technical in years."]),
    # the age of existing capacity: age_at_model_start, or model.start_year (2020 here) − build_year
    ("unit", "two_ages"): ({"age_at_model_start": 3.0, "build_year": 2017.0}, [
        f"unit 'two_ages' has both age_at_model_start 3 and build_year 2017: give one of them (alternative '{ALT}')."]),
    ("unit", "age_below_0"): ({"age_at_model_start": -2.0}, [
        f"unit 'age_below_0' age_at_model_start = -2: the age must be 0 or more (alternative '{ALT}')."]),
    ("unit", "built_late"): ({"build_year": 2025.0}, [
        "unit 'built_late' build_year 2025 is after model.start_year 2020: capacity built after the model start is "
        f"an investment (alternative '{ALT}')."]),
    **{(cls, f"{cls}_{method}"): ({"invest_method": method}, _missing(cls, f"{cls}_{method}", method))
       for cls in ("unit", "group") for method in _READS},
    # named as the storage, not as the node that the storage view reads it as
    **{(cls, f"{cls}_{method}"): ({"invest_method": method}, _missing(cls, f"{cls}_{method}", method))
       for cls in ("storage", "connection") for method in ("invest_period", "cumulative_limits")},
}
#: The same where a solve invests: what ran before is refused only where the limit would act.
REFUSED_WHERE_INVESTED = {
    # a cumulative minimum does not replace the maximum (before, one of the two was enough), a group's with a member that
    # may invest or retire, or whose life may be extended
    ("unit", "minimum_only"): ({"invest_method": "cumulative_limits", "cumulative_min_capacity": 100.0},
                               _missing("unit", "minimum_only", "cumulative_limits")),
    **{("group", f"minimum_{member}"): ({"invest_method": "cumulative_limits", "cumulative_min_capacity": 100.0},
                                        _missing("group", f"minimum_{member}", "cumulative_limits"))
       for member in ("may_invest", "may_retire", "extended")},
    # groups at the balance node west; the margin given to ``three_switches`` is that of the other method
    **{("group", f"at_west_{limit}"): (_switch(limit), _switched(f"at_west_{limit}", limit)) for limit in _SWITCHES},
    ("group", "at_west_three_switches"): (
        {**_switch("capacity_margin_relative"), **_switch("inertia_limit"), **_switch("non_synchronous_limit"),
         "capacity_margin_absolute": 100.0},
        _switched("at_west_three_switches", "capacity_margin_relative", "inertia_limit", "non_synchronous_limit")),
    # An empty map cancels the value of a lower alternative (:data:`_BELOW`; in a workbook "(empty)" in the index cell).
    # Before, a cancelled cumulative maximum of 800 became a maximum of 0, a cancelled margin 0.
    **{("unit", f"cancelled{'_' if minimum else ''}{minimum or ''}"): (
        {"invest_method": "cumulative_limits", "cumulative_max_capacity": _EMPTY,
         **({"cumulative_min_capacity": minimum} if minimum else {})},
        _missing("unit", f"cancelled{'_' if minimum else ''}{minimum or ''}", "cumulative_limits")) for minimum in (None, 600.0)},
    **{("group", f"at_west_cancelled_{limit}"): ({**_switch(limit), limit: _EMPTY}, _switched(f"at_west_cancelled_{limit}", limit))
       for limit in _SWITCHES},
}

_GIVEN = {"zero": 0.0, "inf": float("inf")}
#: (class, name) -> values that are no error and no warning.
FINE: dict[tuple[str, str], dict] = {
    # a pair of limits that the method does not read; a minimum and a maximum of different periods
    ("unit", "unread_pair"): {"invest_method": "invest_total", "invest_max_total": 1000.0, "invest_min_period": 200.0,
                              "invest_max_period": 100.0},
    ("unit", "periods_apart"): {"invest_method": "cumulative_limits", "cumulative_min_capacity": _map([["p2020", 900.0]]),
                                "cumulative_max_capacity": _map([["p2030", 100.0]])},
    # a lifetime of 0 on existing capacity that cannot invest; 0 is a rate; nothing invested, or no annuity that needs a
    # lifetime
    **{("unit", f"unused_{name}"): {"existing": 500.0, name: 0.0, **_NO_LIFE} for name in ("lifetime_technical", "payback_time")},
    ("unit", "rate_0"): {**_INVESTED, "lifetime_technical": 30.0, "discount_rate": 0.0, **_NO_LIFE},
    ("unit", "plain"): {"efficiency": 0.4}, ("unit", "bounded"): {"lifetime_method": "reinvest_choice"},
    ("unit", "retires_with_a_stray_cost"): {"invest_method": "retire_no_limit", "invest_cost": 400.0},
    ("unit", "invests_with_a_stray_salvage"): {"invest_method": "invest_period_total", "invest_max_period": 100.0,
                                               "invest_max_total": 100.0, "net_salvage_value": 100.0},
    ("unit", "empty"): {"existing": 0.0}, ("storage", "empty_storage"): {"number_of_existing_storages": 0.0},
    ("unit", "built_2017"): {"build_year": 2017.0}, ("unit", "new"): {"age_at_model_start": 0.0},
    # methods without limits; 0 and inf are values
    **{(cls, f"{cls}_{method}"): {"invest_method": method}
       for cls, none in (("unit", "not_allowed"), ("group", "not_active")) for method in (none, *_FREE_METHODS)},
    **{(cls, f"{cls}_{name}"): {"invest_method": "invest_retire_period_total", **dict.fromkeys(_ALL_MAXIMA, value)}
       for cls in ("unit", "group") for name, value in _GIVEN.items()},
    **{("unit", f"cumulative_{name}"): {"invest_method": "cumulative_limits", "cumulative_max_capacity": value}
       for name, value in _GIVEN.items()},
}
_THREE = ("capacity_margin_absolute", "inertia_limit", "non_synchronous_limit")
_MINIMUM = {"invest_method": "cumulative_limits", "cumulative_min_capacity": 100.0}
#: The same where a solve invests.
FINE_WHERE_INVESTED = {
    # the check asks for a value; a wrong infinity is the parameter read's
    **{("group", f"at_west_{name}"): {k: v for limit in _THREE for k, v in (*_switch(limit).items(), (limit, value))}
       for name, value in (*_GIVEN.items(), ("minus_inf", -float("inf")))},
    ("group", "at_west_off"): {"capacity_margin_method": "none", "has_inertia": "no", "has_non_synchronous": "no"},
    # the rows of the three limits are built from the group's balance nodes; a cumulative limit counts the members decided
    **{("group", name): {k: v for limit in _THREE for k, v in _switch(limit).items()} for name in ("nowhere", "at_coal_market")},
    ("group", "minimum_nobody"): _MINIMUM, ("group", "minimum_fixed"): _MINIMUM,
}
#: Where nothing is invested, also: a cumulative method with only a minimum, a margin without its limit.
FINE_WHERE_NOT = {("group", "at_west_dispatched"): {**_switch("capacity_margin_absolute"), **_MINIMUM}}

#: The members of the groups ``minimum_<name>``.
_MEMBERS = {"may_invest": {"invest_method": "invest_no_limit"}, "may_retire": {"invest_method": "retire_no_limit"},
            "fixed": {"invest_method": "not_allowed"},
            "extended": {"invest_method": "not_allowed", "lifetime_technical": 30.0, "life_extension_years": 10.0,
                         "life_extension_cost": 50.0}}
#: Values in the alternative ``coal``, below the test's own, which cancels them.
_BELOW = [*(["unit", unit, "cumulative_max_capacity", b64(800.0), "coal"] for unit in ("cancelled", "cancelled_600.0")),
          *(["group", f"at_west_cancelled_{limit}", limit, b64(100.0), "coal"] for limit in _SWITCHES)]


def _database(tmp_path_factory, name: str, cases: dict, extra: list = (), entities: list = (), chain=PLANT_CHAIN):
    """``(url, scenario)`` with the entities and values of *cases* ``{(class, name): values}`` in alternative
    :data:`ALT`, beside the values *extra* and *entities*."""
    rows, values = list(entities), list(extra)
    for (cls, case), params in cases.items():
        if cls == "unit__outputNode":
            rows += [["unit", case, None], [cls, [case, "west"], None]]
        elif cls == "storage":
            node = f"{case}_node"
            stored, given = storage_rows(node, storage=case, unit_size_energy=1.0, pack=b64)
            rows += [["node", node, None], *stored]
            values += [["node", node, "node_type", b64("balance")], *given]
        else:
            rows.append([cls, case, None])
            if cls == "connection":
                rows.append(["connection__node__node", [case, "west", "coal_market"], None])
        if cls == "group" and case.startswith("at_"):
            rows.append(["group__node", [case, "coal_market" if case == "at_coal_market" else "west"], None])
        if cls == "group" and (member := case.removeprefix("minimum_")) in _MEMBERS:
            rows += [["unit", f"member_{member}", None], ["group__unit", [case, f"member_{member}"], None]]
            values += [["unit", f"member_{member}", param, b64(v)] for param, v in _MEMBERS[member].items()]
        entity = [case, "west"] if cls == "unit__outputNode" else case
        values += [[cls, entity, param, v if isinstance(v, list) else b64(v)] for param, v in params.items()]
    below = [row for row in _BELOW if (row[0], row[1]) in cases]

    def mutate(data: dict) -> None:
        data["parameter_values"] += below

    return make_db(tmp_path_factory, alt=ALT, values=values, base_chain=chain, entities=rows, mutate=mutate if below else None)


START_2020 = ["model", "flexTool", "start_year", b64(2020.0)]


@pytest.fixture(scope="module")
def refused(tmp_path_factory) -> dict[str, list[str]]:
    """The lines of the message, ``dispatch``: of :data:`REFUSED`; ``invest``: with a solve that invests, of both."""
    out = {}
    for solve, cases, extra in (("dispatch", REFUSED, [START_2020]),
                                ("invest", {**REFUSED, **REFUSED_WHERE_INVESTED}, [START_2020, _INVESTS])):
        message = _error(_database(tmp_path_factory, solve, {key: values for key, (values, _lines) in cases.items()}, extra))
        assert message.startswith(PREFIX)
        out[solve] = message.removeprefix(PREFIX).split("\n  ")
    return out


@pytest.mark.parametrize("cls, name", list(REFUSED) + list(REFUSED_WHERE_INVESTED))
def test_a_value_that_makes_no_sense_is_an_error(refused, cls, name) -> None:
    solves = ("dispatch", "invest") if (cls, name) in REFUSED else ("invest",)
    expected = {**REFUSED, **REFUSED_WHERE_INVESTED}[cls, name][1]
    for solve in solves:
        assert [line for line in refused[solve] if line.startswith((f"{cls} '{name}'", f"{cls} '{name}, "))] == expected, solve


def test_the_message_has_these_errors_and_no_other(refused) -> None:
    """The maxima of one entity in the order of its method, the limits of one group together."""
    for solve, cases in (("dispatch", REFUSED), ("invest", {**REFUSED, **REFUSED_WHERE_INVESTED})):
        assert sorted(refused[solve]) == sorted(line for _values, lines in cases.values() for line in lines)


@pytest.mark.parametrize("solve", ["dispatch", "invest"])
def test_values_that_make_sense_pass_without_a_word(tmp_path_factory, solve) -> None:
    """A failure names the entity, which is named after its case (:data:`FINE`)."""
    cases = {**FINE, **(FINE_WHERE_INVESTED if solve == "invest" else FINE_WHERE_NOT)}
    with capture_coded() as got:
        _validate(*_database(tmp_path_factory, solve, cases, [START_2020, *([_INVESTS] if solve == "invest" else [])]))
    assert got.codes() == []


# ---------------------------------------------------------------------------
# What depends on the whole model


def test_a_build_year_needs_a_start_year(tmp_path_factory) -> None:
    message = _error(_database(tmp_path_factory, "no_start", {("unit", "built_2017"): {"build_year": 2017.0}}))
    assert message == PREFIX + (
        "unit 'built_2017' has build_year 2017 but the model has no start_year: give model.start_year, or use "
        f"age_at_model_start (alternative '{ALT}').")


def test_model_start_years_must_agree(tmp_path_factory) -> None:
    message = _error(_database(tmp_path_factory, "two_starts", {}, [
        START_2020, ["model", "other", "start_year", b64(2025.0)]], [["model", "other", None]]))
    assert message == PREFIX + (
        f"model.start_year differs between the models of the scenario: flexTool 2020 (alternative '{ALT}'), "
        f"other 2025 (alternative '{ALT}'); give the models one start year.")


_ROLLS = [["solve", "y2020_2day_dispatch", "solve_mode", b64("rolling_window", "str")],
          ["solve", "y2020_2day_dispatch", "rolling_solve_jump", b64(24.0)],
          ["solve", "y2020_2day_dispatch", "rolling_solve_horizon", b64(24.0)]]


@pytest.mark.parametrize("solve", [[_INVESTS, *_ROLLS], [["solve", "y2020_5week", *_INVESTS[2:]]]],
                         ids=["rolling", "unused_solve"])
def test_a_run_that_decides_no_investment_needs_no_maximum(tmp_path_factory, solve) -> None:
    """Beside a dispatch solve (:data:`FINE_WHERE_NOT`): a rolling solve with invest_periods, whose rolls build none, and
    a dispatch solve beside y2020_5week, which invests but is not in model.solves."""
    _validate(*_database(tmp_path_factory, "none_invests", FINE_WHERE_NOT, solve))


def test_a_contained_solve_that_invests_counts(tmp_path_factory) -> None:
    case = "at_west_capacity_margin_absolute"
    message = _error(_database(tmp_path_factory, "contained", {("group", case): _switch("capacity_margin_absolute")}, [
        ["solve", "y2020_2day_dispatch", "contains_solves", b64("y2020_5week", "str")],
        ["solve", "y2020_5week", *_INVESTS[2:]]]))
    assert message == PREFIX + _switched(case, "capacity_margin_absolute")[0]


@pytest.mark.parametrize(("left_out", "missing"), [
    ("inertia_non_synchronous", ()), ("inertia", ("non_synchronous_limit",))])
def test_a_limit_that_every_solve_leaves_out_is_not_needed(tmp_path_factory, left_out, missing) -> None:
    db = _database(tmp_path_factory, left_out, {("group", "at_west"): {
        **_switch("inertia_limit"), **_switch("non_synchronous_limit")}}, [
        ["solve", "y2020_2day_dispatch", "reduce_system_detail_method", b64(left_out, "str")]])
    if not missing:
        _validate(*db)
        return
    assert _error(db) == PREFIX + "\n  ".join(_switched("at_west", *missing))


def test_switch_and_value_may_come_from_different_alternatives(tmp_path_factory) -> None:
    """The fixture's alternative inertia switches the group electricity on with 200 MWs; here the value is changed in
    an alternative above it, and the switch is not repeated."""
    _validate(*_database(tmp_path_factory, "two_alternatives", {}, [
        ["group", "electricity", "inertia_limit", _map([["p2020", 0.0], ["p2025", 100.0]])]],
        chain=["init", "west", "coal", "inertia"]))


def test_a_switch_on_every_group_asks_the_groups_with_a_balance_node(tmp_path_factory) -> None:
    """Every group with a balance node of the scenario (west; the other nodes of the fixture's groups are inactive,
    and coal_market, the node of the CO2 groups and of fuel, is a commodity node) but at_west_given, which gives its
    limit, and west_north, switched off."""
    with open(BASE_FIXTURE_JSON, encoding="utf-8") as f:
        groups = [row[1] for row in json.load(f)["entities"] if row[0] == "group"]
    assert {"west_north", "capacity_margin", "electricity"} < set(groups)
    message = _error(_database(tmp_path_factory, "every_group", {
        ("group", "at_west_given"): {"has_inertia": "yes", "inertia_limit": 100.0}}, [
        ["group", g, "has_inertia", b64("no" if g == "west_north" else "yes", "str")] for g in groups]))
    assert message == PREFIX + "\n  ".join(_switched(g, "inertia_limit")[0] for g in ("capacity_margin", "electricity"))


# ---------------------------------------------------------------------------
# Warnings, in a run


@pytest.fixture(scope="module")
def warned(tmp_path_factory):
    """The coded warnings of a database with values that are likely mistakes, each on an entity of its own."""
    cases = {("unit", "available_95"): {"availability": 95.0}, ("unit", "available_120_percent"): {"availability": 1.2},
             ("connection", "gaining"): {"efficiency": 1.1}, ("unit", "zero_size"): {"virtual_unitsize": 0.0},
             ("unit", "anti"): {"existing": -50.0}, ("unit", "anti_by_period"): {"existing": _map([["p2020", -50.0]])},
             ("connection", "anti_line"): {"existing": -100.0}, ("storage", "anti_store"): {"number_of_existing_storages": -10.0}}
    with capture_coded() as got:
        _validate(*_database(tmp_path_factory, "warned", cases))
    return got


@pytest.mark.parametrize("code, cls, details", [
    ("W-0226", "unit", {"available_95": "availability = 95"}), ("W-0222", "connection", {"gaining": "efficiency = 1.1"}),
    ("W-0224", "unit", {"zero_size": "virtual_unitsize = 0"}),
    ("W-0223", "unit", {"anti": "existing = -50", "anti_by_period": "existing = -50"}),
    ("W-0223", "connection", {"anti_line": "existing = -100"}),
    # named as the storage with its own parameter (the storage view reads the count as its node's ``existing``)
    ("W-0223", "storage", {"anti_store": "number_of_existing_storages = -10"}), ("W-0223", "node", {}),
])
def test_likely_unit_mistakes_warn(warned, code, cls, details) -> None:
    """A share a little above 1 (``available_120_percent``: measured or reanalysis values reach it) is not reported."""
    assert warned.names(code, cls=cls) == sorted(details)
    assert {name: warned.detail(code, name) for name in details} == {
        name: f"{text} (alternative '{ALT}'{', at p2020' if name.endswith('_by_period') else ''})"
        for name, text in details.items()}


@pytest.fixture(scope="module")
def run_with_warnings(tmp_path_factory) -> tuple:
    """``(the coded warnings, the solved step)`` of a run with a unit of negative capacity, one with a negative unit size,
    and profiles as percent."""
    percent = {"percent": _map([["t0001", 0.3], ["t0002", 35.0]]), "slightly_above_1": _map([["t0001", 0.3], ["t0002", 1.0235]]),
               "percent_by_period": b64({"index_type": "str", "index_name": "period", "data": [["p2020", 35.0]]}, "map")}
    units = {"anti": {"existing": -50.0}, "size_below_0": {"existing": 200.0, "virtual_unitsize": -5.0},
             **{f"with_{name}": {"existing": 10.0} for name in percent}}
    entities = [*(row for unit in units for row in (["unit", unit, None], ["unit__outputNode", [unit, "west"], None])),
                *(row for name in percent for row in (["profile", name, None],
                                                      ["unit__node__profile", [f"with_{name}", "west", name], None]))]
    with capture_coded() as got:
        steps = run(tmp_path_factory, *make_db(
            tmp_path_factory, alt="ran", base_chain=PLANT_CHAIN, entities=entities, values=[
                *(["unit", unit, name, b64(v)] for unit, own in units.items() for name, v in own.items()),
                *(["profile", name, "profile", value] for name, value in percent.items())]))
    (step,) = steps.values()
    return got, step


def test_negative_existing_of_a_unit_warns_and_the_run_continues(run_with_warnings) -> None:
    """Anti-energy units are supported (the anti_energy_plant example), so a warning, not an error."""
    assert run_with_warnings[0].names("W-0223", cls="unit") == ["anti"]


def test_negative_virtual_unitsize_is_ignored(run_with_warnings) -> None:
    """The warning says "ignored": the unit is one unit of its existing capacity (unitsize 200, capacity 200), not
    200 units of -5 MW (an anti-energy unit of -1000 MW, which the cascade made of any non-zero value)."""
    got, step = run_with_warnings
    assert got.detail("W-0224", "size_below_0") == "virtual_unitsize = -5 (alternative 'ran')"
    for param, axis in ((step.flex_data.p_unitsize, "p"), (step.flex_data.p_entity_all_existing, "e")):
        assert utf8(param.frame).filter(pl.col(axis) == "size_below_0")["value"].to_list() == [200.0]


def test_profile_entered_as_percent_warns(run_with_warnings) -> None:
    """``warn_profiles_as_percent`` screens every stored value of a limiting profile and names the profile, its
    alternative and the first time step, or the period, above 1.5.  Measured or reanalysis capacity factors reach a
    little above 1 (rounding, over-performance): no warning."""
    got, _step = run_with_warnings
    assert got.names("W-0307") == ["percent", "percent_by_period"]
    assert got.detail("W-0307", "percent") == "35 (alternative 'ran', at t0002)"
    assert got.detail("W-0307", "percent_by_period") == "35 (alternative 'ran', at p2020)"


# ---------------------------------------------------------------------------
# The run stops


def test_errors_of_the_input_checks_come_in_one_message(tmp_path_factory) -> None:
    """A profile link without data, an out-of-range value and a mistyped period key: one error, one rerun."""
    url, scen = make_db(tmp_path_factory, alt="b170_all", base_chain=PLANT_CHAIN, values=[
        ["unit", "coal_plant", "efficiency", b64(0.0)],
        ["unit", "coal_plant", "startup_cost", _map([["y2020", 10.0]])]],
        entities=[["profile", "ghost", None], ["unit__node__profile", ["coal_plant", "west", "ghost"], None]])
    with pytest.raises(FlexToolConfigError) as err:
        run(tmp_path_factory, url, scen)
    assert str(err.value) == (
        "Map keys that are not periods of any solve in the database:\n  unit 'coal_plant', parameter "
        "'startup_cost' (alternative 'b170_all'): map key 'y2020' is not a period. Did you mean 'p2020'?\nIf a key "
        "is a period of data you keep for other models, add it to model.periods_available."
        "\n\nProfile links without profile data:\n  unit__node__profile (coal_plant, west, ghost): profile 'ghost' "
        "has no value in any alternative, so it holds the flow at 0 (profile_method is upper_limit (the default)). "
        "Give the profile a value in an alternative of the scenario, set profile_method lower_limit or none, or "
        "remove the link."
        "\n\n" + PREFIX + "unit 'coal_plant' efficiency = 0 (alternative 'b170_all'): efficiency must be above 0 "
        "(0 gives no output, a negative value pays the unit to run). Use a fraction such as 0.4.")


def test_a_maximum_cancelled_in_a_workbook_stops_the_run(tmp_path_factory) -> None:
    """The way of a user: the database with 800 below and the empty map above goes to a workbook, which holds the map
    as "(empty)", and back into a new database, whose run asks for the maximum.  (Before, it stopped too, with a
    message about the name of the map's index level.)"""
    import openpyxl

    from flextool.export_to_tabular.export_to_excel import export_to_excel
    from flextool.process_inputs.read_self_describing_excel import read_self_describing_excel
    from flextool.process_inputs.write_self_describing_to_db import write_sheet_data_to_db

    url, scen = make_db(tmp_path_factory, alt="em_xlsx", base_chain=PLANT_CHAIN, values=[
        _INVESTS, ["unit", "coal_plant", "invest_method", b64("cumulative_limits", "str")],
        ["unit", "coal_plant", "cumulative_max_capacity", _EMPTY]],
        mutate=lambda data: data["parameter_values"].append(
            ["unit", "coal_plant", "cumulative_max_capacity", b64(800.0), "coal"]))
    folder = tmp_path_factory.mktemp("em_xlsx_book")
    book, back = folder / "model.xlsx", folder / "back.sqlite"
    export_to_excel(url, str(book))
    workbook = openpyxl.load_workbook(str(book), read_only=True)
    try:
        rows = [row for sheet in workbook.worksheets if sheet.title.startswith("unit")
                for row in sheet.iter_rows(values_only=True) if "em_xlsx" in row and "(empty)" in row]
    finally:
        workbook.close()
    assert [("coal_plant" in row) for row in rows] == [True], rows
    new_db(back)
    write_sheet_data_to_db(read_self_describing_excel(str(book), skip_sheets={"navigate", "version"}),
                           f"sqlite:///{back.as_posix()}", purge_first=True, keep_entities=True)
    with pytest.raises(FlexToolConfigError) as err:
        run(tmp_path_factory, f"sqlite:///{back.as_posix()}", scen)
    assert _missing("unit", "coal_plant", "cumulative_limits")[0] in str(err.value)
