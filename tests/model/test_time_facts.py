"""The time facts of the input checks (``_validators._time_facts.TimeFacts``) on a small input made by hand.

The scenario ``s`` has the alternatives ``base`` and ``high``; the alternative ``other`` is only in the database."""
from __future__ import annotations

import pytest

from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.input_data import WHOLE_PARAMETERS, ArrayValue, InputBuilder, InputData, MapValue, UnreadValue
from flextool.input_derivation._validators._time_facts import TimeFacts
from flextool.input_derivation._validators import validate_timeline_timestep_duration


def _map(entries: dict, name: str = "x") -> MapValue:
    return MapValue(name, "str", list(entries), list(entries.values()))


def _texts(*texts: str) -> ArrayValue:
    return ArrayValue("i", "str", list(texts))


def _input(own: list, other: list = (), entities: list = ()) -> InputData:
    """*entities*: ``(class, entity)`` of those that come first or have no value.  *own*: ``(class, parameter, entity, value)`` of the scenario; *other*: likewise, in ``other`` (whole database only)."""
    builder = InputBuilder(["base", "high", "other"], {"s": ["base", "high"]}, "s")
    for cls in ("model", "solve", "timeset", "timeline"):
        builder.add_class(cls, ())
        names = [name for of, name in entities if of == cls] + [row[2] for row in [*own, *other] if row[0] == cls]
        for entity in dict.fromkeys(names):
            builder.add_entity(cls, (entity,))
    for rows, alternative in ((own, "base"), (other, "other")):
        for cls, parameter, entity, value in rows:
            kind = {ArrayValue: "array", str: "str"}.get(type(value), "map")
            if alternative == "base":
                builder.add_value(cls, parameter, (entity,), alternative, value, kind)
            if (cls, parameter) in WHOLE_PARAMETERS:
                builder.add_whole_value(cls, parameter, (entity,), alternative, value, kind)
    return builder.build()


def test_several_timelines_and_a_period_of_another_alternative() -> None:
    facts = TimeFacts(_input(
        [("timeline", "timestep_duration", "hourly", _map({"t1": 1.0, "t2": 1.0})),
         ("timeline", "timestep_duration", "daily", _map({"d1": 24.0})),
         ("solve", "period_timeset", "run", _map({"p1": "ts"})),
         ("model", "periods_available", "m", _texts("p1", "p9"))],
        [("timeline", "timestep_duration", "hourly", _map({"t1": 3.0, "t4": 3.0})),
         ("solve", "realized_periods", "run", _texts("p5"))]))
    assert facts.timelines == {"hourly": ["t1", "t2"], "daily": ["d1"]}
    assert facts.timesteps == {"t1", "t2", "d1"}
    assert facts.database_timesteps == {"t1", "t2", "t4", "d1"}
    assert sorted(facts.database_timelines, key=lambda found: (found[0], found[1])) == [
        ("daily", "base", {"d1"}), ("hourly", "base", {"t1", "t2"}), ("hourly", "other", {"t1", "t4"})]
    assert facts.solve_periods == {"p1"}
    assert facts.defined_periods == {"p1", "p9"}        # periods_available too
    assert facts.database_periods == {"p1", "p9", "p5"}


@pytest.mark.parametrize("periods, expected", [
    # the periods of the solve: its period_timeset, else its period lists, else periods_available
    ([("solve", "period_timeset", "run", _map({"p1": "ts", "p2": "ts"})), ("solve", "invest_periods", "run", _texts("p3"))],
     {"p1", "p2"}),
    ([("solve", "invest_periods", "run", _texts("p3")), ("solve", "realized_periods", "run", _texts("p4"))], {"p3", "p4"}),
    ([("model", "periods_available", "m", _texts("p7"))], {"p7"}),
])
def test_branch_periods(periods, expected) -> None:
    """The branches ``up`` and ``down`` start in p1; each goes on through the periods of its solve."""
    branches = _map({"p1": _map({"up": _map({"t1": 0.5}), "down": _map({"t1": 0.5})})})
    facts = TimeFacts(_input([("solve", "stochastic_branches", "run", branches), *periods]))
    assert facts.branch_periods == {f"{period}_{branch}" for period in {"p1", *expected} for branch in ("up", "down")}
    assert facts.database_branch_periods == facts.branch_periods and facts.branch_periods <= facts.database_periods


def test_solves_that_run() -> None:
    """``model.solves`` lists ``run``, which contains ``inner``; ``spare`` runs nowhere, so its period is only defined."""
    facts = TimeFacts(_input(
        [("model", "solves", "m", _texts("run")), ("solve", "contains_solves", "run", _texts("inner")),
         ("solve", "period_timeset", "run", _map({"p1": "ts"})), ("solve", "invest_periods", "run", _texts("p1")),
         ("solve", "period_timeset", "inner", _map({"p1": "ts", "p2": "ts"})),
         ("solve", "period_timeset", "spare", _map({"p8": "ts"})), ("solve", "invest_periods", "spare", _texts("p8")),
         ("timeset", "timeset_duration", "ts", _map({"t1": 1.0}))]))
    assert facts.used_solves == ["run", "inner"]
    assert facts.used_solve_periods == {"p1", "p2"}
    assert facts.solves.invest_periods == {"run": {"p1"}}
    assert facts.solve_periods == {"p1", "p2", "p8"}


def test_names_in_values_of_another_scenario_that_are_not_read() -> None:
    """A map with something that no parameter takes in it, and a key twice, still names its periods; a value that does
    not decode names none."""
    holds_array = b'{"index_type": "str", "data": [["p5", {"type": "array", "value_type": "float", "data": [1.0]}]]}'
    facts = TimeFacts(_input([("solve", "period_timeset", "run", _map({"p1": "ts"}))], [
        ("solve", "years_represented", "run", UnreadValue(holds_array)),
        ("solve", "realized_invest_periods", "run", UnreadValue(b"{not json")),
        ("solve", "period_timeset", "run", MapValue("period", "str", ["p6", "p6"], ["a", "b"]))]))
    assert facts.database_periods == {"p1", "p5", "p6"} and facts.defined_periods == {"p1"}


def test_the_date_times_of_an_array_are_those_of_a_map() -> None:
    """The loader keeps an array of date-times unread; both texts are the period 1.1.2030, and a map key that is read has
    the form with a T."""
    array = b'{"value_type": "date_time", "data": ["2030-01-01 00:00:00", "2031-01-01T00:00:00", "soon"]}'
    unread_map = b'{"index_type": "date_time", "data": [["2032-01-01 00:00", {"type": "time_pattern", "data": {}}]]}'
    builder = InputBuilder(["base"], {"s": ["base"]}, "s")
    for cls, entity in (("model", "m"), ("solve", "run")):
        builder.add_class(cls, ())
        builder.add_entity(cls, (entity,))
    for cls, parameter, entity, stored, kind in (("model", "periods_available", "m", array, "array"),
                                                 ("solve", "period_timeset", "run", unread_map, "map")):
        for add in (builder.add_value, builder.add_whole_value):
            add(cls, parameter, (entity,), "base", UnreadValue(stored), kind)
    assert TimeFacts(builder.build()).defined_periods == {
        "2030-01-01T00:00:00", "2031-01-01T00:00:00", "soon", "2032-01-01T00:00:00"}


def test_the_timeline_of_a_solve_without_its_own_timesets_is_checked() -> None:
    """Solve s1 has a ``period_timeset`` (ts1 on tl1); s2 has none and takes ts2, the only timeset with a block
    (Rule 5b), on tl2.  tl2 has no durations: an error naming ts2 and s2."""
    data = _input(
        [("model", "solves", "m", _texts("s1", "s2")), ("solve", "period_timeset", "s1", _map({"p1": "ts1"})),
         ("solve", "realized_periods", "s1", _texts("p1")), ("solve", "realized_periods", "s2", _texts("p2")),
         ("timeset", "timeline", "ts1", "tl1"), ("timeset", "timeline", "ts2", "tl2"),
         ("timeset", "timeset_duration", "ts2", _map({"t1": 2.0})),
         ("timeline", "timestep_duration", "tl1", _map({"t1": 1.0, "t2": 1.0}))],
        entities=[("timeline", "tl1"), ("timeline", "tl2")])
    with pytest.raises(FlexToolConfigError) as err:
        validate_timeline_timestep_duration(data, TimeFacts(data))
    assert str(err.value) == (
        "timeline 'timestep_duration' is not set for: tl2 (timeset 'ts2' of solve 's2').  Every timeline a solve "
        "uses needs a Map(timestep -> duration_in_hours); without it all time-weighted quantities collapse to zero.")
