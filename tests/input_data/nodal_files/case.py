"""The database behind ``case.duckdb.xz``, in the form that ``tests.db_utils.new_db`` takes.

It has every form of a value that a nodal-db file keeps: numbers, texts and truth values, nulls, series with and without
gaps, maps of up to three levels with keys out of order, number, date-time and text keys, arrays, and the values of
FlexTool's own parameters that the loader treats by name.  Two alternatives say different things of the same entity, and a
user has added classes and parameters.  The scenarios of these are no whole models; the two of ``models.py``, in the same
database so that FlexTool's schema (most of the file) is stored once, are."""

from __future__ import annotations

from spinedb_api import Array, DateTime, Map

from tests.input_data.nodal_files import models

STEPS = [f"t{step:04d}" for step in range(1, 25)]
STAMPS = [DateTime(f"2030-01-01T{hour:02d}:00:00") for hour in range(4)]
#: The values of ``farm`` ``b farm`` in the alternative ``low``.
FARM = {
    "plain": 3.5,
    "truth": True,
    "untruth": False,
    "text": "a text",
    "dated": Map(STAMPS, [1.0, 2.0, 3.0, 4.5], index_name="when"),
    "three": Map(["z", "a"], [Map(["p2", "p1"], [Map(["t2", "t10"], [1.0, 2.0]), Map(["t2", "t10"], [3.0, 4.0])]),
                              Map(["p2", "p1"], [Map(["t2", "t10"], [5.0, 6.0]), Map(["t2", "t10"], [7.0, 8.0])])]),
    "ragged": Map(["x", "y", "z"], [Map(["k1", "k2"], [1.0, 2.0]), Map(["k2", "k3"], [3.0, 4.0]), Map(["k9"], [5.0])]),
    "texts": Map(["b", "a"], ["one", "two"]),
    "truths": Map(["b", "a"], [True, False]),
    "load_named": Map(["low", "high"], [1.0, 2.0], index_name="load"),
    "numbers": Array([3.0, 1.0, 2.0]),
    "names": Array(["z", "a"]),
}


def rows() -> dict:
    values = [("farm", "b farm", name, value, "low") for name, value in FARM.items()]
    forms = {
        "alternatives": [("low", "the low one"), ("high", "")],
        "scenarios": [("up", False, "low, then high"), ("down", False, ""), ("low_only", False, ""), ("empty", False, "")],
        "scenario_alternatives": [("up", "low", "high"), ("up", "high", None), ("down", "high", "low"), ("down", "low", None),
                                  ("low_only", "low", None)],
        "entity_classes": [("farm", (), "a class of the user's own", None, True), ("sleeper", (), None, None, False),
                           ("farm__sleeper", ("farm", "sleeper"), None, None, True)],
        "entities": [("farm", "b farm", "described"), ("farm", "a_farm"), ("sleeper", "s1"), ("sleeper", "s2"),
                     ("farm__sleeper", ("b farm", "s1")), ("farm__sleeper", ("b farm", "s2")),
                     ("node", "west"), ("node", "east"), ("unit", "plant"), ("profile", "wind"), ("storage", "lake"),
                     ("timeline", "hours"), ("solve", "main"), ("upDown", "up", "Upward reserve direction"),
                     ("upDown", "down", "Downward reserve direction")],
        "entity_alternatives": [("sleeper", "s1", "low", True), ("sleeper", "s1", "high", False), ("sleeper", "s2", "low", True),
                                ("farm", "a_farm", "high", False), ("node", "west", "low", True), ("node", "east", "high", True),
                                ("unit", "plant", "low", True), ("storage", "lake", "high", True)],
        "parameter_value_lists": [("farm_kind", "one"), ("farm_kind", "two")],
        "parameter_definitions": [*(("farm", name, None, None, f"about {name}") for name in FARM),
                                  ("farm", "kind", "one", "farm_kind"), ("farm__sleeper", "both")],
        "parameter_values": [
            *values,
            ("farm", "b farm", "plain", None, "high"), ("farm", "a_farm", "plain", 1.0, "high"), ("farm", "a_farm", "kind", "two", "low"),
            ("farm__sleeper", ("b farm", "s1"), "both", 9.0, "low"), ("farm__sleeper", ("b farm", "s2"), "both", 8.0, "low"),
            ("node", "west", "inflow", Map(STEPS, [-float(step) for step in range(24)], index_name="t"), "low"),
            ("node", "west", "inflow", -7.0, "high"), ("node", "east", "inflow", -5.0, "high"),
            ("unit", "plant", "existing", 100.0, "low"), ("unit", "plant", "delay", Map([0.5, 2.0], [0.25, 0.75], index_name="delay_hours"), "low"),
            ("profile", "wind", "profile", Map(STEPS, [step / 24 for step in range(24)], index_name="t"), "low"),
            ("profile", "wind", "profile", None, "high"), ("storage", "lake", "number_of_existing_storages", None, "high"),
            ("timeline", "hours", "timestep_duration", Map(STEPS, [1.0] * 24, index_name="t"), "low"),
            ("solve", "main", "period_timeset", Map(["p2", "p1"], ["all", "all"], index_name="period"), "low"),
            ("solve", "main", "period_timeset", Map(["p3"], ["all"], index_name="period"), "high"),
            ("solve", "main", "realized_periods", Array(["p2", "p1"]), "low"),
        ],
    }
    whole = models.rows()
    return {section: [*forms.get(section, ()), *whole.get(section, ())] for section in {**forms, **whole}}
