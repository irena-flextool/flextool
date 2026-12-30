"""The value readers that the input checks share (``_validators._common``) on a small input made by hand."""
from __future__ import annotations

import pytest

from flextool.input_data import ArrayValue, InputBuilder, InputChange, InputData, MapValue
from flextool.input_derivation._validators._common import (
    chosen,
    first_bad,
    keyed_numbers,
    nodes_by_unit,
    numbers_of,
    own_name,
    own_values,
    texts,
    with_default,
    with_value,
)


def _map(entries: dict, key_type: str = "str") -> MapValue:
    return MapValue("x", key_type, list(entries), list(entries.values()))


def _input(cls: str, parameter: str, values: dict, more: tuple[str, ...] = ()) -> InputData:
    """The *values* ``{entity: value}`` of one parameter, the last one in alternative ``high``; the entities *more* have
    none."""
    builder = InputBuilder(["base", "high"], {"s": ["base", "high"]}, "s")
    builder.add_class(cls, ())
    for entity in (*values, *more):
        builder.add_entity(cls, (entity,))
    for entity, value in values.items():
        kind = {ArrayValue: "array", str: "str", bool: "bool", MapValue: "map", type(None): None}.get(type(value), "float")
        builder.add_value(cls, parameter, (entity,), "high" if entity == list(values)[-1] else "base", value, kind)
    return builder.build()


def _negative(table) -> dict[str, tuple]:
    return {hit.entity[0]: (hit.alternative, hit.key, hit.number) for hit in first_bad(table, lambda v: v < 0.0)}


#: ``{case: (its value, the key and the number of the first negative one)}``.
NUMBERS = {
    "constant": (-1.0, (None, -1.0)),
    "fine": (2.0, None),
    "period_map": (_map({"p1": 1.0, "p2": -2.0, "p3": -3.0}), ("p2", -2.0)),
    "nested": (_map({"p1": _map({"t1": 0.0, "t2": 1.0}), "p2": _map({"t1": 5.0, "t2": -4.0})}), ("p2, t2", -4.0)),
    "one_deep_branch": (_map({"p1": 1.0, "p2": _map({"t1": -6.0})}), ("p2, t1", -6.0)),
    "a_null_and_an_empty_map_before": (_map({"p1": None, "p2": _map({}), "p3": -7.0}), ("p3", -7.0)),
    "a_text_before": (_map({"p1": "text", "p2": -8.0}), ("p2", -8.0)),
    "number_keys": (_map({1.0: 1.0, 2.5: -9.0}, "float"), ("2.5", -9.0)),
    "array": (ArrayValue("i", "float", [0.0, 1.0, -5.0]), ("2", -5.0)),
    "only_texts": (_map({"p1": "a", "p2": "b"}), None),
    "text": ("a", None),
    "yes": (True, None),
    "null": (None, None),
    "empty": (_map({}), None),
    "last": (-0.5, (None, -0.5)),
}


def test_the_first_bad_number_of_each_value_and_its_key() -> None:
    data = _input("unit", "existing", {case: value for case, (value, _) in NUMBERS.items()})
    assert _negative(data.values("unit", "existing")) == {
        case: ("high" if case == "last" else "base", *hit) for case, (_, hit) in NUMBERS.items() if hit is not None}


def test_what_is_no_number_is_no_hit_even_when_every_number_is_bad() -> None:
    """How a limit is found to be given: any number at all."""
    data = _input("unit", "existing", {case: value for case, (value, _) in NUMBERS.items()})
    assert ({hit.entity[0] for hit in first_bad(data.values("unit", "existing"), lambda v: v == v)}
            == set(NUMBERS) - {"only_texts", "text", "yes", "null", "empty"})


def test_values_that_a_step_of_the_engine_moved_or_made() -> None:
    """The moved value keeps its alternative and its keys; the made one has no alternative."""
    data = _input("unit", "existing", {"a": 1.0, "b": _map({"p1": 1.0, "p2": -2.0})})
    change = InputChange(data)
    change.add_entity("connection", ("moved",))
    change.add_entity("connection", ("made",))
    change.share_value("connection", "existing", ("moved",), data.values("unit", "existing"), 1)
    change.add_value("connection", "existing", ("made",), -3.0)
    assert _negative(change.build().values("connection", "existing")) == {"moved": ("high", "p2", -2.0),
                                                                          "made": (None, None, -3.0)}


def test_a_null_is_no_value_and_an_empty_map_is_one() -> None:
    data = _input("unit", "existing", {"number": 1.0, "null": None, "empty": _map({})}, more=("without",))
    assert with_value(data.values("unit", "existing")) == {("number",), ("empty",)}


def test_a_method_is_the_value_or_the_default() -> None:
    """The schema's default of ``invest_method`` is ``not_allowed``; a null leaves the default."""
    data = _input("unit", "invest_method", {"a": "invest_total", "b": None}, more=("c",))
    assert texts(data.values("unit", "invest_method")) == {("a",): "invest_total"}
    assert chosen(data, "unit", "invest_method") == {"a": ("invest_total", False), "b": ("not_allowed", True),
                                                     "c": ("not_allowed", True)}


def test_a_storage_has_its_own_parameter_names() -> None:
    assert (own_name("storage", "existing"), own_name("unit", "existing")) == ("number_of_existing_storages", "existing")
    data = _input("storage", "number_of_existing_storages", {"s": -1.0})
    assert _negative(own_values(data, "storage", "existing")) == {"s": ("high", None, -1.0)}


@pytest.mark.parametrize("value, numbers", [
    (5.0, {"": 5.0}),
    (_map({"p1": 1.0, "p2": 2.0}), {"p1": 1.0, "p2": 2.0}),
    (_map({}), {}),
    (_map({"p1": 1.0, "p2": None}), None),
    (_map({"p1": _map({"t1": 1.0})}), None),
    ("a", None),
    (True, None),
])
def test_the_numbers_of_a_period_map(value, numbers) -> None:
    assert keyed_numbers(value) == numbers


def test_the_numbers_of_each_value() -> None:
    """Every number in the order of the keys; a text, a yes, a null and an empty map are none, and a value with none is left out."""
    data = _input("unit", "existing", {case: value for case, (value, _) in NUMBERS.items()})
    assert {entity: numbers for (entity,), numbers in numbers_of(data.values("unit", "existing")).items()} == {
        "constant": [-1.0], "fine": [2.0], "period_map": [1.0, -2.0, -3.0], "nested": [0.0, 1.0, 5.0, -4.0],
        "one_deep_branch": [1.0, -6.0], "a_null_and_an_empty_map_before": [-7.0], "a_text_before": [-8.0],
        "number_keys": [1.0, -9.0], "array": [0.0, 1.0, -5.0], "last": [-0.5]}
    assert numbers_of(data.values("unit", "virtual_unitsize")) == {}


def test_the_numbers_of_a_value_that_two_inputs_share() -> None:
    data = _input("unit", "existing", {"a": 1.0, "b": _map({"p1": 2.0, "p2": 3.0})})
    change = InputChange(data)
    change.share_value("unit", "virtual_unitsize", ("a",), data.values("unit", "existing"), 1)
    assert numbers_of(change.build().values("unit", "virtual_unitsize")) == {("a",): [2.0, 3.0]}


def test_a_method_or_its_default() -> None:
    data = _input("unit", "startup_method", {"a": "linear", "b": None}, more=("c",))
    assert with_default(data, "unit", "startup_method") == {("a",): "linear", ("b",): "no_startup", ("c",): "no_startup"}
    # minimum_time_method has no default
    assert with_default(data, "unit", "minimum_time_method") == {}


def test_the_nodes_of_each_unit_keep_their_order() -> None:
    builder = InputBuilder(["base"], {"s": ["base"]}, "s")
    for cls, names in (("unit", "vu"), ("node", "nab")):
        builder.add_class(cls, ())
        for name in names:
            builder.add_entity(cls, (name,))
    builder.add_class("unit__outputNode", ("unit", "node"))
    for arc in (("v", "n"), ("u", "b"), ("v", "a"), ("u", "a")):
        builder.add_entity("unit__outputNode", arc)
    data = builder.build()
    assert nodes_by_unit(data, "unit__outputNode") == {"v": ["n", "a"], "u": ["b", "a"]}
    assert nodes_by_unit(data, "unit__inputNode") == {}
