"""Helpers for building parameter values for FlexTool model data.

A map is a MapValue and an array an ArrayValue of flextool.input_data. Two output modes:
- The values themselves for the writer of input data (changes_of_model_data)
- Base64-encoded JSON for writing importable JSON files
"""

import base64
from collections.abc import Collection, Mapping
from typing import Any

from flextool.input_data import ArrayValue, MapValue
from flextool.input_writer import AddAlternative, AddEntity, AddToScenario, Change, SetActivity, SetScenario, SetValue
from flextool.input_writer.spine import stored_form


def make_map(
    keys: list[str], values: list[float | str], index_name: str | None = None
) -> MapValue:
    """Build a map with text keys and one level."""
    return MapValue(index_name or "x", "str", keys, values)


def make_array(values: list[str], index_name: str | None = None) -> ArrayValue:
    """Build an array of texts."""
    return ArrayValue(index_name or "i", "str", values)


def make_time_series(
    timestep_values: list[float], num_timesteps: int | None = None
) -> MapValue:
    """Build a time series map with t0001..tNNNN keys."""
    n = num_timesteps or len(timestep_values)
    keys = [f"t{i+1:04d}" for i in range(n)]
    return make_map(keys, list(timestep_values[:n]))


def param_value(
    entity_class: str,
    entity_name: str | list[str],
    parameter: str,
    value: Any,
    alternative: str,
) -> list:
    """Build a single parameter_values entry with raw Python value."""
    return [entity_class, entity_name, parameter, value, alternative]


def encode_for_json(value: Any) -> list:
    """Encode a value to [base64_string, type_string] for JSON file output."""
    (db_value, db_type), _ = stored_form(value)
    b64 = base64.b64encode(db_value).decode("utf-8")
    return [b64, db_type]


def changes_of_model_data(data: dict, stacks: Mapping[str, tuple[str, ...]], alternatives: Collection[str]) -> list[Change]:
    """The model *data* as changes for the writer of input data.  A scenario of *stacks* (the scenarios that the database has) keeps
    its other alternatives and their order, and an alternative of *alternatives* (those that it has) its description."""
    def byname(name: str | list[str]) -> tuple[str, ...]:
        return (name,) if isinstance(name, str) else tuple(name)

    changes: list[Change] = [AddAlternative(name, None if name in alternatives else description)
                             for name, description in data["alternatives"]]
    changes += [AddEntity(cls, byname(name)) for cls, name, _description in data["entities"]]
    changes += [SetActivity(cls, byname(name), alternative, active) for cls, name, alternative, active in data["entity_alternatives"]]
    changes += [SetValue(cls, byname(name), parameter, alternative, value)
                for cls, name, parameter, value, alternative in data["parameter_values"]]
    changes += [SetScenario(name, (), description) for name, _active, description in data["scenarios"] if name not in stacks]
    changes += [AddToScenario(scenario, alternative) for scenario, alternative, _before in data["scenario_alternatives"]]
    return changes


def model_data_to_json_serializable(data: dict) -> dict:
    """Convert model data with raw Python values to JSON-serializable format.

    Encodes all parameter values from raw objects (MapValue, ArrayValue, float, str)
    to [base64, type] tuples suitable for JSON output.
    """
    result = dict(data)
    if "parameter_values" in result:
        encoded_pvs = []
        for pv in result["parameter_values"]:
            entity_class, entity_name, param, value, alt = pv
            encoded = encode_for_json(value)
            encoded_pvs.append([entity_class, entity_name, param, encoded, alt])
        result["parameter_values"] = encoded_pvs
    return result
