"""The input of a run as FlexTool's own object, read once from its source.

* :func:`load_input` reads a Spine database (:mod:`flextool.input_data.spine`, with ``_time_series_maps`` the
  only module here that uses spinedb-api);
* :class:`InputData` and its parts are the object (:mod:`flextool.input_data._data`);
* :class:`InputBuilder` makes one, for a loader of another format or a test (:mod:`flextool.input_data._builder`);
* :class:`InputChange` makes a changed one that shares the values (:mod:`flextool.input_data._change`).
"""

from __future__ import annotations

from typing import Any

from flextool.input_data._builder import WHOLE_PARAMETERS, InputBuilder
from flextool.input_data._change import InputChange
from flextool.input_data._data import (
    NUMBER,
    TIME_SERIES,
    ArrayValue,
    ClassInfo,
    Definition,
    InputData,
    KeyLevel,
    KeyList,
    MapValue,
    MapView,
    ParameterGroup,
    SharedRows,
    SourceDetails,
    StoredValue,
    UnreadValue,
    ValueTable,
    WholeDatabase,
    entity_columns,
)

__all__ = [
    "NUMBER",
    "TIME_SERIES",
    "WHOLE_PARAMETERS",
    "ArrayValue",
    "ClassInfo",
    "Definition",
    "InputBuilder",
    "InputChange",
    "InputData",
    "KeyLevel",
    "KeyList",
    "MapValue",
    "MapView",
    "ParameterGroup",
    "SharedRows",
    "SourceDetails",
    "StoredValue",
    "UnreadValue",
    "ValueTable",
    "WholeDatabase",
    "load_input",
    "entity_columns",
]


def load_input(source, scenario: str | None = None, **options: Any) -> InputData:
    """:func:`flextool.input_data.spine.load_input` (spinedb-api is imported by the call)."""
    from flextool.input_data import spine

    return spine.load_input(source, scenario, **options)
