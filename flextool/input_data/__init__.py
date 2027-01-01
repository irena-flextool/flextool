"""The input of a run as FlexTool's own object, read once from its source.

* :func:`load_input` reads a Spine database (:mod:`flextool.input_data.spine`, with ``_time_series_maps`` the
  only module here that uses spinedb-api) or a nodal-db file (:mod:`flextool.input_data.nodal`, the only module that
  uses duckdb): the content of the file says which, and nothing else in FlexTool asks;
* :class:`InputData` and its parts are the object (:mod:`flextool.input_data._data`);
* :class:`InputBuilder` makes one, for a loader of another format or a test (:mod:`flextool.input_data._builder`);
* :class:`InputChange` makes a changed one that shares the values (:mod:`flextool.input_data._change`).
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any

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

if TYPE_CHECKING:
    from flextool.input_data._when_free import Wait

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
    "load_when_free",
    "entity_columns",
]


def load_input(source, scenario: str | None = None, *, time_limit: float | None = None, **options: Any) -> InputData:
    """:func:`flextool.input_data.spine.load_input`, for a nodal-db file :func:`flextool.input_data.nodal.load_input`, which
    takes the same options (spinedb-api or duckdb is imported by the call). *time_limit* holds for a nodal-db file
    only, whose own SQL need not end."""
    from flextool.source_kinds import is_nodal_file
    from flextool.sqlite_url import sqlite_file_path

    path = sqlite_file_path(source) if isinstance(source, (str, os.PathLike)) else None
    if path is not None and is_nodal_file(path):
        from flextool.input_data import nodal
        from flextool.input_data._request import filtered_scenario

        if isinstance(source, str):
            scenario = filtered_scenario(source, path.name, scenario, options.get("alternatives", "scenario"))
        return nodal.load_input(path, scenario, time_limit=time_limit, **options)
    from flextool.input_data import spine

    return spine.load_input(source, scenario, **options)


def load_when_free(source: str | os.PathLike[str], scenario: str | None = None, *, wait: float | Wait, **options: Any) -> InputData:
    """:func:`load_input` for a run, and for a tool that writes too (:mod:`flextool.input_writer`), with the waiting time and the
    words of its writes: a database that another program has locked is waited for *wait* seconds, the log says after half a minute
    which one, and at the end a ``FlexToolConfigError`` names it.  With a :class:`~flextool.input_data._when_free.Wait` a tool can
    also stop the wait."""
    from flextool.input_data import _when_free

    return _when_free.load_when_free(source, scenario, wait, options)
