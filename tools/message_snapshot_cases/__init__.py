"""The cases of ``tools/message_snapshot.py``: which input, which scenario.

* ``<json>.<scenario>``: every scenario of the committed test and example databases (``tests/fixtures/*.json``,
  ``flextool/schemas/canonical_databases/*.json``).
* ``lp.<fixture>``: the fixtures of ``tools/lp_snapshot.py`` that a patch changes.
* ``err.<name>``: the error corpus, ``*.json`` of this folder.  Each case is a few rows on top of a fixture that give
  a warning, a note or an error.  Its keys:

  ``name``, ``from`` (the test it was taken from, or what it is for), ``fast`` (part of the fast subset);
  ``base``: the fixture (a file name of ``tests/fixtures`` or ``canonical_databases``), ``""`` the shipped schema with
  every extension, or ``"core"`` without any;
  ``chain``: the alternatives of the case's scenario, the lowest rank first;
  ``rows``: ``[class, entity, parameter, value, alternative]``, an entity as a name or a list of names.  The
  alternative may be left out: the last of the chain;
  ``remove``: ``[class, entity, parameter, alternative]`` of values the fixture has and the case has not;
  ``remove_entities``: ``[class, entity]`` likewise;
  ``run``: the scenario name given to the run, when it is not the case's;
  ``sql``: statements run on the finished file, for what the Spine library does not write;
  any section of ``spinedb_api.import_data`` as it is (``entities``, ``entity_alternatives``, ``alternatives``,
  ``parameter_definitions``, ...); ``alternatives`` that the chain or a row names need no row of their own.
  Values are plain: a number, a text, true / false, null, or ``{"type": T, "value": the stored JSON}`` for a map, an
  array, a time series and any other stored form.  A map with ``"steps": "t0001..t0048"`` has these keys, and its
  ``data`` is one value for all of them or the list of their values.

``accepted.toml`` holds the accepted differences, ``not_reached.toml`` the reasons of the tally.
"""
from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

from lp_snapshot_fixtures import FIXTURES, Fixture
from lp_snapshot_fixtures._common import CANONICAL_PREFIX, REPO

HERE = Path(__file__).resolve().parent
ACCEPTED_FILE = HERE / "accepted.toml"
NOT_REACHED_FILE = HERE / "not_reached.toml"
FIXTURE_PREFIX = "tests/fixtures/"

#: The bases that are no JSON file: the shipped schema, and its core classes and parameters only.
SCHEMA_BASES = ("", "core")
#: The keys of an error case that are no section of ``import_data``.
_OWN_KEYS = {"name", "from", "fast", "base", "chain", "rows", "remove", "remove_entities", "run", "sql"}


@dataclass(frozen=True)
class Case:
    """One input and scenario.  *json*: the repository path of the base data (or one of :data:`SCHEMA_BASES`); *patch*: a
    patch of ``lp_snapshot_fixtures``; *rows*: the definition of an error case."""

    name: str
    json: str
    scenario: str
    patch: str = "none"
    rows: dict = field(default_factory=dict, hash=False)
    fast: bool = False


def _json_path(base: str) -> str:
    if base in SCHEMA_BASES:
        return base
    return next(prefix + base for prefix in (FIXTURE_PREFIX, CANONICAL_PREFIX) if (REPO / (prefix + base)).is_file())


def _scenario_cases() -> list[Case]:
    out = []
    for prefix in (FIXTURE_PREFIX, CANONICAL_PREFIX):
        for path in sorted((REPO / prefix).glob("*.json")):
            scenarios = json.loads(path.read_text(encoding="utf-8")).get("scenarios", [])
            for row in scenarios:
                name = row if isinstance(row, str) else row[0]
                out.append(Case(f"{path.stem}.{name}", prefix + path.name, name))
    return out


def _lp_cases() -> list[Case]:
    return [Case(f"lp.{fx.name}", fx.json, fx.scenario, fx.patch) for fx in FIXTURES if fx.patch != "none"]


def error_case(row: dict) -> Case:
    return Case(f"err.{row['name']}", _json_path(row["base"]), row.get("run", row["name"]), rows=row, fast=bool(row.get("fast")))


def _error_cases() -> list[Case]:
    return [error_case(row) for path in sorted(HERE.glob("*.json"))
            for row in json.loads(path.read_text(encoding="utf-8"))]


def all_cases() -> list[Case]:
    """Every case, in a fixed order; raises when two of them would share a folder."""
    cases = _scenario_cases() + _lp_cases() + _error_cases()
    seen: dict[str, str] = {}
    for case in cases:
        other = seen.setdefault(case.name.lower(), case.name)
        if other is not case.name:
            raise ValueError(f"two cases named {case.name!r} / {other!r}")
    return cases


def lp_fixture(case: Case) -> Fixture:
    return Fixture(case.name, case.json, case.scenario, case.patch)


def _with_steps(stored):
    """The stored JSON *stored* with the keys of its ``steps`` written out, at any level."""
    if not isinstance(stored, dict) or "data" not in stored:
        return stored
    rest = {key: value for key, value in stored.items() if key not in ("steps", "data")}
    data = stored["data"]
    if "steps" not in stored:
        if isinstance(data, list):
            data = [[row[0], _with_steps(row[1])] if isinstance(row, list) and len(row) == 2 else row for row in data]
        return {**rest, "data": data}
    first, last = stored["steps"].split("..")
    digits = len(first) - len(first.rstrip("0123456789"))
    start, end = int(first[-digits:]), int(last[-digits:])
    names = [f"{first[:-digits]}{i:0{digits}d}" for i in range(start, end + 1)]
    values = data if isinstance(data, list) else [data] * len(names)
    return {**rest, "data": [list(pair) for pair in zip(names, values, strict=True)]}


def _stored(value) -> tuple[bytes | None, str | None]:
    """A plain value of a case as Spine stores it: ``(JSON bytes, type)``."""
    if isinstance(value, dict):
        return json.dumps(_with_steps(value["value"])).encode(), value["type"]
    if value is None:
        return b"null", None
    kind = "bool" if isinstance(value, bool) else "str" if isinstance(value, str) else "float"
    return json.dumps(float(value) if kind == "float" else value).encode(), kind


def _byname(entity) -> tuple[str, ...]:
    return (entity,) if isinstance(entity, str) else tuple(entity)


def write_error_case(path: Path, rows: dict) -> None:
    """Put the rows of an error case into the database file *path*, a copy of its base."""
    from flextool.update_flextool.db_handle import open_database_mapping

    with open_database_mapping(f"sqlite:///{path.resolve().as_posix()}") as db:
        _write_rows(db, rows)
    if rows.get("sql"):
        con = sqlite3.connect(path)
        try:
            for statement in rows["sql"]:
                if con.execute(statement).rowcount < 1:
                    raise RuntimeError(f"{rows['name']}: {statement!r} changed nothing")
            con.commit()
        finally:
            con.close()


def _write_rows(db, rows: dict) -> None:
    from spinedb_api import import_data, to_database

    name, chain = rows["name"], rows["chain"]
    for cls, entity, parameter, alternative in rows.get("remove", ()):
        db.parameter_value(entity_class_name=cls, entity_byname=_byname(entity), parameter_definition_name=parameter,
                           alternative_name=alternative).remove()
    for cls, entity in rows.get("remove_entities", ()):
        for found in db.find_entities(entity_class_name=cls, entity_byname=_byname(entity)):
            found.remove()      # none when it went with an element removed before it
    values = [(*row, chain[-1]) if len(row) == 4 else tuple(row) for row in rows.get("rows", ())]
    sections = {key: value for key, value in rows.items() if key not in _OWN_KEYS}
    have = {item["name"] for item in db.get_items("alternative")}
    named = [*chain, *(alternative for *_row, alternative in values)]
    new = [a for a in dict.fromkeys(named) if a not in have]
    sections["alternatives"] = [*sections.get("alternatives", ()), *new]
    sections["scenarios"] = [*sections.get("scenarios", ()), (name, True, "")]
    sections["scenario_alternatives"] = [*sections.get("scenario_alternatives", ()),
                                         *((name, a, after) for a, after in zip(chain, [*chain[1:], None]))]

    def unparse(value):
        return value if isinstance(value, tuple) else to_database(value)

    # a value replaces the stored one as a whole (import_data merges maps by default)
    _count, errors = import_data(db, unparse_value=unparse, on_conflict="replace", **sections, parameter_values=[
        (cls, _byname(entity), parameter, _stored(value), alternative)
        for cls, entity, parameter, value, alternative in values])
    if errors:
        raise RuntimeError(f"{name}: {errors[:5]}")
    db.commit_session(name)
