"""Shared helpers for the migration rerun tests: restamp a database, stop a migration after a commit, compare two
databases item by item, build the v75b seed and the seed data of the clean chains (``conftest.py``); patch a name in
the migration package."""
from __future__ import annotations

import contextlib
import importlib
import io
import json
import logging
import os
import pkgutil
import shutil
from collections.abc import Iterator
from pathlib import Path

from spinedb_api import DatabaseMapping, from_database, import_data, to_database

from flextool._resources import package_data_path
from flextool.update_flextool.db_migration import ALREADY_APPLIED_PREFIX, migrate_database
from flextool.update_flextool.db_handle import open_database_mapping
from flextool.update_flextool.fixture_schema import unpack_value
from flextool.update_flextool.initialize_database import initialize_database

#: The bundled pre-v26 templates (the v2 and v25 seeds).
TEMPLATES = package_data_path("schemas/pre_v26")
#: The data of the v75 seed: alternatives, scenarios, entities and values of a two-period stochastic model (its
#: definitions are not those of a migrated v75 database: only the data sections are read).
V75_SEED_DATA = Path(__file__).parent / "data" / "v75_seed_stoch_two_period.json"


def patch_migration(monkeypatch, name: str, value) -> None:
    """``monkeypatch.setattr`` of *name* in every module of the ``db_migration`` package that binds it.  A module
    calls a helper of another module by the name it imported, so patching one module would miss the other callers."""
    from flextool.update_flextool import db_migration

    modules = [db_migration] + [importlib.import_module(f"{db_migration.__name__}.{info.name}")
                                for info in pkgutil.iter_modules(db_migration.__path__) if info.name != "__main__"]
    bound = [module for module in modules if name in vars(module)]
    assert bound, f"no module of {db_migration.__name__} binds {name}"
    for module in bound:
        monkeypatch.setattr(module, name, value)


class Kill(BaseException):
    """A hard kill right after a commit: nothing after it runs (not an ``Exception``, like a ``KeyboardInterrupt``)."""


def url_of(path: Path) -> str:
    return "sqlite:///" + str(Path(path).resolve())


def quiet(fn, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args, **kwargs)


def migrate(path: Path, up_to: int | None = None) -> None:
    """Migrate the file *path* (no backup copy: a :class:`Kill` must leave the file as the kill left it)."""
    quiet(migrate_database, url_of(path), up_to=up_to, backup=False)


def copy_db(source: Path, target: Path) -> Path:
    shutil.copyfile(source, target)
    return target


def at_version(tmp_path_factory, version: int) -> Path:
    """An empty database with the schema of data version *version*, to copy and never to change: the bundled v25 template
    upgraded that far (about 14 s to 82).  Built once per run, by the worker that asks first (two that ask at once both build
    it), from the nearest lower version that is there."""
    own = tmp_path_factory.getbasetemp()
    folder = (own.parent if "PYTEST_XDIST_WORKER" in os.environ else own) / "at_version"
    folder.mkdir(exist_ok=True)
    path = folder / f"v{version}.sqlite"
    if not path.exists():
        building = own / f"building_v{version}.sqlite"
        lower = [v for v in (int(p.stem[1:]) for p in folder.glob("v*.sqlite")) if v < version]
        if lower:
            copy_db(folder / f"v{max(lower)}.sqlite", building)
        else:
            quiet(initialize_database, str(TEMPLATES / "flextool_template_v25.json"), str(building))
        migrate(building, up_to=version)
        with contextlib.suppress(OSError):          # Windows: another worker's file is there, and may be open
            building.replace(path)
    return path


def restamp(db, version: int) -> None:
    """Set ``model.version`` of the open *db* to *version* in its session (the caller commits)."""
    pdef = db.get_item("parameter_definition", entity_class_name="model", name="version")
    val, typ = to_database(float(version))
    db.update_parameter_definition(id=pdef["id"], default_value=val, default_type=typ)


def upgrade_from_89(url: str, former: dict) -> None:
    """The current database at *url* as one of FlexTool 4.8.1 whose definitions *former* ``{(class, parameter): default}``
    had those defaults, upgraded."""
    with open_database_mapping(url) as db:
        for (cls, parameter), default in former.items():
            raw, kind = to_database(default) if default is not None else (None, None)
            pdef = db.get_item("parameter_definition", entity_class_name=cls, name=parameter)
            db.update_parameter_definition(id=pdef["id"], default_value=raw, default_type=kind)
        restamp(db, 89)
        db.commit_session("a database of FlexTool 4.8.1")
    migrate(Path(url.removeprefix("sqlite:///")))


def restamp_file(path: Path, version: int) -> None:
    with open_database_mapping(url_of(path)) as db:
        restamp(db, version)
        db.commit_session(f"restamp {version}")


def version_of(path: Path) -> float:
    with open_database_mapping(url_of(path)) as db:
        pdef = db.get_item("parameter_definition", entity_class_name="model", name="version")
        return from_database(pdef["default_value"], pdef["default_type"])


@contextlib.contextmanager
def kill_after_commit(n: int | None) -> Iterator[list[str]]:
    """Record the commits of every ``DatabaseMapping`` while inside; raise :class:`Kill` right after the *n*-th
    (``None``: never).  Yields the list of their messages."""
    real = DatabaseMapping.commit_session
    messages: list[str] = []

    def counting(self, *args, **kwargs):
        result = real(self, *args, **kwargs)
        messages.append(args[0] if args else kwargs.get("comment", ""))
        if n is not None and len(messages) == n:
            raise Kill()
        return result

    DatabaseMapping.commit_session = counting
    try:
        yield messages
    finally:
        DatabaseMapping.commit_session = real


@contextlib.contextmanager
def already_applied_records() -> Iterator[list[str]]:
    """Collect the messages of the ``_already_applied`` records logged while inside."""
    messages: list[str] = []

    class _Handler(logging.Handler):
        def emit(self, record):
            message = record.getMessage()
            if message.startswith(ALREADY_APPLIED_PREFIX):
                messages.append(message)

    handler = _Handler(logging.INFO)
    root = logging.getLogger()
    level = root.level
    root.addHandler(handler)
    root.setLevel(min(level, logging.INFO) if level else logging.INFO)
    try:
        yield messages
    finally:
        root.removeHandler(handler)
        root.setLevel(level)


def commit_messages(path: Path, up_to: int) -> list[str]:
    """The messages of the commits migrating a copy of *path* to *up_to* makes (the last one is the version
    commit)."""
    probe = copy_db(path, path.with_name("probe.sqlite"))
    with kill_after_commit(None) as messages:
        migrate(probe, up_to=up_to)
    probe.unlink()
    return messages


def kill_and_rerun(clean: dict, k: int, j: int, work: Path) -> list:
    """Run step k on clean k-1, kill it right after its j-th commit, migrate to k again: the differences from clean
    k (an error as one entry)."""
    path = copy_db(clean[k - 1], work / f"k{k}_j{j}.sqlite")
    try:
        try:
            with kill_after_commit(j):
                migrate(path, up_to=k)
            return [("not killed", j)]
        except Kill:
            pass
        if version_of(path) != k - 1:
            return [("stamp after the kill", version_of(path))]
        migrate(path, up_to=k)
        return diff(snapshot(clean[k]), snapshot(path))
    except Exception as exc:  # noqa: BLE001 - reported as the case's result
        return [("error", f"{type(exc).__name__}: {exc}")]
    finally:
        path.unlink(missing_ok=True)


def import_v75_seed_data(path: Path) -> None:
    """Add the data sections of :data:`V75_SEED_DATA` to the database file *path* (its schema at 75)."""
    with open(V75_SEED_DATA, encoding="utf-8") as f:
        data = json.load(f)
    with open_database_mapping(url_of(path)) as db:
        _, errors = import_data(db, unparse_value=unpack_value, **{key: data[key] for key in (
            "alternatives", "scenarios", "scenario_alternatives", "entities", "entity_alternatives",
            "parameter_values")})
        if errors:
            raise ValueError(f"v75 seed data: {errors[:3]}")
        db.commit_session("v75 seed data")


def build_v75b(path: Path) -> Path:
    """The v75b seed at *path*: the v2 template migrated to 75 (a real v75 schema), an empty ``Base`` (as a new
    SpineDB database has) and the data of the v75 seed."""
    quiet(initialize_database, str(TEMPLATES / "flextool_template_v2.json"), str(path))
    migrate(path, up_to=75)
    with open_database_mapping(url_of(path)) as db:
        db.add_alternative(name="Base")
        db.commit_session("Base")
    import_v75_seed_data(path)
    return path


_V75B: dict[Path, Path] = {}


def v75b_url(tmp_path_factory, target: Path) -> str:
    """The URL of a copy at *target* of the v75b seed, built once per session (about 14 s) in a folder of
    *tmp_path_factory*."""
    base = tmp_path_factory.getbasetemp()
    if base not in _V75B:
        _V75B[base] = build_v75b(tmp_path_factory.mktemp("v75b") / "v75b.sqlite")
    return url_of(copy_db(_V75B[base], target))


def _value(val, typ) -> str:
    parsed = from_database(val, typ)
    if hasattr(parsed, "to_dict"):
        return json.dumps(parsed.to_dict(), sort_keys=True, default=str)
    return repr(parsed)


def snapshot(path: Path) -> dict:
    """Everything a migration changes, keyed by name (not id), for :func:`diff`."""
    with open_database_mapping(url_of(path)) as db:
        lists: dict = {}
        for x in db.get_items("list_value"):
            lists.setdefault(x["parameter_value_list_name"], []).append((x["index"], _value(x["value"], x["type"])))
        return {
            "definitions": {(d["entity_class_name"], d["name"]): (
                tuple(d["parameter_type_list"] or ()), _value(d["default_value"], d["default_type"]),
                d["parameter_value_list_name"], d["description"], d["parameter_group_name"])
                for d in db.get_items("parameter_definition")},
            "values": {(v["entity_class_name"], tuple(v["entity_byname"]), v["parameter_definition_name"],
                        v["alternative_name"]): _value(v["value"], v["type"]) for v in db.get_items("parameter_value")},
            "list_values": {name: tuple(sorted(members)) for name, members in lists.items()},
            "lists": sorted(x["name"] for x in db.get_items("parameter_value_list")),
            "classes": {c["name"]: (tuple(c["dimension_name_list"]), c["description"], c["active_by_default"])
                        for c in db.get_items("entity_class")},
            "entities": sorted((e["entity_class_name"], tuple(e["entity_byname"])) for e in db.get_items("entity")),
            "entity_alternatives": sorted((e["entity_class_name"], tuple(e["entity_byname"]), e["alternative_name"],
                                           e["active"]) for e in db.get_items("entity_alternative")),
            "alternatives": sorted(a["name"] for a in db.get_items("alternative")),
            "scenario_alternatives": sorted((a["scenario_name"], a["alternative_name"], a["rank"])
                                            for a in db.get_items("scenario_alternative")),
            "parameter_groups": sorted((g["name"], g["color"], g["priority"]) for g in db.get_items("parameter_group")),
            "metadata": sorted((m["name"], m["value"]) for m in db.get_items("metadata")),
        }


def diff(expected: dict, actual: dict) -> list[tuple]:
    """``(part, key, expected, actual)`` for every item where the two :func:`snapshot` results differ."""
    out = []
    for part, a in expected.items():
        b = actual[part]
        if a == b:
            continue
        if isinstance(a, dict):
            for key in sorted(set(a) | set(b), key=repr):
                if a.get(key, "<absent>") != b.get(key, "<absent>"):
                    out.append((part, key, a.get(key, "<absent>"), b.get(key, "<absent>")))
        else:
            out += [(part, key, "present", "<absent>") for key in sorted(set(a) - set(b), key=repr)]
            out += [(part, key, "<absent>", "present") for key in sorted(set(b) - set(a), key=repr)]
    return out


#: The last content a migration by FlexTool 4.6.0 or older could commit under an older stamp: data version 82
#: (4.6.0).  From 4.6.1 each step's commit carries the previous step's stamp, so content above 82 lags its stamp by
#: at most one step (``SELF_RERUN_STEPS``, the kill tests); content 83 or later under a stamp further behind is a
#: state no kill can produce, and the legacy cases and the restamp grid stop at 82.
LEGACY_LAST_CONTENT = 82


def seed_data(path: Path, *, base: bool) -> None:
    """A unit between two nodes, a connection, a group, a reserve, a profile and a commodity, their relations, and a
    few values in alternative ``a1`` (``coefficient`` 0.5 in, 2.0 out); with *base*, also a ``Base`` alternative."""
    with open_database_mapping(url_of(path)) as db:
        db.add_alternative(name="a1")
        if base:
            db.add_alternative(name="Base")
        classes = {c["name"] for c in db.get_items("entity_class")}

        def entity(cls, *names):
            if cls not in classes:
                return
            if len(names) == 1:
                db.add_entity(entity_class_name=cls, name=names[0])
            else:
                db.add_entity(entity_class_name=cls, element_name_list=names)

        for cls, name in [("unit", "u1"), ("node", "n_in"), ("node", "n_out"), ("connection", "c1"), ("group", "g1"),
                          ("reserve", "r1"), ("profile", "p1"), ("commodity", "fuel")]:
            entity(cls, name)
        if "upDown" in classes and not db.get_item("entity", entity_class_name="upDown", name="up"):
            entity("upDown", "up")
        for cls, names in [("unit__inputNode", ("u1", "n_in")), ("unit__outputNode", ("u1", "n_out")),
                           ("connection__node__node", ("c1", "n_in", "n_out")),
                           ("reserve__upDown__group", ("r1", "up", "g1")), ("node__profile", ("n_in", "p1")),
                           ("connection__profile", ("c1", "p1")), ("unit__node__profile", ("u1", "n_out", "p1")),
                           ("group__node", ("g1", "n_in")), ("group__unit", ("g1", "u1")),
                           ("commodity__node", ("fuel", "n_in"))]:
            entity(cls, *names)
        definitions = {(d["entity_class_name"], d["name"]) for d in db.get_items("parameter_definition")}
        for cls, byname, name, value in [
                ("unit__inputNode", ("u1", "n_in"), "coefficient", 0.5),
                ("unit__outputNode", ("u1", "n_out"), "coefficient", 2.0),
                ("unit", ("u1",), "existing", 100.0), ("connection", ("c1",), "existing", 50.0),
                ("node", ("n_in",), "inflow", -10.0), ("unit__outputNode", ("u1", "n_out"), "ramp_speed_up", 0.5),
                ("unit__inputNode", ("u1", "n_in"), "ramp_speed_up", 0.3), ("group", ("g1",), "has_inertia", "yes"),
                ("connection", ("c1",), "is_DC", "yes"), ("unit", ("u1",), "efficiency", 0.4)]:
            if (cls, name) in definitions:
                val, typ = to_database(value)
                db.add_parameter_value(entity_class_name=cls, entity_byname=byname, parameter_definition_name=name,
                                       alternative_name="a1", value=val, type=typ)
        db.commit_session("seed data")


#: The online seed (plan §5): per case unit ``{unit: (values {param: {alternative: value}}, scenarios {scenario:
#: [alternative, ...]} lowest rank first)}``.  Each unit is active only in its own alternatives (``unit`` is inactive
#: by default), so the unit-wide defaults below reach only the unit of a scenario.  uE comes at 80 (its curve's
#: first version).
ONLINE_UNITS = {
    # split times: A_S1 needs up (2), A_S2 up (the default 3) and down (3).
    "uA": ({"startup_method": {"A_base": "linear"}, "min_uptime": {"A_up": 2.0}, "min_downtime": {"A_down": 3.0}},
           {"A_S1": ["A_base", "A_up"], "A_S2": ["A_base", "A_down"]}),
    # online by the binary default in B_S1 (both times); B_off's no_startup keeps it off in B_S2.
    "uB": ({"min_downtime": {"B_base": 2.0}, "startup_method": {"B_off": "no_startup"}},
           {"B_S1": ["B_base"], "B_S2": ["B_base", "B_off"]}),
    # binary, both times; the method in C_scratch is in no scenario.
    "uC": ({"startup_method": {"C_base": "binary"}, "min_downtime": {"C_base": 2.0},
            "minimum_time_method": {"C_scratch": "min_uptime"}}, {"C_S": ["C_base"]}),
    # D_E's method resolves in D_S1 only.
    "uD": ({"startup_method": {"D_base": "linear"}, "min_downtime": {"D_base": 2.0},
            "minimum_time_method": {"D_E": "min_downtime"}}, {"D_S1": ["D_base", "D_E"], "D_S2": ["D_base"]}),
}
#: The unit-wide defaults of the online seed: a binary startup (online) and a min up time.  Set at 11: steps 1-11
#: import the pre-v12 templates, which give every definition its template default.
ONLINE_DEFAULTS = {("unit", "startup_method"): "binary", ("unit", "min_uptime"): 3.0,
                   ("connection", "startup_method"): "binary"}


def online_unit(db, unit: str, values: dict, scenarios: dict) -> None:
    alternatives = sorted({a for alts in scenarios.values() for a in alts} | {
        a for by_alt in values.values() for a in by_alt})
    for alternative in alternatives:
        db.add_alternative(name=alternative)
    for scenario, alts in scenarios.items():
        db.add_scenario(name=scenario)
        for rank, alternative in enumerate(alts, start=1):
            db.add_scenario_alternative(scenario_name=scenario, alternative_name=alternative, rank=rank)
    db.add_entity(entity_class_name="unit", name=unit)
    db.add_entity(entity_class_name="unit__outputNode", element_name_list=(unit, "n_out"))
    for alternative in alternatives:
        db.add_entity_alternative(entity_class_name="unit", entity_byname=(unit,), alternative_name=alternative,
                                  active=True)
    for name, by_alt in values.items():
        for alternative, value in by_alt.items():
            val, typ = to_database(value)
            db.add_parameter_value(entity_class_name="unit", entity_byname=(unit,), parameter_definition_name=name,
                                   alternative_name=alternative, value=val, type=typ)


def online_data(path: Path, version: int) -> None:
    """The online seed's data that comes at *version*: at 0 the units of :data:`ONLINE_UNITS` and connection cX
    (``binary`` in X_base); at 11 :data:`ONLINE_DEFAULTS`; at 80 uE (``no_startup``, ``piecewise_linear`` with a rising
    curve, in E_S); at 82 solve sol_roll (branches and ``rolling_window`` in P_base, no method) and sol_sep (branches
    and ``separate_dispatch``) in P_S."""
    from tests.update_flextool.test_v83_dispatch_realization_method import _branches
    from tests.update_flextool.test_v83_minimum_time_method import RISING

    with open_database_mapping(url_of(path)) as db:
        if version == 0:
            for unit, (values, scenarios) in ONLINE_UNITS.items():
                online_unit(db, unit, values, scenarios)
            db.add_alternative(name="X_base")
            db.add_entity(entity_class_name="connection", name="cX")
            val, typ = to_database("binary")
            db.add_parameter_value(entity_class_name="connection", entity_byname=("cX",), alternative_name="X_base",
                                   parameter_definition_name="startup_method", value=val, type=typ)
        elif version == 11:
            for (cls, name), value in ONLINE_DEFAULTS.items():
                pdef = db.get_item("parameter_definition", entity_class_name=cls, name=name)
                val, typ = to_database(value)
                db.update_parameter_definition(id=pdef["id"], default_value=val, default_type=typ)
        elif version == 80:
            online_unit(db, "uE", {"startup_method": {"E_base": "no_startup"},
                                    "conversion_method": {"E_base": "piecewise_linear"},
                                    "piecewise_linear_efficiency": {"E_base": RISING}}, {"E_S": ["E_base"]})
        elif version == 82:
            db.add_alternative(name="P_base")
            db.add_scenario(name="P_S")
            db.add_scenario_alternative(scenario_name="P_S", alternative_name="P_base", rank=1)
            for solve, extra in (("sol_roll", ("solve_mode", "rolling_window")),
                                 ("sol_sep", ("dispatch_realization_method", "separate_dispatch"))):
                db.add_entity(entity_class_name="solve", name=solve)
                for name, value in (("stochastic_branches", _branches()), extra):
                    val, typ = to_database(value)
                    db.add_parameter_value(entity_class_name="solve", entity_byname=(solve,),
                                           alternative_name="P_base", parameter_definition_name=name, value=val,
                                           type=typ)
        db.commit_session(f"online seed data at {version}")


#: The versions after whose step :func:`online_data` adds its later parts.
ONLINE_STAGES = (11, 80, 82)
