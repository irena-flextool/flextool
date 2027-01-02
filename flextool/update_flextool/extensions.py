"""Database extensions: named parts of the schema a database carries only when it uses them.

An extension is a set of entity classes, parameter definitions and value-list entries.  Every schema item belongs
to core or to exactly one extension (its *tag*); an extension may depend on others, and installing it installs
them.  A database without an extension runs as a full database in which that extension's parameters are unset: the
run's input (``flextool/input_data/``) has the shipped schema's classes and definitions that the database lacks.

* :data:`EXTENSIONS` holds the rules.  ``sync_master_json_template`` expands them into the ``extensions`` section of
  ``schemas/spinedb_schema.json`` (:func:`tag_section`): the registry and one row per tagged item (class,
  definition, value-list entry, parameter group).  The section
  lives only in FlexTool's schema; :func:`import_sections` drops it before a template is imported into a database.
* The installed extensions of a database are metadata items ``flextool_extension:<name>`` (value: the data version
  they were written at), like the behaviour-change markers: :func:`read_installed`, :func:`write_installed`.
* Installing: ``initialize_database`` imports the shipped schema :func:`without_items` of the extensions not chosen
  and writes the list; :func:`add_extensions` (``flextool-extensions add``) writes the missing items of an extension
  into a database at the current data version (:func:`install_into`).  Data version 88 marks every extension
  installed in an upgraded database (:data:`FIRST_VERSION`); from then on the migration gates on the list
  (``db_migration.common.extension_installed``).
* A description that names items of extensions has variants (:data:`DESCRIPTION_VARIANTS`): the shipped schema holds
  ``{"base": text, "variants": {"<ext>+<ext>": text}}`` in place of the text, and every reader resolves it for the
  extensions a database has (:func:`resolve_description`; :func:`import_sections` for a whole template).
"""
from __future__ import annotations

import fnmatch
import functools
import json
from dataclasses import dataclass, replace
from typing import Any, Iterable, Mapping

#: The top-level key of the extension section in ``schemas/spinedb_schema.json``.
SCHEMA_KEY = "extensions"
#: The metadata name prefix of an installed extension.
METADATA_PREFIX = "flextool_extension:"
#: The data version that introduced the installed list: it marks every extension installed in an upgraded database,
#: so a database below it has every extension whatever its (absent) list says.
FIRST_VERSION = 88


@dataclass(frozen=True)
class Extension:
    """One extension and the rules that tag its schema items.

    ``classes`` tags those entity classes, every definition on them and every relationship class that has one of
    them as a dimension (with its definitions).  ``definition_patterns`` tags the definitions whose name matches a
    pattern (``fnmatch``) on any class; ``definitions`` single ``(class, name)`` definitions (where the same name
    on another class is core); ``value_lists`` every entry of those lists; ``value_list_entries`` single
    ``(list, value)`` entries of a list that is otherwise core.  A parameter group whose definitions all belong
    to one extension belongs to it."""
    name: str
    title: str
    depends_on: tuple[str, ...] = ()
    classes: tuple[str, ...] = ()
    definition_patterns: tuple[str, ...] = ()
    definitions: tuple[tuple[str, str], ...] = ()
    value_lists: tuple[str, ...] = ()
    value_list_entries: tuple[tuple[str, str], ...] = ()


EXTENSIONS: tuple[Extension, ...] = (
    Extension(
        name="user_constraints",
        title="User constraints",
        classes=("constraint",),
        definition_patterns=("constraint_*_coeff",),
        value_lists=("constraint_period_methods", "senses"),
    ),
    Extension(
        name="reserves",
        title="Reserves",
        classes=("reserve", "upDown"),
        definition_patterns=("has_non_synchronous", "non_synchronous_limit", "penalty_non_synchronous",
                             "is_non_synchronous"),
        # That of connections is core: N-1 security (transfer_physics) reads it too.
        definitions=(("unit", "large_failure_method"), ("storage", "large_failure_method")),
        # The reserve release of a market design's realization (data version 88): the definition is on reserve.
        value_lists=("reserve_methods", "realization_release_methods", "large_failure_methods_unit",
                     "large_failure_methods_storage"),
    ),
    Extension(
        name="transfer_physics",
        title="Transfer physics",
        definitions=(("connection", "reactance"), ("group", "base_MVA"), ("group", "reference_node"),
                     ("group", "transfer_method"),
                     ("group", "n_1_monitored_lines"), ("group", "penalty_n_1_overload"),
                     ("group", "n_1_outage_method"), ("connection", "post_outage_rating_ratio"),
                     ("solve", "reduce_network_detail_method"), ("solve", "n_1_solve_method")),
        value_lists=("transfer_methods_group", "reduce_network_detail_methods", "n_1_solve_methods", "n_1_outage_methods"),
    ),
    Extension(
        name="complex_investments",
        title="Complex investments and retirements",
        definition_patterns=("retire_m*_period", "retire_m*_total", "cumulative_m*_capacity", "lifetime_method",
                             "end_of_life_method", "life_extension_*", "net_salvage_value",
                             "construction_lead_time*", "payback_time", "capacity_margin_*",
                             "penalty_capacity_margin", "energy_margin_*", "age_at_model_start", "build_year"),
        definitions=(("group", "invest_method"), ("group", "invest_max_period"), ("group", "invest_max_total"),
                     ("group", "invest_min_period"), ("group", "invest_min_total"), ("model", "start_year")),
        value_lists=("group_invest_methods", "lifetime_methods", "end_of_life_methods",
                     "construction_lead_time_methods", "capacity_margin_methods", "energy_margin_methods"),
        value_list_entries=tuple(("invest_methods", value) for value in (
            "retire_no_limit", "retire_period", "retire_total", "retire_period_total", "invest_retire_no_limit",
            "invest_retire_period", "invest_retire_total", "invest_retire_period_total", "cumulative_limits")),
    ),
    Extension(
        name="stochastics",
        title="Stochastics",
        definition_patterns=("stochastic_branches", "dispatch_realization_method", "invest_solve_branching_method",
                             "include_stochastics"),
        value_lists=("dispatch_realization_methods", "invest_solve_branching_methods"),
    ),
    Extension(
        name="complex_solves",
        title="Complex solves",
        definition_patterns=("decomposition", "decomposition_method", "benders_*", "representative_period_*",
                             "use_for_representative_periods", "reduce_system_detail_method",
                             "reduce_unit_detail_method"),
        # The market stages (data version 88).
        definitions=tuple(("solve", name) for name in (
            "market_stages", "decision_offset", "lead_time", "fixing_duration", "fixes")),
        value_lists=("decomposition_schemes", "decomposition_methods", "reduce_system_detail_methods",
                     "reduce_unit_detail_methods"),
        value_list_entries=tuple(("storage_binding_methods", value) for value in (
            "bind_forward_only_blended_weights", "bind_within_period_blended_weights",
            "bind_within_solve_blended_weights")) + (("solve_mode", "market_design"),),
    ),
)


@dataclass(frozen=True)
class DescriptionVariants:
    """The texts of one description that names items of *extensions*: of a parameter definition, or of the entity
    class itself when *parameter* is ``None``.  *texts* has one text per combination of *extensions* (key
    :func:`variant_key`, ``""``: the base, for a database with none of them) except all of them together: that text
    is the one the migration writes into a database with every extension, and ``sync_master_json_template`` takes
    it from the migrated template (:func:`attach_variants`)."""
    entity_class: str
    parameter: str | None
    extensions: tuple[str, ...]
    texts: Mapping[str, str]


def _invest_method_core(what: str, extra: str = "") -> str:
    """The core text of ``invest_method`` of *what* (unit, connection, storage): the plain investment methods."""
    return (f"[choice] Whether the {what} may invest, and with which limits.\n"
            f"- `not_allowed` (default): the {what} **cannot** invest.\n"
            "- `invest_period`, `invest_total`, `invest_period_total`: the **limits** apply per period, in total or "
            "both.\n"
            f"- `invest_no_limit`: the {what} invests **without limits**.\n"
            + extra
            + "- Retirements and cumulative limits need the extension **complex investments**.")


def _invest_max_total_core(unit: str) -> str:
    return (f"[{unit}] Largest total investment over all solves.\n"
            "- **Every decision counts**, also reinvestments and capacity no longer in service.\n"
            "- **Works only** with an `invest_method` that has total limits.\n"
            "- Constant.")


def _lifetime_technical_core(what: str, costs: str) -> str:
    return (f"[years] How long the {what} operates.\n"
            "- **At the end** of it the capacity retires, and the model decides how much new capacity to build.\n"
            "- **No value** means the capacity never reaches an end of life.\n"
            f"- The investment {costs} **annualised** over it.\n"
            "- Constant or period.")


def _invest_cost_core(unit: str, what: str, extra: str = "") -> str:
    return (f"[{unit}] Overnight investment cost of new {what}.\n"
            "- **Include** the construction-time costs and their interest.\n"
            "- It is **annualised** over `lifetime_technical` with `discount_rate`.\n"
            + extra
            + "- Constant or period, and the value of the period when the capacity comes online is used.")


_CI = ("complex_investments",)
_ST = ("stochastics",)
_CS = ("complex_solves",)


#: The descriptions that differ by the installed extensions.  ``tests/update_flextool/test_extension_descriptions.py``
#: checks the resolved descriptions of every combination of extensions.
DESCRIPTION_VARIANTS: tuple[DescriptionVariants, ...] = (
    DescriptionVariants("connection", "startup_method", ("transfer_physics",), {"": (
        "[choice] Whether the connection has online capacity, and of which kind.\n"
        "- `no_startup` (default): the connection has **no** online capacity.\n"
        "- `linear`: **any share** of the capacity can be online.\n"
        "- `integer`: only **whole units** are online, a MIP that is slower to solve.\n"
        "- The online capacity **limits** the flows and reserves in both directions, with no minimum load.")}),
    DescriptionVariants("unit", "invest_method", _CI, {"": _invest_method_core("unit")}),
    DescriptionVariants("connection", "invest_method", _CI, {"": _invest_method_core("connection")}),
    DescriptionVariants("storage", "invest_method", _CI, {"": _invest_method_core(
        "storage", "- The limits count the **energy capacity**, and the flow capacity follows the same method.\n")}),
    DescriptionVariants("unit", "invest_max_total", _CI, {"": _invest_max_total_core("MW")}),
    DescriptionVariants("connection", "invest_max_total", _CI, {"": _invest_max_total_core("MW")}),
    DescriptionVariants("storage", "invest_max_total", _CI, {"": _invest_max_total_core("MWh")}),
    DescriptionVariants("unit", "lifetime_technical", _CI, {"": _lifetime_technical_core("capacity", "cost is")}),
    DescriptionVariants("connection", "lifetime_technical", _CI, {"": _lifetime_technical_core("capacity",
                                                                                                "cost is")}),
    DescriptionVariants("storage", "lifetime_technical", _CI, {"": _lifetime_technical_core("storage capacity",
                                                                                             "costs are")}),
    DescriptionVariants("unit", "invest_cost", _CI, {"": _invest_cost_core("CUR/kW", "capacity")}),
    DescriptionVariants("connection", "invest_cost", _CI, {"": _invest_cost_core("CUR/kW", "capacity")}),
    DescriptionVariants("storage", "invest_cost_energy", _CI, {"": _invest_cost_core(
        "CUR/kWh", "energy capacity", "- The flow capacity has **its own** cost, `invest_cost_flow`.\n")}),
    *(DescriptionVariants(cls, name, _CI, {"": (
        f"[unit of the constraint per {unit}] Coefficient of the {what} in construction in user constraints.\n"
        "- It is **zero** without the extension **complex investments**, which has the construction lead time.\n"
        "- Index: constraint name, value: coefficient.")})
      for cls, name, unit, what in (
          ("unit", "constraint_in_construction_capacity_coeff", "MW", "capacity"),
          ("connection", "constraint_in_construction_capacity_coeff", "MW", "capacity"),
          ("storage", "constraint_energy_in_construction_capacity_coeff", "MWh", "energy capacity"))),
    *(DescriptionVariants(cls, name, _CI, {"": (
        f"[unit of the constraint per {unit}] Coefficient of the {what} retired in user constraints.\n"
        "- It is **zero** without the extension **complex investments**, which has the retirements.\n"
        "- Index: constraint name, value: coefficient.")})
      for cls, name, unit, what in (
          ("unit", "constraint_retired_capacity_coeff", "MW", "capacity"),
          ("connection", "constraint_retired_capacity_coeff", "MW", "capacity"),
          ("storage", "constraint_energy_retired_capacity_coeff", "MWh", "energy capacity"),
          ("storage", "constraint_flow_retired_capacity_coeff", "MW", "flow capacity"))),
    *(DescriptionVariants(cls, "existing", _CI, {"": (
        f"[MW or count] Existing capacity of the {cls}, or the number of units with `virtual_unitsize`.\n"
        "- A **constant** is new at the model start and ends at the end of life, set by `lifetime_technical`.\n"
        "- A **period map** is a schedule: it never reaches an end of life and is never replaced.\n"
        "- Use a period map for **older capacity** that retires during the model horizon.\n"
        "- Constant or period.")})
      for cls in ("unit", "connection")),
    DescriptionVariants("storage", "number_of_existing_storages", _CI, {"": (
        "[count] Number of existing units of the storage.\n"
        "- The existing capacity is this number times **`unit_size_energy`** (and `unit_size_flow`).\n"
        "- A **constant** is new at the model start.\n"
        "- A **period map** is a schedule: it never reaches an end of life and is never replaced.\n"
        "- Use a period map for **older capacity** that retires during the model horizon.\n"
        "- Constant or period.")}),
    DescriptionVariants("solve", "invest_periods", _CI, {"": (
        "[name] Periods in which the solve can decide investments.\n"
        "- Array, or a 2-D map.")}),
    DescriptionVariants("commodity", "price", _ST, {"": (
        "[CUR/MWh or other unit] Price of the commodity.\n"
        "- A stochastic-time price is read **per forecast** only with the extension **stochastics**.\n"
        "- Constant, period, time or stochastic time.")}),
    DescriptionVariants("storage", "storage_binding_method", _CS, {"": (
        "[choice] How the storage state is carried over the timeline and from roll to roll.\n"
        "- `bind_forward_only` (default): the state is carried **forward**, without a cycle.\n"
        "- `bind_within_timeblock`: the state **cycles** within each timeblock.\n"
        "- `bind_within_period`: the state **cycles** within each period.\n"
        "- `bind_within_solve`: the state **cycles** over the whole solve.\n"
        "- `bind_intraperiod_blocks`: the state is **constant** within each aggregated block.\n"
        "- The methods for **representative periods** need the extension **complex solves**.")}),
    DescriptionVariants("solve", "solve_mode", _CS, {"": (
        "[choice] Whether the solve is one problem or a sequence of rolling windows.\n"
        "- `single_solve` (default): the solve is **one** problem.\n"
        "- `rolling_window`: the solve is a sequence of **rolls**, set by the `rolling_...` parameters.")}),
    DescriptionVariants("solve", "fixes", ("reserves",), {"": (
        "[name] What a market stage fixes for the later stages: a group of entities or **all** per decision type.\n"
        "- Decision types: `online` and `flow`.\n"
        "- **No value** means every decision type for **all**, and an empty map fixes nothing.\n"
        "- Index: decision type, value: group name or **all**.")}),
    DescriptionVariants("timeset", "timeset_weights", _CS, {"": (
        "[-] Weight of each time step in costs, energy and demand scaling.\n"
        "- The weights are **normalised** per period.\n"
        "- Forecast branches use the weights of **their period**.\n"
        "- Index: time step, value: weight.")}),
)


class ExtensionTagError(ValueError):
    """A schema item matched the rules of two extensions, or a rule names an item the schema lacks."""


# ---------------------------------------------------------------------------
# Tagging the shipped schema (sync_master_json_template)
# ---------------------------------------------------------------------------


def _set_tag(tags: dict, key, ext: str, what: str) -> None:
    old = tags.get(key)
    if old is not None and old != ext:
        raise ExtensionTagError(f"{what} {key!r} is tagged both {old!r} and {ext!r}; a schema item belongs to one "
                                "extension")
    tags[key] = ext


def tag_section(schema: Mapping[str, Any], extensions: Iterable[Extension] = EXTENSIONS) -> dict[str, list]:
    """The ``extensions`` section of *schema* (the import sections of a ``spinedb_schema.json``) under the rules of
    *extensions*: the registry and the expanded tag of every tagged class, definition, value-list entry and
    parameter group (one whose definitions all have the same tag), sorted.  Raises :class:`ExtensionTagError` for
    an item with two tags, a rule that names a class, list or entry the schema lacks or a pattern that matches no
    definition, an unknown dependency or a dependency cycle."""
    extensions = tuple(extensions)
    names = {e.name for e in extensions}
    for ext in extensions:
        unknown = set(ext.depends_on) - names
        if unknown:
            raise ExtensionTagError(f"extension {ext.name!r} depends on unknown {sorted(unknown)}")
    _closure({e.name: e.depends_on for e in extensions}, names)  # rejects cycles

    class_dims = {row[0]: tuple(row[1] or ()) for row in schema["entity_classes"]}
    list_entries: dict[str, list[str]] = {}
    for name, value in schema["parameter_value_lists"]:
        list_entries.setdefault(name, []).append(value)

    class_tags: dict[str, str] = {}
    for ext in extensions:
        for cls in ext.classes:
            if cls not in class_dims:
                raise ExtensionTagError(f"extension {ext.name!r} names class {cls!r}, not in the schema")
            _set_tag(class_tags, cls, ext.name, "class")
    changed = True
    while changed:  # a relationship class of relationship classes takes the tag through any depth
        changed = False
        for cls, dims in class_dims.items():
            for dim in dims:
                if dim in class_tags and class_tags.get(cls) != class_tags[dim]:
                    _set_tag(class_tags, cls, class_tags[dim], "class")
                    changed = True

    definition_tags: dict[tuple[str, str], str] = {}
    matched: set[tuple[str, str]] = set()
    for row in schema["parameter_definitions"]:
        key = (row[0], row[1])
        if row[0] in class_tags:
            _set_tag(definition_tags, key, class_tags[row[0]], "definition")
        for ext in extensions:
            for pattern in ext.definition_patterns:
                if fnmatch.fnmatchcase(row[1], pattern):
                    _set_tag(definition_tags, key, ext.name, "definition")
                    matched.add((ext.name, pattern))
    for ext in extensions:
        for pattern in ext.definition_patterns:
            if (ext.name, pattern) not in matched:
                raise ExtensionTagError(f"extension {ext.name!r}: pattern {pattern!r} matches no definition")
    present = {(row[0], row[1]) for row in schema["parameter_definitions"]}
    for ext in extensions:
        for key in ext.definitions:
            if key not in present:
                raise ExtensionTagError(f"extension {ext.name!r} names definition {key[0]}.{key[1]}, not in the "
                                        "schema")
            _set_tag(definition_tags, key, ext.name, "definition")

    # A parameter group whose definitions all belong to one extension belongs to it.
    group_tags: dict[str, set[str | None]] = {}
    for row in schema["parameter_definitions"]:
        if len(row) > 5 and row[5]:
            group_tags.setdefault(row[5], set()).add(definition_tags.get((row[0], row[1])))
    groups = {name: next(iter(tags)) for name, tags in group_tags.items() if len(tags) == 1 and None not in tags}

    entry_tags: dict[tuple[str, str], str] = {}
    for ext in extensions:
        for name in ext.value_lists:
            if name not in list_entries:
                raise ExtensionTagError(f"extension {ext.name!r} names value list {name!r}, not in the schema")
            for value in list_entries[name]:
                _set_tag(entry_tags, (name, value), ext.name, "value-list entry")
        for name, value in ext.value_list_entries:
            if value not in list_entries.get(name, ()):
                raise ExtensionTagError(f"extension {ext.name!r} names value-list entry {name}.{value}, not in the "
                                        "schema")
            _set_tag(entry_tags, (name, value), ext.name, "value-list entry")

    return {
        "registry": [[e.name, e.title, sorted(e.depends_on)] for e in sorted(extensions, key=lambda e: e.name)],
        "entity_classes": [[cls, ext] for cls, ext in sorted(class_tags.items())],
        "parameter_definitions": [[cls, name, ext] for (cls, name), ext in sorted(definition_tags.items())],
        "parameter_value_lists": [[lst, value, ext] for (lst, value), ext in sorted(entry_tags.items())],
        "parameter_groups": [[name, ext] for name, ext in sorted(groups.items())],
    }


def variant_key(names: Iterable[str]) -> str:
    """The key of the description variant for the extensions *names*: sorted, joined by ``+`` (``""``: none)."""
    return "+".join(sorted(set(names)))


def _variant_extensions(description: Mapping[str, Any]) -> frozenset[str]:
    return frozenset(name for key in description.get("variants", {}) for name in key.split("+"))


def resolve_description(description: Any, installed: Iterable[str] | None = None) -> Any:
    """The text of a shipped description for a database with the extensions *installed* (``None``: every
    extension): a text (or ``None``) as it is; a ``{"base", "variants"}`` object its variant for the installed
    extensions among those it names (the base for none of them)."""
    if not isinstance(description, Mapping):
        return description
    named = _variant_extensions(description)
    key = variant_key(named if installed is None else named & set(installed))
    return description["variants"][key] if key else description["base"]


#: The column of the description in a row of the shipped schema's sections.
_DESCRIPTION_COLUMN = {"entity_classes": 2, "parameter_definitions": 4}


def _resolved_rows(rows, column: int, installed: Iterable[str] | None) -> list:
    out = []
    for row in rows:
        if len(row) > column and isinstance(row[column], Mapping):
            row = list(row)
            row[column] = resolve_description(row[column], installed)
        out.append(row)
    return out


def import_sections(template: Mapping[str, Any], installed: Iterable[str] | None = None) -> dict[str, Any]:
    """*template* for ``spinedb_api.import_data``: without the ``extensions`` section (the tags never go into a
    database) and with each description resolved for the extensions *installed* (:func:`resolve_description`;
    ``None``: every extension)."""
    installed = None if installed is None else frozenset(installed)
    out = {key: value for key, value in template.items() if key != SCHEMA_KEY}
    for section, column in _DESCRIPTION_COLUMN.items():
        if section in out:
            out[section] = _resolved_rows(out[section], column, installed)
    return out


def attach_variants(data: dict[str, Any], rules: Iterable[DescriptionVariants] = DESCRIPTION_VARIANTS,
                    extensions: Iterable[Extension] = EXTENSIONS) -> None:
    """Replace in *data* (the sections of the migrated template, every extension installed) the description of each
    rule by its ``{"base", "variants"}`` object; the text *data* has is the variant of all the rule's extensions.
    Raises :class:`ExtensionTagError` for a rule of an unknown extension, one whose texts miss a combination or have
    another key, or one naming a description *data* lacks."""
    known = {e.name for e in extensions}
    for rule in rules:
        what = f"{rule.entity_class}.{rule.parameter}" if rule.parameter else f"class {rule.entity_class}"
        unknown = set(rule.extensions) - known
        if unknown or not rule.extensions:
            raise ExtensionTagError(f"description variants of {what}: unknown extensions {sorted(unknown)}")
        full = variant_key(rule.extensions)
        wanted = {variant_key(c) for c in _combinations(rule.extensions)} - {full}
        if set(rule.texts) != wanted:
            raise ExtensionTagError(f"description variants of {what}: texts for {sorted(wanted)} wanted (the one of "
                                    f"{full!r} comes from the migration), got {sorted(rule.texts)}")
        section = "parameter_definitions" if rule.parameter else "entity_classes"
        column = _DESCRIPTION_COLUMN[section]
        rows = [row for row in data[section] if row[0] == rule.entity_class
                and (rule.parameter is None or row[1] == rule.parameter)]
        if len(rows) != 1 or not isinstance(rows[0][column], str):
            raise ExtensionTagError(f"description variants of {what}: the schema has no text description of it")
        variants = {key: text for key, text in rule.texts.items() if key} | {full: rows[0][column]}
        rows[0][column] = {"base": rule.texts[""], "variants": dict(sorted(variants.items()))}


def _combinations(names: Iterable[str]) -> list[tuple[str, ...]]:
    """Every combination of *names*, the empty one included."""
    from itertools import combinations

    names = sorted(set(names))
    return [c for n in range(len(names) + 1) for c in combinations(names, n)]


# ---------------------------------------------------------------------------
# The shipped schema
# ---------------------------------------------------------------------------


@functools.cache
def _shipped() -> dict[str, Any]:
    from flextool._resources import package_data_path

    with open(package_data_path("schemas/spinedb_schema.json"), encoding="utf-8") as f:
        return json.load(f)


@dataclass(frozen=True)
class ShippedTags:
    """The extension section of the shipped schema."""
    dependencies: dict[str, tuple[str, ...]]
    titles: dict[str, str]
    classes: dict[str, str]
    definitions: dict[tuple[str, str], str]
    value_list_entries: dict[tuple[str, str], str]
    parameter_groups: dict[str, str]


@functools.cache
def shipped_tags() -> ShippedTags:
    section = _shipped().get(SCHEMA_KEY) or {}
    return ShippedTags(
        dependencies={name: tuple(deps) for name, _title, deps in section.get("registry", [])},
        titles={name: title for name, title, _deps in section.get("registry", [])},
        classes={cls: ext for cls, ext in section.get("entity_classes", [])},
        definitions={(cls, name): ext for cls, name, ext in section.get("parameter_definitions", [])},
        value_list_entries={(lst, value): ext for lst, value, ext in section.get("parameter_value_lists", [])},
        parameter_groups={name: ext for name, ext in section.get("parameter_groups", [])},
    )


def extension_names() -> tuple[str, ...]:
    """Every extension of the shipped schema, sorted."""
    return tuple(sorted(shipped_tags().dependencies))


def _closure(dependencies: Mapping[str, Iterable[str]], names: Iterable[str]) -> frozenset[str]:
    out: set[str] = set()

    def visit(name: str, path: tuple[str, ...]) -> None:
        if name in path:
            raise ExtensionTagError(f"extension dependency cycle: {' -> '.join(path + (name,))}")
        if name in out:
            return
        if name not in dependencies:
            raise ExtensionTagError(f"unknown extension {name!r}")
        for dep in dependencies[name]:
            visit(dep, path + (name,))
        out.add(name)

    for name in names:
        visit(name, ())
    return frozenset(out)


def with_dependencies(names: Iterable[str], dependencies: Mapping[str, Iterable[str]] | None = None
                      ) -> frozenset[str]:
    """*names* and every extension they depend on, directly or not (the shipped registry unless *dependencies*
    is given).  An unknown name raises :class:`ExtensionTagError`."""
    return _closure(shipped_tags().dependencies if dependencies is None else dependencies, names)


@dataclass(frozen=True)
class SchemaItems:
    """Entity classes, parameter definitions ``(class, name)``, value-list entries ``(list, value)`` and parameter
    groups."""
    classes: frozenset[str]
    definitions: frozenset[tuple[str, str]]
    value_list_entries: frozenset[tuple[str, str]]
    parameter_groups: frozenset[str]


def uninstalled_items(installed: Iterable[str]) -> SchemaItems:
    """The shipped schema items a database with the extensions *installed* does not have: those tagged with an
    extension outside *installed*."""
    have = set(installed)
    tags = shipped_tags()
    return SchemaItems(
        classes=frozenset(c for c, ext in tags.classes.items() if ext not in have),
        definitions=frozenset(d for d, ext in tags.definitions.items() if ext not in have),
        value_list_entries=frozenset(e for e, ext in tags.value_list_entries.items() if ext not in have),
        parameter_groups=frozenset(g for g, ext in tags.parameter_groups.items() if ext not in have),
    )


def items_by_extension(classes: Iterable[str], definitions: Iterable[tuple[str, str]],
                       choices: Iterable[tuple[str, str, Any]] = ()) -> dict[str, list[str]]:
    """``{extension: names}`` of the *classes*, definitions ``(class, name)`` and *choices* ``(class, name, value)``
    (a value of a definition with a value list: the list entry it is) that belong to an extension (names as
    ``class``, ``class.parameter`` and ``class.parameter = value``, sorted); core items are left out."""
    tags = shipped_tags()
    lists = {(row[0], row[1]): row[3] for row in _shipped()["parameter_definitions"] if row[3]}
    out: dict[str, set[str]] = {}
    for cls in classes:
        if cls in tags.classes:
            out.setdefault(tags.classes[cls], set()).add(cls)
    for cls, name in definitions:
        ext = tags.definitions.get((cls, name))
        if ext is not None:
            out.setdefault(ext, set()).add(f"{cls}.{name}")
    for cls, name, value in choices:
        ext = tags.value_list_entries.get((lists.get((cls, name)), value))
        if ext is not None:
            out.setdefault(ext, set()).add(f"{cls}.{name} = {value}")
    return {ext: sorted(names) for ext, names in sorted(out.items())}


@functools.cache
def _shipped_definitions() -> dict[tuple[str, str], Any]:
    return {(row[0], row[1]): row[2] for row in _shipped()["parameter_definitions"]}


def shipped_definitions() -> tuple[tuple[str, str], ...]:
    """``(class, name)`` of every parameter definition of the shipped schema."""
    return tuple(_shipped_definitions())


def shipped_definition_default(entity_class: str, parameter: str) -> Any:
    """The parsed default of a definition in the shipped schema (as ``spinedb_api.from_database`` gives it from a
    database built from that schema); ``None`` when it has none or the schema lacks the definition."""
    raw = _shipped_definitions().get((entity_class, parameter))
    if raw is None:
        return None
    from spinedb_api import from_database, to_database

    return from_database(*to_database(raw))


def shipped_description(entity_class: str, parameter: str | None = None,
                        installed: Iterable[str] | None = None) -> str | None:
    """The shipped description of definition *entity_class*.*parameter* (of the class itself when *parameter* is
    ``None``) for a database with the extensions *installed* (``None``: every extension); ``None`` when the schema
    lacks it or it has none."""
    if parameter is None:
        row = next((r for r in _shipped()["entity_classes"] if r[0] == entity_class), None)
        return resolve_description(row[2], installed) if row is not None else None
    row = next((r for r in _shipped()["parameter_definitions"] if r[0] == entity_class and r[1] == parameter), None)
    return resolve_description(row[4], installed) if row is not None else None


# ---------------------------------------------------------------------------
# The installed list of a database
# ---------------------------------------------------------------------------


def read_installed(db) -> frozenset[str]:
    """The extensions an open ``DatabaseMapping`` records as installed (its ``flextool_extension:*`` metadata)."""
    return frozenset(str(md["name"])[len(METADATA_PREFIX):] for md in db.get_items("metadata")
                     if str(md["name"]).startswith(METADATA_PREFIX))


def write_installed(db, names: Iterable[str], version: int | None = None) -> frozenset[str]:
    """Record *names* and their dependencies as installed in an open ``DatabaseMapping`` (not committed), with the
    data version they are written at (*version*, else this FlexTool's).  Only the list: the schema items are written
    by whoever installs the extension.  Returns the names added (already recorded ones are kept as they are)."""
    from flextool.update_flextool import FLEXTOOL_DB_VERSION

    have = read_installed(db)
    added = with_dependencies(names) - have
    for name in sorted(added):
        db.add_item("metadata", name=METADATA_PREFIX + name,
                    value=str(FLEXTOOL_DB_VERSION if version is None else version))
    return added


def read_installed_ro(con) -> frozenset[str]:
    """The installed extensions of the database open on the ``sqlite3`` connection *con* (read-only callers)."""
    return frozenset(str(name)[len(METADATA_PREFIX):] for (name,) in con.execute(
        "SELECT name FROM metadata WHERE substr(name, 1, ?) = ?", (len(METADATA_PREFIX), METADATA_PREFIX)))


# ---------------------------------------------------------------------------
# Installing: a new database and adding an extension to an existing one
# ---------------------------------------------------------------------------


class ExtensionInstallError(ValueError):
    """An extension cannot be added to this database (not at the current data version, frozen, unknown name)."""


def _definition_rows_kept(rows, items: SchemaItems):
    return [row for row in rows if (row[0], row[1]) not in items.definitions and row[0] not in items.classes]


def without_items(template: Mapping[str, Any], installed: Iterable[str]) -> dict[str, Any]:
    """The import sections of the shipped schema *template* for a new database with core and the extensions
    *installed* (dependencies included): without the classes (with their entities), definitions (with their types),
    value-list entries and parameter groups of the other extensions, each description resolved for *installed*.  A
    list whose every entry is left out is gone."""
    installed = frozenset(installed)
    items = uninstalled_items(installed)
    out = import_sections(template, installed)
    out["entity_classes"] = [row for row in out["entity_classes"] if row[0] not in items.classes]
    out["entities"] = [row for row in out.get("entities", []) if row[0] not in items.classes]
    out["parameter_definitions"] = _definition_rows_kept(out["parameter_definitions"], items)
    out["parameter_types"] = _definition_rows_kept(out.get("parameter_types", []), items)
    out["parameter_value_lists"] = [row for row in out["parameter_value_lists"]
                                    if (row[0], row[1]) not in items.value_list_entries]
    out["parameter_groups"] = [row for row in out.get("parameter_groups", [])
                               if row[0] not in items.parameter_groups]
    return out


def only_items(template: Mapping[str, Any], items: SchemaItems, installed: Iterable[str] | None = None
               ) -> dict[str, list]:
    """The rows of the shipped schema *template* that are *items* (a definition with its types; the entities of a
    class), in the schema's order, each description resolved for the extensions *installed* (``None``: every
    extension), for ``spinedb_api.import_data``."""
    template = import_sections(template, installed)

    def defs(rows):
        return [row for row in rows if (row[0], row[1]) in items.definitions]

    return {
        "entity_classes": [row for row in template["entity_classes"] if row[0] in items.classes],
        "entities": [row for row in template.get("entities", []) if row[0] in items.classes],
        "parameter_value_lists": [row for row in template["parameter_value_lists"]
                                  if (row[0], row[1]) in items.value_list_entries],
        "parameter_groups": [row for row in template.get("parameter_groups", []) if row[0] in items.parameter_groups],
        "parameter_definitions": defs(template["parameter_definitions"]),
        "parameter_types": defs(template.get("parameter_types", [])),
    }


def _present_items(db) -> SchemaItems:
    """What an open ``DatabaseMapping`` has of the schema items."""
    return SchemaItems(
        classes=frozenset(c["name"] for c in db.get_items("entity_class")),
        definitions=frozenset((d["entity_class_name"], d["name"]) for d in db.get_items("parameter_definition")),
        value_list_entries=frozenset((v["parameter_value_list_name"], v["parsed_value"])
                                     for v in db.get_items("list_value")),
        parameter_groups=frozenset(g["name"] for g in db.get_items("parameter_group")),
    )


def _missing(items: SchemaItems, present: SchemaItems) -> SchemaItems:
    return SchemaItems(classes=items.classes - present.classes,
                       definitions=items.definitions - present.definitions,
                       value_list_entries=items.value_list_entries - present.value_list_entries,
                       parameter_groups=items.parameter_groups - present.parameter_groups)


def install_into(db, names: Iterable[str]) -> frozenset[str]:
    """Add the extensions *names* (and their dependencies) to an open ``DatabaseMapping`` at the current data version
    (not committed): their classes, entities of those classes, definitions with their types, value-list entries and
    parameter groups as the shipped schema has them, each only where the database lacks it (an existing item keeps
    its fields), and the installed list.  Returns the extensions added (empty when all were installed)."""
    from spinedb_api import import_data

    have = read_installed(db)
    wanted = with_dependencies(names)
    if wanted <= have:
        return frozenset()
    before, after = uninstalled_items(have), uninstalled_items(have | wanted)
    items = SchemaItems(classes=before.classes - after.classes,
                        definitions=before.definitions - after.definitions,
                        value_list_entries=before.value_list_entries - after.value_list_entries,
                        parameter_groups=before.parameter_groups - after.parameter_groups)
    rows = only_items(_shipped(), _missing(items, _present_items(db)), have | wanted)
    if any(rows.values()):
        _num, errors = import_data(db, **rows)
        if errors:
            raise ExtensionInstallError("Adding " + ", ".join(sorted(wanted - have)) + " failed: "
                                        + "; ".join(str(e) for e in errors))
    _rewrite_descriptions(db, have, have | wanted)
    return write_installed(db, wanted)


def _rewrite_descriptions(db, before: frozenset[str], after: frozenset[str]) -> None:
    """Rewrite the descriptions with variants that differ between the installed extensions *before* and *after*, of
    the classes and definitions an open ``DatabaseMapping`` has: where it has the variant of *before* (a text the
    user edited is kept)."""
    shipped = _shipped()
    for row in shipped["entity_classes"]:
        if isinstance(row[2], Mapping):
            old, new = resolve_description(row[2], before), resolve_description(row[2], after)
            item = db.get_item("entity_class", name=row[0]) if old != new else None
            if item and item["description"] == old:
                db.update_item("entity_class", id=item["id"], description=new)
    for row in shipped["parameter_definitions"]:
        if isinstance(row[4], Mapping):
            old, new = resolve_description(row[4], before), resolve_description(row[4], after)
            item = (db.get_item("parameter_definition", entity_class_name=row[0], name=row[1])
                    if old != new else None)
            if item and item["description"] == old:
                db.update_item("parameter_definition", id=item["id"], description=new)


def remove_schema_items(db, items: SchemaItems) -> None:
    """Remove *items* from an open ``DatabaseMapping`` (not committed): the definitions, the classes with everything
    on them (entities, definitions, values), the value-list entries and the lists they empty, the parameter groups.
    The installed list is not touched."""
    db.remove_items("parameter_definition", *[d["id"] for d in db.get_items("parameter_definition")
                                              if (d["entity_class_name"], d["name"]) in items.definitions
                                              and d["entity_class_name"] not in items.classes])
    db.remove_items("entity_class", *[c["id"] for c in db.get_items("entity_class") if c["name"] in items.classes])
    entries = [v for v in db.get_items("list_value")
               if (v["parameter_value_list_name"], v["parsed_value"]) in items.value_list_entries]
    db.remove_items("list_value", *[v["id"] for v in entries])
    emptied = ({v["parameter_value_list_name"] for v in entries}
               - {v["parameter_value_list_name"] for v in db.get_items("list_value")})
    db.remove_items("parameter_value_list", *[lst["id"] for lst in db.get_items("parameter_value_list")
                                              if lst["name"] in emptied])
    db.remove_items("parameter_group", *[g["id"] for g in db.get_items("parameter_group")
                                         if g["name"] in items.parameter_groups])


def remove_from_new(db, names: Iterable[str]) -> frozenset[str]:
    """Take the extensions *names* out of an open ``DatabaseMapping`` that FlexTool has just built and that holds no
    data of them (an import's target, before the import writes): their classes (with the entities the shipped schema
    gives them), definitions, value-list entries (a list of theirs alone with every entry it has), parameter groups and installed-list
    rows, and the descriptions with variants rewritten for the extensions left (where FlexTool's text); not
    committed.  Removing an extension from a database in use is not supported: a parameter value of these
    items, or an entity of their classes the schema does not ship, raises :class:`ExtensionInstallError`.  An
    extension that a remaining installed one depends on is kept.  Returns the extensions removed."""
    have = read_installed(db)
    names = frozenset(names) & have
    names -= with_dependencies((have - names) & set(extension_names()))
    if not names:
        return frozenset()
    items = _missing(uninstalled_items(have - names), uninstalled_items(have))
    # A list that goes as a whole goes with the choices that a later data version renamed or removed (the target of an older workbook).
    kept_lists = {lst for lst, value in _shipped()["parameter_value_lists"] if (lst, value) not in items.value_list_entries}
    whole = {lst for lst, _value in items.value_list_entries} - kept_lists
    items = replace(items, value_list_entries=items.value_list_entries | {
        (v["parameter_value_list_name"], v["parsed_value"]) for v in db.get_items("list_value") if v["parameter_value_list_name"] in whole})
    shipped_entities = {(row[0], row[1]) for row in _shipped().get("entities", [])}
    held = sorted({f"{v['entity_class_name']}.{v['parameter_definition_name']}" for v in db.get_items("parameter_value")
                   if v["entity_class_name"] in items.classes
                   or (v["entity_class_name"], v["parameter_definition_name"]) in items.definitions})
    held += sorted({f"{e['entity_class_name']} {e['name']}" for e in db.get_items("entity")
                    if e["entity_class_name"] in items.classes
                    and (e["entity_class_name"], e["name"]) not in shipped_entities})
    if held:
        raise ExtensionInstallError(f"{', '.join(sorted(names))} cannot be left out: the database has "
                                    f"{', '.join(held)}.")
    remove_schema_items(db, items)
    _rewrite_descriptions(db, have, have - names)
    db.remove_items("metadata", *[md["id"] for md in db.get_items("metadata")
                                  if md["name"] in {METADATA_PREFIX + name for name in names}])
    return names


def leave_out_of_new(database: str, keep: Iterable[str]) -> frozenset[str]:
    """Take the extensions other than *keep* (and those they need) out of the *database* that FlexTool has just built for an import
    (:func:`remove_from_new`) and commit.  Returns those that it then has; none for one below data version 88, which is left as
    it is."""
    from flextool.update_flextool.data_version import db_data_version
    from flextool.update_flextool.db_handle import open_database_mapping

    with open_database_mapping(database, create=False) as db:
        if db_data_version(db, database) < FIRST_VERSION:
            return frozenset()
        have = read_installed(db)
        if remove_from_new(db, have - with_dependencies(keep)):
            db.commit_session("The extensions of the workbook: " + (", ".join(sorted(read_installed(db))) or "none"))
        return read_installed(db)


def add_extensions(database: str, names: Iterable[str]) -> frozenset[str]:
    """Add the extensions *names* (and their dependencies) to the database file or URL *database* and commit.  The
    database must be at this FlexTool's data version (migrate it first) and not frozen.  Returns the extensions
    added; prints what it did."""
    from flextool.sqlite_url import sqlite_url_string
    from flextool.update_flextool import FLEXTOOL_DB_VERSION
    from flextool.update_flextool.db_handle import open_database_mapping
    from flextool.update_flextool.frozen import read_db_version_ro, read_frozen, sqlite_path_from

    names = tuple(names)
    unknown = sorted(set(names) - set(extension_names()))
    if unknown:
        raise ExtensionInstallError(f"Unknown extension {', '.join(unknown)}; FlexTool has "
                                    f"{', '.join(extension_names())}.")
    path = sqlite_path_from(database)
    if path is None or not path.is_file():
        raise ExtensionInstallError(f"No sqlite file at {database}.")
    version = read_db_version_ro(path)
    if version != FLEXTOOL_DB_VERSION:
        raise ExtensionInstallError(
            f"{path.name} is at data version {version}, this FlexTool at {FLEXTOOL_DB_VERSION}: migrate it first "
            f"(flextool-migrate-database {path}).")
    if read_frozen(path) is not None:
        raise ExtensionInstallError(f"{path.name} is frozen: add extensions to a migrated copy "
                                    "(flextool-migrate-database --copy-to).")
    with open_database_mapping(sqlite_url_string(path)) as db:
        added = install_into(db, names)
        if added:
            db.commit_session("Added extensions " + ", ".join(sorted(added)))
    if added:
        print(f"Added to {path.name}: {', '.join(sorted(added))}.")
    else:
        print(f"{path.name} already has {', '.join(sorted(names))}.")
    return added


# ---------------------------------------------------------------------------
# The command-line selection of a new database
# ---------------------------------------------------------------------------


def add_selection_arguments(parser) -> None:
    """The extension choice of a command that creates a new database: every extension unless ``--core-only`` or
    ``--extensions NAME...`` (an ``argparse`` parser)."""
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--core-only", action="store_true",
                       help="Create the database without extensions (add them later with flextool-extensions add).")
    group.add_argument("--extensions", nargs="+", metavar="NAME", choices=extension_names(),
                       help="Create the database with these extensions (and the ones they need) only; default: "
                            f"every extension ({', '.join(extension_names())}).")


def selection_from_args(args) -> tuple[str, ...] | None:
    """The selection of :func:`add_selection_arguments`: ``None`` (every extension), ``()`` or the names."""
    if args.core_only:
        return ()
    return tuple(args.extensions) if args.extensions else None
