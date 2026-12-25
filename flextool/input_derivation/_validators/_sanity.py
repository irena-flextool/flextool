"""Storages with values, profile links (#104) and the basic value checks (#170): values that make no sense, or are
almost surely a typing mistake, and profiles entered as percent.

Part of :mod:`flextool.input_derivation._validators` (see the package docstring)."""

from __future__ import annotations

import spinedb_api as api

from flextool.engine.input._lifetime_roles import (
    AGE_AT_MODEL_START,
    BUILD_YEAR,
    LIFE_EXTENSION_COST,
    LIFE_EXTENSION_YEARS,
    LIFETIME_METHOD_DEFAULT,
    LIFETIME_TECHNICAL,
    NET_SALVAGE_VALUE,
    NO_REINVESTMENT,
    PAYBACK_TIME,
    REINVEST_CHOICE,
    START_YEAR,
    existing_age,
    resolve_lifetime_method,
    role_sources,
)
from flextool.engine.input._db_reader import parameter_definition_default
from flextool.engine.input._storage_view import NODE_PARAMETERS
from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.engine.preprocess.params._existing import (
    DIVEST_NOT_ALLOWED,
    INVEST_NOT_ALLOWED,
    LIMIT_METHODS,
    REQUIRED_MAXIMA,
)
from flextool import run_warnings
from flextool.input_derivation._method_constants import RAMP_LIMIT_METHOD
from flextool.spinedb_backend._storage_view_mapping import is_projected
from flextool.input_derivation._validators._common import (
    GROUP_LIMITS,
    _bad_hit,
    _effective_values,
    _entity_names,
    _has_hit,
    _parsed_then_evict,
    _pv_rows,
    _raw_numbers,
    _str_values,
    _where,
)


# ---------------------------------------------------------------------------
# Profile links, zero conversion coefficients and basic value checks (#104, #213, #170).  Called once per run from
# ``input_derivation.run`` before the parameter read; ``db`` is the scenario-filtered DatabaseMapping.  Errors are
# gathered and raised in one FlexToolConfigError; warnings are coded (:mod:`flextool.run_warnings`), one line per
# code for the pass.


def value_alternatives(db, entity_class: str, parameter: str) -> dict[str, list[str]]:
    """``{entity: [alternative, ...]}`` of the values of a one-dimensional class's ``parameter`` in ``db``.

    ``input_derivation.run`` calls it on the whole database (before the scenario filter), so the profile-link
    check can name the alternatives that hold a profile the scenario does not see."""
    out: dict[str, list[str]] = {}
    for pv in db.find_parameter_values(entity_class_name=entity_class, parameter_definition_name=parameter):
        if pv["type"] is None:
            continue
        alts = out.setdefault(pv["entity_byname"][0], [])
        if pv["alternative_name"] not in alts:
            alts.append(pv["alternative_name"])
    return out


def storages_with_values(db, scenario_name: str | None) -> dict[str, str]:
    """``{storage: its node}`` of the storages that have a value in an alternative of *scenario_name*, with their
    ``storage__node`` link, read from the whole database (before the scenario filter); empty without a scenario.
    :func:`warn_inactive_storages` compares them with the filtered database."""
    if scenario_name is None or not db.find_entity_classes(name="storage"):
        return {}
    alternatives = {sa["alternative_name"] for sa in db.get_items("scenario_alternative")
                    if sa["scenario_name"] == scenario_name}
    with_values = {pv["entity_byname"][0] for pv in db.find_parameter_values(entity_class_name="storage")
                   if pv["alternative_name"] in alternatives}
    return {byname[0]: byname[1] for e in db.find_entities(entity_class_name="storage__node")
            if (byname := tuple(e["entity_byname"]))[0] in with_values}


def warn_inactive_storages(db, linked: dict[str, str] | None) -> None:
    """Warning W-0318 for each storage of *linked* (:func:`storages_with_values`) that the scenario leaves out while
    its node is in the scenario: data the user gave is silently absent from the model."""
    if not linked:
        return
    active = {e["name"] for e in db.find_entities(entity_class_name="storage")}
    nodes = {e["name"] for e in db.find_entities(entity_class_name="node")}
    off = sorted(storage for storage, node in linked.items() if storage not in active and node in nodes)
    run_warnings.warn_grouped("W-0318", off, details={s: f"node {linked[s]} is active" for s in off})


_PROFILE_LINKS = (
    # (class, what the profile holds at 0)
    ("unit__node__profile", "the flow"),
    ("connection__profile", "the flow"),
    ("node__profile", "the storage state"),
)


def validate_profile_links(db, profile_alternatives: dict[str, list[str]] | None = None) -> None:
    """Check the links that apply a profile to a flow or a storage state (#104).

    * Error: a ``unit__node__profile`` / ``connection__profile`` / ``node__profile`` link whose ``profile_method``
      (authored, or the default: ``upper_limit`` for ``unit__node__profile``) is ``upper_limit`` or ``fixed`` and
      whose profile has no ``profile`` value in the scenario.  A profile without a value is 0, so the link holds
      the flow (the storage state) at 0.  ``lower_limit`` without a value is a floor of 0 and is allowed (a
      documented way to switch a link off in a scenario); so is ``none``.
    * Warning: a ``node__profile`` / ``connection__profile`` link with no authored ``profile_method`` (the
      default is ``none``): the profile is not applied.  An explicit ``none`` is silent.

    A link that the storage view projects from ``storage__profile(S, p)`` (on the storage's node, its internal state
    node, unit or connection) is named and judged as the user entered it: ``storage__profile (S, p)`` with that
    link's own ``profile_method`` (no authored method: W-0306 for every ``profile_target``).

    ``profile_alternatives`` (:func:`value_alternatives` of ``profile.profile`` over the whole database) lets the
    error name the alternatives that hold the profile's value; without it the message says to check the
    scenario's alternatives.  Only the links whose entities are in the scenario are checked.
    """
    with_data = {pv["entity_byname"][0]
                 for pv in db.find_parameter_values(entity_class_name="profile", parameter_definition_name="profile")
                 if pv["type"] is not None}
    present = {cls: _entity_names(db, cls) for cls in ("unit", "connection", "node", "profile")}
    view = getattr(db, "storage_view", None)
    # The links the storage view put on a node, an internal unit or connection: ``{(class, link): (storage,
    # profile)}``, named and judged by the storage__profile link the user entered.
    entered = ({(cls, tuple(elements)): key for key, (cls, elements, _method, _sink) in view.profile_links.items()}
               if view is not None else {})
    entered_method = _str_values(db, "storage__profile", "profile_method")
    entered_default = parameter_definition_default(db, "storage__profile", "profile_method")
    entered_default = str(entered_default) if entered_default is not None else "none"
    errors: list[str] = []
    for link_class, held in _PROFILE_LINKS:
        links = [tuple(ent["entity_byname"]) for ent in db.find_entities(entity_class_name=link_class)]
        if not links:
            continue
        authored = _str_values(db, link_class, "profile_method")
        default = parameter_definition_default(db, link_class, "profile_method")
        default = str(default) if default is not None else "none"
        owner = link_class.split("__")[0]
        for link in sorted(links):
            if link[0] not in present[owner] or link[-1] not in present["profile"]:
                continue
            profile = link[-1]
            method, explicit = authored.get(link, default), link in authored
            shown_class, shown = link_class, link
            key = entered.get((link_class, link))
            if key is not None:
                shown_class, shown = "storage__profile", key
                method, explicit = entered_method.get(key, entered_default), key in entered_method
            name = f"{shown_class} ({', '.join(shown)})"
            if method in ("upper_limit", "fixed") and profile not in with_data:
                elsewhere = (profile_alternatives or {}).get(profile)
                if elsewhere:
                    alts = ", ".join(f"'{a}'" for a in elsewhere)
                    where = (f"profile '{profile}' has no value in this scenario: its value is only in alternative "
                             f"{alts}, which the scenario does not include")
                    fix = (f"Add alternative {alts} to the scenario, give the profile a value in an alternative of "
                           "the scenario")
                elif profile_alternatives is not None:
                    where = f"profile '{profile}' has no value in any alternative"
                    fix = "Give the profile a value in an alternative of the scenario"
                else:
                    where = f"profile '{profile}' has no value in this scenario"
                    fix = "Give the profile a value in an alternative of the scenario"
                how = "profile_method is " + (method if explicit else f"{method} (the default)")
                errors.append(f"{name}: {where}, so it holds {held} at 0 ({how}). {fix}, set profile_method "
                              "lower_limit or none, or remove the link.")
            elif not explicit and method == "none" and (key is not None or link_class != "unit__node__profile"):
                run_warnings.warn("W-0306", shown, cls=shown_class)
    if errors:
        raise FlexToolConfigError("Profile links without profile data:\n  " + "\n  ".join(errors))


# ---- basic value checks (#170) --------------------------------------------

_INVEST_PAIRS = (
    # (min parameter, max parameter, the word an invest_method must contain to use the pair, period-wise)
    ("invest_min_period", "invest_max_period", "invest", "period"),
    ("invest_min_total", "invest_max_total", "invest", "total"),
    ("retire_min_period", "retire_max_period", "retire", "period"),
    ("retire_min_total", "retire_max_total", "retire", "total"),
    ("cumulative_min_capacity", "cumulative_max_capacity", "cumulative", "limits"),
)


def _keyed_numbers(parsed) -> dict[str, float] | None:
    """``{key: value}`` of a one-level numeric map (a period map), ``{"": v}`` of a constant, None otherwise."""
    if isinstance(parsed, bool) or parsed is None:
        return None
    if isinstance(parsed, (int, float)):
        return {"": float(parsed)}
    if isinstance(parsed, api.Map):
        out: dict[str, float] = {}
        for key, v in zip(parsed.indexes, parsed.values):
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                return None
            out[str(key)] = float(v)
        return out
    return None


# Shares entered as percent: a share above this is reported.  Capacity factors slightly above 1 (rounding,
# over-performance in measured or reanalysis series) are common; only percent data reaches 1.5.
_PERCENT_SUSPECT = 1.5


# The classes whose negative ``existing`` validate_basic_sanity warns about (W-0223 explains what it means).
_NEGATIVE_EXISTING = ("unit", "connection", "node", "storage")

#: The classes of the capacity checks: the processes, the nodes and the storages (under their own names).
_CAPACITY_CLASSES = ("unit", "connection", "node", "storage")

#: ``{node parameter: storage parameter}``: the name a storage gives a node parameter the storage view projects.
_STORAGE_NAME = {node_name: storage_name for storage_name, node_name in NODE_PARAMETERS.items()}

#: The storage shares documented as between 0 and 1.
_STORAGE_SHARES = ("storage_state_start", "storage_state_end", "storage_state_reference_value")


class _UserRows:
    """The values of a validator source as the user gave them: without the rows the storage view projects (a
    storage's values on its node, the internal parts of a built-in storage, which would be named ``S|state`` /
    ``S|flow``), and the ``storage`` class under its own parameter names (``existing`` reads
    ``number_of_existing_storages``, :data:`NODE_PARAMETERS`), so a check of a node parameter run on ``storage``
    names the storage and its own parameter."""

    def __init__(self, src) -> None:
        self._src = src
        self._db = getattr(src, "_db", src)

    def parameter_value_items(self, cls: str, param: str) -> list:
        if cls == "storage":
            param = _STORAGE_NAME.get(param, param)
        return [pv for pv in _pv_rows(self._src, cls, param) if not is_projected(pv)]


# invest_method values that forbid investing / retiring: the one definition in preprocess/params/_existing.py.
_NO_INVEST = INVEST_NOT_ALLOWED
_NO_RETIRE = DIVEST_NOT_ALLOWED
_BOUNDED_LIFETIME = frozenset((REINVEST_CHOICE, NO_REINVESTMENT))


def _nonzero_names(src, cls: str, param: str, bad=lambda v: v != 0.0) -> set[str]:
    """Entities of ``cls`` whose explicit ``param`` has an element where ``bad`` holds (default: not 0)."""
    out: set[str] = set()
    for pv in _pv_rows(src, cls, param):
        if pv["type"] is None:
            continue
        if _has_hit(pv, bad):
            out.add(pv["entity_byname"][0])
    return out


def _entities_with(src, cls: str):
    """``entities_with`` of :func:`role_sources` for ``cls`` in the validator source ``src``: the entities with an
    explicit value of a parameter (none when the parameter is not defined)."""
    def entities_with(name: str) -> set[str]:
        return {pv["entity_byname"][0] for pv in _pv_rows(src, cls, name) if pv["type"] is not None}

    return entities_with


def _constant_rows(src, cls: str, param: str) -> dict[str, tuple[float, str]]:
    """``{entity: (value, alternative)}`` of the explicit numeric constants of ``cls.param`` (a map is the
    parameter-shape check's)."""
    out: dict[str, tuple[float, str]] = {}
    for pv in _pv_rows(src, cls, param):
        if pv["type"] is None:
            continue
        value = _parsed_then_evict(pv)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            out[pv["entity_byname"][0]] = (float(value), pv["alternative_name"])
    return out


def _existing_age_errors(src) -> list[str]:
    """Errors for an undefined age of existing capacity (:func:`._lifetime_roles.existing_age`, explicit values),
    each naming its alternatives, and for models of the scenario with different ``start_year``."""
    errors: list[str] = []
    starts = _constant_rows(src, "model", START_YEAR)
    if len({v for v, _ in starts.values()}) > 1:
        errors.append("model.start_year differs between the models of the scenario: " + ", ".join(
            f"{m} {v:g} (alternative '{alt}')" for m, (v, alt) in sorted(starts.items()))
            + "; give the models one start year.")
    start = next(iter(starts.values()))[0] if starts else None
    for cls in _CAPACITY_CLASSES:
        ages = _constant_rows(src, cls, AGE_AT_MODEL_START)
        built = _constant_rows(src, cls, BUILD_YEAR)
        for name in sorted(set(ages) | set(built)):
            _age, error = existing_age(ages[name][0] if name in ages else None,
                                       built[name][0] if name in built else None, start)
            if error is None:
                continue
            alts = list(dict.fromkeys(row[1] for row in (ages.get(name), built.get(name)) if row is not None))
            where = (f"alternative '{alts[0]}'" if len(alts) == 1
                     else "alternatives " + ", ".join(f"'{a}'" for a in alts))
            errors.append(f"{cls} '{name}' {error} ({where}).")
    return errors


def _missing_lifetime(src, cls: str, methods: dict[str, str]) -> list[str]:
    """Errors for the ``cls`` entities whose annuity needs a payback time and has none: investing with a non-zero
    ``invest_cost``, or retiring with a non-zero net salvage value, without ``payback_time`` or
    ``lifetime_technical`` (read under the name the entity gives it, :func:`role_sources`).  An entity without a
    ``lifetime_technical`` never reaches an end of life, whatever its ``lifetime_method``
    (:func:`._lifetime_roles.resolve_lifetime_method`), so the lifetime window needs none.
    """
    with_payback = set(role_sources(PAYBACK_TIME, _entities_with(src, cls)))
    invest_cost = _nonzero_names(src, cls, "invest_cost")
    cost_name = "invest_cost"
    if cls == "storage":
        invest_cost |= _nonzero_names(src, cls, "invest_cost_flow")  # the storage's flow capacity is invested too
        cost_name = "invest_cost_energy or invest_cost_flow"
    salvage = _nonzero_names(src, cls, NET_SALVAGE_VALUE)
    errors: list[str] = []
    for ent in sorted(methods):
        method = methods[ent]
        why = None
        if ent not in with_payback and method not in _NO_INVEST and ent in invest_cost:
            why = f"it can invest (invest_method {method}) and has an {cost_name}"
        elif ent not in with_payback and method not in _NO_RETIRE and ent in salvage:
            why = f"it can retire (invest_method {method}) and has a {NET_SALVAGE_VALUE}"
        if why is not None:
            errors.append(f"{cls} '{ent}' has no {LIFETIME_TECHNICAL}, but {why}. Give the {LIFETIME_TECHNICAL} in "
                          "years.")
    return errors


def _life_extension_pairs(src, cls: str, errors: list[str]) -> None:
    """The life-extension checks of the ``cls`` entities: an error for an entity that gives only one of
    ``life_extension_cost`` / ``life_extension_years`` (the extension needs both) and for one whose
    ``lifetime_method`` (explicit, or the default) is ``reinvest_automatic`` (its capacity is replaced at its end of
    life, so an extension would be ignored), a warning for one that gives both but no ``lifetime_technical`` (its
    capacity never reaches an end of life, so there is nothing to extend: W-0225)."""
    entities_with = _entities_with(src, cls)
    cost, years = entities_with(LIFE_EXTENSION_COST), entities_with(LIFE_EXTENSION_YEARS)
    with_life = entities_with(LIFETIME_TECHNICAL)
    db = getattr(src, "_db", src)
    default_method = str(parameter_definition_default(db, cls, "lifetime_method") or LIFETIME_METHOD_DEFAULT)
    methods = {k[0]: v for k, v in _str_values(src, cls, "lifetime_method").items()}
    automatic = sorted(e for e in (cost | years) & with_life
                       if resolve_lifetime_method(methods.get(e, default_method), e in with_life)
                       not in _BOUNDED_LIFETIME)
    for ent in automatic:
        method = methods.get(ent, default_method)
        given = " and ".join(name for name, ents in ((LIFE_EXTENSION_COST, cost), (LIFE_EXTENSION_YEARS, years))
                             if ent in ents)
        errors.append(f"{cls} '{ent}' has {given} but lifetime_method {method}"
                      + ("" if ent in methods else " (the default)")
                      + ": its capacity is replaced at the end of its life, so it is never extended. Set "
                      "lifetime_method reinvest_choice or no_reinvestment to extend it, or remove the life "
                      "extension.")
    for ent in sorted(cost ^ years):
        given, missing = ((LIFE_EXTENSION_COST, LIFE_EXTENSION_YEARS) if ent in cost
                          else (LIFE_EXTENSION_YEARS, LIFE_EXTENSION_COST))
        errors.append(f"{cls} '{ent}' has a {given} but no {missing}: a life extension needs both. Give the "
                      f"{missing}, or remove the {given}.")
    lifeless = sorted((cost & years) - entities_with(LIFETIME_TECHNICAL))
    if lifeless:
        run_warnings.warn_grouped("W-0225", lifeless, cls=cls)


#: What a 0 does, for each of :data:`REQUIRED_MAXIMA` by its first word.
_ZERO_MAXIMUM = {"invest": "forbids the investment", "retire": "forbids the retirement",
                 "cumulative": "allows no capacity in service"}


def _not_given(what: str, name: str, value: str, default: bool, limit: str, advice: str) -> str:
    """The error for a method or switch *name* = *value* (*default*: from the parameter's default value) of *what*
    that reads *limit*, which the scenario does not give."""
    return (f"{what} has {name} {value}{' (the default)' if default else ''}, which reads {limit}, but the scenario "
            f"gives no {limit}. Give it a value: {advice}.")


def _missing_maxima(src, cls: str) -> list[str]:
    """The entities of *cls* whose ``invest_method`` (their own, or the parameter's default) reads a maximum
    (:data:`REQUIRED_MAXIMA`) that the scenario does not give.  A missing maximum has no meaning of its own: 0
    forbids the investment, the retirement or all capacity in service, ``inf`` sets no limit."""
    given = {name: _entities_with(src, cls)(name) for name in REQUIRED_MAXIMA}
    return [_not_given(f"{cls} '{ent}'", "invest_method", method, default, name,
                       f"0 {_ZERO_MAXIMUM[name.split('_')[0]]}, inf sets no limit")
            for ent, (method, default) in sorted(_effective_values(src, cls, "invest_method").items())
            for name in REQUIRED_MAXIMA if method in LIMIT_METHODS[name] and ent not in given[name]]


def _missing_group_limits(src) -> list[str]:
    """The groups whose method or flag (their own, or the parameter's default) switches on a limit
    (:data:`GROUP_LIMITS`) that the scenario does not give."""
    return [_not_given(f"group '{group}'", row.switch, row.on, default, row.limit,
                       f"0 {row.zero}" + (f", {row.no_limit}" if row.no_limit else ""))
            for row in GROUP_LIMITS
            for given in [_entities_with(src, "group")(row.limit)]
            for group, (value, default) in sorted(_effective_values(src, "group", row.switch).items())
            if value == row.on and group not in given]


def validate_basic_sanity(src) -> None:
    """Values that make no sense, or are almost surely a typing mistake (#170).

    ``src``: the scenario-filtered ``SpineDBBackend`` (its bulk ``(class, param)`` index, shared with
    :func:`validate_period_keys`) or a DatabaseMapping.  Explicit values only (defaults are fine), every element of a
    constant, a map or a time series; the first bad element is named.  The values are screened from their database
    JSON (numpy over the numbers); only a value with a hit is parsed.  Errors (one FlexToolConfigError listing all):

    * unit / connection ``efficiency`` ≤ 0 (no output, or paid to run; a storage's is the storage view's, which
      refuses it when it builds the view, before these checks);
    * unit ``min_load`` outside [0, 1]; ``availability`` < 0 (unit, connection, node, storage); storage
      ``storage_state_start`` / ``_end`` / ``_reference_value`` outside [0, 1] (shares of the energy capacity);
    * ``ramp_speed_up`` / ``ramp_speed_down`` (unit__inputNode, unit__outputNode) below 0, or 0 on an arc whose
      ``ramp_method`` (explicit or the default) is ``ramp_limit`` or ``both`` (no change of the flow at all; empty is
      no limit in that direction); on such an arc also a speed that comes from the parameter's default value;
    * unit__outputNode ``capacity_max_coeff`` < 0;
    * a minimum above its maximum, both explicit, when the entity's ``invest_method`` uses the pair:
      ``invest_min/max_period``, ``retire_min/max_period``, ``cumulative_min/max_capacity`` (per period: a constant
      applies to every period, a period that only one of the two names is not compared), ``invest_min/max_total``,
      ``retire_min/max_total`` (unit, connection, node, storage, group); the problem would be infeasible;
    * a maximum the entity's ``invest_method`` (its own, or the parameter's default) reads and the scenario does not
      give (:func:`_missing_maxima`, :data:`REQUIRED_MAXIMA`; unit, connection, storage, group); 0 and ``inf`` are
      values;
    * a capacity margin, inertia limit or non-synchronous limit that a group switches on and the scenario does not
      give (:func:`_missing_group_limits`);
    * ``lifetime_technical`` or ``payback_time`` ≤ 0 on a unit / connection / node that can invest or retire
      (``invest_method`` other than ``not_allowed``): the investment would be charged for no years.
    * no ``lifetime_technical`` on a unit / connection / node whose annuity needs it (:func:`_missing_lifetime`):
      investing with an ``invest_cost`` or retiring with a ``net_salvage_value`` (without ``payback_time``); without
      a ``lifetime_technical`` the capacity never reaches an end of life, whatever its ``lifetime_method``;
    * ``discount_rate`` < 0 (unit / connection / node); 0 is the straight-line annuity.
    * ``life_extension_years`` ≤ 0 (charged for no years), ``life_extension_cost`` < 0, only one of the two on an
      entity, or either on a ``reinvest_automatic`` entity (:func:`_life_extension_pairs`; an extension needs both,
      and only capacity that retires at its end of life is extended).
    * the age of existing capacity (:func:`_existing_age_errors`): ``age_at_model_start`` and ``build_year`` on one
      entity, a ``build_year`` without ``model.start_year`` or after it, a negative ``age_at_model_start``, models
      of the scenario with different ``start_year``.

    ``existing`` as a time series, keyed by time steps or by numbers is :func:`validate_period_keys`'.

    The values are read as the user gave them (:class:`_UserRows`): a storage is checked and named as the
    ``storage`` with its own parameter names, never by the node or the internal parts the storage view projects it
    into (node / unit / connection checks apply to the storage under the names of :data:`NODE_PARAMETERS`).

    Warnings: ``availability`` above 1.5 (entered as percent?); connection ``efficiency`` > 1 (creates energy);
    ``virtual_unitsize`` ≤ 0 (ignored; a storage's ``unit_size_energy``); ``existing`` < 0
    (unit, connection, node, a storage's ``number_of_existing_storages``; :data:`_NEGATIVE_EXISTING`):
    supported (a unit with a negative capacity is an "anti-energy" unit), but more often a typing mistake, and with
    a profile, min_load or invest / retire limits it can make the problem infeasible; a life extension on an entity
    without ``lifetime_technical`` (never extended).  Profiles above 1.5 are
    :func:`warn_profiles_as_percent`' (after the read).  The warnings (W-0222..W-0226) are coded.
    """
    src = _UserRows(src)
    errors: list[str] = []

    def scan(cls: str, param: str, checks, only: set[str] | None = None) -> None:
        """``checks``: ``[(bad, message, sink), ...]`` on the values of ``cls.param`` (one read per value); *sink* is
        ``errors`` or a warning code (``message`` then unused: the registry has the text)."""
        for pv in _pv_rows(src, cls, param):
            if pv["type"] is None:
                continue
            name = ", ".join(pv["entity_byname"])
            if only is not None and name not in only:
                continue
            numbers = _raw_numbers(pv["value"], pv["type"])
            for bad, message, sink in checks:
                hit = _bad_hit(pv, bad, numbers)
                if hit is None:
                    continue
                value = f"{pv['parameter_definition_name']} = {hit[1]:g} {_where(pv['alternative_name'], hit[0])}"
                if isinstance(sink, str):
                    run_warnings.warn(sink, name, cls=cls, details={name: value})
                else:
                    sink.append(f"{cls} '{name}' {value}: " + message)

    scan("unit", "efficiency", [(lambda v: v <= 0.0,
         "efficiency must be above 0 (0 gives no output, a negative value pays the unit to run). Use a "
         "fraction such as 0.4.", errors)])
    scan("connection", "efficiency", [
        (lambda v: v <= 0.0, "efficiency must be above 0 (0 gives no output, a negative value pays the unit to "
         "run). Use a fraction such as 0.4.", errors),
        (lambda v: v > 1.0, "", "W-0222")])
    scan("unit", "min_load", [(lambda v: (v < 0.0) | (v > 1.0),
         "min_load is a share of the online capacity and must lie in [0, 1] (e.g. 0.3 for 30 %).", errors)])
    for cls in _CAPACITY_CLASSES:
        scan(cls, "availability", [
            (lambda v: v < 0.0, "availability must be 0 or above.", errors),
            (lambda v: v > _PERCENT_SUSPECT, "", "W-0226")])
    scan("unit__outputNode", "capacity_max_coeff", [(lambda v: v < 0.0,
         "capacity_max_coeff must be 0 or above (it is the share of the capacity this output may use).", errors)])
    for cls in _CAPACITY_CLASSES:
        scan(cls, "virtual_unitsize", [(lambda v: v <= 0.0, "", "W-0224")])
    for name in _STORAGE_SHARES:
        scan("storage", name, [(lambda v: (v < 0.0) | (v > 1.0),
             f"{name} is a share of the storage's energy capacity and must lie in [0, 1] (e.g. 0.5 for half full).",
             errors)])
    for cls in ("unit__inputNode", "unit__outputNode"):
        db = getattr(src, "_db", src)
        default = parameter_definition_default(db, cls, "ramp_method")
        methods = _str_values(src, cls, "ramp_method")
        limited = {", ".join(ent["entity_byname"]) for ent in db.find_entities(entity_class_name=cls)
                   if methods.get(tuple(ent["entity_byname"]), str(default)) in RAMP_LIMIT_METHOD}
        for name in ("ramp_speed_up", "ramp_speed_down"):
            negative = (f"{name} must be above 0 (a share of the capacity per minute); leave it empty for no limit in "
                        "that direction.")
            zero = (f"{name} 0 with ramp_method ramp_limit or both is not supported (the flow could not change); give "
                    "a positive speed (a share of the capacity per minute), or leave it empty for no limit in that "
                    "direction.")
            scan(cls, name, [(lambda v: v < 0.0, negative, errors)])
            scan(cls, name, [(lambda v: v == 0.0, zero, errors)], only=limited)
            speed = parameter_definition_default(db, cls, name)
            if isinstance(speed, (int, float)) and speed <= 0.0:
                own = {", ".join(pv["entity_byname"]) for pv in _pv_rows(src, cls, name) if pv["type"] is not None}
                errors.extend(f"{cls} '{arc}' {name} = {speed:g} (the default): {zero if speed == 0.0 else negative}"
                              for arc in sorted(limited - own))
    for cls in _NEGATIVE_EXISTING:
        scan(cls, "existing", [(lambda v: v < 0.0, "", "W-0223")])

    methods: dict[str, dict[str, str]] = {
        cls: {k[0]: v for k, v in _str_values(src, cls, "invest_method").items()}
        for cls in (*_CAPACITY_CLASSES, "group")}
    for cls in (*_CAPACITY_CLASSES, "group"):
        for lo, hi, word, kind in _INVEST_PAIRS:
            using = {e for e, m in methods[cls].items() if word in m and kind in m}
            if not using:
                continue
            mins = {pv["entity_byname"][0]: pv for pv in _pv_rows(src, cls, lo) if pv["type"] is not None}
            maxs = {pv["entity_byname"][0]: pv for pv in _pv_rows(src, cls, hi) if pv["type"] is not None}
            for ent in sorted(using & set(mins) & set(maxs)):
                a = _keyed_numbers(_parsed_then_evict(mins[ent]))
                b = _keyed_numbers(_parsed_then_evict(maxs[ent]))
                if a is None or b is None:
                    continue
                if "" in a and "" not in b:
                    a = dict.fromkeys(b, a[""])
                elif "" in b and "" not in a:
                    b = dict.fromkeys(a, b[""])
                for key in [k for k in a if k in b]:
                    if a[key] > b[key] + 1e-9 * max(1.0, abs(b[key])):
                        at = f" in period {key}" if key else ""
                        errors.append(
                            f"{cls} '{ent}' {lo} = {a[key]:g} is above {hi} = {b[key]:g}{at} (alternatives "
                            f"'{mins[ent]['alternative_name']}', '{maxs[ent]['alternative_name']}'; invest_method "
                            f"{methods[cls][ent]}): no capacity can meet both, so the problem is infeasible. Lower "
                            f"{lo} or raise {hi}.")
                        break

    for cls in ("unit", "connection", "storage", "group"):  # a node has no invest_method of its own
        errors.extend(_missing_maxima(src, cls))
    errors.extend(_missing_group_limits(src))
    for cls in _CAPACITY_CLASSES:
        investing = {e for e, m in methods[cls].items() if m != "not_allowed"}
        for name in (LIFETIME_TECHNICAL, PAYBACK_TIME):
            scan(cls, name, [(lambda v: v <= 0.0,
                 f"{name} must be above 0 when the {cls} can invest or retire; with 0 the investment is charged for "
                 f"no years. Give the {name} in years.", errors)], only=investing)
        scan(cls, "discount_rate", [(lambda v: v < 0.0,
             "discount_rate must be 0 or above (0 gives the straight-line annuity invest_cost / payback_time).",
             errors)])
        errors.extend(_missing_lifetime(src, cls, methods[cls]))
        scan(cls, LIFE_EXTENSION_YEARS, [(lambda v: v <= 0.0,
             f"{LIFE_EXTENSION_YEARS} must be above 0; with 0 the extension is charged for no years. Give the "
             f"{LIFE_EXTENSION_YEARS} in years.", errors)])
        scan(cls, LIFE_EXTENSION_COST, [(lambda v: v < 0.0,
             f"{LIFE_EXTENSION_COST} must be 0 or above (a negative cost pays the capacity to be extended).", errors)])
        _life_extension_pairs(src, cls, errors)
    errors.extend(_existing_age_errors(src))

    if errors:
        raise FlexToolConfigError("Input values out of range:\n  " + "\n  ".join(errors))


def warn_profiles_as_percent(src) -> None:
    """Warn about a profile above 1.5 that limits a unit flow (#170: capacity factors entered as percent, 35 for
    0.35).  Capacity factors slightly above 1 (rounding, over-performance in measured or reanalysis series) are
    common and not reported.

    Profiles of ``unit__node__profile`` links with ``profile_method`` (authored or the default) ``upper_limit`` or
    ``fixed`` only.  Every stored value of such a profile is screened, whatever its shape (constant, period map,
    time series, period x time, stochastic): the numbers are read from the value's database JSON
    (:func:`_raw_numbers`) and only a value with a hit is parsed, to name the alternative and the first key above
    1.5.  ``src``: the scenario-filtered ``SpineDBBackend`` or a DatabaseMapping."""
    db = getattr(src, "_db", src)
    authored = _str_values(src, "unit__node__profile", "profile_method")
    default = parameter_definition_default(db, "unit__node__profile", "profile_method")
    limiting = {ent["entity_byname"][2] for ent in db.find_entities(entity_class_name="unit__node__profile")
                if authored.get(tuple(ent["entity_byname"]), str(default)) in ("upper_limit", "fixed")}
    if not limiting:
        return
    for pv in _pv_rows(src, "profile", "profile"):
        if pv["type"] is None or pv["entity_byname"][0] not in limiting:
            continue
        hit = _bad_hit(pv, lambda v: v > _PERCENT_SUSPECT)
        if hit is not None:
            name = pv["entity_byname"][0]
            run_warnings.warn("W-0307", name, details={name: f"{hit[1]:g} {_where(pv['alternative_name'], hit[0])}"})
