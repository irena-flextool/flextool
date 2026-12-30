"""Storages with values, profile links (#104) and the basic value checks (#170): values that make no sense, or are
almost surely a typing mistake, and profiles entered as percent.

Part of :mod:`flextool.input_derivation._validators` (see the package docstring)."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from flextool.engine.input._lifetime_roles import (
    AGE_AT_MODEL_START,
    BUILD_YEAR,
    LIFE_EXTENSION_COST,
    LIFE_EXTENSION_YEARS,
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
from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.engine.preprocess.params._existing import (
    DIVEST_NOT_ALLOWED,
    INVEST_NOT_ALLOWED,
)
from flextool import run_warnings
from flextool.input_derivation._method_constants import RAMP_LIMIT_METHOD
from flextool.input_derivation._validators._common import (
    _where,
    first_bad,
    keyed_numbers,
    own_name,
    own_values,
    texts,
    with_value,
)
from flextool.input_derivation._validators._limits import missing_limits
from flextool.input_derivation._validators._time_facts import SolveFacts, rows

if TYPE_CHECKING:
    from flextool.engine.input._storage_view import StorageView
    from flextool.input_data import InputData


# ---------------------------------------------------------------------------
# Profile links, zero conversion coefficients and basic value checks (#104, #213, #170).  Called once per run from
# ``input_derivation.run`` before the parameter read.  Errors are gathered and raised in one FlexToolConfigError;
# warnings are coded (:mod:`flextool.run_warnings`), one line per code for the pass.


def warn_inactive_storages(data: InputData) -> None:
    """Warning W-0318 for each storage with a value in an alternative of the scenario that the scenario leaves out
    while its node is in the scenario: data the user gave is silently absent from the model."""
    whole, used = data.whole, set(data.alternatives)
    storages, nodes = set(data.entities("storage")), set(data.entities("node"))
    linked = {storage: node for storage, node in whole.entities["storage__node"]
              if not used.isdisjoint(whole.storage_alternatives.get((storage,), ()))}
    off = sorted(storage for storage, node in linked.items() if (storage,) not in storages and (node,) in nodes)
    run_warnings.warn_grouped("W-0318", off, details={s: f"node {linked[s]} is active" for s in off})


_PROFILE_LINKS = (
    # (class, what the profile holds at 0)
    ("unit__node__profile", "the flow"),
    ("connection__profile", "the flow"),
    ("node__profile", "the storage state"),
)


def validate_profile_links(data: InputData, modelled: InputData, view: StorageView) -> None:
    """Check the links that apply a profile to a flow or a storage state (#104).

    An error: a ``unit__node__profile`` / ``connection__profile`` / ``node__profile`` link whose ``profile_method``
    (its own, or the default ``upper_limit``) is ``upper_limit`` or ``fixed`` and whose profile has no ``profile``
    value in the scenario.  A profile without a value is 0, so the link holds the flow (the storage state) at 0.
    ``lower_limit`` without a value is a floor of 0 and is allowed (a documented way to switch a link off in a
    scenario); so is ``none``.

    A link that *view* makes from ``storage__profile(S, p)`` (on the storage's node, its internal state
    node, unit or connection) is named and judged as the user entered it: ``storage__profile (S, p)`` with that
    link's own ``profile_method``.

    *data* is the input as the user gave it, *modelled* the same with the storages as the engine models them
    (``with_storages``, which gives *view* too).  The error names the alternatives of the database that hold the profile's
    value.  Only the links whose entities are in the scenario are checked.
    """
    with_data = with_value(data.values("profile", "profile"))
    present = {cls: set(modelled.entities(cls)) for cls in ("unit", "connection", "node", "profile")}
    # The links of the storages: ``{(class, link): (storage, profile)}``, named and judged by the storage__profile link
    # the user entered.
    entered = {(cls, tuple(elements)): key for key, (cls, elements, _method, _sink) in view.profile_links.items()}
    entered_method = texts(data.values("storage__profile", "profile_method"))
    entered_default = str(data.definition("storage__profile", "profile_method").default)
    errors: list[str] = []
    for link_class, held in _PROFILE_LINKS:
        authored = texts(modelled.values(link_class, "profile_method"))
        default = str(modelled.definition(link_class, "profile_method").default)
        owner = link_class.split("__")[0]
        for link in sorted(modelled.entities(link_class)):
            if link[:1] not in present[owner] or link[-1:] not in present["profile"]:
                continue
            profile = link[-1]
            method, explicit = authored.get(link, default), link in authored
            shown_class, shown = link_class, link
            key = entered.get((link_class, link))
            if key is not None:
                shown_class, shown = "storage__profile", key
                method, explicit = entered_method.get(key, entered_default), key in entered_method
            name = f"{shown_class} ({', '.join(shown)})"
            if method in ("upper_limit", "fixed") and (profile,) not in with_data:
                elsewhere = data.whole.profile_alternatives.get((profile,))
                if elsewhere:
                    alts = ", ".join(f"'{a}'" for a in elsewhere)
                    where = (f"profile '{profile}' has no value in this scenario: its value is only in alternative "
                             f"{alts}, which the scenario does not include")
                    fix = (f"Add alternative {alts} to the scenario, give the profile a value in an alternative of "
                           "the scenario")
                else:
                    where = f"profile '{profile}' has no value in any alternative"
                    fix = "Give the profile a value in an alternative of the scenario"
                how = "profile_method is " + (method if explicit else f"{method} (the default)")
                errors.append(f"{name}: {where}, so it holds {held} at 0 ({how}). {fix}, set profile_method "
                              "lower_limit or none, or remove the link.")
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


# Shares entered as percent: a share above this is reported.  Capacity factors slightly above 1 (rounding,
# over-performance in measured or reanalysis series) are common; only percent data reaches 1.5.
_PERCENT_SUSPECT = 1.5


#: The classes of the capacity checks: the processes and the storages (under their own names).  A node has no capacity.
_CAPACITY_CLASSES = ("unit", "connection", "storage")

#: The storage shares documented as between 0 and 1.
_STORAGE_SHARES = ("storage_state_start", "storage_state_end", "storage_state_reference_value")


# invest_method values that forbid investing / retiring: the one definition in preprocess/params/_existing.py.
_NO_INVEST = INVEST_NOT_ALLOWED
_NO_RETIRE = DIVEST_NOT_ALLOWED
_BOUNDED_LIFETIME = frozenset((REINVEST_CHOICE, NO_REINVESTMENT))


def _entities_with(data: InputData, cls: str) -> Callable[[str], set[str]]:
    """``entities_with`` of :func:`role_sources` for ``cls``: the entities with an explicit value of a parameter."""
    return lambda name: {entity[0] for entity in with_value(own_values(data, cls, name))}


def _constants(data: InputData, cls: str, param: str) -> dict[str, tuple[float, str | None]]:
    """``{entity: (value, alternative)}`` of the explicit numeric constants of ``cls.param`` (a map is the
    parameter-shape check's)."""
    return {entity[0]: (value, alternative) for entity, alternative, value in rows(own_values(data, cls, param))
            if isinstance(value, float)}


def _existing_age_errors(data: InputData) -> list[str]:
    """Errors for an undefined age of existing capacity (:func:`._lifetime_roles.existing_age`, explicit values),
    each naming its alternatives, and for models of the scenario with different ``start_year``."""
    errors: list[str] = []
    starts = _constants(data, "model", START_YEAR)
    if len({v for v, _ in starts.values()}) > 1:
        errors.append("model.start_year differs between the models of the scenario: " + ", ".join(
            f"{m} {v:g} (alternative '{alt}')" for m, (v, alt) in sorted(starts.items()))
            + "; give the models one start year.")
    start = next(iter(starts.values()))[0] if starts else None
    for cls in _CAPACITY_CLASSES:
        ages = _constants(data, cls, AGE_AT_MODEL_START)
        built = _constants(data, cls, BUILD_YEAR)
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


def _missing_lifetime(data: InputData, cls: str, methods: dict[str, str]) -> list[str]:
    """Errors for the ``cls`` entities whose annuity needs a payback time and has none: investing with a non-zero
    ``invest_cost``, or retiring with a non-zero net salvage value, without ``payback_time`` or
    ``lifetime_technical`` (read under the name the entity gives it, :func:`role_sources`).  An entity without a
    ``lifetime_technical`` never reaches an end of life, whatever its ``lifetime_method``
    (:func:`._lifetime_roles.resolve_lifetime_method`), so the lifetime window needs none.
    """
    def nonzero(param: str) -> set[str]:
        return {hit.entity[0] for hit in first_bad(own_values(data, cls, param), lambda v: v != 0.0)}

    with_payback = set(role_sources(PAYBACK_TIME, _entities_with(data, cls)))
    invest_cost = nonzero("invest_cost")
    cost_name = "invest_cost"
    if cls == "storage":
        invest_cost |= nonzero("invest_cost_flow")  # the storage's flow capacity is invested too
        cost_name = "invest_cost_energy or invest_cost_flow"
    salvage = nonzero(NET_SALVAGE_VALUE)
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


def _life_extension_pairs(data: InputData, cls: str, errors: list[str]) -> None:
    """The life-extension checks of the ``cls`` entities: an error for an entity that gives only one of
    ``life_extension_cost`` / ``life_extension_years`` (the extension needs both) and for one whose
    ``lifetime_method`` is ``reinvest_automatic`` (its capacity is replaced at its end of
    life, so an extension would be ignored), a warning for one that gives both but no ``lifetime_technical`` (its
    capacity never reaches an end of life, so there is nothing to extend: W-0225)."""
    entities_with = _entities_with(data, cls)
    cost, years = entities_with(LIFE_EXTENSION_COST), entities_with(LIFE_EXTENSION_YEARS)
    with_life = entities_with(LIFETIME_TECHNICAL)
    methods = {k[0]: v for k, v in texts(own_values(data, cls, "lifetime_method")).items()}
    automatic = sorted(e for e in (cost | years) & with_life
                       if resolve_lifetime_method(methods.get(e), e in with_life)
                       not in _BOUNDED_LIFETIME)
    for ent in automatic:
        given = " and ".join(name for name, ents in ((LIFE_EXTENSION_COST, cost), (LIFE_EXTENSION_YEARS, years))
                             if ent in ents)
        errors.append(f"{cls} '{ent}' has {given} but lifetime_method {methods[ent]}: its capacity is replaced "
                      "at the end of its life, so it is never extended. Set lifetime_method "
                      "reinvest_choice or no_reinvestment to extend it, or remove the life extension.")
    for ent in sorted(cost ^ years):
        given, missing = ((LIFE_EXTENSION_COST, LIFE_EXTENSION_YEARS) if ent in cost
                          else (LIFE_EXTENSION_YEARS, LIFE_EXTENSION_COST))
        errors.append(f"{cls} '{ent}' has a {given} but no {missing}: a life extension needs both. Give the "
                      f"{missing}, or remove the {given}.")
    lifeless = sorted((cost & years) - entities_with(LIFETIME_TECHNICAL))
    if lifeless:
        run_warnings.warn_grouped("W-0225", lifeless, cls=cls)


def validate_basic_sanity(data: InputData, modelled: InputData, solves: SolveFacts) -> None:
    """Values that make no sense, or are almost surely a typing mistake (#170).

    Explicit values only (defaults are fine), every element of a constant, a map or a time series; the first bad element
    is named (:func:`._common.first_bad`).  Errors (one FlexToolConfigError listing all):

    * unit / connection ``efficiency`` ≤ 0 (no output, or paid to run; a storage's is the storage view's, which
      refuses it when it builds the view, before these checks);
    * unit ``min_load`` outside [0, 1]; ``availability`` < 0 (unit, connection, storage); storage
      ``storage_state_start`` / ``_end`` / ``_reference_value`` outside [0, 1] (shares of the energy capacity);
    * ``ramp_speed_up`` / ``ramp_speed_down`` (unit__inputNode, unit__outputNode) below 0, or 0 on an arc whose
      ``ramp_method`` (explicit or the default) is ``ramp_limit`` or ``both`` (no change of the flow at all; empty is
      no limit in that direction);
    * unit__outputNode ``max_share_of_capacity`` < 0;
    * a minimum above its maximum, both explicit, when the entity's ``invest_method`` uses the pair:
      ``invest_min/max_period``, ``retire_min/max_period``, ``cumulative_min/max_capacity`` (per period: a constant
      applies to every period, a period that only one of the two names is not compared), ``invest_min/max_total``,
      ``retire_min/max_total`` (unit, connection, storage, group); the problem would be infeasible;
    * a maximum the ``invest_method`` of a unit, connection, storage or group reads, or a capacity margin, inertia
      limit or non-synchronous limit that a group switches on, that would act and is not given
      (:func:`._limits.missing_limits`); 0 and ``inf`` are values;
    * ``lifetime_technical`` or ``payback_time`` ≤ 0 on a unit / connection / storage that can invest or retire
      (``invest_method`` other than ``not_allowed``): the investment would be charged for no years.
    * no ``lifetime_technical`` on a unit / connection / storage whose annuity needs it (:func:`_missing_lifetime`):
      investing with an ``invest_cost`` or retiring with a ``net_salvage_value`` (without ``payback_time``); without
      a ``lifetime_technical`` the capacity never reaches an end of life, whatever its ``lifetime_method``;
    * ``discount_rate`` < 0 (unit / connection / storage); 0 is the straight-line annuity.
    * ``life_extension_years`` ≤ 0 (charged for no years), ``life_extension_cost`` < 0, only one of the two on an
      entity, or either on a ``reinvest_automatic`` entity (:func:`_life_extension_pairs`; an extension needs both,
      and only capacity that retires at its end of life is extended).
    * the age of existing capacity (:func:`_existing_age_errors`): ``age_at_model_start`` and ``build_year`` on one
      entity, a ``build_year`` without ``model.start_year`` or after it, a negative ``age_at_model_start``, models
      of the scenario with different ``start_year``.

    ``existing`` as a time series, keyed by time steps or by numbers is :func:`validate_period_keys`'.

    The values are read from *data*, the input as the user gave it: a storage is checked and named as the ``storage``
    with its own parameter names (:func:`._common.own_name`), never by the node or the internal parts the engine models it
    with.  Only :func:`._limits.missing_limits` reads *modelled*, the input after ``with_storages``.

    Warnings: ``availability`` above 1.5 (entered as percent?); connection ``efficiency`` > 1 (creates energy);
    ``virtual_unitsize`` ≤ 0 (ignored; a storage's ``unit_size_energy``); ``existing`` < 0 (unit, connection, a
    storage's ``number_of_existing_storages``): supported (a unit with a negative capacity is an "anti-energy" unit), but
    more often a typing mistake, and with a profile, min_load or invest / retire limits it can make the problem
    infeasible; a life extension on an entity without ``lifetime_technical`` (never extended).  Profiles above 1.5 are
    :func:`warn_profiles_as_percent`' (after the read).  The warnings (W-0222..W-0226) are coded.
    """
    errors: list[str] = []

    def scan(cls: str, param: str, bad, message: str, *, code: str = "", only: set[str] | None = None) -> None:
        """Each value of ``cls.param`` (of the entities *only*) with a number for which *bad* holds: an error with
        *message*, or the warning *code* (the registry has its text)."""
        for hit in first_bad(own_values(data, cls, param), bad):
            name = ", ".join(hit.entity)
            if only is not None and name not in only:
                continue
            value = f"{own_name(cls, param)} = {hit.number:g} {_where(hit.alternative, hit.key)}"
            if code:
                run_warnings.warn(code, name, cls=cls, details={name: value})
            else:
                errors.append(f"{cls} '{name}' {value}: " + message)

    for cls in ("unit", "connection"):
        scan(cls, "efficiency", lambda v: v <= 0.0,
             "efficiency must be above 0 (0 gives no output, a negative value pays the unit to run). Use a fraction such as "
             "0.4.")
    scan("connection", "efficiency", lambda v: v > 1.0, "", code="W-0222")
    scan("unit", "min_load", lambda v: (v < 0.0) | (v > 1.0),
         "min_load is a share of the online capacity and must lie in [0, 1] (e.g. 0.3 for 30 %).")
    for cls in _CAPACITY_CLASSES:
        scan(cls, "availability", lambda v: v < 0.0, "availability must be 0 or above.")
        scan(cls, "availability", lambda v: v > _PERCENT_SUSPECT, "", code="W-0226")
    scan("unit__outputNode", "max_share_of_capacity", lambda v: v < 0.0,
         "max_share_of_capacity must be 0 or above (it is the share of the capacity this output may use).")
    for cls in _CAPACITY_CLASSES:
        scan(cls, "virtual_unitsize", lambda v: v <= 0.0, "", code="W-0224")
    for name in _STORAGE_SHARES:
        scan("storage", name, lambda v: (v < 0.0) | (v > 1.0),
             f"{name} is a share of the storage's energy capacity and must lie in [0, 1] (e.g. 0.5 for half full).")
    for cls in ("unit__inputNode", "unit__outputNode"):
        default = str(data.definition(cls, "ramp_method").default)
        ramp_methods = texts(data.values(cls, "ramp_method"))
        limited = {", ".join(arc) for arc in data.entities(cls) if ramp_methods.get(arc, default) in RAMP_LIMIT_METHOD}
        for name in ("ramp_speed_up", "ramp_speed_down"):
            scan(cls, name, lambda v: v < 0.0,
                 f"{name} must be above 0 (a share of the capacity per minute); leave it empty for no limit in "
                 "that direction.")
            scan(cls, name, lambda v: v == 0.0,
                 f"{name} 0 with ramp_method ramp_limit or both is not supported (the flow could not change); give "
                 "a positive speed (a share of the capacity per minute), or leave it empty for no limit in that "
                 "direction.", only=limited)
    for cls in _CAPACITY_CLASSES:
        scan(cls, "existing", lambda v: v < 0.0, "", code="W-0223")

    methods: dict[str, dict[str, str]] = {
        cls: {k[0]: v for k, v in texts(own_values(data, cls, "invest_method")).items()}
        for cls in (*_CAPACITY_CLASSES, "group")}
    for cls in (*_CAPACITY_CLASSES, "group"):
        for lo, hi, word, kind in _INVEST_PAIRS:
            using = {e for e, m in methods[cls].items() if word in m and kind in m}
            if not using:
                continue
            mins, maxs = ({entity[0]: (alternative, value)
                           for entity, alternative, value in rows(own_values(data, cls, name))} for name in (lo, hi))
            for ent in sorted(using & set(mins) & set(maxs)):
                a, b = keyed_numbers(mins[ent][1]), keyed_numbers(maxs[ent][1])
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
                            f"'{mins[ent][0]}', '{maxs[ent][0]}'; invest_method "
                            f"{methods[cls][ent]}): no capacity can meet both, so the problem is infeasible. Lower "
                            f"{lo} or raise {hi}.")
                        break

    errors.extend(missing_limits(data, modelled, solves))
    for cls in _CAPACITY_CLASSES:
        investing = {e for e, m in methods[cls].items() if m != "not_allowed"}
        for name in (LIFETIME_TECHNICAL, PAYBACK_TIME):
            scan(cls, name, lambda v: v <= 0.0,
                 f"{name} must be above 0 when the {cls} can invest or retire; with 0 the investment is charged for "
                 f"no years. Give the {name} in years.", only=investing)
        scan(cls, "discount_rate", lambda v: v < 0.0,
             "discount_rate must be 0 or above (0 gives the straight-line annuity invest_cost / payback_time).")
        errors.extend(_missing_lifetime(data, cls, methods[cls]))
        scan(cls, LIFE_EXTENSION_YEARS, lambda v: v <= 0.0,
             f"{LIFE_EXTENSION_YEARS} must be above 0; with 0 the extension is charged for no years. Give the "
             f"{LIFE_EXTENSION_YEARS} in years.")
        scan(cls, LIFE_EXTENSION_COST, lambda v: v < 0.0,
             f"{LIFE_EXTENSION_COST} must be 0 or above (a negative cost pays the capacity to be extended).")
        _life_extension_pairs(data, cls, errors)
    errors.extend(_existing_age_errors(data))

    if errors:
        raise FlexToolConfigError("Input values out of range:\n  " + "\n  ".join(errors))


def warn_profiles_as_percent(data: InputData) -> None:
    """Warn about a profile above 1.5 that limits a unit flow (#170: capacity factors entered as percent, 35 for
    0.35).  Capacity factors slightly above 1 (rounding, over-performance in measured or reanalysis series) are
    common and not reported.

    Profiles of ``unit__node__profile`` links with ``profile_method`` (authored or the default) ``upper_limit`` or
    ``fixed`` only.  Every number of such a profile is looked at, whatever its shape (constant, period map, time
    series, period x time, stochastic); the warning names the alternative and the first key above 1.5."""
    link_class = "unit__node__profile"
    authored = texts(data.values(link_class, "profile_method"))
    default = str(data.definition(link_class, "profile_method").default)
    limiting = {link[2] for link in data.entities(link_class) if authored.get(link, default) in ("upper_limit", "fixed")}
    if not limiting:
        return
    for (name,), alternative, key, number in first_bad(data.values("profile", "profile"), lambda v: v > _PERCENT_SUSPECT):
        if name in limiting:
            run_warnings.warn("W-0307", name, details={name: f"{number:g} {_where(alternative, key)}"})
