"""The investment limits of a storage's old parts in its conversion (:mod:`flextool.update_flextool.flatten_storages`).

A part's (connection's or unit's) limits count its flow capacity [MW]; the storage's parameters of the same names
count its energy [MWh], and a built-in storage's flow capacity has no limits of its own.  A limit the old model did not
use is left out.  For a part whose investment a tie constraint ties to the energy's (invested part = r x invested
energy in every period), an investment limit F is the energy limit F / r, combined with the storage's own: the smaller
maximum, the larger minimum (:data:`TIED_LIMITS`).
"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING

from spinedb_api import Map

from flextool.engine.preprocess.params._existing import LIMIT_METHODS
from flextool.update_flextool.db_migration.common import _same
from flextool.update_flextool.db_migration.v85 import _fmt

if TYPE_CHECKING:
    from flextool.update_flextool.flatten_storages import Converted, _Plan

#: The investment and retirement limits of a part: they count its flow capacity [MW], where the storage's of the same
#: name count its energy [MWh], and a built-in storage's flow capacity has no limits of its own.  The engine reads each
#: only under these ``invest_method`` values: under the others the old model ignores it, and it is not carried
#: (``_Plan.per_scenario``).
PART_LIMITS: dict[str, frozenset[str]] = LIMIT_METHODS
#: The part limits a tie constraint makes energy limits: invested part = r x invested energy in every period, so a part
#: limit F is the energy limit F / r, combined with the storage's own (the smaller maximum, the larger minimum).  A
#: tied storage cannot retire (``_Plan.tie_sizes``), so the retirement and cumulative limits never act on one.
TIED_LIMITS: frozenset[str] = frozenset({"invest_max_period", "invest_min_period", "invest_max_total",
                                         "invest_min_total"})


def _leaves(value) -> list[float]:
    """The numbers of a constant or a (nested) map of the database."""
    if isinstance(value, Map):
        return [x for v in value.values for x in _leaves(v)]
    return [float(value)] if isinstance(value, (int, float)) and not isinstance(value, bool) else []


def map_depth(value) -> int:
    """The number of index levels of *value* (0 for a constant), the deepest branch counted."""
    return 1 + max((map_depth(v) for v in value.values), default=0) if isinstance(value, Map) else 0


def _apply(value, fn):
    """*fn* of every number of *value* (a constant or a nested map; keys and index names kept)."""
    if isinstance(value, Map):
        return Map(list(value.indexes), [_apply(v, fn) for v in value.values], index_name=value.index_name)
    return fn(float(value))


def _limit_acts(param: str, value) -> bool:
    """Whether the limit *param* = *value* gives a row: a maximum other than ``inf``, a minimum above 0 (the
    engine leaves out the rows of ``inf`` and of 0 / ``-inf``; the capacities and decisions are never negative)."""
    leaves = _leaves(value)
    if "_min_" in param:
        return any(v > 0.0 for v in leaves)
    return any(v != math.inf for v in leaves)


def _combine(limit: str, values: list):
    """The tightest of the limits *values* of *limit* (constants or period maps; ``None`` entries skipped): the
    smallest maximum or the largest minimum, period by period (a constant applies to every period).  ``None`` when
    no value is given."""
    values = [v for v in values if v is not None]
    if not values:
        return None
    pick = max if "_min_" in limit else min
    maps = [v for v in values if isinstance(v, Map)]
    if not maps:
        return float(pick(float(v) for v in values))
    consts = [float(v) for v in values if not isinstance(v, Map)]
    keys: dict[str, object] = {}
    for m in maps:
        for k in m.indexes:
            keys.setdefault(str(k), k)
    out = []
    for key in keys:
        found = [float(m.values[list(map(str, m.indexes)).index(key)]) for m in maps if key in map(str, m.indexes)]
        out.append(pick(found + consts))
    return Map(list(keys.values()), out, index_name=maps[0].index_name)


def carry_limits(plan: "_Plan", conv: "Converted") -> None:
    """Each tied part's investment limit that acts (:attr:`_Plan.carried`) as the energy limit it implies: part limit
    F / r_p, combined with the storage's own value of the same alternative (:func:`_combine`).  Written in each
    alternative that gives the part's value; :func:`check_limits` checks every scenario (a combination the
    alternatives cannot express is refused there)."""
    d, st = plan.d, ("storage", (plan.s,))
    for limit in sorted({limit for _p, limit in plan.carried}):
        parts = sorted(p for p, name in plan.carried if name == limit)
        sources = {p: d.by_alt(*plan.invest_parts()[p], limit) for p in parts}
        own = d.by_alt(*st, limit)
        for alt in sorted(set().union(*sources.values())):
            given = {p: src[alt] for p, src in sources.items() if alt in src}
            if any(map_depth(v) > 1 for v in (own.get(alt), *given.values())):
                plan.refuse(f"its {limit} or a part's is neither a constant nor a period map ({alt})")
                continue
            scaled = [_apply(v, lambda x, r=plan.ratios[p]: x / r) for p, v in given.items()]
            conv.writes[(*st, limit, alt)] = _combine(limit, [own.get(alt), *scaled])
            conv.origins[(*st, limit, alt)] = " and ".join(
                [f"{cls} {b[0]} {limit} / {plan.ratios[p]:g}" for p in given
                 for cls, b in (plan.invest_parts()[p],)] + (["the storage's own"] if alt in own else []))
        names = ", ".join(f"{cls} {b[0]}" for p in parts for cls, b in (plan.invest_parts()[p],))
        conv.notes.append(f"{limit} of {names} limits the flow capacity; tied to the energy, it is the energy limit "
                          f"{limit} / the tie ratio, written with the storage's own as the "
                          f"{'larger minimum' if '_min_' in limit else 'smaller maximum'}")
    plan.stop()


def check_limits(plan: "_Plan", alts: list[str], conv: "Converted") -> list[str]:
    """The problems of the carried limits in a scenario (*alts*): the storage's limit that acts must be the
    tightest of its own and each tied part's F / r_p that acted in the old model."""
    d, st = plan.d, ("storage", (plan.s,))
    method = d.resolve(*st, "invest_method", alts)
    problems = []
    for limit in sorted({limit for _p, limit in plan.carried}):
        methods = PART_LIMITS[limit]

        def acting(value, m, limit=limit, methods=methods):
            return value if value is not None and m in methods and _limit_acts(limit, value) else None

        wants = [acting(d.resolve(*st, limit, alts), method)]
        for p in sorted(p for p, name in plan.carried if name == limit):
            cls, b = plan.invest_parts()[p]
            v = acting(d.resolve(cls, b, limit, alts), d.resolve(cls, b, "invest_method", alts))
            wants.append(None if v is None else _apply(v, lambda x, r=plan.ratios[p]: x / r))
        want = _combine(limit, wants)
        got = acting(d.resolve(*st, limit, alts, conv.writes), method)
        if want is not None and method not in methods:
            problems.append(f"its invest_method {method} does not read {limit}, which would carry the flow "
                            "limit of a part")
        elif not _same(got, want):
            problems.append(f"its {limit} would be {_fmt(got)} where the old model limits the energy to "
                            f"{_fmt(want)}")
    return problems
