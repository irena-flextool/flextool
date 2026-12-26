"""Units of measure of nodes: the one derivation rule from a node's ``unit_of_measure`` to the units shown.

A node's ``unit_of_measure`` is the unit of its *amounts* (``A``: MWh, m3, t, MWh_th; default MWh).  FlexTool
converts nothing: the value is a label.  Time steps are hours, so the node's *rate* (``R``) is ``A`` per hour,
derived by :func:`rate_of` (MWh -> MW, MWh_th -> MW_th, m3 -> m3/h).  Unit templates use the tokens

* ``{A}``  the amount unit (``node_state``, inflow per step; ``{A}/a`` for annual results, ``CUR/{A}`` prices),
* ``{R}``  the rate unit (flows, capacities),
* ``{kR}`` / ``{kA}`` the kilo forms of the per-kW / per-kWh costs (:func:`kilo_rate` / :func:`kilo_amount`),

filled by :func:`fill`.  One quantity summed over nodes whose units differ has no unit: :data:`MIXED_UOM`
(:func:`units_of`).  A unit's capacity over outputs in different units is not a sum of mixed units but a
capacity used in a known way (:func:`capacity_units`).

The output resolver, the plot labels, the input validators and the assistant use this module, so the rule is
the same everywhere.  No dependencies: the module imports nothing from FlexTool or third-party packages.
"""
from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from enum import Enum
from typing import NamedTuple

#: The amount unit of a node without ``unit_of_measure`` (the schema default).
DEFAULT_A = "MWh"
#: The label of one quantity summed (or stacked, averaged) over nodes whose units of measure differ.  It replaces
#: the whole unit text (never ``Mixed units of measure!/a``).
MIXED_UOM = "Mixed units of measure!"
#: The provider frame (``input/node__unit_of_measure.csv``) that holds the explicit values: ``node``,
#: ``unit_of_measure``.
NODE_UNITS_FRAME = "input/node__unit_of_measure"
#: Description brackets that mark a kind of value, not a unit of measure.
NOT_UNITS = frozenset({"[choice]", "[yes/no]", "[name]", "[text]", "[version number]"})
#: The template tokens, longest first (``{kR}`` before ``{R}``).
TOKENS = ("{kR}", "{kA}", "{R}", "{A}")

#: An energy unit: watt-hours with an optional prefix and ``_<suffix>`` (``MWh``, ``kWh_th``).  A ``Wh`` inside
#: another name (``Wheat_t``) is not one.
_WATT_HOUR = re.compile(r"^([kMGT]?W)h(_.*)?$")
_MEGAWATT_HOUR = re.compile(r"^MWh(_.*)?$")
#: A value that names a rate, not an amount: ends in ``/h`` or ``/s``, or is a power unit (``W``, ``kW``,
#: ``MW``, ``GW``, ``TW``, optionally with a ``_<suffix>``).  A capital W elsewhere (``Wood_t``) is not a rate.
_RATE_LIKE = re.compile(r"(/h|/s)$|^[kMGT]?W(_.*)?$")
#: The power-unit form of :data:`_RATE_LIKE`, for the suggested amount (``MW_th`` -> ``MWh_th``).
_POWER_UNIT = re.compile(r"^([kMGT]?W)(_.*)?$")


def bracket(description: str | None) -> str | None:
    """The unit bracket a parameter description starts with (``"[MW]"``), or ``None``.

    Every parameter description of the schema starts with one (database version 78 added the missing ones).
    """
    if not description or not description.startswith("[") or "]" not in description:
        return None
    return description[: description.index("]") + 1]


def parameter_unit_text(description: str | None) -> str:
    """The unit of a parameter as its description's bracket gives it, without the brackets (``MW``, ``-``);
    empty for a marker that is no unit (:data:`NOT_UNITS`) or a description without a bracket."""
    mark = bracket(description)
    if mark is None or mark in NOT_UNITS:
        return ""
    return mark[1:-1]


def normalise(value) -> str:
    """The amount unit of a ``unit_of_measure`` value: the text stripped; empty or ``None`` -> :data:`DEFAULT_A`."""
    if value is None:
        return DEFAULT_A
    text = str(value).strip()
    return text or DEFAULT_A


def is_default(unit: str) -> bool:
    """Whether *unit* (an amount unit) is the default :data:`DEFAULT_A`."""
    return normalise(unit) == DEFAULT_A


def rate_of(amount: str) -> str:
    """The rate unit of the amount unit *amount* (amount per hour).

    ``<p>Wh<_suffix>`` -> ``<p>W<_suffix>`` (MWh -> MW, MWh_th -> MW_th, kWh -> kW, GWh -> GW; prefix one of
    ``k M G T``), else ``amount + "/h"`` (m3 -> m3/h, t -> t/h, Wheat_t -> Wheat_t/h).  Case-sensitive: ``mwh`` -> ``mwh/h``.  :data:`MIXED_UOM` stays mixed."""
    if amount == MIXED_UOM:
        return MIXED_UOM
    match = _WATT_HOUR.match(amount)
    if match:
        return match.group(1) + (match.group(2) or "")
    return f"{amount}/h"


def kilo_rate(amount: str) -> str:
    """The rate a per-kW cost is per: ``kW<suffix>`` for ``MWh<suffix>`` (MWh -> kW, MWh_th -> kW_th), else
    ``(0.001 <rate>)`` (m3 -> ``(0.001 m3/h)``)."""
    if amount == MIXED_UOM:
        return MIXED_UOM
    match = _MEGAWATT_HOUR.match(amount)
    if match:
        return f"kW{match.group(1) or ''}"
    return f"(0.001 {rate_of(amount)})"


def kilo_amount(amount: str) -> str:
    """The amount a per-kWh cost is per: ``kWh<suffix>`` for ``MWh<suffix>``, else ``(0.001 <amount>)``."""
    if amount == MIXED_UOM:
        return MIXED_UOM
    match = _MEGAWATT_HOUR.match(amount)
    if match:
        return f"kWh{match.group(1) or ''}"
    return f"(0.001 {amount})"


def has_tokens(template: str) -> bool:
    """Whether *template* contains a unit token (a literal label has none)."""
    return any(token in template for token in TOKENS)


def _compound(text: str) -> bool:
    """Whether *text* needs parentheses after a ``/`` (``m3/h``, ``0.001 m3``; not ``MW`` or ``(0.001 t)``)."""
    if text.startswith("(") and text.endswith(")"):
        return False
    return "/" in text or " " in text


def _substitute(template: str, values: Mapping[str, str]) -> str:
    """*template* with each token replaced by its value in *values*; a value that follows a ``/`` and is itself
    compound is parenthesised (``CUR/{R}`` for m3 -> ``CUR/(m3/h)``, never ``CUR/m3/h``)."""
    out = template
    for token in TOKENS:
        if token not in out:
            continue
        value = values[token]
        if _compound(value):
            out = out.replace("/" + token, f"/({value})")
        out = out.replace(token, value)
    return out


def fill(template: str, amount: str) -> str:
    """*template* with its tokens filled for the amount unit *amount*.

    A template without tokens is returned as written.  A template with tokens and ``amount ==``
    :data:`MIXED_UOM` gives :data:`MIXED_UOM` (the whole text: a mixed sum has no unit, per year or not).  A
    compound unit after a ``/`` is parenthesised: ``CUR/{R}`` gives ``CUR/(m3/h)``; the default ``CUR/MW`` is
    unchanged."""
    if not has_tokens(template):
        return template
    if amount == MIXED_UOM:
        return MIXED_UOM
    return _substitute(template, {"{kR}": kilo_rate(amount), "{kA}": kilo_amount(amount),
                                  "{R}": rate_of(amount), "{A}": amount})


def node_unit(node: str, node_units: Mapping[str, str]) -> str:
    """The amount unit of *node* (:data:`DEFAULT_A` when *node_units* has no entry)."""
    return normalise(node_units.get(node))


def distinct_units(nodes: Iterable[str], node_units: Mapping[str, str]) -> list[str]:
    """The distinct amount units of *nodes*, in the order of first appearance."""
    out: list[str] = []
    for node in nodes:
        unit = node_unit(node, node_units)
        if unit not in out:
            out.append(unit)
    return out


def units_of(nodes: Iterable[str], node_units: Mapping[str, str]) -> str:
    """The one amount unit of a set of nodes, :data:`MIXED_UOM` when they differ, :data:`DEFAULT_A` for none."""
    units = distinct_units(nodes, node_units)
    if not units:
        return DEFAULT_A
    return units[0] if len(units) == 1 else MIXED_UOM


def shares_capacity(method: str) -> bool:
    """Whether a process of *method* (``input/process_method``) bounds the sum of its outputs by its capacity.

    An indirect unit (``METHOD_INDIRECT``, the ``nvar`` methods: more than one input, or more than one output,
    or a delay) gets ``maxOutputSum`` (with ``maxOutputSum_online``): the sum of its capacity-side outputs is at
    most its capacity, and ``maxFlow`` caps each arc as well.  A direct unit has one flow, capped by
    ``maxFlow``; a unit with one input and one output is direct although it has two arcs.  The engine rejects an
    indirect unit without an output, so *shared* never applies to input-side nodes.  A process without a method
    (``""``) is not shared.  The indirect methods are exactly the ``_nvar_`` ones (a test pins this against
    ``METHOD_INDIRECT``)."""
    return "_nvar_" in method


def capacity_units(template: str, nodes: Iterable[str], node_units: Mapping[str, str], *,
                   shared: bool) -> str:
    """The unit of a unit's capacity quantity (*template*: ``{R}``, ``CUR/{R}``, ``CUR/{kR}``) over its
    capacity-side nodes *nodes* (its output nodes with a non-zero ``conversion_flow_coeff``, in output-arc
    order; its input nodes when it has no output).

    The label shows how the capacity is used (owner decision S1); no warning:

    * all nodes in one unit: that unit (``MW``), so default outputs are unchanged;
    * *shared* (:func:`shares_capacity`: the outputs share the capacity, ``maxOutputSum``; when per-arc caps apply
      as well, the sum is the tighter description): the rates joined with ``" + "``, in parentheses when the
      template has more text (``MW + MW_th``, ``CUR/(MW + MW_th)``);
    * only per-arc caps (capacity x ``max_share_of_capacity``): each arc in its own unit, the filled templates joined
      with ``"; "`` (``MW; MW_th``)."""
    units = distinct_units(nodes, node_units) or [DEFAULT_A]
    if len(units) == 1 or not has_tokens(template):
        return fill(template, units[0])
    if not shared:
        return "; ".join(fill(template, unit) for unit in units)
    joined = {}
    for token, form in (("{kR}", kilo_rate), ("{kA}", kilo_amount), ("{R}", rate_of), ("{A}", lambda a: a)):
        # The kilo forms of a non-MWh node are parenthesised on their own; inside the sum they need not be:
        # CUR/(kW + 0.001 m3/h).
        joined[token] = " + ".join(_strip_parentheses(form(unit)) for unit in units)
    if template in TOKENS:
        return joined[template]
    out = template
    for token in TOKENS:
        if token in out:
            out = out.replace(token, f"({joined[token]})")
    return out


def _strip_parentheses(text: str) -> str:
    """*text* without one pair of enclosing parentheses (``(0.001 m3/h)`` -> ``0.001 m3/h``)."""
    return text[1:-1] if text.startswith("(") and text.endswith(")") else text


def looks_like_rate(value: str) -> bool:
    """Whether a ``unit_of_measure`` value names a rate (``m3/h``, ``kg/s``, ``MW``, ``MW_th``), not an amount.
    A capital W inside a name (``Wood_t``, ``Water``) is not a rate."""
    return bool(_RATE_LIKE.search(normalise(value)))


def amount_of_rate(value: str) -> str:
    """The amount unit a rate-like *value* most likely means: ``/h`` or ``/s`` removed (``m3/h`` -> ``m3``),
    a power unit given its ``h`` (``MW`` -> ``MWh``, ``MW_th`` -> ``MWh_th``); else *value* unchanged."""
    text = normalise(value)
    if text.endswith(("/h", "/s")):
        return text[:-2]
    match = _POWER_UNIT.match(text)
    if match:
        return f"{match.group(1)}h{match.group(2) or ''}"
    return text


def node_units_from_rows(rows: Iterable[tuple[str, object]]) -> dict[str, str]:
    """``{node: amount unit}`` of ``(node, unit_of_measure)`` rows, the non-default units only (an empty map is
    the default case)."""
    out: dict[str, str] = {}
    for node, value in rows:
        unit = normalise(value)
        if unit != DEFAULT_A:
            out[str(node)] = unit
    return out


#: The provider frame of the storages' explicit ``unit_of_measure`` (columns ``storage``, ``unit_of_measure``).
STORAGE_UNITS_FRAME = "input/storage__unit_of_measure"


def read_storage_units(provider) -> dict[str, str]:
    """``{storage: amount unit}`` of the storages with an explicit ``unit_of_measure`` (a built-in storage's own
    unit), from the provider frame :data:`STORAGE_UNITS_FRAME`; empty without one."""
    if provider is None or not provider.has(STORAGE_UNITS_FRAME):
        return {}
    frame = provider.get(STORAGE_UNITS_FRAME)
    if frame is None or frame.height == 0 or not {"storage", "unit_of_measure"} <= set(frame.columns):
        return {}
    return {str(st): normalise(u) for st, u in frame.select("storage", "unit_of_measure").iter_rows()}


def read_node_units(provider) -> dict[str, str]:
    """``{node: amount unit}`` of the nodes with a non-default ``unit_of_measure``, from the provider frame
    :data:`NODE_UNITS_FRAME` (columns ``node``, ``unit_of_measure``).

    Empty when there is no provider, no frame (a database without the definition) or no explicit value: every
    node is then :data:`DEFAULT_A`.  The default is ``MWh`` whatever the database's definition default says (a
    changed default in a user database is not read)."""
    if provider is None or not provider.has(NODE_UNITS_FRAME):
        return {}
    frame = provider.get(NODE_UNITS_FRAME)
    if frame is None or frame.height == 0 or "node" not in frame.columns or "unit_of_measure" not in frame.columns:
        return {}
    return node_units_from_rows(frame.select("node", "unit_of_measure").iter_rows())


class UnitSourceKind(Enum):
    """How a level of a result table carries the node(s) whose unit a column (or row) takes."""

    #: The level value is a node (``node``, ``sink``, ``source``; the ``node`` level of an arc table).
    NODE = "node"
    #: The level value is a connection: its two end nodes (one quantity over both, so mixed when they differ).
    CONNECTION_ENDS = "connection_ends"
    #: The level value is a unit: its capacity side (:func:`capacity_units`).
    CAPACITY_SIDE = "capacity_side"
    #: The level value is an entity of the table's class (node: itself; unit: capacity side; connection: ends).
    ENTITY_BY_CLASS = "entity_by_class"
    #: The level value is a nodeGroup: its member nodes (``group__node``).
    GROUP_MEMBERS = "group_members"
    #: The level value is a flowGroup: the nodes of its arcs.
    FLOWGROUP_ARCS = "flowgroup_arcs"
    #: The level value is a storage: its own ``unit_of_measure``, else its node's; with a side level
    #: (:attr:`UnitSource.side`) a quantity measured at the node (:data:`NODE_SIDE`) takes the node's.
    STORAGE = "storage"


class UnitSource(NamedTuple):
    """Where a result table's unit comes from: the *level* that carries the node(s), how (*kind*), and whether
    the level is a column level (``row=False``) or a row index level (``row=True``, a row-keyed table whose
    unit varies by row)."""

    level: str
    kind: UnitSourceKind
    row: bool = False
    #: A second level whose value says where a storage quantity is measured (``parameter`` of the flow tables,
    #: ``part`` of the flow capacity): the unit's key is then ``<level value> / <side value>`` (:func:`side_key`).
    side: "str | None" = None


#: The separator of a storage quantity's unit key (:func:`side_key`).
SIDE_SEPARATOR = " / "
#: The storage quantities measured at the storage's node, in the node's unit: the discharge into the node,
#: the charge loss (drawn from the node) and the discharging capacity.  Every other one is in the storage's unit.
NODE_SIDE = frozenset({"discharge", "charge_loss"})


def side_key(value, side=None) -> str:
    """The unit key of the level value *value* measured at *side* (``None``: the value alone)."""
    return str(value) if side is None else f"{value}{SIDE_SEPARATOR}{side}"


def split_side_key(key) -> "tuple[str, str | None]":
    """``(value, side)`` of a :func:`side_key` (side ``None`` without one)."""
    value, sep, side = str(key).partition(SIDE_SEPARATOR)
    return (value, side) if sep else (value, None)


def startup_energy_unit(input_amount: str, capacity_rate: str) -> str:
    """The unit of ``unit__inputNode.startup_energy`` (``[MWh per MW started]``): the start-up input node's
    amount per the unit's capacity rate (its capacity side, :func:`capacity_units` with ``{R}``), e.g.
    ``m3 per MW started`` for a water-fuelled unit with an electricity output.  The start-up energy results
    (``unit_startup_energy_*``) are amounts of the input node (``m3``, ``m3/a``).  A shared capacity rate is
    parenthesised (``m3 per (MW + MW_th) started``)."""
    if " + " in capacity_rate and not (capacity_rate.startswith("(") and capacity_rate.endswith(")")):
        capacity_rate = f"({capacity_rate})"
    return f"{input_amount} per {capacity_rate} started"
