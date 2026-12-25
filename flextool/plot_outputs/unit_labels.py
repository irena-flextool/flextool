"""Axis labels whose unit follows the nodes' ``unit_of_measure``.

The labels of ``default_plots.yaml`` (and of users' ``plot_settings.yaml``) may carry the unit tokens of
:mod:`flextool.units_of_measure` (``{A}``, ``{R}``, ``{kR}``, ``{kA}``): ``{A}/h`` for a flow, ``{A} (annualized)``
for an annual amount, ``Currency/{A}`` for a price.  A label without tokens is shown as written.

* Every node MWh (no :class:`~flextool.process_outputs._output_meta.UnitContext`, or a default one): the tokens
  are filled for MWh (:func:`fill_default`), so the labels read exactly as the literal labels did.
* Some node in another unit: an :class:`AxisLabeler` fills the label per subplot from the nodes the subplot's
  data carries (the table's level in :data:`~flextool.process_outputs._output_meta.UNIT_SOURCE`).  One unit:
  that unit.  Several, and the plot sums, stacks or averages over that level (rules ``m``, ``a``, ``y``, ``z``,
  ``s``): :data:`~flextool.units_of_measure.MIXED_UOM`.  Several otherwise (lines, separate bars): each filled
  label, joined with ``"; "``.  Subplots that resolve differently get a per-subplot label list.

The power-only tables (:data:`~flextool.process_outputs._output_meta.DEFAULT_UNITS_ONLY`: reserves, inertia,
non-synchronous share, capacity margin) never follow their nodes; their default labels have no tokens.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace

import polars as pl

from flextool import units_of_measure as uom
from flextool.plot_outputs.long_table import TableLabels, distinct

#: Plot rules that collapse a level into one value (sum, average, period-weighted sum / average) or have no
#: role; a level under one of them is summed over in the drawn value.
_COLLAPSING_RULES = frozenset("mayzx")
#: The rule that stacks a level's members on top of each other (a visual sum).
_STACKING_RULE = "s"


def fill_default(label):
    """*label* (a string, a per-subplot list or ``None``) with its unit tokens filled for MWh: the label of a
    run whose nodes are all MWh, identical to the literal label the tokens replaced."""
    if isinstance(label, str):
        return uom.fill(label, uom.DEFAULT_A)
    if isinstance(label, list):
        return [fill_default(x) for x in label]
    return label


def merged_context(ctx):
    """One :class:`~flextool.process_outputs._output_meta.UnitContext` for *ctx* (one context, one per compared
    scenario, or ``None``); ``None`` when every node of every scenario is MWh.

    A comparison plot draws several scenarios on one axis, so a node whose unit differs between the scenarios
    reads as :data:`~flextool.units_of_measure.MIXED_UOM`; the other maps are united."""
    from flextool.process_outputs._output_meta import UnitContext

    if ctx is None:
        return None
    if isinstance(ctx, UnitContext):
        return None if ctx.is_default else ctx
    contexts = [c for c in ctx.values() if c is not None]
    if not any(not c.is_default for c in contexts):
        return None
    nodes = {n for c in contexts for n in c.node_units}
    node_units: dict[str, str] = {}
    for n in sorted(nodes):
        units = {uom.node_unit(n, c.node_units) for c in contexts}
        node_units[n] = units.pop() if len(units) == 1 else uom.MIXED_UOM

    def united(name: str) -> dict:
        out: dict = {}
        for c in contexts:
            for k, v in getattr(c, name).items():
                out.setdefault(k, v)
        return out

    return UnitContext(
        node_units=node_units,
        capacity_nodes=united("capacity_nodes"),
        shared_capacity=frozenset().union(*(c.shared_capacity for c in contexts)),
        group_nodes=united("group_nodes"),
        connection_nodes=united("connection_nodes"),
        flowgroup_nodes=united("flowgroup_nodes"),
        storage_nodes=united("storage_nodes"),
        storage_units=united("storage_units"),
    )


def _sub_dict(sub, sub_level_names) -> dict[str, str]:
    """``{level name: value}`` of a subplot (or file member) value *sub* over the levels *sub_level_names*."""
    if sub is None or not sub_level_names:
        return {}
    values = sub if isinstance(sub, tuple) else (sub,)
    return {str(n): str(v) for n, v in zip(sub_level_names, values)}


@dataclass(frozen=True)
class AxisLabeler:
    """Fills the unit tokens of one plot's axis labels per subplot (see the module docstring).

    Built by :meth:`build` for one result table and plot configuration; :meth:`for_file_member` fixes the
    level values a file split takes away; :meth:`batch_label` gives the label of one figure (file batch)."""

    result_key: str
    ctx: object  # UnitContext (merged, with a node that is not MWh)
    level: str
    kind: object  # UnitSourceKind
    #: The data's column keys (``None`` when the level is a row level), to find the level's values that a collapsed
    #: subplot sums over.
    columns: pl.DataFrame | None
    #: The level's values in the data before the plot rules.
    values: tuple[str, ...]
    #: The level is summed, averaged or stacked in the drawn value.
    summed: bool
    fixed: Mapping[str, str] = field(default_factory=dict)
    #: The level that says where a storage quantity is measured (:attr:`UnitSource.side`), ``None`` without one.
    side: str | None = None

    @classmethod
    def build(cls, result_key: str | None, ctx, table: Callable[[], TableLabels], cfg) -> "AxisLabeler | None":
        """The labeler of *result_key*'s data (*table* gives its labels) plotted with the configuration *cfg*, or ``None``
        when the labels are the default ones (no node that is not MWh, a table that does not follow its nodes, or a
        level the rules cannot place): the caller then uses :func:`fill_default`."""
        from flextool.process_outputs._output_meta import DEFAULT_UNITS_ONLY, UNIT_SOURCE

        if not result_key or result_key in DEFAULT_UNITS_ONLY or result_key not in UNIT_SOURCE:
            return None
        merged = merged_context(ctx)
        if merged is None:
            return None
        source = UNIT_SOURCE[result_key]
        map_dims = getattr(cfg, "map_dimensions_for_plots", None)
        if not map_dims or len(map_dims) < 2 or not map_dims[1]:
            return None
        rules = str(map_dims[1]).replace("_", "")
        labels = table()
        if len(rules) != len(labels.levels) or source.level not in labels.levels:
            return None
        role = rules[labels.levels.index(source.level)]
        columns = labels.columns if source.level in labels.column_levels else None
        return cls(result_key, merged, source.level, source.kind, columns, tuple(labels.values_of(source.level)),
                   summed=role in _COLLAPSING_RULES or role == _STACKING_RULE, side=source.side)

    def for_file_member(self, file_member, file_level_names) -> "AxisLabeler":
        """This labeler for the file of *file_member* (its values on the levels *file_level_names*)."""
        fixed = _sub_dict(file_member, [str(n) for n in file_level_names])
        return replace(self, fixed=fixed) if fixed else self

    def _label_of(self, template: str, value: str) -> str:
        from flextool.process_outputs._output_meta import entity_label

        node_template = template.replace("{kR}", "{kA}").replace("{R}", "{A}")
        return entity_label(template, self.kind, value, self.ctx, node_template=node_template)

    def _collapsed_values(self, known: Mapping[str, str]) -> tuple[str, ...]:
        """The level's values that a subplot with the level values *known* sums over (all of them when the
        level is a row level or nothing narrows them)."""
        if self.columns is None:
            return self.values
        frame = self.columns
        for name, value in known.items():
            if name in frame.columns and name != self.level:
                frame = frame.filter(pl.col(name) == value)
        return tuple(distinct(frame.get_column(self.level)))

    def _sides(self, known: Mapping[str, str], held: Mapping[str, list[str]]) -> list[str]:
        """The values of the side level in one subplot (all the data's when the subplot sums over it)."""
        if self.side in known:
            return [known[self.side]]
        found = held.get(self.side)
        if found is None and self.columns is not None and self.side in self.columns.columns:
            found = distinct(self.columns.get_column(self.side))
        return found or [""]

    def subplot_label(self, template, held: Mapping[str, list[str]], sub: Mapping[str, str]):
        """The label *template* filled for one subplot: *held*, the distinct labels per level in its data, and the values
        *sub* of the levels the subplot (and the file) took away."""
        if not isinstance(template, str) or not uom.has_tokens(template):
            return template
        known = {**self.fixed, **sub}
        if self.level in known:
            values: Sequence[str] = (known[self.level],)
        else:
            values = held[self.level] if self.level in held else self._collapsed_values(known)
        if self.side is not None:
            values = [uom.side_key(v, side) for v in values for side in self._sides(known, held)]
        labels = distinct(self._label_of(template, v) for v in values)
        if not labels:
            return uom.fill(template, uom.DEFAULT_A)
        if len(labels) == 1:
            return labels[0]
        if self.summed or any(uom.MIXED_UOM in label for label in labels):
            return uom.MIXED_UOM
        from flextool.process_outputs._output_meta import summarise_units
        return summarise_units(labels)

    def batch_label(self, label, plots):
        """The label of one figure from the configured *label* (a string, a per-subplot list or ``None``) and the
        figure's subplots *plots* (the *held* and *sub* of :meth:`subplot_label` each, in drawing order).  A string label stays a
        string when every subplot resolves to the same text, else it becomes one label per subplot."""
        if label is None:
            return None
        if isinstance(label, str):
            filled = [self.subplot_label(label, held, sub) for held, sub in plots]
            if not filled or all(x == filled[0] for x in filled):
                return filled[0] if filled else fill_default(label)
            return filled
        if isinstance(label, list):
            out = fill_default(label)
            for k, (held, sub) in enumerate(plots[:len(label)]):
                out[k] = self.subplot_label(label[k], held, sub)
            return out
        return label


#: The y-axis label template of the dispatch plots (flows in, out and stored at a node or nodeGroup).
DISPATCH_YLABEL = "{A}/h"


def dispatch_ylabel(ctx, *, group: str | None = None, node: str | None = None) -> str:
    """The y-axis label of a dispatch plot of the nodeGroup *group* or the node *node* in a scenario of the
    :class:`~flextool.process_outputs._output_meta.UnitContext` *ctx*: ``MWh/h`` when every node is MWh (the
    label of 4.2), else ``<unit>/h`` of the node or the group's members (``m3/h``), or
    :data:`~flextool.units_of_measure.MIXED_UOM` for a group over nodes of different units (the stack sums
    them)."""
    if ctx is None or ctx.is_default:
        return uom.fill(DISPATCH_YLABEL, uom.DEFAULT_A)
    if node is not None:
        nodes: tuple[str, ...] = (node,)
    else:
        nodes = tuple(ctx.group_nodes.get(str(group), ()))
    return uom.fill(DISPATCH_YLABEL, uom.units_of(nodes, ctx.node_units))
