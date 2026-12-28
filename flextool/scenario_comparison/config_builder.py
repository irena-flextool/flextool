"""Discover dispatch entity / scenario names and assign palette colors.

Reads dispatch mappings to enumerate the group / unit / connection / scenario
names present in a run, and gives new names default palette colors.  These feed the
additive seeding of the project ``plot_settings.yaml`` (the durable colors
file the renderers read); the legacy ``config.yaml`` system has been removed.
"""

import matplotlib
import matplotlib.pyplot as plt

from flextool.plot_outputs.ordering import ENTITY, ordered_labels
from flextool.scenario_comparison.constants import DEFAULT_SPECIAL_COLORS
from flextool.scenario_comparison.data_models import DispatchMappings


def discover_dispatch_entities(
    mappings: DispatchMappings,
    scenarios: list[str],
) -> dict[str, list[str]]:
    """Discover and classify dispatch entity / scenario names from mappings.

    Reads the dispatch-mapping fields and classifies each discovered name
    into the entity class the project ``plot_settings.yaml`` expects:

    * ``nodeGroup``   — the dispatch ``group`` name(s) being plotted (the
      group__node collection that is the plot subject);
    * ``flowGroup``   — processGroup / unitGroup / connectionGroup aggregate
      names (``group_aggregate`` of ``processGroup_Unit_to_group`` /
      ``processGroup_Group_to_unit`` / ``processGroup_Connection``) that
      stack as items in the dispatch plot;
    * ``unit``        — individual (not-aggregated) unit names, taken as the
      bare ``unit`` / ``process`` entity of the unit member and
      ``not_in_aggregate`` unit fields;
    * ``connection``  — individual (not-aggregated) connection names, taken
      as the bare ``process`` / ``connection`` entity of the connection
      member and ``not_in_aggregate`` connection fields;
    * ``scenarios``   — the run's scenario names.

    The *bare* entity name is recorded (the unit / connection name), matching
    what the dispatch color resolver looks up — never the ``(process, node)``
    composite string.  Nodes are deliberately not discovered (node colors are
    dataset-coupled and are not seeded into the portable settings file).

    Returns a mapping ``{class -> names}`` with the keys ``nodeGroup``,
    ``flowGroup``, ``unit``, ``connection`` and ``scenarios``, the names in the
    order of entities in plots (:mod:`flextool.plot_outputs.ordering`): written to
    the settings in this order they stay where the plots showed them.  Empty
    lists when a class has no members.
    """
    def names_in(attrs: tuple[str, ...], *levels: str) -> set[str]:
        """The labels of the first of *levels* that each of the mappings *attrs* has."""
        found: set[str] = set()
        for members in (getattr(mappings, attr) for attr in attrs):
            level = next((level for level in levels if members is not None and level in members.columns), None)
            if level is not None:
                found.update(members[level])
        return found

    # The dispatch group(s) being plotted (group__node).
    node_groups = names_in(('dispatch_groups',), 'group')
    # The processGroup aggregates (of units and connections) that stack as items in the dispatch plot.
    flow_groups = names_in(('processGroup_Unit_to_group', 'processGroup_Group_to_unit', 'processGroup_Connection'), 'group_aggregate')
    # Single units and connections, by their own name, not the composite.  processGroup_*_members carry those that DO
    # aggregate but are still useful per-entity colors when shown individually; the not_in_aggregate_* fields those
    # shown un-aggregated.
    units = names_in(('processGroup_unit_to_node_members', 'processGroup_node_to_unit_members', 'not_in_aggregate_unit_to_node',
                      'not_in_aggregate_node_to_unit'), 'unit', 'process')
    connections = names_in(('processGroup_connection_to_node_members', 'processGroup_node_to_connection_members',
                            'not_in_aggregate_connection_to_node', 'not_in_aggregate_node_to_connection',
                            'not_in_aggregate_connection'), 'connection', 'process')

    # A name discovered as both a group aggregate and an individual entity is
    # a group (the aggregate is the durable, project-portable color).
    all_groups = node_groups | flow_groups
    units -= all_groups
    connections -= all_groups
    # Guard against a name landing in both individual classes.
    connections -= units

    scenario_names = [str(s) for s in scenarios if s]

    names = {'nodeGroup': node_groups, 'flowGroup': flow_groups, 'unit': units, 'connection': connections,
             'scenarios': scenario_names}
    return {section: ordered_labels(list(found), ENTITY) for section, found in names.items()}


#: The palette of each ``entities`` class whose default colors must not repeat those of the other classes: a
#: storage's flows stack beside the connections' (and units') in a dispatch plot, so storages take tab20b while
#: the other classes take tab20 — a storage's default color never equals a connection's.
_CLASS_PALETTES: dict[str, str] = {"storage": "tab20b"}


def palette_colors(entity_class: str | None = None, use_tab10: bool = False) -> list[str]:
    """The default palette of a section of ``plot_settings.yaml``, as ``'#rrggbb'``: tab10 for the scenarios
    (*use_tab10*), tab20b for the storages and tab20 for the other entity classes (:data:`_CLASS_PALETTES`)."""
    name = "tab10" if use_tab10 else _CLASS_PALETTES.get(entity_class or "", "tab20")
    return [matplotlib.colors.rgb2hex(c) for c in plt.colormaps[name].colors]


def _hex(value) -> str | None:
    """The ``'#rrggbb'`` of a colour entry of ``plot_settings.yaml`` (a colour, or a ``{color, neg_color}``
    mapping: its ``color``); None when it is not a colour."""
    if isinstance(value, dict):
        value = value.get("color")
    try:
        return matplotlib.colors.to_hex(value).lower()
    except (ValueError, TypeError):
        return None


def add_names_with_unused_colors(
    section: dict,
    names,
    *,
    entity_class: str | None = None,
    use_tab10: bool = False,
) -> bool:
    """Append each of *names* that *section* does not hold (case-insensitively) with a default colour; an entry
    already there, its colour and its place, is never changed.

    A new name takes the first colour of its palette (:func:`palette_colors`) that no entry of the section has, so
    names added by different comparisons or input sources never share a colour while the palette lasts; after
    that, the palette colour the section has least often (the first such).  A special dispatch token
    (``LossOfLoad``, ``internal_losses``, ...) takes its fixed colour.  Returns ``True`` when a name was added.
    """
    palette = palette_colors(entity_class, use_tab10)
    counts = {c: 0 for c in palette}
    for value in section.values():
        h = _hex(value)
        if h in counts:
            counts[h] += 1
    existing = {str(k).lower() for k in section}
    added = False
    for name in names:
        if str(name).lower() in existing:
            continue
        if name in DEFAULT_SPECIAL_COLORS:
            color = DEFAULT_SPECIAL_COLORS[name]
        else:
            color = min(palette, key=lambda c: counts[c])  # the first of the least used: unused while one is left
            counts[color] += 1
        section[name] = color
        existing.add(str(name).lower())
        added = True
    return added
