"""Upfront seeding of input-DB entity colors into ``plot_settings.yaml``.

The dispatch pipeline already seeds the *dispatch* entities it discovers
(:mod:`flextool.scenario_comparison.config_builder` /
:mod:`flextool.scenario_comparison.orchestrator`).  This module covers the
*regular* (non-dispatch) plot pipeline: when a GUI scenario-execution batch
starts, do one upfront fetch of ALL entities in the relevant entity classes
from each project INPUT DB and additively seed their default-palette colors
into the project's ``plot_settings.yaml``.  The normal time-series / stack
plots then get a complete, editable color list, and the user can reorder /
recolor while the scenarios run.

Design (decided with the user):

* **Upfront, at job start** — source is the INPUT DB, not the output parquet.
* **One DB fetch of ALL entities** in the relevant classes per distinct input
  DB — never per scenario / per alternative (DB fetches are slow; one pass
  gets them all).  If a batch references multiple distinct input DBs, each
  distinct one is fetched once and the results unioned.
* **Single writer in the GUI process** — scenarios run as parallel
  subprocesses, so this seeding must happen once, in the GUI thread, before
  (or while) those subprocesses run.  This module does not write concurrently.

The relevant FlexTool entity classes — verified against the model schema
(``flextool/schemas/spinedb_schema.json``) and the ``entities`` subsections of
``schemas/default_plot_settings.yaml`` — are ``unit``, ``connection``,
``node`` and ``group``: exactly the classes whose entity names appear as plot
legend labels.

This is the GUI-execution path only (the color-editing workflow is GUI).  The
headless CLI path is intentionally out of scope.
"""

from __future__ import annotations

import logging
from pathlib import Path

from spinedb_api import from_database

from flextool.update_flextool.db_handle import database_mapping

logger = logging.getLogger(__name__)

# ``flowGroup.flow_aggregator`` enum values that request dispatch bands — i.e.
# the flowGroup aggregates the flows of its members into a dispatch-plot band.
# ``none`` / ``standalone_aggregator_only`` do NOT draw dispatch bands and so
# are not dispatch aggregators for the picker's flowGroup display filter.
_DISPATCH_AGGREGATOR_VALUES = frozenset({"dispatch_plots_only", "both"})


# ``plot_settings.yaml`` ``entities`` subsections that plot legend labels map
# to.  v58 split: ``flowGroup`` is now its own top-level SpineDB class read
# directly; ``nodeGroup`` is a ``group`` with ``group__node`` membership (see
# :func:`fetch_entities_by_class`).  The rest map 1:1 to top-level classes.
RELEVANT_ENTITY_CLASSES = ("nodeGroup", "flowGroup", "unit", "connection", "node", "storage")

# SpineDB membership relationship class that makes a ``group`` a nodeGroup
# (a collection of nodes — the dispatch subject).  A group with no
# ``group__node`` membership has no nodes to colour and is dropped.
_NODEGROUP_MEMBERSHIP_CLASSES = (
    "group__node",
)


def fetch_entities_by_class(db_url: str) -> dict[str, list[str]]:
    """Open one input DB and return entity names grouped by plot entity class.

    Opens a single :class:`~spinedb_api.DatabaseMapping` (``create=False``),
    reads ALL entity items in ONE pass (units / connections / nodes / storages /
    groups / flowGroups plus the ``group__node`` membership class), classifies each
    ``group`` as a ``nodeGroup`` by its membership, reads ``flowGroup``
    directly, and closes the mapping.  Returns ``{class -> sorted unique
    names}`` for the classes in :data:`RELEVANT_ENTITY_CLASSES` that have at
    least one entity.  Never queries per scenario / alternative — one fetch
    returns everything.

    Classification (v58): ``flowGroup`` is read directly from the real
    top-level ``flowGroup`` class; a ``group`` with
    :data:`_NODEGROUP_MEMBERSHIP_CLASSES` (``group__node``) membership is a
    **nodeGroup**.  A dual-role entity legitimately appearing in both buckets
    is correct and left as-is (no collision-precedence logic).

    The base pattern mirrors
    :func:`flextool.export_to_tabular.db_reader._read_entities`
    (``db.get_entity_items()`` grouped by ``entity_class_name``).
    """
    groups: set[str] = set()
    units: set[str] = set()
    connections: set[str] = set()
    nodes: set[str] = set()
    storages: set[str] = set()
    flow_group_names: set[str] = set()
    node_group_names: set[str] = set()

    db = database_mapping(db_url, create=False)
    try:
        for item in db.get_entity_items():
            cls = item["entity_class_name"]
            if cls == "group":
                groups.add(item["name"])
            elif cls == "flowGroup":
                flow_group_names.add(item["name"])  # v58 real top-level class
            elif cls == "unit":
                units.add(item["name"])
            elif cls == "connection":
                connections.add(item["name"])
            elif cls == "node":
                nodes.add(item["name"])
            elif cls == "storage":
                storages.add(item["name"])
            elif cls in _NODEGROUP_MEMBERSHIP_CLASSES:
                byname = item.get("entity_byname")
                if byname:
                    node_group_names.add(byname[0])  # group is the 1st member
    finally:
        db.close()

    by_class: dict[str, list[str]] = {
        # A group lands in nodeGroup if it has group__node members.
        "nodeGroup": sorted(g for g in groups if g in node_group_names),
        # flowGroup is the real top-level class read directly.
        "flowGroup": sorted(flow_group_names),
        "unit": sorted(units),
        "connection": sorted(connections),
        "node": sorted(nodes),
        "storage": sorted(storages),
    }
    return {cls: names for cls, names in by_class.items() if names}


def _decode_flow_aggregator_value(item) -> str | None:
    """Best-effort decode of a ``flow_aggregator`` parameter value to a string.

    ``flow_aggregator`` is a single-valued enum method, so its stored value is a
    plain string (spinedb JSON-encodes it as ``b'"both"'`` with ``type is
    None``).  Prefer the already-decoded ``parsed_value`` when the mapping
    provides one, else decode the raw ``(value, type)`` via
    :func:`~spinedb_api.from_database`.  Defensively unwrap a ``{"type": ...,
    "data"/"value": ...}`` JSON wrapper and a bytes payload so a comparison
    always runs against a bare ``str``.  Returns ``None`` (never raises) when the
    value is missing / unparseable / not a string.
    """
    value = None
    # ``parsed_value`` (when present) is already decoded to a Python object.
    try:
        value = item["parsed_value"]
    except (KeyError, TypeError, IndexError):
        value = None
    if value is None:
        try:
            value = from_database(item["value"], item["type"])
        except Exception:
            return None
    # Defensively unwrap a dict / bytes payload down to a plain string.
    if isinstance(value, dict):
        value = value.get("data", value.get("value"))
    if isinstance(value, bytes):
        try:
            value = value.decode("utf-8")
        except Exception:
            return None
    return value if isinstance(value, str) else None


def fetch_flow_aggregator_flowgroups(db_url: str) -> set[str]:
    """Return flowGroup names whose ``flow_aggregator`` requests dispatch bands.

    Opens one :class:`~spinedb_api.DatabaseMapping` (``create=False``), reads the
    ``flowGroup`` class' ``flow_aggregator`` parameter values (via
    :meth:`DatabaseMapping.find_parameter_values`, the same filtered read
    :mod:`flextool.input_derivation._validators` uses), decodes each value
    (:func:`_decode_flow_aggregator_value`) and collects the flowGroup names
    whose value is ``dispatch_plots_only`` or ``both`` — i.e. the dispatch
    aggregators.  Non-aggregators (``none`` / ``standalone_aggregator_only`` /
    absent) are excluded.

    Robust by construction: a missing class / parameter, an unparseable value,
    an un-openable or already-closed DB all contribute nothing and NEVER raise —
    the caller gets whatever could be read (possibly an empty set).
    """
    result: set[str] = set()
    try:
        db = database_mapping(db_url, create=False)
    except Exception as exc:  # un-openable / missing DB
        logger.warning("Cannot open %s for flow_aggregator read: %s", db_url, exc)
        return result
    try:
        try:
            items = db.find_parameter_values(
                entity_class_name="flowGroup",
                parameter_definition_name="flow_aggregator",
            )
        except Exception as exc:  # missing class / parameter
            logger.warning(
                "Cannot read flow_aggregator from %s: %s", db_url, exc,
            )
            items = []
        for pv in items:
            if _decode_flow_aggregator_value(pv) not in _DISPATCH_AGGREGATOR_VALUES:
                continue
            try:
                byname = pv["entity_byname"]
            except (KeyError, TypeError):
                byname = None
            if byname:
                result.add(byname[0])  # flowGroup is the single dimension
    finally:
        try:
            db.close()
        except Exception:
            pass
    return result


def _url_to_path(db_url: str) -> Path | None:
    """Return the on-disk path for a ``sqlite:///`` URL, else ``None``.

    Non-sqlite URLs (which FlexTool does not currently use for input DBs)
    return ``None`` and are skipped by the existence check.
    """
    prefix = "sqlite:///"
    if db_url.startswith(prefix):
        return Path(db_url[len(prefix):])
    return None


def seed_input_entity_colors(
    project_path: Path,
    input_db_urls: list[str],
) -> bool:
    """Fetch input-DB entities and seed (add, and prune when every source is read) their colors in settings.

    *input_db_urls* are the databases of ALL the project's input sources.  For
    each DISTINCT one whose backing sqlite file exists on disk, fetch all
    entities in the relevant classes (one DB open each), union the results
    across DBs, and write the new names into the project ``plot_settings.yaml``
    via the structured writer
    (:func:`flextool.scenario_comparison.plot_settings_seed.seed_colors_into_plot_settings`),
    each with the first palette color unused in its class.  When every source
    was read, the union is the AUTHORITATIVE full entity set: the seed passes
    ``prune_entities`` (the full per-class name set) so entities no longer in
    any source are REMOVED as well.  When a source could not be read (a
    workbook not converted yet, a missing external file), nothing is pruned:
    its entities and their colors stay.

    The project file is resolved via
    :func:`flextool.plot_outputs.color_template.resolve_plot_settings_path`;
    if the resolver returns the bundled default (the project has no own file
    yet) the project copy is seeded first via
    :func:`flextool.gui.project_utils.seed_plot_settings` so the packaged file
    is never written.  When the file changes, the color-template cache is
    cleared so any reader in this same process sees the new colors.

    Returns ``True`` when the project file was modified, ``False`` otherwise
    (no new entities / nothing to seed — the idempotent case).

    URLs whose backing file does not exist are skipped (e.g. xlsx sources that
    point at a not-yet-created ``project_paths.intermediate_db``): such sources
    are seeded later, on a batch after the intermediate DB has been built.
    """
    from flextool.plot_outputs.color_template import (
        _clear_cache,
        _default_path,
        resolve_plot_settings_path,
    )
    from flextool.scenario_comparison.plot_settings_seed import (
        seed_colors_into_plot_settings,
    )

    # Distinct, existing-on-disk input DBs only; pruning needs every source.
    seen: set[str] = set()
    distinct_urls: list[str] = []
    every_source_read = True
    for url in input_db_urls:
        if not url or url in seen:
            continue
        seen.add(url)
        path = _url_to_path(url)
        if path is None or not path.is_file():
            # xlsx source -> its intermediate database not yet created; skip it and prune nothing.
            every_source_read = False
            continue
        distinct_urls.append(url)

    if not distinct_urls:
        return False

    # Union all entities across the distinct input DBs (one fetch each).
    union: dict[str, set[str]] = {cls: set() for cls in RELEVANT_ENTITY_CLASSES}
    for url in distinct_urls:
        per_db = fetch_entities_by_class(url)
        for cls, names in per_db.items():
            union[cls].update(names)

    entity_names: dict[str, list[str]] = {cls: sorted(union[cls]) for cls in RELEVANT_ENTITY_CLASSES}
    # Every source read: the union is the AUTHORITATIVE full entity set per class, so prune any entity in the file
    # that no source has.  Pass the full (possibly empty) lowercased name set for every relevant class so a class
    # that lost all its entities is fully cleared.
    prune_entities = ({cls: {n.lower() for n in names} for cls, names in entity_names.items()}
                      if every_source_read else None)

    if not any(entity_names.values()):
        return False

    # Resolve to the project's own file; if the resolver handed back the
    # bundled default, seed the project copy first (never write the package
    # file).
    target = resolve_plot_settings_path(project_path)
    if target == Path(_default_path()):
        from flextool.gui.project_utils import seed_plot_settings
        target = seed_plot_settings(project_path)

    changed = seed_colors_into_plot_settings(
        target, entity_names, [], prune_entities=prune_entities
    )
    if changed:
        _clear_cache()
        logger.info("Seeded input-DB entity colors into %s", target)
    return changed
