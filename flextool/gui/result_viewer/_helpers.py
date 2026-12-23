"""What the result viewer's modules share: the logger, the per-scenario unit context and the dispatch-tree iid
prefixes, labels and views.
"""
from __future__ import annotations

import logging

from flextool import project_paths


logger = logging.getLogger(__name__)


def _scenario_unit_context(viewer, scenario: str):
    """The UnitContext of the viewer's scenario folder *scenario* (its ``_unit_context.json``), cached on the
    viewer; ``None`` when every node is MWh.  Fills the plot labels' unit tokens and the dispatch plots' y-axis
    unit."""
    cache = getattr(viewer, "_unit_ctx_cache", None)
    if cache is None:
        cache = {}
        try:
            viewer._unit_ctx_cache = cache
        except AttributeError:
            pass
    if scenario not in cache:
        from flextool.process_outputs._output_meta import load_unit_context

        project = getattr(viewer, "_project_path", None)
        cache[scenario] = (load_unit_context(project_paths.parquet_dir(project) / scenario)
                           if project is not None else None)
    return cache[scenario]

# Dispatch tree iid prefixes.  ``dispatch_`` parents are nodeGroups (aggregate
# dispatch); ``dispatchnode_`` children are individual nodes.  The two prefixes
# are deliberately DISJOINT (``dispatchnode_`` does NOT start with
# ``dispatch_``) so a nodeGroup and a node with the same bare name can never
# collide.  ``_is_dispatch_iid`` recognises either; handlers route via
# ``_display_dispatch_iid``.
_DISPATCH_GROUP_PREFIX = "dispatch_"
_DISPATCH_NODE_PREFIX = "dispatchnode_"
_DISPATCH_UNGROUPED_LABEL = "Ungrouped nodes"
#: What Dispatch mode shows for a scenario without a node group to plot.
NO_DISPATCH_GROUP = ("No node group to plot dispatch for in this scenario (Dispatch shows node groups with "
                     "print_dispatch); use Single")
#: The views of a dispatch-tree item (node or nodeGroup): the dispatch, the ramp envelope over time and the ramp
#: histogram (frequency of the net-load and demand ramp rates).
_DISPATCH_VIEWS = ("Dispatch", "Ramp envelope", "Ramp frequency")


def _is_dispatch_iid(iid: str) -> bool:
    """True for any dispatch-tree iid (nodeGroup parent or node child)."""
    return iid.startswith(_DISPATCH_NODE_PREFIX) or iid.startswith(
        _DISPATCH_GROUP_PREFIX
    )


def merge_order(saved: list[str], listed: list[str], existing: set[str]) -> list[str]:
    """The saved order *saved* updated with *listed*, the order the viewer shows (a subset of *existing*).

    The listed items fill, in their new order, the places the listed items hold in *saved*; listed items not in
    *saved* go at the end; items of *saved* that are not listed keep their places while they are in *existing*
    (a folder not ticked in the main window, or hidden as failed, comes back where it was).  Duplicates go."""
    kept = [s for s in dict.fromkeys(saved) if s in existing]
    kept_set = set(kept)
    listed = list(dict.fromkeys(listed))
    listed_set = set(listed)
    slots = iter([s for s in listed if s in kept_set])
    merged = [next(slots) if s in listed_set else s for s in kept]
    return merged + [s for s in listed if s not in kept_set]
