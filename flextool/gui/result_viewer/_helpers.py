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
#: The views of a dispatch-tree item (node or nodeGroup): the dispatch, the ramp envelope over time and the ramp
#: histogram (frequency of the net-load and demand ramp rates).
_DISPATCH_VIEWS = ("Dispatch", "Ramp envelope", "Ramp frequency")


def _is_dispatch_iid(iid: str) -> bool:
    """True for any dispatch-tree iid (nodeGroup parent or node child)."""
    return iid.startswith(_DISPATCH_NODE_PREFIX) or iid.startswith(
        _DISPATCH_GROUP_PREFIX
    )
