"""Names shared by the plot settings picker's modules: its logger and the tab order of its sections."""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

# Entity classes, in the order they should appear as tabs.
_ENTITY_CLASSES = ("nodeGroup", "flowGroup", "unit", "connection", "node", "storage")
# Category subsections, in tab order.
_CATEGORY_SECTIONS = ("costs", "capacity", "node_flows", "storage_flows", "nodegroup_flows", "dispatch",
                      "ramp_envelope_bands")
