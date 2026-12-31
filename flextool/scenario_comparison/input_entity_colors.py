"""Seeding of the entity colors of the input databases into the project's ``plot_settings.yaml``.

The dispatch plots seed the *dispatch* entities that they discover (:mod:`flextool.scenario_comparison.config_builder`,
:mod:`flextool.scenario_comparison.orchestrator`).  This module serves the *other* plots: when the FlexTool window
starts scenario runs, the entities of ALL the project's input sources get a color of the default palette, so that the
user has a complete list to recolor and reorder while the scenarios run.

* The names come from the caller (the window: ``flextool.gui.input_facts.plot_names``); no database is read here.
* Single writer: the scenarios run as parallel subprocesses, so the seeding happens once, in the window's process.

Command-line runs do not seed: the colors are edited in the window.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping
from pathlib import Path

logger = logging.getLogger(__name__)

#: The ``entities`` subsections of ``plot_settings.yaml`` that plot legend labels map to.
RELEVANT_ENTITY_CLASSES = ("nodeGroup", "flowGroup", "unit", "connection", "node", "storage")


def seed_input_entity_colors(project_path: Path, sources: Iterable[Mapping[str, Iterable[str]] | None]) -> bool:
    """Add the entities of the project's input sources to its ``plot_settings.yaml``, and remove those that are gone.

    *sources* are ALL the input sources of the project, each with its names by class (:data:`RELEVANT_ENTITY_CLASSES`),
    or ``None`` for one that could not be read (a workbook not converted yet, a missing or locked file, another data
    version).  A new name gets the first palette color unused in its class
    (:func:`flextool.scenario_comparison.plot_settings_seed.seed_colors_into_plot_settings`), in the order that the
    plots show the names in.  When every source was read, the names are the full set, and entities that no source has
    are removed; else nothing is: they may be in the source that was not read, and their colors stay.

    A project without a file of its own gets one first
    (:func:`flextool.plot_outputs.color_template.resolve_plot_settings_path`,
    :func:`flextool.gui.project_utils.seed_plot_settings`), so that the bundled file is never written.  When the file
    changes, the cache of the color template is cleared.  Returns whether the file was changed."""
    from flextool.plot_outputs.color_template import (
        _clear_cache,
        _default_path,
        resolve_plot_settings_path,
    )
    from flextool.plot_outputs.ordering import ENTITY, ordered_labels
    from flextool.scenario_comparison.plot_settings_seed import (
        seed_colors_into_plot_settings,
    )

    every_source_read = True
    union: dict[str, set[str]] = {cls: set() for cls in RELEVANT_ENTITY_CLASSES}
    for source in sources:
        if source is None:
            every_source_read = False
            continue
        for cls, names in source.items():
            union[cls].update(names)

    entity_names = {cls: ordered_labels(list(names), ENTITY) for cls, names in union.items()}
    # The full (possibly empty) set of every class, so that a class that lost all its entities is cleared.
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
