"""Structured seeding of discovered colors into ``plot_settings.yaml``.

The GUI color/order picker (Stage 6) is now the canonical editor for the
project ``plot_settings.yaml``, so the file is treated as a plain STRUCTURED
data file: load with :mod:`pyyaml`, modify the dict, dump with
``sort_keys=False`` to preserve key order (= stacking order).  Comments are no
longer preserved in the PROJECT file — they live only in the bundled template
(schema reference) and as future UI tooltips/labels.

This module provides the single read/modify/write helper used by both seeds:

* the upfront **input-DB** seed
  (:mod:`flextool.scenario_comparison.input_entity_colors`), which knows the
  FULL per-class entity set from the input DB and therefore ADDS new names and
  PRUNES stale ones; and
* the **dispatch** seed
  (:func:`flextool.scenario_comparison.orchestrator._seed_dispatch_colors_into_plot_settings`),
  which discovers only a SUBSET of entities and therefore ADDS only (never
  prunes).

Add semantics (always): for each entity class / scenario, names not already
present (case-insensitive) are appended AFTER the existing entries in that
subsection, each with the first palette color no entry of the subsection has
(:func:`~flextool.scenario_comparison.config_builder.add_names_with_unused_colors`).
Existing entry ORDER and existing VALUES are never disturbed (a user's
hand-picked color or order is preserved).

Prune semantics (opt-in, ``prune_entities``): names whose lowercased form is
NOT in the supplied full set for that class are removed from ``entities.<class>``.
Only ``entities.*`` is ever pruned; ``categories.*`` (schema-fixed) and
``scenarios`` are never pruned.

A pass that adds nothing and prunes nothing makes no write (returns ``False``),
so a freshly-copied, still-commented project file keeps its comments until the
first real change.
"""

from __future__ import annotations

from pathlib import Path

import yaml

from flextool._atomic_write import write_text_atomic
from flextool._yaml_file import load_yaml_file

# Entity classes managed in the ``entities`` section (the group class is split
# into nodeGroup/flowGroup by membership upstream).  Legacy ``group`` is NOT
# listed — old projects keep an inert ``entities.group`` section, never
# written or pruned here.
_ENTITY_CLASSES = ("nodeGroup", "flowGroup", "unit", "connection", "node", "storage")


def dump_plot_settings(data: dict) -> str:
    """Serialize a ``plot_settings.yaml`` mapping to text.

    Single source of truth for the dump parameters shared by the seed
    writer here and the GUI color/order picker
    (:mod:`flextool.gui.dialogs.plot_settings_picker`).  ``sort_keys=False``
    preserves KEY ORDER (= stacking order); ``default_flow_style=False``
    keeps the block style; ``allow_unicode=True`` round-trips unicode
    entity names verbatim.
    """
    return yaml.safe_dump(
        data,
        sort_keys=False,
        default_flow_style=False,
        allow_unicode=True,
    )


def _load_mapping(path: Path) -> dict:
    """Load *path* as a YAML mapping (``None`` / empty -> ``{}``).

    Raises :class:`ValueError` on a parse error or a non-mapping top level.
    """
    try:
        parsed = load_yaml_file(path)
    except yaml.YAMLError as exc:  # pragma: no cover - corrupt file
        raise ValueError(f"Cannot parse {path}: {exc}") from exc
    if parsed is None:
        return {}
    if not isinstance(parsed, dict):
        raise ValueError(f"{path} is not a YAML mapping")
    return parsed


def _existing_lc(section: dict) -> set[str]:
    """Lowercased key set of *section* (for case-insensitive de-dup)."""
    return {str(k).lower() for k in section}


def _prune_entries(section: dict, keep_lc: set[str]) -> bool:
    """Remove keys of *section* whose lowercase is NOT in *keep_lc*.

    Mutates *section* in place.  Returns ``True`` if anything was removed.
    """
    stale = [k for k in section if str(k).lower() not in keep_lc]
    for k in stale:
        del section[k]
    return bool(stale)


def seed_colors_into_plot_settings(
    path: Path,
    entity_names: dict[str, list[str]],
    scenario_names: list[str],
    prune_entities: dict[str, set[str]] | None = None,
) -> bool:
    """Structurally add (and optionally prune) colors in ``plot_settings.yaml``.

    *entity_names* maps entity class (``nodeGroup`` / ``flowGroup`` /
    ``unit`` / ``connection`` / ``node`` / ``storage``) to the names to add, in
    order (unknown classes are ignored); *scenario_names* are the names for the
    ``scenarios`` section.

    ADD: names not already present (active key, case-insensitively) in their
    target (sub)section are appended AFTER the existing entries, each with the
    first color of the section's palette that no entry has (tab10 for the
    scenarios; :func:`~flextool.scenario_comparison.config_builder.add_names_with_unused_colors`).
    Existing entries — their order and their values — are never overwritten.

    PRUNE (only when *prune_entities* is given): for each class present in
    *prune_entities*, entity names in ``entities.<class>`` whose lowercased
    name is NOT in ``prune_entities[class]`` are removed.  This is how the
    input-DB seed drops entities that no longer exist in the DB.  Only
    ``entities.*`` is pruned — never ``categories.*`` (schema-fixed) nor
    ``scenarios``.  When *prune_entities* is ``None`` the call is add-only.

    The file is loaded with :func:`~flextool._yaml_file.load_yaml_file`, modified, and re-dumped
    with ``sort_keys=False`` so KEY ORDER (= stacking order) is preserved and
    ``"#RRGGBB"`` values round-trip as quoted strings.  ``categories.*``,
    ``scenarios``, and any unmanaged keys are preserved.

    Returns ``True`` when the file was modified, ``False`` when nothing was
    added or pruned (the no-op / idempotent case — the file is left untouched
    on disk so a still-commented fresh copy keeps its comments).
    """
    from flextool.scenario_comparison.config_builder import add_names_with_unused_colors

    path = Path(path)
    data = _load_mapping(path)

    modified = False

    # --- Entities: add + (optional) prune -----------------------------------
    entities = data.get("entities")
    entities_existed = isinstance(entities, dict)
    if not entities_existed:
        entities = {}

    for cls in _ENTITY_CLASSES:
        wanted = entity_names.get(cls) or []
        do_prune = prune_entities is not None and cls in prune_entities
        if not wanted and not do_prune:
            continue

        class_map = entities.get(cls)
        if not isinstance(class_map, dict):
            class_map = {}

        changed_here = False
        if wanted and add_names_with_unused_colors(class_map, wanted, entity_class=cls):
            changed_here = True
        if do_prune and _prune_entries(class_map, prune_entities[cls]):
            changed_here = True

        if changed_here:
            # Attach the (possibly newly created) class map to the section.
            entities[cls] = class_map
            modified = True

    # Only attach the entities section if we actually changed something and
    # there is content to write — never inject an empty section on a no-op.
    if modified and entities and not entities_existed:
        data["entities"] = entities

    # --- Scenarios: add only -------------------------------------------------
    if scenario_names:
        scenarios = data.get("scenarios")
        if not isinstance(scenarios, dict):
            scenarios = {}
        if add_names_with_unused_colors(scenarios, scenario_names, use_tab10=True):
            data["scenarios"] = scenarios
            modified = True

    if not modified:
        return False

    # Atomically: a new file, so the cached parse of the old one (load_yaml_file) is never taken for it.
    write_text_atomic(path, dump_plot_settings(data))
    return True
