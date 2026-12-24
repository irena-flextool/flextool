"""Self-healing creation of lightweight settings SQLite databases.

FlexTool accepts three small, user-editable SQLite databases as
command-line inputs: ``output_info.sqlite`` (output-location mapping),
``output_settings.sqlite`` (per-scenario output configuration), and
``comparison_settings.sqlite`` (scenario-comparison configuration).
These were previously created only by ``flextool-update``, which users
had to remember to run at least once.  On a fresh clone, forgetting
this leads to opaque "file not found" errors from ``spinedb_api``.

This module lets the main runtime paths seed them on demand from their
tracked JSON templates under ``schemas/``.  The logic is intentionally
conservative:

* Only file basenames in :data:`SETTINGS_TEMPLATES` are auto-seeded.
  Other ``*.sqlite`` paths the user passes are left alone.
* Existing files are never overwritten — user edits always persist.
* Parent directories are created as needed.

For heavier templates (``examples.sqlite``, ``results_template.sqlite``,
``example_input.xlsx``) the canonical path remains ``flextool-update``;
those require migrations that aren't appropriate to run on every solve.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from flextool.sqlite_url import sqlite_file_path

from .initialize_database import initialize_database


_LOGGER = logging.getLogger(__name__)


SETTINGS_TEMPLATES: dict[str, str] = {
    "output_info.sqlite": "output_info_template.json",
    "output_settings.sqlite": "output_settings_template.json",
    "comparison_settings.sqlite": "comparison_settings_template.json",
}
"""Mapping from settings-DB basename to the JSON template that seeds it.

Templates are looked up under ``flextool/schemas/`` via
``importlib.resources`` (see :func:`ensure_settings_db`).  Keys are
compared case-sensitively against ``Path.name`` of the target path, not
full paths — so a user-custom name like ``my_config.sqlite`` is
intentionally not auto-seeded.
"""


def ensure_settings_db(
    target: str | Path,
    *,
    logger: Optional[logging.Logger] = None,
) -> Optional[Path]:
    """If ``target`` is a known settings DB (by basename) and does not
    yet exist, create it from the corresponding JSON template.

    ``target`` may be a filesystem path or a ``sqlite:///`` URL
    (:func:`~flextool.sqlite_url.sqlite_file_path`; any other database URL
    is left alone).  The JSON template ships inside the ``flextool``
    package (``flextool/schemas/<template>``).
    """
    log = logger or _LOGGER
    if target is None:
        return None
    path = sqlite_file_path(target)
    if path is None:
        return None

    template_name = SETTINGS_TEMPLATES.get(path.name)
    if template_name is None:
        return None
    if path.exists():
        return None

    from flextool._resources import package_data_path
    template_path = package_data_path(f"schemas/{template_name}")
    if not template_path.is_file():
        log.warning(
            "Cannot auto-seed %s: template %s is missing.",
            path, template_path,
        )
        return None

    path.parent.mkdir(parents=True, exist_ok=True)
    initialize_database(str(template_path), str(path))
    log.info("Seeded %s from %s", path, template_path)
    return path


__all__ = ["SETTINGS_TEMPLATES", "ensure_settings_db"]
