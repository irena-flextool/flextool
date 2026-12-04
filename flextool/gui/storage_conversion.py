"""Converting old storages into built-in storages from the FlexTool window, right after the upgrade to data version 85
(decision D76; the rules are ``flextool-flatten-storages``'s, :mod:`flextool.update_flextool.flatten_storages`).

* A test build converts each of its test copies (``<name>.v85test.sqlite``) once: when the window upgrades the
  copy across version 85, which happens once per copy (a deleted copy is copied, upgraded and converted again).
  The summary goes to the Execution window and the GUI log, the full report beside the copy.
* A normal build offers the conversion of a database it has just upgraded across version 85, when a storage would
  convert: Convert / Not now, the report one click away.  The offer comes only with that upgrade, so a database the
  user said "Not now" to is not asked about again (it is current from then on; the storages page names the command
  for later); within a session a database is asked about at most once.

Frozen sources are never converted (only ``"plain"`` upgrades count).  :func:`after_upgrade` runs on the migration
worker (no Tk); :func:`offer` on the Tk thread.
"""
from __future__ import annotations

import logging
import tkinter as tk
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from flextool import project_paths

logger = logging.getLogger(__name__)

DOCS = "reference/storages.md#converting-existing-storages"

#: The databases the user answered "Not now" (or closed the question) this session.
_declined: set[Path] = set()


@dataclass(frozen=True)
class Offer:
    """A database a normal build has just upgraded, whose storages *plan* (a dry run) would convert."""
    name: str
    path: Path
    before: int
    plan: object                # flatten_storages.FlattenResult


def crossed_storage_class(upgrade) -> bool:
    """Whether the window's upgrade *upgrade* (``message_sources.UpgradeResult``) took a database that is not frozen
    from before the storage class (data version 85) to it or later."""
    from flextool.update_flextool.migration_backup import KEPT_COPY_VERSION

    return (upgrade.upgraded and not upgrade.failed and upgrade.copy_of is None
            and upgrade.before is not None and upgrade.after is not None
            and upgrade.before < KEPT_COPY_VERSION <= upgrade.after)


def after_upgrade(upgrade, mode: str, emit: Callable[[str], None]) -> Offer | None:
    """After the window upgraded one file (*mode* as ``main_window.upgrade_one``): convert a test build's copy, or
    return the :class:`Offer` of a normal build's database with storages to convert; *emit* writes a line to the
    Execution window.  Nothing for a frozen source, an upgrade that did not cross version 85, or a failure (logged
    and emitted; the database is as the upgrade left it)."""
    from flextool.update_flextool.flatten_storages import flatten_in_place, report_paths, summary_lines

    if mode != "plain" or not crossed_storage_class(upgrade):
        return None
    path = Path(upgrade.path)
    if project_paths.active():
        if not project_paths.is_copy(path):
            return None
        try:
            result = flatten_in_place(path)
        except Exception as exc:
            logger.error("Test build: the storages of %s were not converted (%s); it is as the upgrade left it.",
                         path.name, exc, exc_info=True)
            emit(f"{path.name}: the storages were not converted: {exc}")
            return None
        lines = [f"Test build: converted the storages of {path.name} into built-in storages where they qualify "
                 f"(full report: {report_paths(path)[0]}):", *(f"  {line}" for line in summary_lines(result))]
        for line in lines:
            emit(line)
        logger.warning("\n".join(lines))
        return None
    try:
        plan = flatten_in_place(path, dry_run=True)
    except Exception as exc:
        logger.warning("Could not check which storages of %s can be converted (%s).", path.name, exc, exc_info=True)
        return None
    if not plan.converted:
        return None
    return Offer(upgrade.name, path, upgrade.before, plan)


def offer(parent: tk.Misc, item: Offer) -> bool:
    """Ask whether to convert the storages of *item* (not for a database declined this session); returns whether
    they were converted."""
    from flextool.gui.dialogs import message_box
    from flextool.update_flextool.flatten_storages import flatten_in_place, report_paths, summary_lines

    key = item.path.resolve()
    if key in _declined:
        return False
    plan = item.plan
    count = len(plan.converted)
    title = ("1 storage can be converted to a built-in storage" if count == 1
             else f"{count} storages can be converted to built-in storages")
    paragraphs = [
        f"{item.name} was upgraded to this FlexTool. Its storages are kept as they were (storage_method "
        "node_is_the_storage); these are exactly what a built-in storage builds itself:",
        message_box.name_list(f"{c.new_name or name}: {c.method} on node {c.node}"
                              for name, c in plan.converted.items()),
        "Convert replaces each by a built-in storage on its node: the storage node and its connection or units "
        "go, and the model stays the same. The report lists every change. The copy of the database from before "
        f"the upgrade ({item.path.name}.v{item.before}.bak) stays as it is.",
    ]
    if plan.refused:
        other = len(plan.refused)
        paragraphs.append("1 other storage stays as it is; the report says why." if other == 1
                          else f"{other} other storages stay as they are; the report says why.")
    paragraphs.append("Not now leaves the database as it is. You can convert it later with the command "
                      "flextool-flatten-storages.")
    while True:
        answer = message_box.ask(parent, title, *paragraphs,
                                 buttons=(("Show report", "report"), ("Convert", "convert"), ("Not now", None)),
                                 default="convert", docs=DOCS)
        if answer == "report":
            message_box.tell(parent, f"Storage conversion report: {item.name}",
                             message_box.all_names(plan.report_text().rstrip("\n").splitlines()), docs=DOCS)
            continue
        break
    if answer != "convert":
        _declined.add(key)
        logger.info("%s: storages not converted (the user chose Not now).", item.name)
        return False
    try:
        parent.configure(cursor="watch")
        parent.update_idletasks()
    except (tk.TclError, AttributeError):
        pass
    try:
        result = flatten_in_place(item.path)
    except Exception as exc:
        logger.error("Converting the storages of %s failed", item.path, exc_info=True)
        message_box.tell(parent, "The storages were not converted", f"{item.name}: {exc}",
                         "The database is as it was.", kind="error", docs=DOCS)
        return False
    finally:
        try:
            parent.configure(cursor="")
        except (tk.TclError, AttributeError):
            pass
    lines = summary_lines(result)
    logger.warning("Converted the storages of %s:\n  %s", item.path, "\n  ".join(lines))
    message_box.tell(parent, "Storages converted", f"{item.name}:", message_box.name_list(lines),
                     f"The full report is {report_paths(item.path)[0]}.", docs=DOCS)
    return bool(result.written)
