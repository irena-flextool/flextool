"""Converting old storages into built-in storages from the FlexTool window (the rules are
``flextool-flatten-storages``'s, :mod:`flextool.update_flextool.flatten_storages`).  The conversion is made in the
database itself, in one write transaction (:func:`~flextool.update_flextool.flatten_storages.flatten_in_place`).

* A test build converts each of its test copies (``<name>.v85test.sqlite``) once: every migration run of the
  window converts the current, not frozen copies that do not carry the conversion marker yet (the conversion writes
  it, also when nothing converts).  So a copy is converted right after its upgrade, and a copy another program
  kept busy is converted at the next refresh; a deleted copy is copied, upgraded and converted again.  The summary
  goes to the Execution window and the GUI log, the full report beside the copy.  Excel copies are not converted.
* A normal build offers the conversion of a database it has just upgraded across version 85, when a storage would
  convert: Convert / Not now, the report one click away.  The offer comes only with that upgrade, so a database the
  user said "Not now" to is not asked about again (it is current from then on; the storages page names the command
  for later); within a session a database is asked about at most once.

Frozen sources are never converted.  :func:`after_upgrade`, :func:`pending_test_copies` and
:func:`convert_test_copy` run on the migration worker (no Tk); :func:`offer` on the Tk thread.
"""
from __future__ import annotations

import logging
import tkinter as tk
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

from flextool import project_paths
from flextool.source_files import file_behind
from flextool.source_kinds import kind_of_file

logger = logging.getLogger(__name__)

DOCS = "reference/storages.md#converting-existing-storages"

#: The databases the user answered "Not now" (or closed the question) this session.
_declined: set[Path] = set()


@dataclass(frozen=True)
class Offer:
    """A database a normal build has just upgraded, whose storages *plan* (a dry run) would convert; *kept_copy*: the
    copy the upgrade kept of it, if any."""
    name: str
    path: Path
    kept_copy: Path | None
    plan: object                # flatten_storages.FlattenResult


def crossed_storage_class(upgrade) -> bool:
    """Whether the window's upgrade *upgrade* (``message_sources.UpgradeResult``) took a database that is not frozen
    from before the storage class (data version 85) to it or later."""
    from flextool.update_flextool.migration_backup import KEPT_COPY_VERSION

    return (upgrade.upgraded and not upgrade.failed and upgrade.copy_of is None
            and upgrade.before is not None and upgrade.after is not None
            and upgrade.before < KEPT_COPY_VERSION <= upgrade.after)


def after_upgrade(upgrade, mode: str) -> Offer | None:
    """After a normal build's window upgraded one file (*mode* as ``main_window.upgrade_one``): the :class:`Offer` of a
    database upgraded across version 85 with storages to convert.  Nothing in a test build (its copies are converted
    by :func:`convert_test_copy`), for a frozen source, or when the plan cannot be read (logged)."""
    from flextool.update_flextool.flatten_storages import flatten_in_place

    if project_paths.active() or mode != "plain" or not crossed_storage_class(upgrade):
        return None
    path = file_behind(Path(upgrade.path))
    try:
        plan = flatten_in_place(path, dry_run=True)
    except Exception as exc:
        logger.warning("Could not check which storages of %s can be converted (%s).", path.name, exc, exc_info=True)
        return None
    if not plan.converted:
        return None
    return Offer(upgrade.name, path, upgrade.kept_copy, plan)


def pending_test_copies(paths: Iterable[Path]) -> list[Path]:
    """The test copies among the sqlite sources *paths* that a test build converts now: current (upgraded), not
    frozen and without the conversion marker.  ``[]`` outside a test build."""
    if not project_paths.active():
        return []
    from flextool.update_flextool import FLEXTOOL_DB_VERSION
    from flextool.update_flextool.flatten_storages import converted_marker  # imports the engine: test builds only
    from flextool.update_flextool.frozen import FrozenCheckError, read_db_version_ro, read_frozen

    pending: list[Path] = []
    for path in paths:
        if not kind_of_file(path).spine_database or not project_paths.is_copy(path) or not path.is_file():
            continue
        try:
            if (read_db_version_ro(path) == FLEXTOOL_DB_VERSION and read_frozen(path) is None
                    and converted_marker(path) is None):
                pending.append(path)
        except FrozenCheckError as exc:
            logger.info("Test build: %s cannot be read now (%s); its storages are converted at a later refresh.",
                        path.name, exc)
    return pending


def convert_test_copy(path: Path, emit: Callable[[str], None]) -> bool:
    """Convert the storages of the test copy *path* (:func:`pending_test_copies`); the summary goes to *emit* (the
    Execution window) and the GUI log.  Returns whether it was done; a failure leaves the copy as it was (one
    transaction) and the next refresh tries again."""
    from flextool.update_flextool.flatten_storages import flatten_in_place, report_paths, summary_lines

    try:
        result = flatten_in_place(path)
    except Exception as exc:
        logger.warning("Test build: the storages of %s were not converted (%s); it is as it was, and the next "
                       "refresh tries again.", path.name, exc, exc_info=True)
        emit(f"{path.name}: the storages were not converted ({exc}); the next refresh tries again.")
        return False
    lines = [f"Test build: converted the storages of {path.name} into built-in storages where they qualify "
             f"(full report: {report_paths(path)[0]}):", *(f"  {line}" for line in summary_lines(result))]
    for line in lines:
        emit(line)
    logger.warning("\n".join(lines))
    return True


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
        "go, and the model stays the same. The report lists every change. "
        + (f"The copy of the database from before the upgrade, {item.kept_copy.name}, stays as it is."
           if item.kept_copy is not None else "The upgrade kept no copy of the database from before it."),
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
