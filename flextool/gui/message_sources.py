"""The message list's real sources (design ``specs/gui_message_list_design.md`` §3.1; package M3a).

Each source is a ``source(store) -> list[GuiMessage]`` (:data:`flextool.gui.messages.MessageSource`) that builds
its messages, texts included, from current facts at every recompute.  No Tk here.

- ``value_list_check`` (W-0490, package M3b): one message per input-source database that
  ``possible_value_list_overwrite_ro`` flags (:meth:`~flextool.gui.input_sources.InputSourceManager.value_list_findings`),
  with a "Copy repair command" button.  Not dismissable: a valid repair record (the repair tool) ends the finding,
  and with it the message.  TODO(v5.0.0): remove with W-0490.
- ``changed_defaults``: one message per input-source database whose defaults are not FlexTool's, so that a run of it stops
  (:meth:`~flextool.gui.input_sources.InputSourceManager.changed_defaults`), with a "Copy reset command" button
  where that command can help.  A
  dismissal holds for those differences only.  Not for a database with a W-0490 message: that is repaired first.
- ``database_upgraded``: the pending upgrade events (one per database, posted by :func:`post_upgrades` after a
  migration run) of the databases that are input sources of the open project, all in one message: the database's
  own message for one, a grouped message listing each database (``GuiMessage.covers``) for several.
- ``database_unreadable``: one message per :class:`~flextool.gui.input_sources.PlanningNote` of the latest
  migration plan (a file whose data version or frozen marker cannot be read; in a test build, the original of a test
  copy that an older test build upgraded).
- ``solver_defaults_updated``: the open project's pending event (posted when its old solver settings were
  updated); its text is the shared behaviour-change text (:func:`~flextool.gui.settings_io.solver_defaults_message`).
- ``settings_unreadable``: the open project's pending event, posted when its ``settings.yaml`` could not be read at
  project open (the project opened with default settings; the event's facts name the reason and the kept copy).
- ``update_available``: the stored offered FlexTool version, for a PyPI install with the start-up update check on.
"""
from __future__ import annotations

import hashlib
import logging
import os
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from flextool._child_python import user_shell
from flextool.cli.cmd_repair_value_list import repair_command
from flextool.cli.cmd_reset_defaults import reset_command
from flextool.gui.messages import (
    MESSAGE_SPECS,
    USER_KEY,
    GuiMessage,
    MessageAction,
    MessageCenter,
    MessageSource,
    MessageStore,
    covers_instance,
    database_key,
    project_key,
)

_logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from flextool.gui.input_sources import PlanningNote
    from flextool.update_flextool.shipped_defaults import DefaultDifference
    from flextool.update_flextool.value_list_history import Finding

_VALUE_LIST = MESSAGE_SPECS["value_list_check"]
_DEFAULTS = MESSAGE_SPECS["changed_defaults"]
_UPGRADED = MESSAGE_SPECS["database_upgraded"]
_UNREADABLE = MESSAGE_SPECS["database_unreadable"]
_SOLVER = MESSAGE_SPECS["solver_defaults_updated"]
_SETTINGS_UNREADABLE = MESSAGE_SPECS["settings_unreadable"]
_UPDATE = MESSAGE_SPECS["update_available"]

_OLDER_FLEXTOOL = "An older FlexTool may not be able to run it any more."
_OLDER_FLEXTOOL_THEM = "An older FlexTool may not be able to run them any more."
_GONE_WHEN_READABLE = ("Close other programs that use it and press Refresh; this message goes away once FlexTool "
                       "can read the file.")


@dataclass(frozen=True)
class UpgradeResult:
    """What the migration of one file did (``main_window.upgrade_one``).

    *before* / *after*: the data version read before and after (``None`` when it could not be read); *copy_of*:
    the frozen file's name when *path* is its upgraded copy; *messages*: those of ``check_and_upgrade_database``;
    *notices*: the behaviour-change ids whose markers the upgrade added; *undecided*: the units the upgrade could
    not decide a ``minimum_time_method`` for; *undecided_nodes*: the storages it could not decide a
    ``storage_start_end_method`` for; *undecided_lifetime*: the units, connections and storages (``<class>
    <name>``) it wrote no ``lifetime_method`` on although they relied on the old default; *kept_copy*: the copy of the database from before the upgrade that the upgrade
    kept (``<name>.v84.bak``, ``<name>.v84.2.bak`` ...), ``None`` when it kept none.
    """
    name: str
    path: Path
    before: int | None
    after: int | None
    copy_of: str | None
    upgraded: bool
    failed: bool
    messages: list[str] = field(default_factory=list)
    notices: tuple[str, ...] = ()
    undecided: tuple[str, ...] = ()
    undecided_nodes: tuple[str, ...] = ()
    undecided_lifetime: tuple[str, ...] = ()
    kept_copy: Path | None = None


def post_upgrades(center: MessageCenter | None, results: Iterable[UpgradeResult], run: str) -> None:
    """Post a ``database_upgraded`` event for every file that was upgraded and did not fail (*run*: the start of
    the migration run, which makes each event a new message).  Nothing without a center.

    The facts hold the added notices' ids (the texts are rebuilt at each recompute) and the undecided units and
    nodes; an event still pending for the file (not dismissed) gives its notices and names to the new one, so an
    earlier upgrade's list is not lost (the earlier names are not checked again)."""
    if center is None:
        return
    pending = center.store.pending("database_upgraded")
    for r in results:
        if not r.upgraded or r.failed:
            continue
        key = database_key(r.path)
        facts: dict[str, Any] = {"from": r.before, "to": r.after, "copy_of": r.copy_of}
        if r.before is not None and r.before == r.after:
            facts["schema"] = True
        old = (pending.get(key) or {}).get("facts") or {}
        for fact, new in (("notices", r.notices), ("undecided", r.undecided), ("undecided_nodes", r.undecided_nodes),
                          ("undecided_lifetime", r.undecided_lifetime)):
            merged = list(dict.fromkeys([*_str_list(old.get(fact)), *new]))
            if merged:
                facts[fact] = merged
        center.post_event("database_upgraded", key, Path(r.path).name, run=run, facts=facts)


def _str_list(value: Any) -> list[str]:
    """*value* as a list of strings (a fact read back from the store file); ``[]`` for anything else."""
    return [v for v in value if isinstance(v, str)] if isinstance(value, list) else []


def failure_lines(results: Iterable[UpgradeResult], *, cancelled: bool) -> list[str]:
    """The lines of the "upgrade failed" box: the first paragraph of each message of a failed file, and of a file
    that neither upgraded nor failed but has messages (such as "spinedb_api not available"), unless the user
    cancelled the run (then the Execution window has them).  Tracebacks stay in the Execution window
    (:func:`_box_line`)."""
    lines: list[str] = []
    for r in results:
        if r.failed or (not r.upgraded and r.messages and not cancelled):
            lines.extend(_box_line(msg) for msg in r.messages if msg.strip())
    return lines


def _box_line(message: str) -> str:
    """A migration message without its traceback (``check_and_upgrade_database`` puts ``Error: …`` and the
    traceback after blank lines); the traceback is in the Execution window, so "below" points there."""
    head, *rest = (part.strip() for part in message.split("\n\n"))
    head = head.replace("the traceback below", "the traceback in the Execution window")
    error = next((part for part in rest if part.startswith("Error:")), None)
    return f"{head} {error}" if error else head


# -- texts -----------------------------------------------------------------------------------------------------------
def _versions(facts: dict) -> str:
    """``"from data version 80 to 82"`` (or ``"to data version 82"`` when the version before is not known)."""
    before, after = facts.get("from"), facts.get("to")
    if before is not None and after is not None and before != after:
        return f"from data version {before} to {after}"
    return f"to data version {after}" if after is not None else "to the current data version"


def _upgrade_notes(facts: dict, of: str | None = None) -> tuple[str, ...]:
    """The notice paragraphs of one upgrade event (:func:`_notice_paragraphs`, without the closing note)."""
    return _notice_paragraphs(_str_list(facts.get("notices")),
                              [(text, code, _str_list(facts.get(key))) for key, code, text in _UNDECIDED_LISTS], of)


def upgraded_text(facts: dict) -> tuple[str, tuple[str, ...]]:
    """Title and paragraphs of a ``database_upgraded`` message of one database, from the facts of its event."""
    copy_of = facts.get("copy_of")
    versions = _versions(facts)
    notes = _upgrade_notes(facts)
    if notes:
        notes = (*notes, _NOTES_CLOSING)
    if copy_of:
        return "An upgraded copy was added", (
            f"This is an upgraded copy of the frozen database {copy_of} ({versions}), added as a new input "
            "source. The frozen file is unchanged.", *notes)
    if facts.get("schema"):
        return "This database was upgraded", (
            f"FlexTool updated the database format of this file so that this FlexTool can run it. {_OLDER_FLEXTOOL}",
            *notes)
    return "This database was upgraded", (
        f"FlexTool upgraded it {versions} so that this FlexTool can run it. {_OLDER_FLEXTOOL}", *notes)


def upgraded_group_text(events: Iterable[tuple[str, dict]]) -> tuple[str, tuple[str, ...]]:
    """Title and paragraphs of the one ``database_upgraded`` message of several databases (*events*: the label and
    facts of each database's event, in the order to list them): a line per database with its data versions (or
    its frozen original), then each database's notices with its name in their headings, the closing note once."""
    events = list(events)
    lines, notes = [], []
    for label, facts in events:
        copy_of = facts.get("copy_of")
        if copy_of:
            lines.append(f"{label}: an upgraded copy of the frozen database {copy_of} ({_versions(facts)}), added as "
                         "a new input source; the frozen file is unchanged")
        elif facts.get("schema"):
            lines.append(f"{label}: database format updated")
        else:
            lines.append(f"{label}: {_versions(facts)}")
        notes.extend(_upgrade_notes(facts, of=label))
    return f"{len(events)} databases were upgraded", (
        f"FlexTool upgraded these databases so that this FlexTool can run them. {_OLDER_FLEXTOOL_THEM}",
        "\n".join(lines), *notes, *((_NOTES_CLOSING,) if notes else ()))


#: How many undecided units (or nodes) the upgrade message names (the code after the list names them all).
UNDECIDED_SHOWN = 10
_UNDECIDED = ("Since the upgrade did not decide the minimum up/down methods for the following units, they are "
              "currently operated without those limits even though they have minimum up/down time parameter "
              "values. Please choose a method to activate the limits.")
_UNDECIDED_NODES = ("The upgrade could not keep the results of the following storages unchanged: their "
                    "storage_start_end_method fixes the storage state at the start or end, but in some scenarios "
                    "they have no storage_state_start or storage_state_end value. A run of such a scenario stops "
                    "with an error. Please add the missing value, or set storage_start_end_method so that it leaves "
                    "that state free (for example fix_nothing).")
_UNDECIDED_LIFETIME = ("The upgrade did not write lifetime_method on the following units, connections and storages: "
                       "in some scenarios they take it from another alternative that the written value would "
                       "override. Where they have no method of their own, their capacity now retires at the end of its "
                       "lifetime_technical. Please set lifetime_method on them.")
#: The undecided lists of a ``database_upgraded`` event: (facts key, the code that names them all, paragraph).
#: W-0231 names the units at each run; the nodes are named by the run's error, after the notice W-0601; W-0642 names
#: the lifetime entities at each run.
_UNDECIDED_LISTS = (("undecided", "W-0231", _UNDECIDED), ("undecided_nodes", "W-0601", _UNDECIDED_NODES),
                    ("undecided_lifetime", "W-0642", _UNDECIDED_LIFETIME))


_NOTES_CLOSING = ("Each run names the affected entities in its Notes; delete a note's marker in the database's "
                  "Metadata tab once checked.")


def _notice_paragraphs(ids: list[str], undecided: list[tuple[str, str, list[str]]],
                       of: str | None = None) -> tuple[str, ...]:
    """The paragraphs naming the behaviour notices an upgrade added (*ids*; unknown ids skipped), results-changing
    ones first, each group a heading and one line per notice (``<code>: <console text>``, in code order); each
    *undecided* list ``(paragraph, code, names)`` with names under the results heading, as its paragraph and the
    names (capped at :data:`UNDECIDED_SHOWN`) followed by the code.  ``()`` when there are none.  *of*: the
    database the headings name (``None``: "this model" / "the upgrade", for a database's own message).  Headings
    end in ":" and lines have no sentence end; the caller adds :data:`_NOTES_CLOSING` (one sentence) after them
    (plus the sentences of each undecided list's paragraph: two for the units, three for the nodes and for the
    lifetime entities)."""
    from flextool.run_warnings._behaviour_specs import BEHAVIOUR_TEXTS, RESULTS_UNCHANGED

    known = sorted((i for i in dict.fromkeys(ids) if i in BEHAVIOUR_TEXTS), key=lambda i: BEHAVIOUR_TEXTS[i][0])

    def lines(group: list[str]) -> str:
        return "\n".join(f"{BEHAVIOUR_TEXTS[i][0]}: {BEHAVIOUR_TEXTS[i][1]}" for i in group)

    changing = [i for i in known if i not in RESULTS_UNCHANGED]
    unchanged = [i for i in known if i in RESULTS_UNCHANGED]
    out: list[str] = []
    undecided = [(text, code, names) for text, code, names in undecided if names]
    if changing or undecided:
        out.append(f"These FlexTool changes affect the results of {of or 'this model'}:")
        if changing:
            out.append(lines(changing))
        for text, code, names in undecided:
            more = len(names) - UNDECIDED_SHOWN
            out += [text, ", ".join(names[:UNDECIDED_SHOWN]) + (f" and {more} more" if more > 0 else "") + f" ({code})"]
    if unchanged:
        out += [f"The upgrade of {of} added these behaviour notes:" if of else "The upgrade added these behaviour notes:",
                lines(unchanged)]
    return tuple(out)


#: SQLite's own words for a file that is not a database (``SQLITE_NOTADB``) or a damaged one (``SQLITE_CORRUPT``).
_DAMAGED_DETAILS = ("file is not a database", "database disk image is malformed")


def unreadable_text(note: PlanningNote) -> tuple[str, tuple[str, ...]]:
    """Title and paragraphs of a ``database_unreadable`` message (inventory L2b).  A file whose read failed because
    it is not a database or is damaged says that first; the frozen-marker wording is for a database whose marker
    could not be read (a locked file)."""
    if note.kind == "frozen_unreadable" and any(words in note.text.lower() for words in _DAMAGED_DETAILS):
        return "FlexTool cannot read this database file", (
            "This file is not a FlexTool database, or it is damaged.",
            "Replace it with a good copy, or delete it from the input sources; this message goes away once FlexTool "
            "can read the file.",
            f"Details: {note.text}")
    if note.kind == "frozen_unreadable":
        return "FlexTool cannot tell whether this file is frozen", (
            "FlexTool could not read the file's frozen marker, so it did not check whether the file needs an "
            "upgrade. Another program may be using the file, or it may be damaged.",
            _GONE_WHEN_READABLE,
            f"Details: {note.text}")
    if note.kind == "stale_original":
        return "An older test build upgraded this file", (
            note.text,
            "This message goes away once the original is rebuilt or restored and the list is refreshed.")
    return "FlexTool cannot read this database file", (
        "FlexTool could not read which data version this file has, so it did not upgrade it. The file may be open "
        "in another program, damaged, or not a FlexTool database.",
        _GONE_WHEN_READABLE)


REPAIR_LABEL = "Copy repair command"
REPAIR_COPIED = "Copied"
RESET_LABEL = "Copy reset command"
DEFAULTS_TITLE = "A run of this database stops"


def repair_tooltip(os_name: str = os.name) -> str:
    """Where to paste the copied repair command (:func:`~flextool._child_python.user_shell`)."""
    return "Paste into PowerShell" if os_name == "nt" else "Paste into a terminal"


def changed_defaults_text(found: list[DefaultDifference]) -> tuple[str, tuple[str, ...]]:
    """Title and paragraphs of the ``changed_defaults`` message: the message of the run, and the command.  Where the
    command cannot help (``not_flextools_lists``), what is wrong; the steps that work are on the documentation page."""
    from flextool.update_flextool.shipped_defaults import differences_message, not_flextools_lists

    first, *rest = differences_message(found).splitlines()
    if lists := not_flextools_lists(found):
        rest = rest[:rest.index(lists)]
    named = [line.strip() for line in rest if line.startswith("  ")]
    if lists:
        return DEFAULTS_TITLE, (
            first, "\n".join(named), lists,
            "Upgrade an older copy of the database instead, or move the data to a new database through an Excel file: the "
            "documentation shows how.")
    return DEFAULTS_TITLE, (
        first, "\n".join(named), *(line for line in rest if not line.startswith("  ")),
        "The Copy reset command button copies the command that does this, to paste into a terminal; it keeps a backup and "
        "writes a report, and results can change.")


SOLVER_DEFAULTS_TITLE = "This project's solver settings were updated"


def settings_unreadable_text(file_name: str, reason: str, kept_copy: str | None) -> tuple[str, tuple[str, ...]]:
    """Title and paragraphs of the ``settings_unreadable`` message: *file_name* could not be read for *reason*;
    *kept_copy* is the name of the copy kept of it (``None``: none could be made)."""
    kept = (f"FlexTool kept the file as {kept_copy} in the project folder. To get the settings back, close "
            f"FlexTool, fix the copy in a text editor and put it in place of {file_name}."
            if kept_copy else
            "FlexTool could not make a copy of it, so it does not save this project's settings until it can read "
            "the file: close any other program that has it open, or fix it in a text editor, and open the project "
            "again.")
    return "This project's settings could not be read", (
        f"The project's {file_name} could not be read: {reason}. The project opened with default settings: "
        "external input sources, source numbers, solver and resource settings are not those you had.",
        kept)


def update_text(offered: str, installed: str) -> tuple[str, tuple[str, ...]]:
    """Title and paragraphs of the ``update_available`` message (inventory L4)."""
    return "A newer FlexTool is available", (
        f"FlexTool {offered} is available; you have {installed}. Click Update FlexTool… at the top right to "
        "install it.",)


#: The W-0490 message when its text cannot be built for a database (the finding stands; the docs explain it).
W0490_FALLBACK = ("Please check this database", (
    "A bug in a library that FlexTool uses may have changed this database when it was upgraded. Open the "
    "documentation to see what to check.",
    "FlexTool's repair tool writes a repaired copy and leaves this file as it is: the Copy repair command button "
    "copies the command to paste into a terminal.",
    "This message stays until a repaired file is in its place."))


#: The W-0490 message when the database's upgrade history cannot be read (no finding can be ruled out).
W0490_UNREADABLE = ("Please check this database", (
    "FlexTool could not read this database's upgrade history, so it cannot tell whether a bug in a library that "
    "FlexTool uses changed it when it was upgraded. Open the documentation to see what to check.",
    "FlexTool's repair tool checks the file and writes a repaired copy if one is needed: the Copy repair command "
    "button copies the command to paste into a terminal.",
    "FlexTool reads the file again at the next refresh."))


# -- sources ---------------------------------------------------------------------------------------------------------
def copy_repair_action(path: Path, clipboard: Callable[[str], None]) -> MessageAction:
    """The "Copy repair command" button: puts ``repair_command(path, shell=user_shell())`` (the repair tool's one
    command builder) on the clipboard; the button then reads "Copied" for a moment.  The GUI never runs the tool."""
    def run() -> str:
        clipboard(repair_command(path, shell=user_shell()))
        return REPAIR_COPIED
    return MessageAction(REPAIR_LABEL, run, tooltip=repair_tooltip())


def value_list_source(findings: Callable[[], Iterable[tuple[Path, list[Finding] | None]]],
                      clipboard: Callable[[str], None],
                      unreadable: Callable[[], Iterable[Path]] = tuple) -> MessageSource:
    """``value_list_check`` (W-0490) messages, one per database in *findings()* (``value_list_findings``: the
    flagged input sources of the open project; findings ``None``: its history could not be read, the generic
    :data:`W0490_UNREADABLE` text).  The generic text is left out for a database in *unreadable()* (the files with
    a ``database_unreadable`` message, such as "FlexTool cannot read this database file": that one is not
    dismissable either and stays until FlexTool can read the file, so nothing is silenced).  TODO(v5.0.0): remove with W-0490."""
    def source(_store: MessageStore) -> list[GuiMessage]:
        from flextool.update_flextool.value_list_history import gui_message

        out = []
        found_list = list(findings())
        cannot_read = ({database_key(p) for p in unreadable()}
                       if any(found is None for _p, found in found_list) else set())
        for path, found in found_list:
            if found is None and database_key(path) in cannot_read:
                continue
            try:        # one database's text failing must not hide W-0490 for the others, nor for itself
                title, paragraphs = W0490_UNREADABLE if found is None else gui_message(found)
            except Exception:
                _logger.exception("Message list: the W-0490 text of %s failed", path)
                title, paragraphs = W0490_FALLBACK
            out.append(GuiMessage(_VALUE_LIST, database_key(path), Path(path).name, title, paragraphs,
                                  action=copy_repair_action(path, clipboard)))
        return out
    return source


def changed_defaults_source(differences: Callable[[], Iterable[tuple[Path, list[DefaultDifference]]]],
                            damaged: Callable[[], Iterable[Path]], clipboard: Callable[[str], None]) -> MessageSource:
    """``changed_defaults`` messages, one per database in *differences()* that is not in *damaged()* (the databases with a
    W-0490 message)."""
    def source(_store: MessageStore) -> list[GuiMessage]:
        from flextool.update_flextool.shipped_defaults import difference_line, not_flextools_lists

        found_list = list(differences())
        skip = {database_key(p) for p in damaged()} if found_list else set()
        out = []
        for path, found in found_list:
            if database_key(path) in skip:
                continue
            title, paragraphs = changed_defaults_text(found)
            instance = hashlib.sha256("\n".join(map(difference_line, found)).encode("utf-8")).hexdigest()[:16]

            def run(path: Path = path) -> str:
                clipboard(reset_command(path, shell=user_shell()))
                return REPAIR_COPIED

            action = None if not_flextools_lists(found) else MessageAction(RESET_LABEL, run, tooltip=repair_tooltip())
            out.append(GuiMessage(_DEFAULTS, database_key(path), Path(path).name, title, paragraphs, instance=instance,
                                  action=action))
        return out
    return source


def upgraded_source(database_keys: Callable[[], Iterable[str]]) -> MessageSource:
    """The ``database_upgraded`` message of the pending events of the databases in *database_keys()* (the input
    sources of the open project): that database's own message for one event, one grouped message listing every
    database (by name) for several, none for none."""
    def source(store: MessageStore) -> list[GuiMessage]:
        keys = set(database_keys())
        events = sorted(((subject, entry) for subject, entry in store.pending("database_upgraded").items()
                         if subject in keys),
                        key=lambda item: (str(item[1].get("label", "")).casefold(), item[0]))
        if not events:
            return []
        if len(events) == 1:
            subject, entry = events[0]
            title, paragraphs = upgraded_text(entry.get("facts") or {})
            return [GuiMessage(_UPGRADED, subject, entry.get("label", ""), title, paragraphs,
                               instance=str(entry.get("run", "")))]
        covers = tuple((subject, str(entry.get("run", ""))) for subject, entry in events)
        title, paragraphs = upgraded_group_text((str(entry.get("label", "")), entry.get("facts") or {})
                                                for _subject, entry in events)
        return [GuiMessage(_UPGRADED, events[0][0], "", title, paragraphs, instance=covers_instance(covers),
                           covers=covers)]
    return source


def unreadable_source(notes: Callable[[], Iterable[PlanningNote]]) -> MessageSource:
    """``database_unreadable`` messages, one per note of the latest migration plan (*notes()*)."""
    def source(_store: MessageStore) -> list[GuiMessage]:
        out = []
        for note in notes():
            title, paragraphs = unreadable_text(note)
            out.append(GuiMessage(_UNREADABLE, database_key(note.path), note.name, title, paragraphs))
        return out
    return source


def solver_defaults_source(project_dir: Path, project_name: str) -> MessageSource:
    """The ``solver_defaults_updated`` message of the open project, while its event is pending."""
    subject = project_key(project_dir)

    def source(store: MessageStore) -> list[GuiMessage]:
        entry = store.pending("solver_defaults_updated").get(subject)
        if entry is None:
            return []
        from flextool.gui.settings_io import solver_defaults_message

        return [GuiMessage(_SOLVER, subject, f"Project {project_name}", SOLVER_DEFAULTS_TITLE,
                           solver_defaults_message(project_name), instance=str(entry.get("run", "")))]
    return source


def settings_unreadable_source(project_dir: Path, project_name: str) -> MessageSource:
    """The ``settings_unreadable`` message of the open project, while its event is pending."""
    subject = project_key(project_dir)

    def source(store: MessageStore) -> list[GuiMessage]:
        entry = store.pending("settings_unreadable").get(subject)
        if entry is None:
            return []
        facts = entry.get("facts") or {}
        title, paragraphs = settings_unreadable_text(str(facts.get("file", "settings.yaml")),
                                                     str(facts.get("reason", "")), facts.get("kept_copy"))
        return [GuiMessage(_SETTINGS_UNREADABLE, subject, f"Project {project_name}", title, paragraphs,
                           instance=str(entry.get("run", "")))]
    return source


def update_source(*, enabled: Callable[[], bool], is_git: Callable[[], bool], installed: Callable[[], str],
                  is_newer: Callable[[str], bool]) -> MessageSource:
    """The ``update_available`` message: the stored offered version while it is newer than the installed one, the
    install is not a git checkout and the start-up update check is on (*enabled()*)."""
    def source(store: MessageStore) -> list[GuiMessage]:
        offered = store.offered_version()
        if offered is None or not enabled() or is_git() or not is_newer(offered):
            return []
        title, paragraphs = update_text(offered, installed())
        return [GuiMessage(_UPDATE, USER_KEY, "", title, paragraphs, instance=offered)]
    return source


def update_check_enabled(global_settings: object) -> bool:
    """Whether the start-up update check runs: the preference is on and ``FLEXTOOL_NO_UPDATE_CHECK`` is unset."""
    return (not os.environ.get("FLEXTOOL_NO_UPDATE_CHECK")
            and bool(getattr(global_settings, "check_updates_on_startup", True)))


def project_sources(main: Any, project_dir: Path, project_name: str) -> list[MessageSource]:
    """The sources of the project *project_name* open in *main* (the main window; its input source manager and
    global settings are read at each recompute)."""
    from flextool.update_flextool import install_info

    git = install_info.is_git_install()

    def mgr() -> Any:
        return getattr(main, "input_source_mgr", None)

    def database_keys() -> list[str]:
        m = mgr()
        return [database_key(p) for p in m._registered_sqlite_paths()] if m is not None else []

    def notes() -> list[PlanningNote]:
        m = mgr()
        return list(getattr(m, "planning_notes", [])) if m is not None else []

    def unreadable_paths() -> list[Path]:
        return [note.path for note in notes()]

    def value_list_findings() -> list[tuple[Path, list[Finding] | None]]:
        m = mgr()
        return m.value_list_findings() if m is not None else []

    def changed_defaults() -> list[tuple[Path, list[DefaultDifference]]]:
        m = mgr()
        return m.changed_defaults() if m is not None else []

    def clipboard(text: str) -> None:
        main.clipboard_clear()
        main.clipboard_append(text)

    return [
        value_list_source(value_list_findings, clipboard, unreadable_paths),
        changed_defaults_source(changed_defaults, lambda: [p for p, _found in value_list_findings()], clipboard),
        unreadable_source(notes),
        upgraded_source(database_keys),
        solver_defaults_source(project_dir, project_name),
        settings_unreadable_source(project_dir, project_name),
        update_source(enabled=lambda: update_check_enabled(getattr(main, "global_settings", None)),
                      is_git=lambda: git, installed=install_info.flextool_version_label,
                      is_newer=install_info.is_newer_than_installed),
    ]
