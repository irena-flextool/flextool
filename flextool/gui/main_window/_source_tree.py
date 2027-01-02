"""The input-source list: its events, context menus, ghost rows, freezing, tooltips and button states.

A mixin of :class:`flextool.gui.main_window.MainWindow`.
"""
from __future__ import annotations

import tkinter as tk
from tkinter import simpledialog

from flextool.gui._menus import popup_at_pointer
from flextool.gui.data_models import InputSourceInfo
from flextool.gui.dialogs import message_box
from flextool.gui.main_window._helpers import (
    ERROR_ROW_TIP,
    STATUS_EDITING,
    STATUS_EMPTY,
    STATUS_ERR,
    STATUS_OK,
    _DOCS_MIGRATION,
    _DOCS_OLD_WORKBOOK,
    _GHOST_IID_PREFIX,
    _is_ghost_iid,
    logger,
)
from flextool.source_kinds import EXPERIMENTAL, NOT_FOR_NODAL


def _folders(count: int) -> str:
    """ "The result folder" / "The N result folders", for the ghost-row questions."""
    return "The result folder" if count == 1 else f"The {count} result folders"


def updatable_workbook(source: InputSourceInfo) -> bool:
    """Whether "Update to current version…" is offered for *source*: a workbook of a kind that FlexTool
    rewrites (it writes no ``.ods``), in ``input_sources/`` (an external file is never rewritten from the project), at
    an older data version, not open for editing."""
    from flextool.update_flextool import FLEXTOOL_DB_VERSION

    return (source.kind.rewritten and not source.external_rel_path and source.status != "editing"
            and source.data_version is not None and source.data_version < FLEXTOOL_DB_VERSION)


def old_workbook_tip(source: InputSourceInfo) -> str:
    """The tooltip line of a workbook whose data version is not this FlexTool's (``version_mark``)."""
    from flextool.update_flextool import FLEXTOOL_DB_VERSION

    assert source.data_version is not None
    if source.data_version > FLEXTOOL_DB_VERSION:
        return (f"FlexTool data version {source.data_version}, newer than this FlexTool ({FLEXTOOL_DB_VERSION}): "
                "update FlexTool to run it.")
    if updatable_workbook(source):
        then = "Right-click \u2192 Update to current version rewrites the file (the old one is kept)."
    elif source.external_rel_path:
        then = "It is outside the project: FlexTool does not rewrite it."
    elif source.status == "editing":
        then = "Close it in the spreadsheet program to update it."
    else:
        then = "Right-click \u2192 Convert makes it a database at the current version."
    return (f"FlexTool data version {source.data_version}; this FlexTool is at {FLEXTOOL_DB_VERSION}. A run upgrades "
            f"a converted copy each time; the file stays as it is.\n{then}")


def other_version_tip(source: InputSourceInfo) -> str:
    """The tooltip of a database that is not at this FlexTool's data version (status ``old`` or ``newer``)."""
    from flextool.update_flextool import FLEXTOOL_DB_VERSION
    from flextool.update_flextool.data_version import newer_version_message

    assert source.other_version is not None
    if source.status == "newer":
        return newer_version_message(source.other_version, subject=source.name) + " Its scenarios are not listed."
    found = (f"is at FlexTool data version {source.other_version}; this FlexTool needs version {FLEXTOOL_DB_VERSION}"
             if source.other_version != FLEXTOOL_DB_VERSION else "has an older SpineDB schema than this FlexTool needs")
    return f"{source.name} {found}. It was not upgraded, so its scenarios are not listed. Press Refresh to upgrade it."


def nodal_tip(source: InputSourceInfo) -> str:
    """The tooltip line of every nodal-db source that is not open elsewhere: why it does not run, or its data version, and
    what the user has to know of such files."""
    if source.reason:
        return f"{source.reason}\n{EXPERIMENTAL}"
    version = f", FlexTool data version {source.data_version}" if source.data_version is not None else ""
    return f"{source.kind.title}{version}. {EXPERIMENTAL}"


def editing_tip(source: InputSourceInfo) -> str:
    """The tooltip of a source open for editing (its row and its scenarios' rows)."""
    if source.status == "editing":
        why = source.reason or f"{source.name} is open in another program, or being written by it."
        return f"{why} Its scenarios are listed when that is done; their ticks are kept."
    if source.kind.editor == "database editor":
        return f"{source.name} is open in the database editor."
    return f"{source.name} is open in another program."


class SourceTreeMixin:
    """The main window's input-source list."""

    def _on_input_sources_toggled(self, _changed: list[str]) -> None:
        """CheckTreeController callback for input_sources_tree."""
        self._update_available_scenarios()
        self._save_checked_input_sources()

    def _on_input_source_dblclick(self, event: tk.Event) -> None:  # type: ignore[type-arg]
        """Double-click on an input source row opens it for editing; a red row with a message opens that message."""
        item = self.input_sources_tree.identify_row(event.y)
        if item and not _is_ghost_iid(item):
            # Select the item so _on_edit_source sees it as selected
            self.input_sources_tree.selection_set(item)
            if self._open_row_message(item):
                return
            self._on_edit_source()

    def _on_input_source_return(self, _event: tk.Event) -> str | None:  # type: ignore[type-arg]
        """Enter on a red row with a message opens that message (other rows: nothing, as before)."""
        item = self.input_sources_tree.focus()
        return "break" if item and self._open_row_message(item) else None

    def _source_for_iid(self, item: str):
        """The live source of the input-source row *item* (its iid is the source's key), else ``None``."""
        if self.input_source_mgr is None or _is_ghost_iid(item):
            return None
        return self.input_source_mgr.source_by_key(item)

    def _row_message_subject(self, item: str) -> str | None:
        """The database key of the red ("error") row *item*, else ``None``."""
        mgr = self.input_source_mgr
        if mgr is None or not self.input_sources_tree.tag_has("error", item):
            return None
        source = self._source_for_iid(item)
        if source is None:
            return None
        from flextool.gui.messages import database_key
        return database_key(mgr.resolve_path(source))

    def _open_row_message(self, item: str) -> bool:
        """Open the message list at the first message about the red row *item*; ``False`` when there is none."""
        messages = getattr(self, "_messages", None)
        subject = self._row_message_subject(item)
        return messages is not None and subject is not None and messages.open_about(subject)

    # ── Right-click context menus ──────────────────────────────────

    def _on_input_source_right_click(self, event: tk.Event) -> None:  # type: ignore[type-arg]
        """Show context menu for input sources tree."""
        tree = self.input_sources_tree
        item = tree.identify_row(event.y)
        if item:
            # Select the right-clicked row if not already selected
            if item not in tree.selection():
                tree.selection_set(item)

        if item and _is_ghost_iid(item):
            self._show_ghost_source_menu(item, event)
            return

        menu = self._styled_popup_menu(self)
        live = self._source_for_iid(item) if item else None
        only_read = live is not None and live.kind.only_read
        menu.add_command(label="Edit", command=self._on_edit_source, state="disabled" if only_read else "normal")
        menu.add_command(label="Convert", command=self._on_convert_source)
        if live is not None and updatable_workbook(live):
            menu.add_command(label="Update to current version\u2026",
                             command=lambda s=live: self._on_update_workbook(s))
        source = self._sqlite_menu_source(item)
        if source is not None:
            menu.add_separator()
            if source.kind.extended:
                menu.add_command(
                    label="Database extensions\u2026",
                    command=lambda s=source: self._on_database_extensions(s),
                )
            if source.kind.frozen:
                if source.status == "frozen_old":
                    menu.add_command(
                        label="Migrate frozen database\u2026",
                        command=lambda s=source: self._on_migrate_frozen_source(s),
                    )
                if source.frozen_label is None:
                    menu.add_command(
                        label="Freeze database\u2026",
                        command=lambda s=source: self._on_freeze_source(s),
                    )
                else:
                    menu.add_command(
                        label="Unfreeze database",
                        command=lambda s=source: self._on_unfreeze_source(s),
                    )
        if only_read:
            menu.add_separator()
            for action in ("Upgrade", "Database extensions\u2026", "Freeze database\u2026"):
                menu.add_command(label=action, state="disabled")
            menu.add_command(label=f"({NOT_FOR_NODAL})", state="disabled")
        menu.add_separator()
        menu.add_command(label="Delete", command=self._on_delete_source)
        menu.add_separator()
        menu.add_command(label="Refresh", command=self._on_refresh_sources)
        if live is not None:
            menu.add_separator()
            menu.add_command(label="Properties\u2026", command=lambda s=live: self._on_source_properties(s))
        popup_at_pointer(menu, event)

    def _on_update_workbook(self, source: InputSourceInfo) -> None:
        """Right-click "Update to current version…": after a confirm, rewrite the older workbook *source* at this
        FlexTool's data version (``_update_xlsx_version``, which keeps the workbook as it was beside it)."""
        from flextool.update_flextool import FLEXTOOL_DB_VERSION
        from flextool.update_flextool.migration_backup import kept_workbook_path

        assert self.input_source_mgr is not None and source.data_version is not None
        path = self.input_source_mgr.resolve_path(source)
        kept = kept_workbook_path(path, source.data_version)
        if message_box.ask(
            self, "Update the Excel file?",
            f"{source.name} is at FlexTool data version {source.data_version}; this FlexTool is at "
            f"{FLEXTOOL_DB_VERSION}. The update reads it, upgrades the data and writes the file again in the current "
            f"layout. The file as it is now is kept beside it as {kept.name}, which is not listed as an input source.",
            "Close the file in your spreadsheet program first.",
            buttons=(("Update", "update"), ("Cancel", None)), docs=_DOCS_OLD_WORKBOOK,
        ) != "update":
            return
        self._update_xlsx_version(source.name)

    def _on_source_properties(self, source: InputSourceInfo) -> None:
        """Right-click "Properties…": the file's location, size, dates, data version and extensions."""
        from flextool.gui.dialogs.source_properties_dialog import SourcePropertiesDialog

        assert self.input_source_mgr is not None
        dialog = SourcePropertiesDialog(self, source, self.input_source_mgr)
        try:
            dialog.wait_window()
        except tk.TclError:
            pass

    def _sqlite_menu_source(self, item: str):
        """The live sqlite source of a right-clicked row, for the extensions and Freeze / Unfreeze actions (else
        ``None``)."""
        source = self._source_for_iid(item) if item else None
        if source is None or not (source.kind.extended or source.kind.frozen):
            return None
        return source

    def _on_database_extensions(self, source) -> None:
        """Right-click "Database extensions…": list the database's extensions and add the ticked ones."""
        from flextool.gui.dialogs.extensions_dialog import DOCS, DatabaseExtensionsDialog

        assert self.input_source_mgr is not None
        path = self.input_source_mgr.resolve_path(source)

        def no_uncommitted_changes() -> bool:
            if not self.db_editor_mgr.has_uncommitted_changes(path):
                return True
            message_box.tell(
                dialog, "Commit or discard your changes first",
                f"{source.name} has changes in the database editor that are not committed. "
                "Commit or discard them, then add the extensions.",
                kind="warning", docs=DOCS,
            )
            return False

        def to_job_log(line: str) -> None:
            self._ensure_execution_mgr()
            if self.execution_mgr is not None:
                from flextool.gui.execution_manager import JobType

                self.execution_mgr.record_finished_job(
                    JobType.MIGRATION, f"Database extensions: {source.name}", f"extensions:{path}", [line],
                    success=True, source_path=path)

        dialog = DatabaseExtensionsDialog(self, path, source.name, before_add=no_uncommitted_changes,
                                          report=to_job_log)
        try:
            dialog.wait_window()
        except tk.TclError:
            pass

    def _on_freeze_source(self, source) -> None:
        """Right-click "Freeze database…": ask a label and write the frozen marker (``flextool-freeze``)."""
        from flextool.update_flextool.frozen import MAX_LABEL_LENGTH, FreezeError, freeze

        assert self.input_source_mgr is not None
        path = self.input_source_mgr.resolve_path(source)
        if self.db_editor_mgr.has_uncommitted_changes(path):
            message_box.tell(
                self, "Commit or discard your changes first",
                f"{source.name} has changes in the database editor that are not committed. "
                "Commit or discard them, then freeze it.",
                kind="warning", docs=_DOCS_MIGRATION,
            )
            return
        label = simpledialog.askstring(
            "Freeze database",
            f"A frozen database is never upgraded without asking.\n"
            f"Label for {source.name} (at most {MAX_LABEL_LENGTH} characters), "
            f"for example \"Reference case 1.0\":",
            parent=self,
        )
        if label is None:
            return
        try:
            info = freeze(path, label)
        except FreezeError as exc:
            message_box.tell(self, "The database was not frozen", str(exc), kind="error", docs=_DOCS_MIGRATION)
            return
        except Exception as exc:
            logger.warning("Freezing %s failed", path, exc_info=True)
            message_box.tell(
                self, "The database was not frozen", f"{source.name}: {exc}", "The full error is in the FlexTool log.",
                kind="error", docs=_DOCS_MIGRATION,
            )
            return
        message_box.tell(
            self, "Database frozen",
            f"{source.name} is frozen: {info.describe()}. FlexTool asks before it upgrades this file.",
            docs=_DOCS_MIGRATION,
        )
        self._refresh_input_sources()

    def _on_unfreeze_source(self, source) -> None:
        """Right-click "Unfreeze database": remove the frozen marker after a confirm."""
        from flextool.update_flextool.frozen import unfreeze

        assert self.input_source_mgr is not None
        path = self.input_source_mgr.resolve_path(source)
        if message_box.ask(
            self, "Unfreeze this database?",
            f"FlexTool removes the frozen marker of {source.name} ('{source.frozen_label}'). "
            "It then upgrades the file like any other input source.",
            buttons=(("Unfreeze", "unfreeze"), ("Cancel", None)), kind="danger", docs=_DOCS_MIGRATION,
        ) is None:
            return
        try:
            unfreeze(path)
        except Exception as exc:
            logger.warning("Unfreezing %s failed", path, exc_info=True)
            message_box.tell(
                self, "The database was not unfrozen", f"{source.name}: {exc}", "The full error is in the FlexTool log.",
                kind="error",
            )
            return
        self._refresh_input_sources()

    def _on_migrate_frozen_source(self, source) -> None:
        """Right-click "Migrate frozen database…": ask again about a frozen source declined this session."""
        assert self.input_source_mgr is not None
        path = self.input_source_mgr.resolve_path(source)
        copy = self.input_source_mgr.migrated_copy_of(path)
        if copy is not None:
            message_box.tell(
                self, "Run the upgraded copy",
                f"{source.name} already has an upgraded copy, {copy.name}. Run the copy. "
                "To upgrade the frozen file again, delete the copy first.",
                docs=_DOCS_MIGRATION,
            )
            return
        self.input_source_mgr.undecline_frozen(path)
        self._refresh_input_sources()

    def _show_ghost_source_menu(self, item: str, event: tk.Event) -> None:  # type: ignore[type-arg]
        """Context menu for a retired ghost row (deleted file, results remain).

        Offers re-linking the orphaned result folders to a live source
        (a cascade of current sources) or deleting the stale results
        outright. Either action lets the next refresh drop the ghost.
        """
        try:
            number = int(item[len(_GHOST_IID_PREFIX):])
        except ValueError:
            return

        menu = self._styled_popup_menu(self)
        live = [
            s for s in (self.input_source_mgr._sources if self.input_source_mgr else [])
        ]
        if live:
            relink = self._styled_popup_menu(menu)
            for src in live:
                relink.add_command(
                    label=f"{src.name}  (source {src.number})",
                    command=lambda n=src.number: self._relink_ghost_results(number, n),
                )
            menu.add_cascade(label="Re-link these results to…", menu=relink)
        else:
            menu.add_command(
                label="Re-link these results to… (no live source)",
                state="disabled",
            )
        menu.add_separator()
        menu.add_command(
            label="Delete these stale results",
            command=lambda: self._delete_ghost_results(number),
        )
        menu.add_separator()
        menu.add_command(label="Refresh", command=self._on_refresh_sources)
        popup_at_pointer(menu, event)

    def _delete_ghost_results(self, number: int) -> None:
        """Delete the orphaned result folders behind a retired ghost row."""
        if not self.input_source_mgr:
            return
        folders = self.input_source_mgr.result_folders_for_number(number)
        if not folders:
            self._refresh_input_sources()
            return
        names = [f.name for f, _ in folders]
        answer = message_box.ask(
            self, "Delete the old results?",
            f"{_folders(len(folders))} of input source {number}, which no longer exists:",
            message_box.all_names(names),
            "Deleting cannot be undone.",
            buttons=(("Delete", "delete"), ("Cancel", None)), kind="danger",
        )
        if answer is None:
            return
        self.input_source_mgr.delete_results(number)
        self._refresh_input_sources()
        self._refresh_executed_scenarios()

    def _relink_ghost_results(self, old_number: int, new_number: int) -> None:
        """Re-attribute a retired source's result folders to a live source."""
        if not self.input_source_mgr:
            return
        folders = self.input_source_mgr.result_folders_for_number(old_number)
        if not folders:
            self._refresh_input_sources()
            return
        answer = message_box.ask(
            self, f"Move these results to input source {new_number}?",
            f"{_folders(len(folders))} of the removed input source {old_number}:",
            message_box.name_list(f.name for f, _ in folders),
            f"Moving renames them so that they belong to input source {new_number}.",
            buttons=(("Move", "move"), ("Cancel", None)), kind="danger",
        )
        if answer is None:
            return
        _moved, conflicts = self.input_source_mgr.relink_results(
            old_number, new_number
        )
        self._refresh_input_sources()
        self._refresh_executed_scenarios()
        if conflicts:
            message_box.tell(
                self, "Some results were not moved",
                f"These folders already exist under input source {new_number}, or could not be moved, "
                "and were left as they are:",
                message_box.name_list(conflicts),
                kind="warning",
            )

    def _on_input_source_motion(self, event: tk.Event) -> None:  # type: ignore[type-arg]
        """Show a tooltip when hovering over an error/empty row."""
        tree = self.input_sources_tree
        item = tree.identify_row(event.y)
        if not item:
            self._hide_input_status_tip()
            return
        values = tree.item(item, "values")
        if not values:
            self._hide_input_status_tip()
            return

        status_char = values[3]
        live = self._source_for_iid(item)
        tip_lines: list[str] = []
        if _is_ghost_iid(item):
            ghost = next(
                (s for s in (self.input_source_mgr._last_ghosts
                             if self.input_source_mgr else [])
                 if f"{_GHOST_IID_PREFIX}{s.number}" == item),
                None,
            )
            count = ghost.result_count if ghost else 0
            named = ghost.name if ghost and not ghost.name.startswith("(source ") else None
            origin = f"input file '{named}'" if named else "a deleted input file"
            tip_lines.append(
                f"Retired source {values[2]}: {origin} is gone, but "
                f"{count} executed scenario result(s) still use it.\n"
                "Kept so the results stay attributable; it disappears "
                "automatically once those results are removed.\n"
                "Right-click to re-link the results to a live source or "
                "delete them."
            )
        elif status_char == STATUS_EMPTY:
            tip_lines.append("No scenarios found in this file.")
        elif live is not None and live.kind.only_read and status_char != STATUS_EDITING:
            pass  # (nodal_tip says it)
        elif live is not None and live.status in ("old", "newer") and status_char != STATUS_EDITING:
            tip_lines.append(other_version_tip(live))
        elif status_char == STATUS_ERR:
            messages = getattr(self, "_messages", None)
            subject = self._row_message_subject(item)
            if messages is not None and subject is not None and messages.message_about(subject) is not None:
                tip_lines.append(ERROR_ROW_TIP)
            else:
                tip_lines.append("Could not read scenarios (invalid or missing file).")
        elif status_char == STATUS_EDITING and live is not None:
            tip_lines.append(editing_tip(live))
        if live is not None and live.frozen_note:
            tip_lines.append(live.frozen_note)
        if live is not None and live.kind.only_read and status_char != STATUS_EDITING:
            tip_lines.append(nodal_tip(live))
        elif live is not None and live.version_mark:
            tip_lines.append(old_workbook_tip(live))
        if live is not None and live.external_rel_path:
            tip_lines.append(
                f"External reference: {live.external_rel_path}\n"
                "Delete removes the reference only; the file stays in place."
            )
        if not tip_lines:
            self._hide_input_status_tip()
            return
        self._show_row_tip("_input_status_tip", event, "\n\n".join(tip_lines))

    def _hide_input_status_tip(self) -> None:
        """Destroy the input source status tooltip if visible."""
        self._hide_row_tip("_input_status_tip")

    # ── Input source button state management ────────────────────────

    def _get_selected_sources(self) -> list[tuple[InputSourceInfo, str]]:
        """``(source, status glyph)`` of each highlighted (selected) live input-source row."""
        selected: list[tuple[InputSourceInfo, str]] = []
        for item in self.input_sources_tree.selection():
            source = self._source_for_iid(item)  # ghost rows are informational, not actionable
            values = self.input_sources_tree.item(item, "values")
            if source is not None and values:
                selected.append((source, values[3]))
        return selected

    def _update_input_button_states(self) -> None:
        """Enable or disable Edit, Convert, Delete based on Treeview selection (not checkboxes)."""
        selected = self._get_selected_sources()

        only_read = len(selected) == 1 and selected[0][0].kind.only_read
        self._edit_tip.text = f"{NOT_FOR_NODAL}." if only_read else ""

        # ── Edit: exactly one selected, not in editing state, of a kind that FlexTool has an editor for ──
        if len(selected) == 1:
            _source, status = selected[0]
            if status == STATUS_EDITING or only_read:
                self.edit_source_btn.configure(state="disabled")
            else:
                self.edit_source_btn.configure(state="normal")
        else:
            self.edit_source_btn.configure(state="disabled")

        # ── Convert: exactly one selected, of a kind that converts, status OK, not external ──
        if len(selected) == 1:
            source, status = selected[0]
            if source.kind.converts_to is not None and status == STATUS_OK and not source.external_rel_path:
                self.convert_source_btn.configure(state="normal")
            else:
                self.convert_source_btn.configure(state="disabled")
        else:
            self.convert_source_btn.configure(state="disabled")

        # ── Delete: at least one selected ──
        if selected:
            self.delete_source_btn.configure(state="normal")
        else:
            self.delete_source_btn.configure(state="disabled")

    def _flash_input_source_open(self, iid: str) -> None:
        """Briefly flash the source row *iid* (the source's key) red to signal "already open elsewhere"."""
        if not self.input_sources_tree.exists(iid):
            return
        original = tuple(self.input_sources_tree.item(iid, "tags") or ())
        self.input_sources_tree.item(iid, tags=("flash_open",) + original)
        try:
            self.bell()
        except tk.TclError:
            pass

        def _revert() -> None:
            if self.input_sources_tree.exists(iid):
                self.input_sources_tree.item(iid, tags=original)

        self.after(700, _revert)
