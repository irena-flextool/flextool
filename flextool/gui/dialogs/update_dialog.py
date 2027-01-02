"""Modal dialog for the in-app "Update FlexTool" action: FlexTool's own update, and its add-ons as check boxes.

The add-ons, what a removal takes along and the command that changes them come from
:mod:`flextool.update_flextool.addons`; the dialog shows them, asks once, and hands the choice to the window.
"""
from __future__ import annotations

import logging
import threading
import tkinter as tk
from collections.abc import Callable
from dataclasses import dataclass, replace
from tkinter import ttk

from flextool.common_utils.sizes import format_size
from flextool.gui.dialogs import message_box
from flextool.gui.dialogs._modal_base import ModalGrab, retire_on_destroy
from flextool.gui.ui_metrics import fit_to_screen, scaled_px
from flextool.update_flextool import addons
from flextool.update_flextool.addons import AddonState, Changes
from flextool.update_flextool.environment_packages import PlanError, leftovers

logger = logging.getLogger(__name__)

#: How often the dialog looks whether something that must be closed is still open.
_BLOCKERS_MS = 2000
_NOTE_FG = "#888888"
_BLOCKED_FG = "#d03030"


def row_text(state: AddonState, wanted: bool, update: bool, available: str | None) -> str:
    """What the row of an add-on says: what is installed, what **Apply** does to it (*wanted*: its box is set;
    *update*: so is its update box), and the *available* version when the check for updates has told it."""
    if state.version is None:
        if state.fixed:
            return state.fixed
        if wanted:
            return f"will be installed ({available})" if available else "will be installed"
        if state.rest:
            return f"not installed; {state.rest} packages of an unfinished change are left"
        return f"not installed ({available} available)" if available else "not installed"
    text = f"{state.version} installed"
    if state.source:
        text += f" from {state.source}"
    if not wanted:
        return f"{text}, will be removed"
    return f"{text}, will be updated to {available}" if update else text


@dataclass
class _Row:
    """The widgets of one add-on."""

    state: AddonState
    wanted: tk.BooleanVar
    update: tk.BooleanVar
    box: ttk.Checkbutton
    text: ttk.Label
    update_box: ttk.Checkbutton


class UpdateDialog(tk.Toplevel):
    """FlexTool's update and its add-ons.

    Exposes these attributes after it closes:

      - ``action`` -- ``"update"`` (the user clicked Update), ``"addons"`` (Apply, and agreed) or ``None``.
      - ``changes`` -- for ``"addons"``: the :class:`~flextool.update_flextool.addons.Changes` to carry out.
      - ``check_on_startup`` -- the (possibly changed) "check for updates on
        startup" preference; persisted however the dialog is closed.
      - ``update_available`` -- the latest known availability (possibly
        refreshed by the in-dialog Check button); ``None`` if never determined.
      - ``newest`` -- the newest allowed version of each add-on, when a check has told them.

    ``can_update`` tells whether there may be an update: on when a newer
    version is known, or when nothing was checked yet (the startup check is
    off); off when FlexTool is up to date and after a check that could not
    tell (offline, no answer), the status line saying why.  The **Check**
    button re-queries on demand, the add-ons' versions too, and sets the state again.

    **Update** and **Apply** both run pip, so both are off while *blockers_fn* (called on a thread every two seconds)
    names something that must end or be closed first: ``(jobs of this window, open programs)``.  The dialog lists it and
    closes nothing itself.  The open programs are found by what the system tells, which can be wrong, so a box goes on in
    spite of them.

    Show it by constructing it and calling ``parent.wait_window(self)``.
    """

    def __init__(
        self,
        parent: tk.Misc,
        *,
        version: str,
        install_description: str,
        is_git: bool,
        check_on_startup: bool,
        update_available: bool | None,
        check_fn: Callable[[], bool | None],
        post_to_main: Callable[..., None],
        blockers_fn: Callable[[], tuple[list[str], list[str]]],
        newest: dict[str, str] | None = None,
        newest_fn: Callable[[], dict[str, str]] = addons.newest,
        states_fn: Callable[[], list[AddonState]] = addons.states,
    ) -> None:
        super().__init__(parent)
        retire_on_destroy(self)  # its Tk variables, on the Tk thread
        self.title("Update FlexTool")
        self.transient(parent)
        self.resizable(False, False)

        self.action: str | None = None
        self.changes = Changes()
        self.check_on_startup: bool = check_on_startup
        self.update_available: bool | None = update_available
        self.newest: dict[str, str] = dict(newest or {})
        self.can_update: bool = False   # set by _render_availability below
        self._jobs: list[str] = []
        self._open: list[str] = []
        self._check_fn = check_fn
        self._newest_fn = newest_fn
        self._blockers_fn = blockers_fn
        self._post_to_main = post_to_main
        self._poll_id: str | None = None

        self._check_startup_var = tk.BooleanVar(value=check_on_startup)
        self._status_var = tk.StringVar()
        wrap = scaled_px(self, 560)

        body = ttk.Frame(self, padding=16)
        body.pack(fill="both", expand=True)

        head = ttk.Frame(body)
        head.pack(fill="x")
        ttk.Label(head, text=f"FlexTool {version}", font="TkHeadingFont").pack(side="left")
        self._update_btn = ttk.Button(head, text="Update", command=self._on_update)
        self._update_btn.pack(side="right")
        self._check_btn = ttk.Button(head, text="Check", command=self._on_check)
        self._check_btn.pack(side="right", padx=(0, 8))
        ttk.Label(body, textvariable=self._status_var, wraplength=wrap, justify="left").pack(anchor="w", pady=(4, 0))
        method = "git pull + editable reinstall" if is_git else "pip upgrade from PyPI"
        ttk.Label(
            body,
            text=f"Current install: {install_description}\nUpdate method: {method}, the installed add-ons included. "
                 "FlexTool must be restarted after an update.",
            wraplength=wrap, justify="left", foreground=_NOTE_FG,
        ).pack(anchor="w", pady=(4, 8))
        ttk.Checkbutton(body, text="Check for updates on startup", variable=self._check_startup_var).pack(anchor="w")

        ttk.Separator(body, orient="horizontal").pack(fill="x", pady=8)
        ttk.Label(body, text="Add-ons", font="TkHeadingFont").pack(anchor="w")
        table = ttk.Frame(body)
        table.pack(fill="x", pady=(4, 8))
        table.columnconfigure(1, weight=1)
        self.rows: dict[str, _Row] = {
            state.addon.key: self._add_row(table, 2 * index, state, wrap) for index, state in enumerate(states_fn())}

        self._blocked_label = ttk.Label(body, wraplength=wrap, justify="left", foreground=_BLOCKED_FG)
        self._blocked_label.pack(anchor="w", fill="x")
        self._go_on = tk.BooleanVar(self, value=False)
        self._go_on_row = ttk.Frame(body)       # empty and without height while nothing is open
        self._go_on_row.pack(anchor="w", fill="x")
        self._go_on_box = ttk.Checkbutton(
            self._go_on_row, variable=self._go_on, command=self._render_buttons,
            text="Go on all the same: an open program can stop working, and on Windows the change can fail in the middle")
        ttk.Label(body, text="Progress is shown in the Execution window.", foreground=_NOTE_FG).pack(anchor="w", pady=(4, 0))

        btns = ttk.Frame(body)
        btns.pack(fill="x", pady=(8, 0))
        ttk.Button(btns, text="Close", command=self._close).pack(side="right")
        self._apply_btn = ttk.Button(btns, text="Apply", command=self._on_apply)
        self._apply_btn.pack(side="right", padx=(0, 8))

        self._render_availability()
        self._render_addons()

        self.protocol("WM_DELETE_WINDOW", self._close)
        self.bind("<Escape>", lambda _e: self._close())

        self._grab = ModalGrab(self)    # the grab once the dialog is viewable
        self._grab.start()
        fit_to_screen(self, near=parent)
        self._poll_id = self.after(10, self._look_for_blockers)

    def _add_row(self, table: ttk.Frame, line: int, state: AddonState, wrap: int) -> _Row:
        wanted = tk.BooleanVar(self, value=state.version is not None or state.bundled)
        update = tk.BooleanVar(self, value=False)
        box = ttk.Checkbutton(table, text=state.addon.title, variable=wanted, command=self._render_addons)
        box.grid(row=line, column=0, sticky="w")
        text = ttk.Label(table, justify="left", wraplength=wrap // 2)
        text.grid(row=line, column=1, sticky="w", padx=(12, 0))
        update_box = ttk.Checkbutton(table, variable=update, command=self._render_addons)
        update_box.grid(row=line, column=2, sticky="e", padx=(12, 0))
        update_box.grid_remove()
        ttk.Label(table, text=state.addon.use, wraplength=wrap, justify="left", foreground=_NOTE_FG).grid(
            row=line + 1, column=0, columnspan=3, sticky="w", padx=(24, 0), pady=(0, 6))
        if state.fixed:
            box.configure(state="disabled")
            text.configure(foreground=_NOTE_FG)
        return _Row(state, wanted, update, box, text, update_box)

    # ── Availability state ──────────────────────────────────────────

    def _render_availability(self) -> None:
        """Reflect ``update_available`` in the status line and the Update button (``can_update``)."""
        if self.update_available is True:
            self._set_state(True, "Status: a newer version is available.")
        elif self.update_available is False:
            self._set_state(False, "Status: you are up to date.")
        else:
            self._set_state(True, "Status: not checked \u2014 click Check to look for updates.")

    def _set_state(self, can_update: bool, status: str) -> None:
        """Set ``can_update`` (the Update button follows it) and the status line."""
        self.can_update = can_update
        self._status_var.set(status)
        self._render_buttons()

    def _render_buttons(self) -> None:
        """Update and Apply: on when there is something to do and nothing must be closed first."""
        named = [*self._jobs, *self._open]
        self._blocked_label.configure(
            text="Close these first, then FlexTool can be updated and add-ons changed: " + "; ".join(named) + "."
            if named else "")
        if self._open and not self._go_on_box.winfo_manager():
            self._go_on_box.pack(anchor="w")
        elif not self._open and self._go_on_box.winfo_manager():
            self._go_on.set(False)
            self._go_on_box.pack_forget()
            self._go_on_row.configure(height=1)
        free = not self._jobs and (not self._open or self._go_on.get())
        self._update_btn.configure(state="normal" if free and self.can_update else "disabled")
        self._apply_btn.configure(state="normal" if free and self.chosen() else "disabled")

    def _on_check(self) -> None:
        """Query for an update off the UI thread; update state when it returns."""
        self._check_btn.configure(state="disabled")
        self._status_var.set("Status: checking…")

        def _worker() -> None:
            try:
                available = self._check_fn()
            except Exception:  # noqa: BLE001 - a failed check is said in the dialog, never "up to date"
                logger.warning("The update check failed", exc_info=True)
                available = None
            try:
                newest = self._newest_fn()
            except Exception:  # noqa: BLE001 - the add-ons' rows then show no available version
                logger.warning("The check for the add-ons' versions failed", exc_info=True)
                newest = {}
            self._post_to_main(self._apply_check_result, available, newest)

        threading.Thread(target=_worker, daemon=True).start()

    def _apply_check_result(self, available: bool | None, newest: dict[str, str]) -> None:
        """Apply a Check result on the main thread; *available* ``None``: the check could not tell (offline, no
        answer), so the dialog says so and Update is off until a check finds a newer version.  An add-on that PyPI
        did not tell of keeps the version of an earlier check."""
        if not self.winfo_exists():
            return
        self.newest.update(newest)
        if available is None:
            self._set_state(False, "Status: could not check for updates (offline, or no answer from the server).  "
                                   "Update is off until a check finds a newer version.")
        else:
            self.update_available = available
            self._render_availability()
        self._render_addons()
        self._check_btn.configure(state="normal")

    # ── Add-ons ─────────────────────────────────────────────────────

    def _render_addons(self) -> None:
        """The rows' texts and update boxes, and the buttons, from the boxes as they are set."""
        for key, row in self.rows.items():
            available = self.newest.get(key)
            if addons.newer(row.state, available) and row.wanted.get():
                row.update_box.configure(text=f"update to {available}")
                row.update_box.grid()
            elif row.state.rest and not row.state.fixed and not row.wanted.get():
                row.update_box.configure(text="remove them")
                row.update_box.grid()
            else:
                row.update.set(False)
                row.update_box.grid_remove()
            row.text.configure(text=row_text(row.state, row.wanted.get(), row.update.get(), available))
        self._render_buttons()

    def chosen(self) -> Changes:
        """What the boxes ask for, against what is installed."""
        open_rows = [(key, row) for key, row in self.rows.items() if not row.state.fixed]
        return Changes(
            add=tuple(key for key, row in open_rows
                      if row.wanted.get() and (row.state.version is None or row.update.get())),
            remove=tuple(key for key, row in open_rows
                         if not row.wanted.get() and (row.state.version or row.update.get())))

    def _look_for_blockers(self) -> None:
        """Ask *blockers_fn* on a thread what must be closed; the answer asks for the next look."""
        self._poll_id = None

        def _worker() -> None:
            try:
                blockers = self._blockers_fn()
            except Exception:  # noqa: BLE001 - Apply looks again, and so does the job before pip runs
                logger.warning("The open programs could not be listed", exc_info=True)
                blockers = [], []
            self._post_to_main(self._apply_blockers, blockers)

        threading.Thread(target=_worker, daemon=True).start()

    def _apply_blockers(self, blockers: tuple[list[str], list[str]]) -> None:
        if not self.winfo_exists():
            return
        self._set_blockers(blockers)
        if self._poll_id is None:
            self._poll_id = self.after(_BLOCKERS_MS, self._look_for_blockers)

    def _free_now(self) -> bool:
        """Look once more for what must be closed, before something is started."""
        self._set_blockers(self._blockers_fn())
        return not self._jobs and (not self._open or self._go_on.get())

    def _set_blockers(self, blockers: tuple[list[str], list[str]]) -> None:
        jobs, programs = blockers
        if (jobs, programs) == (self._jobs, self._open):
            return
        if set(programs) - set(self._open):
            self._go_on.set(False)          # it was said about the programs that were named then
        self._jobs, self._open = jobs, programs
        self._render_buttons()

    def _agreed(self, changes: Changes) -> Changes | None:
        """Ask once, with the list of what is installed and removed; the changes as agreed, or ``None``."""
        try:
            plans = {key: addons.plan_removal(addons.addon(key)) for key in changes.remove}
        except PlanError as exc:
            message_box.tell(
                self, "The add-on cannot be removed",
                f"FlexTool cannot tell which packages go with it, because {exc}.", "Nothing was removed.", kind="error")
            return None
        for key, plan in plans.items():
            if plan.blocked_by:
                message_box.tell(
                    self, "The add-on cannot be removed", addons.blocked_text(addons.addon(key), plan), kind="error")
                return None
        text: list[str] = []
        folders = leftovers() if plans else []
        if folders:
            changes = replace(changes, clean_up=True)
            text.append(addons.leftovers_text(folders) + " They are deleted first, and what FlexTool then misses is installed "
                        "again.")
        for key in changes.add:
            row = self.rows[key]
            version = f" {self.newest[key]}" if key in self.newest else ""
            text.append(f"Update: {row.state.addon.title} from {row.state.version} to{version}." if row.state.version else
                        f"Install: {row.state.addon.title}{version}, with the packages that it needs. This downloads several "
                        "hundred MB from PyPI.")
        along = []
        for key, plan in plans.items():
            title = addons.addon(key).title
            text.append(f"Remove: {title} {plan.package.version} ({format_size(plan.package.size)}). "
                        f"{addons.addon(key).without}" if plan.package else
                        f"Remove what an unfinished change of {title} left.")
            if plan.dependents:
                text.append(f"These need {title} and go with it: "
                            + ", ".join(map(addons.package_text, plan.dependents)))
            along += plan.only_needed_by_it
            text += filter(None, (addons.unsure_text(plan), addons.stay_text(plan)))
        buttons = (("Apply", "apply"), ("Cancel", None))
        title = "Change the add-ons?"
        if not along:
            return changes if message_box.ask(self, title, *text, buttons=buttons) else None
        titles = " and ".join(addons.addon(key).title for key in plans)
        size = format_size(sum(p.size for p in along))
        text += [addons.NOT_KNOWN, f"These packages were needed only by {titles}. If you use one of them for something of your "
                 "own, clear the box below, and they all stay:",
                 message_box.all_names(addons.package_text(p) for p in sorted(along, key=lambda p: -p.size))]
        count = "the package" if len(along) == 1 else f"the {len(along)} packages"
        answer, remove_them = message_box.ask_with_option(
            self, title, *text, buttons=buttons, option_set=True,
            option=f"Remove also {count} that only {titles} needed ({size})")
        return replace(changes, keep_packages=not remove_them) if answer else None

    # ── Button handlers ─────────────────────────────────────────────

    def _on_apply(self) -> None:
        if not self._free_now():
            return
        changes = self._agreed(self.chosen())
        if changes is not None:
            self.action, self.changes = "addons", replace(changes, even_if_open=self._go_on.get())
            self._close()

    def _on_update(self) -> None:
        if self._free_now():
            self.action = "update"
            self._close()

    def _close(self) -> None:
        self.check_on_startup = bool(self._check_startup_var.get())
        self._grab.release()
        self.destroy()

    def destroy(self) -> None:
        if self._poll_id is not None:
            self.after_cancel(self._poll_id)
            self._poll_id = None
        super().destroy()
