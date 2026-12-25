"""Modal dialog for the in-app "Update FlexTool" action."""
from __future__ import annotations

import logging
import threading
import tkinter as tk
from collections.abc import Callable
from tkinter import ttk

from flextool.gui.dialogs._modal_base import ModalGrab, retire_on_destroy
from flextool.gui.ui_metrics import fit_to_screen, scaled_px

logger = logging.getLogger(__name__)


class UpdateDialog(tk.Toplevel):
    """Ask the user to confirm a FlexTool self-update.

    Exposes these attributes after it closes:

      - ``proceed`` -- ``True`` if the user clicked Update.
      - ``include_toolbox`` -- ``True`` if Spine Toolbox should be installed
        alongside FlexTool (the ``[toolbox]`` extra).
      - ``check_on_startup`` -- the (possibly changed) "check for updates on
        startup" preference; persisted whether or not the user updated.
      - ``update_available`` -- the latest known availability (possibly
        refreshed by the in-dialog Check button); ``None`` if never determined.

    ``can_update`` is the state of the **Update** button: on when a newer
    version is known, or when nothing was checked yet (the startup check is
    off); off when FlexTool is up to date and after a check that could not
    tell (offline, no answer), the status line saying why.  The **Check**
    button re-queries on demand and sets the state again.

    Show it by constructing it and calling ``parent.wait_window(self)``.
    """

    def __init__(
        self,
        parent: tk.Misc,
        *,
        install_description: str,
        is_git: bool,
        toolbox_installed: bool,
        check_on_startup: bool,
        update_available: bool | None,
        check_fn: Callable[[], bool | None],
        post_to_main: Callable[..., None],
    ) -> None:
        super().__init__(parent)
        retire_on_destroy(self)  # its Tk variables, on the Tk thread
        self.title("Update FlexTool")
        self.transient(parent)
        self.resizable(False, False)

        self.proceed: bool = False
        # For an Update: keep Spine Toolbox current if it is already installed.
        self.include_toolbox: bool = toolbox_installed
        # Set True by the dedicated "Install Spine Toolbox" button.
        self.install_toolbox: bool = False
        self._toolbox_installed: bool = toolbox_installed
        self.check_on_startup: bool = check_on_startup
        self.update_available: bool | None = update_available
        self.can_update: bool = False   # set by _render_availability below
        self._initial_check_on_startup: bool = check_on_startup
        self._check_fn = check_fn
        self._post_to_main = post_to_main

        self._check_startup_var = tk.BooleanVar(value=check_on_startup)
        self._status_var = tk.StringVar()

        body = ttk.Frame(self, padding=16)
        body.pack(fill="both", expand=True)

        ttk.Label(
            body,
            text="Update FlexTool to the latest version.",
            font="TkHeadingFont",
        ).pack(anchor="w")

        method = (
            "git pull + editable reinstall" if is_git else "pip upgrade from PyPI"
        )
        ttk.Label(
            body,
            text=f"Current install: {install_description}\nUpdate method: {method}.",
            wraplength=scaled_px(self, 440),
            justify="left",
        ).pack(anchor="w", pady=(8, 8))

        ttk.Label(
            body, textvariable=self._status_var, wraplength=scaled_px(self, 440), justify="left",
        ).pack(anchor="w", pady=(0, 8))

        if not toolbox_installed:
            ttk.Label(
                body,
                text=(
                    "Spine Toolbox is not installed. It is a large optional "
                    "dependency required to open .sqlite input sources in the "
                    "Spine DB Editor."
                ),
                wraplength=scaled_px(self, 440),
                justify="left",
                foreground="#888888",
            ).pack(anchor="w", pady=(0, 4))
            ttk.Button(
                body,
                text="Install Spine Toolbox",
                command=self._on_install_toolbox,
            ).pack(anchor="w", pady=(0, 8))
        else:
            ttk.Label(
                body,
                text="Spine Toolbox is installed.",
                wraplength=scaled_px(self, 440),
                justify="left",
                foreground="#888888",
            ).pack(anchor="w", pady=(0, 8))

        ttk.Label(
            body,
            text=(
                "FlexTool must be restarted after an update. Progress is shown "
                "in the Execution window."
            ),
            wraplength=scaled_px(self, 440),
            justify="left",
        ).pack(anchor="w", pady=(0, 8))

        ttk.Separator(body, orient="horizontal").pack(fill="x", pady=(0, 8))
        ttk.Checkbutton(
            body,
            text="Check for updates on startup",
            variable=self._check_startup_var,
        ).pack(anchor="w", pady=(0, 8))

        btns = ttk.Frame(body)
        btns.pack(fill="x", pady=(4, 0))
        # Check on the left; right-aligned left→right: Update | OK | Cancel.
        # Update = save settings and upgrade; OK = save settings only; Cancel =
        # close without changing anything.
        self._check_btn = ttk.Button(btns, text="Check", command=self._on_check)
        self._check_btn.pack(side="left")
        ttk.Button(btns, text="Cancel", command=self._on_cancel).pack(side="right")
        ttk.Button(btns, text="OK", command=self._on_ok).pack(
            side="right", padx=(0, 8)
        )
        self._update_btn = ttk.Button(btns, text="Update", command=self._on_update)
        self._update_btn.pack(side="right", padx=(0, 8))

        self._render_availability()

        self.protocol("WM_DELETE_WINDOW", self._on_cancel)
        self.bind("<Escape>", lambda _e: self._on_cancel())

        self._grab = ModalGrab(self)    # the grab once the dialog is viewable
        self._grab.start()
        fit_to_screen(self, near=parent)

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
        try:
            self._update_btn.configure(state="normal" if can_update else "disabled")
        except tk.TclError:
            pass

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
            self._post_to_main(self._apply_check_result, available)

        threading.Thread(target=_worker, daemon=True).start()

    def _apply_check_result(self, available: bool | None) -> None:
        """Apply a Check result on the main thread; ``None``: the check could not tell (offline, no answer), so
        the dialog says so and Update is off until a check finds a newer version."""
        if not self.winfo_exists():
            return
        if available is None:
            self._set_state(False, "Status: could not check for updates (offline, or no answer from the server).  "
                                   "Update is off until a check finds a newer version.")
        else:
            self.update_available = available
            self._render_availability()
        try:
            self._check_btn.configure(state="normal")
        except tk.TclError:
            pass

    # ── Button handlers ─────────────────────────────────────────────

    def _on_install_toolbox(self) -> None:
        """Install only the Spine Toolbox extra, regardless of FlexTool version."""
        self.proceed = True
        self.install_toolbox = True
        self.include_toolbox = True
        self.check_on_startup = bool(self._check_startup_var.get())
        self._close()

    def _on_update(self) -> None:
        self.proceed = True
        # include_toolbox already reflects whether Toolbox is installed (kept
        # current during the update); install_toolbox stays False.
        self.check_on_startup = bool(self._check_startup_var.get())
        self._close()

    def _on_ok(self) -> None:
        """Save the settings (e.g. the startup-check toggle) without updating."""
        self.proceed = False
        self.check_on_startup = bool(self._check_startup_var.get())
        self._close()

    def _on_cancel(self) -> None:
        """Close without applying any change (discard the toggle edits)."""
        self.proceed = False
        self.check_on_startup = self._initial_check_on_startup
        self._close()

    def _close(self) -> None:
        self._grab.release()
        self.destroy()
