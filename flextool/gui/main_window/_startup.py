"""Start-up: the project on launch, the update and solver-stack checks, the update job.

A mixin of :class:`flextool.gui.main_window.MainWindow`.
"""
from __future__ import annotations

import os
import sys
import threading
from typing import TYPE_CHECKING

from flextool._child_python import command_line
from flextool.gui.project_utils import get_projects_dir
from flextool.gui.settings_io import load_global_settings, save_global_settings
from flextool.gui.dialogs import message_box
from flextool.gui.main_window._helpers import _DOCS_ADDONS, _DOCS_TROUBLESHOOTING, _DOCS_UPDATING, logger

if TYPE_CHECKING:
    from flextool.update_flextool.addons import Changes

#: How long the status line keeps "… (first start): done." before it goes.
FIRST_START_DONE_MS = 10_000


class StartupMixin:
    """The main window's start-up and update checks."""

    # ── Startup ──────────────────────────────────────────────────────

    def _startup(self) -> None:
        """Initialise project state on application start."""
        projects_dir = get_projects_dir()
        projects_dir.mkdir(parents=True, exist_ok=True)

        # The per-installation runtime files are made once the window is shown (``_start_runtime_files``).
        self.after_idle(self._start_runtime_files)

        self.global_settings = load_global_settings(projects_dir)
        self._refresh_project_combo()

        recent = self.global_settings.recent_project
        if recent and (projects_dir / recent).is_dir():
            self._switch_project(recent)
        else:
            # No valid recent project -- highlight Project menu and show dialog
            self.project_menu_btn.configure(style="Accent.TButton")
            self.after(100, self._show_project_dialog_if_needed)

        # Check for a newer FlexTool version in the background; if one is
        # available, highlight the Update button (blue, like other call-outs).
        self.after(1500, self._check_update_async)

        # Once per environment, verify that the installed polars build runs
        # on this CPU; on a CPU without AVX2 (read from the CPU flags, before
        # polars crashes) or after a native crash, offer a one-click install
        # of the compatible polars runtime (the whole reason a "wrong wheel
        # for this machine" install otherwise dies with an opaque 0xC0000005
        # mid-solve).
        self.after(2200, self._check_polars_async)

        # Delete expired AI assistant conversations and the runtime context
        # files of FlexTool windows that are gone (daemon thread).
        self.after(3000, self._assistant.startup_purge)

    def _start_runtime_files(self) -> None:
        """Materialize the per-installation runtime files (``ensure_runtime_files``: solver_config/*.opt, the root
        and settings databases, the example databases and workbooks, project_folder.txt, results.sqlite) on a
        worker thread, after the window is shown: a first start builds about twenty databases (10 s or more),
        which used to run before any window appeared.  The solver option files come first (milliseconds), so a
        run started from the window finds them.  When it takes longer than half a second, a line at the bottom of
        the window says what is being made; ``_runtime_files_done`` is set when it ends.  A seeding failure is
        logged and never stops the window."""
        done = self._runtime_files_done
        state = {"text": ""}

        def progress(text: str) -> None:
            state["text"] = text
            self.post_to_main(self._show_runtime_files_progress, state)

        def worker() -> None:
            try:
                from flextool.update_flextool import ensure_runtime_files
                ensure_runtime_files(progress=progress)
            except Exception:
                logger.warning("ensure_runtime_files failed at startup", exc_info=True)
            finally:
                done.set()
                self.post_to_main(self._show_runtime_files_progress, state)

        threading.Thread(target=worker, name="flextool-runtime-files", daemon=True).start()
        self.after(500, self._show_runtime_files_progress, state, True)

    def _show_runtime_files_progress(self, state: dict, reveal: bool = False) -> None:
        """Show (*reveal*: from half a second on) or update the start-up line of ``_start_runtime_files`` in the
        status line; when the files are made, a line that was shown says "done" for a while
        (:data:`FIRST_START_DONE_MS`)."""
        if not self.winfo_exists():
            return
        prefix = "Setting up FlexTool's files in this folder (first start):"
        if self._runtime_files_done.is_set():
            if self._status_line.winfo_manager() and self._status_line.cget("text").startswith(prefix):
                self._show_status(f"{prefix} done.", hold_ms=FIRST_START_DONE_MS)
            return
        if reveal or self._status_line.winfo_manager():
            self._show_status(f"{prefix} {state['text']}…")

    def _show_status(self, text: str, *, hold_ms: int | None = None) -> None:
        """Show *text* in the status line at the bottom of the window, until the next one (with *hold_ms*: for that
        long, then the line goes)."""
        self._status_serial = getattr(self, "_status_serial", 0) + 1
        self._status_line.configure(text=text)
        self._status_line.grid()
        if hold_ms is not None:
            serial = self._status_serial
            self.after(hold_ms, lambda: self._clear_status(serial))

    def _clear_status(self, serial: int) -> None:
        if self.winfo_exists() and serial == self._status_serial:
            self._status_line.grid_remove()

    def _check_update_async(self) -> None:
        """Probe for a newer version off the UI thread, then update the button.

        Skipped when the "Check for updates on startup" preference is off (set
        in the Update FlexTool dialog) or when ``FLEXTOOL_NO_UPDATE_CHECK`` is
        set — either way, no outbound request is made.  For a PyPI install the
        offered version is also kept for the message list (design §3.1
        ``update_available``); a git checkout gets the button only.
        """
        if os.environ.get("FLEXTOOL_NO_UPDATE_CHECK"):
            return
        if not self.global_settings.check_updates_on_startup:
            return

        def _worker() -> None:
            latest: str | None = None
            conclusive = False
            try:
                from flextool.update_flextool import install_info

                if install_info.is_git_install():
                    available = install_info.update_available()
                else:
                    latest = install_info.latest_pypi_version()
                    conclusive = latest is not None
                    available = conclusive and install_info.is_newer_than_installed(latest)
            except Exception:
                logger.debug("Update check failed", exc_info=True)
                available = False
            self.post_to_main(self._apply_update_indicator, available, latest if conclusive else None, conclusive)

        threading.Thread(target=_worker, daemon=True).start()

    def _apply_update_indicator(self, available: bool | None, latest: str | None = None,
                                conclusive: bool = False) -> None:
        """Blue-highlight the Update button when an update is available.  A conclusive PyPI answer (*latest*)
        stores the offered version for the message list, or removes it when nothing is newer; no answer (offline,
        a git checkout) leaves the stored one as it is."""
        self._update_available = available
        if conclusive:
            self._store_offered_version(latest if available else None)
        if not hasattr(self, "update_btn") or not self.update_btn.winfo_exists():
            return
        self.update_btn.configure(
            style="Accent.TButton" if available else "TButton"
        )
        if available:
            from flextool.gui.hover_tooltip import attach_tooltip

            attach_tooltip(self.update_btn, "A newer FlexTool version is available.")

    def _store_offered_version(self, version: str | None) -> None:
        """Keep the offered FlexTool version (``None``: nothing newer) in the message store and recompute."""
        controller = getattr(self, "_messages", None)
        if controller is None:
            return
        try:
            if controller.center is not None:
                store = controller.center.store
            else:
                from flextool.gui.messages import MessageStore

                store = MessageStore(controller.store_path())
            if store.offered_version() == version:
                return
            store.set_offered_version(version)
        except Exception:  # noqa: BLE001 — the message list never breaks the update check
            logger.warning("Message list: the offered version was not stored", exc_info=True)
            return
        self._messages_recompute("other")

    # ── Native solver-stack compatibility self-check ──────────────
    def _check_polars_async(self, force: bool = False, from_crash: bool = False) -> None:
        """Probe — off the UI thread — whether the native solver stack
        (polars, highspy/HiGHS) runs on this machine.

        Runs once per environment: skipped when the cached fingerprint still
        matches (and not *force*d), or when ``FLEXTOOL_NO_ENV_CHECK`` is set.
        The probe runs the imports in a child process, so a native crash is
        observed via its exit code rather than taking down the GUI.

        *from_crash* means this was triggered by a scenario that just died
        natively; if the solver stack then probes clean, the crash was
        elsewhere (DB layer, mixed/conda env, network drive) and we say so.
        """
        if os.environ.get("FLEXTOOL_NO_ENV_CHECK"):
            return

        from flextool import env_check

        if not force and self.global_settings.polars_check_fingerprint == env_check.env_fingerprint():
            return

        def _worker() -> None:
            try:
                if env_check.proactive_polars_fix_needed():
                    # The CPU lacks the default polars runtime's features:
                    # fix before the probe (or a scenario) crashes on it.
                    # Normally the check at ``import flextool`` has already
                    # asked (and installed or exited) before polars loaded;
                    # this is the fallback for when it could not open its
                    # dialog, or pip reported success without the compatible
                    # runtime appearing.
                    self.post_to_main(self._offer_solver_fix, None, True)
                    return
                probe = env_check.probe_solver_stack()
            except Exception:
                logger.debug("solver-stack probe failed to run", exc_info=True)
                return
            self.post_to_main(self._apply_solver_probe, probe, from_crash)

        threading.Thread(target=_worker, daemon=True).start()

    def _apply_solver_probe(self, probe, from_crash: bool = False) -> None:
        """Handle a solver-stack probe result on the main thread."""
        from flextool import env_check

        if probe.ok:
            # Healthy: remember this environment so we don't probe again
            # until the interpreter or a solver build changes.
            self.global_settings.polars_check_fingerprint = env_check.env_fingerprint()
            save_global_settings(get_projects_dir(), self.global_settings)
            if from_crash:
                # A scenario crashed natively yet the solver libraries import
                # and run fine — so the crash was not a solver wheel. Point at
                # the real culprit class instead of leaving the user guessing.
                message_box.tell(
                    self, "A scenario crashed: check your Python environment",
                    "The scenario stopped with a crash, but FlexTool's solver libraries work on this computer.",
                    env_check.unfixable_help(),
                    kind="warning", docs=_DOCS_TROUBLESHOOTING,
                )
            return

        if not probe.is_native_fault:
            # An ordinary error (e.g. a package not importable) that a build
            # swap would not fix — log it and stay out of the user's way.
            logger.warning("solver self-check: %s", probe.summary())
            return

        if not env_check.has_remediation(probe.failed_component):
            # A native crash with no package-level remedy (e.g. polar_high).
            message_box.tell(
                self, "FlexTool cannot run scenarios on this computer yet",
                "A solver library crashed when FlexTool tested it, and re-installing it would not help.",
                env_check.unfixable_help(),
                kind="error", docs=_DOCS_TROUBLESHOOTING,
            )
            return

        self._offer_solver_fix(probe)

    def _offer_solver_fix(self, probe, proactive: bool = False) -> None:
        """Ask the user to let FlexTool re-install the compatible build.

        *proactive*: no crash yet — the CPU flags show the processor lacks
        what the default polars runtime needs (*probe* is then ``None``).
        """
        from flextool import env_check

        if proactive:
            comp = "polars"
            verdict = env_check.cpu_verdict()
            steps = env_check.polars_compat_steps(sys.executable)
            intro = env_check.proactive_banner(verdict)
            title = "Install the compatible solver library?"
            paragraphs = [
                *env_check.compat_runtime_message(verdict, steps).split("\n\n"),
                "Until it is installed, scenarios do not run. FlexTool can run the command for you; "
                "the Execution window shows the progress.",
            ]
            buttons = (("Install", "install"), ("Not now", None))
        else:
            comp = probe.failed_component
            steps = env_check.remediation_steps(comp, sys.executable)
            intro = env_check.remediation_banner(comp)
            what = {
                "polars": "The 'polars' data library",
                "highspy": "The HiGHS solver (highspy)",
            }.get(comp, "A solver library")
            title = "Re-install the solver libraries?"
            paragraphs = [
                f"{what} crashed when FlexTool tested it, so scenarios cannot run on this computer.",
                "FlexTool can re-install a compatible version; the Execution window shows the progress.",
            ]
            buttons = (("Re-install", "reinstall"), ("Not now", None))
        if not steps:
            return
        if message_box.ask(self, title, *paragraphs, buttons=buttons) is None:
            return

        from flextool.gui.execution_manager import JobType

        self._run_cli_job(
            steps,
            job_type=JobType.ENV_REPAIR,
            description=f"Fix {comp} compatibility",
            action_key="solver_compat_fix",
            intro=intro,
            on_finish=self._on_solver_fix_finished,
        )

    def _on_solver_fix_finished(self, success: bool, _output: str) -> None:
        """After the fix job: re-probe and cache the verdict (main thread)."""
        from flextool import env_check

        reprobe = env_check.probe_solver_stack()
        if self.execution_mgr is not None:
            # Surface the re-check result in the same log the fix wrote to.
            for job in self.execution_mgr.get_jobs():
                if job.action_key == "solver_compat_fix":
                    self.execution_mgr.append_stdout(job.job_id, "\n" + reprobe.summary())
                    break

        if reprobe.ok:
            self.global_settings.polars_check_fingerprint = env_check.env_fingerprint()
            save_global_settings(get_projects_dir(), self.global_settings)
            message_box.tell(
                self, "Solver libraries fixed",
                "FlexTool re-installed them and checked that they run. You can run scenarios now.",
            )
        else:
            message_box.tell(
                self, "The solver libraries still do not work",
                "After the re-install they still fail FlexTool's test; the Execution window shows the details.",
                env_check.unfixable_help(),
                kind="error", docs=_DOCS_TROUBLESHOOTING,
            )

    def _show_project_dialog_if_needed(self) -> None:
        """Open the ProjectDialog if no project is currently loaded."""
        if self.current_project is not None:
            return
        self._open_project_dialog()

    def _on_update_flextool(self) -> None:
        """Open the Update dialog; what the user chose there, the update of FlexTool or changes of the add-ons, runs as
        a job."""
        from flextool.gui.dialogs.update_dialog import UpdateDialog
        from flextool.gui.execution_manager import JobType
        from flextool.update_flextool import addons, install_info
        from flextool.update_flextool.environment_packages import installed_versions

        dlg = UpdateDialog(
            self,
            version=install_info.flextool_version_label(),
            install_description=install_info.describe_install(),
            is_git=install_info.is_git_install(),
            check_on_startup=self.global_settings.check_updates_on_startup,
            update_available=self._update_available,
            check_fn=install_info.check_for_update,
            post_to_main=self.post_to_main,
            blockers_fn=self._pip_blockers,
            newest=self._newest_addons,
        )
        self.wait_window(dlg)

        # The dialog may have refreshed availability via its Check button.
        self._newest_addons = dlg.newest
        self._apply_update_indicator(dlg.update_available)

        if dlg.check_on_startup != self.global_settings.check_updates_on_startup:
            self.global_settings.check_updates_on_startup = dlg.check_on_startup
            save_global_settings(get_projects_dir(), self.global_settings)

        before = installed_versions()
        if dlg.action == "addons":
            changes = dlg.changes
            self._run_cli_job(
                [changes.command()],
                job_type=JobType.UPDATE,
                description="Change FlexTool's add-ons",
                action_key="change_addons",
                intro="Changing FlexTool's add-ons…\n",
                on_finish=lambda success, output: self._addons_finished(success, changes, before, output),
            )
        elif dlg.action == "update":
            steps, cwd = addons.update_steps()
            code = install_info.code_identity()
            self._run_cli_job(
                steps,
                job_type=JobType.UPDATE,
                description="Update FlexTool",
                action_key="update_flextool",
                cwd=cwd,
                intro="Updating FlexTool and its installed add-ons…\n",
                on_finish=lambda success, _output: self._update_finished(success, code, before),
            )

    def _pip_blockers(self) -> tuple[list[str], list[str]]:
        """What must end or be closed before pip may change FlexTool's Python environment (on any thread): the jobs of
        this window, and the open programs."""
        from flextool.update_flextool import addons

        busy = self.execution_mgr is not None and self.execution_mgr.has_pending_or_running()
        return ["the scenarios or other jobs that run or wait in the Execution window"] if busy else [], addons.open_now()

    def _pip_runs(self) -> bool:
        """Whether pip changes FlexTool's packages now; then a message says that what was asked must wait."""
        if self.execution_mgr is None or not self.execution_mgr.pip_running():
            return False
        message_box.tell(
            self, "Wait until FlexTool's packages are changed",
            "FlexTool's Python packages are being changed now, and a program that starts meanwhile can find them "
            "incomplete. The Execution window shows the progress. Try again when that job has ended.",
        )
        return True

    def _pip_stop_warning(self) -> list[str]:
        """What stopping the jobs means while pip changes FlexTool's packages (nothing when it does not)."""
        if self.execution_mgr is None or not self.execution_mgr.pip_running():
            return []
        from flextool.update_flextool import addons

        return ["FlexTool's Python packages are being changed now. If that is stopped, some can be missing, and FlexTool may not "
                "start. It is better to wait. This command brings them back:", command_line(addons.repair_command())]

    def _addons_finished(self, success: bool, changes: Changes, before: dict[str, str], output: str = "") -> None:
        """Say what the add-ons job did, by the installed versions *before* it and now; *output* is the job's."""
        from flextool.update_flextool import addons
        from flextool.update_flextool.environment_packages import installed_versions, leftovers

        for key in (*changes.add, *changes.remove):
            addons.settle(addons.addon(key))        # a job that was killed could not do it
        after = installed_versions()
        done, lines = addons.result_lines(changes, before, after)
        conflicts = addons.others_problems(output)
        if conflicts:
            lines += [addons.OTHERS_PROBLEMS, *conflicts]
        if success and done:
            restart = ("Packages that this window uses were changed too: close FlexTool and start it again."
                       if addons.restart_needed(before, after) else "FlexTool does not need a restart.")
            message_box.tell(self, "The add-ons are changed", *lines, restart)
            return
        folders = leftovers()
        if folders:
            lines.append(addons.leftovers_text(folders))
        command = addons.next_command(changes, before, after)
        message_box.tell(
            self, "The add-ons were not changed as asked", *lines,
            "The Execution window shows why. When the cause is gone, for example when the network is back, try again in "
            "Update FlexTool…, or go on by hand with this command:",
            command_line(command), kind="error", docs=_DOCS_ADDONS,
        )

    def _update_finished(self, success: bool, code: tuple[str | None, str | None], before: dict[str, str]) -> None:
        """Report the update's result, by FlexTool's version and commit (*code*) and the installed versions *before* it
        and now; ask for a restart only when something changed."""
        if not success:
            message_box.tell(
                self, "The update did not finish",
                "The Execution window shows the full output. 'Copy log text' copies it if you want to report "
                "the problem.",
                kind="error", docs=_DOCS_UPDATING,
            )
            return

        from flextool.update_flextool import addons, install_info
        from flextool.update_flextool.environment_packages import canonical, installed_versions

        after = installed_versions()
        updated = tuple(item.key for item in addons.ADDONS
                        if before.get(canonical(item.distribution)) != after.get(canonical(item.distribution)))
        _done, lines = addons.result_lines(addons.Changes(add=updated), before, after)
        new_code = install_info.code_identity() != code
        self._apply_update_indicator(False)
        if not new_code and not addons.restart_needed(before, after):
            message_box.tell(
                self, "FlexTool is up to date", *(lines or ["You have the latest version, so nothing was changed."]),
            )
            return
        message_box.tell(
            self, "Restart FlexTool to finish the update",
            ("The new version is installed. Close FlexTool and start it again: until then this window runs the "
             "old version.") if new_code else
            "FlexTool has the latest version; packages that it uses were updated. Close FlexTool and start it again.",
            *lines,
        )
