import json
import logging
import os
import subprocess
import shutil
import sys
from collections.abc import Callable
from pathlib import Path
from spinedb_api import import_data
from flextool.update_flextool.db_handle import open_database_mapping
from spinedb_api.exception import NothingToCommit
from flextool._child_python import pip_env, python_module_argv
from flextool._resources import package_data_path
from flextool.update_flextool.db_migration import migrate_database
from flextool.update_flextool.initialize_database import initialize_database
from flextool.update_flextool import canonical_databases
from flextool.sqlite_url import sqlite_url_string


def _reinstall_if_needed():
    """Re-install flextool and refresh its declared dependencies.

    Runs ``pip install --upgrade [-e] <repo_root>`` after every
    ``git pull``.  Three reasons:

    1. **Editable installs need this too.**  ``pip install -e .`` picks up
       source-tree changes immediately but does NOT pull in new
       dependencies that appeared in ``pyproject.toml``.  Without this
       reinstall, an editable user pulling a commit that adds (say)
       ``polar-high`` to ``[project.dependencies]`` would see
       ``ModuleNotFoundError`` on the next solver invocation.
    2. **``--upgrade``** re-resolves the install target and bumps any
       direct dependency whose pyproject pin moved past the currently
       installed version (e.g. ``highspy>=1.14`` floor bumps land
       automatically).  Replaces the previous bespoke
       ``pip install --upgrade highspy>=1.14`` workaround.
    3. **NO ``--upgrade-strategy=eager``** — pip's default
       ``only-if-needed`` semantics keep transitive dependencies stable
       unless flextool's own pins force a move.  This is deliberate:
       eager upgrades churn the user's whole environment (numpy,
       pandas, SQLAlchemy, etc.) and break other editable installs
       (spinedb-api, toolbox extras) that pin to specific versions.

    The install target is resolved from ``__file__`` rather than ``.``
    so the re-install always targets THIS repo, regardless of the
    caller's CWD (Spine Toolbox typically invokes from the project
    directory, not the flextool repo root).
    """
    import os

    # flextool/update_flextool/self_update.py  →  flextool/  →  repo root.
    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__)
    )))

    result = subprocess.run(
        python_module_argv("pip", "show", "flextool"),
        capture_output=True, text=True, encoding="utf-8", env=pip_env(),
    )
    is_editable = "Editable project location" in result.stdout

    print(
        f"Refreshing flextool install and dependencies "
        f"({'editable' if is_editable else 'non-editable'}, target={repo_root})..."
    )
    target = ["-e", repo_root] if is_editable else [repo_root]
    completed = subprocess.run(
        # -P only, no PYTHONSAFEPATH (pip_env): pip runs the setup scripts of the packages it builds, which may need
        # their own folder on sys.path.
        python_module_argv("pip", "install", "--upgrade", *target),
        env=pip_env(),
    )
    if completed.returncode != 0:
        flag = "-e " if is_editable else ""
        print(
            f"Warning: pip install failed.  Run "
            f"'pip install --upgrade {flag}{repo_root}' manually."
        )
    if is_editable:
        _keep_bundle_relocatable()


def _keep_bundle_relocatable():
    """In the Windows Toolbox bundle, point the editable install to the clone by a relative path again.

    ``pip install -e`` writes the clone's absolute path; the bundle must keep
    working after it is moved.  Does nothing outside the bundle.
    """
    from flextool.update_flextool.bundle_install import relativise_bundle_install

    try:
        relative = relativise_bundle_install()
    except (OSError, RuntimeError) as exc:
        print(f"Warning: could not make the FlexTool editable install relative: {exc}")
        return
    if relative is not None:
        print(f"FlexTool editable install made relative: {relative}")


def _run_fix_steps(steps) -> bool:
    """Run pip *steps* in order, echoing each; stop at the first failure."""
    for step in steps:
        print("\n$ " + " ".join(step))
        completed = subprocess.run(step, env=pip_env())
        if completed.returncode != 0:
            print(
                f"Warning: '{' '.join(step)}' exited {completed.returncode}. "
                f"Run it manually to finish the fix."
            )
            return False
    return True


def _ensure_compatible_solver_stack():
    """Verify the native solver stack (polars, highspy/HiGHS) runs on this
    machine and, if a component crashes natively, re-install the compatible
    build automatically.

    Two known cases (see ``flextool.env_check``): the default ``polars``
    runtime on a CPU without AVX2/FMA/BMI2/MOVBE (cure: add the compatible
    runtime, ``polars[rtcompat]``), and an old ``highspy`` (1.14.0)
    import-crashing on older Windows (cure: highspy 1.15 or later, which
    ships its own C++ runtime).  Both surface as a native
    crash — a Windows access violation (exit ``3221225477``) or a POSIX
    ``SIGILL``/``SIGSEGV``.  The CPU flags are read first, so the compatible
    polars runtime goes in before polars ever crashes; then the imports are
    probed in a child process so a crash is observable and the component
    that died is pinpointed and its remedy applied.

    Run unattended here (the user already opted into installs by choosing
    "Update FlexTool"), but loudly: the banner names what is happening and
    how to stop it, and everything prints to stdout so it lands in the
    update log window for copy-paste.
    """
    import sys
    from flextool import env_check

    print("\nChecking that the solver libraries run on this computer...")
    verdict = env_check.cpu_verdict()
    if verdict.status == env_check.CPU_UNSUPPORTED:
        print("\n" + env_check.unsupported_cpu_help(verdict))
        return
    if env_check.proactive_polars_fix_needed():
        print("\n" + env_check.proactive_banner(verdict))
        if not _run_fix_steps(env_check.polars_compat_steps(sys.executable)):
            return

    probe = env_check.probe_solver_stack()
    print(env_check.diagnostics_report(probe))
    if not probe.is_native_fault:
        # OK, or an ordinary error (e.g. a package missing) that a build
        # swap would not fix — leave it for the normal install machinery.
        return

    steps = env_check.remediation_steps(probe.failed_component, sys.executable)
    if steps is None:
        # A native crash with no package-level remedy (e.g. polar_high, or a
        # compatible polars runtime that is already in place).
        print("\n" + env_check.unfixable_help())
        return

    print("\n" + env_check.remediation_banner(probe.failed_component))
    if not _run_fix_steps(steps):
        return

    reprobe = env_check.probe_solver_stack()
    print("\n" + reprobe.summary())
    if not reprobe.ok:
        print("\n" + env_check.unfixable_help())


def _sync_settings_param_defs(json_template, sqlite_path):
    """Back-fill parameter DEFINITIONS from a settings template into an
    EXISTING user settings DB.

    The user-editable settings DBs (``output_settings.sqlite`` etc.) are only
    created-if-absent, so a DB made by an older FlexTool version never gains
    options added later (e.g. ``output-spinedb``).  This imports just the
    schema — entity classes + parameter definitions/types — so new options
    appear in the editor, WITHOUT importing ``parameter_values`` (the user's
    existing choices are never overwritten).  Idempotent; non-fatal on error.
    """
    from flextool.update_flextool.export_database import keep_serialized_unparse
    try:
        with open(json_template, encoding="utf-8") as json_file:
            template = json.load(json_file)
        payload = {
            key: template[key]
            for key in ("entity_classes", "parameter_definitions", "parameter_types")
            if key in template
        }
        if not payload:
            return
        with open_database_mapping(sqlite_url_string(sqlite_path), create=False) as db:
            (num, _log) = import_data(db, unparse_value=keep_serialized_unparse, **payload)
            if num:
                db.commit_session(
                    "flextool-update: back-fill settings parameter definitions"
                )
    except NothingToCommit:
        pass
    except Exception as exc:  # noqa: BLE001
        print(f"Warning: could not sync parameter definitions into "
              f"{sqlite_path}: {exc}")


_PROJECT_FOLDER_TEMPLATE = (
    "# FlexTool output project folder (user-local; not tracked by git).\n"
    "# Write ONE path below — absolute, or relative to the FlexTool root —\n"
    "# to direct this workflow's outputs (output_parquet/, results.sqlite,\n"
    "# plots, and the per-project plot_settings.yaml) into that project folder.\n"
    "# Leave blank to use the FlexTool root.\n"
    "# Use projects sub-folders to allow access by FlexTool GUI as well.\n"
    "# Using the project specific input_sources folder for the input data db\n"
    "# makes it visible in the GUI too.\n"
    "# e.g.:  projects/MyProject\n"
)


def _refresh_solver_config(folder: Path, *, verbose: bool = False, warn: bool = False) -> None:
    """Seed each ``<folder>/<solver>.opt`` from its packaged template when missing, and replace one that is an
    unedited copy of an EARLIER FlexTool template with the current one (item 233).

    An edited file (any byte differs, CRLF read as LF) and a copy of the current template are left alone, so in
    the steady state nothing is written.  The template's bytes are copied without its file permissions (a
    read-only installed template must not give a read-only option file), to ``<solver>.opt.tmp-<pid>``, given the
    replaced file's permissions (a file the user made private stays private) and then moved onto the file.  A
    failure keeps the file: logged at INFO, or as a warning when *warn* (``flextool-update``; at every FlexTool
    window start a locked workspace would warn every time).

    A symbolic link is never seeded through or replaced, whatever it points to: it is the user's arrangement (an
    option file shared by a team or kept elsewhere), its target may be outside the workspace or used by others,
    and replacing the link would cut it off.  Replacing an unedited earlier default changes comments only, so
    keeping the link costs nothing.
    """
    from flextool._solver_config_source import SOLVER_NAMES, _normalised_sha256, is_unedited_template

    say = logging.warning if warn else logging.info
    for solver in SOLVER_NAMES:
        runtime = folder / f"{solver}.opt"
        if runtime.is_symlink():
            continue
        try:
            template = Path(package_data_path(f"solver_config/{solver}.opt.template"))
            if not runtime.exists():
                if verbose:
                    print(f"Seeding {runtime}")
                shutil.copyfile(template, runtime)
                continue
            data = runtime.read_bytes()
            current = template.read_bytes()
        except OSError as exc:
            say("Could not seed or read %s (%s); it is left as it is.", runtime, exc)
            continue
        if not is_unedited_template(solver, data) or _normalised_sha256(data) == _normalised_sha256(current):
            continue
        tmp = folder / f"{solver}.opt.tmp-{os.getpid()}"
        try:
            shutil.copyfile(template, tmp)
            shutil.copymode(runtime, tmp)
            os.replace(tmp, runtime)
        except OSError as exc:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            say("Could not update %s to FlexTool's current default (%s); the file is kept.", runtime, exc)
            continue
        msg = f"Updated {runtime.as_posix()} to FlexTool's current default (it was an unedited earlier default)."
        logging.info(msg)
        if verbose:
            print(msg)


def _list_workspace(solver_config_is_own: bool, *, warn: bool = False) -> None:
    """List the current folder as a workspace this computer set up when its ``solver_config/`` was missing or held
    nothing but FlexTool's own default files before this call (item 240 B3).  Otherwise, unless it is listed
    already, say once why it is not (a warning for ``flextool-update``, an INFO line at the window's start)."""
    from flextool._local_solver_settings import (
        LocalSolverSettingsError, add_trusted_workspace, is_trusted_workspace, settings_path,
    )

    workspace = Path.cwd()
    try:
        if solver_config_is_own:
            if add_trusted_workspace(workspace):
                logging.info("Listed %s as a workspace this computer set up (in %s).", workspace, settings_path())
            return
        if is_trusted_workspace(workspace):
            return
    except LocalSolverSettingsError as exc:
        logging.warning("%s The workspace %s is not listed as set up by this computer.", exc, workspace)
        return
    (logging.warning if warn else logging.info)(
        "%s holds solver option files that FlexTool did not write, so this workspace is not marked as set up by "
        "this computer: runs that find these files on their own give them the input database's rules (no file "
        "paths outside the work folder, no server settings, only listed parameter names). If you made them, or "
        "have read them and trust them, tick \"Trust this workspace's solver option files\" in the FlexTool "
        "window (Solver options, On this computer), run flextool-trust-workspace %s, or pass the folder with "
        "--solver-config-dir (or FLEXTOOL_SOLVER_CONFIG_DIR).",
        workspace / "solver_config", workspace,
    )


def _copy_built_database(source: str, target: str, *, verbose: bool) -> None:
    """Copy the database *source* this call has just built to the missing *target* (the same JSON makes the same
    database): through ``<target>.tmp-<pid>`` and ``os.replace``, so a stopped copy leaves no half file."""
    if verbose:
        print(f"Seeding {target} (a copy of {source})")
    tmp = f"{target}.tmp-{os.getpid()}"
    try:
        shutil.copyfile(source, tmp)
        os.replace(tmp, target)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def ensure_runtime_files(verbose: bool = False, *, warn: bool = False,
                         progress: Callable[[str], None] | None = None) -> None:
    """Idempotently materialize the per-installation runtime files that
    FlexTool needs but does not track in git.

    Every step is **create-if-missing**, except that the template SQLites
    FlexTool owns (``templates/input_data_template.sqlite`` and the canonical
    example DBs) are rebuilt when an earlier FlexTool left them at an older
    data version (the old file kept as ``.v<version>.bak``), that the XLSX
    templates are also rebuilt when their template SQLite is newer than
    them, and that a
    ``solver_config/<solver>.opt`` that is an unedited copy of an earlier
    FlexTool default is replaced by the current one (item 233,
    :func:`_refresh_solver_config`): an existing user-edited file is never
    overwritten, so this is safe to call on every GUI launch *and* as the
    seeding step of :func:`update_flextool` (which passes *warn*, so a
    file it cannot replace is a warning there and an INFO line at the
    GUI start, and *verbose*, so each file it makes is printed; the GUI
    start prints nothing but warnings and errors).  Each group is wrapped
    so that one failure (e.g. a locked DB) logs a warning and the rest
    still run — a seeding hiccup must never block GUI startup.

    *progress*, when given, is called with a short description of each group before it runs (the FlexTool
    window shows it while this runs on a worker thread after the window is shown).  The solver option files and
    the workspace listing come first: they are what a run started from the window reads, and they take
    milliseconds.  Two databases made from one JSON (``input_data.sqlite`` and its ``templates/`` copy, each
    settings database and its copy) are built once and copied when both are missing.

    Paths are interpreted relative to the current working directory (the
    FlexTool workspace root), matching :func:`update_flextool` and the
    GUI's ``get_projects_dir`` convention.

    Covers: the root input/settings SQLites and their ``templates/``
    copies, the canonical example DBs + XLSX templates, the user-facing
    ``example_input.xlsx``, the ``solver_config/<solver>.opt`` files,
    ``templates/project_folder.txt``, and ``results.sqlite``.

    It also lists the workspace as one this computer set up (item 240 B3, :func:`_list_workspace`), but only when
    ``solver_config/`` was missing or held nothing but FlexTool's own default files: a received workspace with
    edited option files is not listed by being opened.

    It deliberately does NOT perform the update-only operations (git
    restore/pull, reinstall, the unconditional template refresh that
    keeps artifacts schema-current after a pull, parameter-definition
    back-fill into existing DBs, or DB-version migration) — those remain
    in :func:`update_flextool`.
    """
    def step(text: str) -> None:
        if progress is not None:
            progress(text)

    master_json = str(package_data_path("schemas/spinedb_schema.json"))
    output_settings_json = str(package_data_path("schemas/output_settings_template.json"))
    output_info_json = str(package_data_path("schemas/output_info_template.json"))
    comparison_settings_json = str(package_data_path("schemas/comparison_settings_template.json"))

    os.makedirs("templates", exist_ok=True)
    # Item 240 B3: before anything is seeded, whether solver_config/ is missing or holds nothing but FlexTool's
    # own default files.  Only then is this workspace listed as set up by this computer (step 1b).
    from flextool._solver_config_source import holds_only_flextool_defaults
    solver_config_is_own = holds_only_flextool_defaults(Path("solver_config"))
    os.makedirs("solver_config", exist_ok=True)

    # 1. Live solver options — HiGHS + the four commercial solvers — each
    #    seeded from its bundled <solver>.opt.template if missing, and an
    #    unedited copy of an earlier template replaced by the current one.
    #    The runtime files are gitignored and user-editable (delete one to
    #    reset it to the bundled default).
    step("solver option files")
    try:
        _refresh_solver_config(Path("solver_config"), verbose=verbose, warn=warn)
    except Exception as exc:
        logging.warning("ensure_runtime_files: solver_config seeding failed: %s", exc)

    # 1b. Item 240 B3: list this workspace as one this computer set up (in the user config folder, outside the
    #     workspace), so the option files of its solver_config/ are trusted when a run finds them on its own.
    try:
        _list_workspace(solver_config_is_own, warn=warn)
    except Exception as exc:
        logging.warning("ensure_runtime_files: listing the workspace failed: %s", exc)

    # 2. templates/project_folder.txt — a commented guide; its CONTENTS are
    #    load-bearing for Spine Toolbox (the run Tool reads the first
    #    non-comment line as the output project folder).  Gitignored.
    try:
        if not os.path.exists("templates/project_folder.txt"):
            with open("templates/project_folder.txt", "w", encoding="utf-8") as fh:
                fh.write(_PROJECT_FOLDER_TEMPLATE)
    except Exception as exc:
        logging.warning("ensure_runtime_files: project_folder.txt seeding failed: %s", exc)

    # 3. Root input/settings DBs + their templates/ copies, from the
    #    bundled package JSON.  Created once; user edits then survive.
    #    templates/input_data_template.sqlite is FlexTool's own (users do not
    #    edit it): one left by an earlier FlexTool is rebuilt like the
    #    canonical databases, so the empty Excel template made from it in
    #    step 4 follows.  The settings templates carry no data version.
    step("input and settings databases")
    try:
        for json_src, targets in (
            (master_json, ("input_data.sqlite", "templates/input_data_template.sqlite")),
            (output_settings_json, ("output_settings.sqlite", "templates/output_settings.sqlite")),
            (output_info_json, ("output_info.sqlite", "templates/output_info.sqlite")),
            (comparison_settings_json, ("comparison_settings.sqlite", "templates/comparison_settings.sqlite")),
        ):
            missing = [rel for rel in targets if not os.path.exists(rel)]
            if not missing:
                continue
            # Only a database built here is copied: an existing one may hold the user's edits.
            if verbose:
                print(f"Seeding {missing[0]}")
            initialize_database(json_src, missing[0], verbose=verbose)
            for rel in missing[1:]:
                _copy_built_database(missing[0], rel, verbose=verbose)
        canonical_databases.rebuild_if_stale(Path(master_json), Path("templates/input_data_template.sqlite").absolute(),
                                             verbose=verbose)
    except Exception as exc:
        logging.warning("ensure_runtime_files: input/settings DB seeding failed: %s", exc)

    # 4. Canonical example DBs, the XLSX templates derived from them (also
    #    rebuilt when older than their SQLite), and the user-facing
    #    example_input.xlsx (create-if-missing).
    step("example databases and Excel templates")
    try:
        canonical_databases.materialize(overwrite=False, verbose=verbose)
        templates = (
            ("templates/examples.sqlite", "templates/example_input_template.xlsx"),
            ("templates/input_data_template.sqlite", "templates/empty_input_template.xlsx"),
        )
        # Also when the sqlite is newer: materialize rebuilds a template sqlite left by an earlier FlexTool,
        # and its workbook must follow (the binaries are generated, never edited by users).
        stale = [(sqlite_rel, xlsx_rel) for sqlite_rel, xlsx_rel in templates
                 if os.path.exists(sqlite_rel) and (not os.path.exists(xlsx_rel)
                                                    or os.path.getmtime(xlsx_rel) < os.path.getmtime(sqlite_rel))]
        if stale:
            from flextool.export_to_tabular import export_to_excel  # 0.1 s to import: only when a workbook is due
            for sqlite_rel, xlsx_rel in stale:
                export_to_excel(sqlite_url_string(sqlite_rel), xlsx_rel, verbose=verbose)
        if not os.path.exists("example_input.xlsx") and os.path.exists("templates/example_input_template.xlsx"):
            shutil.copy("templates/example_input_template.xlsx", "example_input.xlsx")
    except Exception as exc:
        logging.warning("ensure_runtime_files: example/template seeding failed: %s", exc)

    # 5. results.sqlite (and its template), both create-if-missing.
    step("results database")
    try:
        result_template_path = str(package_data_path("schemas/spinedb_results_schema.json"))
        if not os.path.exists("templates/results_template.sqlite"):
            initialize_result_database("templates/results_template.sqlite", result_template_path, verbose=verbose)
        if not os.path.exists("results.sqlite") and os.path.exists("templates/results_template.sqlite"):
            shutil.copy("templates/results_template.sqlite", "results.sqlite")
    except Exception as exc:
        logging.warning("ensure_runtime_files: results DB seeding failed: %s", exc)


#: The Spine Toolbox project of the FlexTool folder (relative to it, the current folder).
TOOLBOX_PROJECT = Path(".spinetoolbox/project.json")
#: The copy of the user's project kept while ``git pull`` brings the shipped one (merged back by
#: :func:`migrate_project`).
_PROJECT_KEPT = Path(".spinetoolbox/project_temp.json")


def _git_output(root: Path, *args: str) -> subprocess.CompletedProcess:
    """``git *args`` run in *root*, its output captured as text."""
    return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, encoding="utf-8")


def _restore_shipped_toolbox_files(root: Path, project_kept: bool) -> bool:
    """Put every tracked file under ``.spinetoolbox/`` of the checkout *root* that differs from the last commit back to
    the shipped one (staged or not); ``True`` on success.  Spine Toolbox rewrites these files (the project and the
    tool specifications) and FlexTool's updates change them, so a rewritten one would stop the pull.  The project
    file only with *project_kept* (a copy of it is merged back by :func:`migrate_project`)."""
    folder = TOOLBOX_PROJECT.parent.as_posix()
    listed = _git_output(root, "diff", "--name-only", "-z", "HEAD", "--", folder)
    if listed.returncode != 0:
        print(listed.stderr, end="", file=sys.stderr)
        print(f"git could not compare the files of {folder} in {root}; FlexTool was not updated.", file=sys.stderr)
        return False
    changed = [name for name in listed.stdout.split("\0") if name]
    if not project_kept:
        changed = [name for name in changed if name != TOOLBOX_PROJECT.as_posix()]
    if not changed:
        return True
    completed = subprocess.run(["git", "restore", "--staged", "--worktree", "--source=HEAD", "--", *changed],
                               cwd=root)
    if completed.returncode != 0:
        print(f"Failed to put back the shipped files of {folder}; FlexTool was not updated.", file=sys.stderr)
        return False
    return True


def _unrelated_upstream(root: Path, ref: str) -> str | None:
    """The branch *ref* pulled into the checkout *root* (by its name) when it shares no commit with the checkout's
    history (FlexTool 4 began a new history at v4.0.0 on ``main``, unrelated to FlexTool 3.x's ``master``), else
    ``None``."""
    named = _git_output(root, "rev-parse", "--abbrev-ref", "--symbolic-full-name", ref)
    if named.returncode != 0:
        return None
    base = _git_output(root, "merge-base", "HEAD", ref)
    # merge-base: 1 without output = no common commit; anything else is a merge base or another git error.
    return named.stdout.strip() if base.returncode == 1 and not base.stdout.strip() else None


def _pull_checkout(root: Path, project_kept: bool) -> bool:
    """Bring the git checkout *root* to the newest FlexTool with ``git pull --ff-only``; ``True`` on success.

    First the tracked files under ``.spinetoolbox/`` are put back to the shipped ones
    (:func:`_restore_shipped_toolbox_files`; the project file only with *project_kept*: the update runs in *root* and
    has a copy of it, merged back by :func:`migrate_project`).  Other local edits to tracked files stay: a pull they
    conflict with stops with git's message, and so does a branch that has diverged (no merge commit is made).  A
    branch that follows a branch of an unrelated history (FlexTool 3.x's ``master``) stops with how to follow
    FlexTool 4."""
    from flextool.update_flextool.install_info import pull_command

    try:
        if not _restore_shipped_toolbox_files(root, project_kept):
            return False
        pull, ref = pull_command(root)
        completed = subprocess.run(pull, cwd=root)
        unrelated = _unrelated_upstream(root, ref) if completed.returncode != 0 else None
    except FileNotFoundError:
        print("git was not found; FlexTool was not updated. Install git, or run with --skip-git to update only the "
              "databases and templates.", file=sys.stderr)
        return False
    if unrelated is not None:
        print(f"FlexTool was not updated: this checkout follows {unrelated}, which shares no history with it. "
              "FlexTool 4 began a new history at version 4.0.0 on the branch main, unrelated to the FlexTool 3.x "
              "branch master. To follow FlexTool 4 here, run 'git switch main' in "
              f"{root} and then this update again.", file=sys.stderr)
        return False
    if completed.returncode != 0:
        print("Failed to get the new version (git pull --ff-only, see its message above); FlexTool was not updated. "
              "Commit or set aside the local changes git names, or run with --skip-git to update only the "
              "databases and templates.", file=sys.stderr)
        return False
    return True


def pull_flextool_checkout(root: Path, keep_project: bool) -> bool:
    """The git step of ``flextool-update`` and of the window's Update FlexTool: :func:`_pull_checkout` of the checkout
    *root*; ``True`` on success.  With *keep_project* and a Spine Toolbox project in *root*, a copy of the project
    file is kept, the shipped one is pulled, and the copy's own items are merged with it (:func:`migrate_project`);
    when the pull fails the user's file comes back as it was."""
    project, kept = Path(root) / TOOLBOX_PROJECT, Path(root) / _PROJECT_KEPT
    if not (keep_project and project.is_file()):
        return _pull_checkout(root, False)
    shutil.copy(project, kept)
    merged = False
    try:
        if not _pull_checkout(root, True):
            return False
        migrate_project(str(kept), str(project))
        merged = True
        return True
    finally:
        if merged:
            kept.unlink()
        else:
            os.replace(kept, project)


def update_flextool(skip_git) -> int:
    """``flextool-update``: update FlexTool and the files of the FlexTool folder (the current folder); the exit code.

    In a git checkout of FlexTool (not with *skip_git*): ``git pull --ff-only`` (:func:`pull_flextool_checkout`)
    and the reinstall.  A PyPI install is not upgraded here (a line says how).  Then: the Spine Toolbox project's settings
    (when the folder has ``.spinetoolbox/project.json``), the runtime files and templates, the migration of the
    input databases (one that cannot be migrated does not stop the others).  Returns 1 when FlexTool could not be
    pulled or a database was not migrated, else 0."""
    from flextool.update_flextool.install_info import git_checkout_root

    root = git_checkout_root()
    has_project = TOOLBOX_PROJECT.is_file()
    project_merged = False
    if root is None:
        print("FlexTool does not run from an editable git checkout, so this updates only the databases and "
              "templates of this folder. To upgrade FlexTool itself: pip install --upgrade flextool (or Update "
              "FlexTool in the FlexTool window); for a clone installed without -e, git pull and pip install there "
              "(or run python update_flextool.py in the clone).")
    else:
        if not skip_git:
            # The project file is the checkout's own only when the update runs there (else it is not put back).
            here = has_project and Path.cwd().resolve() == Path(root).resolve()
            if not pull_flextool_checkout(Path(root), keep_project=here):
                return 1
            project_merged = here
        # Re-install the package so that code and dependency changes from git pull take effect.
        _reinstall_if_needed()

    # After (re)install, make sure the native solver stack actually runs on
    # this machine; auto-fix the known incompatible-build cases (polars CPU
    # baseline, a highspy older than 1.15 on older Windows) if a component crashes.
    _ensure_compatible_solver_stack()

    if has_project and not project_merged:
        # A project not pulled here: only its outdated items are cleaned up (migrate_project with itself).
        migrate_project(str(TOOLBOX_PROJECT), str(TOOLBOX_PROJECT))

    # Idempotently materialize all per-installation runtime files
    # (root/settings DBs + templates, canonical examples + XLSX,
    # example_input.xlsx, solver_config/*.opt, project_folder.txt,
    # results.sqlite).  Shared with the GUI startup path, so "an update
    # brought a new file to copy" is handled by the same create-if-missing
    # logic in both places — no duplication.  ``warn``: a solver_config/*.opt
    # that cannot be brought to the current default is a warning here;
    # ``verbose``: each file made is printed (the window's start is quiet).
    ensure_runtime_files(verbose=True, warn=True)

    # ----- Update-only refresh of EXISTING artifacts (after a git pull) ---
    # These differ from the seeding above: they bring already-present files
    # up to the current schema, so they must NOT run on every GUI launch
    # (that is why they stay here, not in ensure_runtime_files).  The one
    # refresh ensure_runtime_files does run, of unedited solver_config/*.opt
    # copies, writes nothing once the files are current.
    output_settings_json = str(package_data_path("schemas/output_settings_template.json"))
    output_info_json = str(package_data_path("schemas/output_info_template.json"))
    comparison_settings_json = str(package_data_path("schemas/comparison_settings_template.json"))

    # Back-fill parameter definitions added in newer versions into EXISTING
    # user settings DBs.  Options added later (e.g. output-spinedb) must be
    # added to DBs made by older versions.  Only schema is synced; user
    # parameter values are untouched.
    for sqlite_rel, json_src in (
        ("output_settings.sqlite", output_settings_json),
        ("output_info.sqlite", output_info_json),
        ("comparison_settings.sqlite", comparison_settings_json),
    ):
        if os.path.exists(sqlite_rel):
            _sync_settings_param_defs(json_src, sqlite_rel)

    # Keep CWD-resident template SQLites up-to-date (Spine Toolbox refs):
    # unconditional regen so a git pull's schema change is reflected.
    for sqlite_rel, json_src in (
        ("templates/output_settings.sqlite", output_settings_json),
        ("templates/output_info.sqlite", output_info_json),
        ("templates/comparison_settings.sqlite", comparison_settings_json),
    ):
        if os.path.exists(sqlite_rel):
            os.remove(sqlite_rel)
        initialize_database(json_src, sqlite_rel)

    # Refresh XLSX templates from the canonical SQLites so they track the
    # current schema (unconditional regen; the binaries are not in git).
    from flextool.export_to_tabular import export_to_excel
    for sqlite_rel, xlsx_rel in (
        ("templates/examples.sqlite", "templates/example_input_template.xlsx"),
        ("templates/input_data_template.sqlite", "templates/empty_input_template.xlsx"),
    ):
        if not os.path.exists(sqlite_rel):
            continue
        try:
            export_to_excel(sqlite_url_string(sqlite_rel), xlsx_rel)
        except Exception as exc:
            print(f"Warning: failed to generate {xlsx_rel}: {exc}")

    # Migrate user-owned SQLites (the canonical ones and
    # templates/input_data_template.sqlite are already at the current version:
    # ensure_runtime_files built or rebuilt them from their package JSONs,
    # which migrate-all keeps at FLEXTOOL_DB_VERSION).
    db_to_update = [
        "input_data.sqlite",
    ]

    # add the database of the Spine Toolbox project's Input data item
    if has_project:
        path = _toolbox_input_database(TOOLBOX_PROJECT)
        if path is not None:
            db_to_update.append(path)

    # migrate the databases to new version; a database that cannot be
    # migrated is skipped, the rest of the update goes on, and every skipped
    # one is listed at the end.
    skipped_frozen, not_migrated = _migrate_databases(db_to_update)

    # Refresh the results template (unconditional) and ensure results.sqlite
    # exists (ensure_runtime_files seeds it; this is a belt-and-braces copy
    # for the case it was removed since).
    result_template_path = str(package_data_path("schemas/spinedb_results_schema.json"))
    if os.path.exists('templates/results_template.sqlite'):
        os.remove('templates/results_template.sqlite')
    initialize_result_database('templates/results_template.sqlite', result_template_path)

    if not os.path.exists("results.sqlite"):
        shutil.copy("templates/results_template.sqlite", "results.sqlite")
    #update result parameter definitions
    #get template JSON. This can be the master or old template if conflicting migrations in between
    with open (result_template_path, encoding="utf-8") as json_file:
        template = json.load(json_file)
    with open_database_mapping(sqlite_url_string('results.sqlite'), create = False, upgrade = True) as db:
        #these update the old descriptions, but wont remove them or change names (the new name is created, but old stays)
        (num,log) = import_data(db, parameter_definitions = template["parameter_definitions"])
        try:
            db.commit_session("Updated relationship_parameters, object parameters to the Results.sqlite")
        except NothingToCommit:
            print("These parameters have been added before, continuing")
    return _report_skipped_databases(skipped_frozen, not_migrated)


def _toolbox_input_database(project_json: Path) -> str | None:
    """The database path of the Spine Toolbox project's ``Input data`` item, or ``None`` (a project without the item,
    as those of FlexTool 3.0–3.1, says so)."""
    with open(project_json, encoding="utf-8") as json_file:
        project = json.load(json_file)
    try:
        return project["items"]["Input data"]["url"]["database"]["path"]
    except (KeyError, TypeError):
        print(f"{project_json} has no 'Input data' item with a database path: its database is not migrated here "
              "(the FlexTool window and flextool-migrate-database migrate any database).")
        return None


def _migrate_databases(paths) -> tuple[list[str], list[str]]:
    """Migrate each database of *paths* to the current version; return the messages of the frozen databases that
    were skipped (migrate a copy of one with ``flextool-migrate-database DB --copy-to NEW.sqlite``) and of the ones
    that were not migrated: a kept or impossible pre-migration copy, a lock, a newer or unreadable data version, a
    missing file, a step that failed (its database is restored) or a failed restore.  One such database does not
    stop the others."""
    from flextool._file_lock import FileLockError
    from flextool.update_flextool.frozen import FrozenDatabaseError
    from flextool.update_flextool.migration_backup import MigrationBackupError, MigrationRestoreError

    skipped_frozen: list[str] = []
    not_migrated: list[str] = []
    for path in paths:
        try:
            migrate_database(path)
        except FrozenDatabaseError as exc:
            skipped_frozen.append(str(exc))
        except FileLockError as exc:
            not_migrated.append(f"{path} was not migrated: {exc}")
        except (MigrationBackupError, MigrationRestoreError) as exc:
            not_migrated.append(str(exc))
        except Exception as exc:  # noqa: BLE001 - listed with its message; the others are still migrated
            logging.debug("Migration of %s failed", path, exc_info=True)
            not_migrated.append(f"{path} was not migrated: {exc}")
    return skipped_frozen, not_migrated


def _report_skipped_databases(skipped_frozen: list[str], not_migrated: list[str]) -> int:
    """Print the databases :func:`_migrate_databases` skipped; 1 when one was not migrated for another reason than
    being frozen, else 0."""
    if skipped_frozen:
        print("These frozen databases were not migrated:")
        for line in skipped_frozen:
            print("  " + line)
    if not_migrated:
        print("These databases were not migrated:", file=sys.stderr)
        for line in not_migrated:
            print("  " + line, file=sys.stderr)
        return 1
    return 0

def initialize_result_database(filename, json_path, *, verbose=True):

    with open (json_path, encoding="utf-8") as json_file:
        template = json.load(json_file)
    with open_database_mapping(sqlite_url_string(filename), create = True) as db:
        (num,log) = import_data(db,**template)
        if verbose:
            print("Result database initialized")
        db.commit_session("Result database initialized")

def migrate_project(old_path, new_path):
    #purpose of this is to update some of the items that users should not need to modify
    #done simply by copying from the git project.json
    #should be replaced if major changes to project.json
    
    #items that are copied
    items = [
        "Replace with examples",
        "FlexTool",
        "Import_results",
        "Plot_results",
        "Plot_settings",
    ]

    with open(old_path, encoding="utf-8") as old_json:
        old_dict = json.load(old_json)
    with open(new_path, encoding="utf-8") as new_json:
        new_dict = json.load(new_json)
    
    for item in items:
        # A project of FlexTool 3.0-3.1 has items today's project no longer has: they are left as they are.
        if item in old_dict["items"] and item in new_dict["items"]:
            for param in old_dict["items"][item].keys():
                if param not in ("x", "y") and param in new_dict["items"][item]:
                    old_dict["items"][item][param] = new_dict["items"][item][param]

    # The Open_summary item of old projects ran open_summary.py, which no longer exists, and its specification file
    # is gone: drop the item, its connections and the specification entry.
    old_dict["items"].pop("Open_summary", None)
    project = old_dict.get("project", {})
    project["connections"] = [c for c in project.get("connections", [])
                              if "Open_summary" not in (c.get("from", [None])[0], c.get("to", [None])[0])]
    tool_specs = project.get("specifications", {}).get("Tool")
    if tool_specs is not None:
        project["specifications"]["Tool"] = [
            spec for spec in tool_specs if not str(spec.get("path", "")).endswith("specifications/Tool/open_summary.json")
        ]


    staged = Path(new_path).with_name("project_temp2.json")
    with open(staged, "w", encoding="utf-8") as outfile:
        json.dump(old_dict, outfile, indent=4)
    os.replace(staged, new_path)


def main():
    """``python -m flextool.update_flextool.self_update``: ``flextool-update``; with ``--pull-checkout ROOT`` only
    its git step on the checkout ``ROOT`` (the FlexTool window's Update FlexTool runs it, then the reinstall)."""
    import argparse

    parser = argparse.ArgumentParser(prog="python -m flextool.update_flextool.self_update")
    parser.add_argument("--pull-checkout", metavar="ROOT", type=Path,
                        help="only bring the git checkout ROOT to the newest FlexTool (pull_flextool_checkout)")
    args = parser.parse_args()
    if args.pull_checkout is not None:
        sys.exit(0 if pull_flextool_checkout(args.pull_checkout, keep_project=True) else 1)
    sys.exit(update_flextool(False))


if __name__ == '__main__':
    main()
