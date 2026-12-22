"""The solver option files of a project package: which ones an export ships, how an import holds the ones a
run would refuse, and adopting an earlier build's ``imported_solver_config/``."""
from __future__ import annotations

import os
from pathlib import Path


from flextool.project_package._common import (
    HELD_SUFFIX,
    IMPORTED_SOLVER_CONFIG_DIR,
    SOLVER_CONFIG_DIR,
    _rename_with_retry,
    logger,
)


# ---------------------------------------------------------------------------------------------------------------
# Solver option files


def project_solver_config_dirs(project_dir: str | Path, solver_config_dir: object = None) -> list[Path]:
    """The ladder of solver option folders a GUI run of *project_dir* uses: ``<project>/solver_config`` (when
    there), then ``$FLEXTOOL_SOLVER_CONFIG_DIR``'s folders, else ``<workspace>/solver_config`` (the current folder,
    where FlexTool and the GUI run).  The GUI passes the same folders to its runs as ``--solver-config-dir``, so an
    exported project ships the files its runs use.  *solver_config_dir* (one folder or a list, highest first)
    replaces the ladder, as the run flag does."""
    from flextool._solver_config_source import gui_solver_config_dirs, split_solver_config_dirs

    given = split_solver_config_dirs(solver_config_dir)  # type: ignore[arg-type]
    return given if given else gui_solver_config_dirs(project_dir)


def effective_solver_config_files(folders: list[Path]) -> dict[str, Path]:
    """``{"<solver>.opt": file}`` of the option files a run with the ladder *folders* reads, per solver the first
    folder's file (see :mod:`flextool._solver_config_source`), leaving out an unedited FlexTool template (the
    options FlexTool shipped, not a choice made for the project).  Only the five solver files: no other ``.opt`` is read."""
    from flextool._solver_config_source import (
        REASON_ARGUMENT,
        SOLVER_NAMES,
        SolverConfigSource,
        is_unedited_template,
    )

    if not folders:
        return {}
    source = SolverConfigSource(folders[0], REASON_ARGUMENT, lower=tuple((f, REASON_ARGUMENT) for f in folders[1:]))
    out: dict[str, Path] = {}
    for solver in SOLVER_NAMES:
        found = source.file_for(solver)
        if found is None:
            continue
        try:
            if is_unedited_template(solver, found[0].read_bytes()):
                continue
        except OSError:
            continue
        out[f"{solver}.opt"] = found[0]
    return out


def settle_shipped_solver_config(
    folder: Path, *, drop_templates: bool, replace_held: bool = True,
) -> tuple[dict[str, list[str]], list[str]]:
    """Screen the solver option files of a shipped project's ``solver_config/`` *folder* (another person's files).

    The project is not one this computer set up, so its runs give these files the input database's rules (item
    240 B3).  A ``<solver>.opt`` with a line those rules refuse (a file or folder outside the solve's work folder,
    a server or licence setting, a parameter name not in FlexTool's list, a CPLEX name that starts with ``set``:
    :func:`flextool.engine.solve._solver_dispatch.untrusted_option_file_problems`, the same check as such a run)
    is renamed to ``<solver>.opt.review`` (its modification time kept): no run reads it until the user has checked
    it, renamed it back and trusted the project's solver option files.  An existing ``<solver>.opt.review`` is replaced with *replace_held* (a package that
    ships one: that file is never read), else the screen raises :class:`FileExistsError`.  With *drop_templates*
    an unedited FlexTool template is removed (runs never take one from a project folder).  Every file is read and
    screened before anything is renamed; when a rename fails, the files already held are renamed back and the
    error is raised, so a caller never takes a half-screened folder.  Returns ``({file name: problems} of the
    held files, [file names of the removed templates]})``.
    """
    from flextool._solver_config_source import SOLVER_NAMES, is_unedited_template
    from flextool.engine.solve._solver_dispatch import untrusted_option_file_problems

    held: dict[str, list[str]] = {}
    templates: list[Path] = []
    for solver in SOLVER_NAMES:
        path = folder / f"{solver}.opt"
        if not path.is_file():
            continue
        data = path.read_bytes()
        if is_unedited_template(solver, data):
            templates.append(path)
            continue
        problems = untrusted_option_file_problems(solver, data.decode("utf-8", errors="replace"))
        if problems:
            held[path.name] = problems
    done: list[tuple[Path, Path]] = []
    try:
        for file_name in held:
            path = folder / file_name
            target = path.with_name(file_name + HELD_SUFFIX)
            if os.path.lexists(target):
                if not replace_held:
                    raise FileExistsError(f"{target} exists already: move it away, then open the project again")
                target.unlink()
            _rename_with_retry(path, target)
            done.append((path, target))
    except BaseException:
        for path, target in reversed(done):
            try:
                target.rename(path)
            except OSError:  # it stays held: never read by a run
                logger.warning("Could not rename %s back to %s", target, path)
        raise
    dropped: list[str] = []
    if drop_templates:
        for path in templates:
            path.unlink()
            dropped.append(path.name)
    return held, dropped


def screen_export_solver_config(
    files: dict[str, Path],
) -> tuple[dict[str, Path], dict[str, tuple[Path, list[str]]]]:
    """Split the option files an export would ship (``{"<solver>.opt": file}``) into the ones it ships and the
    ones it leaves out: ``(shipped, {file name: (file, problems)})``.  A file is left out when the screen of a
    shipped file (:func:`flextool.engine.solve._solver_dispatch.screen_solver_option_file`, the run's tables) finds a line in it: a server,
    cloud or licence setting (a password, perhaps) or a folder of this computer should not leave unseen, and a
    CPLEX name starting with ``set`` would fail the receiver's run; the receiver would hold such a file back
    anyway.  An unreadable file is shipped, so the export reports it."""
    from flextool.engine.solve._solver_dispatch import screen_solver_option_file

    shipped: dict[str, Path] = {}
    withheld: dict[str, tuple[Path, list[str]]] = {}
    for file_name, path in files.items():
        try:
            text = path.read_bytes().decode("utf-8", errors="replace")
        except OSError:
            shipped[file_name] = path
            continue
        problems = screen_solver_option_file(file_name.removesuffix(".opt"), text)
        if problems:
            withheld[file_name] = (path, problems)
        else:
            shipped[file_name] = path
    return shipped, withheld


def withheld_file_line(name: str, path: Path, problems: list[str]) -> str:
    """What an export says about an option file it left out of the package."""
    return (f"Solver options {name} (from {path.parent}) left out of the package, because {'; '.join(problems)}. "
            "Remove those lines to ship the file; the receiver's runs use their own options for this solver.")


#: How the FlexTool window's setting that trusts a project's option files is named in messages (item 240 B3).
TRUST_PROJECT_SETTING = ("\"Trust this project's solver option files\" (Solver options, On this computer, with "
                         "the project open)")


def held_file_line(name: str, problems: list[str]) -> str:
    """What a held shipped option file waits for (the import report and the first-open log line).  The rule is
    the one a run applies (item 240 B3): an imported project's option files get the input database's rules until
    the user trusts them, so renaming the file back alone does not make the refused lines pass."""
    return (f"Solver options {name}: kept as {SOLVER_CONFIG_DIR}/{name}{HELD_SUFFIX} and not used, because this "
            "project's solver option files get the input database's rules until you trust them, and those refuse "
            f"{'; '.join(problems)}. To use the file as it is, read it, rename it to {name} and tick "
            f"{TRUST_PROJECT_SETTING}.")


def solver_config_activation_hint(project_path: Path, workspace_dirs: list[Path]) -> str:
    """Where the shipped solver options of an imported project are and how its runs use them: ahead of the
    workspace's, with the input database's rules until the user trusts the project's files (item 240 B3).  It
    never sends the files to a trusted place without saying that they would be trusted there."""
    workspace = ", ".join(str(folder) for folder in workspace_dirs)
    return (f"The shipped solver options are in {project_path / SOLVER_CONFIG_DIR}. Runs of this project use "
            f"them ahead of the workspace's ({workspace}), file by file, with the input database's rules (a file "
            "option takes only a plain file name; no server or licence settings; only parameter names in "
            f"FlexTool's list) until you trust them: read them, then tick {TRUST_PROJECT_SETTING} (or run "
            f"flextool-trust-workspace {project_path} in a terminal). Delete a file there to use the workspace's. "
            "A file copied into the workspace's solver_config, or into a folder named by --solver-config-dir or "
            "FLEXTOOL_SOLVER_CONFIG_DIR, is trusted there (a copy you make is your own edit): its file paths and "
            "server settings reach the solver, so read it first.")


def adopt_imported_solver_config(project_path: str | Path) -> list[str]:
    """Rename an earlier import's ``imported_solver_config/`` to ``solver_config/`` (its runs then use the
    shipped files), screened first as at import (:func:`settle_shipped_solver_config`, in
    ``imported_solver_config/``, which no run reads; unedited templates stay, runs skip them).  Only when
    ``solver_config/`` does not exist.  Returns the lines to log: what was done, one per held file; when both
    folders exist, one line saying ``imported_solver_config/`` is not read; nothing when there is no
    ``imported_solver_config/``.  When a file cannot be read or held, or the folder cannot be renamed, nothing is
    changed (the files held so far are renamed back) and one line says the project's runs keep using the
    workspace's solver options.
    """
    from flextool._solver_config_source import SOLVER_NAMES, is_unedited_template

    project_path = Path(project_path)
    imported = project_path / IMPORTED_SOLVER_CONFIG_DIR
    own = project_path / SOLVER_CONFIG_DIR
    name = project_path.name
    if not imported.is_dir():
        return []
    if own.exists():
        return [f"Project {name}: {IMPORTED_SOLVER_CONFIG_DIR}/ is not read; this project's runs use "
                f"{SOLVER_CONFIG_DIR}/ (move any file you need from it and delete {IMPORTED_SOLVER_CONFIG_DIR}/)."]
    keep = (f"{IMPORTED_SOLVER_CONFIG_DIR}/ is left as it is and this project's runs keep using the workspace's "
            "solver options.")
    try:
        held, _dropped = settle_shipped_solver_config(imported, drop_templates=False, replace_held=False)
    except OSError as exc:
        return [f"Project {name}: cannot check the solver option files in {imported} ({exc}); " + keep]
    from flextool._solver_config_source import forget_trusted_folder

    # The received files must not inherit a trust noted for this path (item 240 B3).
    forget_trusted_folder(project_path)
    try:
        _rename_with_retry(imported, own)
    except OSError as exc:
        for file_name in held:
            try:
                (imported / (file_name + HELD_SUFFIX)).rename(imported / file_name)
            except OSError:  # it stays held: never read by a run
                logger.warning("Could not rename %s back in %s", file_name + HELD_SUFFIX, imported)
        return [f"Project {name}: cannot rename {IMPORTED_SOLVER_CONFIG_DIR}/ to {SOLVER_CONFIG_DIR}/ ({exc}); "
                + keep]

    def used(solver: str) -> bool:
        path = own / f"{solver}.opt"
        try:
            return path.is_file() and not is_unedited_template(solver, path.read_bytes())
        except OSError:
            return False

    active = [f"{s}.opt" for s in SOLVER_NAMES if used(s)]
    if active:
        what = (f"now use its solver option files ({', '.join(active)}) ahead of the workspace's, with the input "
                f"database's rules until you trust them ({TRUST_PROJECT_SETTING}).")
    else:
        what = "keep using the workspace's solver options (it holds no edited option file that a run uses)."
    lines = [f"Project {name}: renamed {IMPORTED_SOLVER_CONFIG_DIR}/ to {SOLVER_CONFIG_DIR}/. This project's runs "
             + what]
    lines.extend(f"Project {name}: " + held_file_line(file_name, problems) for file_name, problems in held.items())
    return lines

