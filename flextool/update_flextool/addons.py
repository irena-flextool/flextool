"""The add-ons of FlexTool: programs that an extra of the ``flextool`` package installs beside it, and that the user
can remove again.

One table (:data:`ADDONS`) and one way to change what is installed (:func:`run`): the command line
(``flextool-update --list / --add / --remove``) calls it, and the window's Update FlexTool dialog starts that command
as a job.  An add-on is installed through FlexTool's extra, never by its own name alone, so that pip keeps FlexTool's
limits; what a removal takes along comes from the metadata of the environment (``environment_packages.py``).
"""
from __future__ import annotations

import importlib.util
import json
import logging
import platform
import subprocess
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from flextool._child_python import command_line, pip_env, python_module_argv
from flextool.common_utils.sizes import format_size
from flextool.update_flextool import install_info
from flextool.update_flextool.environment_packages import (
    Package, PlanError, RemovalPlan, canonical, installed, installed_versions, removal_plan,
)
from flextool.update_flextool.open_programs import open_programs

logger = logging.getLogger(__name__)

#: The PyPI releases that :func:`newest_allowed` looks at, from the newest.
_RELEASES_TRIED = 30


@dataclass(frozen=True)
class Addon:
    """One add-on: its *key* on the command line, its *title*, the package (*distribution*) and the *extra* of FlexTool
    that installs it, the *programs* that run it (by their script or module), what it is for (*use*), what is missing
    *without* it, and why it cannot be installed (*unavailable*, ``None`` when it can)."""

    key: str
    title: str
    distribution: str
    extra: str
    programs: tuple[str, ...]
    use: str
    without: str
    unavailable: str | None = None


ADDONS: tuple[Addon, ...] = (
    Addon(
        "toolbox", "Spine Toolbox", "spinetoolbox", "toolbox", ("spinetoolbox", "spinetoolbox.main"),
        use="Edits .sqlite input sources and opens results.sqlite (Spine DB Editor), and runs FlexTool as a workflow.",
        without="Edit cannot open .sqlite input sources any more, nor can FlexTool open results.sqlite, until you "
                "install Spine Toolbox again.",
    ),
    Addon(
        "nodal-editor", "nodal-editor", "nodal-editor", "editor", ("nodal-editor",),
        use="Edits nodal-db files.", without="nodal-db files cannot be edited.",
        unavailable="not available for installation yet",
    ),
)


def addon(key: str) -> Addon:
    """The add-on called *key*; ``KeyError`` for a name that is not in the table."""
    return {a.key: a for a in ADDONS}[key]


@dataclass(frozen=True)
class AddonState:
    """An add-on as it is now: its installed *version* (``None``: not installed), why its box cannot be changed
    (*fixed*, ``None`` when it can), and the folder or address it was installed from, when that is not PyPI (*source*)."""

    addon: Addon
    version: str | None
    fixed: str | None = None
    source: str | None = None

    @property
    def bundled(self) -> bool:
        """Whether the add-on is there as a program of its own, outside FlexTool's packages."""
        return self.version is None and self.fixed == IN_BUNDLE


#: What the row of an add-on says when the Windows bundle brings it as a program of its own.
IN_BUNDLE = "part of the bundle"


def state_of(item: Addon) -> AddonState:
    """*item* as it is now in the Python environment that runs FlexTool."""
    dist = installed(item.distribution)
    if dist is None:
        fixed = IN_BUNDLE if item.key == "toolbox" and install_info.in_bundle() else item.unavailable or _no_pip()
        return AddonState(item, None, fixed)
    try:
        source = json.loads(dist.read_text("direct_url.json") or "{}").get("url")
    except (OSError, ValueError, AttributeError):
        source = None
    return AddonState(item, dist.version, _no_pip(), source)


def states() -> list[AddonState]:
    """The add-ons of the table as they are in the Python environment that runs FlexTool (another environment's, or a
    program found on PATH, is not seen)."""
    return [state_of(item) for item in ADDONS]


def _no_pip() -> str | None:
    """Why nothing can be changed in an environment without pip."""
    return None if importlib.util.find_spec("pip") else "cannot be changed here: this Python environment has no pip"


# ── Versions ──────────────────────────────────────────────────────────────────────────────────────────────────────


def _releases(data: dict | None) -> list:
    """The final releases in PyPI's answer that are not withdrawn and run on this Python, the newest first."""
    from packaging.specifiers import InvalidSpecifier, SpecifierSet
    from packaging.version import InvalidVersion, Version

    found = []
    for text, files in ((data or {}).get("releases") or {}).items():
        try:
            version = Version(text)
            runs = any(not f.get("yanked") and SpecifierSet(f.get("requires_python") or "").contains(
                platform.python_version(), prereleases=True) for f in files)
        except (InvalidVersion, InvalidSpecifier):
            continue
        if runs and not version.is_prerelease:
            found.append(version)
    return sorted(found, reverse=True)


def newest_allowed(item: Addon, timeout: float = 5.0) -> str | None:
    """The newest release of *item* on PyPI that FlexTool's own limits allow, or ``None`` when that is not known.

    A release is left out when one of its own requirements and FlexTool's for the same package have no version in
    common (Spine Toolbox 0.11 needs spinedb-api 0.37, FlexTool takes 0.36).  Performs network I/O.
    """
    if item.unavailable:
        return None
    try:
        from packaging.requirements import Requirement

        limits = {canonical(r.name): r.specifier for r in map(Requirement, install_info.flextool_requirements())
                  if r.marker is None or r.marker.evaluate({"extra": ""})}
        here, versions = installed_versions(), {}

        def fits(requirement: Requirement) -> bool:
            name = canonical(requirement.name)
            if not limits.get(name) or (requirement.marker and not requirement.marker.evaluate({"extra": ""})):
                return True                # FlexTool has no limit for it, or it is not for this computer
            if name in here and here[name] in requirement.specifier and here[name] in limits[name]:
                return True
            if name not in versions:
                versions[name] = _releases(install_info.pypi_data(name, timeout=timeout))
                if not versions[name]:
                    raise LookupError(f"PyPI gave no versions of {name}")
            return any(v in requirement.specifier and v in limits[name] for v in versions[name])

        for version in _releases(install_info.pypi_data(item.distribution, timeout=timeout))[:_RELEASES_TRIED]:
            data = install_info.pypi_data(item.distribution, str(version), timeout)
            if data is None:
                return None
            if all(fits(Requirement(text)) for text in data["info"].get("requires_dist") or ()):
                return str(version)
    except Exception:  # noqa: BLE001 - an answer that cannot be read: the version is not known
        logger.debug("The newest version of %s is not known", item.title, exc_info=True)
    return None


def newest(timeout: float = 5.0) -> dict[str, str]:
    """``{key: newest allowed version}`` of the add-ons for which PyPI tells.  Performs network I/O."""
    found = {item.key: newest_allowed(item, timeout) for item in ADDONS}
    return {key: version for key, version in found.items() if version}


def newer(state: AddonState, available: str | None) -> bool:
    """Whether *available* is newer than the installed version, and the add-on came from PyPI (a development copy
    from a folder is never replaced)."""
    if not available or not state.version or state.source or state.fixed:
        return False
    from packaging.version import InvalidVersion, Version

    try:
        return Version(available) > Version(state.version)
    except InvalidVersion:
        return False


# ── Commands ──────────────────────────────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Changes:
    """What the user chose: the keys of the add-ons to install or update, and of those to remove; with *keep_packages*
    the packages that only a removed one needed stay."""

    add: tuple[str, ...] = ()
    remove: tuple[str, ...] = ()
    keep_packages: bool = False

    def __bool__(self) -> bool:
        return bool(self.add or self.remove)

    def command(self) -> list[str]:
        """The ``flextool-update`` command that carries them out without asking."""
        words = ["--yes", *(["--keep-packages"] if self.keep_packages else [])]
        for option, keys in (("--remove", self.remove), ("--add", self.add)):
            for key in keys:
                words += [option, key]
        return python_module_argv("flextool.cli.cmd_update_flextool", *words)


def _installed_addons() -> list[AddonState]:
    return [s for s in states() if s.version and not s.addon.unavailable]


def install_command(item: Addon) -> list[str]:
    """pip's command that installs *item* through FlexTool's extra, or updates it as far as FlexTool's limits allow."""
    state = state_of(item)
    others = [s.addon.extra for s in _installed_addons() if s.addon is not item]
    target = install_info.install_target([*others, item.extra])
    # Its own name only beside the extra: then pip looks for a newer one, within the limits of both.
    update = state.version is not None and state.source is None
    return python_module_argv("pip", "install", *(["--upgrade"] if update else []), *target,
                              *([item.distribution] if update else []))


def repair_command() -> list[str]:
    """pip's command that puts back what FlexTool and its installed add-ons need."""
    return python_module_argv("pip", "install", *install_info.install_target([s.addon.extra for s in _installed_addons()]))


def update_steps():
    """The steps of Update FlexTool (``install_info.upgrade_steps``), the installed add-ons included."""
    present = _installed_addons()
    return install_info.upgrade_steps([s.addon.extra for s in present],
                                      [s.addon.distribution for s in present if s.source is None])


def plan_removal(item: Addon) -> RemovalPlan:
    """What a removal of *item* takes along (:func:`environment_packages.removal_plan`); ``PlanError`` when the
    packages of the environment do not tell."""
    return removal_plan(item.distribution, extra_of=("flextool", item.extra))


def open_now() -> list[str]:
    """What must be closed before pip may run: the programs of this environment that are open."""
    return open_programs({program: item.title for item in ADDONS for program in item.programs})


def toolbox_missing() -> tuple[str, str]:
    """What to do where Spine Toolbox is needed and not installed: a sentence, and the command (``""`` for none)."""
    item = addon("toolbox")
    if state_of(item).bundled:
        return ("In this bundle Spine Toolbox is a program of its own: start spinetoolbox.exe and open the database in its "
                "Spine DB Editor.", "")
    command = python_module_argv("flextool.cli.cmd_update_flextool", "--add", item.key)
    return "Install it in Update FlexTool… (tick Spine Toolbox and press Apply), or by hand with:", command_line(command)


# ── What is said ──────────────────────────────────────────────────────────────────────────────────────────────────


def package_text(package: Package) -> str:
    return f"{package.name} {package.version} ({format_size(package.size)})"


def total_text(packages: Sequence[Package]) -> str:
    """The count and the size of *packages*: ``14 packages, 690.0 MB``."""
    return f"{len(packages)} package{'' if len(packages) == 1 else 's'}, {format_size(sum(p.size for p in packages))}"


def blocked_text(item: Addon, plan: RemovalPlan) -> str:
    """Why *item* cannot be removed: the packages that stay and need it."""
    return (f"{item.title} cannot be removed, because other packages that stay need it: "
            f"{', '.join(plan.blocked_by)}. Remove those first if you do not use them.")


def result_lines(changes: Changes, before: Mapping[str, str], after: Mapping[str, str]) -> tuple[bool, list[str]]:
    """Whether all *changes* were made, and a sentence on each add-on, from the installed versions *before* and *after*."""
    done, lines = True, []
    for key in (*changes.remove, *changes.add):
        item = addon(key)
        name = canonical(item.distribution)
        old, new = before.get(name), after.get(name)
        if key in changes.remove:
            others = len([p for p in before if p not in after and p != name])
            along = f", with {others} other package{'' if others == 1 else 's'}" if others else ""
            lines.append(f"{item.title} was removed{along}." if new is None else
                         f"{item.title} was not removed: version {new} is still installed.")
            done = done and new is None
        elif new is None:
            lines.append(f"{item.title} was not installed.")
            done = False
        elif old is None:
            lines.append(f"{item.title} {new} was installed.")
        elif old != new:
            lines.append(f"{item.title} was updated from {old} to {new}.")
        else:
            lines.append(f"{item.title} is at version {new}, as before.")
    return done, lines


def restart_needed(before: Mapping[str, str], after: Mapping[str, str]) -> bool:
    """Whether a package that an open FlexTool may have loaded has another version now."""
    own = {"flextool", *(canonical(item.distribution) for item in ADDONS)}
    return any(name in after and after[name] != version for name, version in before.items() if name not in own)


# ── The run ───────────────────────────────────────────────────────────────────────────────────────────────────────


def _say(text: str = "") -> None:
    print(text, flush=True)             # pip writes to the same output


def _pip(argv: list[str]) -> bool:
    _say("\n$ " + command_line(argv))
    return subprocess.run(argv, env=pip_env()).returncode == 0


def _pip_problems() -> set[str]:
    """What ``pip check`` finds: the packages whose requirements are not met."""
    result = subprocess.run(python_module_argv("pip", "check"), env=pip_env(), capture_output=True, text=True,
                            encoding="utf-8", errors="replace")
    return set() if result.returncode == 0 else {line for line in result.stdout.splitlines() if line.strip()}


def _install(item: Addon) -> bool:
    ok = _pip(install_command(item))
    if install_info.in_bundle():        # pip may have written the clone's absolute path, also when it failed later
        from flextool.update_flextool.self_update import keep_bundle_relocatable

        keep_bundle_relocatable()
    return ok


def _remove(item: Addon, keep_packages: bool, agree: Callable[[], bool]) -> bool:
    try:
        plan = plan_removal(item)
    except PlanError as exc:
        _say(f"Nothing was removed: FlexTool cannot tell which packages go with {item.title}, because {exc}.")
        return False
    if plan.blocked_by:
        _say(blocked_text(item, plan))
        return False
    removed = plan.removed(keep_packages)
    _say(f"To remove: {total_text(removed)}")
    for package in removed:
        _say("  " + package_text(package))
    if plan.kept_as_asked and not keep_packages:
        _say(f"These stay, because they were installed by name: {', '.join(plan.kept_as_asked)}")
    return agree() and _pip(python_module_argv("pip", "uninstall", "-y", *(p.name for p in removed)))


def run(changes: Changes, agree: Callable[[], bool] = lambda: True) -> int:
    """Install and remove as *changes* says; the exit code (0: all done).  *agree* is asked before a removal.

    Nothing is changed while a program of this environment is open.  After each step ``pip check`` is compared with
    the one before it, and what was done is told from the installed versions, not from pip's words.  The first failure
    ends the run, with the command that repairs it.
    """
    for key in (*changes.add, *changes.remove):
        state = state_of(addon(key))
        if state.fixed:
            _say(f"{state.addon.title}: {state.fixed}.")
            return 1
    missing = [addon(key).title for key in changes.remove if state_of(addon(key)).version is None]
    if missing:
        _say(f"{', '.join(missing)}: not installed, so there is nothing to remove.")
        return 1
    blockers = open_now()
    if blockers:
        _say("Nothing was changed. Close these first, then try again: " + "; ".join(blockers) + ".")
        return 1
    for step in (*(Changes(add=(key,)) for key in changes.add), *(Changes(remove=(key,)) for key in changes.remove)):
        item = addon((*step.add, *step.remove)[0])
        command = install_command(item) if step.add else None
        before, problems = installed_versions(), _pip_problems()
        ok = _install(item) if step.add else _remove(item, changes.keep_packages, agree)
        after = installed_versions()
        new_problems = sorted(_pip_problems() - problems)
        done, lines = result_lines(step, before, after)
        _say()
        for line in lines:
            _say(line)
        if new_problems:
            _say("Packages that now miss something (pip check):")
            for line in new_problems:
                _say("  " + line)
        if not (ok and done) or new_problems:
            if before != after or command or new_problems:
                _say("To repair it, run:\n  " + command_line(command or repair_command()))
            return 1
    return 0
