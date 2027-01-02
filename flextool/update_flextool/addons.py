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
import re
import shutil
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from flextool._atomic_write import write_text_atomic
from flextool._child_python import command_line, pip_env, python_module_argv
from flextool.common_utils.sizes import format_size
from flextool.update_flextool import install_info
from flextool.update_flextool.environment_packages import (
    BY_NAME, Package, PlanError, RemovalPlan, canonical, installed, installed_versions, leftovers, needed_by,
    outside_environment, removal_plan,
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
    (*fixed*, ``None`` when it can), and the folder or address it was installed from, when that is not PyPI (*source*).
    *rest* counts the packages that a change which did not finish left without the add-on."""

    addon: Addon
    version: str | None
    fixed: str | None = None
    source: str | None = None
    rest: int = 0

    @property
    def bundled(self) -> bool:
        """Whether the add-on is there as a program of its own, outside FlexTool's packages."""
        return self.version is None and self.fixed == IN_BUNDLE


#: What the row of an add-on says when the Windows bundle brings it as a program of its own.
IN_BUNDLE = "part of the bundle"
#: What it says when Python finds the add-on, but pip cannot change it from here.
OUTSIDE = "installed outside this environment"


def state_of(item: Addon) -> AddonState:
    """*item* as it is now in the Python environment that runs FlexTool."""
    dist = installed(item.distribution)
    if dist is None:
        fixed = IN_BUNDLE if item.key == "toolbox" and install_info.in_bundle() else item.unavailable or _no_pip()
        return AddonState(item, None, fixed, rest=len(_rest(item)))
    try:
        source = json.loads(dist.read_text("direct_url.json") or "{}").get("url")
    except (OSError, ValueError, AttributeError):
        source = None
    return AddonState(item, dist.version, OUTSIDE if outside_environment(dist) else _no_pip(), source)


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
    the packages that only a removed one needed stay.  *clean_up* deletes what a stopped pip left
    (:func:`environment_packages.leftovers`).  With *even_if_open* open programs do not stop the change."""

    add: tuple[str, ...] = ()
    remove: tuple[str, ...] = ()
    keep_packages: bool = False
    clean_up: bool = False
    even_if_open: bool = False

    def __bool__(self) -> bool:
        return bool(self.add or self.remove or self.clean_up)

    def command(self, *, ask: bool = False) -> list[str]:
        """The ``flextool-update`` command that carries them out; without *ask* it does not ask."""
        words = [word for word, on in (("--yes", not ask), ("--even-if-open", self.even_if_open),
                                       ("--keep-packages", self.keep_packages), ("--clean-up", self.clean_up)) if on]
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
    packages of the environment do not tell.  When the add-on is gone already, what an unfinished change left."""
    return removal_plan(item.distribution, extra_of=("flextool", item.extra), rest=_rest(item))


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


# ── An unfinished change ──────────────────────────────────────────────────────────────────────────────────────────


def _record_file() -> Path:
    return Path(sys.prefix) / "flextool_addon_change.json"


def _records() -> dict[str, dict[str, list[str]]]:
    try:
        records = json.loads(_record_file().read_text(encoding="utf-8"))
        return {key: {kind: list(map(str, names)) for kind, names in entry.items()} for key, entry in records.items()}
    except (OSError, ValueError, AttributeError, TypeError):
        return {}


def _record(item: Addon, entry: dict[str, list[str]] | None) -> None:
    """Keep what a second attempt must know of the change of *item* that starts now, in a file of the environment: a
    stop in the middle can end this program too.  ``rest``: the packages to remove; ``stay``: those that an install
    found, so that what it added is known.  ``None``: nothing is left to do."""
    records = _records()
    if records.get(item.key) == entry:
        return
    records.pop(item.key, None)
    if entry is not None:
        records[item.key] = entry
    try:
        if records:
            write_text_atomic(_record_file(), json.dumps(records, indent=1))
        else:
            _record_file().unlink(missing_ok=True)
    except OSError as exc:
        logger.warning("FlexTool could not note the state of the change in %s: %s", _record_file(), exc)


def _rest(item: Addon) -> list[str]:
    """The installed packages that an unfinished change of *item* left, when *item* itself is not installed."""
    entry = _records().get(item.key)
    here = installed_versions() if entry else {}
    if not entry or canonical(item.distribution) in here:
        return []
    return [name for name in here if name in entry.get("rest", ()) or ("stay" in entry and name not in entry["stay"])]


def settle(item: Addon) -> None:
    """After a change of *item* that ended or was stopped: keep only what is left to remove, by name."""
    rest = _rest(item)
    _record(item, {"rest": rest} if rest else None)


def _going(item: Addon) -> set[str]:
    try:
        return {canonical(p.name) for p in plan_removal(item).removed(keep_packages=False)}
    except PlanError:
        return set()


# ── What is said ──────────────────────────────────────────────────────────────────────────────────────────────────


def package_text(package: Package) -> str:
    return f"{package.name} {package.version} ({format_size(package.size)})"


def total_text(packages: Sequence[Package]) -> str:
    """The count and the size of *packages*: ``14 packages, 690.0 MB``."""
    return f"{len(packages)} package{'' if len(packages) == 1 else 's'}, {format_size(sum(p.size for p in packages))}"


def stay_text(plan: RemovalPlan) -> str:
    """One sentence on what stays of the packages that the add-on needs, and why (``""``: nothing does)."""
    parts = [f"{', '.join(names)} ({reason})" for reason, names in plan.stay.items()]
    if plan.needed_elsewhere:
        count = plan.needed_elsewhere
        parts.append(f"{count} package{'' if count == 1 else 's'} that FlexTool or other installed packages need")
    return f"These stay: {'; '.join(parts)}." if parts else ""


#: What pip's records cannot tell, said where packages are listed for removal.
NOT_KNOWN = (f"\"{BY_NAME[0].upper()}{BY_NAME[1:]}\" is what pip has noted. pip notes nothing when the package was there already, and FlexTool cannot "
             "know what you use in your own scripts or notebooks (ipykernel, for example): keep the packages if in doubt.")


def unsure_text(plan: RemovalPlan) -> str:
    return (f"Only the add-on itself can be removed, and the other packages stay, because {plan.unsure}."
            if plan.unsure else "")


def leftovers_text(folders: Sequence[Path]) -> str:
    """That pip was stopped in the middle, and what it left."""
    return ("pip was stopped here while it changed packages, and left folders that are no installed packages: "
            + ", ".join(str(folder) for folder in folders) + ".")


def clean_up_command() -> list[str]:
    return Changes(clean_up=True).command(ask=True)


def next_command(changes: Changes, before: Mapping[str, str], after: Mapping[str, str]) -> list[str]:
    """The command that goes on after a change that failed or was stopped."""
    for item in map(addon, changes.add):
        name = canonical(item.distribution)
        if name not in after or after[name] == before.get(name):
            return install_command(item)
    if changes.remove or changes.clean_up:
        if leftovers():
            return clean_up_command()
        open_ = tuple(key for key in changes.remove
                      if canonical(addon(key).distribution) in after or _rest(addon(key)))
        if open_:
            return Changes(remove=open_, keep_packages=changes.keep_packages).command(ask=True)
    return repair_command()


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
            along = f", with {others} other package{'' if others == 1 else 's'}" if others and old else ""
            rest = len(_rest(item))
            if new is not None:
                lines.append(f"{item.title} was not removed: version {new} is still installed.")
            elif old is not None:
                lines.append(f"{item.title} was removed{along}.")
            elif others:
                lines.append(f"{others} package{'' if others == 1 else 's'} of an unfinished change of {item.title} "
                             f"{'was' if others == 1 else 'were'} removed.")
            if rest:
                lines.append(f"{rest} package{'' if rest == 1 else 's'} that {item.title} needed "
                             f"{'is' if rest == 1 else 'are'} still there.")
            done = done and new is None and not rest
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


class _Stopped(Exception):
    """Ctrl+C came while pip ran; pip has ended."""


class _StoppedAtQuestion(KeyboardInterrupt):
    """Ctrl+C came at the question of a step, which has changed nothing yet."""


def _ask(agree: Callable[[], bool]) -> bool:
    try:
        return agree()
    except KeyboardInterrupt:
        raise _StoppedAtQuestion from None


def _end_of(process: subprocess.Popen) -> int:
    """The exit code of *process* when it ends.  Waits in short steps: while a library such as polars has its own
    handler for Ctrl+C (and on Windows always), one long wait would notice it only after the process has ended."""
    while True:
        try:
            return process.wait(timeout=1)
        except subprocess.TimeoutExpired:
            continue


def _pip(argv: list[str]) -> bool:
    """Run pip and wait for it, also after Ctrl+C: pip gets it too and then puts its files in order."""
    _say("\n$ " + command_line(argv))
    process = subprocess.Popen(argv, env=pip_env())
    try:
        return _end_of(process) == 0
    except KeyboardInterrupt:
        _say("\nStopping: waiting for pip to end (Ctrl+C again ends it at once, and can leave half a package).")
        try:
            _end_of(process)
        except KeyboardInterrupt:
            process.kill()
            process.wait()
        raise _Stopped from None


def _pip_problems() -> dict[tuple[str, str], str]:
    """What ``pip check`` finds, ``{(package, what it requires): pip's line}``.  A line holds versions, which change
    without a change of the problem."""
    result = subprocess.run(python_module_argv("pip", "check"), env=pip_env(), capture_output=True, text=True,
                            encoding="utf-8", errors="replace")
    return {} if result.returncode == 0 else problems_in(result.stdout)


def problems_in(text: str) -> dict[tuple[str, str], str]:
    found = {}
    for line in filter(None, map(str.strip, text.splitlines())):
        words = re.match(r"(\S+) \S+ (?:requires|has requirement) ([\w.-]+)", line)
        key = (canonical(words[1]), canonical(words[2])) if words else (canonical(line.split()[0]), "")
        found[key] = line
    return found


#: The heading of the conflicts that do not concern FlexTool; the window looks for it in the job's output.
OTHERS_PROBLEMS = "Other packages in this environment now have a conflict (FlexTool does not need them):"


def others_problems(output: str) -> list[str]:
    """The lines under :data:`OTHERS_PROBLEMS` in the *output* of :func:`run`."""
    _head, _found, tail = output.partition(OTHERS_PROBLEMS + "\n")
    lines = []
    for line in tail.splitlines():
        if not line.startswith("  "):
            break
        lines.append(line.strip())
    return lines


def _tell_problems(new: Mapping[tuple[str, str], str]) -> bool:
    """Name the *new* problems; whether one concerns FlexTool, its add-ons or what they need."""
    if not new:
        return False
    names = ["flextool", *(item.distribution for item in ADDONS)]
    try:
        own = needed_by(names) | {"flextool"}
    except PlanError:
        own = set(map(canonical, names))
    ours = sorted(line for (package, _needs), line in new.items() if package in own)
    others = sorted(set(new.values()) - set(ours))
    for heading, lines in (("Packages that FlexTool needs now miss something (pip check):", ours), (OTHERS_PROBLEMS, others)):
        if lines:
            _say("\n".join([heading, *("  " + line for line in lines)]))
    return bool(ours)


def _install(item: Addon) -> bool:
    going = _going(item) if installed(item.distribution) else set(_rest(item))
    _record(item, {"stay": sorted(installed_versions().keys() - going)})
    try:
        return _pip(install_command(item))
    finally:
        if install_info.in_bundle():    # pip may have written the clone's absolute path, also when it failed later
            from flextool.update_flextool.self_update import keep_bundle_relocatable

            keep_bundle_relocatable()


def _remove(item: Addon, keep_packages: bool, agree: Callable[[], bool]) -> bool:
    folders = leftovers()
    if folders:
        _say(f"Nothing was removed. {leftovers_text(folders)}")
        return False
    try:
        plan = plan_removal(item)
    except PlanError as exc:
        _say(f"Nothing was removed: FlexTool cannot tell which packages go with {item.title}, because {exc}.")
        return False
    if plan.blocked_by:
        _say(blocked_text(item, plan))
        return False
    removed = plan.removed(keep_packages)
    if not removed:
        _record(item, None)
        _say(f"{item.title} is not installed, and nothing of it is left to remove. {stay_text(plan)}".rstrip())
        return True
    _say(f"To remove: {total_text(removed)}")
    for package in removed:
        _say("  " + package_text(package))
    if plan.unsure:
        _say(unsure_text(plan))
    elif not keep_packages:
        _say("\n".join(filter(None, (stay_text(plan), NOT_KNOWN if plan.only_needed_by_it else ""))))
    if not _ask(agree):
        return False
    _record(item, {"rest": [canonical(p.name) for p in removed if p is not plan.package]})
    # The add-on by itself: when pip does not remove it, the packages that it needs stay.
    for group in (plan.first, removed[len(plan.first):]):
        if group and not _pip(python_module_argv("pip", "uninstall", "-y", *(p.name for p in group))):
            return False
        if any(installed(p.name) for p in group):
            return False
    return True


def _clean_up(agree: Callable[[], bool]) -> bool:
    """Delete what a stopped pip left, and bring back what FlexTool misses."""
    folders = leftovers()
    _say("These folders are what a stopped pip left, and are deleted:" if folders else "There is nothing to clean up.")
    for folder in folders:
        _say(f"  {folder}")
    if folders and not _ask(agree):
        return False
    for folder in folders:
        try:
            shutil.rmtree(folder)
        except OSError as exc:
            _say(f"{folder} cannot be deleted: {exc}")
    try:
        own = needed_by(["flextool", *(s.addon.distribution for s in _installed_addons())])
    except PlanError:                   # a package that reads the requirements is among the missing ones
        own = set()
    if "flextool" not in own or any(package in own for package, _needs in _pip_problems()):
        _say("FlexTool misses packages, so they are installed again.")
        return _pip(repair_command()) and not leftovers()
    return not leftovers()


def run(changes: Changes, agree: Callable[[], bool] = lambda: True) -> int:
    """Install, remove and clean up as *changes* says; the exit code (0: all done).  *agree* is asked before anything
    is deleted; Ctrl+C there goes on to the caller as ``KeyboardInterrupt``.

    Nothing is changed while a program of this environment is open, unless *changes* says so.  After each step ``pip
    check`` is compared with the one before it, and what was done is told from the installed versions, not from pip's
    words.  The first failure or stop ends the run, with the command that goes on.  A conflict between packages that
    FlexTool does not need is named and is no failure.
    """
    for item in map(addon, (*changes.add, *changes.remove)):
        state = state_of(item)
        why = item.unavailable if item.key in changes.add and item.unavailable else state.fixed
        if why:
            _say(f"{item.title}: {why}.")
            return 1
        if item.key in changes.remove and state.version is None and not state.rest:
            _say(f"{item.title}: not installed, so there is nothing to remove.")
            return 1
    blockers = [] if changes.even_if_open else open_now()
    if blockers:
        _say("Nothing was changed. Close these first, then try again: " + "; ".join(blockers) + ".\n"
             "If that is not possible, --even-if-open goes on all the same: an open program can then stop working, and on "
             "Windows pip can fail in the middle.")
        return 1
    if changes.clean_up and not _step(Changes(clean_up=True), agree):
        return 1
    steps = (*(Changes(add=(key,)) for key in changes.add),
             *(Changes(remove=(key,), keep_packages=changes.keep_packages) for key in changes.remove))
    return 0 if all(_step(step, agree) for step in steps) else 1


def _step(step: Changes, agree: Callable[[], bool]) -> bool:
    """Carry out one change and say what was done; whether all went well."""
    before, problems = installed_versions(), _pip_problems()
    stopped = ok = False
    try:
        ok = (_clean_up(agree) if step.clean_up else _install(addon(step.add[0])) if step.add else
              _remove(addon(step.remove[0]), step.keep_packages, agree))
    except _StoppedAtQuestion:          # nothing to finish or to compare
        raise
    except (_Stopped, KeyboardInterrupt):
        stopped = True
    for item in map(addon, (*step.add, *step.remove)):
        settle(item)
    after = installed_versions()
    # What is still to be removed after a stop misses what has gone already: that is said below, by its number.
    unfinished = {name for key in step.remove for name in _rest(addon(key))}
    failed = _tell_problems({key: line for key, line in _pip_problems().items()
                             if key not in problems and key[0] not in unfinished})
    done, lines = result_lines(step, before, after)
    if stopped or lines:
        _say("\n".join(["", *(["Stopped."] if stopped else []), *lines]))
    folders = leftovers()
    if folders and not (step.remove and before == after):
        _say(leftovers_text(folders))
    if ok and done and not failed:
        if folders:
            _say("They do no harm. To delete them, run:\n  " + command_line(clean_up_command()))
        return True
    if before != after or folders or step.add or failed or stopped:
        _say("To go on, run:\n  " + command_line(next_command(step, before, after)))
    return False
