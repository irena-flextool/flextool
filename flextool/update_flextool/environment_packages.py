"""The packages of the Python environment FlexTool runs in, and which of them only one package needs.

Removing an add-on (``addons.py``) also removes the packages that nothing else needs.  They are found from the metadata
of the installed packages (:func:`removal_plan`), never from a list: in doubt a package stays.
"""
from __future__ import annotations

import csv
import importlib
import importlib.metadata as _im
import os
import re
import sys
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

#: Packages that no removal takes along, whoever needs them: FlexTool's database library, and what installs packages.
ALWAYS_STAY = frozenset({"spinedb-api", "pip", "setuptools", "wheel"})
#: The installers whose packages ``pip uninstall`` may remove (a conda or system package stays).
_PIP_LIKE = frozenset({"pip", "uv"})


class PlanError(Exception):
    """The list of packages to remove cannot be made; the message says why."""


def canonical(name: str) -> str:
    """*name* as packages are compared: ``Spine_Engine`` and ``spine-engine`` are one package."""
    return re.sub(r"[-_.]+", "-", name).lower()


@dataclass(frozen=True)
class Package:
    """One installed package: its *name* as its metadata spells it, its *version* and the *size* of its files."""

    name: str
    version: str
    size: int = 0


#: Why a package that the add-on needs stays, in the order in which it is told (:attr:`RemovalPlan.stay`).
BY_NAME = "installed by name"
SHARES_FILES = "shares files with a package that stays"
OF_AN_EXTRA = "FlexTool can use it"
NOT_BY_PIP = "not installed by pip in this environment"
IN_DOUBT = "its data does not tell"
REASONS = (BY_NAME, SHARES_FILES, OF_AN_EXTRA, NOT_BY_PIP, IN_DOUBT)


@dataclass(frozen=True)
class RemovalPlan:
    """What goes when one package is removed.

    *package* is ``None`` when it is gone already and only the rest of an earlier removal is left.  *dependents* need
    the package themselves, so they go with it in any case; *only_needed_by_it* are the packages that nothing else
    needs, which the user may keep.  *stay* gives ``{reason: names}`` (:data:`REASONS`) of the packages that would go
    too but for that reason, *needed_elsewhere* counts those that FlexTool or another package needs.  With *blocked_by*
    (packages that stay and need the package) it cannot be removed.  *unsure* says why the list could not be made:
    then no package but the add-on and its dependents goes.
    """

    package: Package | None
    dependents: list[Package] = field(default_factory=list)
    only_needed_by_it: list[Package] = field(default_factory=list)
    stay: dict[str, list[str]] = field(default_factory=dict)
    needed_elsewhere: int = 0
    blocked_by: list[str] = field(default_factory=list)
    unsure: str | None = None

    @property
    def first(self) -> list[Package]:
        """The package itself and those that need it: they go before the others, so that a removal that stops in the
        middle leaves nothing that needs a package which is gone."""
        return [*([self.package] if self.package else []), *self.dependents]

    def removed(self, keep_packages: bool) -> list[Package]:
        """The packages that go, in their order."""
        return [*self.first, *([] if keep_packages else self.only_needed_by_it)]


def installed(name: str) -> _im.Distribution | None:
    """The installed package *name* as it is now, ``None`` without it."""
    return next((d for d in _distributions() if canonical(_name(d) or "") == canonical(name)), None)


def installed_versions() -> dict[str, str]:
    """``{package: version}`` of the environment as it is now (also after a pip that another process ran)."""
    found: dict[str, str] = {}
    for dist in _distributions():
        name = _name(dist)
        if name:
            found.setdefault(canonical(name), dist.version)
    return found


def _search_path() -> list[str]:
    return sys.path


def _distributions() -> Iterable[_im.Distribution]:
    """The installed packages, as pip sees them: without the folders ``~...`` that a stopped pip leaves behind."""
    importlib.invalidate_caches()
    for dist in _im.distributions(path=_search_path()):
        if not Path(str(getattr(dist, "_path", ""))).name.startswith("~"):
            yield dist


def leftovers() -> list[Path]:
    """The folders that a stopped pip left beside the packages of this environment.  pip moves what it replaces or
    removes to a name that starts with ``~``, and deletes it at its end."""
    found: set[Path] = set()
    for folder in map(Path, _search_path()):
        if folder.name not in ("site-packages", "dist-packages") or _is_outside(folder):
            continue
        try:
            found.update(p for p in folder.iterdir() if p.name.startswith("~") and p.is_dir() and not p.is_symlink())
        except OSError:
            continue
    return sorted(found)


def _name(dist: _im.Distribution) -> str | None:
    try:
        return dist.metadata.get("Name")
    except Exception:  # noqa: BLE001 - a folder without readable metadata: no name
        return None


def _text(dist: _im.Distribution, file_name: str) -> str | None:
    try:
        return dist.read_text(file_name)
    except (OSError, UnicodeDecodeError):
        return None


def asked_for(dist: _im.Distribution) -> bool:
    """Whether the package was installed by its own name, not because another one needs it (pip and uv then write an
    empty file ``REQUESTED``)."""
    return _text(dist, "REQUESTED") is not None


def _by_pip(dist: _im.Distribution) -> bool:
    return (_text(dist, "INSTALLER") or "").strip().lower() in _PIP_LIKE


def _is_outside(folder: Path) -> bool:
    return sys.prefix != sys.base_prefix and not folder.resolve().is_relative_to(Path(sys.prefix).resolve())


def outside_environment(dist: _im.Distribution) -> bool:
    """Whether the package lies outside the virtual environment FlexTool runs in (pip does not remove it)."""
    return _is_outside(Path(str(dist.locate_file(""))))


def _files(dist: _im.Distribution) -> set[str] | None:
    """The files of the package, without compiled ones; ``None`` when it has no list of them (pip cannot remove it)."""
    try:
        record = _text(dist, "RECORD")
        names = [row[0] for row in csv.reader(record.splitlines()) if row] if record else [str(f) for f in dist.files or ()]
    except Exception:  # noqa: BLE001 - a damaged list
        return None
    root = os.path.normcase(os.path.join(os.path.abspath(str(dist.locate_file(""))), ""))
    return {root + os.path.normcase(name) for name in names if "__pycache__" not in name} or None


def size_of(dist: _im.Distribution) -> int:
    """The bytes of the package's files (0 when it has no list of them)."""
    total = 0
    for file in dist.files or ():
        try:
            total += os.stat(dist.locate_file(file)).st_size
        except OSError:
            continue
    return total


@dataclass(frozen=True)
class _OldRequirement:
    """A requirement in a form that is no longer allowed (``pytz>=2011k``): its name still tells what is needed."""

    name: str
    extras: frozenset[str]
    marker: None = None


def _old_requirement(text: str) -> _OldRequirement | None:
    found = re.match(r"\s*([A-Za-z0-9](?:[\w.-]*[A-Za-z0-9])?)\s*(?:\[([^\]]*)\])?\s*(?:$|[<>=!~;@(])", text)
    return found and _OldRequirement(found[1], frozenset(e.strip() for e in (found[2] or "").split(",") if e.strip()))


#: A package with one of its extras (``""``: the package itself).
_Node = tuple[str, str]


class _Graph:
    """Who needs whom among the installed packages, extras included."""

    def __init__(self) -> None:
        try:
            from packaging.requirements import InvalidRequirement, Requirement
        except ImportError as exc:
            raise PlanError("the Python package 'packaging', which reads the requirements, is missing") from exc
        self.dists: dict[str, _im.Distribution] = {}
        self._requirements: dict[str, list] = {}
        #: Why the list of packages cannot be relied on, and the packages that an old requirement names.
        self.unsure: str | None = None
        self.in_doubt: set[str] = set()
        for dist in _distributions():
            name = _name(dist)
            if not name:
                where = getattr(dist, "_path", None)
                self.unsure = f"the data of an installed package cannot be read ({where or 'unknown folder'})"
                continue
            key = canonical(name)
            if key in self.dists:
                continue                       # the first on sys.path is the one that is used
            self.dists[key] = dist
            requirements = self._requirements[key] = []
            for text in dist.requires or ():
                try:
                    requirements.append(Requirement(text))
                except InvalidRequirement:
                    old = _old_requirement(text)
                    if old is None:
                        self.unsure = f"a requirement of {name} cannot be read ({text})"
                    else:
                        requirements.append(old)
                        self.in_doubt.add(canonical(old.name))
        self._needs: dict[_Node, set[_Node]] = {}
        #: The installed packages that require a package directly (without their extras).
        self.required_by: dict[str, set[str]] = {key: set() for key in self.dists}
        for key in self.dists:
            for other, _extra in self.needs((key, "")):
                if other != key:
                    self.required_by[other].add(key)

    def needs(self, node: _Node) -> set[_Node]:
        """The installed packages that *node* requires on this computer; of an extra only what the extra adds."""
        if node in self._needs:
            return self._needs[node]
        key, extra = node
        found = self._needs[node] = set()
        for requirement in self._extra_requirements(key, extra) if extra else self._base_requirements(key):
            other = canonical(requirement.name)
            if other in self.dists:
                found.add((other, ""))
                found |= {(other, canonical(e)) for e in requirement.extras}
        return found

    def _base_requirements(self, key: str) -> list:
        return [r for r in self._requirements[key] if r.marker is None or r.marker.evaluate({"extra": ""})]

    def _extra_requirements(self, key: str, extra: str) -> list:
        return [r for r in self._requirements[key] if r.marker is not None
                and not r.marker.evaluate({"extra": ""}) and r.marker.evaluate({"extra": extra})]

    def installed_extras(self, key: str) -> set[str]:
        """The extras of *key* whose requirements are all installed: nothing records which extras were asked for."""
        extras = {canonical(e) for e in self.dists[key].metadata.get_all("Provides-Extra") or ()}
        complete: set[str] = set()
        for extra in extras:
            requirements = self._extra_requirements(key, extra)
            # An extra that names the package's own extras (``all = ["pkg[a,b]"]``) adds nothing beyond them.
            if requirements and all(canonical(r.name) in self.dists for r in requirements):
                complete.add(extra)
        return complete

    def closure(self, start: Iterable[_Node], stop: str = "") -> set[str]:
        """The packages reached from *start* by what each needs, *start* included (cycles end); not what only the
        package *stop* leads to."""
        seen: set[_Node] = set()
        todo = list(start)
        while todo:
            node = todo.pop()
            if node in seen:
                continue
            seen.add(node)
            if node[0] != stop:
                todo += self.needs(node) - seen
        return {key for key, _extra in seen}


def needed_by(names: Iterable[str]) -> set[str]:
    """The installed packages among *names* and all that they need, by their canonical names."""
    graph = _Graph()
    return graph.closure([(key, "") for key in map(canonical, names) if key in graph.dists])


def removal_plan(name: str, *, extra_of: tuple[str, str], rest: Iterable[str] = ()) -> RemovalPlan:
    """What goes with the package *name*, which the extra ``(package, extra)`` *extra_of* installs.

    Candidates are the packages that *name* requires, on all levels; when it is gone already, the packages *rest* that
    an earlier change left.  Of these stay: every package that an installed one outside the candidates needs (an extra
    counts when all it requires is installed), what any other extra of the package *extra_of* names,
    :data:`ALWAYS_STAY`, those installed by name, those that pip or uv did not install or that lie outside this
    environment, those with unclear data, and all that these need.  A package that shares a file with one that stays
    stays too, since a removal takes the file from both (*name* itself is exempt).

    Raises:
        PlanError: the metadata of the environment does not tell.
    """
    graph = _Graph()
    key, (owner, own_extra) = canonical(name), (canonical(extra_of[0]), canonical(extra_of[1]))
    left = {canonical(p) for p in rest} & graph.dists.keys() if key not in graph.dists else set()
    for needed, title in ((key, name), (owner, extra_of[0])):
        if needed not in graph.dists and not (needed == key and left):
            raise PlanError(f"{title} is not among the installed packages of {sys.prefix}")
    candidates = (left or graph.closure([(key, "")])) - {key, owner}

    def nodes(package: str) -> list[_Node]:
        """*package*, with its installed extras when nothing else brings it (then nothing else says which it has)."""
        extras: set[str] = set()
        if package == owner:
            extras = {canonical(e) for e in graph.dists[owner].metadata.get_all("Provides-Extra") or ()} - {own_extra}
        elif asked_for(graph.dists[package]) or not graph.required_by[package]:
            extras = graph.installed_extras(package)
        return [(package, ""), *((package, extra) for extra in sorted(extras))]

    def reached(packages: Iterable[str]) -> set[str]:
        return graph.closure((n for p in packages for n in nodes(p)), stop=key)

    elsewhere = graph.closure(
        (n for p in graph.dists if p != key and (p not in candidates or p in ALWAYS_STAY)
         for n in ([(p, "")] if p == owner else nodes(p))), stop=key)
    files = {p: _files(graph.dists[p]) for p in candidates - elsewhere}
    why: dict[str, str] = {}
    for p in sorted(candidates - elsewhere):
        dist = graph.dists[p]
        if asked_for(dist):
            why[p] = BY_NAME
        elif not _by_pip(dist) or outside_environment(dist):
            why[p] = NOT_BY_PIP
        elif p in graph.in_doubt or files[p] is None:
            why[p] = IN_DOUBT
    of_extras = reached([owner]) & candidates - elsewhere
    why |= dict.fromkeys(of_extras - why.keys(), OF_AN_EXTRA)
    stays = elsewhere | reached(why)
    owned = {file for p in graph.dists.keys() - candidates - {key} | candidates & elsewhere
             for file in _files(graph.dists[p]) or ()} if candidates - stays else set()
    counted: set[str] = set()
    while True:
        for p in (stays & files.keys()) - counted:
            owned |= files[p] or set()
            counted.add(p)
        sharing = {p for p in candidates - stays if files[p] and not owned.isdisjoint(files[p])}
        if not sharing:
            break
        why |= dict.fromkeys(sharing, SHARES_FILES)
        stays |= reached(sharing)
    gone = candidates - stays

    def package(p: str, *, size: bool = True) -> Package:
        dist = graph.dists[p]
        return Package(_name(dist) or p, dist.version, size_of(dist) if size else 0)

    def titles(keys: Iterable[str]) -> list[str]:
        return sorted((package(p, size=False).name for p in keys), key=str.lower)

    def packages(keys: Iterable[str]) -> list[Package]:
        return sorted((package(p) for p in keys), key=lambda p: p.name.lower())

    dependents = {p for p in gone if key in graph.closure([(p, "")])}
    return RemovalPlan(
        package(key) if key in graph.dists else None, packages(dependents),
        [] if graph.unsure else packages(gone - dependents),
        stay={reason: titles(p for p in why if why[p] == reason) for reason in REASONS if reason in why.values()},
        needed_elsewhere=len(candidates & stays - why.keys()),
        blocked_by=titles(p for p in stays - {key} if any(key == k for n in nodes(p) for k, _ in graph.needs(n))),
        unsure=graph.unsure,
    )
