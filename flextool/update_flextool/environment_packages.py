"""The packages of the Python environment FlexTool runs in, and which of them only one package needs.

Removing an add-on (``addons.py``) also removes the packages that nothing else needs.  They are found from the metadata
of the installed packages (:func:`removal_plan`), never from a list: in doubt a package stays.
"""
from __future__ import annotations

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


@dataclass(frozen=True)
class RemovalPlan:
    """What goes when one package is removed.

    *dependents* need the package themselves, so they go with it in any case; *only_needed_by_it* are the packages that
    nothing else needs, which the user may keep.  *kept_as_asked* would go too, but were installed by name.  With
    *blocked_by* (packages that stay and need the package) it cannot be removed.
    """

    package: Package
    dependents: list[Package] = field(default_factory=list)
    only_needed_by_it: list[Package] = field(default_factory=list)
    kept_as_asked: list[str] = field(default_factory=list)
    blocked_by: list[str] = field(default_factory=list)

    def removed(self, keep_packages: bool) -> list[Package]:
        """The packages that go, the package itself first (a removal that stops in the middle leaves nothing that
        needs a package which is gone)."""
        return [self.package, *self.dependents, *([] if keep_packages else self.only_needed_by_it)]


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


def _distributions() -> Iterable[_im.Distribution]:
    importlib.invalidate_caches()
    return _im.distributions()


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


def _outside_environment(dist: _im.Distribution) -> bool:
    """Whether the package lies outside the virtual environment FlexTool runs in (pip does not remove it)."""
    if sys.prefix == sys.base_prefix:
        return False
    return not Path(str(dist.locate_file(""))).resolve().is_relative_to(Path(sys.prefix).resolve())


def size_of(dist: _im.Distribution) -> int:
    """The bytes of the package's files (0 when it has no list of them)."""
    total = 0
    for file in dist.files or ():
        try:
            total += os.stat(dist.locate_file(file)).st_size
        except OSError:
            continue
    return total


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
        for dist in _distributions():
            name = _name(dist)
            if not name:
                where = getattr(dist, "_path", None)
                raise PlanError(f"the data of an installed package cannot be read ({where or 'unknown folder'})")
            key = canonical(name)
            if key in self.dists:
                continue                       # the first on sys.path is the one that is used
            self.dists[key] = dist
            try:
                self._requirements[key] = [Requirement(text) for text in dist.requires or ()]
            except InvalidRequirement as exc:
                raise PlanError(f"the requirements of {name} cannot be read ({exc})") from exc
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


def removal_plan(name: str, *, extra_of: tuple[str, str]) -> RemovalPlan:
    """What goes with the installed package *name*, which the extra ``(package, extra)`` *extra_of* installs.

    Candidates are the packages that *name* requires, on all levels.  Of these stay: every package that an installed
    one outside the candidates needs (an extra counts when all it requires is installed; *extra_of* does not count),
    :data:`ALWAYS_STAY`, those installed by name, those that pip or uv did not install or that lie outside this
    environment, and all that these need.

    Raises:
        PlanError: the metadata of the environment does not tell.
    """
    graph = _Graph()
    key, (owner, own_extra) = canonical(name), (canonical(extra_of[0]), canonical(extra_of[1]))
    for needed, title in ((key, name), (owner, extra_of[0])):
        if needed not in graph.dists:
            raise PlanError(f"{title} is not among the installed packages of {sys.prefix}")
    candidates = graph.closure([(key, "")]) - {key, owner}

    def nodes(package: str) -> list[_Node]:
        """*package*, with its installed extras when nothing else brings it (then nothing else says which it has)."""
        extras: set[str] = set()
        if package == owner or asked_for(graph.dists[package]) or not graph.required_by[package]:
            extras = graph.installed_extras(package) - ({own_extra} if package == owner else set())
        return [(package, ""), *((package, extra) for extra in sorted(extras))]

    firm = [p for p in graph.dists if p != key and (
        p not in candidates or p in ALWAYS_STAY or not _by_pip(graph.dists[p]) or _outside_environment(graph.dists[p]))]
    asked = [p for p in candidates if p not in firm and asked_for(graph.dists[p])]
    stays_anyway = graph.closure((n for p in firm for n in nodes(p)), stop=key)
    stays = stays_anyway | graph.closure((n for p in asked for n in nodes(p)), stop=key)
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
        package(key), packages(dependents), packages(gone - dependents),
        kept_as_asked=titles(p for p in asked if p not in stays_anyway),
        blocked_by=titles(p for p in stays - {key} if any(key == k for n in nodes(p) for k, _ in graph.needs(n))),
    )
