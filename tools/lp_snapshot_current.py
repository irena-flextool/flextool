"""The "current" LP snapshot corpus of ``tools/lp_snapshot.py``: the most recent plain snapshot of every fixture.

Each ``snapshot --update-current`` installs the fixtures it ran into the corpus, so the corpus holds, per fixture,
the snapshot of the last run that included it.  Each fixture folder carries ``provenance.json``: the commit it was
taken at, whether the tree was dirty (and which LP paths were), the sha256 of the fixture's input (its JSON with its
patch applied, :func:`input_hash`) and the solver library versions.  ``compare --against-current`` and ``current`` read it back and say, per fixture, why a stored
entry may no longer be the LP of HEAD (:func:`staleness`), so a difference not caused by the change at hand is
traceable to the commit that caused it.

The record also names the checkout and the ``flextool`` package the worker imported (``checkout``, ``engine``): the
tool snapshots its own tree, and :func:`installable` refuses an entry built from another one.

Provenance is a file of its own, not part of ``manifest.json``: a Tier A compare compares the manifests byte for
byte, and a commit hash inside them would make every manifest differ.

Only the standard library is used; git runs as a subprocess in the repository given.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import importlib.metadata
import json
import os
import shutil
import subprocess
from pathlib import Path

#: Environment variable naming the corpus folder (overridden by ``--current-dir``).
CURRENT_ENV = "FLEXTOOL_LPSNAP_CURRENT"

PROVENANCE_FILE = "provenance.json"

#: Repository paths (POSIX, relative to the repo root) whose commits may change a fixture's LP: the engine and the
#: packages and modules outside it that shape its input or its solves (input derivation, timeline pieces, run and
#: solver options, decomposition, the Spine DB reader), the schema templates and migration that every fixture DB
#: goes through and ``json_to_db``.  The fixture patches (``tools/lp_snapshot_fixtures``) are not listed: a fixture's
#: own input is compared by its hash (:func:`input_hash`), so a patch commit marks only the fixtures whose input it
#: changed.  ``tools/lp_snapshot.py`` itself is not listed either: most of its commits change the CLI; a change to
#: its MPS writer re-seeds the corpus.
LP_PATHS = ("flextool/engine", "flextool/input_derivation", "flextool/timeline_pieces.py", "flextool/run_options.py",
            "flextool/_solver_option_rules.py", "flextool/decomposition", "flextool/spinedb_backend",
            "flextool/schemas", "flextool/update_flextool", "tests/db_utils.py")

#: Libraries whose version may change an LP (a later solve of a chain is built from an earlier solution).
LIBRARIES = ("polar-high", "highspy")

#: How many LP-path commit subjects a stale warning lists.
SHOW_COMMITS = 3


def default_current_dir() -> Path:
    """The corpus folder: ``$FLEXTOOL_LPSNAP_CURRENT`` or ``<FlexTool user cache folder>/lpsnap/current``."""
    value = os.environ.get(CURRENT_ENV, "").strip()
    if value:
        return Path(value)
    from flextool.user_dirs import user_cache_dir

    return user_cache_dir() / "lpsnap" / "current"


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=str(repo), capture_output=True, text=True, encoding="utf-8")


def head_commit(repo: Path) -> str:
    proc = _git(repo, "rev-parse", "HEAD")
    if proc.returncode != 0:
        raise RuntimeError(f"git rev-parse HEAD failed in {repo}: {proc.stderr.strip()}")
    return proc.stdout.strip()


def dirty_paths(repo: Path, paths: tuple[str, ...] = ()) -> list[str]:
    """Tracked files with uncommitted changes (staged or not), limited to *paths* when given."""
    proc = _git(repo, "status", "--porcelain", "--untracked-files=no", "--", *paths)
    if proc.returncode != 0:
        raise RuntimeError(f"git status failed in {repo}: {proc.stderr.strip()}")
    return sorted(line[3:] for line in proc.stdout.splitlines() if line.strip())


def input_hash(data: dict) -> str:
    """sha256 of a fixture's input: its JSON data with its patch applied, keys sorted (line ends and key order of the
    file do not count)."""
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode("utf-8")).hexdigest()


def library_versions() -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for lib in LIBRARIES:
        try:
            out[lib] = importlib.metadata.version(lib)
        except importlib.metadata.PackageNotFoundError:
            out[lib] = None
    return out


def tree_state(repo: Path) -> dict:
    """The repository part of a provenance record, taken once per snapshot run."""
    return {"commit": head_commit(repo), "checkout": str(repo.resolve()), "dirty": bool(dirty_paths(repo)),
            "dirty_lp_paths": dirty_paths(repo, LP_PATHS), "versions": library_versions()}


def provenance(state: dict, json_rel: str, scenario: str, patch: str, mode: str, *, input_sha256: str,
               engine: str) -> dict:
    """The provenance record of one fixture snapshotted in tree *state* and work-folder *mode*; *input_sha256* is
    the :func:`input_hash` of its patched JSON, *engine* the ``flextool`` package folder the worker imported."""
    return {**state, "engine": engine, "mode": mode, "fixture_json": json_rel, "scenario": scenario, "patch": patch,
            "fixture_input_sha256": input_sha256,
            "snapshot_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}


def write_provenance(fixture_dir: Path, record: dict) -> None:
    (fixture_dir / PROVENANCE_FILE).write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")


def read_provenance(fixture_dir: Path) -> dict | None:
    path = fixture_dir / PROVENANCE_FILE
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def recover(current: Path) -> None:
    """Put back every entry an install moved aside (``.old-<name>``) and then stopped before moving the new copy
    in: the old entry is still the entry."""
    if not current.is_dir():
        return
    for old in current.glob(".old-*"):
        dst = current / old.name[len(".old-"):]
        if old.is_dir() and not dst.exists():
            os.replace(old, dst)


def install(fixture_dir: Path, current: Path) -> None:
    """Replace ``current/<name>`` with a copy of *fixture_dir*.  The copy is made beside it first, so the entry is
    never a half-written folder: old -> ``.old-<name>``, copy -> ``<name>`` (``os.replace``), old deleted."""
    name = fixture_dir.name
    current.mkdir(parents=True, exist_ok=True)
    tmp, old, dst = current / f".tmp-{name}", current / f".old-{name}", current / name
    recover(current)
    for leftover in (tmp, old):
        if leftover.exists():
            shutil.rmtree(leftover)
    shutil.copytree(fixture_dir, tmp)
    if dst.exists():
        os.replace(dst, old)
    os.replace(tmp, dst)
    if old.exists():
        shutil.rmtree(old)


def installable(fixture_dir: Path) -> str:
    """Why *fixture_dir* cannot go into the corpus ("" = it can): only a complete plain snapshot with provenance
    is the reference LP of its commit."""
    record = read_provenance(fixture_dir)
    if record is None:
        return "no provenance.json"
    if record.get("mode") != "plain":
        return f"mode {record.get('mode')}, not plain"
    if not (fixture_dir / "manifest.json").is_file():
        return "no manifest.json (the run failed)"
    engine, checkout = record.get("engine"), record.get("checkout")
    if not engine or not checkout:
        return "no engine path in provenance.json (taken before the tool checked which flextool it imported)"
    if Path(engine) != Path(checkout) / "flextool":
        return f"built with the flextool of {engine}, not of the snapshotted checkout {checkout}"
    return ""


def is_older(fixture_dir: Path, entry_dir: Path) -> bool:
    """Whether the snapshot in *fixture_dir* was taken before the corpus entry *entry_dir* (installing it would put
    an older LP back)."""
    new, have = read_provenance(fixture_dir), read_provenance(entry_dir)
    return bool(new and have and new["snapshot_utc"] < have["snapshot_utc"])


def corpus_fixtures(current: Path) -> list[str]:
    """Fixture folders of the corpus (those with a ``manifest.json``), sorted."""
    if not current.is_dir():
        return []
    recover(current)
    return sorted(p.name for p in current.iterdir()
                  if p.is_dir() and not p.name.startswith(".") and (p / "manifest.json").is_file())


class StalenessChecker:
    """Why stored corpus entries may no longer be the LP of HEAD.  git answers are cached per stored commit (a
    corpus seeded by one run shares one commit)."""

    def __init__(self, repo: Path):
        self.repo = repo
        self.head = head_commit(repo)
        self.versions = library_versions()
        self._by_commit: dict[str, list[str]] = {}

    def _commit_warnings(self, commit: str) -> list[str]:
        if commit in self._by_commit:
            return self._by_commit[commit]
        out: list[str] = []
        if _git(self.repo, "cat-file", "-e", f"{commit}^{{commit}}").returncode != 0:
            out.append(f"stored commit {commit[:12]} is not in this repository")
        else:
            if _git(self.repo, "merge-base", "--is-ancestor", commit, self.head).returncode != 0:
                out.append(f"stored commit {commit[:12]} is not an ancestor of HEAD")
            log = _git(self.repo, "log", "--format=%h %s", f"{commit}..{self.head}", "--", *LP_PATHS)
            subjects = log.stdout.splitlines()
            if subjects:
                shown = "; ".join(subjects[:SHOW_COMMITS]) + ("; ..." if len(subjects) > SHOW_COMMITS else "")
                out.append(f"{len(subjects)} LP-path commit(s) since {commit[:12]}: {shown}")
        self._by_commit[commit] = out
        return out

    def warnings(self, record: dict | None, definition: tuple[str, str, str] | None = None,
                 input_sha256: str | None = None) -> list[str]:
        """Every reason the entry with provenance *record* may be stale (empty: it is the LP of HEAD, as far as
        provenance can tell).  *definition* is the fixture's ``(json, scenario, patch)`` in today's fixture set
        (``None``: the fixture is no longer in it), *input_sha256* the :func:`input_hash` of its input today."""
        if record is None:
            return ["no provenance.json (not installed by --update-current)"]
        out = list(self._commit_warnings(record["commit"]))
        stored = (record["fixture_json"], record["scenario"], record["patch"])
        if definition is None:
            out.append("fixture is no longer in the fixture set")
        elif definition != stored:
            out.append(f"fixture definition changed: {stored} at the snapshot, {definition} now")
        if record.get("dirty_lp_paths"):
            out.append("snapshotted with uncommitted LP-path changes: " + ", ".join(record["dirty_lp_paths"]))
        if not (self.repo / record["fixture_json"]).is_file():
            out.append(f"fixture JSON {record['fixture_json']} no longer exists")
        elif "fixture_input_sha256" not in record:
            out.append("no fixture input hash (taken before the tool recorded it): refresh the entry")
        elif input_sha256 is not None and input_sha256 != record["fixture_input_sha256"]:
            out.append(f"fixture input ({record['fixture_json']} with patch {record['patch']}) changed since the "
                       "snapshot")
        for lib, ver in (record.get("versions") or {}).items():
            if self.versions.get(lib) != ver:
                out.append(f"{lib} {ver} at the snapshot, {self.versions.get(lib)} now")
        return out
