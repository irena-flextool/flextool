"""Canonical FlexTool databases stored as JSON in the package.

Each entry in :data:`CANONICAL_DATABASES` pairs a JSON resource — the
source of truth, shipped inside ``flextool/schemas/canonical_databases/``
in the wheel — with the on-disk ``.sqlite`` path it materialises into
relative to the user's current working directory.

The user-facing workflow is one of:

``python -m flextool.update_flextool.canonical_databases materialize``
    Recreate any missing ``.sqlite`` files from the bundled JSON sources,
    and rebuild one whose data version or schema is not this FlexTool's
    (the old file is kept as a ``.bak``).  Idempotent for files that are
    current.  Called automatically by
    :func:`flextool.update_flextool.update_flextool` and by
    ``tests/conftest.py`` so users and CI always have ``.sqlite`` files
    to point Spine Toolbox at.

``python -m flextool.update_flextool.canonical_databases migrate-all``
    Round-trip every canonical JSON through
    ``initialize_database -> migrate_database -> export_database`` and
    replace its schema sections with those of ``spinedb_schema.json``.
    Run from a source checkout (editable install) whenever
    ``FLEXTOOL_DB_VERSION`` is bumped; commit the resulting JSON diffs
    alongside the migration step.  See ``CONTRIBUTING.md``.

``python -m flextool.update_flextool.canonical_databases verify``
    Check that every committed canonical JSON is byte-stable through
    the current schema.  Intended for CI: exits non-zero with a per-file
    diff summary when any committed JSON has drifted from what the
    current migration chain would produce.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

from flextool._resources import package_data_path
from flextool.update_flextool.db_migration import migrate_repository_database
from flextool.update_flextool.export_database import dump_canonical_json, export_database
from flextool.update_flextool.fixture_schema import sync_schema_sections
from flextool.update_flextool.initialize_database import initialize_database


# ``json_name`` is resolved against the bundled
# ``flextool/schemas/canonical_databases/`` directory via
# ``importlib.resources``.  ``sqlite_path`` is interpreted relative to
# the user's current working directory — Spine Toolbox project files and
# scenario references still see the same layout they always have.
@dataclass(frozen=True)
class CanonicalDatabase:
    json_name: str
    sqlite_path: str


CANONICAL_DATABASES: tuple[CanonicalDatabase, ...] = (
    CanonicalDatabase("templates_examples.json", "templates/examples.sqlite"),
    CanonicalDatabase("templates_time_settings_only.json", "templates/time_settings_only.sqlite"),
    CanonicalDatabase("howto_aggregate_output.json", "how to example databases/aggregate_output.sqlite"),
    CanonicalDatabase("howto_connections.json", "how to example databases/connections.sqlite"),
    CanonicalDatabase("howto_demand.json", "how to example databases/Demand.sqlite"),
    CanonicalDatabase("howto_demand_response.json", "how to example databases/demand_response.sqlite"),
    CanonicalDatabase("howto_hydro_reservoir.json", "how to example databases/hydro_reservoir.sqlite"),
    CanonicalDatabase("howto_hydro_reservoir_with_pump.json", "how to example databases/hydro_reservoir_with_pump.sqlite"),
    CanonicalDatabase("howto_non_sync_and_curtailment.json", "how to example databases/non_sync_and_curtailment.sqlite"),
    CanonicalDatabase("howto_ramp_and_start_up.json", "how to example databases/ramp_and_start_up.sqlite"),
    CanonicalDatabase("howto_stochastics.json", "how to example databases/stochastics.sqlite"),
)


def _json_source(db: CanonicalDatabase) -> Path:
    return package_data_path(f"schemas/canonical_databases/{db.json_name}")


def _stale_version(sqlite_abs: Path) -> int | None:
    """The FlexTool data version of a materialized file that is not this FlexTool's, else ``None``.

    Stale: a data version older than this FlexTool's; a newer one (a newer FlexTool upgraded the file, which this
    FlexTool cannot run); and at the current version, entity classes, definitions or list members other than the
    schema's with core and its installed extensions (``db_migration.head.schema_differs_ro``: a file left by an earlier build of the release) or a
    superseded shipped default and description pair (``db_migration.head._head_defaults_stale_ro``, the test the
    refresh uses).  Read read-only.  A frozen file, or one whose version, schema or marker cannot be read, is never
    stale: it is left as it is.
    """
    from flextool.update_flextool import FLEXTOOL_DB_VERSION
    from flextool.update_flextool.db_migration.head import _head_defaults_stale_ro, schema_differs_ro
    from flextool.update_flextool.frozen import FrozenCheckError, read_db_version_ro, read_frozen

    version = read_db_version_ro(sqlite_abs)
    if version is None:
        return None
    if version == FLEXTOOL_DB_VERSION and not (schema_differs_ro(sqlite_abs) or _head_defaults_stale_ro(sqlite_abs)):
        return None
    try:
        if read_frozen(sqlite_abs) is not None:
            return None
    except FrozenCheckError:
        return None
    return version


def _build(json_abs: Path, sqlite_abs: Path, *, verbose: bool = True) -> None:
    """Build *sqlite_abs* from *json_abs* next to it and move it in place in one step.

    Parallel callers (pytest-xdist workers) each build their own file, so none of them reads a half-written one.
    """
    staging = sqlite_abs.with_name(f".{sqlite_abs.stem}.{os.getpid()}.staging.sqlite")
    staging.unlink(missing_ok=True)
    try:
        initialize_database(str(json_abs), str(staging), verbose=verbose)
        os.replace(staging, sqlite_abs)
    finally:
        staging.unlink(missing_ok=True)


def rebuild_if_stale(json_abs: Path, sqlite_abs: Path, *, verbose: bool = True) -> bool:
    """Rebuild the FlexTool-owned *sqlite_abs* from *json_abs* when it is not this FlexTool's.

    Stale is :func:`_stale_version`: an older or newer data version, or the current one with another schema; a frozen
    file, or one whose version cannot be read, is left as it is.  The old file, edits included, is kept as
    ``<name>.v<version>.bak`` (an existing backup of that version is not overwritten).  Returns whether it rebuilt.
    The rebuild is printed with *verbose*, else logged as a warning (the user learns where the old file went).
    """
    old_version = _stale_version(sqlite_abs)
    if old_version is None:
        return False
    backup = sqlite_abs.with_name(f"{sqlite_abs.name}.v{old_version}.bak")
    if not backup.exists():
        staging = backup.with_name(f".{backup.name}.{os.getpid()}")
        shutil.copy2(sqlite_abs, staging)
        os.replace(staging, backup)
    _build(json_abs, sqlite_abs, verbose=verbose)
    message = f"Rebuilt {sqlite_abs.name} (data version {old_version}) from {json_abs.name}; old file: {backup.name}"
    if verbose:
        print(message)
    else:
        logging.warning(message)
    return True


def materialize(overwrite: bool = False, *, verbose: bool = True) -> None:
    """Create every canonical SQLite from its JSON source.

    With ``overwrite=False`` (the default), an existing ``.sqlite`` file
    at the current FlexTool data version and with the current schema is
    left untouched — preserves user edits.  One at an older or newer
    version, or at the current one with another schema (left by an earlier
    build of the release), is rebuilt from the JSON, which ``migrate-all``
    keeps current (:func:`rebuild_if_stale`); the old file, edits
    included, is kept as ``<name>.v<version>.bak``.  A frozen file is
    never replaced.
    Pass ``overwrite=True`` to force a refresh (used by the migrate-all
    command and by callers that need a guaranteed-current SQLite).

    Destination paths are interpreted relative to the current working
    directory; the canonical JSON sources are read from the installed
    ``flextool`` package via :mod:`importlib.resources`.  *verbose* prints each database made (as
    :func:`rebuild_if_stale`).
    """
    for db in CANONICAL_DATABASES:
        json_abs = _json_source(db)
        sqlite_abs = Path.cwd() / db.sqlite_path
        if not json_abs.is_file():
            print(f"!! canonical JSON missing in package: {db.json_name}")
            continue
        if sqlite_abs.exists() and not overwrite:
            rebuild_if_stale(json_abs, sqlite_abs, verbose=verbose)
            continue
        if sqlite_abs.exists():
            sqlite_abs.unlink()
        sqlite_abs.parent.mkdir(parents=True, exist_ok=True)
        initialize_database(str(json_abs), str(sqlite_abs), verbose=verbose)


def migrate_canonical(json_abs: Path, out_path: Path | None = None) -> None:
    """Migrate one canonical JSON and replace its schema sections with the schema's.

    ``initialize_database -> migrate (markers dropped) -> export_database``,
    then :func:`~flextool.update_flextool.fixture_schema.sync_schema_sections`
    in the decoded format.  Writes to ``out_path`` (default: over
    ``json_abs``).
    """
    out_path = out_path if out_path is not None else json_abs
    with tempfile.TemporaryDirectory() as tmp:
        staging = os.path.join(tmp, "staging.sqlite")
        exported = Path(tmp) / "exported.json"
        initialize_database(str(json_abs), staging)
        migrate_repository_database(staging)
        export_database(staging, str(exported))
        with open(exported, encoding="utf-8") as f:
            data = json.load(f)
    dump_canonical_json(sync_schema_sections(data, "decoded"), out_path)


def migrate_all() -> None:
    """Migrate every canonical JSON and sync its schema sections with the schema.

    For each entry:

    1. Materialise the bundled JSON into a throwaway ``.sqlite``.
    2. Run :func:`migrate_database` against it — walks
       ``model.version`` up to :data:`FLEXTOOL_DB_VERSION`.
    3. Re-export the migrated ``.sqlite``, replace its schema sections
       with the schema's, and write it over the bundled JSON file.

    Requires an editable install: the JSON files are written back to the
    on-disk package source, which only exists for ``pip install -e .``
    checkouts.  Wheel installs (``site-packages/``) are read-only and
    will fail here — that's intentional; only the maintainer running
    a schema bump should be regenerating canonical JSONs.
    """
    for db in CANONICAL_DATABASES:
        json_abs = _json_source(db)
        if not json_abs.is_file():
            print(f"!! canonical JSON missing in package: {db.json_name}")
            continue
        migrate_canonical(json_abs)
        print(f"migrated canonical JSON: {db.json_name}")


def _summarise_diff(committed: Path, regenerated: Path) -> str:
    """Return a short human-readable summary of which top-level sections
    differ between two canonical JSONs.

    Used by ``verify`` to surface drift without flooding the CI log.
    Mirrors :func:`flextool.update_flextool.test_fixtures._summarise_diff`.
    """
    with open(committed, encoding="utf-8") as f:
        a = json.load(f)
    with open(regenerated, encoding="utf-8") as f:
        b = json.load(f)
    keys = sorted(set(a) | set(b))
    lines = []
    for key in keys:
        av = a.get(key)
        bv = b.get(key)
        if av == bv:
            continue
        la = len(av) if isinstance(av, list) else "?"
        lb = len(bv) if isinstance(bv, list) else "?"
        lines.append(f"  {key}: committed={la} regenerated={lb}")
    return "\n".join(lines) if lines else "  (no top-level section differs — check value-level)"


def _compare(json_abs: Path, regenerated: Path, name: str) -> bool:
    with open(json_abs, encoding="utf-8") as f:
        committed_text = f.read()
    with open(regenerated, encoding="utf-8") as f:
        regenerated_text = f.read()
    if committed_text == regenerated_text:
        print(f"ok: {name}")
        return True
    print(f"DRIFT: {name}")
    print(_summarise_diff(json_abs, regenerated))
    return False


def _report(mismatches: int) -> int:
    if mismatches:
        print(
            f"\n{mismatches} canonical JSON(s) out of sync with current schema. "
            "Run `python -m flextool.update_flextool.canonical_databases migrate-all`."
        )
    return mismatches


def verify_all() -> int:
    """Verify that every committed canonical JSON is byte-stable through migrate + schema sync.

    Runs :func:`migrate_canonical` into a temp file for each
    ``CANONICAL_DATABASES`` entry and compares it to the committed source.
    Returns 0 when every file is stable, or the number of drifted files (a
    JSON whose data does not fit the schema counts as drifted).

    Mirrors :func:`flextool.update_flextool.test_fixtures.verify_all`.
    """
    mismatches = 0
    for db in CANONICAL_DATABASES:
        json_abs = _json_source(db)
        if not json_abs.is_file():
            print(f"!! canonical JSON missing in package: {db.json_name}")
            mismatches += 1
            continue
        with tempfile.TemporaryDirectory() as tmp:
            regenerated = Path(tmp) / db.json_name
            try:
                migrate_canonical(json_abs, regenerated)
            except ValueError as exc:
                mismatches += 1
                print(f"DRIFT: {db.json_name}\n  {exc}")
                continue
            if not _compare(json_abs, regenerated, db.json_name):
                mismatches += 1
    return _report(mismatches)


def _seed_from_cwd_sqlites() -> None:
    """One-time: populate JSONs from the SQLites currently in the tree.

    Reads each ``CanonicalDatabase.sqlite_path`` (CWD-relative) and
    exports it back over the package-bundled JSON source.  Only useful
    in a source checkout where the JSON files live on disk and can be
    written.
    """
    for db in CANONICAL_DATABASES:
        sqlite_abs = Path.cwd() / db.sqlite_path
        json_abs = _json_source(db)
        if not sqlite_abs.exists():
            print(f"!! cannot seed {db.json_name}: source SQLite missing at {db.sqlite_path}")
            continue
        json_abs.parent.mkdir(parents=True, exist_ok=True)
        export_database(str(sqlite_abs), str(json_abs))
        print(f"seeded {db.json_name} from {db.sqlite_path}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("materialize", help="Create missing .sqlite files from JSON")
    sub.add_parser(
        "materialize-force", help="Recreate every canonical .sqlite from JSON"
    )
    sub.add_parser(
        "migrate-all", help="Round-trip every JSON through the current schema"
    )
    sub.add_parser(
        "verify",
        help="Check every canonical JSON is byte-stable through the current schema",
    )
    sub.add_parser(
        "seed",
        help="One-time: export every CWD .sqlite to its canonical JSON",
    )
    args = parser.parse_args(argv)

    if args.cmd == "materialize":
        materialize(overwrite=False)
    elif args.cmd == "materialize-force":
        materialize(overwrite=True)
    elif args.cmd == "migrate-all":
        migrate_all()
    elif args.cmd == "verify":
        return verify_all()
    elif args.cmd == "seed":
        _seed_from_cwd_sqlites()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
