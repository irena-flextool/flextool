"""``flextool-extensions``: the database extensions of a FlexTool input database.

``list DB`` names the extensions FlexTool has and which of them the database has; ``add DB NAME...`` adds
extensions (and the ones they need) to a database at the current data version; ``new DB`` creates a database with
every extension, with ``--core-only`` none, or with ``--extensions NAME...`` a selection.
"""
from __future__ import annotations

import argparse
import sys

from flextool.run_input import refuse_nodal_file
from flextool.update_flextool.extensions import (
    ExtensionInstallError,
    add_extensions,
    add_selection_arguments,
    extension_names,
    read_installed_ro,
    selection_from_args,
    shipped_tags,
)


def build_parser() -> argparse.ArgumentParser:
    """The ``flextool-extensions`` command line."""
    parser = argparse.ArgumentParser(
        prog="flextool-extensions",
        description="List, add or choose the database extensions of a FlexTool input database.")
    sub = parser.add_subparsers(dest="command", required=True)
    listing = sub.add_parser("list", help="The extensions FlexTool has and which of them the database has.")
    listing.add_argument("database", help="Filepath of the database (.sqlite)")
    add = sub.add_parser("add", help="Add extensions (and the ones they need) to a database at the current data "
                                     "version.")
    add.add_argument("database", help="Filepath of the database (.sqlite)")
    add.add_argument("names", nargs="+", metavar="NAME", choices=extension_names(), help="Extensions to add")
    new = sub.add_parser("new", help="Create a new empty database (default: with every extension).")
    new.add_argument("database", help="Filepath of the new database (.sqlite); it must not exist")
    add_selection_arguments(new)
    return parser


def _list(database: str) -> int:
    import sqlite3

    from flextool.update_flextool.extensions import FIRST_VERSION
    from flextool.update_flextool.frozen import _connect_ro, read_db_version_ro, sqlite_path_from

    path = sqlite_path_from(database)
    if path is None or not path.is_file():
        print(f"No sqlite file at {database}", file=sys.stderr)
        return 1
    try:
        con = _connect_ro(path)
        try:
            installed = read_installed_ro(con)
        finally:
            con.close()
    except sqlite3.Error as exc:
        print(f"{path.name} cannot be read: {exc}", file=sys.stderr)
        return 1
    version = read_db_version_ro(path)
    if version is not None and version < FIRST_VERSION:
        print(f"{path.name} is at data version {version}: it has every extension (a database records its extensions "
              f"from data version {FIRST_VERSION} on).  Migrate it with flextool-migrate-database.")
        return 0
    tags = shipped_tags()
    for name in sorted(installed - set(extension_names())):
        print(f"[x] {name}: not an extension of this FlexTool (written by a newer FlexTool)")
    for name in extension_names():
        needs = f" (needs {', '.join(tags.dependencies[name])})" if tags.dependencies[name] else ""
        print(f"{'[x]' if name in installed else '[ ]'} {name}: {tags.titles[name]}{needs}")
    return 0


def _new(database: str, extensions) -> int:
    from pathlib import Path

    from flextool._resources import package_data_path
    from flextool.update_flextool.initialize_database import initialize_database

    if Path(database).exists():
        print(f"{database} exists; give the name of a new file.", file=sys.stderr)
        return 1
    try:
        initialize_database(str(package_data_path("schemas/spinedb_schema.json")), database, extensions=extensions)
    except ValueError as exc:      # not a .sqlite name, an unknown extension
        print(str(exc), file=sys.stderr)
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "new":
        return _new(args.database, selection_from_args(args))
    refuse_nodal_file(args.database)
    if args.command == "list":
        return _list(args.database)
    try:
        add_extensions(args.database, args.names)
    except ExtensionInstallError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
