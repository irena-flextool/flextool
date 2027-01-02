"""``flextool-flatten-storages``: convert old storages (``node_is_the_storage`` with one connection, or with a
charging and / or a discharging unit of one flow capacity) into built-in storages.

The tool never changes the database it is given: it writes a converted copy (default ``<stem>_flattened.sqlite``
next to it) and a report beside the copy (``.flatten_storages.txt``, and ``.flatten_storages.json`` for tools).
The rules are in :mod:`flextool.update_flextool.flatten_storages` and ``docs/reference/storages.md``.

====  ==========================================================================================================
0     copy written; nothing to convert (no copy); dry run
1     an error: the output exists, the input is not a FlexTool database or was made by a newer FlexTool, or a
      ``--rename`` is not valid
2     usage error (argparse)
====  ==========================================================================================================
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from flextool.run_input import refuse_nodal_file

PROG = "flextool-flatten-storages"
EXIT_OK, EXIT_ERROR = 0, 1


def _rename(text: str) -> tuple[str, str]:
    old, sep, new = text.partition("=")
    if not sep or not old:
        raise argparse.ArgumentTypeError(f"{text!r}: give OLD=NEW (a storage's name and its new name)")
    return old, new


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog=PROG, description="Convert node_is_the_storage storages that one connection, or a charging and / or a "
        "discharging unit of one flow capacity, charge from one node into built-in storages on that node. The "
        "database is never changed: a converted copy and a report are written next to it.")
    p.add_argument("database", type=Path, help="the FlexTool database (.sqlite)")
    p.add_argument("--output", type=Path, help="the converted copy (default: <stem>_flattened.sqlite next to the "
                   "database); never overwritten")
    p.add_argument("--storages", help="convert only these storages (comma-separated names)")
    p.add_argument("--rename", action="append", type=_rename, default=[], metavar="OLD=NEW",
                   help="give converted storage OLD the name NEW in the copy (repeatable); after the upgrade from "
                   "FlexTool 4.7 a storage has its old storage node's name")
    p.add_argument("--dry-run", action="store_true", help="write only the report")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    refuse_nodal_file(args.database)
    from flextool.update_flextool.flatten_storages import NewerDatabaseError, flatten_database, report_paths

    source = args.database
    output = args.output or source.with_name(source.stem + "_flattened.sqlite")
    storages = [s.strip() for s in args.storages.split(",") if s.strip()] if args.storages else None
    renames = dict(args.rename)
    if len(renames) != len(args.rename):
        print(f"{PROG}: --rename names a storage more than once", file=sys.stderr)
        return EXIT_ERROR
    try:
        result = flatten_database(source, output, storages=storages, renames=renames, dry_run=args.dry_run)
    except (FileExistsError, NewerDatabaseError, ValueError, OSError) as exc:
        print(f"{PROG}: {exc}", file=sys.stderr)
        return EXIT_ERROR
    print(result.report_text(), end="")
    print(f"report: {report_paths(output.resolve())[0]}")
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
