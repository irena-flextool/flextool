"""``flextool-flatten-storages``: convert old storages (``node_is_the_storage`` with one connection, or with a
charging and / or a discharging unit) into built-in ``round_trip`` / ``separate`` storages.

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

PROG = "flextool-flatten-storages"
EXIT_OK, EXIT_ERROR = 0, 1


def _conversion(text: str) -> tuple[str, float]:
    name, sep, value = text.rpartition("=")
    try:
        if not sep or not name:
            raise ValueError
        number = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r}: give STORAGE=c, c a number (node units per storage unit)")
    return name, number


def _rename(text: str) -> tuple[str, str]:
    old, sep, new = text.partition("=")
    if not sep or not old:
        raise argparse.ArgumentTypeError(f"{text!r}: give OLD=NEW (a storage's name and its new name)")
    return old, new


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog=PROG, description="Convert node_is_the_storage storages that one connection, or a charging and / or a "
        "discharging unit, charge from one node into built-in round_trip / separate storages on that node. The "
        "database is never changed: a converted copy and a report are written next to it.")
    p.add_argument("database", type=Path, help="the FlexTool database (.sqlite)")
    p.add_argument("--output", type=Path, help="the converted copy (default: <stem>_flattened.sqlite next to the "
                   "database); never overwritten")
    p.add_argument("--storages", help="convert only these storages (comma-separated names)")
    p.add_argument("--unit-conversion", action="append", type=_conversion, default=[], metavar="STORAGE=c",
                   help="the conversion of a separate storage in another unit than its node (node units per storage "
                   "unit, e.g. 0.0333 MWh/kg); the report gives the valid range")
    p.add_argument("--rename", action="append", type=_rename, default=[], metavar="OLD=NEW",
                   help="give converted storage OLD the name NEW in the copy (repeatable); after the upgrade from "
                   "FlexTool 4.7 a storage has its old storage node's name")
    p.add_argument("--dry-run", action="store_true", help="write only the report")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    from flextool.update_flextool.flatten_storages import NewerDatabaseError, flatten_database, report_paths

    source = args.database
    output = args.output or source.with_name(source.stem + "_flattened.sqlite")
    storages = [s.strip() for s in args.storages.split(",") if s.strip()] if args.storages else None
    renames = dict(args.rename)
    if len(renames) != len(args.rename):
        print(f"{PROG}: --rename names a storage more than once", file=sys.stderr)
        return EXIT_ERROR
    try:
        result = flatten_database(source, output, storages=storages, conversions=dict(args.unit_conversion),
                                  renames=renames, dry_run=args.dry_run)
    except (FileExistsError, NewerDatabaseError, ValueError, OSError) as exc:
        print(f"{PROG}: {exc}", file=sys.stderr)
        return EXIT_ERROR
    print(result.report_text(), end="")
    print(f"report: {report_paths(output.resolve())[0]}")
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
