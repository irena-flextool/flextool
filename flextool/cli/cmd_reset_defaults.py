"""``flextool-reset-defaults``: set the changed defaults of a database back to FlexTool's, and give their values to the
entities that relied on them.

A run stops when a default in the database is not FlexTool's; this command puts such a database right, in place.  It keeps
a backup and writes a report beside the file (``flextool.update_flextool.reset_defaults``).

====  ==========================================================================
0     the defaults were set back, or they are FlexTool's already
1     refused (another data version, W-0490, no database) or failed
2     refused: the database is frozen
====  ==========================================================================

In every case but the first the database is unchanged.  :func:`reset_command` builds the command line that the GUI copies.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from flextool._child_python import database_command
from flextool.run_input import refuse_nodal_file

MODULE = "flextool.cli.cmd_reset_defaults"
PROG = "flextool-reset-defaults"
EXIT_OK, EXIT_ERROR = 0, 1


def reset_command(db_path: str | Path, *, python: str | None = None, shell: str | None = None) -> str:
    """The command that runs this tool on *db_path* (:func:`~flextool._child_python.database_command`)."""
    return database_command(MODULE, db_path, python=python, shell=shell)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=PROG, description="Set the changed parameter defaults of a FlexTool database back to FlexTool's, and give "
        "their values to the entities that relied on them. The database is changed in place; a backup and a report are "
        "written beside it.")
    parser.add_argument("database", help="the .sqlite file")
    return parser


def _count(n: int, one: str, many: str) -> str:
    return f"{n} {one if n == 1 else many}"


def summary(path: Path, outcome) -> list[str]:
    """The lines for the console."""
    resets = outcome.staged.resets
    # The entity alternatives of a class are "settings", the others values.
    values = [w for r in resets if r.difference.parameter is not None for w in r.written]
    settings = [w for r in resets if r.difference.parameter is None for w in r.written]
    parts = [_count(len(values), "value", "values")] if values or not settings else []
    if settings:
        parts.append(_count(len(settings), "entity alternative", "entity alternatives"))
    alternatives = sorted({alternative for _byname, alternative in values + settings})
    where = f", in alternative{'s' if len(alternatives) > 1 else ''} {', '.join(alternatives)}" if alternatives else ""
    written = f"{' and '.join(parts)} written{where}." if alternatives else "Nothing written on entities."
    lost = sum(len(r.lost) for r in resets)
    left = sum(len(r.left_out) for r in resets) - lost
    return [
        f"{_count(len(resets), 'default', 'defaults')} of {path.name} set back to FlexTool's.",
        written + ("  Results can change: see the report." if outcome.staged.can_change else "  Results do not change."),
        *([f"{_count(left, 'value', 'values')} not written, because {'it' if left == 1 else 'they'} cannot be used: see the "
           "report."] if left else []),
        *([f"{_count(lost, 'value', 'values')} not written although some scenarios had {'it' if lost == 1 else 'them'}: they "
           "now have FlexTool's default, see the report."] if lost else []),
        f"Report: {outcome.report}",
        f"Backup: {outcome.backup}"]


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    refuse_nodal_file(args.database)
    from flextool.cli._console import tolerant_console_encoding
    from flextool.engine.input._solve_state import FlexToolConfigError
    from flextool.update_flextool.database_copy import DatabaseCopyError
    from flextool.update_flextool.frozen import sqlite_path_from
    from flextool.update_flextool.migrate_before_run import EXIT_FROZEN
    from flextool.update_flextool.reset_defaults import ResetRefused, reset_database

    tolerant_console_encoding()  # an entity name outside a cp1252 pipe's code page must not stop the command
    path = sqlite_path_from(args.database)
    try:
        if path is None:
            raise ResetRefused(f"{args.database} is not a local database file.")
        outcome = reset_database(path)
    except ResetRefused as exc:
        print(exc, file=sys.stderr)
        return EXIT_FROZEN if exc.frozen else EXIT_ERROR
    except (DatabaseCopyError, FlexToolConfigError) as exc:      # their messages are whole sentences
        print(exc, file=sys.stderr)
        return EXIT_ERROR
    except (Exception, KeyboardInterrupt) as exc:
        reason = "interrupted" if isinstance(exc, KeyboardInterrupt) else f"{type(exc).__name__}: {exc}".splitlines()[0]
        after = " ".join(getattr(exc, "__notes__", ())) or "The database is unchanged."
        print(f"{PROG}: {reason}. {after}", file=sys.stderr)
        return EXIT_ERROR
    if outcome is None:
        print(f"{path.name} has FlexTool's defaults: nothing to reset.")
        return EXIT_OK
    print("\n".join(summary(path, outcome)))
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
