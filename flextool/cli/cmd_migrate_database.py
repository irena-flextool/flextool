"""``flextool-migrate-database``: migrate a FlexTool input database to the current version.

A frozen database (``flextool-freeze``) is not migrated in place: the command exits with code 2 unless it is given
``--copy-to PATH`` (migrate a copy; the original stays byte-identical) or ``--allow-migrate-frozen`` (migrate the
frozen file itself; its marker is kept with the new version).  ``--new-database`` is for a database a program has
just built from another file (FlexTool's window imports a workbook into one, then runs this command so that the
migration's notes reach its job log): no safety copy and no kept copy of the old version; a failure leaves it half
migrated, to be built again.  Each step is printed as it starts.
"""
import argparse
import sys

from spinedb_api import SpineDBAPIError

from flextool._errors import InputInUseError
from flextool._file_lock import FileLockError
from flextool.run_input import refuse_nodal_file
from flextool.update_flextool.data_version import DataVersionError
from flextool.update_flextool.db_handle import database_url
from flextool.update_flextool.db_migration import migrate_database
from flextool.update_flextool.frozen import FrozenDatabaseError, migrate_copy, read_frozen, sqlite_path_from
from flextool.update_flextool.migrate_before_run import EXIT_FROZEN
from flextool.update_flextool.migration_backup import MigrationBackupError, MigrationRestoreError


def build_parser() -> argparse.ArgumentParser:
    """The ``flextool-migrate-database`` command line."""
    parser = argparse.ArgumentParser(
        prog="flextool-migrate-database",
        description="Migrate a FlexTool input database to the current FlexTool data version.",
    )
    parser.add_argument('filepath', help="Filepath of the database, absolute or relative to the current folder")
    frozen = parser.add_mutually_exclusive_group()
    frozen.add_argument('--copy-to', metavar='PATH',
                        help="Copy the database to PATH and migrate the copy; the original is not changed. "
                             "For a frozen database (the copy is not frozen and records what it was migrated from).")
    frozen.add_argument('--allow-migrate-frozen', action='store_true',
                        help="Migrate a frozen database in place; its frozen marker is kept with the new version.")
    frozen.add_argument('--new-database', action='store_true',
                        help="The database was just built from another file (an import): migrate it without a "
                             "safety copy and keep no copy of the old version. A failure leaves it half migrated.")
    return parser


def _print_step(current: int, target: int, step: int) -> None:
    print(f"Migrating from data version {current} to {step} (target {target})", flush=True)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    refuse_nodal_file(args.filepath, also=" There is no upgrade of a nodal-db file: upgrade that database and convert it again.")
    # Spine Toolbox gives the address of a Spine DB server: the file behind it has a frozen marker, a lock and a copy.
    try:
        database = database_url(args.filepath)
    except SpineDBAPIError as exc:
        print(f"The database was not migrated: {exc}", file=sys.stderr)
        return 1
    if sqlite_path_from(database) is not None:
        args.filepath = database
    if args.copy_to:
        source = sqlite_path_from(args.filepath)
        if source is None or not source.is_file():
            print(f"No sqlite file at {args.filepath}", file=sys.stderr)
            return 1
        destination = sqlite_path_from(args.copy_to)
        try:
            marker = migrate_copy(source, destination)
        except FileExistsError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        except (DataVersionError, FileLockError, MigrationBackupError, MigrationRestoreError) as exc:
            print(f"No migrated copy of {source} was written: {exc}", file=sys.stderr)
            return 1
        print(f"Migrated copy written to {destination} (from '{marker.label}', version {marker.version}); "
              f"{source} was not changed.")
        return 0
    try:
        migrate_database(args.filepath, progress_callback=_print_step, allow_frozen=args.allow_migrate_frozen,
                         backup=not args.new_database, keep_copy=not args.new_database)
    except FrozenDatabaseError as exc:
        print(str(exc), file=sys.stderr)
        return EXIT_FROZEN
    except (FileLockError, InputInUseError) as exc:
        print(f"The database was not migrated: {exc}", file=sys.stderr)
        return 1
    except (MigrationBackupError, MigrationRestoreError) as exc:
        # Not migrated (a kept copy, no room for the copy), or failed and not restored (the copy is kept): the
        # message says what to do.
        print(str(exc), file=sys.stderr)
        return 1
    except (DataVersionError, FileNotFoundError) as exc:
        # No file, or a data version that is newer than this FlexTool or cannot be read: nothing was changed.
        print(f"The database was not migrated: {exc}", file=sys.stderr)
        return 1
    if args.allow_migrate_frozen:
        path = sqlite_path_from(args.filepath)
        info = read_frozen(path) if path is not None else None
        if info is not None:
            print(f"The database is still frozen: {info.describe()}.")
    return 0


if __name__ == '__main__':
    sys.exit(main())
