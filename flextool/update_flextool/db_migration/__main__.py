"""``python -m flextool.update_flextool.db_migration FILE`` migrates FILE."""
import argparse
import sys

from flextool.update_flextool.data_version import DataVersionError
from flextool.update_flextool.db_migration.runner import migrate_database


if __name__ == '__main__':
    parser = argparse.ArgumentParser(prog="python -m flextool.update_flextool.db_migration")
    parser.add_argument('filename',help= "The filepath of the database to be migrated")
    args = parser.parse_args()
    try:
        migrate_database(args.filename)
    except (DataVersionError, FileNotFoundError) as exc:
        sys.exit(f"The database was not migrated: {exc}")
