"""Regenerate schemas/spinedb_schema.json from itself + migrations.

Workflow:
  1. Create a temporary DB from the current schemas/spinedb_schema.json
  2. Run db_migration on it (applies any new migration steps)
  3. Export the migrated DB back to schemas/spinedb_schema.json, with the
     extension section (``extensions.tag_section``) that tags its items and the
     description variants (``extensions.attach_variants``)

This ensures the master template always reflects the latest schema
after db_migration has been updated.

Usage:
    python -m flextool.update_flextool.sync_master_json_template [--verify]

    --verify  Don't overwrite; just check if the template is up to date.
              Exits with code 1 if it needs regeneration (for CI).
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

from spinedb_api import export_data, import_data

from flextool.update_flextool.db_handle import open_database_mapping
from flextool.update_flextool import FLEXTOOL_DB_VERSION
from flextool.update_flextool.db_migration import RERUNNABLE_HEAD_STEP, migrate_repository_database
from flextool.update_flextool.extensions import (
    METADATA_PREFIX,
    SCHEMA_KEY,
    attach_variants,
    extension_names,
    import_sections,
    tag_section,
    write_installed,
)

from flextool._resources import package_data_path
from flextool.sqlite_url import sqlite_url_string

SCHEMAS_DIR = package_data_path("schemas")
SPINEDB_SCHEMA = SCHEMAS_DIR / "spinedb_schema.json"


def _create_db_from_template(template_path: Path, db_path: Path) -> None:
    """Create a fresh SQLite DB from a JSON template, with every extension installed (the rerun of the current
    version's step then writes every extension's part)."""
    with open(template_path, encoding="utf-8") as f:
        template = json.load(f)

    url = sqlite_url_string(db_path)
    with open_database_mapping(url, create=True) as db:
        for alt in db.find_alternatives():
            try:
                db.remove_alternative(name=alt["name"])
            except Exception:
                pass
        import_data(db, **import_sections(template))
        write_installed(db, extension_names())
        db.commit_session("Initialized from master template")


def _export_db_to_json(db_path: Path) -> dict:
    """Export a Spine DB to a JSON-serializable dict, without the installed list: the schema holds every extension,
    and a new database gets the list of the extensions it is given (``initialize_database``)."""
    url = sqlite_url_string(db_path)
    with open_database_mapping(url) as db:
        data = export_data(db)
    # export_data returns tuples; convert to lists for JSON
    out = {k: [list(item) for item in v] for k, v in data.items()}
    if "metadata" in out:
        out["metadata"] = [row for row in out["metadata"] if not str(row[0]).startswith(METADATA_PREFIX)]
        if not out["metadata"]:
            del out["metadata"]
    return out


def sync_master_template(*, verify_only: bool = False) -> bool:
    """Regenerate (or verify) the master JSON template.

    Returns True if the template is up to date, False if it needed updating.
    """
    if not SPINEDB_SCHEMA.exists():
        print(f"ERROR: Master template not found: {SPINEDB_SCHEMA}", file=sys.stderr)
        sys.exit(2)

    with tempfile.TemporaryDirectory() as tmp_dir:
        db_path = Path(tmp_dir) / "template.sqlite"

        # Step 1: Create DB from current master template
        _create_db_from_template(SPINEDB_SCHEMA, db_path)

        # Step 2: Run all migrations, then the current version's schema step again: entries appended to it after
        # the template was stamped with this version would otherwise never reach the template.
        migrate_repository_database(str(db_path))
        head_step = RERUNNABLE_HEAD_STEP.get(FLEXTOOL_DB_VERSION)
        if head_step is not None:
            with open_database_mapping(sqlite_url_string(db_path)) as db:
                head_step(db)

        # Step 3: Export migrated DB, tag its items with their extensions (extensions.EXTENSIONS) and give the
        # descriptions of extensions.DESCRIPTION_VARIANTS their variants (the database has every extension's text)
        new_data = _export_db_to_json(db_path)
        new_data[SCHEMA_KEY] = tag_section(new_data)
        attach_variants(new_data)

    # Step 4: Compare or overwrite
    new_json = json.dumps(new_data, indent=2, ensure_ascii=False) + "\n"

    with open(SPINEDB_SCHEMA, encoding="utf-8") as f:
        old_json = f.read()

    if new_json == old_json:
        print("Master template is up to date.")
        return True

    if verify_only:
        # Show what changed
        old_data = json.loads(old_json)
        for key in sorted(set(list(old_data.keys()) + list(new_data.keys()))):
            old_count = len(old_data.get(key, []))
            new_count = len(new_data.get(key, []))
            if old_count != new_count:
                print(f"  {key}: {old_count} -> {new_count}")
        print("Master template is OUT OF DATE. Run without --verify to regenerate.")
        return False

    with open(SPINEDB_SCHEMA, "w", encoding="utf-8") as f:
        f.write(new_json)
    print(f"Regenerated {SPINEDB_SCHEMA}")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Regenerate schemas/spinedb_schema.json after migration changes."
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Check if template is up to date without overwriting (for CI).",
    )
    args = parser.parse_args()

    up_to_date = sync_master_template(verify_only=args.verify)
    if not up_to_date:
        sys.exit(1)


if __name__ == "__main__":
    main()
