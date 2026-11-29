"""Utilities for managing the FlexTool test database fixture.

Developer workflow
------------------
Edit the Spine DB in Spine Toolbox, then commit changes to git:

    python test/db_utils.py export test/tests.sqlite test/fixtures/tests.json

To (re-)create the SQLite DB from the JSON fixture (e.g. after pulling changes):

    python test/db_utils.py import test/fixtures/tests.json test/tests.sqlite

The SQLite DB is NOT committed to git. The JSON fixture is.
The test suite calls json_to_db() automatically at session start via conftest.py.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from spinedb_api import export_data, import_data

# The fixtures' [base64, type] value packing lives with the schema-section
# generator so that tools in the package need not import from ``tests``.
from flextool.update_flextool.fixture_schema import pack_value as _pack_value
from flextool.update_flextool.fixture_schema import unpack_value as _unpack_value
from flextool.update_flextool.fixture_schema import dump_fixture_json
from flextool.update_flextool.db_handle import open_database_mapping


def db_to_json(db_path: Path, json_path: Path) -> None:
    """Export a Spine SQLite DB to a JSON file for version control."""
    # ``.as_posix()`` — SQLite URLs need forward slashes; a Windows backslash
    # path (``C:\...``) mangles to an invalid ``/C:\...`` when the URL is
    # resolved back to a filesystem path. No-op on POSIX. (cf.
    # cmd_open_results_db._sqlite_url, which already does this.)
    url = f"sqlite:///{db_path.resolve().as_posix()}"
    with open_database_mapping(url) as db_map:
        data = export_data(db_map, parse_value=_pack_value)
    dump_fixture_json(data, json_path)
    print(f"Exported {len(data.get('parameter_values', []))} parameter values -> {json_path}")


def json_to_db(json_path: Path, db_path: Path) -> str:
    """Import a JSON fixture into a new SQLite DB. Returns the sqlite:/// URL."""
    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)
    # ``.as_posix()`` — SQLite URLs need forward slashes; a Windows backslash
    # path (``C:\...``) mangles to an invalid ``/C:\...`` when the URL is
    # resolved back to a filesystem path. No-op on POSIX. (cf.
    # cmd_open_results_db._sqlite_url, which already does this.)
    url = f"sqlite:///{db_path.resolve().as_posix()}"
    with open_database_mapping(url, create=True) as db_map:
        count, errors = import_data(db_map, unparse_value=_unpack_value, **data)
        if errors:
            raise RuntimeError(f"Import errors: {errors[:5]}")
        db_map.commit_session("Import test fixture")
    print(f"Imported {count} items -> {db_path}")
    return url


def round_for_comparison(df: pd.DataFrame) -> pd.DataFrame:
    """Round numeric columns for stable comparison across solver versions.

    Rounding to 4 decimals (absolute ±5e-5) is layered with the caller's
    ``pd.testing.assert_frame_equal(..., rtol=1e-4)``.  The combined
    tolerance is comfortably looser than HiGHS / glpsol solver noise on
    the v3.32 frozen goldens (e.g. the regen agent observed one cell at
    0.0002% relative drift, well within ±5e-5 absolute + rtol=1e-4).

    TODO: tighten once the v3.32.0 gate is at 65/65.  The current setting
    can hide a real engine bug that perturbs a small-value column by
    ~0.001 (round(4) absorbs anything below 5e-5), and at large costs
    the rtol=1e-4 gate is ±100 EUR on a 1M EUR figure.  Once cascade ≡
    v3.32.0 is established, drop the round(4) and tighten rtol to 1e-7
    or 1e-8 (HiGHS feasibility tolerance is 1e-8).  This requires
    regenerating goldens against current HiGHS via
    ``pytest tests/test_scenarios.py --regenerate <scenario>`` so the
    new tighter baseline absorbs solver-version-noise without masking
    real engine bugs.  See project memory
    ``feedback_tighten_test_tolerance_after_parity.md``.

    The previous docstring claimed "one order of magnitude coarser than
    1e-8" — that's mathematically wrong (1e-8 vs 1e-4 is four orders
    coarser).  Corrected here.
    """
    numeric_cols = df.select_dtypes(include="number").columns
    df = df.copy()
    # Cast numeric columns to float64.  ``write_outputs`` uses
    # ``float_format='%.8g'`` so integer-valued floats are emitted as
    # ``5`` (no trailing ``.0``); pd.read_csv then infers int64.  The
    # v3.32.0 goldens were emitted through a path that left ``5.0`` in
    # place (float64).  Without this cast a column whose all values are
    # whole numbers fails dtype-equality even when the values match.
    df[numeric_cols] = df[numeric_cols].astype(float).round(4)
    return df


if __name__ == "__main__":
    import sys

    usage = "Usage: python db_utils.py export <db.sqlite> <out.json>\n" \
            "       python db_utils.py import <in.json> <db.sqlite>"

    if len(sys.argv) != 4:
        print(usage)
        sys.exit(1)

    command, arg1, arg2 = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    if command == "export":
        db_to_json(arg1, arg2)
    elif command == "import":
        json_to_db(arg1, arg2)
    else:
        print(usage)
        sys.exit(1)


def storage_rows(node: str, *, unit_size_energy: float, number_of_existing_storages=None,
                 **parameters) -> tuple[list, list]:
    """``(entities, values)`` of a ``node_is_the_storage`` storage named as its *node* (data version 85), in the
    ``[class, name]`` / ``[class, name, parameter, value]`` row form of ``tools/lp_snapshot._overlay``: the storage,
    its ``storage__node`` link, ``storage_method``, ``unit_size_energy``, ``number_of_existing_storages`` (when
    given) and the other storage *parameters* (``storage_state_start=0.5``, ``invest_cost_energy=...``)."""
    entities = [["storage", node], ["storage__node", [node, node]]]
    values = [["storage", node, "storage_method", "node_is_the_storage"],
              ["storage", node, "unit_size_energy", unit_size_energy]]
    if number_of_existing_storages is not None:
        values.append(["storage", node, "number_of_existing_storages", number_of_existing_storages])
    values += [["storage", node, name, value] for name, value in parameters.items()]
    return entities, values


def add_storage(db, node: str, alternative: str, *, unit_size_energy: float, number_of_existing_storages=None,
                **parameters) -> None:
    """Add to the open ``DatabaseMapping`` *db* a ``node_is_the_storage`` storage on *node* (named as the node),
    active in *alternative*, with the values of :func:`storage_rows` in *alternative* (Spine value objects, such as
    ``Map``, are written as they are).  Commits nothing."""
    from spinedb_api import to_database

    entities, values = storage_rows(node, unit_size_energy=unit_size_energy,
                                    number_of_existing_storages=number_of_existing_storages, **parameters)
    for cls, name in entities:
        byname = tuple(name) if isinstance(name, list) else (name,)
        if not db.get_item("entity", entity_class_name=cls, entity_byname=byname):
            db.add_item("entity", entity_class_name=cls, entity_byname=byname)
    db.add_item("entity_alternative", entity_class_name="storage", entity_byname=(node,),
                alternative_name=alternative, active=True)
    for cls, name, parameter, value in values:
        raw, typ = to_database(value)
        db.add_item("parameter_value", entity_class_name=cls, entity_byname=(name,), parameter_definition_name=parameter,
                    alternative_name=alternative, value=raw, type=typ)
