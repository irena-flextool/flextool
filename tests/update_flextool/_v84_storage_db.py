"""A FlexTool 4.7 (data version 84) database with two storage nodes, for the conversion offered by the FlexTool
window (``flatten_storages.flatten_in_place``).

Alternative ``A``, scenario ``S``: balance node ``elec``; storage nodes ``bat`` and ``res`` (``existing`` 100 each);
connection ``link`` elec–bat, and ``r1`` and ``r2`` both elec–res (``existing`` 10, ``efficiency`` 0.9 each).  After
the v85 upgrade both are ``node_is_the_storage`` storages.  ``bat`` converts to a built-in storage on ``elec``
(``efficiency`` 0.9² = 0.81, ``unit_size_flow`` 10 / 1 storage = 10); ``res`` does not: its node has more
than one connection.
"""
from __future__ import annotations

import shutil
from pathlib import Path

from tests.update_flextool._raw_seed import build as build_rows
from tests.update_flextool._raw_seed import read_seed

#: The database as raw rows (``_raw_seed``): the bundled version 25 template upgraded to version 84, then the rows above.
#: A version that is past does not change, so nothing makes it again.
SEED = Path(__file__).parent / "data" / "v84_storages.json"
#: The reason the flatten report gives for ``res``.
RES_REASON = "node res has more than one connection (connection r1, connection r2)"


def build(tmp_path_factory) -> Path:
    """The database, in a folder of its own."""
    return build_rows(read_seed(SEED), tmp_path_factory.mktemp("v84_storages") / "v84_storages.sqlite")


def copy_to(template: Path, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(template, path)
    return path


def storages(path: Path) -> dict[str, str]:
    """``{storage: storage_method in A}`` of the (current) database at *path*."""
    from flextool.update_flextool.db_handle import open_database_mapping

    with open_database_mapping(f"sqlite:///{path.as_posix()}") as db:
        return {pv["entity_byname"][0]: pv["parsed_value"]
                for pv in db.find_parameter_values(entity_class_name="storage")
                if pv["parameter_definition_name"] == "storage_method" and pv["alternative_name"] == "A"}


def nodes(path: Path) -> set[str]:
    from flextool.update_flextool.db_handle import open_database_mapping

    with open_database_mapping(f"sqlite:///{path.as_posix()}") as db:
        return {e["name"] for e in db.get_items("entity", entity_class_name="node")}
