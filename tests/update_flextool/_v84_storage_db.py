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

from spinedb_api import to_database

from tests.update_flextool._rerun import at_version, copy_db

#: The reason the flatten report gives for ``res``.
RES_REASON = "node res has more than one connection (connection r1, connection r2)"


def _pv(db, cls: str, byname: tuple, name: str, alt: str, value) -> None:
    raw, typ = to_database(value)
    db.add_item("parameter_value", entity_class_name=cls, entity_byname=byname, parameter_definition_name=name,
                alternative_name=alt, value=raw, type=typ)


def build(tmp_path_factory) -> Path:
    """The database, in a folder of its own (:func:`~tests.update_flextool._rerun.at_version`: about 15 s)."""
    from flextool.update_flextool.db_handle import open_database_mapping

    path = copy_db(at_version(tmp_path_factory, 84), tmp_path_factory.mktemp("v84_storages") / "v84_storages.sqlite")
    with open_database_mapping(f"sqlite:///{path}") as db:
        db.add_item("alternative", name="A")
        for node in ("elec", "bat", "res"):
            db.add_item("entity", entity_class_name="node", name=node)
            db.add_item("entity_alternative", entity_class_name="node", entity_byname=(node,), alternative_name="A",
                        active=True)
        _pv(db, "node", ("elec",), "node_type", "A", "balance")
        for node in ("bat", "res"):
            _pv(db, "node", (node,), "node_type", "A", "storage")
            _pv(db, "node", (node,), "existing", "A", 100.0)
        for conn, a, b in (("link", "elec", "bat"), ("r1", "elec", "res"), ("r2", "elec", "res")):
            db.add_item("entity", entity_class_name="connection", name=conn)
            db.add_item("entity_alternative", entity_class_name="connection", entity_byname=(conn,),
                        alternative_name="A", active=True)
            db.add_item("entity", entity_class_name="connection__node__node", entity_byname=(conn, a, b))
            _pv(db, "connection", (conn,), "existing", "A", 10.0)
            _pv(db, "connection", (conn,), "efficiency", "A", 0.9)
        db.add_item("scenario", name="S")
        db.add_item("scenario_alternative", scenario_name="S", alternative_name="A", rank=1)
        db.commit_session("v84 storage nodes")
    return path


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
