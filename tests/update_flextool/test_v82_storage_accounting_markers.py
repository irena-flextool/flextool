"""Part 7 of v82: the behaviour-change markers of the storage start and end accounting.

``rp_storage_chain_pinned`` names the storage nodes with a ``*_blended_weights`` storage_binding_method when some
timeset has representative_period_weights; ``storage_end_matches_start`` names the storage nodes that chain forward
(bind_forward_only, bind_forward_only_blended_weights, or no storage_binding_method: the default).  On a hand-built
database:

* ``ws_b``: storage, bind_within_solve_blended_weights → the rp marker;
* ``fo_b``: storage, bind_forward_only_blended_weights → both markers;
* ``fwd``: storage, bind_forward_only → the end marker;
* ``dflt``: storage without a storage_binding_method → the end marker;
* ``cyc``: storage, bind_within_solve → neither;
* ``bal``: a balance node with bind_forward_only_blended_weights → neither.
"""
from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager

from spinedb_api import DatabaseMapping, Map, to_database

from flextool.update_flextool import db_migration as m
from flextool.update_flextool.db_migration import v82
from flextool.update_flextool.db_handle import open_database_mapping


@contextmanager
def _db(*, rp: bool = True) -> Iterator[DatabaseMapping]:
    with open_database_mapping("sqlite://", create=True) as db:
        for cls in ("node", "timeset"):
            db.add_item("entity_class", name=cls)
        db.add_item("alternative", name="base")
        for name in ("node_type", "storage_binding_method"):
            db.add_item("parameter_definition", entity_class_name="node", name=name)
        db.add_item("parameter_definition", entity_class_name="timeset", name="representative_period_weights")
        values = {
            ("node", "ws_b"): {"node_type": "storage", "storage_binding_method": "bind_within_solve_blended_weights"},
            ("node", "fo_b"): {"node_type": "storage", "storage_binding_method": "bind_forward_only_blended_weights"},
            ("node", "fwd"): {"node_type": "storage", "storage_binding_method": "bind_forward_only"},
            ("node", "dflt"): {"node_type": "storage"},
            ("node", "cyc"): {"node_type": "storage", "storage_binding_method": "bind_within_solve"},
            ("node", "bal"): {"node_type": "balance", "storage_binding_method": "bind_forward_only_blended_weights"},
            ("timeset", "ts"): ({"representative_period_weights": Map(["t1"], [Map(["t1"], [1.0])])} if rp else {}),
        }
        for (cls, entity), params in values.items():
            db.add_item("entity", entity_class_name=cls, name=entity)
            for name, value in params.items():
                raw, typ = to_database(value)
                db.add_item("parameter_value", entity_class_name=cls, entity_byname=(entity,),
                            parameter_definition_name=name, alternative_name="base", value=raw, type=typ)
        yield db


def _marker(db, change: str) -> dict | None:
    for md in db.get_items("metadata"):
        if md["name"] == m.BEHAVIOUR_CHANGE_MARKER_PREFIX + change:
            return json.loads(md["value"])
    return None


def test_markers_name_the_blended_and_forward_storage_nodes() -> None:
    with _db() as db:
        v82._v82_storage_accounting_markers(db)
        assert _marker(db, "rp_storage_chain_pinned") == {"since": 82, "nodes": ["fo_b", "ws_b"]}
        assert _marker(db, "storage_end_matches_start") == {"since": 82, "nodes": ["dflt", "fo_b", "fwd"]}
        # Idempotent: a rerun writes the same markers.
        v82._v82_storage_accounting_markers(db)
        assert _marker(db, "rp_storage_chain_pinned") == {"since": 82, "nodes": ["fo_b", "ws_b"]}


def test_no_rp_marker_without_representative_periods() -> None:
    with _db(rp=False) as db:
        v82._v82_storage_accounting_markers(db)
        assert _marker(db, "rp_storage_chain_pinned") is None
        assert _marker(db, "storage_end_matches_start") == {"since": 82, "nodes": ["dflt", "fo_b", "fwd"]}


def test_reference_start_marker_reads_every_alternative() -> None:
    """Review M7: ``storage_reference_start`` names a use_reference_value storage node that is fix_nothing in some
    alternative, whichever alternative's value comes last (before, one value per node was kept, so a node with
    fix_nothing in one alternative and fix_start in another could be missed); a node that is fix_start in every
    alternative is not named."""
    with open_database_mapping("sqlite://", create=True) as db:
        db.add_item("entity_class", name="node")
        for alt in ("a", "base", "z"):
            db.add_item("alternative", name=alt)
        for name in ("node_type", "storage_solve_horizon_method", "storage_start_end_method"):
            db.add_item("parameter_definition", entity_class_name="node", name=name)
        rows = [("mixed", "node_type", "storage", "base"), ("mixed", "storage_solve_horizon_method",
                                                             "use_reference_value", "base"),
                ("mixed", "storage_start_end_method", "fix_nothing", "a"),
                ("mixed", "storage_start_end_method", "fix_start", "base"),
                ("mixed", "storage_start_end_method", "fix_start", "z"),
                ("fixed", "node_type", "storage", "base"), ("fixed", "storage_solve_horizon_method",
                                                            "use_reference_value", "base"),
                ("fixed", "storage_start_end_method", "fix_start", "base")]
        for entity in ("mixed", "fixed"):
            db.add_item("entity", entity_class_name="node", name=entity)
        for entity, name, value, alt in rows:
            raw, typ = to_database(value)
            db.add_item("parameter_value", entity_class_name="node", entity_byname=(entity,),
                        parameter_definition_name=name, alternative_name=alt, value=raw, type=typ)
        v82._v82_storage_accounting_markers(db)
        assert _marker(db, "storage_reference_start") == {"since": 82, "nodes": ["mixed"]}
