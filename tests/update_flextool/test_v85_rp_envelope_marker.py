"""v85: the behaviour-change marker ``rp_storage_block_envelope`` (blended-weight storage bounded in every base period).

It names the storages with a ``*_blended_weights`` storage_binding_method when some timeset has
representative_period_weights.  On a hand-built database (storage class, as the v85 step leaves it):

* ``ws_b``: bind_within_solve_blended_weights → named;
* ``fo_b``: bind_forward_only_blended_weights → named;
* ``cyc``: bind_within_solve → not named.
"""
from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager

from spinedb_api import DatabaseMapping, Map, to_database

from flextool.update_flextool import db_migration as m
from flextool.update_flextool.db_migration import v85
from flextool.update_flextool.db_handle import open_database_mapping


@contextmanager
def _db(*, rp: bool = True) -> Iterator[DatabaseMapping]:
    with open_database_mapping("sqlite://", create=True) as db:
        for cls in ("storage", "timeset"):
            db.add_item("entity_class", name=cls)
        db.add_item("alternative", name="base")
        db.add_item("parameter_definition", entity_class_name="storage", name="storage_binding_method")
        db.add_item("parameter_definition", entity_class_name="timeset", name="representative_period_weights")
        values = {
            ("storage", "ws_b"): {"storage_binding_method": "bind_within_solve_blended_weights"},
            ("storage", "fo_b"): {"storage_binding_method": "bind_forward_only_blended_weights"},
            ("storage", "cyc"): {"storage_binding_method": "bind_within_solve"},
            ("timeset", "ts"): ({"representative_period_weights": Map(["t1"], [Map(["t1"], [1.0])])} if rp else {}),
        }
        for (cls, entity), params in values.items():
            db.add_item("entity", entity_class_name=cls, name=entity)
            for name, value in params.items():
                raw, typ = to_database(value)
                db.add_item("parameter_value", entity_class_name=cls, entity_byname=(entity,),
                            parameter_definition_name=name, alternative_name="base", value=raw, type=typ)
        yield db


def _marker(db) -> dict | None:
    for md in db.get_items("metadata"):
        if md["name"] == m.BEHAVIOUR_CHANGE_MARKER_PREFIX + "rp_storage_block_envelope":
            return json.loads(md["value"])
    return None


def test_marker_names_the_blended_storages() -> None:
    with _db() as db:
        v85._v85_rp_envelope_marker(db)
        assert _marker(db) == {"since": 85, "storages": ["fo_b", "ws_b"]}
        v85._v85_rp_envelope_marker(db)   # idempotent
        assert _marker(db) == {"since": 85, "storages": ["fo_b", "ws_b"]}


def test_no_marker_without_representative_periods() -> None:
    with _db(rp=False) as db:
        v85._v85_rp_envelope_marker(db)
        assert _marker(db) is None
