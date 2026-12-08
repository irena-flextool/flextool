"""Data version 87 (FlexTool 4.9.0).  The step :func:`_migrate_v87_schema_batch` is run by ``db_migration``; each
4.9.0 feature adds its part (``v87_commodity_price``: ``commodity.price`` takes a stochastic-time map)."""
from __future__ import annotations

from flextool.update_flextool.db_migration.common import _commit_step
from flextool.update_flextool.db_migration.v87_commodity_price import _v87_scp_commodity_price


def v87_head_additions() -> tuple[set[tuple[str, str]], dict[str, tuple[str, ...]]]:
    """``(definitions, list members)`` the v87 step adds: what a database at 87 must have (on the classes it has).
    The commodity price part adds none (it widens a type list)."""
    return set(), {}


def _migrate_v87_schema_batch(db) -> None:
    """All schema changes of database version 87 (v86 -> v87), in one step committed at the end; each part is
    idempotent: SCP (``commodity.price`` takes a stochastic-time map)."""
    _v87_scp_commodity_price(db)
    _commit_step(db, "v87: commodity.price takes a stochastic-time map")
