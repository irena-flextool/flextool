"""What the tests of nodal-db files share.  Only these skip without ``nodal_db``, which reads the files, or ``duckdb``, which is for
the tests alone: it makes the files that no write of nodal-db leaves, and holds one open as another program does."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

#: A program that holds the file of its argument open until it gets a line.
WRITER = ("import duckdb, sys\nconnection = duckdb.connect(sys.argv[1])\nprint('open', flush=True)\nsys.stdin.readline()\n"
          "connection.close()\n")
#: Sets a property of the file, for :func:`change`: the value, then the name.
PROPERTY = "update database_property set value = '{}' where key = '{}'"
_STOPPED = ("import duckdb, os, sys\nc = duckdb.connect(sys.argv[1])\nc.execute(\"set wal_autocheckpoint = '1GB'\")\n"
            "c.execute(\"update scenario set name = 'plan_b' where name = 'plan'\")\nos._exit(9)\n")


def needs_nodal_db() -> ModuleType:
    """The package ``nodal_db``; the test, or the module that asks for it, is skipped without it and without ``duckdb``."""
    nodal_db = pytest.importorskip("nodal_db", reason="nodal-db files need the package nodal-db 0.2, which is not installed here")
    if not hasattr(nodal_db.Database, "reader"):
        pytest.skip("nodal-db files need the package nodal-db 0.2; an older version is installed", allow_module_level=True)
    pytest.importorskip("duckdb", minversion="2.0", reason="the tests of nodal-db files need the package duckdb 2")
    return nodal_db


def change(file: Path, *statements: str) -> Path:
    """The nodal-db file with the SQL *statements* carried out in it."""
    import duckdb

    connection = duckdb.connect(str(file))
    try:
        for statement in statements:
            connection.execute(statement)
    finally:
        connection.close()
    return file


def stopped_writer(file: Path) -> Path:
    """Give the scenario ``plan`` the name ``plan_b`` in a program that ends before the change is in the file itself; the second
    file, which has the change."""
    subprocess.run([sys.executable, "-c", _STOPPED, str(file)], check=False)
    wal = file.with_name(file.name + ".wal")
    assert wal.exists()
    return wal
