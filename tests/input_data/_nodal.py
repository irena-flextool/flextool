"""What the tests of nodal-db files share.  Only these skip without ``duckdb``, which CI has from the ``dev`` extra."""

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

#: Makes the names of the scenarios a query that takes years, for :func:`change`.
ENDLESS = ("drop view scenario_current", "create view scenario_current as select 1 as id, (select count(*)::varchar from "
           "range(100000000) a, range(100000) b where a.range * b.range % 7 = 3) as name, '' as description")
_STOPPED = ("import duckdb, os, sys\nc = duckdb.connect(sys.argv[1])\nc.execute(\"set wal_autocheckpoint = '1GB'\")\n"
            "c.execute(\"update scenario set name = 'plan_b' where name = 'plan'\")\nos._exit(9)\n")


def needs_duckdb() -> ModuleType:
    """The package ``duckdb``; the test, or the module that asks for it, is skipped without it."""
    return pytest.importorskip("duckdb", minversion="2.0", reason='nodal-db files need DuckDB 2: pip install "flextool[nodal]"')


def change(file: Path, *statements: str) -> Path:
    """The nodal-db file with the SQL *statements* carried out in it."""
    connection = needs_duckdb().connect(str(file))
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
