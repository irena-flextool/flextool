"""What the tests of nodal-db files share.  Only these skip without ``duckdb``, which CI has from the ``dev`` extra."""

from __future__ import annotations

from pathlib import Path
from types import ModuleType

import pytest

#: A program that holds the file of its argument open until it gets a line.
WRITER = ("import duckdb, sys\nconnection = duckdb.connect(sys.argv[1])\nprint('open', flush=True)\nsys.stdin.readline()\n"
          "connection.close()\n")
#: Sets a property of the file, for :func:`change`: the value, then the name.
PROPERTY = "update database_property set value = '{}' where key = '{}'"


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
