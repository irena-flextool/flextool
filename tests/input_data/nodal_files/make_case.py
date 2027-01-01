"""Make ``case.duckdb.xz`` again: ``case.py`` as a nodal-db file.

CI cannot make it (``nodal_db`` has no wheel for it), so it is stored.  It is made again with each FlexTool data version and
each schema version of nodal-db, in nodal-db's own Python environment, with the converter of nodal-db-flextool::

    PYTHONPATH=<flextool> <nodal-db>/.venv/bin/python tests/input_data/nodal_files/make_case.py <nodal-db-flextool>

The blocks of the file are made small and it is packed: a new nodal-db file takes 30 MB."""

from __future__ import annotations

import lzma
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main(converter: str) -> None:
    sys.path[:0] = [str(Path(converter) / "python"), str(HERE.parents[2])]
    import duckdb
    from flextool_import import build

    from tests.db_utils import new_db
    from tests.input_data.nodal_files.case import rows

    with tempfile.TemporaryDirectory() as folder:
        source, converted, small = (Path(folder) / name for name in ("case.sqlite", "converted.duckdb", "case.duckdb"))
        new_db(source, **rows())
        print(build(source, converted).summary())
        connection = duckdb.connect()
        try:
            connection.execute(f"attach '{converted.as_posix()}' as converted (read_only)")
            connection.execute(f"attach '{small.as_posix()}' as small (block_size 16384)")
            connection.execute("copy from database converted to small")
        finally:
            connection.close()
        packed = lzma.compress(small.read_bytes(), preset=9 | lzma.PRESET_EXTREME)
    (HERE / "case.duckdb.xz").write_bytes(packed)
    print(len(packed), "bytes")


if __name__ == "__main__":
    main(*sys.argv[1:])
