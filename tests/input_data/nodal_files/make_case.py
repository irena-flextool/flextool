"""Make ``case.duckdb.xz`` again: ``case.py`` as a nodal-db file.

WHEN: with every new FlexTool data version, with every new schema version of nodal-db (``nodal.SCHEMA_VERSION``), and when
``case.py`` or ``models.py`` changes.  ``test_the_stored_file_is_up_to_date`` fails until then.  The template of the converter has to
be at the same FlexTool data version first.

The file is stored because CI cannot make it (``nodal_db``, which writes such files, has no wheel for it).  The converter is not
public yet, so this needs a checkout of it, and nodal-db's own Python environment::

    PYTHONPATH=<flextool> <nodal-db>/.venv/bin/python tests/input_data/nodal_files/make_case.py <converter>

The converter compares what FlexTool reads from both files, and stops when a run could differ.  The blocks of the file are made
small and it is packed: a new nodal-db file takes 30 MB."""

from __future__ import annotations

import lzma
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main(converter: str) -> None:
    sys.path[:0] = [str(Path(converter) / "python"), str(HERE.parents[2])]
    import duckdb
    from flextool_import import convert  # (first: it finds nodal-db's scripts, which the next one needs)
    from flextool_check import use_flextool

    from tests.db_utils import new_db
    from tests.input_data.nodal_files.case import rows

    with tempfile.TemporaryDirectory() as folder:
        source, converted, small = (Path(folder) / name for name in ("case.sqlite", "converted.duckdb", "case.duckdb"))
        new_db(source, **rows())
        use_flextool(HERE.parents[2])
        report, found = convert(source, converted)
        print(found.text())
        if report is None:
            raise SystemExit("The converter stopped: nothing was written.")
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
