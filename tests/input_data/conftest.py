"""The stored nodal-db file (``nodal_files/make_case.py``), for the tests of its loader and of the commands around it."""

from __future__ import annotations

import lzma
from pathlib import Path

import pytest

STORED = Path(__file__).parent / "nodal_files" / "case.duckdb.xz"


@pytest.fixture(scope="session")
def unpacked() -> bytes:
    return lzma.decompress(STORED.read_bytes())


@pytest.fixture
def file(tmp_path, unpacked) -> Path:
    (tmp_path / "case.duckdb").write_bytes(unpacked)
    return tmp_path / "case.duckdb"
