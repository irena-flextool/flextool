"""Tests for the settings-DB auto-seed helper."""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import pytest

from flextool._resources import package_data_path
from flextool.update_flextool.ensure_settings_db import (
    SETTINGS_TEMPLATES,
    ensure_settings_db,
)


@pytest.mark.parametrize("basename", list(SETTINGS_TEMPLATES))
def test_template_files_exist(basename: str) -> None:
    """Each mapped JSON template must actually be present in the package.

    After commit ``ec3c95af`` the JSON templates were moved into the
    ``flextool`` package (``flextool/schemas/``) and are reached via
    :mod:`importlib.resources`; the historical repo-root location is gone.
    """
    template = package_data_path(f"schemas/{SETTINGS_TEMPLATES[basename]}")
    assert template.is_file(), f"Template {template} is missing"


def test_seeds_when_missing(tmp_path: Path) -> None:
    """A known basename is created from its JSON template on first call."""
    target = tmp_path / "output_info.sqlite"
    assert not target.exists()
    result = ensure_settings_db(str(target))
    assert result == target
    assert target.exists()
    assert target.stat().st_size > 0
    # Smoke check: file is a valid SQLite DB.
    con = sqlite3.connect(target)
    try:
        cur = con.execute("SELECT name FROM sqlite_master WHERE type='table'")
        tables = {row[0] for row in cur.fetchall()}
    finally:
        con.close()
    assert tables, "Seeded DB should contain at least one Spine table"


def test_preserves_existing_file(tmp_path: Path) -> None:
    """If the file already exists, it must NOT be touched."""
    target = tmp_path / "output_settings.sqlite"
    target.write_bytes(b"user-edited")
    result = ensure_settings_db(str(target))
    assert result is None
    assert target.read_bytes() == b"user-edited"


def test_unknown_basename_is_ignored(tmp_path: Path) -> None:
    """A custom name (not in the mapping) is never auto-seeded."""
    target = tmp_path / "my_custom_settings.sqlite"
    result = ensure_settings_db(str(target))
    assert result is None
    assert not target.exists()


def test_none_and_empty_return_none() -> None:
    assert ensure_settings_db(None) is None


def test_accepts_sqlite_url_three_slashes(tmp_path: Path) -> None:
    target = tmp_path / "comparison_settings.sqlite"
    url = f"sqlite:///{target}"
    result = ensure_settings_db(url)
    assert result == target
    assert target.exists()


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="four-slash URL form is built via Path.relative_to('/'), which is POSIX-only",
)
def test_accepts_sqlite_url_four_slashes(tmp_path: Path) -> None:
    target = tmp_path / "output_info.sqlite"
    url = f"sqlite:////{target.relative_to('/')}"
    result = ensure_settings_db(url)
    assert result is not None
    assert result.exists()


def test_creates_parent_directory(tmp_path: Path) -> None:
    """If the parent dir doesn't exist yet, it should be created."""
    target = tmp_path / "nested" / "deeper" / "output_info.sqlite"
    assert not target.parent.exists()
    result = ensure_settings_db(str(target))
    assert result == target
    assert target.exists()


def test_non_sqlite_url_returns_none() -> None:
    # mysql / remote URLs are out of scope for this helper
    assert ensure_settings_db("mysql://user:pw@host/db") is None


def test_url_path_with_hash_is_seeded_in_its_folder(tmp_path: Path) -> None:
    """A ``#`` in a folder name is part of the path, not a URL fragment: the settings database of the project
    folder ``G #2`` is created there (cutting at ``#`` gave the folder ``G `` and no known basename, so nothing was
    seeded)."""
    target = tmp_path / "G #2" / "output_info.sqlite"
    result = ensure_settings_db(f"sqlite:///{target.as_posix()}")
    assert result == target
    assert target.is_file()
