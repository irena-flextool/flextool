"""Typed registry of parquet outputs + manifest.json.

Asserts:

* ``flextool.engine.output._parquet_bundle.write_manifest`` is callable
  on a populated bundle root and produces ``manifest.json`` with the
  documented schema.
* Every entry's ``key`` matches a REGISTRY entry.
* Every present file the manifest references actually exists on disk.
* Every raw entry's ``indices`` and ``columns`` are the row and column levels
  of the file on disk.

The bundle root used here is the ``work_base`` test fixture, which
ships pre-populated ``output_raw/v_*.parquet`` files from a prior
cascade.  This avoids running a fresh cascade in the test (which would
take 10s+ and require the solver) — the manifest writer is purely
disk-walking + REGISTRY enumeration, so a static fixture is sufficient
to exercise its contract.

The registry doesn't change writer behaviour; it just
documents the bundle.  The manifest writer at the end of the
cascade only includes files actually present on disk — modelled here
as the ``exists`` flag on each file entry.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from flextool.engine.output._parquet_bundle import (
    REGISTRY,
    write_manifest,
)
from flextool.lean_parquet import lean_parquet_layout


# ---------------------------------------------------------------------------
# Schema basics — write_manifest is callable, returns a Path, the file is
# valid JSON and matches the documented schema shape.
# ---------------------------------------------------------------------------


def _manifest_for(work_folder: Path) -> dict:
    path = write_manifest(work_folder)
    assert path == work_folder / "output_raw" / "manifest.json", (
        f"write_manifest must write to <work_folder>/output_raw/manifest.json; "
        f"got {path}"
    )
    assert path.is_file(), f"manifest.json not on disk after write: {path}"
    return json.loads(path.read_text())


def _copy_fixture(tmp_path: Path, scenario_workdir) -> Path:
    """Copy a fresh cascade-produced ``work_base`` into ``tmp_path`` so
    the test isolates the manifest.json write from the session-cached
    fixture (and from any prior test that wrote its own manifest)."""
    src = scenario_workdir("base", results=True)
    dst = tmp_path / "work_base"
    shutil.copytree(src, dst)
    return dst


def test_manifest_has_documented_schema(
    tmp_path: Path, scenario_workdir
) -> None:
    """The manifest carries ``version`` / ``generated_at`` /
    ``bundle_root`` / ``files``; ``files`` is a list of entries with
    the documented per-entry keys."""
    work = _copy_fixture(tmp_path, scenario_workdir)
    manifest = _manifest_for(work)

    assert manifest["version"] == "1", (
        f"manifest version must be '1'; got {manifest['version']!r}"
    )
    assert "generated_at" in manifest and isinstance(manifest["generated_at"], str)
    # Should parse back as ISO 8601 — a permissive check is fine here.
    from datetime import datetime
    datetime.fromisoformat(manifest["generated_at"])

    assert manifest["bundle_root"] == str(work.resolve()), (
        f"bundle_root must be the absolute work_folder path; "
        f"got {manifest['bundle_root']!r}"
    )

    files = manifest["files"]
    assert isinstance(files, list) and len(files) > 0

    required_keys = {
        "key", "category", "path", "exists", "size_bytes",
        "columns", "indices", "note", "producer",
    }
    for entry in files:
        missing = required_keys - set(entry)
        assert not missing, (
            f"manifest entry missing keys {missing}: {entry}"
        )
        assert entry["category"] in {"raw", "processed"}, (
            f"unknown category {entry['category']!r} on entry "
            f"{entry['key']!r}"
        )


def test_manifest_entries_match_registry(
    tmp_path: Path, scenario_workdir
) -> None:
    """Every ``files[].key`` corresponds to a REGISTRY entry."""
    work = _copy_fixture(tmp_path, scenario_workdir)
    manifest = _manifest_for(work)

    registry_keys = set(REGISTRY)
    seen_keys = {entry["key"] for entry in manifest["files"]}
    unknown = seen_keys - registry_keys
    assert not unknown, (
        f"manifest references unknown REGISTRY keys: {sorted(unknown)}"
    )


def test_manifest_present_files_exist_on_disk(
    tmp_path: Path, scenario_workdir
) -> None:
    """Every entry whose ``exists`` is True must point at a real file
    under the bundle root."""
    work = _copy_fixture(tmp_path, scenario_workdir)
    manifest = _manifest_for(work)

    for entry in manifest["files"]:
        if not entry["exists"]:
            continue
        path = work / entry["path"]
        assert path.is_file(), (
            f"manifest claims file exists but it's not on disk: {path} "
            f"(key={entry['key']!r})"
        )
        # ``size_bytes`` must be a non-negative int when the file exists.
        size = entry["size_bytes"]
        assert isinstance(size, int) and size >= 0, (
            f"size_bytes for present file must be int >= 0; got {size!r} "
            f"on {entry['key']!r}"
        )


def test_manifest_idempotent(
    tmp_path: Path, scenario_workdir
) -> None:
    """Calling write_manifest twice produces a JSON-comparable result
    (modulo ``generated_at``)."""
    work = _copy_fixture(tmp_path, scenario_workdir)
    m1 = _manifest_for(work)
    m2 = _manifest_for(work)
    # Strip the timestamp before comparing — everything else must be
    # deterministic across calls.
    m1.pop("generated_at", None)
    m2.pop("generated_at", None)
    assert m1 == m2, (
        "write_manifest must be idempotent (deterministic apart from "
        "generated_at)"
    )


def test_manifest_declares_the_levels_of_every_raw_file(tmp_path: Path, scenario_workdir) -> None:
    """``indices`` are the names of the row levels in the file and ``columns`` those of its column levels, for every
    file of ``output_raw`` the manifest lists.  A file whose columns have no level name has its columns declared by
    their own names: ``v_obj`` holds the one column ``objective``."""
    work = _copy_fixture(tmp_path, scenario_workdir)
    files = [e for e in _manifest_for(work)["files"] if e["exists"] and e["category"] == "raw"]
    assert {"v_obj", "v_flow", "v_state", "v_dual_invest_unit", "v_dual_maxInvest_total"} <= {e["key"] for e in files}

    declared = {e["path"]: (e["indices"], e["columns"]) for e in files}
    assert declared["output_raw/v_obj__y2020_2day_dispatch.parquet"] == (["solve"], ["objective"])
    stored = {}
    for path in declared:
        layout = lean_parquet_layout(work / path)
        stored[path] = (list(layout.idx), list(layout.physical if layout.col == ("column",) else layout.col))
    assert declared == stored
