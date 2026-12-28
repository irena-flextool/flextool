"""``-p tests._support.marker_dump --marker-dump FILE``: write the markers of every collected test to a JSON file.

``{node id: [marker names]}`` of what is left after the deselection, with the markers that the ``conftest.py`` files
attach.  ``tests/test_ci_shape.py`` reads it to check which CI run each test is in.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--marker-dump", metavar="FILE", type=Path, default=None,
                     help="Write the markers of the collected tests to FILE (JSON).")


def pytest_collection_finish(session: pytest.Session) -> None:
    target = session.config.getoption("--marker-dump")
    if target is not None:
        marks = {item.nodeid: sorted({m.name for m in item.iter_markers()}) for item in session.items}
        target.write_text(json.dumps(marks), encoding="utf-8")
