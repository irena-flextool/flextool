"""Refuse to publish a test build: ``publish.yml`` runs this before it builds (rehearsal and tag push alike).

A release-candidate test branch sets ``TEST_BUILD_TAG`` in ``flextool/project_paths.py`` (its FlexTool window then
keeps its files apart from the released FlexTool's).  Such a build never goes to PyPI, whatever the CHANGELOG says.
"""
from __future__ import annotations

import sys


def problem(tag: str) -> str | None:
    """Why a build with the test-build tag *tag* cannot be published (``None``: it can)."""
    if tag:
        return (f"TEST_BUILD_TAG is {tag!r}: a test build is never published.  Set it to \"\" in "
                "flextool/project_paths.py (and remove the notes for testers) before releasing.")
    return None


def main() -> int:
    from flextool.project_paths import TEST_BUILD_TAG

    message = problem(TEST_BUILD_TAG)
    if message:
        print(f"::error::{message}")
        return 1
    print("test-build tag empty: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
