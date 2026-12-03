"""Release guard for the test-build tag (``flextool.project_paths.TEST_BUILD_TAG``).

A release-candidate test branch sets the tag (its FlexTool window then keeps its files apart from the released
FlexTool's); ``main`` and every release carry it empty.  ``publish.yml`` runs this file before it builds a release:

* once the first CHANGELOG heading is a dated release (``## Release X (D.M.YYYY)``), the tag must be empty;
* a set tag has the form ``v<digits>test``, the form every build recognises as a test copy.
"""
from __future__ import annotations

import re
from pathlib import Path, PurePath

from flextool import project_paths

CHANGELOG = Path(__file__).resolve().parents[1] / "CHANGELOG.md"
RELEASE = re.compile(r"^## Release \S+ \(\d{1,2}\.\d{1,2}\.\d{4}\)")


def tag_problems(changelog_text: str, tag: str) -> list[str]:
    """What stops a release: a test-build tag under a released CHANGELOG, or a tag of the wrong form."""
    problems = []
    if tag and not project_paths.TAG_FORM.fullmatch(tag):
        problems.append(f"TEST_BUILD_TAG {tag!r} is not of the form v<digits>test")
    headings = [line for line in changelog_text.splitlines() if line.startswith("## ")]
    if tag and headings and RELEASE.match(headings[0]):
        problems.append(f"TEST_BUILD_TAG is {tag!r} under the release heading {headings[0]!r}: set it to \"\" in "
                        "flextool/project_paths.py before releasing")
    return problems


def test_release_has_no_test_build_tag() -> None:
    problems = tag_problems(CHANGELOG.read_text(encoding="utf-8"), project_paths.TEST_BUILD_TAG)
    assert not problems, "; ".join(problems)


def test_guard_catches_a_tagged_release() -> None:
    unreleased = "## Release 4.8.0 (unreleased) — t\n\n## Release 4.7.0 (21.10.2026) — t\n"
    released = "## Release 4.8.0 (5.1.2027) — t\n\n## Release 4.7.0 (21.10.2026) — t\n"
    assert tag_problems(unreleased, "v85test") == []
    assert tag_problems(released, "") == []
    assert tag_problems(released, "v85test")
    assert tag_problems(unreleased, "rc1")  # other builds would not recognise its copies


def test_test_copies_of_any_build_are_recognised() -> None:
    for name in ("a.v85test.sqlite", "b.v84test.xlsx", "a.v85test_v85.sqlite", "x.y.v9test.sqlite"):
        assert project_paths.is_test_copy(PurePath(name)), name
    for name in ("a.sqlite", "v85test.sqlite", "a.v85tests.sqlite", "a_v85test.sqlite", "a.v85.sqlite"):
        assert not project_paths.is_test_copy(PurePath(name)), name
