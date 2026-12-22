"""FlexTool's own version: read from the checkout's ``pyproject.toml`` in an editable git checkout (the package
metadata is frozen at the last ``pip install -e .``), else from the package metadata; the label adds the test-build
tag."""
from __future__ import annotations

import importlib.metadata
from pathlib import Path

import pytest

from flextool import project_paths
from flextool.run_record import writer_version_label
from flextool.update_flextool import install_info


@pytest.fixture
def metadata_says(monkeypatch: pytest.MonkeyPatch):
    """Make the package metadata report *value* for flextool (``None``: not installed)."""
    def _set(value: str | None) -> None:
        def fake(name: str) -> str:
            assert name == "flextool"
            if value is None:
                raise importlib.metadata.PackageNotFoundError(name)
            return value
        monkeypatch.setattr(install_info._im, "version", fake)
    return _set


def _checkout(monkeypatch: pytest.MonkeyPatch, root: Path | None) -> None:
    monkeypatch.setattr(install_info, "git_checkout_root", lambda: root)


def test_an_editable_checkout_reads_its_pyproject(tmp_path, monkeypatch, metadata_says) -> None:
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "flextool"\nversion = "9.9.9.dev0"\n',
                                             encoding="utf-8")
    _checkout(monkeypatch, tmp_path)
    metadata_says("1.0.0")  # the stale metadata of the last `pip install -e .`
    assert install_info.flextool_version() == "9.9.9.dev0"


def test_an_installed_package_reads_its_metadata(monkeypatch, metadata_says) -> None:
    _checkout(monkeypatch, None)
    metadata_says("1.0.0")
    assert install_info.flextool_version() == "1.0.0"


@pytest.mark.parametrize("text", [None, "not toml [", '[project]\nname = "flextool"\n'])
def test_a_checkout_without_a_readable_version_falls_back_to_metadata(tmp_path, monkeypatch, metadata_says,
                                                                      text) -> None:
    if text is not None:
        (tmp_path / "pyproject.toml").write_text(text, encoding="utf-8")
    _checkout(monkeypatch, tmp_path)
    metadata_says("1.0.0")
    assert install_info.flextool_version() == "1.0.0"


def test_no_version_at_all(monkeypatch, metadata_says) -> None:
    _checkout(monkeypatch, None)
    metadata_says(None)
    assert install_info.flextool_version() is None
    monkeypatch.setattr(project_paths, "TEST_BUILD_TAG", "")
    assert install_info.flextool_version_label() == "unknown"


@pytest.mark.parametrize(("git", "expected"), [
    ("dir", True),                                   # a clone
    ("gitdir: /repo/.git/worktrees/wt\n", True),     # a worktree: .git is a file pointing to its git directory
    ("not a pointer", False),                        # some other file named .git
    (None, False),                                   # no .git: a source tree that is not a checkout
])
def test_a_checkout_root_has_git_as_a_directory_or_a_worktree_file(tmp_path, git, expected) -> None:
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "flextool"\n', encoding="utf-8")
    if git == "dir":
        (tmp_path / ".git").mkdir()
    elif git is not None:
        (tmp_path / ".git").write_text(git, encoding="utf-8")
    assert install_info.is_checkout_root(tmp_path) is expected


def test_a_checkout_root_needs_its_pyproject(tmp_path) -> None:
    (tmp_path / ".git").mkdir()
    assert install_info.is_checkout_root(tmp_path) is False


def test_this_checkout_reports_its_pyproject_version() -> None:
    import tomllib

    root = install_info.git_checkout_root()
    if root is None:
        pytest.skip("not an editable git checkout")
    expected = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    assert install_info.flextool_version() == expected


@pytest.mark.parametrize(("version", "tag", "label"), [
    ("4.8.0.dev0", "v85test", "4.8.0.dev0 (test build v85test)"),
    ("4.8.0", "", "4.8.0"),
    ("4.8.0", None, "4.8.0"),
    (None, "v85test", "unknown (test build v85test)"),
])
def test_version_label(version, tag, label) -> None:
    assert install_info.version_label(version, tag) == label


@pytest.mark.parametrize(("tag", "label"), [("v85test", "4.8.0.dev0 (test build v85test)"), ("", "4.8.0.dev0")])
def test_this_flextools_label_follows_the_test_build_tag(monkeypatch, tag, label) -> None:
    monkeypatch.setattr(install_info, "flextool_version", lambda: "4.8.0.dev0")
    monkeypatch.setattr(project_paths, "TEST_BUILD_TAG", tag)
    assert install_info.flextool_version_label() == label


@pytest.mark.parametrize(("versions", "label"), [
    ({"flextool": "4.8.0.dev0", "test_build": "v85test"}, "4.8.0.dev0 (test build v85test)"),
    ({"flextool": "4.8.0", "test_build": None}, "4.8.0"),
    ({"flextool": "4.7.2"}, "4.7.2"),           # a record from before the test_build field
    ({"flextool": None}, None),
    ({}, None),
])
def test_writer_version_label_of_a_run_record(versions, label) -> None:
    assert writer_version_label({"versions": versions}) == label
    assert writer_version_label(None) is None


def test_an_update_check_that_cannot_tell_is_none_and_the_startup_check_stays_quiet(monkeypatch) -> None:
    """A PyPI install offline: :func:`check_for_update` gives ``None`` (the Update dialog then says it could not
    check); :func:`update_available` (the startup check) reads it as ``False``.  PyPI answering a newer version
    gives ``True`` for both, the installed one ``False``."""
    from flextool.update_flextool import install_info

    monkeypatch.setattr(install_info, "git_checkout_root", lambda: None)
    monkeypatch.setattr(install_info, "latest_pypi_version", lambda timeout=5.0: None)
    assert install_info.check_for_update() is None and install_info.update_available() is False
    monkeypatch.setattr(install_info, "latest_pypi_version", lambda timeout=5.0: "999.0.0")
    assert install_info.check_for_update() is True and install_info.update_available() is True
    monkeypatch.setattr(install_info, "latest_pypi_version", lambda timeout=5.0: install_info.flextool_version())
    assert install_info.check_for_update() is False
