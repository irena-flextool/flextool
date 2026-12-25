"""tools/lp_snapshot_current.py: the provenance of a corpus entry and why it may be stale, read from a small git
repository built here (no solves)."""
from __future__ import annotations

import importlib.util
import json
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.dev_tools

REPO = Path(__file__).resolve().parents[1]

FIXTURE_JSON = "tests/fixtures/f.json"
DEFINITION = (FIXTURE_JSON, "scen", "none")


def _tool():
    spec = importlib.util.spec_from_file_location("lp_snapshot_current", REPO / "tools" / "lp_snapshot_current.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args], cwd=str(repo),
                   check=True, capture_output=True, encoding="utf-8")


def _write(repo: Path, rel: str, text: str) -> None:
    path = repo / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _commit(repo: Path, rel: str, text: str, message: str) -> None:
    _write(repo, rel, text)
    _git(repo, "add", rel)
    _git(repo, "commit", "-q", "-m", message)


def _repo(tmp_path: Path) -> Path:
    """A repository with a fixture JSON, an engine module and a doc, one commit."""
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _write(repo, FIXTURE_JSON, '{"a": 1}\n')
    _write(repo, "flextool/engine/m.py", "x = 1\n")
    _write(repo, "docs/d.md", "doc\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "init")
    return repo


#: The fixture's input as _repo writes it (no patch).
INPUT = {"a": 1}


def _record(tool, repo: Path) -> dict:
    return tool.provenance(tool.tree_state(repo), *DEFINITION, "plain", input_sha256=tool.input_hash(INPUT),
                           engine=str(repo.resolve() / "flextool"))


def test_provenance_records_head_and_which_changes_were_uncommitted(tmp_path: Path) -> None:
    tool = _tool()
    repo = _repo(tmp_path)
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(repo), capture_output=True,
                          encoding="utf-8", check=True).stdout.strip()
    clean = _record(tool, repo)
    assert (clean["commit"], clean["dirty"], clean["dirty_lp_paths"]) == (head, False, [])
    assert clean["fixture_input_sha256"] == tool.input_hash(INPUT)

    _write(repo, "docs/d.md", "doc edited\n")
    doc_dirty = _record(tool, repo)
    assert (doc_dirty["dirty"], doc_dirty["dirty_lp_paths"]) == (True, [])
    assert tool.StalenessChecker(repo).warnings(doc_dirty, DEFINITION) == []

    _write(repo, "flextool/engine/m.py", "x = 2\n")
    lp_dirty = _record(tool, repo)
    assert lp_dirty["dirty_lp_paths"] == ["flextool/engine/m.py"]
    assert tool.StalenessChecker(repo).warnings(lp_dirty, DEFINITION) == [
        "snapshotted with uncommitted LP-path changes: flextool/engine/m.py"]


def test_only_commits_to_lp_paths_make_an_entry_stale(tmp_path: Path) -> None:
    tool = _tool()
    repo = _repo(tmp_path)
    record = _record(tool, repo)
    assert tool.StalenessChecker(repo).warnings(record, DEFINITION) == []

    _commit(repo, "docs/d.md", "doc 2\n", "docs only")
    assert tool.StalenessChecker(repo).warnings(record, DEFINITION) == []

    _commit(repo, "flextool/engine/m.py", "x = 3\n", "engine change")
    [why] = tool.StalenessChecker(repo).warnings(record, DEFINITION)
    assert why.startswith(f"1 LP-path commit(s) since {record['commit'][:12]}: ")
    assert why.endswith(" engine change")


def test_a_changed_fixture_input_or_definition_is_reported(tmp_path: Path) -> None:
    tool = _tool()
    repo = _repo(tmp_path)
    record = _record(tool, repo)
    checker = tool.StalenessChecker(repo)
    # The hash is of the data: key order is not a change.
    assert tool.input_hash({"b": 2, "a": 1}) == tool.input_hash({"a": 1, "b": 2})
    assert checker.warnings(record, DEFINITION, tool.input_hash(INPUT)) == []
    assert checker.warnings(record, DEFINITION, tool.input_hash({"a": 2})) == [
        f"fixture input ({FIXTURE_JSON} with patch none) changed since the snapshot"]
    assert checker.warnings(record, (FIXTURE_JSON, "other", "none"))[0].startswith("fixture definition changed")
    assert "fixture is no longer in the fixture set" in checker.warnings(record, None)
    (repo / FIXTURE_JSON).unlink()
    assert checker.warnings(record, DEFINITION) == [f"fixture JSON {FIXTURE_JSON} no longer exists"]
    without = {k: v for k, v in _record(tool, repo).items() if k != "fixture_input_sha256"}
    _write(repo, FIXTURE_JSON, '{"a": 1}\n')
    assert checker.warnings(without, DEFINITION, tool.input_hash(INPUT)) == [
        "no fixture input hash (taken before the tool recorded it): refresh the entry"]


def test_a_fixture_patch_commit_marks_only_the_fixtures_whose_input_changed(tmp_path: Path) -> None:
    """A commit under tools/lp_snapshot_fixtures is no LP-path commit: an entry whose input hash is unchanged stays
    current, one whose patch now gives other data is reported by its hash."""
    tool = _tool()
    repo = _repo(tmp_path)
    record = _record(tool, repo)
    _commit(repo, "tools/lp_snapshot_fixtures/_family.py", "PATCH = 2\n", "a fixture patch")
    checker = tool.StalenessChecker(repo)
    assert checker.warnings(record, DEFINITION, tool.input_hash(INPUT)) == []
    assert checker.warnings(record, DEFINITION, tool.input_hash({"a": 1, "patched": True})) == [
        f"fixture input ({FIXTURE_JSON} with patch none) changed since the snapshot"]


def test_an_unknown_commit_or_a_missing_record_is_reported(tmp_path: Path) -> None:
    tool = _tool()
    repo = _repo(tmp_path)
    record = {**_record(tool, repo), "commit": "0" * 40}
    assert tool.StalenessChecker(repo).warnings(record, DEFINITION) == [
        "stored commit 000000000000 is not in this repository"]
    assert tool.StalenessChecker(repo).warnings(None, DEFINITION) == [
        "no provenance.json (not installed by --update-current)"]


def test_a_changed_library_version_is_reported(tmp_path: Path) -> None:
    tool = _tool()
    repo = _repo(tmp_path)
    record = _record(tool, repo)
    record["versions"] = {**record["versions"], "highspy": "0.0.1"}
    checker = tool.StalenessChecker(repo)
    assert checker.warnings(record, DEFINITION) == [f"highspy 0.0.1 at the snapshot, {checker.versions['highspy']} now"]


def test_install_replaces_the_whole_entry(tmp_path: Path) -> None:
    tool = _tool()
    current = tmp_path / "current"
    old = current / "fx"
    old.mkdir(parents=True)
    (old / "manifest.json").write_text("[]\n", encoding="utf-8")
    (old / "gone.mps").write_text("old\n", encoding="utf-8")
    new = tmp_path / "out" / "fx"
    new.mkdir(parents=True)
    (new / "manifest.json").write_text("[1]\n", encoding="utf-8")
    tool.write_provenance(new, {"commit": "abc"})

    tool.install(new, current)
    assert sorted(p.name for p in (current / "fx").iterdir()) == ["manifest.json", "provenance.json"]
    assert (current / "fx" / "manifest.json").read_text(encoding="utf-8") == "[1]\n"
    assert tool.read_provenance(current / "fx") == {"commit": "abc"}
    assert tool.corpus_fixtures(current) == ["fx"]
    assert json.loads((new / "manifest.json").read_text(encoding="utf-8")) == [1]  # the source stays


def test_the_corpus_folder_comes_from_the_environment_or_the_user_cache(tmp_path: Path, monkeypatch) -> None:
    tool = _tool()
    monkeypatch.setenv(tool.CURRENT_ENV, str(tmp_path / "corpus"))
    assert tool.default_current_dir() == tmp_path / "corpus"
    monkeypatch.delenv(tool.CURRENT_ENV)
    from flextool.user_dirs import user_cache_dir

    assert tool.default_current_dir() == user_cache_dir() / "lpsnap" / "current"


def test_only_a_complete_plain_snapshot_with_provenance_is_installable(tmp_path: Path) -> None:
    tool = _tool()
    fx = tmp_path / "fx"
    fx.mkdir()
    assert tool.installable(fx) == "no provenance.json"
    tool.write_provenance(fx, {"mode": "csv-dump"})
    assert tool.installable(fx) == "mode csv-dump, not plain"
    tool.write_provenance(fx, {"mode": "plain"})
    assert tool.installable(fx) == "no manifest.json (the run failed)"
    (fx / "manifest.json").write_text("[]\n", encoding="utf-8")
    assert tool.installable(fx).startswith("no engine path in provenance.json")
    # a worker that imported another checkout's flextool built that tree's LP, not the snapshotted one's
    checkout, other = tmp_path / "wt", tmp_path / "main"
    tool.write_provenance(fx, {"mode": "plain", "checkout": str(checkout), "engine": str(other / "flextool")})
    assert tool.installable(fx).startswith("built with the flextool of")
    tool.write_provenance(fx, {"mode": "plain", "checkout": str(checkout), "engine": str(checkout / "flextool")})
    assert tool.installable(fx) == ""


def test_an_install_stopped_between_its_moves_keeps_the_old_entry(tmp_path: Path) -> None:
    """The old entry was moved aside to .old-fx and the new copy never moved in: reading the corpus puts the old
    entry back, so the corpus never loses a fixture; an .old-fx beside a complete fx is a leftover, deleted by the
    next install of fx."""
    tool = _tool()
    current = tmp_path / "current"
    (current / ".old-fx").mkdir(parents=True)
    (current / ".old-fx" / "manifest.json").write_text("[0]\n", encoding="utf-8")
    assert tool.corpus_fixtures(current) == ["fx"]
    assert (current / "fx" / "manifest.json").read_text(encoding="utf-8") == "[0]\n"

    (current / ".old-fx").mkdir()
    fx = tmp_path / "out" / "fx"
    fx.mkdir(parents=True)
    (fx / "manifest.json").write_text("[1]\n", encoding="utf-8")
    tool.install(fx, current)
    assert sorted(p.name for p in current.iterdir()) == ["fx"]
    assert (current / "fx" / "manifest.json").read_text(encoding="utf-8") == "[1]\n"


def test_an_older_snapshot_does_not_replace_a_newer_entry(tmp_path: Path) -> None:
    tool = _tool()
    entry, older, newer = (tmp_path / d / "fx" for d in ("cur", "a", "b"))
    for d, utc in ((entry, "2026-12-20T10:00:00Z"), (older, "2026-12-19T10:00:00Z"), (newer, "2026-12-21T10:00:00Z")):
        d.mkdir(parents=True)
        tool.write_provenance(d, {"snapshot_utc": utc})
    assert tool.is_older(older, entry)
    assert not tool.is_older(newer, entry)
    assert not tool.is_older(newer, tmp_path / "cur" / "absent")
