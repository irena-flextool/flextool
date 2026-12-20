"""tools/lp_snapshot_current.py: the provenance of a corpus entry and why it may be stale, read from a small git
repository built here (no solves)."""
from __future__ import annotations

import importlib.util
import json
import subprocess
from pathlib import Path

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


def _record(tool, repo: Path) -> dict:
    return tool.provenance(tool.tree_state(repo), repo, *DEFINITION, "plain")


def test_provenance_records_head_and_which_changes_were_uncommitted(tmp_path: Path) -> None:
    tool = _tool()
    repo = _repo(tmp_path)
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(repo), capture_output=True,
                          encoding="utf-8", check=True).stdout.strip()
    clean = _record(tool, repo)
    assert (clean["commit"], clean["dirty"], clean["dirty_lp_paths"]) == (head, False, [])
    assert clean["fixture_json_sha256"] == tool.fixture_json_hash(repo / FIXTURE_JSON)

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


def test_a_changed_fixture_json_or_definition_is_reported(tmp_path: Path) -> None:
    tool = _tool()
    repo = _repo(tmp_path)
    record = _record(tool, repo)
    # CRLF line ends hash as LF: a Windows checkout of the same JSON is not a change
    (repo / FIXTURE_JSON).write_bytes(b'{"a": 1}\r\n')
    assert tool.StalenessChecker(repo).warnings(record, DEFINITION) == []

    _write(repo, FIXTURE_JSON, '{"a": 2}\n')
    checker = tool.StalenessChecker(repo)
    assert checker.warnings(record, DEFINITION) == [f"fixture JSON {FIXTURE_JSON} changed since the snapshot"]
    assert checker.warnings(record, (FIXTURE_JSON, "other", "none"))[0].startswith("fixture definition changed")
    assert "fixture is no longer in the fixture set" in checker.warnings(record, None)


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
    assert tool.installable(fx) == ""
