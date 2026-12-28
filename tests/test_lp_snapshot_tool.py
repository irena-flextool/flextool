"""``tools/lp_snapshot.py`` and ``tools/output_snapshot.py`` as gates: a snapshot builds the LP of the checkout the
tool is in (whatever ``PYTHONPATH`` and the editable install say), the Benders region and master builds are captured,
``compare`` never passes a fixture it did not compare, and ``coverage`` takes its families from the ``EQ.`` headers.
"""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from argparse import Namespace
from pathlib import Path

import pytest

pytestmark = pytest.mark.dev_tools

REPO = Path(__file__).resolve().parents[1]


def _load(name: str):
    """A tool of ``tools/`` loaded by path (once per process)."""
    key = f"_{name}_for_tests"
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, REPO / "tools" / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[key] = mod
        spec.loader.exec_module(mod)
    return sys.modules[key]


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=str(cwd), check=True, capture_output=True, text=True, encoding="utf-8")


def _snapshot(tools_dir: Path, out: Path, fixtures: str) -> subprocess.CompletedProcess:
    """``lp_snapshot.py snapshot`` of *tools_dir*'s checkout, run as a plain script with no ``PYTHONPATH``."""
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    return subprocess.run([sys.executable, str(tools_dir / "lp_snapshot.py"), "snapshot", str(out),
                           "--fixtures", fixtures, "-j", "2"],
                          env=env, cwd=str(tools_dir.parent), capture_output=True, text=True, encoding="utf-8")


# The mutant: build_flextool builds the LP as before and adds 12 345 to the objective constant, which the
# manifest records (obj_offset).  A snapshot of the copy that imported the main checkout's engine would carry the
# main checkout's offset.
_MUTANT = '''

_unmutated_build_flextool = build_flextool


def build_flextool(m, d, **kwargs):
    _unmutated_build_flextool(m, d, **kwargs)
    m._obj_offset += 12345.0
'''


@pytest.mark.solver
def test_a_snapshot_builds_the_lp_of_its_own_checkout(tmp_path: Path) -> None:
    copy = tmp_path / "copy"
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc")
    shutil.copytree(REPO / "flextool", copy / "flextool", ignore=ignore)
    shutil.copytree(REPO / "tools", copy / "tools", ignore=ignore)
    (copy / "tests" / "fixtures").mkdir(parents=True)
    for rel in ("tests/db_utils.py", "tests/highs.opt", "tests/fixtures/tests.json"):
        shutil.copy(REPO / rel, copy / rel)
    build = copy / "flextool" / "engine" / "model" / "core" / "_build.py"
    build.write_text(build.read_text(encoding="utf-8") + _MUTANT, encoding="utf-8")
    _git(copy, "init", "-q")
    _git(copy, "add", ".")
    _git(copy, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "mutant")

    main_out, copy_out = tmp_path / "main_snap", tmp_path / "copy_snap"
    main = _snapshot(REPO / "tools", main_out, "base,lh2_three_region_invest")
    assert main.returncode == 0, main.stdout + main.stderr
    mutant = _snapshot(copy / "tools", copy_out, "base")
    assert mutant.returncode == 0, mutant.stdout + mutant.stderr

    def offsets(out: Path) -> list[float]:
        return [float(e["obj_offset"]) for e in json.loads((out / "base" / "manifest.json").read_text("utf-8"))]

    def engine(out: Path) -> Path:
        return Path(json.loads((out / "base" / "provenance.json").read_text("utf-8"))["engine"])

    # base has one solve; the mutant adds exactly 12 345 to its objective constant
    assert len(offsets(main_out)) == len(offsets(copy_out)) == 1
    assert offsets(copy_out)[0] - offsets(main_out)[0] == pytest.approx(12345.0)
    assert engine(copy_out) == (copy / "flextool").resolve()
    assert engine(main_out) == (REPO / "flextool").resolve()

    # lh2_three_region_invest: Benders over regions A, B, C — each region and the master are built once and
    # captured beside the solve's final monolithic build and the dispatch solve
    roles = {e.get("role", "") for e in
             json.loads((main_out / "lh2_three_region_invest" / "manifest.json").read_text("utf-8"))}
    assert roles == {"", "benders_master", "benders_region_A", "benders_region_B", "benders_region_C"}


def _fake_fixture(root: Path, name: str, *, ok: bool, mps: str = "ROWS\n N obj\n") -> None:
    d = root / name
    d.mkdir(parents=True)
    (d / "_run.log").write_text(f"exit={0 if ok else 2}\n", encoding="utf-8")
    (d / "s.mps").write_text(mps, encoding="utf-8")
    if ok:
        (d / "manifest.json").write_text('[{"file": "s.mps", "solve": "s"}]\n', encoding="utf-8")


def _compare(base: Path, new: Path, fixtures: str = "") -> int:
    tool = _load("lp_snapshot")
    return tool.cmd_compare(Namespace(
        against_current=False, base_dir=str(base), new_dir=str(new), current_dir="", canonical=False, rtol=0.0,
        fixtures=fixtures, autoscale_plan=False, name_map=False))


def test_lp_compare_fails_a_fixture_that_failed_and_a_compare_of_nothing(tmp_path: Path) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    _fake_fixture(a, "ok", ok=True)
    _fake_fixture(b, "ok", ok=True)
    assert _compare(a, b) == 0
    # failed on both sides with the same partial MPS: the solves after the failure were never compared
    _fake_fixture(a, "broken", ok=False)
    _fake_fixture(b, "broken", ok=False)
    assert _compare(a, b) == 1
    assert _compare(a, b, fixtures="broken") == 1
    assert _compare(a, b, fixtures="ok") == 0
    # two empty folders hold nothing to compare
    (tmp_path / "e1").mkdir()
    (tmp_path / "e2").mkdir()
    assert _compare(tmp_path / "e1", tmp_path / "e2") == 1


def _out_compare(a: Path, b: Path, fixtures: str) -> int:
    return _load("output_snapshot").cmd_compare(Namespace(a=str(a), b=str(b), fixtures=fixtures))


def test_output_compare_fails_a_missing_or_doubly_failed_fixture(tmp_path: Path) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    # neither snapshot ran 'base' (a typo, or a snapshot of other fixtures): not "identical"
    assert _out_compare(a, b, "base") == 1
    for root in (a, b):
        (root / "base").mkdir()
        (root / "base" / "_run.log").write_text("exit=2\n", encoding="utf-8")
        (root / "base" / "_error.txt").write_text("RuntimeError: boom\n", encoding="utf-8")
    assert _out_compare(a, b, "base") == 1


def test_coverage_universe_is_every_eq_header_name(tmp_path: Path) -> None:
    from flextool.docs_build.formulation import all_headers

    tool = _load("lp_snapshot")
    universe = tool.constraint_universe()
    expected = {n for h in all_headers() if h.kind == "EQ" for n in h.names}
    assert set(universe) == expected
    # the five modules that no fixture reached before, the market reserve fix and a coarse twin are in it
    for fam in ("maxWindow_flow", "storageInvestTie", "profile_flow_fee_above", "storage_holding_delay",
                "storage_balance_window", "reserve_fix_eq", "maxFlow_online_shutdown_linear_coarse"):
        assert fam in universe, fam
    # a snapshot whose only row family is nodeBalance_eq covers that one and fails on the rest
    snap = tmp_path / "snap"
    _fake_fixture(snap, "fx", ok=True, mps="NAME x\nROWS\n N obj\n E nodeBalance_eq[elec,t1]\nCOLUMNS\n")
    assert "nodeBalance_eq" in universe
    assert tool.cmd_coverage(Namespace(snapshot_dir=str(snap))) == 1
