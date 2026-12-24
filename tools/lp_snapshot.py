"""LP snapshot harness: prove a model-layer refactor leaves the LP unchanged.

Builds the FlexTool LP for a fixed fixture set exactly as the production
solve path does (``run_chain_from_db`` -> ``run_orchestration`` ->
``build_flextool``) and writes every built :class:`polar_high.Problem` as
a named MPS file.  Two snapshots taken before and after a change are then
compared byte-for-byte (Tier A) or canonically up to row/column
permutation (Tier B).

Usage::

    # write OUT_DIR/<fixture>/<solve>.mps (+ manifest.json) for every fixture
    python tools/lp_snapshot.py snapshot _audit_reports/lp_baseline
    python tools/lp_snapshot.py snapshot OUT --fixtures base,coal_min_load -j 4

    # work-folder modes (any combination; plain = none of them)
    python tools/lp_snapshot.py snapshot OUT --fixtures base --csv-dump
    python tools/lp_snapshot.py snapshot OUT --fixtures conn_online_regular \
        --dirty-with conn_exact_flow
    python tools/lp_snapshot.py snapshot OUT --fixtures base,multi_year \
        --dirty-with self --dirty-sqlite self
    # axis-Enum mode: snapshot A plain, B --axis-enums, then compare A B
    python tools/lp_snapshot.py snapshot OUT_ENUM --axis-enums

    # Tier A: byte compare (exit 1 on any difference / missing file)
    python tools/lp_snapshot.py compare _audit_reports/lp_baseline OUT
    # Tier B: same model up to row/column permutation, keyed by name
    python tools/lp_snapshot.py compare BASE NEW --canonical [--rtol 1e-12]
    # restrict either tier to some fixture dirs (subset vs a full base)
    python tools/lp_snapshot.py compare BASE NEW --fixtures base,multi_year

    # storage flattening (flextool-flatten-storages): NEW converts every
    # storage that qualifies before the run (<fixture>/flatten.json is its
    # report); compare renames BASE's old entities to the internal names and
    # drops the slack columns the report lists, then compares canonically
    python tools/lp_snapshot.py snapshot NEW --flatten
    python tools/lp_snapshot.py compare BASE NEW --canonical --name-map

    # autoscale decisions too: OUT/<fixture>/autoscale_plan.json per solve
    # (Layer 3 exponents + tag, scaling-guard verdict), diffed by compare
    python tools/lp_snapshot.py snapshot OUT --autoscale-plan
    python tools/lp_snapshot.py compare BASE NEW --autoscale-plan

    # constraint-family coverage of a snapshot (family -> fixtures)
    python tools/lp_snapshot.py coverage _audit_reports/lp_baseline

    # the current corpus (most recent plain snapshot of every fixture)
    python tools/lp_snapshot.py snapshot OUT --fixtures base,multi_year
    python tools/lp_snapshot.py compare --against-current OUT [--canonical]
    python tools/lp_snapshot.py current --install OUT   # then keep OUT as current
    python tools/lp_snapshot.py snapshot OUT --update-current   # run + install
    python tools/lp_snapshot.py current [-v]   # commit per entry, stale ones

    python tools/lp_snapshot.py list        # show the fixture set

How it works
------------
* The snapshot is of the checkout this file is in: every worker gets that
  checkout first on ``PYTHONPATH`` and fails unless ``flextool`` imports
  from it (an editable install may point to another checkout);
  ``provenance.json`` records the package path.  No ``PYTHONPATH`` is
  needed: run the tool of the tree you changed.
* Each fixture runs in its own ``python`` subprocess with a fresh random
  ``PYTHONHASHSEED`` so a snapshot also proves cross-process determinism.
* The fixture's Spine DB is built from a JSON fixture (``tests/fixtures/``
  or ``flextool/schemas/canonical_databases/``) with
  ``tests/db_utils.json_to_db`` (canonical how-to JSON:
  ``initialize_database``) + ``migrate_database`` (never from a
  checked-in ``.sqlite``), optionally edited by a named JSON patch that
  appends an override alternative and a new scenario.  The fixture set
  (``FIXTURES``) and the patches (``PATCHES``, one module per family) are
  in ``tools/lp_snapshot_fixtures/``.
* ``build_flextool`` is wrapped wherever a module holds it (in the
  worker process only; production code is untouched), so the Benders
  region and master builds are captured too (``<solve>__benders_<region>``,
  ``<solve>__benders_master``; ``role`` in the manifest).  A build that
  bypassed the wrapper fails the fixture (exit 4).  Right after each
  build returns -- before autoscale or any solver touches the Problem --
  the Problem is written with ``Problem.write_mps(emit_names=True)``.
  The objective constant (which MPS cannot carry) goes to
  ``manifest.json``.
* The chain runs with ``warm=False`` so every solve of a multi-solve
  chain (rolling, multi-period, stochastic, separate dispatch) is a cold
  ``build_flextool`` call and gets its own MPS.  Solves still run (the
  HiGHS ``cmd_solve_mps`` subprocess) because later solves of a chain
  are built from earlier solutions.  A solve name built more than once
  (rolling windows) gets ``__2``, ``__3``, ... suffixes in build order;
  ``manifest.json`` lists the files in build order and is compared too.
* Work-folder modes (``snapshot`` options; the captured target run is
  otherwise the plain run, and MPS naming / ``manifest.json`` are the
  same).  The mode line goes into each fixture's ``_run.log``.

  ``--csv-dump``
      The target runs with ``csv_dump=True`` and, after the run, the last
      step's provider is written with ``snapshot_processed_inputs(work)``,
      as the CLI ``--csv-dump`` does.
  ``--dirty-with FIXTURE|self``
      CSV dirt only.  Before the captured run, FIXTURE (``self`` = the
      target fixture itself) is built from its JSON (+ patch) into its own
      DB file and run in the same work folder, uncaptured, with
      ``csv_dump=True, keep_solutions=True, warm=False``.  Then every
      step's ``flex_data.dump_csvs(work, include_heavy=True)`` is written
      in step order (later steps win per file, as a per-sub-solve dump
      does) and the last step's provider ``snapshot_processed_inputs(work)``.
      No ``tests.sqlite`` is written.
  ``--dirty-sqlite FIXTURE|self``
      ``tests.sqlite`` dirt only: FIXTURE's DB file (``self`` = the
      target's own DB) is copied to ``work/tests.sqlite`` before the
      captured run (after any ``--dirty-with`` run).
  ``--axis-enums``
      The captured run is in axis-Enum mode (``FLEXTOOL_AXIS_ENUMS=1`` is
      set in the worker before ``run_chain_from_db``; any ``--dirty-with``
      run before it stays plain).  Axis vocabularies are lexically sorted,
      so the Enum LP must be byte-identical to the plain one: snapshot both
      and ``compare`` them (Tier A).

  What the dirt can show: same-model CSV dirt (``--dirty-with self``)
  changes no LP even where the loader reads disk, because the dumped
  values equal the live ones; it is a regression guard, not a
  fail-before.  A different model's CSVs can (``conn_online_regular``
  after ``conn_exact_flow``).  A ``tests.sqlite`` in the work folder is
  ignored by the loader (it never switches the run to axis Enums; only
  ``FLEXTOOL_AXIS_ENUMS=1`` does), so ``--dirty-sqlite`` is a regression
  guard for that.  A target that fails under dirt is reported as FAILED
  like any other fixture.
* ``--autoscale-plan`` (snapshot): after the run, every solve's
  ``solve_data/autoscale_<solve>.yaml`` is read and its Layer 3 decision
  (``user_bound_scale``, ``user_objective_scale``, ``simplex_scale_strategy``,
  the bound tier tag) and scaling-guard verdict go to
  ``<fixture>/autoscale_plan.json``.  The MPS files are written before
  autoscale, so they cannot show a scaling change; this file can.
  ``compare --autoscale-plan`` lists every solve whose decision differs
  (exit 1).  A YAML without ``bound_tag`` (an older FlexTool) has the tag
  read from its ``reasoning`` string; a missing guard verdict compares as
  ``None``.
* Current corpus: every snapshot writes ``<fixture>/provenance.json`` (the
  commit, whether the tree was dirty and which LP paths were, the sha256 of
  the fixture JSON, polar-high / highspy versions; not in ``manifest.json``,
  which Tier A compares byte for byte).  ``--update-current`` also installs
  each fixture that succeeded into the corpus folder (``--current-dir``, else
  ``$FLEXTOOL_LPSNAP_CURRENT``, else ``<FlexTool user cache
  folder>/lpsnap/current``), replacing its old entry; plain mode only.
  ``current --install OUT`` does the same for a snapshot already taken
  (typically after comparing it with the corpus).
  ``compare --against-current NEW`` takes the corpus as BASE, compares NEW's
  fixtures (or ``--fixtures``) and first prints ``STALE BASE`` per entry that
  may not be the LP of HEAD: a commit since its stored commit touched an LP
  path (``lp_snapshot_current.LP_PATHS``), its tree had uncommitted LP-path
  changes, its fixture input (the JSON with its patch applied, compared by
  hash, so a patch commit marks only the fixtures it changed) or definition
  changed, or a library version differs.  A difference in a stale fixture may come from those commits, not
  from the change at hand; the warnings do not change the exit code.
  ``current`` shows the corpus state.  Logic in ``tools/lp_snapshot_current.py``.
* ``coverage`` takes every equation family the ``EQ.`` headers declare
  (``flextool.docs_build.formulation``, the formulation page's reader) and
  reports which fixtures of the snapshot emit rows of each; a family with
  none is a gap (exit 1), listed by source file.

Every fixture's LP is deterministic across processes: a sum over rows whose
order a join or group_by leaves hash-dependent is sorted first (e.g. the
fix_usage hand-off, ``preprocess/flex_data/_handoff_storage.py``), so two
snapshots of the same commit are byte-identical.  A Tier A difference between
them is a determinism bug.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import math
import os
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

# The fixture set and its JSON patches live in ``tools/lp_snapshot_fixtures/`` (by family).  This file runs as
# ``__main__`` (also in each worker subprocess), so the package never imports it back.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lp_snapshot_fixtures import FIXTURES, PATCHES, Fixture, _fixture_by_name  # noqa: E402
from lp_snapshot_fixtures._common import CANONICAL_PREFIX, REPO, TESTS_DIR  # noqa: E402

# The tool builds the LP of its own checkout: REPO goes first on ``sys.path`` (here and, through ``PYTHONPATH``, in
# every worker), ahead of an editable install that maps ``flextool`` to another checkout; each worker checks it.
sys.path.insert(0, str(REPO))

# The overlay helpers, fixture paths and patches the tests take from this file (loaded by path).
from lp_snapshot_fixtures import (  # noqa: E402
    _T as _T,
    _patch_agg_rp as _patch_agg_rp,
    _patch_rp_multi_base_solve as _patch_rp_multi_base_solve,
    _patch_rsd_storage_reserve as _patch_rsd_storage_reserve,
    _patch_stoch_invest_storage as _patch_stoch_invest_storage,
)
from lp_snapshot_fixtures._common import _overlay as _overlay, _pack as _pack, _pmap as _pmap  # noqa: E402
from lp_snapshot_fixtures._ramp_aggregation import _rp_multi_base as _rp_multi_base  # noqa: E402
import lp_snapshot_current as current_corpus  # noqa: E402

# Module whose ``build_flextool`` the worker wraps (with every other binding of the function at the time; a module
# imported later binds the wrapper).  A build that bypasses the wrapper fails the fixture.
MODEL_MODULE = "flextool.engine.model.core"

# ---------------------------------------------------------------------------
# Worker (runs inside the per-fixture subprocess)
# ---------------------------------------------------------------------------

#: The worker's first stdout line: the ``flextool`` package it imported (``provenance.json`` records it).
ENGINE_LINE = "flextool package: "


def own_tree_env(env: dict[str, str]) -> dict[str, str]:
    """*env* with REPO first on ``PYTHONPATH``, so a worker (and any Python it starts) imports this checkout's
    ``flextool``, never the one an editable install points to."""
    rest = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(REPO) + (os.pathsep + rest if rest else "")
    return env


def own_engine_path() -> Path:
    """The imported ``flextool`` package folder; raises unless it is REPO's (the tool snapshots its own tree)."""
    import flextool

    package = Path(flextool.__file__).resolve().parent
    if package != (REPO / "flextool").resolve():
        raise RuntimeError(f"imported flextool from {package}, not from this checkout {REPO}: the snapshot "
                           f"would build another tree's LP")
    return package


def _solve_name_from_stack() -> str:
    """Return the ``complete_solve_name`` of the orchestration frame that
    is (transitively) calling ``build_flextool``."""
    frame = sys._getframe(2)
    while frame is not None:
        name = frame.f_locals.get("complete_solve_name")
        if isinstance(name, str) and name:
            return name
        frame = frame.f_back
    return "solve"


def _build_role() -> str:
    """``benders_master`` or ``benders_<region>`` for a build of the Benders loop, else "" (the build of
    the solve itself)."""
    frame = sys._getframe(2)
    while frame is not None:
        name = frame.f_code.co_name
        if name == "_build_flextool_master":
            return "benders_master"
        if name == "_solve_benders_inner":
            region = getattr(frame.f_locals.get("s"), "region", None)
            if isinstance(region, str):
                return f"benders_{region}"
        frame = frame.f_back
    return ""


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.+-]", "_", name)


def fixture_input(fx: Fixture) -> dict:
    """``fx``'s input: its fixture JSON with its patch applied."""
    return PATCHES[fx.patch](json.loads((REPO / fx.json).read_text(encoding="utf-8")))


def fixture_input_hash(fx: Fixture) -> str | None:
    """``lp_snapshot_current.input_hash`` of ``fx``'s input; None when its JSON no longer exists."""
    if not (REPO / fx.json).is_file():
        return None
    return current_corpus.input_hash(fixture_input(fx))


def _build_fixture_db(fx: Fixture, tmp_path: Path, stem: str) -> tuple[str, Path]:
    """Build ``fx``'s Spine DB (JSON + patch, then migrated) as
    ``tmp_path/<stem>.sqlite``; return its URL and file path."""
    from db_utils import json_to_db  # tests/db_utils.py

    from flextool.update_flextool.db_migration import migrate_database
    from flextool.update_flextool.initialize_database import (
        initialize_database,
    )

    data = fixture_input(fx)
    src_json = tmp_path / f"{stem}.json"
    src_json.write_text(json.dumps(data))
    db_path = tmp_path / f"{stem}.sqlite"
    if fx.json.startswith(CANONICAL_PREFIX):
        # canonical how-to JSON (export_database format)
        if fx.patch != "none":
            raise ValueError("patches apply to tests/fixtures JSON only")
        initialize_database(str(src_json), str(db_path))
        url = f"sqlite:///{db_path.resolve().as_posix()}"
    else:
        url = json_to_db(src_json, db_path)
    # same defensive migration the test DB fixtures apply
    migrate_database(url)
    return url, db_path


def _dirty_work_folder(dirtier: Fixture, tmp_path: Path, work: Path,
                       solver_cfg: Path) -> None:
    """``--dirty-with``: run ``dirtier`` in ``work`` (uncaptured) and leave
    its CSVs there: every step's ``dump_csvs`` in step order, then the last
    step's provider snapshot."""
    from flextool.engine import run_chain_from_db

    url, _ = _build_fixture_db(dirtier, tmp_path, "dirtier")
    steps = run_chain_from_db(
        input_db_url=url,
        scenario_name=dirtier.scenario,
        work_folder=work,
        solver_config_dir=solver_cfg,
        warm=False,
        keep_solutions=True,
        csv_dump=True,
    )
    if not steps:
        raise RuntimeError(f"dirtier {dirtier.name!r} returned no steps")
    for step in steps.values():
        if step.flex_data is not None:
            step.flex_data.dump_csvs(work, include_heavy=True)
    last = next(reversed(list(steps.values())))
    if last.flex_data_provider is None:
        raise RuntimeError(f"dirtier {dirtier.name!r}: last step has no provider")
    last.flex_data_provider.snapshot_processed_inputs(work)


def _bound_tag(layer3: dict) -> str | None:
    """The Layer 3 bound tier tag of an autoscale YAML ``layer3`` section:
    ``bound_tag`` when written, else parsed from ``reasoning``."""
    tag = layer3.get("bound_tag")
    if tag:
        return str(tag)
    reasoning = str(layer3.get("reasoning") or "")
    m = re.search(r"bound_tag=([^,)]+)", reasoning) or re.search(
        r"bound=([^,)]+)\)", reasoning)
    return m.group(1).strip() if m else None


def _collect_autoscale_plan(work: Path) -> list[dict]:
    """Every solve's Layer 3 decision and scaling-guard verdict, read from
    ``work/solve_data/autoscale_<solve>.yaml``, sorted by solve name."""
    from flextool._yaml_file import load_yaml_file

    out: list[dict] = []
    for path in sorted((work / "solve_data").glob("autoscale_*.yaml")):
        tree = load_yaml_file(path) or {}
        layer3 = tree.get("layer3") or {}
        guard = tree.get("guard") or {}
        out.append({
            "solve": path.stem[len("autoscale_"):],
            "user_bound_scale": layer3.get("user_bound_scale"),
            "user_objective_scale": layer3.get("user_objective_scale"),
            "simplex_scale_strategy": layer3.get("simplex_scale_strategy"),
            "bound_tag": _bound_tag(layer3) if layer3 else None,
            "guard": guard.get("verdict"),
            "layer3": layer3,
            "guard_section": guard,
        })
    return out


#: The fields ``compare --autoscale-plan`` compares (the decision; the
#: full ``layer3`` / ``guard_section`` copies are for reading).
PLAN_DECISION_KEYS = ("user_bound_scale", "user_objective_scale",
                      "simplex_scale_strategy", "bound_tag", "guard")


def _flatten_fixture_db(db_path: Path, out_dir: Path) -> tuple[str, Path]:
    """``--flatten``: convert the storages of the built DB that qualify (``flextool-flatten-storages``) and return
    the converted copy (the DB itself when nothing converts).  The JSON report goes to ``out_dir/flatten.json``."""
    from flextool.update_flextool.flatten_storages import flatten_database, report_paths

    flat = db_path.with_name(db_path.stem + "_flattened.sqlite")
    result = flatten_database(db_path, flat)
    shutil.copy(report_paths(flat)[1], out_dir / "flatten.json")
    path = flat if result.written else db_path
    return f"sqlite:///{path.resolve().as_posix()}", path


def _worker(json_name: str, scenario: str, patch: str, out_dir: Path, *,
            csv_dump: bool = False, dirty_with: str = "",
            dirty_sqlite: str = "", axis_enums: bool = False,
            autoscale_plan: bool = False, flatten: bool = False) -> int:
    os.environ.setdefault("FLEXTOOL_SKIP_SOLVER_PROBE", "1")
    sys.path.insert(0, str(TESTS_DIR))
    import warnings

    import importlib

    print(f"{ENGINE_LINE}{own_engine_path()}", flush=True)
    from flextool.engine import run_chain_from_db
    from flextool.engine.model.core import _build as build_mod

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict] = []
    used: dict[str, int] = {}
    capture = {"on": False}  # off during a --dirty-with run
    model_mod = importlib.import_module(MODEL_MODULE)
    original = model_mod.build_flextool
    from flextool.engine.model._period_rows import registry_gaps
    pin_failures: list[str] = []
    # Every build constructs one ``_Build`` (looked up in build_mod's globals at call time); every captured one
    # also passes the wrapper.  More builds than wrapper calls = a caller holds the unwrapped function.
    counts = {"builds": 0, "wrapped": 0}
    build_cls = build_mod._Build

    def counting_build(*args, **kwargs):
        counts["builds"] += 1
        return build_cls(*args, **kwargs)

    def capturing_build_flextool(m, d, *args, **kwargs):
        counts["wrapped"] += 1
        result = original(m, d, *args, **kwargs)
        # Pins of the realization-roll checks, per build: every period-level family (over with d, no step column)
        # is in PERIOD_ROW_KINDS, every family name is classified or reviewed, every FlexData frame with two step
        # columns is in STEP_RELATIONS (build_flextool raises on the same under FLEXTOOL_AUTOSCALE_STRICT=1).
        for gap in registry_gaps(m, d):
            pin_failures.append(f"{_solve_name_from_stack()}: {gap}")
        if not capture["on"]:
            return result
        solve = _solve_name_from_stack()
        role = _build_role()
        stem = _safe(f"{solve}__{role}" if role else solve)
        used[stem] = used.get(stem, 0) + 1
        if used[stem] > 1:
            stem = f"{stem}__{used[stem]}"
        path = out_dir / f"{stem}.mps"
        with warnings.catch_warnings():
            # objective offset is recorded in the manifest instead
            warnings.simplefilter("ignore", UserWarning)
            m.write_mps(path, emit_names=True)
        manifest.append({
            "file": path.name,
            "solve": solve,
            **({"role": role} if role else {}),
            "obj_offset": repr(float(m._obj_offset)),
            "build_kwargs": {k: repr(v) for k, v in sorted(kwargs.items())},
        })
        return result

    # Wrap every binding of the function: ``MODEL_MODULE``'s, the definition's and each module that bound it at
    # import (``from flextool.engine import build_flextool``, the Benders loop and master); a module imported later
    # binds the wrapper from one of these.
    for module in list(sys.modules.values()):
        for attr, value in list(getattr(module, "__dict__", {}).items()):
            if value is original:
                setattr(module, attr, capturing_build_flextool)
    build_mod._Build = counting_build
    by_name = _fixture_by_name()
    target = Fixture("target", json_name, scenario, patch)

    with tempfile.TemporaryDirectory(prefix="lp_snapshot_") as tmp:
        tmp_path = Path(tmp)
        url, db_path = _build_fixture_db(target, tmp_path, "fixture")
        if flatten:
            url, db_path = _flatten_fixture_db(db_path, out_dir)
        solver_cfg = tmp_path / "solver_config"
        solver_cfg.mkdir()
        shutil.copy(TESTS_DIR / "highs.opt", solver_cfg / "highs.opt")
        work = tmp_path / "work"
        work.mkdir()
        if dirty_with:
            _dirty_work_folder(by_name[dirty_with], tmp_path, work, solver_cfg)
        if dirty_sqlite:
            if dirty_sqlite == "self":
                sqlite_src = db_path
            else:
                _, sqlite_src = _build_fixture_db(by_name[dirty_sqlite],
                                                  tmp_path, "sqlite_dirt")
            shutil.copy(sqlite_src, work / "tests.sqlite")
        if axis_enums:
            os.environ["FLEXTOOL_AXIS_ENUMS"] = "1"
        capture["on"] = True
        steps = run_chain_from_db(
            input_db_url=url,
            scenario_name=scenario,
            work_folder=work,
            solver_config_dir=solver_cfg,
            warm=False,
            csv_dump=csv_dump,
        )
        capture["on"] = False
        if autoscale_plan:
            (out_dir / "autoscale_plan.json").write_text(
                json.dumps(_collect_autoscale_plan(work), indent=1,
                           default=repr) + "\n")
        if csv_dump and steps:
            last = next(reversed(list(steps.values())))
            if last.flex_data_provider is not None:
                last.flex_data_provider.snapshot_processed_inputs(work)

    if not manifest:
        print("ERROR: no Problem was built through build_flextool",
              file=sys.stderr)
        return 2
    if counts["builds"] != counts["wrapped"]:
        print(f"ERROR: {counts['builds']} builds ran, {counts['wrapped']} through the capturing wrapper: a caller "
              f"bound build_flextool where the worker did not wrap it", file=sys.stderr)
        return 4
    if pin_failures:
        print("ERROR: " + "\n".join(pin_failures), file=sys.stderr)
        return 3
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=1) + "\n")
    return 0


# ---------------------------------------------------------------------------
# snapshot
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class WorkMode:
    """Work-folder mode of a snapshot (all off = plain)."""
    csv_dump: bool = False
    dirty_with: str = ""    # fixture name, "self" or "" (none)
    dirty_sqlite: str = ""  # fixture name, "self" or "" (none)
    axis_enums: bool = False  # captured run with FLEXTOOL_AXIS_ENUMS=1
    flatten: bool = False     # storages converted by flextool-flatten-storages first

    def describe(self) -> str:
        parts = (["csv-dump"] if self.csv_dump else []) + (
            [f"dirty-with={self.dirty_with}"] if self.dirty_with else []) + (
            [f"dirty-sqlite={self.dirty_sqlite}"] if self.dirty_sqlite else []) + (
            ["axis-enums"] if self.axis_enums else []) + (
            ["flatten"] if self.flatten else [])
        return " ".join(parts) or "plain"

    def worker_args(self, fx: Fixture) -> list[str]:
        """Worker CLI flags; ``self`` resolves to ``fx`` (CSV dirt) or stays
        ``self`` (the worker copies the target's own DB file)."""
        out = ["--csv-dump"] if self.csv_dump else []
        if self.dirty_with:
            out += ["--dirty-with",
                    fx.name if self.dirty_with == "self" else self.dirty_with]
        if self.dirty_sqlite:
            out += ["--dirty-sqlite", self.dirty_sqlite]
        if self.axis_enums:
            out += ["--axis-enums"]
        if self.flatten:
            out += ["--flatten"]
        return out


def _run_fixture(fx: Fixture, out_root: Path,
                 mode: WorkMode = WorkMode(),  # noqa: B008 (frozen dataclass)
                 autoscale_plan: bool = False) -> tuple[str, int, float, str, str]:
    """Run *fx*'s worker; ``(name, exit code, seconds, stderr tail of a failure, the flextool package it
    imported)``."""
    out_dir = out_root / fx.name
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    env = own_tree_env(dict(os.environ))
    env["PYTHONHASHSEED"] = str(secrets.randbelow(2**32 - 1) + 1)
    env["FLEXTOOL_SKIP_SOLVER_PROBE"] = "1"
    # One thread per fixture run (polars and HiGHS), as in the test suite: -j runs
    # fixtures in parallel, so more threads per run only oversubscribe the cores.
    # The LP does not depend on the thread count; setdefault keeps a caller's value.
    env.setdefault("FLEXTOOL_THREADS", "1")
    env.setdefault("POLARS_MAX_THREADS", "1")
    cmd = [sys.executable, str(Path(__file__).resolve()), "_worker",
           "--json", fx.json, "--scenario", fx.scenario,
           "--patch", fx.patch, "--out", str(out_dir),
           *mode.worker_args(fx),
           *(["--autoscale-plan"] if autoscale_plan else [])]
    t0 = time.monotonic()
    proc = subprocess.run(cmd, env={**env, "PYTHONIOENCODING": "utf-8"}, cwd=str(REPO),
                          capture_output=True, text=True, encoding="utf-8", errors="replace")
    dt = time.monotonic() - t0
    (out_dir / "_run.log").write_text(
        f"PYTHONHASHSEED={env['PYTHONHASHSEED']}\nmode={mode.describe()}\n"
        f"exit={proc.returncode}\n"
        f"seconds={dt:.1f}\n--- stdout ---\n{proc.stdout}\n"
        f"--- stderr ---\n{proc.stderr}\n", encoding="utf-8")
    tail = "" if proc.returncode == 0 else proc.stderr.strip()[-2000:]
    engine = next((line[len(ENGINE_LINE):] for line in proc.stdout.splitlines() if line.startswith(ENGINE_LINE)), "")
    return fx.name, proc.returncode, dt, tail, engine


def cmd_snapshot(args: argparse.Namespace) -> int:
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    by_name = _fixture_by_name()
    if args.fixtures:
        names = [n.strip() for n in args.fixtures.split(",") if n.strip()]
        unknown = [n for n in names if n not in by_name]
        if unknown:
            print(f"unknown fixtures: {unknown}", file=sys.stderr)
            return 2
        fixtures = [by_name[n] for n in names]
    else:
        fixtures = list(FIXTURES)
    mode = WorkMode(csv_dump=args.csv_dump, dirty_with=args.dirty_with,
                    dirty_sqlite=args.dirty_sqlite, axis_enums=args.axis_enums,
                    flatten=args.flatten)
    bad = [n for n in (mode.dirty_with, mode.dirty_sqlite)
           if n and n != "self" and n not in by_name]
    if bad:
        print(f"unknown dirt fixtures: {bad}", file=sys.stderr)
        return 2
    run_mode = mode.describe() + (" autoscale-plan" if args.autoscale_plan else "")
    if args.update_current and run_mode != "plain":
        print("--update-current takes plain snapshots only (no work-folder mode, no --autoscale-plan)",
              file=sys.stderr)
        return 2
    try:
        state = current_corpus.tree_state(REPO)
    except (OSError, RuntimeError) as exc:
        if args.update_current:
            print(f"--update-current needs the git state of the checkout: {exc}", file=sys.stderr)
            return 2
        print(f"no provenance.json written: {exc}", file=sys.stderr)
        state = None
    current = Path(args.current_dir) if args.current_dir else current_corpus.default_current_dir()
    if args.update_current:
        print(f"current corpus: {current} (commit {state['commit'][:12]}"
              f"{', DIRTY LP paths: ' + ', '.join(state['dirty_lp_paths']) if state['dirty_lp_paths'] else ''})",
              flush=True)
    print(f"mode: {mode.describe()}", flush=True)
    t0 = time.monotonic()
    failed = []
    with cf.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futs = [pool.submit(_run_fixture, fx, out_root, mode,
                            args.autoscale_plan)
                for fx in fixtures]
        for fut in cf.as_completed(futs):
            name, rc, dt, tail, engine = fut.result()
            n_mps = len(list((out_root / name).glob("*.mps")))
            status = "ok" if rc == 0 else f"FAILED (exit {rc})"
            print(f"{name:45s} {status:16s} {n_mps:3d} mps  {dt:6.1f}s",
                  flush=True)
            if rc != 0:
                failed.append(name)
                print(f"    {tail}", flush=True)
            elif state is not None:
                fx = by_name[name]
                current_corpus.write_provenance(
                    out_root / name, current_corpus.provenance(state, fx.json, fx.scenario, fx.patch, run_mode,
                                                               input_sha256=fixture_input_hash(fx), engine=engine))
                if args.update_current:
                    current_corpus.install(out_root / name, current)
    total = sum(1 for _ in out_root.glob("*/*.mps"))
    print(f"\n{len(fixtures)} fixtures, {total} MPS files, "
          f"{time.monotonic() - t0:.1f}s wall")
    if args.update_current:
        print(f"{len(fixtures) - len(failed)} fixtures installed into {current}"
              + (" (failed ones kept their old entry)" if failed else ""))
    if failed:
        print(f"FAILED: {', '.join(sorted(failed))}", file=sys.stderr)
        return 1
    return 0


# ---------------------------------------------------------------------------
# MPS parsing (free format as written by polar_high's write_mps)
# ---------------------------------------------------------------------------

@dataclass
class MpsModel:
    obj_row: str
    obj_sense: str
    rows: dict[str, str]                       # row -> E/L/G
    cols: dict[str, bool]                      # col -> is_integer
    coefs: dict[tuple[str, str], float]        # (row, col) -> value
    obj: dict[str, float]                      # col -> objective coef
    rhs: dict[str, float]                      # row -> rhs
    obj_rhs: float                             # RHS on the objective row
    ranges: dict[str, float]
    bounds: dict[str, tuple[float, float]]     # col -> (lb, ub)


def parse_mps(path: Path) -> MpsModel:
    rows: dict[str, str] = {}
    cols: dict[str, bool] = {}
    coefs: dict[tuple[str, str], float] = {}
    obj: dict[str, float] = {}
    rhs: dict[str, float] = {}
    ranges: dict[str, float] = {}
    bound_recs: dict[str, list[tuple[str, float | None]]] = defaultdict(list)
    obj_row = ""
    obj_sense = "MIN"
    obj_rhs = 0.0
    section = ""
    integer = False
    with open(path, encoding="utf-8") as fh:
        for raw in fh:
            line = raw.rstrip("\n")
            if not line.strip() or line.startswith("*"):
                continue
            if not line[0].isspace():
                tok = line.split()
                section = tok[0]
                if section == "OBJSENSE" and len(tok) > 1:
                    obj_sense = tok[1]
                continue
            tok = line.split()
            if section == "OBJSENSE":
                obj_sense = tok[0]
            elif section == "ROWS":
                kind, name = tok[0], tok[1]
                if kind == "N":
                    if not obj_row:
                        obj_row = name
                else:
                    rows[name] = kind
            elif section == "COLUMNS":
                if len(tok) >= 3 and tok[1] == "'MARKER'":
                    integer = tok[2] == "'INTORG'"
                    continue
                col = tok[0]
                if col not in cols:
                    cols[col] = integer
                for i in range(1, len(tok) - 1, 2):
                    r, v = tok[i], float(tok[i + 1])
                    if r == obj_row:
                        obj[col] = obj.get(col, 0.0) + v
                    else:
                        coefs[(r, col)] = coefs.get((r, col), 0.0) + v
            elif section == "RHS":
                pairs = tok[1:] if len(tok) % 2 == 1 else tok
                for i in range(0, len(pairs) - 1, 2):
                    r, v = pairs[i], float(pairs[i + 1])
                    if r == obj_row:
                        obj_rhs = v
                    else:
                        rhs[r] = v
            elif section == "RANGES":
                pairs = tok[1:] if len(tok) % 2 == 1 else tok
                for i in range(0, len(pairs) - 1, 2):
                    ranges[pairs[i]] = float(pairs[i + 1])
            elif section == "BOUNDS":
                kind = tok[0]
                col = tok[2]
                val = float(tok[3]) if len(tok) > 3 else None
                bound_recs[col].append((kind, val))
    # a column with no nonzero (no row, no objective) appears only in
    # BOUNDS: declare it (continuous) so it is still compared
    for col in bound_recs:
        if col not in cols:
            cols[col] = False
    inf = math.inf
    bounds: dict[str, tuple[float, float]] = {}
    for col in cols:
        lb, ub = 0.0, inf
        for kind, val in bound_recs.get(col, ()):
            if kind == "UP":
                ub = val
            elif kind == "LO":
                lb = val
            elif kind == "FX":
                lb = ub = val
            elif kind == "FR":
                lb, ub = -inf, inf
            elif kind == "MI":
                lb = -inf
            elif kind == "PL":
                ub = inf
            elif kind == "BV":
                lb, ub = 0.0, 1.0
            elif kind == "LI":
                lb = val
            elif kind == "UI":
                ub = val
            else:
                raise ValueError(f"{path}: unknown bound type {kind!r}")
        bounds[col] = (lb, ub)
    return MpsModel(obj_row, obj_sense, rows, cols, coefs, obj, rhs, obj_rhs,
                    ranges, bounds)


_FAMILY_RE = re.compile(r"^([^\[(]+)")


def family_of(name: str) -> str:
    m = _FAMILY_RE.match(name)
    return m.group(1) if m else name


def _close(a: float, b: float, rtol: float) -> bool:
    if a == b:
        return True
    if rtol == 0.0 or math.isinf(a) or math.isinf(b):
        return False
    return abs(a - b) <= rtol * max(abs(a), abs(b))


def canonical_diff(a: MpsModel, b: MpsModel, rtol: float,
                   off_a: float, off_b: float) -> list[str]:
    """Return human-readable differences (empty list == equivalent)."""
    msgs: list[str] = []
    fam: dict[str, defaultdict] = defaultdict(lambda: defaultdict(int))

    if a.obj_sense != b.obj_sense:
        msgs.append(f"objective sense {a.obj_sense} != {b.obj_sense}")
    if not _close(off_a + a.obj_rhs, off_b + b.obj_rhs, rtol):
        msgs.append(f"objective constant {off_a + a.obj_rhs!r} != "
                    f"{off_b + b.obj_rhs!r}")

    for r in a.rows.keys() - b.rows.keys():
        fam[family_of(r)]["rows only in base"] += 1
    for r in b.rows.keys() - a.rows.keys():
        fam[family_of(r)]["rows only in new"] += 1
    for r in a.rows.keys() & b.rows.keys():
        if a.rows[r] != b.rows[r]:
            fam[family_of(r)]["sense differs"] += 1
        if not _close(a.rhs.get(r, 0.0), b.rhs.get(r, 0.0), rtol):
            fam[family_of(r)]["rhs differs"] += 1
        ra, rb = a.ranges.get(r), b.ranges.get(r)
        if (ra is None) != (rb is None) or (
                ra is not None and not _close(ra, rb, rtol)):
            fam[family_of(r)]["range differs"] += 1

    for c in a.cols.keys() - b.cols.keys():
        fam["col:" + family_of(c)]["cols only in base"] += 1
    for c in b.cols.keys() - a.cols.keys():
        fam["col:" + family_of(c)]["cols only in new"] += 1
    for c in a.cols.keys() & b.cols.keys():
        f = "col:" + family_of(c)
        if a.cols[c] != b.cols[c]:
            fam[f]["integrality differs"] += 1
        la, ua = a.bounds[c]
        lb, ub = b.bounds[c]
        if not (_close(la, lb, rtol) and _close(ua, ub, rtol)):
            fam[f]["bounds differ"] += 1
    for c in a.obj.keys() | b.obj.keys():
        if not _close(a.obj.get(c, 0.0), b.obj.get(c, 0.0), rtol):
            fam["col:" + family_of(c)]["objective coef differs"] += 1

    for key in a.coefs.keys() | b.coefs.keys():
        va, vb = a.coefs.get(key), b.coefs.get(key)
        f = family_of(key[0])
        if va is None:
            fam[f]["coef only in new"] += 1
        elif vb is None:
            fam[f]["coef only in base"] += 1
        elif not _close(va, vb, rtol):
            fam[f]["coef differs"] += 1

    for f in sorted(fam):
        detail = ", ".join(f"{k}={v}" for k, v in sorted(fam[f].items()))
        msgs.append(f"{f}: {detail}")
    return msgs


# ---------------------------------------------------------------------------
# compare
# ---------------------------------------------------------------------------

def _offsets(fixture_dir: Path) -> dict[str, float]:
    mf = fixture_dir / "manifest.json"
    if not mf.is_file():
        return {}
    return {e["file"]: float(e["obj_offset"])
            for e in json.loads(mf.read_text())}


#: The slack columns of a storage node, by the side the flattening report names.
SLACK_COLUMNS = {"up": "vq_state_up", "down": "vq_state_down"}


def flatten_name_map(fixture_dir: Path) -> tuple[dict[str, str], set[tuple[str, str]]]:
    """``(renames, dropped)`` of a ``--flatten`` snapshot's ``flatten.json``: each old entity name -> its internal
    name, and ``(slack column family, old node)`` of each slack the converted storage no longer has."""
    report = fixture_dir / "flatten.json"
    if not report.is_file():
        return {}, set()
    renames: dict[str, str] = {}
    dropped: set[tuple[str, str]] = set()
    for conv in json.loads(report.read_text(encoding="utf-8"))["converted"].values():
        renames.update(conv["renames"])
        dropped |= {(SLACK_COLUMNS[side], conv["old_node"]) for side in conv["dropped_slack"]}
    return renames, dropped


def _rename(name: str, renames: dict[str, str]) -> str:
    head, sep, rest = name.partition("[")
    if not sep:
        return name
    inner, close, tail = rest.rpartition("]")
    return f"{head}[{','.join(renames.get(t, t) for t in inner.split(','))}]{tail}" if close else name


def renamed_model(m: MpsModel, renames: dict[str, str], dropped: set[tuple[str, str]]) -> MpsModel:
    """*m* with every index token of its row and column names renamed by *renames*, and the columns whose
    ``(family, first index)`` is in *dropped* removed (with their coefficients)."""
    if not renames and not dropped:
        return m

    def gone(col: str) -> bool:
        head, _sep, rest = col.partition("[")
        return (head, rest.split(",")[0].rstrip("]")) in dropped

    def rn(name: str) -> str:
        return _rename(name, renames)

    keep = {c for c in m.cols if not gone(c)}
    return MpsModel(
        m.obj_row, m.obj_sense, {rn(r): k for r, k in m.rows.items()},
        {rn(c): v for c, v in m.cols.items() if c in keep},
        {(rn(r), rn(c)): v for (r, c), v in m.coefs.items() if c in keep},
        {rn(c): v for c, v in m.obj.items() if c in keep}, {rn(r): v for r, v in m.rhs.items()}, m.obj_rhs,
        {rn(r): v for r, v in m.ranges.items()}, {rn(c): v for c, v in m.bounds.items() if c in keep})


def _definition(fx: Fixture | None) -> tuple[tuple[str, str, str] | None, str | None]:
    """``(definition, input hash)`` of a fixture of today's set for ``StalenessChecker.warnings`` (``(None, None)``:
    not in the set)."""
    if fx is None:
        return None, None
    return (fx.json, fx.scenario, fx.patch), fixture_input_hash(fx)


def _print_staleness(current: Path, names: list[str]) -> None:
    """One line per corpus entry of *names* that may not be the LP of HEAD, with the reasons."""
    checker = current_corpus.StalenessChecker(REPO)
    by_name = _fixture_by_name()
    n_stale = 0
    for name in names:
        if not (current / name / "manifest.json").is_file():
            continue
        fx = by_name.get(name)
        why = checker.warnings(current_corpus.read_provenance(current / name),
                               *_definition(fx))
        if why:
            n_stale += 1
            print(f"STALE BASE {name}: " + " | ".join(why))
    print(f"current corpus {current}: {n_stale} of {len(names)} compared entries may be stale\n")


def cmd_compare(args: argparse.Namespace) -> int:
    if args.against_current:
        if args.new_dir:
            print("compare --against-current NEW takes one snapshot folder", file=sys.stderr)
            return 2
        base = Path(args.current_dir) if args.current_dir else current_corpus.default_current_dir()
        new = Path(args.base_dir)
        if not args.fixtures and new.is_dir():
            # a partial NEW is compared with its own fixtures only
            # (by its _run.log: a fixture that failed has no manifest.json and is reported MISSING)
            args.fixtures = ",".join(sorted(p.parent.name for p in new.glob("*/_run.log")))
        current_corpus.recover(base)
        if base.is_dir():
            _print_staleness(base, [n.strip() for n in args.fixtures.split(",") if n.strip()])
    elif args.new_dir:
        base, new = Path(args.base_dir), Path(args.new_dir)
    else:
        print("compare takes BASE NEW (or --against-current NEW)", file=sys.stderr)
        return 2
    if args.name_map and not args.canonical:
        print("--name-map needs --canonical", file=sys.stderr)
        return 2
    for d in (base, new):
        if not d.is_dir():
            print(f"not a directory: {d}", file=sys.stderr)
            return 2
    rel_a = {p.relative_to(base) for pat in ("*/*.mps", "*/manifest.json")
             for p in base.glob(pat)}
    rel_b = {p.relative_to(new) for pat in ("*/*.mps", "*/manifest.json")
             for p in new.glob(pat)}
    n_same = n_diff = n_missing = 0
    if args.fixtures:
        wanted = {n.strip() for n in args.fixtures.split(",") if n.strip()}
        rel_a = {r for r in rel_a if r.parts[0] in wanted}
        rel_b = {r for r in rel_b if r.parts[0] in wanted}
    else:
        # every fixture either side ran: a run that failed (in one snapshot or both) left no manifest.json
        wanted = {p.parent.name for d in (base, new) for p in d.glob("*/_run.log")} | {r.parts[0] for r in rel_a | rel_b}
    for name in sorted(wanted):
        for label, d in (("base", base), ("new", new)):
            if not (d / name / "manifest.json").is_file():
                print(f"MISSING fixture in {label}: {name}")
                n_missing += 1
    for rel in sorted(rel_a | rel_b):
        pa, pb = base / rel, new / rel
        if rel not in rel_b:
            print(f"MISSING in new : {rel}")
            n_missing += 1
            continue
        if rel not in rel_a:
            print(f"MISSING in base: {rel}")
            n_missing += 1
            continue
        if not args.canonical:
            same = pa.read_bytes() == pb.read_bytes()
            print(f"{'identical' if same else 'DIFFERENT'}  {rel}")
            n_same += same
            n_diff += not same
            continue
        if rel.name == "manifest.json":
            # solve order / names matter; offsets are checked per MPS
            ma = [(e["file"], e["solve"]) for e in json.loads(pa.read_text())]
            mb = [(e["file"], e["solve"]) for e in json.loads(pb.read_text())]
            same = sorted(ma) == sorted(mb)
            print(f"{'equivalent' if same else 'DIFFERENT'}  {rel}")
            n_same += same
            n_diff += not same
            continue
        off_a = _offsets(pa.parent).get(rel.name, 0.0)
        off_b = _offsets(pb.parent).get(rel.name, 0.0)
        model_a = parse_mps(pa)
        if args.name_map:
            renames, dropped = flatten_name_map(pb.parent)
            model_a = renamed_model(model_a, renames, dropped)
        msgs = canonical_diff(model_a, parse_mps(pb), args.rtol,
                              off_a, off_b)
        if msgs:
            n_diff += 1
            print(f"DIFFERENT   {rel}")
            for m in msgs:
                print(f"    {m}")
        else:
            n_same += 1
            print(f"equivalent  {rel}")
    label = "equivalent" if args.canonical else "identical"
    print(f"\n{n_same} {label}, {n_diff} different, {n_missing} missing")
    if not wanted:
        print("nothing compared: neither folder holds a fixture snapshot", file=sys.stderr)
        return 1
    n_plan = _compare_autoscale_plans(base, new, args) if args.autoscale_plan else 0
    return 0 if (n_diff == 0 and n_missing == 0 and n_plan == 0) else 1


def _compare_autoscale_plans(base: Path, new: Path, args: argparse.Namespace) -> int:
    """Print every solve whose autoscale decision (PLAN_DECISION_KEYS)
    differs between the two snapshots; return the number of differences
    (a missing plan file or solve counts as one)."""
    wanted = ({n.strip() for n in args.fixtures.split(",") if n.strip()}
              if args.fixtures else None)
    names = sorted({p.parent.name for d in (base, new)
                    for p in d.glob("*/autoscale_plan.json")})
    if wanted is not None:
        names = [n for n in names if n in wanted]
    n_diff = n_same = 0
    print("\nautoscale decisions:")
    for name in names:
        plans = []
        for d in (base, new):
            f = d / name / "autoscale_plan.json"
            plans.append({e["solve"]: e for e in json.loads(f.read_text())}
                         if f.is_file() else None)
        if plans[0] is None or plans[1] is None:
            print(f"PLAN MISSING in {'base' if plans[0] is None else 'new'}: {name}")
            n_diff += 1
            continue
        for solve in sorted(set(plans[0]) | set(plans[1])):
            a, b = plans[0].get(solve), plans[1].get(solve)
            if a is None or b is None:
                print(f"PLAN MISSING in {'base' if a is None else 'new'}: {name}/{solve}")
                n_diff += 1
                continue
            changed = [f"{k} {a.get(k)!r} -> {b.get(k)!r}"
                       for k in PLAN_DECISION_KEYS
                       if a.get(k) != b.get(k)
                       and not (k == "guard" and a.get(k) is None)]
            if changed:
                print(f"PLAN DIFFERENT  {name}/{solve}: " + "; ".join(changed))
                n_diff += 1
            else:
                n_same += 1
    print(f"{n_same} solves with the same decision, {n_diff} different")
    return n_diff


# ---------------------------------------------------------------------------
# coverage
# ---------------------------------------------------------------------------

def constraint_universe() -> dict[str, str]:
    """Equation family name -> its source file, for every name of every ``EQ.`` header (the formulation page's
    reader, ``flextool.docs_build.formulation``: every family the model declares, ``_coarse`` twins included)."""
    from flextool.docs_build.formulation import all_headers

    out: dict[str, str] = {}
    for header in all_headers():
        if header.kind == "EQ":
            for name in header.names:
                out.setdefault(name, header.file.removeprefix("flextool/engine/"))
    return out


def _row_families(mps: Path) -> set[str]:
    fams: set[str] = set()
    section = ""
    with open(mps, encoding="utf-8") as fh:
        for line in fh:
            if line and not line[0].isspace():
                section = line.split()[0] if line.strip() else section
                if section != "ROWS" and fams:
                    break
                continue
            if section == "ROWS":
                tok = line.split()
                if tok and tok[0] != "N":
                    fams.add(family_of(tok[1]))
    return fams


def cmd_coverage(args: argparse.Namespace) -> int:
    """Each equation family -> the fixtures of the snapshot that emit a row of it; exit 1 when a family has none
    (a change to it would pass ``compare`` byte-identical by construction)."""
    root = Path(args.snapshot_dir)
    seen: dict[str, set[str]] = defaultdict(set)
    for mps in sorted(root.glob("*/*.mps")):
        for fam in _row_families(mps):
            seen[fam].add(mps.parent.name)
    if not seen:
        print(f"no MPS rows under {root}", file=sys.stderr)
        return 2
    universe = constraint_universe()
    missing = []
    print(f"{'family':56s} {'source':34s} fixtures")
    for fam in sorted(universe, key=lambda n: (universe[n], n)):
        fx = sorted(seen.get(fam, ()))
        if not fx:
            missing.append(fam)
        shown = ", ".join(fx[:6]) + (f", +{len(fx) - 6}" if len(fx) > 6 else "")
        print(f"{fam:56s} {universe[fam]:34s} {shown or '-- NOT COVERED --'}")
    extra = sorted(set(seen) - set(universe))
    if extra:
        print("\nrow families without an EQ. header:")
        for fam in extra:
            print(f"  {fam}: {', '.join(sorted(seen[fam])[:6])}")
    print(f"\n{len(universe) - len(missing)}/{len(universe)} families covered, {len(missing)} not covered")
    if missing:
        by_file: dict[str, list[str]] = defaultdict(list)
        for fam in missing:
            by_file[universe[fam]].append(fam)
        print("NOT COVERED:")
        for fname, fams in sorted(by_file.items()):
            print(f"  {fname} ({len(fams)}): {', '.join(fams)}")
        return 1
    return 0


def cmd_current(args: argparse.Namespace) -> int:
    """The corpus state: each entry's commit and staleness reasons, and the fixtures it lacks."""
    current = Path(args.current_dir) if args.current_dir else current_corpus.default_current_dir()
    if args.install:
        src = Path(args.install)
        dirs = sorted(p.parent for p in src.glob("*/provenance.json"))
        refused = [(d.name, why) for d in dirs if (why := current_corpus.installable(d))]
        older = [d for d in dirs if current_corpus.is_older(d, current / d.name)]
        for d in older:
            print(f"kept the corpus entry of {d.name}: {src} holds an older snapshot of it")
        dirs = [d for d in dirs if d not in older]
        if refused or not (dirs or older):
            for name, why in refused:
                print(f"not installable: {name}: {why}", file=sys.stderr)
            if not dirs:
                print(f"no snapshot with provenance.json in {src}", file=sys.stderr)
            return 2
        for d in dirs:
            current_corpus.install(d, current)
        print(f"{len(dirs)} fixtures installed into {current}\n")
    names = current_corpus.corpus_fixtures(current)
    checker = current_corpus.StalenessChecker(REPO)
    by_name = _fixture_by_name()
    print(f"current corpus: {current}\nHEAD {checker.head[:12]}\n")
    commits: dict[str, int] = defaultdict(int)
    n_stale = 0
    for name in names:
        record = current_corpus.read_provenance(current / name)
        fx = by_name.get(name)
        why = checker.warnings(record, *_definition(fx))
        commit = record["commit"][:12] if record else "?"
        commits[commit] += 1
        n_stale += bool(why)
        if why or args.verbose:
            print(f"{name:45s} {commit}  {'STALE: ' + ' | '.join(why) if why else 'current'}")
    missing = sorted(set(by_name) - set(names))
    print(f"\n{len(names)} entries, {n_stale} stale, {len(missing)} fixtures of the set missing")
    for commit, n in sorted(commits.items(), key=lambda kv: -kv[1]):
        print(f"  {n:4d} at {commit}")
    if missing and (args.verbose or len(missing) <= 20):
        print("missing: " + ", ".join(missing))
    return 0


def cmd_list(_args: argparse.Namespace) -> int:
    for f in FIXTURES:
        patch = "" if f.patch == "none" else f"  patch={f.patch}"
        print(f"{f.name:45s} {f.json}:{f.scenario}{patch}")
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    current_dir_help = (f"current corpus folder (default: ${current_corpus.CURRENT_ENV}, else "
                        "<FlexTool user cache folder>/lpsnap/current)")

    sp = sub.add_parser("snapshot", help="write named MPS per fixture")
    sp.add_argument("out_dir")
    sp.add_argument("--fixtures", default="",
                    help="comma-separated subset of fixture names")
    sp.add_argument("-j", "--jobs", type=int,
                    default=max(1, min(8, (os.cpu_count() or 2) // 2)))
    sp.add_argument("--csv-dump", action="store_true",
                    help="run with csv_dump=True + provider snapshot")
    sp.add_argument("--dirty-with", default="", metavar="FIXTURE|self",
                    help="first run FIXTURE in the work folder and leave its "
                         "CSVs (no tests.sqlite)")
    sp.add_argument("--dirty-sqlite", default="", metavar="FIXTURE|self",
                    help="copy FIXTURE's DB to work/tests.sqlite (no CSVs)")
    sp.add_argument("--axis-enums", action="store_true",
                    help="captured run with FLEXTOOL_AXIS_ENUMS=1 (axis-Enum mode)")
    sp.add_argument("--autoscale-plan", action="store_true",
                    help="also write <fixture>/autoscale_plan.json: each solve's "
                         "Layer 3 decision and scaling-guard verdict")
    sp.add_argument("--flatten", action="store_true",
                    help="convert the storages that qualify with "
                         "flextool-flatten-storages before the run "
                         "(<fixture>/flatten.json is its report)")
    sp.add_argument("--update-current", action="store_true",
                    help="also install each fixture that succeeded into the current corpus, "
                         "replacing its old entry (plain mode only)")
    sp.add_argument("--current-dir", default="", help=current_dir_help)
    sp.set_defaults(func=cmd_snapshot)

    sp = sub.add_parser("compare", help="compare two snapshots")
    sp.add_argument("base_dir", metavar="BASE", help="BASE snapshot (NEW with --against-current)")
    sp.add_argument("new_dir", metavar="NEW", nargs="?", default="", help="NEW snapshot")
    sp.add_argument("--against-current", action="store_true",
                    help="BASE is the current corpus; compare NEW's fixtures (or --fixtures) and "
                         "warn per fixture whose stored entry may be stale")
    sp.add_argument("--current-dir", default="", help=current_dir_help)
    sp.add_argument("--canonical", action="store_true",
                    help="compare up to row/column permutation, by name")
    sp.add_argument("--rtol", type=float, default=0.0,
                    help="relative float tolerance (canonical mode)")
    sp.add_argument("--fixtures", default="",
                    help="comma-separated fixture dirs to compare (each must "
                         "exist in both)")
    sp.add_argument("--autoscale-plan", action="store_true",
                    help="also diff autoscale_plan.json (the Layer 3 decision and "
                         "the scaling-guard verdict per solve; a base without a "
                         "verdict matches any)")
    sp.add_argument("--name-map", action="store_true",
                    help="(with --canonical, NEW a --flatten snapshot) rename "
                         "BASE's converted entities to their internal names and "
                         "drop the slack columns each flatten.json lists")
    sp.set_defaults(func=cmd_compare)

    sp = sub.add_parser("coverage", help="constraint family -> fixtures")
    sp.add_argument("snapshot_dir")
    sp.set_defaults(func=cmd_coverage)

    sp = sub.add_parser("current", help="state of the current corpus: commit and staleness per fixture")
    sp.add_argument("--current-dir", default="", help=current_dir_help)
    sp.add_argument("-v", "--verbose", action="store_true", help="also list the entries that are current")
    sp.add_argument("--install", default="", metavar="OUT",
                    help="first install the fixtures of snapshot OUT (plain, with provenance.json) into the "
                         "corpus, replacing their old entries")
    sp.set_defaults(func=cmd_current)

    sp = sub.add_parser("list", help="list the fixture set")
    sp.set_defaults(func=cmd_list)

    sp = sub.add_parser("_worker", help=argparse.SUPPRESS)
    sp.add_argument("--json", required=True)
    sp.add_argument("--scenario", required=True)
    sp.add_argument("--patch", default="none")
    sp.add_argument("--out", required=True)
    sp.add_argument("--csv-dump", action="store_true")
    sp.add_argument("--dirty-with", default="")
    sp.add_argument("--dirty-sqlite", default="")
    sp.add_argument("--axis-enums", action="store_true")
    sp.add_argument("--autoscale-plan", action="store_true")
    sp.add_argument("--flatten", action="store_true")
    sp.set_defaults(func=lambda a: _worker(
        a.json, a.scenario, a.patch, Path(a.out), csv_dump=a.csv_dump,
        dirty_with=a.dirty_with, dirty_sqlite=a.dirty_sqlite,
        axis_enums=a.axis_enums, autoscale_plan=a.autoscale_plan,
        flatten=a.flatten))

    args, extra = ap.parse_known_args(argv)
    if args.cmd == "compare" and not args.new_dir and len(extra) == 1 and not extra[0].startswith("-"):
        # NEW after an option (``compare BASE --canonical NEW``): argparse gives the optional second positional
        # nothing once an option splits the positionals
        args.new_dir = extra[0]
    elif extra:
        ap.error(f"unrecognized arguments: {' '.join(extra)}")
    return int(args.func(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
