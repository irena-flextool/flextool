"""Plot snapshot harness: prove a change of the plot code leaves the plot plans, the PNGs and the plot-data CSVs as
they were, or show every difference.

Usage::

    # solve every fixture, keep the results in OUT/solved, plot them
    python tools/plot_snapshot.py snapshot OUT
    # plot another version's results again (no solver: only the plot code can differ)
    python tools/plot_snapshot.py snapshot NEW --solved BASE/solved [--fixtures a,b] [-j N]

    # plans within rtol 1e-12, PNGs pixel by pixel, CSVs byte by byte; exit 1 on any difference
    python tools/plot_snapshot.py compare BASE NEW [--fixtures a,b]
    # a fixture on one side only fails, unless --fixtures names what to compare; -v lists every single difference
    # NEW draws the PNGs of these chart types from the plans: compare those with BASE's figures drawn from plans
    python tools/plot_snapshot.py compare BASE NEW --png-from-plans lines,stack[,bar]

    # the PNGs of one snapshot against its own figures drawn from the plans
    python tools/plot_snapshot.py live-vs-plan OUT
    # where the plans of a snapshot break the ordering rule (exit 1 when they do)
    python tools/plot_snapshot.py order OUT

    # plot some fixtures again, or new ones, into a snapshot of the same version
    python tools/plot_snapshot.py snapshot OUT --solved OUT/solved --fixtures a,b

    python tools/plot_snapshot.py list

``compare`` names the kind of every difference: ``CONTENT``, ``PALETTE`` (labels swapped colours because the legend order
changed) or ``ORDER`` (``plot_snapshot_parts/classify.py``).

What a snapshot holds
---------------------
``provenance.json``
    Commit, git hash of the ``flextool/`` folder, dirty files, library versions, matplotlib settings file and the input hash of every fixture.
``solved/<fixture>/``
    ``results/``, the result folder a run writes (parquets, no plans); ``tables.pickle``, the result tables the run
    itself plotted; ``native/``, the plots of that run; and its provenance.  A later plot starts from a copy of the
    result folder through the replay mode of ``write_outputs``, with the tables of ``tables.pickle`` in place of the
    ones it reads back: a table read from parquet has the same labels and values, but pandas orders some of its plots
    differently (the ``*_replot`` fixtures plot those).  ``snapshot`` compares the plots with ``native/`` after solving,
    so they are known to be the run's.
``plots/<fixture or comparison>/``
    ``plans/``: every plan in the storage-independent form of ``plot_snapshot_parts/plan_form.py``.
    ``live/``: the PNGs and plot-data CSVs the run or the comparison wrote, all plot configurations on.
    ``plan/``: the same plots drawn from the saved plans by ``build_figure_from_plan``, under the same file names; a
    time chart shows the PNGs' row window (``PLOT_ROWS``).
    ``figures.json`` in both: size, titles, limits, ticks and legend of every figure, to say why two PNGs differ.
    ``viewer/`` (comparisons): the plans the result viewer computes in memory, by its own methods
    (``plot_snapshot_parts/viewer_plans.py``), in the same form, and the messages it shows in place of a plot.
    ``available.json`` (the viewer's plan list), ``axis_bounds.json`` (its shared axis bounds), ``order.json`` (the
    findings of the ordering rule) and ``plots.json`` (which plan each file of ``plan/`` shows).

A run touches none of the user's own folders: home, settings and cache are temporary folders for the whole run, as in the
tests (``tests/user_dirs_guard.py``), and a snapshot or difference pictures inside FlexTool's user folders are refused
(BASE may lie there: it is only read).

Every fixture is plotted in its own process with a random ``PYTHONHASHSEED``, so two snapshots of one version also show
that the plots do not depend on hash order.  The tool plots with the checkout it is in (as ``tools/lp_snapshot.py``).
Only ``plot_snapshot_parts/plan_reader.py`` knows how a plan is stored.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import datetime as _dt
import importlib.metadata
import json
import os
import pickle
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lp_snapshot_current as current_corpus  # noqa: E402
from lp_snapshot import (  # noqa: E402  (puts this checkout first on sys.path)
    ENGINE_LINE,
    _build_fixture_db,
    fixture_input_hash,
    own_engine_path,
    own_tree_env,
)
from lp_snapshot_fixtures._common import REPO, TESTS_DIR  # noqa: E402
from tests import user_dirs_guard  # noqa: E402
from output_snapshot import OUTPUT_CONFIG, _run_cli_like  # noqa: E402
from plot_snapshot_parts import classify, images, order_check, plan_form, plan_reader, viewer_plans  # noqa: E402
from plot_snapshot_parts.fixtures import (  # noqa: E402
    COMPARISONS,
    REPLOTS,
    SCENARIOS,
    WITH_SETTINGS,
    fixture,
    folder,
    needed_solves,
    source,
    write_plot_settings,
)

#: The time rows a PNG shows (the default of ``write_outputs``).
PLOT_ROWS = (0, 167)
LIBRARIES = ("matplotlib", "numpy", "pandas", "polars", "pyarrow", "pillow")
CHART_TYPES = ("lines", "stack", "bar")


# ---------------------------------------------------------------------------
# Worker: one fixture or comparison
# ---------------------------------------------------------------------------

def _plot_settings() -> dict:
    """``{result key: {configuration name: its settings}}`` of ``default_plots.yaml``."""
    from flextool._yaml_file import load_yaml_file
    from flextool.plot_outputs.config import _is_single_config, flatten_new_format

    flat = flatten_new_format(load_yaml_file(OUTPUT_CONFIG)["plots"])
    return {key: {"default": entry} if _is_single_config(entry) else entry for key, entry in flat.items()}


def _all_configs(settings: dict) -> list[str]:
    return sorted({name for entry in settings.values() for name in entry})


class _FigureLog:
    """Records the description of every figure saved while it is active, by file name."""

    def __init__(self) -> None:
        self.figures: dict[str, dict] = {}

    def __enter__(self) -> _FigureLog:
        from matplotlib.figure import Figure

        self._savefig = original = Figure.savefig

        def savefig(figure, target, *args, **kwargs):
            result = original(figure, target, *args, **kwargs)
            self.figures[Path(target).name] = images.describe_figure(figure)
            return result
        Figure.savefig = savefig
        return self

    def __exit__(self, *exc) -> None:
        from matplotlib.figure import Figure

        Figure.savefig = self._savefig


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")


def _copy_drawn(src: Path, dst: Path, figures: dict) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for path in sorted(src.iterdir()):
        if path.suffix in (".png", ".csv"):
            shutil.copy(path, dst / path.name)
    _write_json(dst / "figures.json", dict(sorted(figures.items())))


def _keep_tables(path: Path) -> None:
    """Make this process's ``write_outputs`` write its result tables to *path*, as they are when it starts writing
    (its last step before that is ``hide_internal_entities``)."""
    from flextool.process_outputs import write_outputs as module

    finish = module.hide_internal_entities

    def finish_and_keep(results, *args, **kwargs):
        out = finish(results, *args, **kwargs)
        path.write_bytes(pickle.dumps(results))
        return out
    module.hide_internal_entities = finish_and_keep


def _use_tables(path: Path) -> list[str]:
    """Make this process's ``write_outputs`` replay use the tables of :func:`_keep_tables` instead of the parquets.
    The returned list gets the name of every table it takes: empty after the replay, it read them in another way."""
    from flextool.process_outputs import write_outputs as module

    tables = pickle.loads(path.read_bytes())
    if not callable(getattr(module, "_replay_table", None)):
        raise RuntimeError("write_outputs has no _replay_table: the tables of a run cannot be plotted again")
    taken: list[str] = []

    def table(file):
        taken.append(Path(file).stem)
        return tables[taken[-1]]
    module._replay_table = table
    return taken


def _solve(name: str, out: Path) -> None:
    """Run fixture *name* as the command line does, plots on; its result folder goes to *out*, its plots to
    ``out/native``."""
    fx = fixture(name)
    with tempfile.TemporaryDirectory(prefix="plot_snapshot_") as tmp:
        tmp_path = Path(tmp)
        url, _ = _build_fixture_db(fx, tmp_path, "fixture")
        solver_cfg = tmp_path / "solver_config"
        solver_cfg.mkdir()
        shutil.copy(TESTS_DIR / "highs.opt", solver_cfg / "highs.opt")
        work = tmp_path / "work"
        work.mkdir()
        settings = _plot_settings()
        _keep_tables(out / "tables.pickle")
        with _FigureLog() as log:
            _run_cli_like(url, fx.scenario, work, solver_cfg, output_options={
                "write_methods": ["parquet", "plot"], "active_configs": _all_configs(settings),
                "plot_rows": PLOT_ROWS, "write_plot_data": True})
        project = work / "out"
        results = project / "output_parquet" / fx.scenario
        _keep_plots(results, project / "output_plots" / fx.scenario, log.figures, out / "native", settings,
                    {name: results}, project, draw_plans=False)
        shutil.copytree(results, out / "results", ignore=shutil.ignore_patterns("plot_plans"))


def _project_copy(solved: Path, names: list[str], project: Path) -> dict[str, Path]:
    """The result folders of *names* copied into *project*; fixture name -> its folder."""
    out = {}
    for name in names:
        out[name] = project / "output_parquet" / folder(name)
        shutil.copytree(solved / name / "results", out[name])
    return out


def _plot_scenario(name: str, solved: Path, out: Path) -> None:
    from flextool.process_outputs.write_outputs import write_outputs

    settings, origin = _plot_settings(), source(name)
    taken = None if name in REPLOTS else _use_tables(solved / origin / "tables.pickle")
    with tempfile.TemporaryDirectory(prefix="plot_snapshot_") as tmp:
        project = Path(tmp) / "project"
        results = _project_copy(solved, [origin], project)
        write_plot_settings(name, project)
        with _FigureLog() as log:
            write_outputs(folder(origin), output_config_path=str(OUTPUT_CONFIG), output_location=str(project),
                          subdir=folder(origin), read_parquet_dir=str(results[origin]), write_methods=["plot"],
                          active_configs=_all_configs(settings), plot_rows=PLOT_ROWS, write_plot_data=True)
        if taken == []:
            raise RuntimeError("write_outputs did not call _replay_table: it plotted the parquet files, not the tables "
                               "of the run")
        _keep_plots(results[origin], project / "output_plots" / folder(origin), log.figures, out, settings, results,
                    project)


def _plot_comparison(name: str, solved: Path, out: Path) -> None:
    from flextool.process_outputs.write_outputs import write_outputs
    from flextool.scenario_comparison.orchestrator import _derive_comparison_settings, run

    single = _plot_settings()
    with tempfile.TemporaryDirectory(prefix="plot_snapshot_") as tmp:
        project = Path(tmp) / "project"
        members = [folder(m) for m in COMPARISONS[name]]
        results = _project_copy(solved, list(COMPARISONS[name]), project)
        write_plot_settings(name, project)
        combined, plots = project / "output_parquet_comparison", project / "output_plot_comparisons"
        with _FigureLog() as log:
            run(db_url=None, parquet_subdir="output_parquet", plot_dir=str(plots),
                output_config_path=str(OUTPUT_CONFIG), active_configs=_all_configs(single), plot_rows=list(PLOT_ROWS),
                write_to_xlsx=False, write_dispatch_xlsx=False, dispatch_plots=True,
                scenario_folders={m: str(project) for m in members}, write_plot_data=True,
                comparison_parquet_dir=str(combined))
        _keep_plots(combined, plots, log.figures, out, _derive_comparison_settings(_plot_settings()), results, project)
        # The viewer reads the scenarios' own plans and shared axis bounds, which their runs write.
        for member in members:
            write_outputs(member, output_config_path=str(OUTPUT_CONFIG), output_location=str(project), subdir=member,
                          read_parquet_dir=str(project / "output_parquet" / member), write_methods=[],
                          active_configs=["default"], plot_rows=PLOT_ROWS)
        _keep_viewer_plans(project, members, results, out)


def _keep_viewer_plans(project: Path, members: list[str], results: dict[str, Path], out: Path) -> None:
    """``viewer/`` (module text); the order findings of its plans are added to ``order.json``."""
    from flextool.scenario_comparison.orchestrator import _derive_comparison_settings

    single, compared = _plot_settings(), _derive_comparison_settings(_plot_settings())
    messages: dict[str, dict[str, str]] = {}
    findings = _read_json(out / "order.json")
    for kind, key, sub, plan in viewer_plans.viewer_plans(project, members, OUTPUT_CONFIG):
        if isinstance(plan, str):
            if plan.startswith("Plot error"):
                raise RuntimeError(f"the viewer cannot build {kind} {key}/{sub}: {plan}")
            messages.setdefault(kind, {})[f"{key}__{sub}"] = plan
            continue
        form = plan_reader.plan_form(key, sub, plan)
        plan_form.save_form(form, out / "viewer" / kind, form.name)
        member = kind.removesuffix("_saved")
        shown = results if kind == "comparison" else {member: project / "output_parquet" / member}
        rule = _rule(key, (compared if kind == "comparison" else single)[key][sub], shown, project)
        findings += [{**f, "plan": f"viewer/{kind}/{f['plan']}"} for f in order_check.check_plan(form, rule)]
    _write_json(out / "viewer" / "messages.json", messages)
    _write_json(out / "order.json", findings)


def _keep_plots(plan_home: Path, plot_dir: Path, figures: dict, out: Path, settings: dict,
                results: dict[str, Path], project: Path, *, draw_plans: bool = True) -> None:
    """Write the ``plots/<name>`` part of a snapshot (module text) from a finished run: the plans in
    ``plan_home/plot_plans``, the PNGs and CSVs in *plot_dir*, the result folders *results* the plots draw."""
    _copy_drawn(plot_dir, out / "live", figures)
    plan_dir = plan_home / "plot_plans"
    available: dict[str, list] = {}
    for key, sub in json.loads((plan_dir / "_availability.json").read_text(encoding="utf-8"))["available"]:
        available.setdefault(key, []).append(sub)
    _write_json(out / "available.json", dict(sorted(available.items())))
    bounds = project / "output_parquet" / "_axis_bounds.json"
    if draw_plans and bounds.is_file():
        _write_json(out / "axis_bounds.json", json.loads(bounds.read_text(encoding="utf-8")))

    plans: dict[tuple[str, str], list] = {}             # (result key, configuration) -> its plans, member by member
    findings: list[dict] = []
    rules: dict[tuple[str, str], order_check.PlotRule] = {}
    for key, sub, plan in plan_reader.read_plans(plan_dir):
        config = sub.split("__")[0]
        form = plan_reader.plan_form(key, sub, plan)
        plan_form.save_form(form, out / "plans", form.name)
        plans.setdefault((key, config), []).append((form, plan))
        if (key, config) not in rules:
            rules[key, config] = _rule(key, settings[key][config], results, project)
        findings += order_check.check_plan(form, rules[key, config])
    for (key, config), rule in rules.items():
        findings += _member_order(key, config, available[key], rule, settings[key][config])
    _write_json(out / "order.json", findings)
    if draw_plans:
        _draw_plans(plans, settings, out)


def _rule(key: str, setting: dict, results: dict[str, Path], project: Path) -> order_check.PlotRule:
    """What orders the plot *setting* of result table *key* (:class:`order_check.PlotRule`)."""
    from flextool.plot_outputs.color_template import load_color_template, resolve_plot_settings_path

    template = load_color_template(resolve_plot_settings_path(project)) or {}
    tables = [order_check.result_table(p) for d in results.values() if (p := d / f"{key}.parquet").is_file()]
    return order_check.PlotRule(
        tables, order_check.level_classes(tables[0], setting["map_dimensions_for_plots"][0]),
        subplot_order=[str(v) for v in setting.get("subplot_order") or []],
        listed=order_check.listed_labels(template, setting.get("color_category"), setting.get("color_entity_class")),
        settings=order_check.level_settings(template))


def _member_order(key: str, config: str, subs: list[str], rule: order_check.PlotRule, setting: dict) -> list[dict]:
    """The finding for the files of an 'f' rule (one per member of a level) when they are not in the rule's order."""
    letters, rules = (part.replace("_", "") for part in setting["map_dimensions_for_plots"][:2])
    members = [(s.split("__", 1)[1],) for s in subs if s.startswith(f"{config}__")]
    if rules.count("f") != 1 or not members:
        return []
    table = rule.tables[0]
    levels = [*table.row_levels, *table.column_levels]
    if len(letters) == len(levels) + 1:
        levels.insert(len(table.row_levels), order_check.SCENARIO)
    level = levels[rules.index("f")]
    expected = order_check.expected_order(rule, members, [level])
    return [] if expected is None else [{"plan": f"{key}__{config}", "axis": "files", "subplot": None,
                                         "levels": [level], "drawn": [list(m) for m in members],
                                         "expected": [list(m) for m in expected]}]


def _draw_plans(plans: dict, settings: dict, out: Path) -> None:
    """``plan/`` and ``plots.json``: every plan drawn from its saved form, named as the PNGs of the same plot."""
    import matplotlib.pyplot as plt

    from flextool.plot_outputs.config import PLOT_FIELD_NAMES, PlotConfig
    from flextool.plot_outputs.format_helpers import generate_split_filename
    from flextool.plot_outputs.orchestrator import rows_window

    drawn = out / "plan"
    drawn.mkdir(parents=True, exist_ok=True)
    index: dict[str, dict] = {}
    with _FigureLog() as log:
        for (key, config), members in plans.items():
            setting = settings[key][config]
            window = rows_window(PlotConfig(**{k: v for k, v in setting.items()
                                               if k in PLOT_FIELD_NAMES and k not in ("variant", "axis_scale_min_max")}),
                                 PLOT_ROWS)
            files = [(form, i, figure, table) for form, plan in members
                     for i, (figure, table) in enumerate(plan_reader.plan_figures(plan, window))]
            base = setting.get("plot_name") or setting.get("_entry_name") or key
            if setting.get("variant") and not setting.get("plot_name"):
                base = f"{base}_{setting['variant']}"
            for number, (form, i, figure, table) in enumerate(files, start=1):
                path = Path(generate_split_filename(base, str(drawn), "png", number, len(files) > 1))
                if path.name in index:
                    raise RuntimeError(f"two plots are named {path.name}: {index[path.name]} and {form.name}")
                figure.savefig(path)
                with open(path.with_suffix(".csv"), "w", encoding="utf-8", newline="") as f:
                    csv.writer(f, lineterminator="\n").writerows(table)
                index[path.name] = {"plot": Path(generate_split_filename(base, "", "png")).stem,
                                    "plan": form.name, "file": i, "chart_type": form.info["chart_type"]}
                plt.close(figure)
    _write_json(drawn / "figures.json", dict(sorted(log.figures.items())))
    _write_json(out / "plots.json", dict(sorted(index.items())))


def cmd_worker(args: argparse.Namespace) -> int:
    sys.path.insert(0, str(TESTS_DIR))
    print(f"{ENGINE_LINE}{own_engine_path()}", flush=True)
    out = Path(args.out)
    if args.stage == "solve":
        _solve(args.name, out)
    elif args.name in COMPARISONS:
        _plot_comparison(args.name, Path(args.solved), out)
    else:
        _plot_scenario(args.name, Path(args.solved), out)
    return 0


# ---------------------------------------------------------------------------
# snapshot
# ---------------------------------------------------------------------------

def _run_worker(stage: str, name: str, out: Path, solved: Path) -> tuple[str, int, float, str, str]:
    """``(name, exit code, seconds, error text, the flextool package used)`` of one worker; its output is
    ``out/_run.log``."""
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    with tempfile.TemporaryDirectory(prefix="plot_snapshot_home_") as home:
        env = own_tree_env(dict(os.environ))
        env |= {"PYTHONHASHSEED": str(secrets.randbelow(2**32 - 1) + 1), "FLEXTOOL_SKIP_SOLVER_PROBE": "1",
                "PYTHONIOENCODING": "utf-8", "FLEXTOOL_USER_HOME": home, "MPLBACKEND": "Agg"}
        # one thread per worker, as lp_snapshot: -j runs the fixtures in parallel
        env.setdefault("FLEXTOOL_THREADS", "1")
        env.setdefault("POLARS_MAX_THREADS", "1")
        t0 = time.monotonic()
        proc = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "_worker", "--stage", stage, "--name", name,
             "--out", str(out), "--solved", str(solved)],
            env=env, cwd=home, capture_output=True, text=True, encoding="utf-8", errors="replace")
        seconds = time.monotonic() - t0
    (out / "_run.log").write_text(f"PYTHONHASHSEED={env['PYTHONHASHSEED']}\nexit={proc.returncode}\n"
                                  f"seconds={seconds:.1f}\n--- stdout ---\n{proc.stdout}\n--- stderr ---\n"
                                  f"{proc.stderr}\n", encoding="utf-8")
    engine = next((x[len(ENGINE_LINE):] for x in proc.stdout.splitlines() if x.startswith(ENGINE_LINE)), "")
    return name, proc.returncode, seconds, "" if proc.returncode == 0 else proc.stderr.strip()[-2000:], engine


def _run_stage(stage: str, names: list[str], out: Path, solved: Path, jobs: int) -> tuple[list[str], str]:
    """Run *stage* for *names*, each into ``out/<name>``; the failed names and the package used."""
    failed, engine = [], ""
    with cf.ThreadPoolExecutor(max_workers=jobs) as pool:
        for done in cf.as_completed([pool.submit(_run_worker, stage, n, out / n, solved) for n in names]):
            name, code, seconds, error, used = done.result()
            engine = used or engine
            print(f"{stage:6s} {name:45s} {'ok' if code == 0 else f'FAILED (exit {code})':16s} {seconds:6.1f}s", flush=True)
            if code:
                failed.append(name)
                print(f"    {error}", flush=True)
    return failed, engine


def _provenance(names: list[str], solved: Path, engine: str) -> dict:
    import matplotlib

    state = current_corpus.tree_state(REPO)
    state.pop("dirty_lp_paths")
    state["dirty"] = current_corpus.dirty_paths(REPO)
    state["versions"] |= {lib: importlib.metadata.version(lib) for lib in LIBRARIES}
    package = subprocess.run(["git", "rev-parse", "HEAD:flextool"], cwd=str(REPO), capture_output=True, text=True,
                             encoding="utf-8", check=True).stdout.strip()
    return {**state, "flextool_tree": package, "engine": engine, "python": sys.version.split()[0], "matplotlibrc": matplotlib.matplotlib_fname(),
            "solved": str(solved), "plot_rows": list(PLOT_ROWS), "fixtures": names,
            "plotted_at": dict.fromkeys(names, state["commit"]),
            "fixture_input_sha256": {n: fixture_input_hash(fixture(n)) for n in needed_solves(names)},
            "snapshot_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}


def _names(args: argparse.Namespace) -> list[str]:
    return ([n.strip() for n in args.fixtures.split(",") if n.strip()]
            or [*SCENARIOS, *REPLOTS, *WITH_SETTINGS, *COMPARISONS])


#: What has to be the same for fixtures plotted at different times to make one snapshot.
_ONE_VERSION = ("flextool_tree", "versions", "python", "matplotlibrc", "plot_rows")


def _extended(old: dict, new: dict) -> dict:
    """The provenance of a snapshot *old* after some of its fixtures were plotted again, or others added (*new*)."""
    return {**new, "fixtures": list(dict.fromkeys([*old["fixtures"], *new["fixtures"]])),
            "fixture_input_sha256": old["fixture_input_sha256"] | new["fixture_input_sha256"],
            "plotted_at": {n: old["commit"] for n in old["fixtures"]} | old.get("plotted_at", {}) | new["plotted_at"]}


def cmd_snapshot(args: argparse.Namespace) -> int:
    out, names = Path(args.out_dir).resolve(), _names(args)
    out.mkdir(parents=True, exist_ok=True)
    solved = Path(args.solved).resolve() if args.solved else out / "solved"
    t0 = time.monotonic()
    record = _provenance(names, solved, str(REPO / "flextool"))
    if (out / "provenance.json").is_file():
        old = _read_json(out / "provenance.json")
        kept = [n for n in old["fixtures"] if n not in names]
        if kept and (other := [f for f in _ONE_VERSION if old[f] != record[f]] + ["changed files in flextool/"] * any(
                p.startswith("flextool/") for r in (old, record) for p in r["dirty"])):
            print(f"{out} holds {len(kept)} other fixtures of another version ({', '.join(other)} differ): plot all of "
                  f"them, or into another folder", file=sys.stderr)
            return 2
        record = _extended(old, record) if kept else record
    failed: list[str] = []
    solves = needed_solves(names)
    if not args.solved:
        failed, engine = _run_stage("solve", solves, solved, solved, args.jobs)
        for name in solves:
            if name not in failed:
                fx = fixture(name)
                current_corpus.write_provenance(solved / name, current_corpus.provenance(
                    current_corpus.tree_state(REPO), fx.json, fx.scenario, fx.patch, "plot",
                    input_sha256=fixture_input_hash(fx), engine=engine))
    else:
        for name in solves:
            solve = current_corpus.read_provenance(solved / name)
            if solve is None:
                failed.append(name)
                print(f"{name}: no solved results in {solved}", file=sys.stderr)
            elif solve["fixture_input_sha256"] != fixture_input_hash(fixture(name)):
                print(f"NOTE {name}: its input has changed since it was solved ({solve['commit'][:12]})")
    print(f"solved results: {time.monotonic() - t0:.1f}s", flush=True)
    todo = [n for n in names if not set(needed_solves([n])) & set(failed)]
    t1 = time.monotonic()
    bad, engine = _run_stage("plot", todo, out / "plots", solved, args.jobs)
    failed += bad
    _write_json(out / "provenance.json", {**record, "engine": engine})
    unfaithful = 0
    if not args.solved:
        for name in todo:
            if name not in COMPARISONS and source(name) == name:
                found = [] if name in bad else _compare_fixture(solved / name / "native", out / "plots" / name, None,
                                                                 (), native=True)
                unfaithful += bool(found)
                for line in found:
                    print(f"NOT THE RUN'S PLOTS {name}: {line}")
        print(f"plots of the runs themselves against the plots kept: {unfaithful} fixtures differ")
    print(f"\n{len(names)} fixtures, plotted in {time.monotonic() - t1:.1f}s, {time.monotonic() - t0:.1f}s wall")
    if failed:
        print(f"FAILED: {', '.join(sorted(set(failed)))}", file=sys.stderr)
    return 1 if failed or unfaithful else 0


# ---------------------------------------------------------------------------
# compare
# ---------------------------------------------------------------------------

def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _one_sided(a: set, b: set, what: str) -> list[str]:
    return [f"{what} only in {side}: {n}" for side, names in (("BASE", a - b), ("NEW", b - a)) for n in sorted(names)]


def _plot_of(file: str, plots: dict) -> str | None:
    """The plot (file name without its number) that *file* belongs to, among those of ``plots.json``; ``None`` for a
    picture without a plan (the dispatch and ramp plots of a comparison)."""
    bases = {p["plot"] for p in plots.values()}
    stem = file.rsplit(".", 1)[0]
    numbered = re.fullmatch(r"(.+)_\d\d+", stem)
    return stem if stem in bases else numbered.group(1) if numbered and numbered.group(1) in bases else None


def _plot_values(base: Path, new: Path, plots: dict) -> tuple[dict[str, dict], dict[str, int]]:
    """Per plot of ``plots.json``: the subplot value each subplot title stands for (the parts of a split subplot share
    it), and the number of its row levels."""
    values: dict[str, dict] = {}
    levels: dict[str, int] = {}
    for plot, stem in sorted({(p["plot"], p["plan"]) for p in plots.values()}):
        for folder_ in (base, new):
            if (file := folder_ / "plans" / f"{stem}.json").is_file():
                info = _read_json(file)
                values.setdefault(plot, {}).update((s["title"] or "", tuple(s["sub"])) for s in info["subplots"])
                levels[plot] = max(1, len(info["row_levels"]))
    return values, levels


def _compare_drawn(base: Path, new: Path, pictures: Path | None, plots: dict, *, keep=lambda file: True) -> list[str]:
    """The differing PNGs and CSVs (names passing *keep*) of two folders, with what differs in the figure, and per plot
    the kind of the difference (:mod:`plot_snapshot_parts.classify`)."""
    names = [{p.name for p in d.iterdir() if p.suffix in (".png", ".csv") and keep(p.name)} for d in (base, new)]
    out = _one_sided(*names, f"{base.name}/ file")
    figures = [_read_json(d / "figures.json") for d in (base, new)]
    differing: dict[tuple[str, str], None] = {}         # (plot, suffix)
    lines = []
    for name in sorted(names[0] & names[1]):
        found = ""
        if name.endswith(".csv"):
            if (base / name).read_bytes() != (new / name).read_bytes():
                found = "the plotted data differ"
        elif pixels := images.diff_pngs(base / name, new / name, pictures and pictures / name):
            reasons = images.figure_reasons(*(f[name] for f in figures)) or ["only the drawing"]
            found = f"{pixels} ({', '.join(reasons)})"
        if found:
            lines.append(f"{base.name}/{name}: {found}")
            if plot := _plot_of(name, plots):
                differing[plot, name[-4:]] = None
    if not differing:
        return out + lines
    values, levels = _plot_values(base.parent, new.parent, plots)
    for plot, suffix in differing:
        files = [sorted(n for n in side if n.endswith(suffix) and _plot_of(n, plots) == plot) for side in names]
        if suffix == ".csv":
            verdict = classify.classify_csvs([{n: (d / n).read_bytes() for n in side}
                                              for d, side in zip((base, new), files, strict=True)], figures,
                                             levels[plot], values[plot])
        else:
            verdict = classify.classify_figures(*([f[n] for n in side] for f, side in zip(figures, files, strict=True)),
                                                values[plot])
        out.append(f"{base.name}/ {'CSV' if suffix == '.csv' else 'PNG'}s of {plot!r}: {verdict}")
    return out + lines


def _compare_plans(base: Path, new: Path, prefix: str, axes: list[dict[str, set]], full: bool) -> list[str]:
    """The differing plans of two folders of forms, every kind of difference on a line of its own.  *axes*: per side
    the axes with an order finding of each plan (its name after *prefix*)."""
    stems = [{p.stem for p in d.glob("*.json") if p.name != "messages.json"} for d in (base, new)]
    out = _one_sided(*stems, f"plan {prefix}".rstrip())
    for stem in sorted(stems[0] & stems[1]):
        a, b = (plan_form.load_form(d, stem) for d in (base, new))
        if not (found := plan_form.diff_forms(a, b)):
            continue
        kinds = classify.classify_forms(a, b, *(x.get(prefix + a.name, set()) for x in axes))
        # a difference no kind covers is one of content
        for kind, details in kinds or [(classify.CONTENT, found)]:
            more = len(details) - 3
            out.append(f"plan {prefix}{stem}: {kind}: " + "; ".join(details if full else details[:3])
                       + (f"; ... {more} more (-v)" if more > 0 and not full else ""))
        if full:
            out += [f"plan {prefix}{stem}, in drawing order: {d}" for d in found]
    return out


def _compare_available(a: dict, b: dict, axes: list[dict[str, set]]) -> list[str]:
    """The differences of the viewer's plan lists; the file members of a plot in another order are one of order."""
    out = []
    for key in sorted(a.keys() | b.keys()):
        if a.get(key) == b.get(key):
            continue
        if sorted(a.get(key, [])) != sorted(b.get(key, [])):
            out.append(f"available.json: {classify.CONTENT}: {key}: {a.get(key)} != {b.get(key)}")
            continue
        sides = [{"files"} if any("files" in x.get(f"{key}__{sub}", ()) for sub in a[key]) else set() for x in axes]
        out.append(f"available.json: {classify.ORDER}: {key}: {classify.order_text(['files'], *sides)}")
    return out


def _compare_fixture(base: Path, new: Path, pictures: Path | None, from_plans: tuple[str, ...], *,
                     native: bool = False, full: bool = False) -> list[str]:
    """The differences between the ``plots/<fixture>`` folders *base* and *new*, one line each (*full*: with every
    detail).  *from_plans*: the chart types whose PNGs *new* draws from the plans.  *native*: *base* is the plot output
    of a run itself, which has no figures drawn from plans."""
    axes: list[dict[str, set]] = [{}, {}]
    for side, folder_ in zip(axes, (base, new), strict=True):
        for finding in _read_json(folder_ / "order.json"):
            side.setdefault(finding["plan"], set()).add(finding["axis"])
    out = _compare_plans(base / "plans", new / "plans", "", axes, full)
    out += _compare_available(*(_read_json(d / "available.json") for d in (base, new)), axes)
    if native:
        return out + _compare_drawn(base / "live", new / "live", pictures, _read_json(new / "plots.json"))
    others = [{p.name for p in d.glob("viewer/*") if p.is_dir()} for d in (base, new)]
    for kind in sorted(others[0] | others[1]):
        out += _compare_plans(base / "viewer" / kind, new / "viewer" / kind, f"viewer/{kind}/", axes, full)
    for file in ("axis_bounds.json", "viewer/messages.json"):
        a, b = ((_read_json(d / file) if (d / file).is_file() else None) for d in (base, new))
        out += [f"{file}: {classify.CONTENT}: {d}" for d in plan_form.diff_tree(a, b)]

    plots = {**_read_json(new / "plots.json"), **_read_json(base / "plots.json")}
    moved = {p["plot"] for p in plots.values() if p["chart_type"] in from_plans}

    def is_moved(file: str) -> bool:
        return _plot_of(file, plots) in moved

    out += _compare_drawn(base / "plan", new / "plan", pictures and pictures / "plan", plots)
    out += _compare_drawn(base / "live", new / "live", pictures and pictures / "live", plots,
                          keep=lambda file: not is_moved(file))
    if moved:
        out += [f"PNGs drawn from plans: {line}" for line in _compare_drawn(
            base / "plan", new / "live", pictures and pictures / "from_plans", plots, keep=is_moved)]
    return out


def cmd_compare(args: argparse.Namespace) -> int:
    base, new = Path(args.base), Path(args.new)
    from_plans = tuple(t.strip() for t in args.png_from_plans.split(",") if t.strip())
    if unknown := set(from_plans) - set(CHART_TYPES):
        print(f"unknown chart types: {sorted(unknown)} (known: {', '.join(CHART_TYPES)})", file=sys.stderr)
        return 2
    records = [_read_json(d / "provenance.json") for d in (base, new)]
    for field in ("versions", "matplotlibrc", "python"):
        if records[0][field] != records[1][field]:
            print(f"NOTE {field} differ: BASE {records[0][field]}, NEW {records[1][field]}")
    # without --fixtures every fixture of either side: one that NEW was not taken of is not a fixture without change
    names = _names(args) if args.fixtures else list(dict.fromkeys(f for r in records for f in r["fixtures"]))
    pictures = Path(args.pictures) if args.pictures else new / "diff"
    if pictures.exists():
        shutil.rmtree(pictures)
    differing = 0
    t0 = time.monotonic()
    todo = []
    for name in names:
        missing = [side for side, d in (("BASE", base), ("NEW", new)) if not (d / "plots" / name / "order.json").is_file()]
        if missing:
            differing += 1
            print(f"{name}: NOT IN {' and '.join(missing)}")
        else:
            todo.append(name)
    with cf.ProcessPoolExecutor(max_workers=args.jobs) as pool:
        jobs = [(n, pool.submit(_compare_fixture, base / "plots" / n, new / "plots" / n, pictures / n, from_plans,
                                full=args.verbose))
                for n in todo]
        for name, job in jobs:
            found = job.result()
            differing += bool(found)
            print(f"{name}: {f'{len(found)} differences' if found else 'identical'}", flush=True)
            for line in found if args.verbose else found[:20]:
                print(f"    {line}")
            if len(found) > 20 and not args.verbose:
                print(f"    ... {len(found) - 20} more (-v)")
    print(f"\n{len(names)} fixtures, {differing} with differences, {time.monotonic() - t0:.1f}s"
          + (f"; differing pictures in {pictures}" if pictures.exists() else ""))
    return 1 if differing else 0


# ---------------------------------------------------------------------------
# Lists of one snapshot: PNGs against the figures of the plans, order findings
# ---------------------------------------------------------------------------

def _plotted(root: Path) -> list[Path]:
    return sorted(p.parent for p in (root / "plots").glob("*/order.json"))


def _write_table(path: Path, header: tuple[str, ...], rows: list[tuple]) -> None:
    path.write_text("\n".join("\t".join(str(v) for v in row) for row in (header, *rows)) + "\n", encoding="utf-8")
    print(f"\n{len(rows)} rows in {path}")


def _live_vs_plan(folder_: Path) -> tuple[list[tuple], Counter]:
    """The rows of ``live_vs_plan.tsv`` for one fixture, and how its PNGs compare."""
    plots = _read_json(folder_ / "plots.json")
    live, drawn = ({p.name for p in (folder_ / d).glob("*.png")} for d in ("live", "plan"))
    live_figures, plan_figures = (_read_json(folder_ / d / "figures.json") for d in ("live", "plan"))
    count: Counter = Counter({"picture without a plan": sum(_plot_of(n, plots) is None for n in live)})
    kind_of = {p["plot"]: p["chart_type"] for p in plots.values()}
    files = {side: Counter(_plot_of(n, plots) for n in names) for side, names in (("live", live), ("plan", drawn))}
    rows = []
    for name in sorted(n for n in live | drawn if _plot_of(n, plots) is not None):
        plot = _plot_of(name, plots)
        split = (f"files of the plot: {files['live'][plot]} now, {files['plan'][plot]} from plans"
                 if files["live"][plot] != files["plan"][plot] else "")
        if name not in live or name not in drawn:
            status = "only from plans" if name in drawn else "only now"
            reasons, found = [], ""
        else:
            found = images.diff_pngs(folder_ / "live" / name, folder_ / "plan" / name)
            status = "same" if not found else "size differs" if found.startswith("size") else "pixels differ"
            reasons = images.figure_reasons(live_figures[name], plan_figures[name]) if found else []
            csvs = [(folder_ / d / name).with_suffix(".csv").read_bytes() for d in ("live", "plan")]
            if csvs[0] != csvs[1]:
                reasons.append("plotted data")
            if found and not reasons:
                reasons = ["only the drawing"]
        count[status] += 1
        if status != "same" or reasons:
            rows.append((folder_.name, name, kind_of[plot], status, "; ".join([*filter(None, [split]), *reasons]), found))
    return rows, count


def cmd_live_vs_plan(args: argparse.Namespace) -> int:
    root = Path(args.out_dir)
    rows, total, causes = [], Counter(), Counter()
    with cf.ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for folder_, (found, count) in zip(_plotted(root), pool.map(_live_vs_plan, _plotted(root)), strict=True):
            print(f"{folder_.name:45s} {dict(count)}")
            rows += found
            total += count
    for _, _, chart, status, reasons, _ in rows:
        for reason in reasons.split("; ") if reasons else [""]:
            causes[chart, status, "number of files" if reason.startswith("files of the plot") else reason] += 1
    print(f"\nall: {dict(total)}")
    for (chart, status, reason), n in causes.most_common():
        print(f"{n:6d}  {chart:6s} {status:16s} {reason}")
    _write_table(root / "live_vs_plan.tsv", ("fixture", "file", "chart", "status", "what differs", "pixels"), rows)
    return 1 if rows else 0


def cmd_order(args: argparse.Namespace) -> int:
    root = Path(args.out_dir)
    rows, kinds, plans = [], Counter(), 0
    for folder_ in _plotted(root):
        findings = _read_json(folder_ / "order.json")
        n = len([p for p in folder_.glob("**/*.json") if p.with_suffix(".npz").is_file()])
        plans += n
        print(f"{folder_.name:45s} {len({f['plan'] for f in findings}):4d} of {n:4d} plans")
        for f in findings:
            rows.append((folder_.name, f["plan"], f["axis"], f["subplot"] or "", " | ".join(f["levels"]),
                         *(", ".join(" | ".join(t) for t in f[side]) for side in ("drawn", "expected"))))
            kinds[f["axis"], " | ".join(f["levels"])] += 1
    print(f"\nplans with a finding: {len({(r[0], r[1]) for r in rows})} of {plans}")
    for (axis, levels), n in kinds.most_common():
        print(f"{n:6d}  {axis:9s} {levels}")
    _write_table(root / "order_changes.tsv",
                 ("fixture", "plan", "axis", "subplot", "levels", "drawn", "by the ordering rule"), rows)
    return 1 if rows else 0


def cmd_list(_args: argparse.Namespace) -> int:
    for name in SCENARIOS:
        fx = fixture(name)
        print(f"{name:45s} {fx.json}:{fx.scenario}{'' if fx.patch == 'none' else f'  patch={fx.patch}'}")
    for name, origin in REPLOTS.items():
        print(f"{name:45s} {origin} plotted from its parquet files")
    for name, origin in WITH_SETTINGS.items():
        print(f"{name:45s} {origin} in a project with its own plot_settings.yaml")
    for name, members in COMPARISONS.items():
        print(f"{name:45s} comparison of {', '.join(members)}")
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    jobs = max(1, min(8, (os.cpu_count() or 2) // 2))

    p = sub.add_parser("snapshot", help="plot every fixture and keep plans, PNGs and CSVs")
    p.add_argument("out_dir")
    p.add_argument("--fixtures", default="", help="comma-separated names (default: all of 'list')")
    p.add_argument("--solved", default="", metavar="DIR", help="plot the results kept in another snapshot's solved/")
    p.add_argument("-j", "--jobs", type=int, default=jobs)
    p.set_defaults(func=cmd_snapshot)

    p = sub.add_parser("compare", help="compare two snapshots (exit 1 on any difference)")
    p.add_argument("base", metavar="BASE")
    p.add_argument("new", metavar="NEW")
    p.add_argument("--fixtures", default="", help="comma-separated names (default: all of BASE and NEW; one missing on a side fails)")
    p.add_argument("--png-from-plans", default="", metavar="TYPES",
                   help="chart types (lines,stack,bar) whose PNGs NEW draws from the plans: compared with BASE's plan/")
    p.add_argument("--pictures", default="", metavar="DIR", help="where the difference pictures go (default: NEW/diff)")
    p.add_argument("-v", "--verbose", action="store_true", help="list every difference, also each one of a plan in drawing order")
    p.add_argument("-j", "--jobs", type=int, default=jobs)
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("live-vs-plan", help="a snapshot's PNGs against the same plots drawn from its plans")
    p.add_argument("out_dir")
    p.add_argument("-j", "--jobs", type=int, default=jobs)
    p.set_defaults(func=cmd_live_vs_plan)

    p = sub.add_parser("order", help="where a snapshot's plans break the ordering rule")
    p.add_argument("out_dir")
    p.set_defaults(func=cmd_order)

    sub.add_parser("list", help="list the fixtures").set_defaults(func=cmd_list)

    p = sub.add_parser("_worker", help=argparse.SUPPRESS)
    p.add_argument("--stage", choices=("solve", "plot"), required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--solved", required=True)
    p.set_defaults(func=cmd_worker)

    args = parser.parse_args(argv)
    if args.cmd == "_worker":
        user_dirs_guard.forbid_real_user_dirs()
        return int(args.func(args) or 0)
    own = user_dirs_guard.real_user_dirs()              # before the variables point elsewhere
    written = (getattr(args, "pictures", "") or getattr(args, "new", "") or getattr(args, "out_dir", ""))
    if written and any(Path(written).resolve().is_relative_to(d.resolve()) for d in own):
        print(f"{written} lies in a user folder of FlexTool, which holds the user's settings and cache: name another folder"
              + (" with --pictures" if args.cmd == "compare" else ""), file=sys.stderr)
        return 2
    home, sandbox = user_dirs_guard.redirect()
    try:
        return int(args.func(args) or 0)
    finally:
        for folder_ in filter(None, (home, sandbox)):
            user_dirs_guard.remove(folder_)


if __name__ == "__main__":
    sys.exit(main())
