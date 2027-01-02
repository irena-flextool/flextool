"""Message snapshot harness: prove that a change of the input reading keeps every warning, note, log line and error.

Runs a fixed set of cases as the command line does (``run_chain_from_db``) up to the first LP build, which it does not
make, and writes what the run says, in order, to a text file per case.  Two snapshots taken before and after a change
are then compared line by line.  ``tools/lp_snapshot.py`` does the same for the LP.

Usage::

    # the everyday subset, and the full set (CONTRIBUTING.md "Message snapshot gate" has the run times)
    python tools/message_snapshot.py snapshot _audit_reports/msg_base --fast -j 4
    python tools/message_snapshot.py snapshot _audit_reports/msg_base -j 4
    python tools/message_snapshot.py snapshot OUT --cases err.a,tests.coal

    # exit 1 on any difference, missing case or accepted difference that no longer occurs
    python tools/message_snapshot.py compare _audit_reports/msg_base _audit_reports/msg_new [--fast] [--cases a,b]

    # which warning codes, raise statements and message texts of the input stage the snapshot reached
    python tools/message_snapshot.py tally _audit_reports/msg_base [-v]

    python tools/message_snapshot.py list [--fast]

How it works
------------
* The snapshot is of the checkout this file is in (``lp_snapshot.own_engine_path``); no ``PYTHONPATH`` is needed.
* The cases (``tools/message_snapshot_cases/``): the scenarios of the committed test and example databases, the
  patched fixtures of ``lp_snapshot``, and an error corpus of small overrides that give the messages the others do
  not.  ``--fast``: the cases of the error corpus that together reach every ``raise`` statement and code of the
  input stage that the corpus reaches.
* Every case runs twice: with the scenario name (``<case>/plain.txt``), and with the URL that Spine Toolbox passes,
  which carries the scenario as a filter (``<case>/toolbox.txt``).  Each run has a process of its own (some messages
  come once per process) with a random ``PYTHONHASHSEED``, without the caller's ``FLEXTOOL_*`` variables and user
  folders.
* A run covers the behaviour-change notices, the input derivation with its checks, the solve and timeline
  configuration, the engine's reader and the loading of the first solve's data.  It ends where the first LP would be
  built, so messages of the build, of later solves and of the outputs are not covered.
* What a record holds and which figures are masked: ``tools/message_snapshot_record.py``.  Nothing else is masked:
  two snapshots of one commit are byte-identical, and a difference between them is a determinism bug.
* Accepted differences (``message_snapshot_cases/accepted.toml``), for a change that alters a message on purpose::

      [[accepted]]
      reason = "why the message may change"
      cases = ["err.old_version/*"]             # <case>/plain or <case>/toolbox; * stands for any text
      removed = ["[error *] The old text"]      # lines of the base, as the record has them
      added = ["[error *] The new text"]        # lines of the new snapshot

  A difference is accepted when every line of it is; a pattern that matches no difference of the cases compared is
  reported and fails the comparison, so the file empties itself.
* The module of an exception class is recorded but not compared: ``a._x.SomeError`` and ``a._y.SomeError`` are the same
  class, moved.  Another class name is a difference.
* ``tally`` lists what no case reached.  ``message_snapshot_cases/not_reached.toml`` gives the reasons; a ``raise`` or
  code that is not reached and has no reason, or a reason that is no longer needed, fails the tally.
"""
from __future__ import annotations

import argparse
import ast
import concurrent.futures as cf
import difflib
import hashlib
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
import tomllib
import traceback
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lp_snapshot as lps  # noqa: E402  (puts this checkout first on sys.path)
import lp_snapshot_current as current_corpus  # noqa: E402
import message_snapshot_cases as corpus  # noqa: E402
from message_snapshot_record import Mask, ReachedLines, Recorder  # noqa: E402

REPO, TESTS_DIR = lps.REPO, lps.TESTS_DIR

#: The two ways a run gets its scenario, and the record of each.
FORMS = ("plain", "toolbox")
#: The packages whose codes, ``raise`` statements and texts the tally counts.
INPUT_STAGE = ("flextool/input_data", "flextool/input_derivation", "flextool/engine/input", "flextool/spinedb_backend")
#: ``<form>.reached.json``: the codes and the lines of the input stage a run reached.
REACHED = ".reached.json"
LOG_FILE = "_run.log"
INPUT_FILE = "input.sqlite"
NOT_BUILT = "not_built.txt"
#: How many cases a thread of ``snapshot`` takes at a time: their databases are built in one process.
CHUNK = 5

# ---------------------------------------------------------------------------
# Workers (each in a process of its own)
# ---------------------------------------------------------------------------


class _FirstBuild(BaseException):
    """Raised instead of the first LP build (no ``except Exception`` of the engine takes it)."""


def _base_db(json_rel: str, path: Path) -> None:
    """The database of an unpatched base: a repository JSON, or one of ``corpus.SCHEMA_BASES``."""
    if json_rel not in corpus.SCHEMA_BASES:
        lps._build_fixture_db(lps.Fixture("base", json_rel, "", "none"), path.parent, path.stem)
        return
    from flextool._resources import package_data_path
    from flextool.update_flextool.initialize_database import initialize_database

    initialize_database(str(package_data_path("schemas/spinedb_schema.json")), str(path), verbose=False,
                        extensions=() if json_rel == "core" else None)


def _base_name(json_rel: str) -> str:
    return (Path(json_rel).stem or "schema") + ".sqlite"


def _case(name: str) -> corpus.Case:
    return next(c for c in corpus.all_cases() if c.name == name)


def _case_db(case: corpus.Case, bases: Path, folder: Path) -> None:
    """The database of a patched or error case as ``folder/input.sqlite`` (made from the built base in *bases*)."""
    path = folder / INPUT_FILE
    if case.patch != "none":
        lps._build_fixture_db(corpus.lp_fixture(case), folder, path.stem)
        return
    shutil.copyfile(bases / _base_name(case.json), path)
    corpus.write_error_case(path, case.rows)


def record_run(url: str, scenario: str, folder: Path) -> Recorder:
    """What a run of *scenario* says up to the first LP build; it works in the new *folder*."""
    from flextool.engine import run_chain_from_db
    from flextool.engine.model.core import _build

    folder.mkdir()
    from flextool.user_dirs import user_config_dir

    recorder = Recorder(Mask({"<work>": folder, "<input>": folder.parent, "<flextool>": REPO,
                              "<user>": user_config_dir().parent}))
    options = folder / "solver_config"
    options.mkdir()
    shutil.copy(TESTS_DIR / "highs.opt", options / "highs.opt")

    def stop(**_kwargs):
        raise _FirstBuild(lps._solve_name_from_stack())

    original, _build._Build = _build._Build, stop
    try:
        with recorder.recording():
            end = "the run ended without an LP"
            try:
                run_chain_from_db(input_db_url=url, scenario_name=scenario, work_folder=folder,
                                  solver_config_dir=options)
            except _FirstBuild as exc:
                end = f"the first LP build, of solve {exc}"
            except (Exception, SystemExit) as exc:
                end = ""
                error = exc
        if end:
            recorder.add("end", end)
        else:
            recorder.error(error)
    finally:
        _build._Build = original
    return recorder


def toolbox_url(url: str, scenario: str) -> str:
    """The database URL with a scenario filter, as it stands behind the server address that Spine Toolbox gives a tool."""
    from spinedb_api.filters.scenario_filter import scenario_filter_config
    from spinedb_api.filters.tools import append_filter_config

    return append_filter_config(url, scenario_filter_config(scenario))


def _cmd_base(args: argparse.Namespace) -> int:
    """Worker: build the database of an unpatched base."""
    sys.path.insert(0, str(TESTS_DIR))
    lps.own_engine_path()
    _base_db(args.base, Path(args.path))
    return 0


def _cmd_inputs(args: argparse.Namespace) -> int:
    """Worker: build the databases of a few cases, each in its folder of ``--path``; a case that cannot be built gets
    ``NOT_BUILT`` with the error instead."""
    sys.path.insert(0, str(TESTS_DIR))
    lps.own_engine_path()
    for name in args.cases:
        folder = Path(args.path) / lps._safe(name)
        try:
            _case_db(_case(name), Path(args.bases), folder)
        except Exception:  # noqa: BLE001 - reported as the failure of this case
            (folder / NOT_BUILT).write_text(traceback.format_exc(), encoding="utf-8")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    """Worker: record one run of a case, in a process of its own: a process keeps notes of what it said once."""
    sys.path.insert(0, str(TESTS_DIR))
    print(f"{lps.ENGINE_LINE}{lps.own_engine_path()}", flush=True)
    case, form, folder, out = _case(args.case), args.form, Path(args.path), Path(args.out)
    url = f"sqlite:///{(folder / INPUT_FILE).resolve().as_posix()}"
    os.chdir(folder)            # a run looks for option files in the current folder
    with ReachedLines(REPO, INPUT_STAGE) as reached:
        recorder = record_run(url if form == "plain" else toolbox_url(url, case.scenario), case.scenario, folder / form)
    os.chdir(REPO)              # Windows does not delete a current folder
    (out / f"{form}.txt").write_text(recorder.text(), encoding="utf-8", newline="\n")
    data = {"codes": sorted(set(recorder.codes)), "lines": reached.lines() if reached.available else None}
    (out / f"{form}{REACHED}").write_text(json.dumps(data) + "\n", encoding="utf-8")
    return 0


# ---------------------------------------------------------------------------
# snapshot
# ---------------------------------------------------------------------------


def _worker_env(user_home: Path) -> dict[str, str]:
    env = lps.own_tree_env({k: v for k, v in os.environ.items() if not k.startswith("FLEXTOOL_")})
    env.update(PYTHONHASHSEED=str(secrets.randbelow(2**32 - 1) + 1), PYTHONIOENCODING="utf-8",
               FLEXTOOL_SKIP_SOLVER_PROBE="1", FLEXTOOL_THREADS="1", FLEXTOOL_USER_HOME=str(user_home))
    env.setdefault("POLARS_MAX_THREADS", "1")
    return env


def _run_worker(args: list[str], user_home: Path) -> tuple[int, str, str]:
    """``(exit code, log text, stderr tail)`` of this file run with *args*."""
    env = _worker_env(user_home)
    start = time.monotonic()
    proc = subprocess.run([sys.executable, str(Path(__file__).resolve()), *args], env=env, cwd=str(REPO),
                          capture_output=True, text=True, encoding="utf-8", errors="replace")
    log = (f"{' '.join(args)}\nPYTHONHASHSEED={env['PYTHONHASHSEED']}\nexit={proc.returncode}\n"
           f"seconds={time.monotonic() - start:.1f}\n--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}\n")
    return proc.returncode, log, proc.stderr.strip()[-2000:]


def _run_cases(cases: list[corpus.Case], out_root: Path, bases: Path, user_home: Path) -> list[tuple[str, float, str]]:
    """Record *cases*: ``(name, seconds, "" or the end of the error text of a failure)`` of each."""
    results = []
    with tempfile.TemporaryDirectory(prefix="message_snapshot_") as tmp:
        folders = {case.name: Path(tmp) / lps._safe(case.name) for case in cases}
        to_build = []
        for case in cases:
            folders[case.name].mkdir()
            if case.patch == "none" and not case.rows:
                shutil.copyfile(bases / _base_name(case.json), folders[case.name] / INPUT_FILE)
            else:
                to_build.append(case.name)
        built = _run_worker(["_inputs", *to_build, "--bases", str(bases), "--path", tmp], user_home) if to_build else None
        for case in cases:
            results.append(_run_case(case, folders[case.name], out_root / lps._safe(case.name), user_home,
                                     built if case.name in to_build else None))
    return results


def _run_case(case: corpus.Case, folder: Path, out: Path, user_home: Path,
              built: tuple[int, str, str] | None) -> tuple[str, float, str]:
    """Record the two runs of *case* on the database in *folder* into the new folder *out*; *built*: the result of the
    worker that built the database."""
    start = time.monotonic()
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    log, tail = "", ""
    if built is not None:
        code, log, error = built
        not_built = folder / NOT_BUILT
        tail = not_built.read_text(encoding="utf-8") if not_built.is_file() else error or f"exit {code}" if code else ""
    for form in FORMS if not tail else ():
        code, text, error = _run_worker(["_run", case.name, form, "--path", str(folder), "--out", str(out)], user_home)
        log += text
        if code:
            tail = error or f"exit code {code}"
            break
    (out / LOG_FILE).write_text(log + (f"--- failed ---\n{tail}\n" if tail else ""), encoding="utf-8")
    return case.name, time.monotonic() - start, tail[-2000:]


def select(names: str, fast: bool) -> list[corpus.Case]:
    """The cases of ``--cases`` / ``--fast`` (default: all); raises ``ValueError`` for a name that is no case."""
    cases = [c for c in corpus.all_cases() if c.fast or not fast]
    if not names:
        return cases
    wanted = [n.strip() for n in names.split(",") if n.strip()]
    unknown = sorted(set(wanted) - {c.name for c in cases})
    if unknown:
        raise ValueError(f"no such case{' in the fast subset' if fast else ''}: {', '.join(unknown)}")
    return [c for c in cases if c.name in wanted]


def cmd_snapshot(args: argparse.Namespace) -> int:
    cases = select(args.cases, args.fast)
    out_root = Path(args.out_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    failed = []
    with tempfile.TemporaryDirectory(prefix="message_snapshot_bases_") as tmp, \
            cf.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        bases, user_home = Path(tmp) / "bases", Path(tmp) / "user"
        bases.mkdir()
        user_home.mkdir()
        needed = sorted({c.json for c in cases if c.patch == "none"})
        for json_rel, (code, _log, error) in zip(needed, pool.map(
                lambda j: _run_worker(["_base", j, "--path", str(bases / _base_name(j))], user_home), needed)):
            if code:
                print(f"the database of {json_rel or 'the shipped schema'} cannot be built:\n{error}", file=sys.stderr)
                return 2
        chunks = [cases[i:i + CHUNK] for i in range(0, len(cases), CHUNK)]
        for future in cf.as_completed([pool.submit(_run_cases, chunk, out_root, bases, user_home) for chunk in chunks]):
            for name, seconds, tail in future.result():
                if tail:
                    failed.append(name)
                    print(f"{name} FAILED ({seconds:.1f}s)\n    {tail}", flush=True)
                elif args.verbose:
                    print(f"{name} {seconds:.1f}s", flush=True)
    try:
        record = current_corpus.tree_state(REPO)
    except (OSError, RuntimeError) as exc:
        record = {"commit": None, "why": str(exc)}
    current_corpus.write_provenance(out_root, {
        **record, "engine": str(REPO / "flextool"), "selection": args.cases or ("fast" if args.fast else "full"),
        "cases": {lps._safe(c.name): _input_hash(c) for c in cases}})
    differ = [c.name for c in cases if c.name not in failed
              and len({_read(out_root / lps._safe(c.name), form) for form in FORMS}) > 1]
    print(f"{len(cases)} cases, {len(failed)} failed, {time.monotonic() - start:.0f}s wall with {args.jobs} processes; "
          f"{len(differ)} say something else with a Spine Toolbox URL")
    if failed:
        print(f"FAILED: {', '.join(sorted(failed))}", file=sys.stderr)
    return 1 if failed else 0


def _input_hash(case: corpus.Case) -> str:
    """A hash of what the case is made of: its base file, its patch and its rows."""
    rows = {key: value for key, value in case.rows.items() if key not in ("from", "fast")}
    digest = hashlib.sha256(json.dumps([case.scenario, case.patch, rows], sort_keys=True).encode())
    if case.patch != "none":
        digest.update(str(lps.fixture_input_hash(corpus.lp_fixture(case))).encode())
    elif case.json not in corpus.SCHEMA_BASES:
        digest.update((REPO / case.json).read_text(encoding="utf-8").encode())
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# compare
# ---------------------------------------------------------------------------


@dataclass
class Pattern:
    text: str
    used: bool = False

    def matches(self, line: str) -> bool:
        return re.fullmatch(".*".join(map(re.escape, self.text.split("*"))), line, re.S) is not None


@dataclass
class Accepted:
    """An entry of ``accepted.toml``: the *removed* and *added* lines it accepts in the records *cases*."""

    reason: str
    cases: list[Pattern]
    removed: list[Pattern] = field(default_factory=list)
    added: list[Pattern] = field(default_factory=list)

    def covers(self, record: str) -> bool:
        return any(p.matches(record) for p in self.cases)


def load_accepted(path: Path) -> list[Accepted]:
    entries = tomllib.loads(path.read_text(encoding="utf-8")).get("accepted", [])
    out = []
    for i, entry in enumerate(entries, 1):
        if unknown := set(entry) - {"reason", "cases", "removed", "added"}:
            raise ValueError(f"{path.name}, entry {i}: unknown key {', '.join(sorted(unknown))}")
        if not str(entry.get("reason", "")).strip() or not entry.get("cases"):
            raise ValueError(f"{path.name}, entry {i} needs a reason and cases")
        if not entry.get("removed") and not entry.get("added"):
            raise ValueError(f"{path.name}, entry {i} accepts nothing: give removed or added lines")
        out.append(Accepted(entry["reason"], *([Pattern(t) for t in entry.get(key, [])]
                                               for key in ("cases", "removed", "added"))))
    return out


def _accepts(accepted: list[Accepted], record: str, side: str, line: str) -> bool:
    """Whether an entry accepts *line* on *side* (``removed`` / ``added``); marks the patterns that do."""
    hit = False
    for entry in accepted:
        if entry.covers(record):
            for pattern in getattr(entry, side):
                if pattern.matches(line):
                    pattern.used = hit = True
    return hit


#: The module of the exception class in the two lines of a record that name one: ``[error a.b.SomeError] ...`` and, under
#: a log line, ``    with a.b.SomeError: ...`` (:class:`Recorder`; a text's own later lines start with ``    | ``).
_CLASS_MODULE = re.compile(r"^(\[error |    with )[\w.<>]+\.(?=\w+[\]:])", re.M)


def compare_texts(record: str, base: str, new: str, accepted: list[Accepted]) -> tuple[list[str], bool]:
    """``(diff lines, accepted)`` of two texts of one record (``<case>/<form>``); no diff lines: equal, but perhaps for
    the module of an exception class."""
    compared = [_CLASS_MODULE.sub(r"\1", text) for text in (base, new)]
    if compared[0] == compared[1]:
        return [], True
    a, b = base.splitlines(), new.splitlines()
    fine = True
    matcher = difflib.SequenceMatcher(None, *(text.splitlines() for text in compared), autojunk=False)
    for op, a0, a1, b0, b1 in matcher.get_opcodes():
        if op == "equal":
            b[b0:b1] = a[a0:a1]         # a class that only moved is no line of the diff below
        else:
            # every line is looked at, so that each pattern that is still needed counts as used
            results = [_accepts(accepted, record, "removed", line) for line in a[a0:a1]]
            results += [_accepts(accepted, record, "added", line) for line in b[b0:b1]]
            fine = fine and all(results)
    diff = list(difflib.unified_diff(a, b, "base", "new", n=2, lineterm=""))[2:]
    if not diff:            # only the line ends or the last line end differ
        diff, fine = ["the line ends differ"], False
    return diff, fine


def _read(case_dir: Path, form: str) -> str | None:
    path = case_dir / f"{form}.txt"
    return path.read_bytes().decode("utf-8") if path.is_file() else None


def compare_folders(base: Path, new: Path, accepted: list[Accepted], wanted: set[str] | None = None,
                    say=print) -> int:
    """Compare two snapshots (*wanted*: the case folders, default all either side ran); returns the exit code."""
    cases = wanted or {p.parent.name for d in (base, new) for p in d.glob(f"*/{LOG_FILE}")}
    if not cases:
        say("nothing compared: neither folder holds a message snapshot")
        return 1
    inputs = [(current_corpus.read_provenance(d) or {}).get("cases", {}) for d in (base, new)]
    count: Counter[str] = Counter()
    compared = []
    for case in sorted(cases):
        if inputs[0].get(case) != inputs[1].get(case) and case in inputs[0] and case in inputs[1]:
            say(f"INPUT CHANGED {case}: the two snapshots ran different data")
        for form in FORMS:
            record = f"{case}/{form}"
            texts = [_read(d / case, form) for d in (base, new)]
            if None in texts:
                where = " and ".join(name for name, text in zip(("base", "new"), texts) if text is None)
                say(f"MISSING in {where}: {record}")
                count["missing"] += 1
                continue
            compared.append(record)
            diff, fine = compare_texts(record, *texts, accepted)
            if not diff:
                count["identical"] += 1
            elif fine:
                count["accepted"] += 1
                say(f"accepted   {record}")
            else:
                count["different"] += 1
                say(f"DIFFERENT  {record}")
                for line in diff:
                    say(f"    {line}")
    stale = 0
    for entry in accepted:
        covered = [record for record in compared if entry.covers(record)]
        for side in ("removed", "added"):
            for pattern in getattr(entry, side):
                if covered and not pattern.used:
                    stale += 1
                    say(f"ACCEPTED DIFFERENCE NOT FOUND ({side}): {pattern.text}\n    ({entry.reason}): delete it")
    say(f"\n{count['identical']} identical, {count['accepted']} accepted, {count['different']} different, "
        f"{count['missing']} missing; {stale} accepted differences no longer found")
    return 1 if count["different"] or count["missing"] or stale else 0


def cmd_compare(args: argparse.Namespace) -> int:
    base, new = Path(args.base_dir), Path(args.new_dir)
    for d in (base, new):
        if not d.is_dir():
            print(f"not a directory: {d}", file=sys.stderr)
            return 2
    wanted = {lps._safe(c.name) for c in select(args.cases, args.fast)} if args.cases or args.fast else None
    return compare_folders(base, new, load_accepted(Path(args.accepted)), wanted)


# ---------------------------------------------------------------------------
# tally
# ---------------------------------------------------------------------------

_CODE = re.compile(r"W-\d{4}")


@dataclass(frozen=True)
class Site:
    """A place in the code of the input stage: a ``raise`` statement, or a text of three words or more."""

    kind: str           # "raise" or "text"
    file: str
    function: str       # qualified; "" at module level
    first: int
    last: int
    shown: str

    def key(self) -> str:
        return f"{self.file}::{self.function}"


def _text_of(node: ast.AST) -> str:
    if isinstance(node, ast.Constant):
        return node.value if isinstance(node.value, str) else ""
    if isinstance(node, ast.JoinedStr):
        return "".join(v.value if isinstance(v, ast.Constant) else "{}" for v in node.values)
    return ""


def static_sites(file: str, source: str) -> tuple[list[Site], dict[str, list[int]]]:
    """The :class:`Site` list of a module, and the lines of each warning code in its code (docstrings left out)."""
    sites: list[Site] = []
    codes: dict[str, list[int]] = defaultdict(list)

    def walk(node: ast.AST, function: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.Expr) and isinstance(child.value, ast.Constant):
                continue                                                    # a docstring
            inner = function
            if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                inner = f"{function}.{child.name}".lstrip(".")
            text = _text_of(child)
            if isinstance(child, ast.Raise):
                shown = " ".join(ast.unparse(child).split())
                sites.append(Site("raise", file, function, child.lineno, child.lineno, shown))
            elif text:
                for code in _CODE.findall(text):
                    codes[code].append(child.lineno)
                if function and len(text.split()) >= 3:
                    sites.append(Site("text", file, function, child.lineno, child.end_lineno or child.lineno,
                                      " ".join(text.split())))
                continue                                                    # not the parts of an f-string
            walk(child, inner)

    walk(ast.parse(source), "")
    return sites, dict(codes)


@dataclass
class Reason:
    reason: str
    sites: list[Pattern]


def load_reasons(path: Path) -> list[Reason]:
    out = []
    for i, entry in enumerate(tomllib.loads(path.read_text(encoding="utf-8")).get("group", []), 1):
        if not str(entry.get("reason", "")).strip() or not entry.get("sites"):
            raise ValueError(f"{path.name}, group {i} needs a reason and sites")
        out.append(Reason(entry["reason"], [Pattern(t) for t in entry["sites"]]))
    return out


def tally(modules: dict[str, str], codes: set[str], lines: dict[str, set[int]], reasons: list[Reason],
          say=print, verbose: bool = False) -> int:
    """Print what of the *modules* (``{file: source}``) the *codes* and *lines* of a snapshot reached; returns 1 when
    a ``raise`` or a code is not reached and has no reason, or when a reason matches nothing of that kind."""
    sites: list[Site] = []
    found: dict[str, set[str]] = defaultdict(set)
    for file, source in sorted(modules.items()):
        here, here_codes = static_sites(file, source)
        sites += here
        for code in here_codes:
            found[code].add(file)

    def reached(site: Site) -> bool:
        return not lines.get(site.file, set()).isdisjoint(range(site.first, site.last + 1))

    missed: list[tuple[str, str, str]] = []        # (what, key, shown)
    for kind, name in (("code", "warning codes"), ("raise", "raise statements"), ("text", "message texts")):
        by_package: dict[str, list[int]] = {package: [0, 0] for package in INPUT_STAGE}
        items = ([(code, file, code in codes, "") for code, files in sorted(found.items()) for file in sorted(files)[:1]]
                 if kind == "code" else
                 [(site.key(), site.file, reached(site), f"line {site.first}: {site.shown}")
                  for site in sites if site.kind == kind])
        for key, file, hit, shown in items:
            package = next((p for p in INPUT_STAGE if file.startswith(p + "/")), None)
            if package is not None:
                by_package[package][0] += hit
                by_package[package][1] += 1
            if not hit:
                missed.append((kind, key, shown))
        total = [sum(column) for column in zip(*by_package.values())]
        parts = ", ".join(f"{package.removeprefix('flextool/')} {hit}/{n}" for package, (hit, n) in by_package.items())
        say(f"{name}: {total[0]} of {total[1]} reached ({parts})")
    elsewhere = sorted(codes - set(found))
    say(f"also reached: {len(elsewhere)} codes of later code (the first solve's data and the run's start)"
        + (f": {', '.join(elsewhere)}" if verbose else ""))

    code = 0
    say("\nnot reached:")
    left = [m for m in missed if m[0] != "text"]
    for group in reasons:
        hits = [m for m in left if any([p.matches(m[1]) for p in group.sites])]
        for pattern in group.sites:
            if not any(pattern.matches(m[1]) for m in left):
                code = 1
                say(f"  REASON NOT NEEDED: {pattern.text} ({group.reason})")
        left = [m for m in left if m not in hits]
        if hits:
            say(f"  {len(hits)}: {group.reason}")
            for _kind, key, shown in hits if verbose else ():
                say(f"      {key} {shown[:160]}")
    for kind, key, shown in left:
        code = 1
        say(f"  NO REASON GIVEN: {key} {shown[:160]}")
    if verbose:
        say("\nmessage texts not reached (some are parts of the raise statements above, or only for the debug log):")
        for kind, key, shown in missed:
            if kind == "text":
                say(f"      {key} {shown[:160]}")
    return code


def cmd_tally(args: argparse.Namespace) -> int:
    root = Path(args.snapshot_dir)
    codes: set[str] = set()
    lines: dict[str, set[int]] = defaultdict(set)
    files = sorted(root.glob(f"*/*{REACHED}"))
    if not files:
        print(f"no message snapshot in {root}", file=sys.stderr)
        return 2
    for path in files:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["lines"] is None:
            print("the snapshot was taken with a Python older than 3.12, which notes no reached lines", file=sys.stderr)
            return 2
        codes |= set(data["codes"])
        for file, numbers in data["lines"].items():
            lines[file] |= set(numbers)
    record = current_corpus.read_provenance(root) or {}
    if record.get("commit") != current_corpus.head_commit(REPO) or record.get("dirty"):
        print("note: the snapshot is of another commit or of a changed tree; the line numbers may not match")
    print(f"{len({path.parent for path in files})} cases")
    modules = {path.relative_to(REPO).as_posix(): path.read_text(encoding="utf-8")
               for package in INPUT_STAGE for path in sorted((REPO / package).rglob("*.py"))}
    return tally(modules, codes, lines, load_reasons(corpus.NOT_REACHED_FILE), verbose=args.verbose)


def cmd_list(args: argparse.Namespace) -> int:
    for case in select("", args.fast):
        print(f"{case.name:70s} {case.json or 'schema'}:{case.scenario}"
              + (f"  patch={case.patch}" if case.patch != "none" else ""))
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def selection(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--fast", action="store_true", help="only the everyday subset")
        sp.add_argument("--cases", default="", help="comma-separated case names (see list)")

    sp = sub.add_parser("snapshot", help="run the cases and record their messages")
    sp.add_argument("out_dir")
    selection(sp)
    sp.add_argument("-j", "--jobs", type=int, default=max(1, min(4, (os.cpu_count() or 2) // 2)))
    sp.add_argument("-v", "--verbose", action="store_true", help="one line per case")
    sp.set_defaults(func=cmd_snapshot)

    sp = sub.add_parser("compare", help="compare two snapshots")
    sp.add_argument("base_dir", metavar="BASE")
    sp.add_argument("new_dir", metavar="NEW")
    selection(sp)
    sp.add_argument("--accepted", default=str(corpus.ACCEPTED_FILE), help="the file of accepted differences")
    sp.set_defaults(func=cmd_compare)

    sp = sub.add_parser("tally", help="codes, raise statements and texts of the input stage the snapshot reached")
    sp.add_argument("snapshot_dir")
    sp.add_argument("-v", "--verbose", action="store_true", help="list every place that was not reached")
    sp.set_defaults(func=cmd_tally)

    sp = sub.add_parser("list", help="list the cases")
    sp.add_argument("--fast", action="store_true")
    sp.set_defaults(func=cmd_list)

    sp = sub.add_parser("_base", help=argparse.SUPPRESS)
    sp.add_argument("base")
    sp.add_argument("--path", required=True)
    sp.set_defaults(func=_cmd_base)

    sp = sub.add_parser("_inputs", help=argparse.SUPPRESS)
    sp.add_argument("cases", nargs="+")
    sp.add_argument("--bases", required=True)
    sp.add_argument("--path", required=True)
    sp.set_defaults(func=_cmd_inputs)

    sp = sub.add_parser("_run", help=argparse.SUPPRESS)
    sp.add_argument("case")
    sp.add_argument("form", choices=FORMS)
    sp.add_argument("--path", required=True)
    sp.add_argument("--out", required=True)
    sp.set_defaults(func=_cmd_run)

    args = ap.parse_args(argv)
    try:
        return int(args.func(args) or 0)
    except ValueError as exc:
        if args.cmd.startswith("_"):
            raise
        print(exc, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
