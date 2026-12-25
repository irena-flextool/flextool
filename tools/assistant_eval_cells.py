"""The calibration's results folders (``tools/assistant_eval.py``): the constants and refusals every
command shares, the JSON helpers, ``build`` and the grounding project's marker, and the records of a results
folder (its cells, run.json's plan and log, the daily budget, skipped cells).

The lowest module of the calibration tool: it never imports ``assistant_eval`` (which runs as ``__main__``).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
TOOLS = Path(__file__).resolve().parent
for _path in (ROOT, TOOLS):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import assistant_eval_scoring as scoring  # noqa: E402  (after the repository root is on the path)

from flextool.assistant._files import iso, utc_now  # noqa: E402  (the store's own; tests patch utc_now where read)

RECORD_FORMAT = 1
RUN_FILE = "run.json"
CELLS_DIR = "cells"
GRADING_FILE = "grading.json"
#: The requests of the cells that stopped without a record (``[{"ran_at", "requests", "cell", "code"}]``): they
#: count against the daily budget like the requests of the saved cells.
SPENT_FILE = "spent.json"
#: The turn stops that are the model's or the budget's behaviour and so a graded outcome: cut off, still too long
#: for the context (the fit refusal), the provider's refusal, the tool limit reached without an answer.  Any other
#: error stops the cell unsaved (C6-M5).
GRADED_STOPS = frozenset({"length", "context", "refused", "no_answer"})
#: What a results folder's ``run.json`` must match to be continued; the levels, questions and repeats only pick
#: the cells.
IDENTITY_KEYS = ("provider", "model", "base_url", "free_tier", "ollama_context", "knobs_relaxed",
                 "project_fingerprint", "set_version", "cpu_offload_allowed")
#: The value of an identity key a ``run.json`` from before that key was added stands for (it was always so).
IDENTITY_DEFAULTS = {"cpu_offload_allowed": False}
DEFAULT_OUT = ROOT / "_audit_reports" / "assistant_eval"
#: The daily request budget of an OpenRouter ``:free`` model (P3 §7.2).
FREE_DAILY_REQUESTS = 45
DEFAULT_SITTING = 37
#: The ledger provider key of calibration requests: the route's key with this suffix (shown apart in /usage).
CALIBRATION_SUFFIX = "#calibration"
OLLAMA_CONTEXTS = {"small": 16_384, "medium": 32_768, "large": 65_536}

NOT_GROUNDING = "This is not a grounding project made by assistant_eval build."
CHANGED_GROUNDING = "This is not a grounding project made by assistant_eval build (it has changed since: {what})."
UNSOLVED_GROUNDING = "This grounding project was built without its runs: build it again with assistant_eval build."
OTHER_RESULTS = "These results belong to another model or project; use a new --out folder."
DAILY_DONE = "Daily request budget used. Run again with --resume tomorrow."
DAILY_DONE_REMOTE = "Daily request budget used. Run again with --resume --accept-data-notice tomorrow."
HAS_RESULTS = "This folder has results already: add --resume to continue them, or use a new --out folder."


class Refused(Exception):
    """A refusal before any request: the message and the exit code."""

    def __init__(self, text: str, code: int = 2) -> None:
        super().__init__(text)
        self.code = code


def accept_route(preset: Any, base_url: str, route: Any, accepted: set, *, accept: bool, again: str,
                 what: str) -> None:
    """The data notice of a remote *route*, accepted for this process only (*accepted*): the calibration neither
    reads nor writes the chat's acknowledgements, so an acceptance here never covers a real chat and one given in
    the chat never covers a calibration.  :class:`Refused` (exit 3) when ``--accept-data-notice`` was not given;
    *again* is the command-line addition the rerun needs."""
    from flextool.assistant import endpoint

    key = endpoint.consent_key(preset.id, base_url, route)
    if not key.remote or key in accepted:
        return
    print(endpoint.consent_notice(route, required_headers=preset.required_headers), file=sys.stderr)
    print(endpoint.indicator_text(route), file=sys.stderr)
    if not accept:
        raise Refused(f"Nothing was sent. Run again with {again} to accept this notice for {what}.", code=3)
    accepted.add(key)


class CellStopped(Exception):
    """A turn of the cell ended in an error that is not the model's behaviour (connection, timeout, busy, key,
    model or routing, a fault): the cell is not saved and ``--resume`` asks it again.  *requests_sent*: the
    requests that reached the provider before the stop (they count against the daily budget).  *provider*: what
    the provider said in the stopping answer (:func:`failure_json`'s fields, ``None`` when no answer said
    anything); *attempts*: every failed attempt of the cell (:func:`failure_json`), the stopping one last;
    *said*: the console lines of what the provider said."""

    def __init__(self, text: str, requests_sent: int = 0, code: str = "", *, provider: dict | None = None,
                 attempts: Sequence[Mapping[str, Any]] = (), said: Sequence[str] = ()) -> None:
        super().__init__(text)
        self.requests_sent = requests_sent
        self.code = code
        self.provider = provider
        self.attempts = [dict(a) for a in attempts]
        self.said = list(said)
        #: The stopped turn's failed attempts (an earlier run's first) and seconds so far, for its checkpoint.
        self.current: dict[str, Any] = {}
        #: The usage of the requests after the last checkpoint (a streamed break-off): not in any turn's usage.
        self.lost_usage: list[dict[str, Any]] = []
        self.kept_text = ""


class DailyBudgetUsed(CellStopped):
    """The provider's quota is used: the run stops as when the daily budget is used (exit 0, D-Q4)."""


# --- small helpers --------------------------------------------------------------------------------------------
def write_json(path: Path, data: Any) -> None:
    """*data* as UTF-8 JSON at *path*, through a temp file and ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def git_state() -> dict[str, Any]:
    try:
        commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                                check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"],
                                    capture_output=True, text=True, check=True).stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}
    return {"commit": commit, "dirty": dirty}


def internal_levels(text: str) -> list[str]:
    """``basic,standard,advanced`` (or the internal names) as internal level names, in the order given."""
    from flextool.assistant import prompt

    out = []
    for part in [p.strip() for p in text.split(",") if p.strip()]:
        try:
            level = prompt.level_name(part)
        except ValueError:
            raise Refused(f"Unknown level {part!r}: use basic, standard and advanced.") from None
        if level not in out:
            out.append(level)
    if not out:
        raise Refused("Name at least one level.")
    return out


def parse_ollama_context(text: str | None) -> dict[str, int]:
    """``basic=16384,standard=32768,advanced=65536`` as ``{internal level: context}``."""
    if not text:
        return {}
    out: dict[str, int] = {}
    for part in [p.strip() for p in text.split(",") if p.strip()]:
        name, _, value = part.partition("=")
        if not value.strip().isdigit():
            raise Refused(f"--ollama-context: {part!r} is not level=tokens.")
        out[internal_levels(name)[0]] = int(value)
    return out


def variant_name(model: str, num_ctx: int) -> str:
    """The Ollama model with a *num_ctx* context the owner made once (P3 §7.3): ``gpt-oss:20b`` at 32 768 is
    ``gpt-oss-20b-32k``."""
    base = model.removesuffix(":latest").replace(":", "-").replace("/", "-")
    return f"{base}-{num_ctx // 1024}k"


# --- build ----------------------------------------------------------------------------------------------------
def cmd_build(args: argparse.Namespace) -> int:
    from tests.assistant.grounding_projects import GroundingBuildError, build_grounding_project

    started = time.monotonic()
    try:
        built = build_grounding_project(Path(args.out))
    except GroundingBuildError as exc:
        print(f"The grounding project was not built: {exc}", file=sys.stderr)
        return 1
    print(f"Built {built.path} in {time.monotonic() - started:.0f} s (fingerprint {built.fingerprint[:12]}).")
    return 0


def _key_or_refuse(preset: Any, base_url: str, model: str, route: Any) -> tuple[str, str]:
    """The key of *preset* (keyring or environment, never the command line) and where it came from, for ``run``
    and ``grade-ai``; :class:`Refused` with the chat's "no key" message when the preset needs one."""
    from flextool.assistant import keys
    from flextool.assistant.backends._common import error_context
    from flextool.assistant.llm_adapter import Connection
    from flextool.assistant.llm_errors import render

    key, source, note = keys.resolve_key(preset, base_url)
    if preset.key_required and not key:
        conn = Connection(base_url=base_url, model=model, api_key="", key_source="", knobs={}, route=route)
        raise Refused(render("no_key", error_context(preset, conn)) + (f" ({note})" if note else ""))
    return key or "", source.describe(preset) if key else ""


def check_marker(project: Path, *, allow_unsolved: bool = False) -> dict[str, Any]:
    """The marker of a grounding project as ``build`` left it; else :class:`Refused` (exit 2, before any request).
    Checked: the marker's format, that the project was solved (*allow_unsolved*: the tests' inputs-only project),
    the source database's hash, no other input source, no result folder of another run and every run's id."""
    from flextool import run_record
    from tests.assistant import grounding_projects as gp

    project = Path(project)
    try:
        marker = read_json(project / gp.MARKER_FILE)
    except (OSError, ValueError):
        raise Refused(NOT_GROUNDING) from None
    if not isinstance(marker, dict) or marker.get("format") != gp.MARKER_FORMAT \
            or not isinstance(marker.get("runs"), dict):
        raise Refused(NOT_GROUNDING)
    if not marker.get("solved") and not allow_unsolved:
        raise Refused(UNSOLVED_GROUNDING)

    def changed(what: str) -> Refused:
        return Refused(CHANGED_GROUNDING.format(what=what))

    source = project / "input_sources" / gp.SOURCE_NAME
    if not source.is_file() or gp.sha256_file(source) != marker.get("source_sha256"):
        raise changed("its source database")
    allowed = {gp.SOURCE_NAME, *(gp.SOURCE_NAME + tail for tail in ("-journal", "-wal", "-shm"))}
    for entry in sorted((project / "input_sources").iterdir()):
        if entry.name not in allowed:
            raise changed(f"another input source {entry.name}")
    runs: dict[str, Any] = marker["runs"]
    for output in sorted(p for p in project.glob("output_*") if p.is_dir()):
        for sub in sorted(p for p in output.iterdir() if p.is_dir()):
            if sub.name not in runs and any(sub.iterdir()):
                raise changed(f"results {output.name}/{sub.name} of another run")
    for folder, run_id in sorted(runs.items()):
        status = run_record.read_status_file(project / "output_parquet" / folder) or {}
        if status.get("run_id") != run_id:
            raise changed(f"the run in output_parquet/{folder}")
    return marker


# --- the records of a results folder --------------------------------------------------------------------------
def cell_id(question: str, level: str, repeat: int) -> str:
    return f"{question}__{level}__r{repeat}"


def cell_path(out: Path, cid: str) -> Path:
    return Path(out) / CELLS_DIR / f"{cid}.json"


def read_cells(out: Path) -> dict[str, dict]:
    folder = Path(out) / CELLS_DIR
    if not folder.is_dir():
        return {}
    return {p.stem: read_json(p) for p in sorted(folder.glob("*.json"))}


def requests_today(cells: Iterable[Mapping[str, Any]], today: str, spent: Iterable[Mapping[str, Any]] = (),
                   partials: Iterable[Mapping[str, int]] = ()) -> int:
    """The requests this results folder sent on the UTC day *today* (``YYYY-MM-DD``): those of its saved cells
    (by their ``requests_by_day``, else ``ran_at`` and ``requests_sent``), those of the cells that stopped, were
    replaced or whose checkpoint was thrown away (*spent*: by ``by_day``, ``day`` or ``ran_at``) and those the
    checkpoints of unfinished cells hold (*partials*, ``{day: requests}``).  Each request is counted once."""
    def of_record(c: Mapping[str, Any]) -> int:
        days = c.get("requests_by_day")
        if isinstance(days, dict):
            return int(days.get(today) or 0)
        return int(c.get("requests_sent") or 0) if str(c.get("ran_at") or "").startswith(today) else 0

    def of_spent(e: Mapping[str, Any]) -> int:
        days = e.get("by_day")
        if isinstance(days, dict):
            return int(days.get(today) or 0)
        day = e.get("day") or str(e.get("ran_at") or "")[:10]
        return int(e.get("requests") or 0) if day == today else 0

    return (sum(of_record(c) for c in cells) + sum(of_spent(e) for e in spent)
            + sum(int(d.get(today) or 0) for d in partials))


def read_spent(out: Path) -> list[dict]:
    path = Path(out) / SPENT_FILE
    return list(read_json(path)) if path.is_file() else []


def ended_before_answer(turn: Mapping[str, Any]) -> bool:
    """Whether a saved *turn* is a provider failure saved as a cut-off answer (calibration 2026-11-10): it stopped
    with "the connection ended before the answer was complete", without answer text, and its last request reported
    no output tokens (0 or none: a model's reasoning streamed before the break is not counted as output, a tool
    call or text is).  Saved by a runner from before the adapter retried such answers."""
    from flextool.assistant.llm_errors import MESSAGES

    error = turn.get("error") or {}
    if error.get("code") != "length" or error.get("message") != MESSAGES["length_no_finish"]:
        return False
    if str(turn.get("answer") or "").strip():
        return False
    usage = turn.get("usage") or []
    return not usage or not (usage[-1] or {}).get("output")


def misclassified(record: Mapping[str, Any]) -> bool:
    """Whether a saved cell has a turn that :func:`ended_before_answer`."""
    return any(ended_before_answer(t) for t in record.get("turns") or [])


def finished(record: Mapping[str, Any]) -> bool:
    """Whether a saved cell is done: run (not ``not_applicable``), no turn stopped by an error other than the
    graded stops (an older folder can hold a cell saved with a connection error: ``--resume`` asks it again), and
    no turn a provider failure saved as cut off (:func:`misclassified`; asked again too)."""
    if record.get("not_applicable"):
        return False
    return (all((t.get("error") or {}).get("code") in (None, *GRADED_STOPS) for t in record.get("turns") or [])
            and not misclassified(record))


def daily_budget(preset_id: str, model: str, given: int | None) -> int | None:
    """The requests a calibration may send in one UTC day: *given*, else 45 for an OpenRouter ``:free`` model, else
    no limit."""
    from flextool.assistant.budget import FREE_SUFFIX

    if given is not None:
        return given
    if preset_id == "openrouter" and model.strip().lower().endswith(FREE_SUFFIX):
        return FREE_DAILY_REQUESTS
    return None


def _open_results(out: Path, identity: dict[str, Any], resume: bool) -> None:
    run_file = Path(out) / RUN_FILE
    if run_file.is_file():
        if not resume:
            raise Refused(HAS_RESULTS)
        saved = read_json(run_file)
        missing = object()
        if any(saved.get(k, IDENTITY_DEFAULTS.get(k, missing)) != identity[k] for k in IDENTITY_KEYS):
            raise Refused(OTHER_RESULTS)
        return
    if (Path(out) / CELLS_DIR).is_dir() and any((Path(out) / CELLS_DIR).iterdir()):
        raise Refused(OTHER_RESULTS)
    write_json(run_file, {**identity, "format": RECORD_FORMAT, "created": iso(utc_now()),
                          MATRIX_KEY: {"questions": [], "levels": [], "repeat": 0, "automatic_at": {}}})


#: run.json's record of the cells its runs planned (every run adds its questions, levels and repeats; the
#: grading refuses a folder that misses one of them).  ``automatic_at``: level → whether the question asked only
#: at the automatic level is asked there (known once that level's setting is made).  A folder from before has
#: none; its planned cells are taken from the cells of every folder graded with it (:func:`expected_cells`).
MATRIX_KEY = "matrix"


def _plan_matrix(out: Path, questions: Sequence[str], levels: Sequence[str], repeat: int) -> None:
    """Add this run's questions, levels and repeats to run.json's matrix, before any cell is asked (a folder
    without a matrix, from before, is left as it is)."""
    run_file = Path(out) / RUN_FILE
    run = read_json(run_file)
    matrix = run.get(MATRIX_KEY)
    if matrix is None:
        return
    matrix["questions"] = [*matrix["questions"], *(q for q in questions if q not in matrix["questions"])]
    matrix["levels"] = [*matrix["levels"], *(lv for lv in levels if lv not in matrix["levels"])]
    matrix["repeat"] = max(int(matrix["repeat"]), repeat)
    write_json(run_file, run)


#: run.json's log of how each run sent its requests: ``[{"started", "pace", "stream"}]`` (``run --pace``,
#: ``--no-stream``).  Part of the folder's record, not of its identity: a ``--resume`` may change them.  A folder
#: from before has none (it was paced by the pacing alone, and streamed).
RUNS_KEY = "runs"


def _log_run(out: Path, sending: Mapping[str, Any]) -> None:
    run_file = Path(out) / RUN_FILE
    run = read_json(run_file)
    run[RUNS_KEY] = [*(run.get(RUNS_KEY) or []), {"started": iso(utc_now()), **sending}]
    write_json(run_file, run)


def _plan_automatic(out: Path, level: str, asked: bool) -> None:
    run_file = Path(out) / RUN_FILE
    run = read_json(run_file)
    matrix = run.get(MATRIX_KEY)
    if matrix is not None and matrix["automatic_at"].get(level) != asked:
        matrix["automatic_at"][level] = asked
        write_json(run_file, run)


def expected_cells(run: Mapping[str, Any], cells: Mapping[str, Mapping[str, Any]], qset: scoring.QuestionSet,
                   fallback: Mapping[str, Any]) -> tuple[set[str], list[str]]:
    """``(expected cell ids, unknown)`` of a results folder: its run.json matrix (or *fallback*, for a folder from
    before the matrix: the questions, levels and repeats of every folder graded with it).  A question asked only
    at the automatic level is expected at a level whose setting asks it; where that is not known yet (the level
    was never reached) it is in *unknown* as ``"S01__<level>__r1 (if <level> is the automatic level)"``."""
    matrix = run.get(MATRIX_KEY) or fallback
    automatic_at = dict(matrix.get("automatic_at") or {})
    if MATRIX_KEY not in run:
        # From the folder's own records: a level asks the automatic-only question where its applicable cells
        # name that level as the automatic one.
        for record in cells.values():
            level = record["cell"]["level_setting"]
            if record.get("not_applicable"):
                automatic_at.setdefault(level, False)
            else:
                automatic_at[level] = automatic_at.get(level, False) or (
                    (record.get("model") or {}).get("automatic_level") == level)
    expected: set[str] = set()
    unknown: list[str] = []
    for qid in matrix["questions"]:
        question = qset.questions.get(qid)
        if question is None:
            continue
        for level in matrix["levels"]:
            for repeat in range(1, int(matrix["repeat"]) + 1):
                cid = cell_id(qid, level, repeat)
                if not question.automatic_level_only or automatic_at.get(level):
                    expected.add(cid)
                elif level not in automatic_at and cid not in cells:
                    unknown.append(f"{cid} (if {level} is the automatic level)")
    return expected, unknown


#: run.json's record of the cells the owner skipped (``run --skip``): cell id → ``{status, reason, skipped_at,
#: attempts, requests}``.  Part of the folder's record, not of its identity (:data:`IDENTITY_KEYS`): a later
#: ``--resume`` is not refused, it leaves the cell out.  ``run --unskip`` moves an entry to :data:`UNSKIPPED_KEY`
#: with its ``unskipped_at``, and the next ``--resume`` asks the cell.
SKIPPED_KEY = "skipped"
UNSKIPPED_KEY = "unskipped"
SKIPPED_STATUS = "not applicable (skipped by owner)"


def skipped_cells(run: Mapping[str, Any]) -> dict[str, dict]:
    """The cells of a results folder the owner skipped (its run.json), cell id → entry."""
    return dict(run.get(SKIPPED_KEY) or {})


def parse_cell_id(cid: str) -> tuple[str, str, int]:
    """``(question, level, repeat)`` of a cell id ``G01__small__r1``."""
    question, level, repeat = cid.split("__")
    return question, level, int(repeat.removeprefix("r"))


def known_cells(run: Mapping[str, Any], cells: Mapping[str, Mapping[str, Any]]) -> set[str]:
    """Every cell id a results folder can have: each question × level × repeat of its run.json matrix (the
    automatic-level question at every level), or of its saved cells for a folder from before the matrix, and the
    saved and skipped cells."""
    matrix = run.get(MATRIX_KEY)
    if matrix is None:
        seen = [r["cell"] for r in cells.values()]
        matrix = {"questions": {c["question"] for c in seen}, "levels": {c["level_setting"] for c in seen},
                  "repeat": max((int(c.get("repeat") or 1) for c in seen), default=1)}
    planned = {cell_id(q, lv, r) for q in matrix["questions"] for lv in matrix["levels"]
               for r in range(1, int(matrix["repeat"]) + 1)}
    return planned | set(cells) | set(skipped_cells(run))


def _load_results(folders: Sequence[Path]) -> list[tuple[Path, dict, dict[str, dict]]]:
    loaded = []
    prints = set()
    for folder in folders:
        run_file = Path(folder) / RUN_FILE
        if not run_file.is_file():
            raise Refused(f"{folder} is not a results folder of assistant_eval run.")
        run = read_json(run_file)
        prints.add(run.get("project_fingerprint"))
        loaded.append((Path(folder), run, read_cells(folder)))
    if len(prints) > 1:
        raise Refused("These results folders come from different grounding projects; grade them apart.")
    return loaded
