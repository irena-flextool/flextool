"""``assistant_eval grade-ai`` (``tools/assistant_eval.py``): the grading folder and its cells, Opus's grading
through the API and the file route (exported requests, imported replies).
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import random
import sys
import threading
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from assistant_eval_cells import (
    CELLS_DIR,
    GRADING_FILE,
    Refused,
    _key_or_refuse,
    _load_results,
    accept_route,
    expected_cells,
    finished,
    parse_cell_id,
    read_json,
    skipped_cells,
    write_json,
)
from assistant_eval_run import (
    BackendFactory,
    CalibrationLedger,
    _default_backend_factory,
    _usage_json,
    read_partials,
    unfinished_text,
)
import assistant_eval_scoring as scoring
from flextool.assistant._files import iso, utc_now


# --- grading v2: the grading folder ---------------------------------------------------------------------------
GRADING_FORMAT = 2
REVIEW_FILE = "review.json"
AGREEMENT_FILE = "agreement.txt"
LOCK_FILE = ".grade-ai.lock"
#: The items' verdict letters the owner types.
LETTERS = {"r": "right", "m": "missing", "w": "wrong"}
OLD_GRADING = ("This grading folder was made by the earlier grading, which had no 'missing' verdict and no "
               "'incomplete' outcome. Its grades are not used. Grade into a new folder: --dir NEW_FOLDER.")
OTHER_FOLDERS = "This grading covers other results folders; use a new --dir."
CHANGED_MATERIAL = ("Cell {token} was graded from other material (its answer, the answer key or the rubric changed). "
                    "Run grade-ai --changed to grade the changed cells again, or use a new --dir.")
SUMMARY_DIR = "summary now reads a grading folder: summary --dir GRADING."
REASON_WITHHELD = "[reason withheld]"
#: The file route (``grade-ai --export-requests`` / ``--import-replies``): the same model graded through Claude
#: Code subagents, which read the exported requests and write the replies (no API request, no usage).
FILE_GRADER = "claude-opus-5-5 via Claude Code (file route)"
FILE_ROUTE = "file"
API_ROUTE = "api"
EXPORT_INDEX = "index.json"
EXPORT_FORMAT = 1
EXPORT_INSTRUCTIONS = (
    "Each <n>.request.txt is one grading request: act as the grader its SYSTEM section describes, grade the "
    "material of its USER section and write your reply, the JSON object alone, to <n>.reply.json in this folder. "
    "A <n>.retry.request.txt is the whole conversation of a retry (your first reply was not the asked JSON): "
    "write the reply to its last USER section to <n>.retry.reply.json.")
NO_GRADING_FILE_ROUTE = ("No grading in {folder}: the file route continues a grading that grade-ai started (its "
                         "grading.json fixes the blind order). Start it without any request: grade-ai ... "
                         "--start-only.")
START_ONLY_ALONE = ("--start-only only starts a grading (nothing is sent): give it without --export-requests, "
                    "--import-replies or --changed.")

CellKey = tuple[str, str]


def _cell_key(folder: Path, cid: str) -> CellKey:
    return (str(Path(folder).resolve()), cid)


def _stamps(records: Iterable[Mapping[str, Any]]) -> set[str]:
    """The times of the records the leak scan looks for: when each ran or was graded, and when it stopped and was
    continued (``resume.points``)."""
    out: set[str] = set()
    for r in records:
        out |= {str(r.get(k)) for k in ("ran_at", "graded_at") if r.get(k)}
        out |= {str(p.get(k)) for p in (r.get("resume") or {}).get("points") or [] for k in ("stopped_at", "resumed_at")
                if p.get(k)}
    return out


def _tool_text(record: Mapping[str, Any]) -> str:
    """The cell's tool calls as the leak scan's sources of dates and times: the results and the arguments the
    model wrote (a time range it asked for is no time of the run; ``ran_at`` is checked exactly all the same)."""
    return "\n".join(text for t in record.get("turns") or [] for c in t.get("tool_calls") or []
                     for text in (str(c.get("result") or ""), json.dumps(c.get("arguments"), ensure_ascii=False)))


def _turn_views(record: Mapping[str, Any]) -> list[scoring.TurnView]:
    return [scoring.TurnView.from_record(t) for t in record.get("turns") or []]


def _key_for(args: argparse.Namespace, records: Iterable[Mapping[str, Any]]) -> scoring.AnswerKey:
    path = Path(args.key)
    if not path.is_file():
        raise Refused(f"The answer key {path} does not exist yet: the independent oracle writes it.")
    key = scoring.load_key(path)
    if key.placeholder:
        raise Refused("The answer key is a placeholder: grading needs the oracle's key.")
    versions = {r.get("set_version") for r in records}
    if versions - {key.set_version}:
        raise Refused(f"The answer key answers question set {key.set_version}; these results are of "
                      f"{', '.join(map(str, sorted(versions)))}.")
    return key


def _read_grading(folder: Path) -> dict | None:
    """``grading.json`` of a v2 grading folder (``None`` when there is none); :class:`Refused` for the earlier
    format, before anything is written."""
    path = Path(folder) / GRADING_FILE
    if not path.is_file():
        return None
    state = read_json(path)
    if not isinstance(state, dict) or state.get("format") != GRADING_FORMAT:
        raise Refused(OLD_GRADING)
    return state


def own_model(run: Mapping[str, Any]) -> bool:
    """Whether a results folder's model is the AI grader's own (its cells test self-preference)."""
    import assistant_eval_analysis as analysis

    return run.get("provider") == analysis.GRADER_PROVIDER and str(run.get("model") or "").startswith(
        analysis.GRADER_MODEL)


@dataclasses.dataclass
class GradingCell:
    """One cell of a grading: its record (read only), the graded items, the material every grader sees and the
    hash of the request it makes; *state* is ``GRADING/cells/<n>.json`` (``None`` before Opus graded it)."""

    token: str
    key: CellKey
    record: dict
    run: dict
    question: scoring.Question
    entry: scoring.KeyEntry
    items: list[scoring.GradeItem]
    diagnostics: dict[str, str]
    empty: bool
    material: str
    request_sha256: str
    path: Path
    state: dict | None

    @property
    def judged(self) -> list[scoring.GradeItem]:
        return [i for i in self.items if not i.auto]

    @property
    def allowed(self) -> dict[str, tuple[str, ...]]:
        return {i.id: i.allowed for i in self.judged}

    @property
    def stale(self) -> bool:
        return self.state is not None and self.state.get("request_sha256") != self.request_sha256

    @property
    def ai(self) -> dict | None:
        """Opus's parsed grading (``None`` for none, an unparsed reply or an empty answer)."""
        ai = (self.state or {}).get("ai")
        return ai if ai and "unparsed" not in ai else None

    @property
    def unparsed(self) -> bool:
        return "unparsed" in ((self.state or {}).get("ai") or {})

    @property
    def route(self) -> str | None:
        """How the AI grade came: ``api`` (an Anthropic request; grades without a route are such) or ``file``
        (a Claude Code subagent through ``--export-requests`` / ``--import-replies``); ``None`` without one."""
        ai = (self.state or {}).get("ai")
        return str(ai.get("route") or API_ROUTE) if ai else None

    @property
    def graded(self) -> bool:
        """Opus graded it (an unparsed reply counts), or it has no answer (failed in code)."""
        return self.state is not None and (self.state.get("no_answer") or self.state.get("ai") is not None)

    @property
    def number(self) -> int:
        return int(self.token.lstrip("#"))


def request_hash(material: str, key: scoring.AnswerKey) -> str:
    """The hash of what a grading request is made from: the grader, the rubric, the system and user parts and the
    key's versions (an unchanged hash: the cell's grading still stands)."""
    import hashlib

    import assistant_eval_analysis as analysis

    data = json.dumps([analysis.GRADER_MODEL, scoring.RUBRIC_VERSION, key.set_version, key.key_version,
                       scoring.GRADER_PROMPT_V2, material], ensure_ascii=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


@dataclasses.dataclass
class SkippedCell:
    """A cell the owner skipped: its results folder and run.json, its id, its run.json entry and its question."""

    folder: Path
    run: dict
    cid: str
    entry: dict
    question: scoring.Question


@dataclasses.dataclass
class Grading:
    folder: Path
    state: dict
    cells: list[GradingCell]
    not_applicable: list[tuple[Path, dict, dict, str]]     # (folder, run, record, cell id)
    names: list[str]
    scan_names: list[str]
    stamps: set[str]
    key: scoring.AnswerKey
    old_grades: int
    #: The cells the owner skipped (``run --skip``): left out of every rate and agreement figure.
    skipped: list[SkippedCell] = dataclasses.field(default_factory=list)


def load_grading(args: argparse.Namespace, *, create: bool) -> Grading:
    """The grading of ``args.dir`` with the cells of its results folders (``args.results`` when *create*), checked:
    the earlier format refused, the folder set fixed by the first ``grade-ai``, every planned cell there and
    finished (:func:`_refuse_incomplete`).  Nothing is
    written (a new grading's ``grading.json`` is written by :func:`_start` once every check passed)."""
    folder = Path(args.dir)
    state = _read_grading(folder)
    if state is None:
        if not create:
            raise Refused(f"No grading in {folder}: run grade-ai first.")
        if not args.results:
            raise Refused("Give the results folders of every model to grade.")
    results = [Path(p) for p in (args.results or state["results"])]
    wanted = sorted(str(Path(p).resolve()) for p in results)
    if state is not None and args.results and wanted != sorted(state["results"]):
        raise Refused(OTHER_FOLDERS)
    raw = _load_results([Path(p) for p in wanted])
    # A cell the owner skipped is no gap and no cell of the grading (a record it has, unfinished, is not read).
    loaded = [(f, run, {cid: r for cid, r in cells.items() if cid not in skipped_cells(run)}) for f, run, cells in raw]
    records = {_cell_key(f, cid): r for f, _run, cells in loaded for cid, r in cells.items()}
    runs = {_cell_key(f, "")[0]: run for f, run, _cells in loaded}
    if not records:
        raise Refused(f"No cells in {', '.join(wanted)}.")
    qset = scoring.load_set(Path(args.set))
    _refuse_incomplete(loaded, qset)
    skipped = [SkippedCell(Path(f), run, cid, dict(entry), qset.questions[parse_cell_id(cid)[0]])
               for f, run, _cells in loaded for cid, entry in sorted(skipped_cells(run).items())]
    key = _key_for(args, records.values())
    applicable = sorted(k for k, r in records.items() if not r.get("not_applicable"))
    if state is None:
        seed = random.SystemRandom().randrange(2**31)
        order = list(applicable)
        random.Random(seed).shuffle(order)
        state = {"format": GRADING_FORMAT, "rubric_version": scoring.RUBRIC_VERSION, "seed": seed,
                 "results": wanted, "order": [list(k) for k in order],
                 "tokens": {f"#{n}": list(k) for n, k in enumerate(order, 1)}, "set_version": key.set_version,
                 "key_version": key.key_version, "grader_model": _grader_model(), "created": iso(utc_now()),
                 "recorded_not_applicable": []}
    order = [(str(f), str(c)) for f, c in state["order"]]
    if set(order) != set(applicable):
        raise Refused("The results folders hold other cells than this grading covers (cells added, removed or "
                      "now not applicable); use a new --dir.")
    run_pairs = [(f, run) for f, run, _c in loaded]
    names = scoring.identity_names(run_pairs, records.values())
    scan_names = scoring.identity_names(run_pairs, records.values(), folders=False)
    cells = []
    for n, k in enumerate(order, 1):
        token = f"#{n}"
        record = records[k]
        question = qset.questions[record["cell"]["question"]]
        entry = key.questions.get(question.id)
        if entry is None:
            raise Refused(f"The answer key has no entry for {question.id}.")
        views = _turn_views(record)
        max_calls = ((record.get("budget") or {}).get("caps") or {}).get("max_calls_per_turn")
        items, diagnostics = scoring.grading_items(question, entry, record["cell"]["level_setting"], views,
                                                   max_calls=max_calls)
        try:
            material = scoring.grader_material(record, question, entry, items, names,
                                               scoring.data_tag(state["seed"], token))
        except scoring.MaterialError:
            raise Refused(f"Cell {token}: its material contains its data tag; nothing was sent.") from None
        path = folder / CELLS_DIR / f"{n}.json"
        cells.append(GradingCell(token, k, record, runs[k[0]], question, entry, items, diagnostics,
                                 scoring.no_answer(views), material, request_hash(material, key), path,
                                 read_json(path) if path.is_file() else None))
    not_applicable = [(Path(f), runs[f], r, cid) for (f, cid), r in sorted(records.items()) if r.get("not_applicable")]
    old = sum(1 for r in records.values() if r.get("outcome") is not None or r.get("checks"))
    return Grading(folder, state, cells, not_applicable, names, scan_names, _stamps(records.values()), key, old,
                   skipped)


def _refuse_incomplete(loaded: Sequence[tuple[Path, dict, dict[str, dict]]], qset: scoring.QuestionSet) -> None:
    """:class:`Refused` when a results folder misses a cell of its run.json matrix, or holds one that is not
    finished: a cell that came back later would change the grading's cells, so nothing is graded before every
    folder is complete.  The refusal names the cells and the ``run --resume`` command of each folder."""
    seen = [r["cell"] for _f, _run, cells in loaded for r in cells.values()]
    fallback = {"questions": sorted({c["question"] for c in seen}),
                "levels": [lv for lv in scoring.LEVELS if any(c["level_setting"] == lv for c in seen)],
                "repeat": max((int(c.get("repeat") or 1) for c in seen), default=1)}
    lines = []
    total = 0
    for folder, run, cells in loaded:
        expected, unknown = expected_cells(run, cells, qset, fallback)
        skipped = skipped_cells(run)                  # the owner's skips are no gap
        unknown = [u for u in unknown if u.split(" ", 1)[0] not in skipped]
        missing = sorted(expected - set(cells) - set(skipped))
        unfinished = sorted(cid for cid, r in cells.items()
                            if cid not in skipped and not r.get("not_applicable") and not finished(r))
        # A cell with only a checkpoint is named by it (a checkpoint beside a finished record does not count).
        partials = {cid: p for cid, p in read_partials(folder).items()
                    if cid not in skipped and not (cid in cells and (finished(cells[cid])
                                                                     or cells[cid].get("not_applicable")))}
        named = ([f"{cid} ({unfinished_text(partials[cid])})" if cid in partials else f"{cid} (missing)"
                  for cid in missing] + unknown
                 + [f"{cid} ({unfinished_text(partials[cid])})" if cid in partials else f"{cid} (not finished)"
                    for cid in unfinished])
        if not named:
            continue
        total += len(named)
        command = (f"python tools/assistant_eval.py run --resume --project PROJECT --provider {run.get('provider')} "
                   f"--model {run.get('model')} --out {folder}")
        lines.append(f"{Path(folder).name}: {', '.join(named)}\n  complete them with: {command} (with the "
                     "levels, repeats and other options of its first run)")
    if lines:
        raise Refused(f"{total} cell(s) are missing or not finished; nothing is graded before every results "
                      "folder is complete:\n" + "\n".join(lines))


def _grader_model() -> str:
    import assistant_eval_analysis as analysis

    return analysis.GRADER_MODEL


def _refuse_stale(grading: Grading) -> None:
    stale = [c for c in grading.cells if c.stale]
    if stale:
        raise Refused(CHANGED_MATERIAL.format(token=stale[0].token) + f" ({len(stale)} cell(s) changed.)")


class _Lock:
    """``GRADING/.grade-ai.lock``, made exclusively by ``grade-ai`` and ``review``: two of them on one folder never
    both write (a review's verdicts are never overwritten by a ``grade-ai --changed``).  A grading folder the lock
    created is removed again when nothing else was written into it (a refused first ``grade-ai``)."""

    def __init__(self, folder: Path, command: str = "grade-ai") -> None:
        self.path = Path(folder) / LOCK_FILE
        self.command = command
        self.created = False

    def __enter__(self) -> _Lock:
        self.created = not self.path.parent.exists()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            raise Refused(f"Another grade-ai or review works on this grading folder ({self.path} exists). If none "
                          "does, delete that file.") from None
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(f"{os.getpid()} {self.command}\n")
        return self

    def __exit__(self, *exc: object) -> None:
        self.path.unlink(missing_ok=True)
        if self.created:
            try:
                self.path.parent.rmdir()            # only when empty
            except OSError:
                pass


# --- grade-ai: Opus grades every cell -------------------------------------------------------------------------
def _scan(grading: Grading, cell: GradingCell, text: str) -> list[str]:
    return scoring.leak_scan(text, names=grading.scan_names, stamps=grading.stamps, sources=_tool_text(cell.record))


def _request_text(material: str, allowed: Iterable[str] = ()) -> str:
    """Every text a grading request can send, as sent: the system part, the user part and the retry (the retry
    names only FlexTool's own item ids and field names)."""
    return "\n".join([scoring.GRADER_PROMPT_V2, material,
                      scoring.retry_text([f"Missing: {', '.join(allowed)} (give every item to grade a verdict)."])])


class RetryStopped(Exception):
    """A provider error during the "JSON only" retry: *pending* keeps the first reply (already paid), so the next
    ``grade-ai`` sends only the retry."""

    def __init__(self, error: Exception, pending: dict[str, Any]) -> None:
        super().__init__(str(error))
        self.error = error
        self.pending = pending


def ask_grader(backend: Any, material: str, allowed: Mapping[str, Sequence[str]], *, pacing: Any,
               on_usage: Callable[[Any], None], on_rejected: Callable[[Any], None], passed: Iterable[str] = (),
               pending: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """One grading request through FlexTool's retries and pacing, and at most one "JSON only" retry that names
    what was wrong: the parsed reply with ``attempts`` and ``usage``, or ``{"unparsed": text, ...}``.  *passed*
    are the items the automatic checks found right (a verdict for one is dropped, see
    :func:`scoring.check_reply`).  *on_usage* gets the usage of every request that reached the model,
    *on_rejected* every rate-limit or overload answer.

    A provider error in the retry raises :class:`RetryStopped` with the first reply; given back as *pending*, the
    next call sends only the retry (the first request is not paid twice)."""
    import assistant_eval_analysis as analysis
    from flextool.assistant.llm_adapter import Message, Request
    from flextool.assistant.llm_errors import LLMError
    from flextool.assistant.llm_retry import RetryPolicy, call_with_retries

    cancel = threading.Event()
    messages = [Message("user", material)]
    usage: list[dict[str, Any]] = []
    last = ""
    problems: list[str] = []
    start = 0
    if pending:
        last, usage, problems, start = str(pending["reply"]), list(pending["usage"]), list(pending["problems"]), 1
        messages += [Message("assistant", last or "(no text)"), Message("user", scoring.retry_text(pending["problems"]))]
    for attempt in range(start, 2):
        # No prompt caching: every cell's prompt is unique, so a cache write would only cost more.
        req = Request(system=(scoring.GRADER_PROMPT_V2,), tools=(), messages=tuple(messages),
                      max_output_tokens=analysis.GRADER_MAX_OUTPUT, tool_choice="none", cache=False)
        try:
            reply = call_with_retries(lambda req=req: backend.stream(req, lambda _e: None, cancel), RetryPolicy(),
                                      lambda _e: None, cancel, on_rejected=on_rejected, pacing=pacing)
        except LLMError as exc:
            if attempt == 0:
                raise
            raise RetryStopped(exc, {"reply": last, "usage": usage, "problems": problems,
                                     "retry_error": exc.code}) from exc
        on_usage(reply.usage)
        usage.append(_usage_json(reply.usage))
        last, parsed, problems = read_reply(reply.message.text if reply.message is not None else "", allowed, passed)
        if parsed is not None:
            return graded_result(parsed, attempt + 1, usage)
        messages += [Message("assistant", last or "(no text)"), Message("user", scoring.retry_text(problems))]
    return unparsed_result(last, usage, problems)


def read_reply(text: str, allowed: Mapping[str, Sequence[str]], passed: Iterable[str] = ()) \
        -> tuple[str, dict[str, Any] | None, list[str]]:
    """``(text, parsed, problems)`` of a grader reply, whichever route it came by: its reasoning blocks removed,
    then :func:`scoring.check_reply` (the strict check)."""
    from flextool.assistant.thoughts import strip_thoughts

    last = strip_thoughts(text)
    parsed, problems = scoring.check_reply(last, allowed, passed)
    return last, parsed, problems


def graded_result(parsed: Mapping[str, Any], attempts: int, usage: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {**parsed, "attempts": attempts, "usage": list(usage)}


def unparsed_result(last: str, usage: Sequence[Mapping[str, Any]], problems: Sequence[str]) -> dict[str, Any]:
    """A reply invalid after the retry: kept (cut) for the owner, who grades the cell from scratch."""
    return {"unparsed": last[:2_000], "attempts": 2, "usage": list(usage), "problems": list(problems)}


def _new_state(cell: GradingCell, previous: Mapping[str, Any] | None) -> dict[str, Any]:
    history = list((previous or {}).get("history") or [])
    if previous:
        history.append({k: previous.get(k) for k in ("request_sha256", "graded_at", "no_answer", "ai", "owner_first",
                                                     "owner", "changes", "regrades")})
    return {"token": cell.token, "cell": list(cell.key), "request_sha256": cell.request_sha256,
            "rubric_version": scoring.RUBRIC_VERSION, "items": [i.to_json() for i in cell.items],
            "no_answer": cell.empty, "ai": None, "owner_first": None, "owner": None, "changes": [], "regrades": [],
            "history": history, "recorded": list((previous or {}).get("recorded") or []), "graded_at": None}


def _fresh_state(cell: GradingCell) -> dict | None:
    """``cells/<n>.json`` as it is now on disk: what a ``review`` wrote since the grading was loaded is kept."""
    return read_json(cell.path) if cell.path.is_file() else None


def _current_state(cell: GradingCell) -> dict[str, Any]:
    """The cell's state re-read from disk (a pending retry continued: no new history entry)."""
    return dict(_fresh_state(cell) or cell.state or {})


def _record_ai(cell: GradingCell, result: Mapping[str, Any], *, pending: bool) -> None:
    """Saves the AI grade *result* of *cell* (``cells/<n>.json``, atomically): a review written meanwhile is kept,
    an earlier grade moves into the history (``--changed``), a continued pending retry adds no history entry."""
    base = _current_state(cell) if pending else _new_state(cell, _fresh_state(cell))
    base.pop("pending", None)
    cell.state = {**base, "ai": dict(result), "graded_at": iso(utc_now())}
    write_json(cell.path, cell.state)


def _to_grade(grading: Grading, changed: bool) -> tuple[list[GradingCell], list[GradingCell]]:
    """``(todo, send)``: the cells grade-ai grades now (not graded, or changed with *changed*) and of them those
    with an answer (one request each).  Refused: changed cells without *changed*, and any leak the blinding
    self-test finds in a request as it would be sent (every hit named, nothing sent)."""
    stale = [c for c in grading.cells if c.stale]
    if stale and not changed:
        raise Refused(CHANGED_MATERIAL.format(token=stale[0].token) + f" ({len(stale)} cell(s) changed.)")
    todo = [c for c in grading.cells if c.state is None or c.stale or not c.graded]
    send = [c for c in todo if not c.empty]
    # The blinding self-test of every request this run would send, all of it as sent, before anything is sent.
    hits = [(c, found) for c in send for found in [_scan(grading, c, _request_text(c.material, c.allowed))] if found]
    if hits:
        raise Refused("\n".join(f"Cell {c.token}: the grader material reveals {', '.join(found)}; nothing was sent."
                                for c, found in hits))
    return todo, send


def cmd_grade_ai(args: argparse.Namespace, *, backend_factory: BackendFactory | None = None,
                 say: Callable[[str], None] = print) -> int:
    try:
        if args.start_only and (args.export_requests or args.import_replies or args.changed):
            raise Refused(START_ONLY_ALONE)
        if args.export_requests and args.import_replies:
            raise Refused("Give --export-requests or --import-replies, not both.")
        if args.export_requests or args.import_replies:
            if _read_grading(Path(args.dir)) is None:
                raise Refused(NO_GRADING_FILE_ROUTE.format(folder=args.dir))
            if args.export_requests:                # it only reads the grading folder: no lock
                return _export_requests(args, Path(args.export_requests), say)
            with _Lock(Path(args.dir)):
                return _import_replies(args, Path(args.import_replies), say)
        if _read_grading(Path(args.dir)) is None and len(args.results) == 1 and not args.single_model:
            raise Refused("Grading one model is not blind: give the results folders of every model of the matrix "
                          "(their cells are shuffled together), or --single-model.")
        with _Lock(Path(args.dir)):
            if args.start_only:
                return _start_only(args, say)
            return _grade_ai(args, backend_factory or _default_backend_factory, say)
    except Refused as exc:
        print(str(exc), file=sys.stderr)
        return exc.code


def _grade_ai(args: argparse.Namespace, backend_factory: BackendFactory, say: Callable[[str], None]) -> int:
    import assistant_eval_analysis as analysis
    from flextool.assistant import endpoint, providers
    from flextool.assistant.llm_adapter import Connection
    from flextool.assistant.llm_errors import LLMError, message_for
    from flextool.assistant.llm_retry import Pacing
    from flextool.assistant.pacing import PROCESS_PACER, pace_key
    from flextool.assistant.usage import Ledger

    grading = load_grading(args, create=True)
    for line in analysis.mixed_settings(c.record for c in grading.cells):
        say(line)
    if grading.old_grades:
        say(f"{grading.old_grades} cells carry grades from the earlier grading; they are ignored.")
    todo, send = _to_grade(grading, args.changed)
    total = len(grading.cells)
    backend = ledger = route = preset = None
    if send:
        preset = providers.PRESETS[analysis.GRADER_PROVIDER]
        base_url = preset.base_url or ""
        route = endpoint.route_for(preset, base_url, model=analysis.GRADER_MODEL)
        accept_route(preset, base_url, route, set(), accept=args.accept_data_notice, again="--accept-data-notice",
                     what="the synthetic grounding answers")
        api_key, source = _key_or_refuse(preset, base_url, analysis.GRADER_MODEL, route)
        conn = Connection(base_url=base_url, model=analysis.GRADER_MODEL, api_key=api_key, key_source=source,
                          knobs={}, route=route)
    if not (grading.folder / GRADING_FILE).is_file():
        write_json(grading.folder / GRADING_FILE, grading.state)
    for c in todo:
        if c.empty:
            c.state = {**_new_state(c, _fresh_state(c)), "graded_at": iso(utc_now())}
            write_json(c.path, c.state)
    if not send:
        say(f"Every cell is graded ({total}; {sum(c.empty for c in grading.cells)} without an answer are failed "
            "in code).")
        return 0
    ledger = CalibrationLedger(Ledger())
    backend = backend_factory(preset, conn)
    try:
        paced = bool(getattr(type(backend), "paces", False))
        pacer = backend.pacer if paced else PROCESS_PACER
        pacer.prepare(pace_key(backend.origin), providers.pacing_seed(preset, False))
        pacing = Pacing(pace_key(backend.origin), pacer, here=not paced, label=route.label)

        def on_usage(usage: Any) -> None:
            ledger.record(preset.id, route.label, analysis.GRADER_MODEL, usage)

        def on_rejected(_err: Any) -> None:
            ledger.record_rejected(preset.id, route.label, analysis.GRADER_MODEL)

        for done, c in enumerate(send, 1):
            # A first reply kept from a retry a provider error stopped: only the retry is sent again.
            pending = (c.state or {}).get("pending") if not c.stale else None
            try:
                result = ask_grader(backend, c.material, c.allowed, pacing=pacing, on_usage=on_usage,
                                    on_rejected=on_rejected, passed=[i.id for i in c.items if i.auto],
                                    pending=pending)
            except (LLMError, RetryStopped) as raised:
                exc = raised.error if isinstance(raised, RetryStopped) else raised
                if exc.partial_usage is not None or exc.streamed:
                    ledger.record(preset.id, route.label, analysis.GRADER_MODEL, exc.partial_usage)
                if isinstance(raised, RetryStopped):
                    base = _current_state(c) if pending else _new_state(c, _fresh_state(c))
                    c.state = {**base, "pending": raised.pending}
                    write_json(c.path, c.state)
                say(f"Stopped at cell {c.token} of {total}: {message_for(exc, 'terminal')} Run the same command "
                    "again to continue.")
                return 1
            _record_ai(c, result, pending=bool(pending))
            say(f"Cell {c.token}: graded ({done} of {len(send)} to send"
                + ("; the reply could not be read" if "unparsed" in result else "") + ").")
    finally:
        backend.close()
    say(f"Every cell is graded ({total}; {sum(c.empty for c in grading.cells)} without an answer are failed in "
        "code). Next: review --dir.")
    return 0


def _start_only(args: argparse.Namespace, say: Callable[[str], None]) -> int:
    """``grade-ai --start-only``: every check of a first ``grade-ai`` (the folder set, every folder complete, the
    blinding self-test of every request it would send) and its ``grading.json`` (the blind order, its one seed
    drawn now), without any request: no key, no data notice, no cell graded.  The file route then continues it.
    A grading folder already started is left as it is."""
    if _read_grading(Path(args.dir)) is not None:
        say(f"The grading in {args.dir} is started already (its grading.json fixes the blind order); nothing was "
            "changed. Next: grade-ai ... --export-requests OUT, or grade-ai without --start-only.")
        return 0
    import assistant_eval_analysis as analysis

    grading = load_grading(args, create=True)
    for line in analysis.mixed_settings(c.record for c in grading.cells):
        say(line)
    if grading.old_grades:
        say(f"{grading.old_grades} cells carry grades from the earlier grading; they are ignored.")
    todo, send = _to_grade(grading, False)
    write_json(grading.folder / GRADING_FILE, grading.state)
    empty = len(todo) - len(send)
    say(f"Started the grading in {grading.folder}: {len(grading.cells)} cells in blind order, {len(send)} to "
        "send" + (f", {empty} without an answer (failed in code)" if empty else "") + "; nothing was sent. Next: "
        "grade-ai ... --export-requests OUT (the file route), or grade-ai without --start-only (the API).")
    return 0


# --- grade-ai, the file route: Claude Code subagents grade instead of the API ---------------------------------
def request_file_text(material: str, retry: tuple[str, Sequence[str]] | None = None) -> str:
    """A grading request as a plain text an LLM agent reads: ``SYSTEM:`` then ``USER:``, exactly the system part
    and the user part the API request sends.  *retry* ``(first reply, problems)`` adds the "JSON only" retry as
    the API sends it: the first reply (``ASSISTANT:``) and the retry text (``USER:``)."""
    parts = ["SYSTEM:", scoring.GRADER_PROMPT_V2, "", "USER:", material]
    if retry is not None:
        first, problems = retry
        parts += ["", "ASSISTANT:", first or "(no text)", "", "USER:", scoring.retry_text(problems)]
    return "\n".join(parts) + "\n"


def _write_text(path: Path, text: str) -> None:
    """*text* at *path*, through a temp file and ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def _set_aside(path: Path) -> bool:
    """A reply that answered other material is kept as ``<name>.stale``, never read again."""
    if not path.is_file():
        return False
    os.replace(path, path.with_name(path.name + ".stale"))
    return True


def _export_paths(out: Path, cell: GradingCell) -> dict[str, Path]:
    n = cell.number
    return {"request": out / f"{n}.request.txt", "reply": out / f"{n}.reply.json",
            "retry_request": out / f"{n}.retry.request.txt", "retry_reply": out / f"{n}.retry.reply.json"}


def _token_range(tokens: Sequence[str]) -> str:
    numbers = sorted(int(t.lstrip("#")) for t in tokens)
    return f"#{numbers[0]}–#{numbers[-1]}" if numbers else "none"


def _export_requests(args: argparse.Namespace, out: Path, say: Callable[[str], None]) -> int:
    """``grade-ai --export-requests OUT``: the request of every cell grade-ai would send now, as
    ``OUT/<n>.request.txt``, and ``OUT/index.json`` (the tokens and their request hashes; no model, level or
    folder name).  The same selection, blinding and leak scan as the API route; nothing is written to the grading
    folder.  A reply in OUT to a cell whose request changed since the last export is set aside."""
    grading = load_grading(args, create=False)
    todo, send = _to_grade(grading, args.changed)
    old = read_json(out / EXPORT_INDEX) if (out / EXPORT_INDEX).is_file() else {}
    before = {e["token"]: e["request_sha256"] for e in old.get("cells") or []}
    entries, aside = [], 0
    for c in send:
        paths = _export_paths(out, c)
        if before.get(c.token) not in (None, c.request_sha256):
            aside += sum(_set_aside(paths[k]) for k in ("reply", "retry_request", "retry_reply"))
        _write_text(paths["request"], request_file_text(c.material))
        entries.append({"token": c.token, "request": paths["request"].name, "reply": paths["reply"].name,
                        "request_sha256": c.request_sha256})
    write_json(out / EXPORT_INDEX, {"format": EXPORT_FORMAT, "instructions": EXPORT_INSTRUCTIONS,
                                    "cells": entries})
    empty = sum(1 for c in todo if c.empty)
    say(f"Exported {len(entries)} request(s) to {out} ({_token_range([e['token'] for e in entries])})"
        + (f"; {empty} cell(s) without an answer need none (import fails them in code)" if empty else "")
        + (f"; {aside} reply file(s) to an earlier request set aside as .stale" if aside else "")
        + ". When the replies are written: grade-ai ... --import-replies " + str(out))
    return 0


def _import_replies(args: argparse.Namespace, out: Path, say: Callable[[str], None]) -> int:
    """``grade-ai --import-replies OUT``: each exported cell's ``OUT/<n>.reply.json`` through the same strict
    check as an API reply, recorded as the API route records it (grader :data:`FILE_GRADER`, route ``file``, no
    usage).  A cell whose request changed since the export is refused (export again).  A reply that fails the
    check is not recorded: ``OUT/<n>.retry.request.txt`` gets the API's retry, and a later import reads
    ``OUT/<n>.retry.reply.json`` (invalid again: recorded unparsed, as the API route does).  A graded cell is never
    overwritten unless it changed and ``--changed`` is given; running it again continues."""
    if not (out / EXPORT_INDEX).is_file():
        raise Refused(f"No {EXPORT_INDEX} in {out}: run grade-ai --export-requests {out} first.")
    index = read_json(out / EXPORT_INDEX)
    if not isinstance(index, dict) or index.get("format") != EXPORT_FORMAT:
        raise Refused(f"{out / EXPORT_INDEX} is not an export of grade-ai --export-requests; export again.")
    grading = load_grading(args, create=False)
    todo, _send = _to_grade(grading, args.changed)
    waiting = {c.token for c in todo}
    for c in todo:
        if c.empty:                        # failed in code, as the API route records it
            c.state = {**_new_state(c, _fresh_state(c)), "graded_at": iso(utc_now())}
            write_json(c.path, c.state)
    by_token = {c.token: c for c in grading.cells}
    recorded, retry, missing, refused, done = [], [], [], [], []
    for entry in index.get("cells") or []:
        token = str(entry.get("token"))
        c = by_token.get(token)
        if c is None:
            refused.append(token)
            say(f"Cell {token}: not a cell of this grading; export again.")
            continue
        if token not in waiting:
            done.append(token)             # graded already (not overwritten)
            continue
        if entry.get("request_sha256") != c.request_sha256:
            refused.append(token)
            say(f"Cell {token}: its request changed since the export (its answer, the answer key or the rubric); "
                f"not recorded. Export again: grade-ai ... --export-requests {out}")
            continue
        paths = _export_paths(out, c)
        if not paths["reply"].is_file():
            missing.append(token)
            continue
        passed = [i.id for i in c.items if i.auto]
        first, parsed, problems = read_reply(paths["reply"].read_text(encoding="utf-8"), c.allowed, passed)
        result: dict[str, Any] | None = None
        if parsed is not None:
            result = graded_result(parsed, 1, [])
        else:
            text = request_file_text(c.material, (first, problems))
            found = _scan(grading, c, text)
            if found:
                refused.append(token)
                say(f"Cell {token}: the retry request reveals {', '.join(found)}; not written.")
                continue
            current = paths["retry_request"].read_text(encoding="utf-8") if paths["retry_request"].is_file() else None
            if current == text and paths["retry_reply"].is_file():
                last, parsed, problems = read_reply(paths["retry_reply"].read_text(encoding="utf-8"), c.allowed,
                                                    passed)
                result = graded_result(parsed, 2, []) if parsed is not None else unparsed_result(last, [], problems)
            else:
                if current != text:        # a retry reply to an earlier first reply answers another retry
                    _set_aside(paths["retry_reply"])
                    _write_text(paths["retry_request"], text)
                retry.append(token)
                continue
        pending = (c.state or {}).get("pending") if not c.stale else None
        _record_ai(c, {**result, "grader": FILE_GRADER, "route": FILE_ROUTE}, pending=bool(pending))
        recorded.append(token)
    left = sum(1 for c in grading.cells if not c.graded)
    say(f"Recorded {len(recorded)}; needing a retry {len(retry)}"
        + (f" (write <n>.retry.reply.json for {', '.join(retry)})" if retry else "")
        + f"; missing {len(missing)}" + (f" ({_token_range(missing)})" if missing else "")
        + (f"; refused {len(refused)}" if refused else "") + (f"; graded already {len(done)}" if done else "")
        + f". {left} of {len(grading.cells)} cells still wait for a grade.")
    return 2 if refused else 0
