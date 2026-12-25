"""``assistant_eval run`` (``tools/assistant_eval.py``): the level settings, one cell asked through the chat
stack, its checkpoint (a cell continued from the request that failed) and the run over every cell.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import dataclasses
import json
import math
import re
import sys
import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from assistant_eval_cells import (
    CALIBRATION_SUFFIX,
    CellStopped,
    DAILY_DONE,
    DAILY_DONE_REMOTE,
    DailyBudgetUsed,
    GRADED_STOPS,
    IDENTITY_DEFAULTS,
    IDENTITY_KEYS,
    OTHER_RESULTS,
    RECORD_FORMAT,
    RUN_FILE,
    Refused,
    SKIPPED_KEY,
    SKIPPED_STATUS,
    SPENT_FILE,
    UNSKIPPED_KEY,
    _key_or_refuse,
    _log_run,
    _open_results,
    _plan_automatic,
    _plan_matrix,
    accept_route,
    cell_id,
    cell_path,
    check_marker,
    daily_budget,
    finished,
    git_state,
    internal_levels,
    known_cells,
    misclassified,
    parse_ollama_context,
    read_cells,
    read_json,
    read_spent,
    requests_today,
    skipped_cells,
    variant_name,
    write_json,
)
import assistant_eval_scoring as scoring
from flextool.assistant._files import iso, utc_now
from flextool.update_flextool.install_info import flextool_version


def _attempts(cid: str, spent: Sequence[Mapping[str, Any]], spent_known: bool, saved: Mapping[str, Any] | None,
              partial: Any = None) -> tuple[int | None, int | None]:
    """``(attempts, requests)`` a cell took: the attempts are every stop and replaced record of spent.json (a
    checkpoint's own list of stops repeats them, so it is not counted) and the saved record; the requests are
    those of spent.json (also a thrown-away checkpoint's), of the saved record and those its checkpoint holds.
    ``(None, None)`` when nothing tells (no spent.json, a folder from before it, no record, no checkpoint)."""
    entries = [e for e in spent if e.get("cell") == cid]
    if not spent_known and saved is None and partial is None:
        return None, None
    requests = (sum(int(e.get("requests") or 0) for e in entries) + int((saved or {}).get("requests_sent") or 0)
                + sum(held_requests(partial).values()))
    return sum(1 for e in entries if e.get("code") != "discarded") + (saved is not None), requests


def _closest(cid: str, known: Iterable[str]) -> str:
    import difflib

    close = difflib.get_close_matches(cid, sorted(known), n=3, cutoff=0.6)
    return f" (closest: {', '.join(close)})" if close else " (a cell id is like G01__small__r1)"


def mark_skipped(out: Path, identity: Mapping[str, Any], skip: Sequence[str], unskip: Sequence[str],
                 reason: str | None, say: Callable[[str], None]) -> None:
    """``run --skip`` / ``--unskip``: record in run.json that the owner leaves the cells *skip* out (with *reason*,
    the time and the attempts spent.json and the saved records show) and that *unskip* are asked again by the next
    ``--resume``.  Nothing is asked.  :class:`Refused` before anything is written for a folder of another model
    or project, an unknown cell id (the closest named), a finished or not-applicable cell to skip, a cell
    skipped already, or one to unskip that is not skipped."""
    run_file = Path(out) / RUN_FILE
    if not run_file.is_file():
        raise Refused(f"No results in {out}: --skip and --unskip are for a results folder of assistant_eval run.")
    run = read_json(run_file)
    missing = object()
    if any(run.get(k, IDENTITY_DEFAULTS.get(k, missing)) != identity[k] for k in IDENTITY_KEYS):
        raise Refused(OTHER_RESULTS)
    if skip and not (reason or "").strip():
        raise Refused("Give the reason with --skip-reason TEXT; it is kept with the skip.")
    if reason and not skip:
        raise Refused("--skip-reason goes with --skip.")
    both = sorted(set(skip) & set(unskip))
    if both:
        raise Refused(f"Both --skip and --unskip: {', '.join(both)}.")
    cells = read_cells(out)
    known = known_cells(run, cells)
    unknown = [cid for cid in [*skip, *unskip] if cid not in known]
    if unknown:
        raise Refused("\n".join(f"No cell {cid} in {Path(out).name}{_closest(cid, known)}." for cid in unknown))
    skipped = skipped_cells(run)
    problems = []
    for cid in skip:
        saved = cells.get(cid)
        if cid in skipped:
            problems.append(f"{cid} is skipped already ({skipped[cid].get('reason')}); --unskip it first.")
        elif saved is not None and saved.get("not_applicable"):
            problems.append(f"{cid} is not applicable already ({saved['not_applicable']}).")
        elif saved is not None and finished(saved):
            problems.append(f"{cid} is finished: a finished cell is graded, not skipped.")
    quota_na = {cid for cid in unskip if cid not in skipped and (cells.get(cid) or {}).get(NA_SCOPE_KEY) == "cell"}
    problems += [f"{cid} is not skipped." for cid in unskip if cid not in skipped and cid not in quota_na]
    if problems:
        raise Refused("\n".join(problems))
    spent_known = (Path(out) / SPENT_FILE).is_file()
    spent = read_spent(out)
    partials = read_partials(out)
    now = iso(utc_now())
    for cid in dict.fromkeys(skip):
        attempts, requests = _attempts(cid, spent, spent_known, cells.get(cid), partials.get(cid))
        skipped[cid] = {"status": SKIPPED_STATUS, "reason": reason.strip(), "skipped_at": now, "attempts": attempts,
                        "requests": requests}
        say(f"{cid}: {SKIPPED_STATUS}: {reason.strip()} (attempts: "
            f"{'not known' if attempts is None else attempts}).")
    for cid in dict.fromkeys(unskip):
        if cid in quota_na:
            # Not applicable for the provider's quota per request: the record goes (its requests stay counted,
            # written first) and the next --resume asks the cell from the start.
            record = cells[cid]
            if int(record.get("requests_sent") or 0):
                spent.append(_replaced(record, cid))
                write_json(Path(out) / SPENT_FILE, spent)
            run[UNSKIPPED_KEY] = [*(run.get(UNSKIPPED_KEY) or []),
                                  {"cell": cid, "status": f"not applicable ({record.get('not_applicable')})",
                                   "quota": record.get("quota"), "unskipped_at": now}]
            cell_path(out, cid).unlink()
            say(f"{cid}: no longer not applicable; run --resume asks it from the start.")
            continue
        run[UNSKIPPED_KEY] = [*(run.get(UNSKIPPED_KEY) or []), {"cell": cid, **skipped.pop(cid), "unskipped_at": now}]
        say(f"{cid}: no longer skipped; run --resume asks it.")
    run[SKIPPED_KEY] = skipped
    write_json(run_file, run)
    say("Nothing was asked.")


# --- run ------------------------------------------------------------------------------------------------------
Prober = Callable[..., Any]
BackendFactory = Callable[..., Any]
OllamaInfo = Callable[[str, str], dict[str, Any]]


def ollama_info(base_url: str, model: str) -> dict[str, Any]:
    """``{num_ctx, size, size_vram}`` of a loaded Ollama model: ``num_ctx`` from ``/api/show`` (its parameters),
    the sizes from ``/api/ps``.  Only for a model server on this computer or the local network."""
    import urllib.request

    from flextool.assistant import net

    base = base_url.rstrip("/").removesuffix("/v1")
    if not net.is_local(base):
        raise Refused("The Ollama context check needs a model server on this computer or the local network.")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def ask(method: str, path: str, payload: dict | None) -> dict:
        data = json.dumps(payload).encode() if payload is not None else None
        req = urllib.request.Request(base + path, data=data, method=method,
                                     headers={"Content-Type": "application/json"})
        with opener.open(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8"))

    show = ask("POST", "/api/show", {"model": model})
    num_ctx = None
    found = re.search(r"(?m)^\s*num_ctx\s+(\d+)", str(show.get("parameters") or ""))
    if found:
        num_ctx = int(found.group(1))
    wanted = {model, model if ":" in model else f"{model}:latest"}
    entry = next((e for e in ask("GET", "/api/ps", None).get("models") or []
                  if isinstance(e, dict) and {e.get("name"), e.get("model")} & wanted), None)
    size = entry.get("size") if entry else None
    vram = entry.get("size_vram") if entry else None
    return {"num_ctx": num_ctx, "size": size, "size_vram": vram}


class CalibrationLedger:
    """The usage ledger with the requests of a calibration under the route's key + ``#calibration`` and its label +
    ``(calibration)``, so ``/usage`` and the window list them apart (P3 §7.2, m11)."""

    def __init__(self, ledger: Any) -> None:
        self.ledger = ledger

    def record(self, provider_key: str, label: str, model: str, usage: Any, **kwargs: Any) -> bool:
        return self.ledger.record(provider_key + CALIBRATION_SUFFIX, f"{label} (calibration)", model, usage, **kwargs)

    def record_rejected(self, provider_key: str, label: str, model: str, attempts: int = 1, **kwargs: Any) -> bool:
        return self.ledger.record_rejected(provider_key + CALIBRATION_SUFFIX, f"{label} (calibration)", model,
                                           attempts, **kwargs)


@dataclasses.dataclass
class Setting:
    """One level setting of the model: the model id sent (an Ollama context variant), its facts and budget."""

    level: str
    model: str
    facts: Any
    choice: Any
    budget: Any
    route: Any
    ollama: dict[str, Any] | None
    not_applicable: str | None = None


def failure_json(err: Any, red: Callable[[str], str]) -> dict[str, Any]:
    """One failed request attempt for spent.json and the records: FlexTool's code, and the HTTP status, the
    provider's error code and its message (redacted, at most ``MAX_PROVIDER_SAID`` characters) when the provider
    answered with an error; ``None`` for each the provider did not say.  For a Google quota answer also the quotas
    it names (metric, quota id, limit, model) and the wait it suggests in seconds (``quota``, ``retry_delay``)."""
    said = err.provider_said
    return {"code": err.code, "status": said.status if said else None, "provider_code": said.code if said else None,
            "message": red(said.message) if said else None,
            "quota": [q.as_json() for q in said.quota] if said else [],
            "retry_delay": said.retry_delay if said else None}


def said_lines(final: Any, failed: Sequence[Any], red: Callable[[str], str],
               earlier_json: Sequence[Mapping[str, Any]] = ()) -> list[str]:
    """The console lines after FlexTool's message: what the provider said in the stopping answer, then what it
    said in the earlier failed attempts of the cell (each different text once, with how often): *earlier_json*
    first (the stopped turn's attempts an earlier run kept in its checkpoint, :func:`failure_json`), then
    *failed*."""
    from flextool.assistant.llm_errors import provider_said_line

    lines = []
    line = provider_said_line(final) if final is not None else None
    if line:
        lines.append(red(line))
    earlier: dict[str, int] = {}
    for attempt in earlier_json:
        text = _said_text(attempt)
        if text is not None:
            earlier[text] = earlier.get(text, 0) + 1
    for err in failed:
        if err is not final and err.provider_said is not None:
            text = red(err.provider_said.text())
            earlier[text] = earlier.get(text, 0) + 1
    lines += [f"  earlier attempt{'s' if n > 1 else ''} ({n}): {text}" for text, n in earlier.items()]
    return lines


def _usage_json(usage: Any) -> dict[str, Any]:
    return dataclasses.asdict(usage) if usage is not None else {}


def _prompt_ratio(requests: Sequence[Mapping[str, Any]]) -> dict[str, float | None]:
    """Reported / estimated prompt tokens: ``text`` over each turn's first request (instructions, question,
    schemas), ``tool_results`` over what each later request of a turn adds (tool calls and results)."""
    first_rep = first_est = 0
    add_rep = add_est = 0
    for turn in requests:
        reqs = [r for r in turn if r.get("reported") is not None]
        if not reqs:
            continue
        first_rep += reqs[0]["reported"]
        first_est += reqs[0]["text"] + reqs[0]["tools"]
        for before, after in zip(reqs, reqs[1:]):
            d_est = (after["text"] + after["tools"]) - (before["text"] + before["tools"])
            d_rep = after["reported"] - before["reported"]
            if d_est > 0:
                add_est += d_est
                add_rep += d_rep
    return {"text": round(first_rep / first_est, 3) if first_est else None,
            "tool_results": round(add_rep / add_est, 3) if add_est else None}


# --- checkpoints: a cell continued from the request that failed (item 216) ---------------------------------------
#: ``<out>/partial/<cell id>.json``: the checkpoint of a cell that has not finished.  Not in ``cells/``, whose
#: ``*.json`` are the records.  It holds what was sent, unredacted (0600): never share a results folder with it.
PARTIAL_DIR = "partial"
PARTIAL_FORMAT = 1
#: The keys of a checkpoint file, all of them always; a file with another set is of another format.
PARTIAL_KEYS = ("format", "cell", "identity", "setting_key", "flextool_version", "git", "created", "updated",
                "turns", "current", "session", "requests_by_day", "stopped", "stops", "resumes")
CURRENT_KEYS = ("turn", "notices", "failed_attempts", "seconds")
#: The keys of one finished turn of a record (and of a checkpoint's ``turns``), as :func:`run_cell` writes them.
TURN_KEYS = ("user", "answer", "tool_calls", "rounds", "calls", "continuations", "stop", "notices", "error",
             "failed_attempts", "limit_hit", "fit_compactions", "truncated", "seconds", "usage", "requests")
#: The keys of one stop of a checkpoint (``stops``), all of them always.
STOP_KEYS = ("code", "turn", "round", "request", "request_sha256", "est_input", "provider", "lost_usage",
             "stopped_at", "pace", "stream")
#: The stops after which the cell is kept and ``--resume`` continues it from its checkpoint: the provider busy or
#: limiting (also its per-minute input-token quota and its daily quota), no connection, no answer in time, and the
#: service unable to read a tool call in the model's answer (``tool_call_unreadable``, Ollama's "error parsing tool
#: call": the service's format problem with one answer, never a graded stop).  Any other stop (key, permission,
#: credit, model, routing, tools, history, a fault) throws the checkpoint away.
TEMPORARY_STOPS = frozenset({"busy", "rpm", "tpm_input", "connection", "timeout", "quota", "tool_call_unreadable"})
#: A cell whose same request the provider refused for its input tokens per minute this many times in a row is not
#: applicable (the request alone is over the quota; CAL-FINDING 2026-11-10): recorded, never asked again.
QUOTA_PER_REQUEST = "provider quota per request"
QUOTA_REPEATS = 2
#: The same request stopped this many times in a row (any other temporary code): the runner says so.
SAME_REQUEST_REPEATS = 3
#: A record's ``not_applicable_scope``: ``"cell"`` = this cell only, whatever its level setting (never asked
#: again by ``--resume``; ``--unskip`` takes it back).  Without it a not-applicable record is the setting's.
NA_SCOPE_KEY = "not_applicable_scope"


def partial_path(out: Path, cid: str) -> Path:
    return Path(out) / PARTIAL_DIR / f"{cid}.json"


def read_partials(out: Path) -> dict[str, Any]:
    """The checkpoint files of a results folder, cell id → content (``None`` for a file that does not read as
    JSON).  Temp files (``….json.<writer>.tmp``) are not matched."""
    folder = Path(out) / PARTIAL_DIR
    if not folder.is_dir():
        return {}
    found: dict[str, Any] = {}
    for p in sorted(folder.glob("*.json")):
        try:
            found[p.stem] = read_json(p)
        except (OSError, ValueError):
            found[p.stem] = None
    return found


def held_requests(partial: Any) -> dict[str, int]:
    """``{UTC day: requests}`` a checkpoint file holds (none for one of another format)."""
    days = partial.get("requests_by_day") if isinstance(partial, dict) else None
    if not isinstance(days, dict):
        return {}
    return {str(d): int(n) for d, n in days.items() if isinstance(n, int) and not isinstance(n, bool)}


def unfinished_text(partial: Any) -> str:
    """``unfinished: checkpoint at turn 2, request 7`` (grade-ai's refusal and the console): only the position is
    read from a checkpoint, never its history (which is unredacted)."""
    current = partial.get("current") if isinstance(partial, dict) else None
    turn = current.get("turn") if isinstance(current, dict) else "?"
    return f"unfinished: checkpoint at turn {turn}, request {sum(held_requests(partial).values()) + 1}"


def setting_key(setting: Setting) -> dict[str, Any]:
    """What a cell's requests are made from beyond the folder's identity: the level, the model id sent, the window
    and its source, the caps and result caps, the compaction rhythm, the history policy, the free plan, the route
    kind, the hashes of the instructions and tools, the tools' behaviour batch
    (:data:`flextool.assistant.ASSISTANT_BEHAVIOUR`) and the version of the model facts
    (:data:`flextool.assistant.model_facts.FACTS_VERSION`).  A checkpoint of another key starts its cell again."""
    from flextool.assistant import ASSISTANT_BEHAVIOUR, budget, prompt
    from flextool.assistant.model_facts import FACTS_VERSION
    from flextool.assistant.session import text_hash, tool_specs, tools_hash

    b = setting.budget
    history, history_turns = budget.history_policy(setting.level)
    caps = {k: getattr(b.result_caps, k) for k in ("max_rows", "max_chars", "max_results", "max_items")}
    key = {"level": setting.level, "model": setting.model, "window": b.window, "window_source": b.window_source,
           "caps": {"max_rounds": b.level.max_rounds, "max_calls_per_turn": b.level.max_calls_per_turn,
                    "max_calls_per_round": b.level.max_calls_per_round,
                    "max_continuations": b.level.max_continuations, "max_output_tokens": b.max_output_tokens},
           "result_caps": caps, "compaction_every": b.compaction_every, "keep_recent_turns": b.keep_recent_turns,
           "history": [history, history_turns], "free_tier": b.free_tier,
           "route": setting.route.kind if setting.route else None,
           "system_hash": text_hash(list(prompt.system_layers("terminal", setting.level))),
           "tools_hash": tools_hash(tool_specs(setting.level)), "behaviour": ASSISTANT_BEHAVIOUR,
           "facts_version": FACTS_VERSION}
    return json.loads(json.dumps(key))


def partial_problem(partial: Any, identity: Mapping[str, Any], key: Mapping[str, Any]) -> str | None:
    """Why a checkpoint file cannot continue its cell here (``None``: it can): another format (a key missing or
    unknown: never a default), another model or project, another behaviour of the tools, another level setting,
    other instructions or tools."""
    if not isinstance(partial, dict) or set(partial) != set(PARTIAL_KEYS) or partial.get("format") != PARTIAL_FORMAT:
        return "a checkpoint of another format"
    current = partial.get("current")
    if not isinstance(current, dict) or set(current) != set(CURRENT_KEYS) or not isinstance(partial["stops"], list) \
            or not isinstance(partial["resumes"], list) or not isinstance(partial["turns"], list):
        return "a checkpoint of another format"
    session = partial["session"]
    if not isinstance(session, dict) or not isinstance(session.get("pending"), dict) \
            or not isinstance(session.get("state"), dict) \
            or any(not isinstance(e, dict) or set(e) != set(STOP_KEYS) for e in partial["stops"]) \
            or any(not isinstance(t, dict) or set(t) != set(TURN_KEYS) for t in partial["turns"]):
        return "a checkpoint of another format"
    if partial["identity"] != {k: identity[k] for k in IDENTITY_KEYS}:
        return "the checkpoint belongs to another model or project"
    saved = partial["setting_key"]
    if isinstance(saved, dict) and saved.get("behaviour") != key["behaviour"]:
        # Before the tools' behaviour was recorded (no "behaviour") or under another batch: never continued.
        return "the assistant's behaviour changed since this checkpoint"
    if not isinstance(saved, dict) or set(saved) != set(key):
        return "a checkpoint of another format"
    if saved.get("system_hash") != key["system_hash"] or saved.get("tools_hash") != key["tools_hash"]:
        return "the instructions or tools changed"
    changed = [k for k in key if saved.get(k) != key[k]]
    if changed:
        return f"the level setting changed: {', '.join(changed)}"
    return None


class CheckpointRefused(Exception):
    """The session refused the checkpoint (:class:`~flextool.assistant.session.CheckpointMismatch`): nothing was
    sent; the cell starts again from the start."""


class CellCheckpoint:
    """The checkpoint file of one cell (:data:`PARTIAL_DIR`).  :meth:`save` is the session's ``on_checkpoint``
    (through :func:`run_cell`): just before each request it writes the cell's finished turns, the current turn's
    notices and failed attempts, the session's snapshot and ``requests_by_day`` (the answered requests whose replies
    it holds, by UTC day); then, when the day's budget is used, it sets the cell's cancel event so that nothing is
    sent (``budget_stop``).  A write that fails is said once; the cell goes on without a checkpoint."""

    def __init__(self, out: Path, cid: str, *, identity: Mapping[str, Any], key: Mapping[str, Any],
                 git: Mapping[str, Any], say: Callable[[str], None], previous: dict | None = None,
                 over_budget: Callable[[dict[str, int]], bool] = lambda _days: False) -> None:
        self.path = partial_path(out, cid)
        self.cid = cid
        self.say = say
        self.over_budget = over_budget
        self.cancel = threading.Event()
        self.budget_stop = False
        self.write_failed = False
        now = iso(utc_now())
        self.data: dict[str, Any] = dict(previous) if previous is not None else {
            "format": PARTIAL_FORMAT, "cell": cid, "identity": {k: identity[k] for k in IDENTITY_KEYS},
            "setting_key": dict(key), "flextool_version": flextool_version(), "git": dict(git), "created": now,
            "updated": now, "turns": [], "current": None, "session": None, "requests_by_day": {}, "stopped": False,
            "stops": [], "resumes": []}
        #: The commit of the run that wrote the checkpoint before (a resume may run another one: recorded).
        self.previous_git = (previous or {}).get("git")
        self.data["git"] = dict(git)
        self.data["flextool_version"] = flextool_version()
        #: The requests held by the file as last written (each request counted once: those after it are the
        #: stop's, the file's are its own until it is removed).
        self.on_disk: dict[str, int] = held_requests(previous) if previous is not None else {}
        self.exists = previous is not None
        self.turn_usage = 0              # the current turn's usage entries the last checkpoint holds

    @property
    def held(self) -> int:
        return sum(held_requests(self.data).values())

    def save(self, turns: Sequence[Mapping[str, Any]], current: dict[str, Any], snapshot: dict) -> None:
        total = sum(len(t["usage"]) for t in turns) + len(snapshot["turn_usage"])
        days = dict(held_requests(self.data))
        new = total - sum(days.values())
        if new > 0:
            today = iso(utc_now())[:10]
            days[today] = days.get(today, 0) + new
        self.turn_usage = len(snapshot["turn_usage"])
        self.data.update(turns=[dict(t) for t in turns], current=current, session=snapshot, requests_by_day=days,
                         updated=iso(utc_now()), stopped=False)
        self._write()
        if self.over_budget(days):
            self.budget_stop = True
            self.cancel.set()                # nothing is sent: call_with_retries checks it before the send

    def _write(self) -> bool:
        if self.write_failed:
            return False
        from flextool.assistant import _files

        try:
            _files.write_text_atomic(self.path, _files.dumps(self.data), private=True)
        except OSError as exc:
            self.write_failed = True
            self.say(f"{self.cid}: the checkpoint could not be written ({exc}); the cell goes on without one.")
            return False
        self.exists = True
        self.on_disk = held_requests(self.data)
        return True

    def stop(self, entry: dict[str, Any], current: dict[str, Any] | None) -> bool:
        """Write the stop into the file (before its spent.json entry: a crash between the two counts the requests
        twice, never not at all).  ``False`` when there is no file to continue from."""
        if not self.exists or self.write_failed or self.data.get("session") is None:
            return False
        if current is not None:
            self.data["current"] = {**self.data["current"], **current}
        self.data["stops"] = [*self.data["stops"], entry]
        self.data["stopped"] = True
        return self._write()

    def resumed(self, point: dict[str, Any]) -> None:
        self.data["resumes"] = [*self.data["resumes"], point]

    def discard(self, spend: Callable[[dict[str, Any]], None]) -> None:
        """Remove the file; the requests it held are written to spent.json first (``discarded``, per day)."""
        for day, n in sorted(self.on_disk.items()):
            if n:
                spend({"ran_at": iso(utc_now()), "day": day, "requests": n, "cell": self.cid, "code": "discarded"})
        self.remove()

    def remove(self) -> None:
        with contextlib.suppress(OSError):
            self.path.unlink()
        self.exists = False
        self.on_disk = {}


def _said_text(attempt: Mapping[str, Any]) -> str | None:
    """What the provider said in a failed attempt kept as JSON (:func:`failure_json`), as the console shows it."""
    from flextool.assistant.llm_errors import ProviderSaid

    if attempt.get("status") is None and not attempt.get("provider_code") and not attempt.get("message"):
        return None
    return ProviderSaid(attempt.get("status"), attempt.get("provider_code") or "", attempt.get("message") or "").text()


def run_cell(project: Path, qset: scoring.QuestionSet, question: scoring.Question, setting: Setting, *,
             backend: Any, preset: Any, ledger: Any, say: Callable[[str], None],
             checkpoint: CellCheckpoint | None = None) -> dict[str, Any]:
    """Ask *question* in a fresh conversation (S01: one conversation for its turns) at *setting*; the turns of
    the record, redacted, each with its failed request attempts (``failed_attempts``, :func:`failure_json`).
    Raises :class:`CellStopped` when a turn ends in an error that is not a graded stop (:data:`GRADED_STOPS`),
    :class:`DailyBudgetUsed` when the provider says the quota is used; either carries every failed attempt of
    this run of the cell and what the provider said.

    *checkpoint*: just before each request the cell is checkpointed there; a checkpoint it holds already (a cell
    that stopped, or a process that died) is continued: its finished turns are kept, the session restored and its
    pending request sent again (:class:`CheckpointRefused`, before anything is sent, when the session refuses
    it)."""
    from flextool.assistant.context import make_context
    from flextool.assistant.llm_adapter import Notice
    from flextool.assistant.llm_errors import message_for
    from flextool.assistant.session import SESSION_MESSAGES, TRUNCATION_SHARE, CheckpointMismatch, Session, TurnCaps
    from flextool.assistant.store import Conversation, new_id

    ctx = make_context(project, input_source=qset.project.get("input_source"), scenario=question.scenario,
                       front_end="terminal")
    ctx.caps = setting.budget.result_caps
    now = iso(utc_now())
    conversation = Conversation(id=new_id(), project_key="calibration", project_name=ctx.project_name,
                                project_path=ctx.project_path, created=now, updated=now, origin=backend.origin,
                                level=setting.level)
    failed: list[Any] = []              # every failed request attempt of this run of the cell, in order
    red = ctx.redact
    turns: list[dict[str, Any]] = []
    # The turn being asked: its number, notices, first failed attempt of this run, start, and what an earlier run
    # of it left (notices, failed attempts and seconds up to its checkpoint).
    live: dict[str, Any] = {"number": 0, "notices": [], "before": 0, "started": 0.0, "prior": None}

    def current() -> dict[str, Any]:
        prior = live["prior"] or {"notices": [], "failed_attempts": [], "seconds": 0.0}
        return {"turn": live["number"], "notices": [*prior["notices"], *(red(n) for n in live["notices"])],
                "failed_attempts": [*prior["failed_attempts"], *(failure_json(e, red) for e in failed[live["before"]:])],
                "seconds": round(prior["seconds"] + time.monotonic() - live["started"], 2)}

    def on_checkpoint(snapshot: dict) -> None:
        if checkpoint is not None:
            checkpoint.save(turns, current(), snapshot)

    session = Session(ctx, backend, preset, conversation=conversation, caps=TurnCaps.from_budget(setting.budget),
                      tier=setting.level, store=None, ledger=ledger, facts=setting.facts, route=setting.route,
                      budget=setting.budget, on_attempt_error=failed.append,
                      on_checkpoint=on_checkpoint if checkpoint is not None else None)
    resume = checkpoint.data if checkpoint is not None and checkpoint.data.get("session") is not None else None
    start = 1
    if resume is not None:
        try:
            session.restore(resume["session"])
        except CheckpointMismatch as exc:
            raise CheckpointRefused(str(exc)) from None
        turns[:] = [dict(t) for t in resume["turns"]]
        start = int(resume["current"]["turn"])
    cancel = checkpoint.cancel if checkpoint is not None else threading.Event()
    loaded = getattr(setting.facts, "loaded_context", None)
    local = setting.route.kind in ("loopback", "local_network") and setting.route.forwarded_to is None
    for number, text in enumerate(question.turns, start=1):
        if number < start:
            continue
        resuming = resume is not None and number == start
        notices: list[str] = []

        def on_event(event: Any, notices: list[str] = notices) -> None:
            if isinstance(event, Notice):
                notices.append(event.text)

        live.update(number=number, notices=notices, before=len(failed), started=time.monotonic(),
                    prior=dict(resume["current"]) if resuming else None)
        if resuming:
            result = session.resume_turn(on_event, cancel)
        else:
            result = session.run_turn(text, on_event, cancel)
        state = current()
        if result.error is not None and result.error.code not in GRADED_STOPS:
            sent = sum(len(t["usage"]) for t in turns) + len(result.usage)
            stop = DailyBudgetUsed if result.error.code == "quota" else CellStopped
            attempts = [failure_json(e, red) for e in failed]
            if not any(e is result.error for e in failed):
                attempts.append(failure_json(result.error, red))     # an error of no request attempt
            earlier = [a for a in (live["prior"] or {}).get("failed_attempts", [])]
            exc = stop(message_for(result.error, "terminal"), sent, result.error.code,
                       provider=failure_json(result.error, red) if result.error.provider_said else None,
                       attempts=attempts, said=said_lines(result.error, failed, red, earlier))
            exc.current = {"failed_attempts": state["failed_attempts"], "seconds": state["seconds"]}
            exc.lost_usage = [_usage_json(u) for u in result.usage[checkpoint.turn_usage:]] if checkpoint else []
            raise exc
        messages = [m for m in conversation.messages if m.turn == number]
        results = {m.tool_call_id: m for m in messages if m.role == "tool"}
        calls = []
        for m in messages:
            for call in m.tool_calls if m.role == "assistant" else ():
                res = results.get(call.id)
                calls.append({"name": call.name, "arguments": json.loads(red(json.dumps(call.arguments)))
                              if call.arguments is not None else red(call.raw_arguments),
                              "ok": bool(res is not None and not res.is_error),
                              "result": red(res.text) if res is not None else ""})
        requests = [{"text": r.text, "tools": r.tools, "reported": r.reported} for r in result.requests]
        truncated = sum(1 for r in result.requests
                        if local and loaded and r.reported is not None and r.reported >= TRUNCATION_SHARE * loaded)
        turns.append({
            "user": red(text), "answer": red(result.text), "tool_calls": calls, "rounds": result.rounds,
            "calls": result.calls, "continuations": result.continuations,
            "stop": "end" if result.ok else (result.error.code if result.error else "error"),
            "notices": state["notices"],
            "error": ({"code": result.error.code, "message": red(message_for(result.error, "terminal")),
                       "provider": (failure_json(result.error, red) if result.error.provider_said else None)}
                      if result.error is not None else None),
            "failed_attempts": state["failed_attempts"],
            # The instruction a blank reply answered is not kept in the conversation.
            "limit_hit": (any(m.role == "user" and m.text == SESSION_MESSAGES["limit"] for m in messages)
                          or (result.error is not None and result.error.code == "no_answer")),
            "fit_compactions": [*(live["prior"] or {}).get("notices", []), *notices].count(SESSION_MESSAGES["fit"]),
            "truncated": truncated, "seconds": state["seconds"],
            "usage": [_usage_json(u) for u in result.usage], "requests": requests,
        })
        say(f"  {question.id} turn {number}: {result.rounds} round(s), {result.calls} call(s), "
            f"{'ok' if result.ok else turns[-1]['stop']}")
    from flextool.assistant.prompt import context_blocks

    return {"turns": turns,
            **context_fields(context_blocks([m.text for m in conversation.messages if m.role == "user"]))}


def context_fields(blocks: str | list[str] | None) -> dict[str, Any]:
    """``{context_block, facts_hash}`` of a cell from the context blocks its questions carried, oldest first
    (redacted, as they were sent; one block or ``None`` also do): the last block, and the SHA-256 of the model
    facts of every block that has them, in order (one block: of its facts; ``None`` without facts), so the summary
    can warn of repeats that saw other facts (another latest run, changed input data) in any of their questions."""
    from flextool.assistant.model_facts import HEADER
    from flextool.assistant.prompt import CONTEXT_END

    if blocks is None:
        blocks = []
    elif isinstance(blocks, str):
        blocks = [blocks]
    facts = [block[block.index(HEADER):].removesuffix(CONTEXT_END).rstrip("\n")
             for block in blocks if HEADER in block]
    joined = "\n\n".join(facts)
    return {"context_block": blocks[-1] if blocks else None,
            "facts_hash": hashlib.sha256(joined.encode("utf-8")).hexdigest() if facts else None}


def _record(question: scoring.Question, setting: Setting, repeat: int, *, preset: Any, identity: Mapping[str, Any],
            knobs_sent: Mapping[str, Any], free_tier: bool, git: Mapping[str, Any],
            turns: list[dict[str, Any]] | None, sending: Mapping[str, Any]) -> dict[str, Any]:
    b = setting.budget
    choice = setting.choice
    requests_sent = sum(len(t["usage"]) for t in turns or [])
    offload = None if setting.not_applicable else cpu_offload(setting.ollama)
    return {
        "format": RECORD_FORMAT,
        "cell": {"model": identity["model"], "level_setting": setting.level, "question": question.id,
                 "class": question.cls, "repeat": repeat},
        "model": {"preset": preset.id, "route": setting.route.kind if setting.route else None,
                  "model": setting.model,
                  "automatic_level": choice.automatic if choice else None,
                  "level_source": choice.source if choice else None,
                  "window": b.window if b else None, "window_source": b.window_source if b else None,
                  "free_tier": free_tier, "ollama": setting.ollama, "cpu_offload": offload,
                  "knobs_sent": dict(knobs_sent),
                  "knobs_relaxed": bool(identity.get("knobs_relaxed")), **sending},
        "not_applicable": setting.not_applicable,
        "budget": ({"caps": {"max_rounds": b.level.max_rounds, "max_calls_per_turn": b.level.max_calls_per_turn,
                             "max_calls_per_round": b.level.max_calls_per_round,
                             "max_output_tokens": b.max_output_tokens},
                    "result_caps": {k: getattr(b.result_caps, k)
                                    for k in ("max_rows", "max_chars", "max_results", "max_items")},
                    "compaction_every": b.compaction_every, "keep_recent_turns": b.keep_recent_turns,
                    "prompt_ratio": _prompt_ratio([t["requests"] for t in turns or []])} if b else None),
        "turns": turns or [],
        "set_version": identity["set_version"],
        "project_fingerprint": identity["project_fingerprint"], "flextool_version": flextool_version(),
        "git": dict(git), "ran_at": iso(utc_now()), "requests_sent": requests_sent, "purpose": "calibration",
    }


def cpu_offload(ollama: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """``{size, size_vram, cpu_share}`` of an Ollama variant that is partly on the CPU (``size_vram`` below
    ``size``, in bytes; ``cpu_share`` the part of ``size`` not in graphics memory), else None."""
    size, vram = (ollama or {}).get("size"), (ollama or {}).get("size_vram")
    if not (isinstance(size, int) and isinstance(vram, int) and 0 <= vram < size):
        return None
    return {"size": size, "size_vram": vram, "cpu_share": round((size - vram) / size, 4)}


def _default_prober(preset: Any, conn: Any, cancel: threading.Event, *, needed: int) -> Any:
    from flextool.assistant import probes

    return probes.probe(preset, conn, cancel, needed=needed)


def _default_backend_factory(preset: Any, conn: Any) -> Any:
    from flextool.assistant.llm_adapter import make_backend

    return make_backend(preset, conn)


def _setting(level: str, model: str, *, preset: Any, base_url: str, conn_for: Callable[[str, Any], Any],
             prober: Prober, info: OllamaInfo | None, wanted_context: int | None, free_tier: bool,
             cache: dict[str, Any], allow_cpu_offload: bool = False) -> Setting:
    """The facts and budget of one level setting: the model is probed (an Ollama variant loaded and its context
    and graphics memory read); the level is the one asked for, the window rule sets the caps.  A variant partly
    on the CPU is not applicable unless *allow_cpu_offload*; a smaller loaded context than asked never is."""
    from flextool.assistant import budget, endpoint, probes, prompt, tiers
    from flextool.assistant.llm_errors import LLMError, message_for
    from flextool.assistant.session import tool_specs

    if model not in cache:
        conn = conn_for(model, endpoint.route_for(preset, base_url, model=model))
        needed = probes.needed_tokens(prompt.system_layers("terminal", "small"), tool_specs("small"))
        try:
            cache[model] = prober(preset, conn, threading.Event(), needed=needed)
        except LLMError as exc:
            if exc.code == "small_context" and wanted_context is not None:
                cache[model] = exc
            else:
                raise Refused(message_for(exc, "terminal"), code=1) from None
    facts = cache[model]
    ollama = None
    if wanted_context is not None:
        ollama = {"variant": model, "num_ctx": None, "loaded_context": None, "size": None, "size_vram": None}
        if not isinstance(facts, Exception):
            ollama["loaded_context"] = facts.loaded_context
            ollama.update({k: v for k, v in (info(base_url, model) if info else {}).items() if k in ollama})
        loaded, size, vram = ollama["loaded_context"], ollama["size"], ollama["size_vram"]
        if isinstance(facts, Exception) or loaded is None or loaded < wanted_context or (
                not allow_cpu_offload and isinstance(size, int) and isinstance(vram, int) and vram < size):
            route = endpoint.route_for(preset, base_url, model=model)
            return Setting(level, model, None, None, None, route, ollama, not_applicable="context")
    route = endpoint.route_for(preset, base_url, facts=facts)
    try:
        choice = tiers.resolve_tier(preset, model, facts, None, route)
    except tiers.WindowTooSmall:
        return Setting(level, model, facts, None, None, route, ollama, not_applicable="context")
    forced = dataclasses.replace(choice, chosen=level, notice=None, chosen_note=None)
    b = budget.budget_for(forced, free_tier=free_tier)
    return Setting(level, model, facts, choice, b, route, ollama)


def cmd_run(args: argparse.Namespace, *, backend_factory: BackendFactory | None = None,
            prober: Prober | None = None, info: OllamaInfo | None = None,
            say: Callable[[str], None] = print, allow_unsolved: bool = False) -> int:
    """``run``; *allow_unsolved* (no command-line flag) lets the tests use an inputs-only grounding project."""
    try:
        return _run(args, backend_factory or _default_backend_factory, prober or _default_prober,
                    info if info is not None else ollama_info, say, allow_unsolved=allow_unsolved)
    except Refused as exc:
        print(str(exc), file=sys.stderr)
        return exc.code


def _run(args: argparse.Namespace, backend_factory: BackendFactory, prober: Prober, info: OllamaInfo,
         say: Callable[[str], None], *, allow_unsolved: bool = False) -> int:
    from flextool.assistant import budget, endpoint, net, providers
    from flextool.assistant.chat_cli import FREE_TIER_FLAG
    from flextool.assistant.llm_adapter import Connection
    from flextool.assistant.pacing import PROCESS_PACER, pace_key
    from flextool.assistant.settings import DEFAULT_KNOBS
    from flextool.assistant.usage import Ledger

    project = Path(args.project).absolute()
    marker = check_marker(project, allow_unsolved=allow_unsolved)   # first: nothing is read or sent elsewhere
    qset = scoring.load_set(Path(args.set))
    if marker.get("set_version") != qset.set_version:
        raise Refused(f"The project was built for question set {marker.get('set_version')}, the set is "
                      f"{qset.set_version}: build it again.")
    wanted = [q.strip() for q in args.questions.split(",")] if args.questions else list(qset.questions)
    unknown = [q for q in wanted if q not in qset.questions]
    if unknown:
        raise Refused(f"No such questions: {', '.join(unknown)}.")
    levels = internal_levels(args.levels)
    preset = providers.PRESETS.get(args.provider)
    if preset is None:
        raise Refused(f"Unknown provider {args.provider!r}: one of {', '.join(providers.PRESETS)}.")
    contexts = parse_ollama_context(args.ollama_context)
    if contexts and preset.id != "ollama":
        raise Refused("--ollama-context is for the Ollama provider only.")
    if args.allow_cpu_offload and not contexts:
        raise Refused("--allow-cpu-offload is for an Ollama run with --ollama-context only.")
    if args.relax_data_collection and preset.id != "openrouter":
        raise Refused("--relax-data-collection is for OpenRouter only.")
    if args.repeat < 1:
        raise Refused("--repeat must be at least 1.")
    if not (math.isfinite(args.pace) and args.pace >= 0):
        raise Refused("--pace is the least number of seconds between two requests: 0 or more.")
    if args.no_stream and preset.backend != "openai":
        raise Refused(f"--no-stream is for the OpenAI-compatible providers; {preset.label} answers streamed.")
    try:
        base_url = net.check_base_url(args.base_url or preset.base_url or "")
    except net.BaseUrlRefused as exc:
        raise Refused(str(exc)) from None
    out = Path(args.out)
    free = budget.free_tier_on(preset.id, args.model, FREE_TIER_FLAG[args.free_tier])
    identity = {"provider": preset.id, "model": args.model, "base_url": base_url, "free_tier": free,
                "ollama_context": contexts, "knobs_relaxed": bool(args.relax_data_collection),
                "project_fingerprint": marker["fingerprint"], "set_version": qset.set_version,
                "cpu_offload_allowed": bool(args.allow_cpu_offload)}
    if args.skip or args.unskip or args.skip_reason:
        mark_skipped(out, identity, args.skip or [], args.unskip or [], args.skip_reason, say)   # sends nothing
        return 0
    # The notice before run.json is written, so a refused first run can simply be run again with the flag.
    accepted: set = set()
    route = endpoint.route_for(preset, base_url, model=args.model)
    what = "the synthetic grounding project"
    accept_route(preset, base_url, route, accepted, accept=args.accept_data_notice,
                 again="--resume --accept-data-notice" if args.resume else "--accept-data-notice", what=what)
    _open_results(out, identity, args.resume)
    _plan_matrix(out, wanted, levels, args.repeat)
    # How the requests are sent: part of the folder's record (each run in run.json, each cell and stop with its
    # own), not of its identity, so a --resume may change it.
    sending = {"pace": args.pace, "stream": not args.no_stream}
    _log_run(out, sending)

    api_key, key_source = _key_or_refuse(preset, base_url, args.model,
                                         endpoint.route_for(preset, base_url, model=args.model))
    knobs = dict(DEFAULT_KNOBS)
    if args.relax_data_collection:
        knobs["openrouter.data_collection"] = "allow"
    knobs_sent = providers.request_fields(preset, knobs)

    # The resolved key is bound as defaults, once: a name rebound later in this function cannot reach a connection.
    def conn_for(model: str, route: Any, *, api_key: str = api_key, key_source: str = key_source) -> Connection:
        return Connection(base_url=base_url, model=model, api_key=api_key, key_source=key_source, knobs=knobs,
                          route=route, stream=not args.no_stream)

    daily = daily_budget(preset.id, args.model, args.max_requests_per_day)
    ledger = CalibrationLedger(Ledger())
    git = git_state()
    cells = read_cells(out)
    spent = read_spent(out)
    skipped = skipped_cells(read_json(out / RUN_FILE))
    failed = sorted(cid for cid, record in cells.items() if misclassified(record))
    if failed:
        say(f"{len(failed)} saved cell(s) are a provider failure saved as cut off (the answer broke off before "
            f"any of it came); they are asked again: {', '.join(failed)}.")

    def spend(entry: dict[str, Any]) -> None:
        spent.append(entry)
        write_json(out / SPENT_FILE, spent)

    partials = read_partials(out)
    for cid in sorted(partials):
        saved = cells.get(cid)
        if saved is not None and (finished(saved) or saved.get(NA_SCOPE_KEY) == "cell"):
            # A checkpoint left beside the record that finished its cell (a stop between the two writes): the
            # record holds its requests.
            with contextlib.suppress(OSError):
                partial_path(out, cid).unlink()
            partials.pop(cid)
    held = {cid: held_requests(p) for cid, p in partials.items()}

    def today_count(extra: Mapping[str, int] | None = None, without: str | None = None) -> int:
        day = iso(utc_now())[:10]
        days = [d for c, d in held.items() if c != without] + ([extra] if extra is not None else [])
        return requests_today(cells.values(), day, spent, days)

    def budget_used() -> bool:
        return daily is not None and today_count() >= daily

    # The cells kept after a tool call the service could not read (one answer's format problem, not the
    # service's state): the run goes on with the next cell and ends with exit code 1, naming them.
    unreadable: list[str] = []
    again = "--resume" + (" --accept-data-notice" if accepted else "")

    def ended(code: int) -> int:
        if not unreadable:
            return code
        say(f"{len(unreadable)} cell(s) kept after a tool call the service could not read: "
            f"{', '.join(unreadable)}; run again with {again} to continue them.")
        return 1

    probed: dict[str, Any] = {}
    for level in levels:
        model = variant_name(args.model, contexts[level]) if level in contexts else args.model
        setting = _setting(level, model, preset=preset, base_url=base_url, conn_for=conn_for, prober=prober,
                           info=info if level in contexts else None, wanted_context=contexts.get(level),
                           free_tier=free, cache=probed, allow_cpu_offload=args.allow_cpu_offload)
        if not setting.not_applicable:
            # The probe can show that the model is forwarded (Ollama cloud): that route's notice is asked too.
            # The probe sent only the model name, to the local server.
            accept_route(preset, base_url, setting.route, accepted, accept=args.accept_data_notice,
                         again="--resume --accept-data-notice", what=what)
        _plan_automatic(out, level, bool(not setting.not_applicable and setting.choice is not None
                                         and setting.choice.automatic == level))
        done = DAILY_DONE_REMOTE if accepted else DAILY_DONE
        again = "--resume" + (" --accept-data-notice" if accepted else "")
        for qid in wanted:
            question = qset.questions[qid]
            if question.automatic_level_only and (setting.choice is None or level != setting.choice.automatic):
                continue
            for repeat in range(1, args.repeat + 1):
                cid = cell_id(qid, level, repeat)
                if cid in skipped:
                    say(f"{cid}: {SKIPPED_STATUS} ({skipped[cid].get('reason')}); run --unskip {cid} to ask it")
                    continue
                saved = cells.get(cid)
                if saved is not None and saved.get(NA_SCOPE_KEY) == "cell":
                    say(f"{cid}: not applicable ({saved.get('not_applicable')}); run --unskip {cid} to ask it again")
                    continue
                if saved is not None and (finished(saved) or (saved.get("not_applicable")
                                                              and setting.not_applicable)):
                    continue                       # done, or still not applicable (kept with its recorded tags)
                has_partial = cid in partials
                partial = partials.pop(cid, None)
                if setting.not_applicable:
                    if has_partial:
                        CellCheckpoint(out, cid, identity=identity, key={}, git=git, say=say,
                                       previous=partial if isinstance(partial, dict) else {}).discard(spend)
                        held.pop(cid, None)
                    record = _record(question, setting, repeat, preset=preset, identity=identity,
                                     knobs_sent=knobs_sent, free_tier=free, git=git, turns=None, sending=sending)
                    write_json(cell_path(out, cid), record)
                    cells[cid] = record
                    say(f"{cid}: not applicable ({setting.not_applicable})")
                    continue
                if budget_used():
                    say(done)
                    return ended(0)
                setting_id = setting_key(setting)

                def checkpoint_for(previous: dict | None, cid: str = cid, setting_id: dict = setting_id) \
                        -> CellCheckpoint:
                    return CellCheckpoint(out, cid, identity=identity, key=setting_id, git=git, say=say,
                                          previous=previous,
                                          over_budget=lambda days, cid=cid: daily is not None
                                          and today_count(days, without=cid) >= daily)

                cp = checkpoint_for(None)
                if has_partial:
                    problem = partial_problem(partial, identity, setting_id)
                    if problem is None and partial.get("session") is None:
                        problem = "a checkpoint of another format"
                    if problem is not None:
                        say(f"{cid}: started again from the start ({problem})")
                        checkpoint_for(partial if isinstance(partial, dict) else {}).discard(spend)
                        held.pop(cid, None)
                    else:
                        cp = checkpoint_for(partial)
                        _continue_partial(cp, spend, sending, say)
                if saved is not None and misclassified(saved):
                    say(f"{cid}: asked again (a provider failure saved as cut off)")
                # A saved cell asked again (an error stop of an older folder, a provider failure saved as cut
                # off, or now applicable) stays on disk until its new record replaces it: a stop on the way
                # leaves the folder with the old record, never without the cell.
                backend = backend_factory(preset, conn_for(setting.model, setting.route))
                # --pace: the least gap between request starts, on top of the pacing's own (the pacer the session
                # uses: the backend's when it paces itself, else the process's).
                pacer = backend.pacer if getattr(type(backend), "paces", False) else PROCESS_PACER
                pacer.set_floor(pace_key(backend.origin), args.pace)
                try:
                    try:
                        cell = run_cell(project, qset, question, setting, backend=backend, preset=preset,
                                        ledger=ledger, say=say, checkpoint=cp)
                    except CheckpointRefused as refused:
                        say(f"{cid}: started again from the start ({refused})")
                        cp.discard(spend)
                        held.pop(cid, None)
                        cp = checkpoint_for(None)
                        cell = run_cell(project, qset, question, setting, backend=backend, preset=preset,
                                        ledger=ledger, say=say, checkpoint=cp)
                    turns = cell["turns"]
                except CellStopped as exc:
                    outcome = _stopped(exc, cp, cid, spend=spend, sending=sending, say=say)
                    held[cid] = cp.on_disk if cp.exists else {}
                    if not cp.exists:
                        held.pop(cid, None)
                    if outcome == "not_applicable":
                        record = _record(question, setting, repeat, preset=preset, identity=identity,
                                         knobs_sent=knobs_sent, free_tier=free, git=git, turns=cp.data["turns"],
                                         sending=sending)
                        record.update(_na_fields(cp, exc))
                        if saved is not None and int(saved.get("requests_sent") or 0):
                            spend(_replaced(saved, cid))
                        write_json(cell_path(out, cid), record)
                        cells[cid] = record
                        cp.remove()
                        held.pop(cid, None)
                        say(f"{cid}: not applicable ({QUOTA_PER_REQUEST}): the provider refused the same request "
                            f"{QUOTA_REPEATS} times for its input tokens per minute; run --unskip {cid} to ask it "
                            "again")
                        continue
                    if outcome in ("budget", "quota") or cp.budget_stop or isinstance(exc, DailyBudgetUsed):
                        say(done)
                        return ended(0)
                    if outcome == "kept":
                        say(f"{cid}: {exc.kept_text}; run again with {again} to continue it")
                        if exc.code == "tool_call_unreadable":
                            unreadable.append(cid)       # the service's state is fine: the next cell is asked
                            continue
                    else:
                        say(f"{cid}: nothing was saved for this cell. Run again with {again}.")
                    return ended(1)
                finally:
                    backend.close()
                record = _record(question, setting, repeat, preset=preset, identity=identity,
                                 knobs_sent=knobs_sent, free_tier=free, git=git, turns=turns, sending=sending)
                record.update(_resume_fields(cp, turns))
                record["setting_key"] = setting_id              # the summary warns of a level's mixed settings
                record["context_block"] = cell["context_block"]  # the summary warns of repeats with other facts
                record["facts_hash"] = cell["facts_hash"]
                if saved is not None and int(saved.get("requests_sent") or 0):
                    # The replaced record's requests stay counted for their day (written first: a crash
                    # between the two counts them twice, never not at all).
                    spend(_replaced(saved, cid))
                write_json(cell_path(out, cid), record)              # temp + os.replace: the old one goes
                cells[cid] = record
                cp.remove()                                          # record first: a crash between leaves a
                held.pop(cid, None)                                  # stale checkpoint, removed by the next run
                say(f"{cid}: saved")
                if budget_used():
                    say(done)
                    return ended(0)
    if unreadable:
        say(f"The other cells of {args.model} are in {out}"
            + (f" ({len(skipped)} skipped by the owner)." if skipped else "."))
        return ended(0)
    say(f"All cells of {args.model} are in {out}"
        + (f" ({len(skipped)} skipped by the owner)." if skipped else "."))
    return 0


def _replaced(saved: Mapping[str, Any], cid: str) -> dict[str, Any]:
    """The spent.json entry of a record replaced by a new one: its requests, per day when it has them."""
    entry: dict[str, Any] = {"ran_at": saved.get("ran_at"), "requests": int(saved["requests_sent"]), "cell": cid,
                             "code": "replaced"}
    days = saved.get("requests_by_day")
    if isinstance(days, dict) and days:
        entry["by_day"] = dict(days)
    return entry


def _continue_partial(cp: CellCheckpoint, spend: Callable[[dict[str, Any]], None], sending: Mapping[str, Any],
                      say: Callable[[str], None]) -> None:
    """Continue a checkpoint: a process that died with it (no stop written: Ctrl-C, a crash) may have sent its
    pending request, which is counted once on that day (conservative) and its stop written as ``crashed``; then
    the resume point is recorded."""
    data = cp.data
    pending = data["session"]["pending"]
    state = data["session"]["state"]
    if not data["stopped"]:
        spend({"ran_at": data["updated"], "requests": 1, "cell": cp.cid, "code": "crashed",
               "request_sha256": pending.get("request_sha256"), "est_input": pending.get("est_input")})
        data["stops"] = [*data["stops"], {
            "code": "crashed", "turn": data["current"]["turn"], "round": state.get("rounds"), "request": cp.held + 1,
            "request_sha256": pending.get("request_sha256"), "est_input": pending.get("est_input"), "provider": None,
            "lost_usage": [], "stopped_at": data["updated"], "pace": None, "stream": None}]
        data["stopped"] = True
    last = data["stops"][-1]
    cp.resumed({"turn": last["turn"], "round": last["round"], "request": last["request"], "code": last["code"],
                "provider": last.get("provider"), "lost_usage": last.get("lost_usage") or [],
                "stopped_at": last["stopped_at"], "resumed_at": iso(utc_now()), **dict(sending), "git": dict(cp.data["git"]),
                "stopped_git": cp.previous_git, "request_sha256": pending.get("request_sha256"),
                "body_sha256": pending.get("body_sha256")})
    say(f"{cp.cid}: continued from turn {last['turn']}, request {last['request']} ({last['code']})")


def _stopped(exc: CellStopped, cp: CellCheckpoint, cid: str, *, spend: Callable[[dict[str, Any]], None],
             sending: Mapping[str, Any], say: Callable[[str], None]) -> str:
    """A cell that stopped: for a temporary stop (:data:`TEMPORARY_STOPS`, the day's budget) with a checkpoint, the
    stop written into it first; then its spent.json entry: the requests the checkpoint file does not hold (those
    after the last checkpoint; all but the file's own when the checkpoint is thrown away, whose own are written as
    ``discarded``).  Returns ``"kept"``, ``"budget"`` / ``"quota"`` (kept, the run ends with exit 0),
    ``"not_applicable"`` (the same request refused :data:`QUOTA_REPEATS` times for its input tokens per minute: the
    caller writes the record) or ``"discarded"`` (nothing kept)."""
    code = "budget" if cp.budget_stop else exc.code
    snapshot = cp.data.get("session") or {}
    pending = snapshot.get("pending") or {}
    kept = False
    if code in TEMPORARY_STOPS or code == "budget":
        current = cp.data.get("current") or {}
        stop = {"code": code, "turn": current.get("turn"), "round": (snapshot.get("state") or {}).get("rounds"),
                "request": cp.held + 1, "request_sha256": pending.get("request_sha256"),
                "est_input": pending.get("est_input"), "provider": exc.provider, "lost_usage": list(exc.lost_usage),
                "stopped_at": iso(utc_now()), **dict(sending)}
        kept = cp.stop(stop, None if code == "budget" else exc.current)
    after = max(0, exc.requests_sent - (cp.held if kept else sum(cp.on_disk.values())))
    entry = {"ran_at": iso(utc_now()), "requests": after, "cell": cid, "code": code, "provider": exc.provider,
             "attempts": exc.attempts, **dict(sending)}
    if pending:
        entry.update(request_sha256=pending.get("request_sha256"), est_input=pending.get("est_input"))
    if code != "budget" or after:
        spend(entry)
    if code != "budget":
        say(str(exc))
        for line in exc.said:
            say(line)
    if not kept:
        if cp.exists:
            cp.discard(spend)
        return "discarded"
    stops = cp.data["stops"]
    last = stops[-QUOTA_REPEATS:]
    if len(last) == QUOTA_REPEATS and all(s["code"] == "tpm_input" for s in last) \
            and len({s["request_sha256"] for s in last}) == 1:
        return "not_applicable"
    same = stops[-SAME_REQUEST_REPEATS:]
    if len(same) == SAME_REQUEST_REPEATS and len({s["request_sha256"] for s in same}) == 1:
        say(f"{cid}: the same request failed {SAME_REQUEST_REPEATS} times; --skip it or wait")
    exc.kept_text = f"kept up to turn {stop['turn']}, request {stop['request']}"
    return "budget" if code == "budget" else "quota" if isinstance(exc, DailyBudgetUsed) else "kept"


def _na_fields(cp: CellCheckpoint, exc: CellStopped) -> dict[str, Any]:
    """The fields of a record not applicable for the provider's quota per request: the quota the provider named,
    the stops, and every request the cell's checkpoint held (the record holds them now)."""
    days = held_requests(cp.data)
    return {"not_applicable": QUOTA_PER_REQUEST, NA_SCOPE_KEY: "cell",
            "quota": list((exc.provider or {}).get("quota") or []), "provider": exc.provider,
            "stops": list(cp.data["stops"]), "requests_by_day": days, "requests_sent": sum(days.values()),
            "resume": {"count": len(cp.data["resumes"]), "points": list(cp.data["resumes"])}}


def _resume_fields(cp: CellCheckpoint, turns: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """A finished record's ``resume`` (how often and where the cell was continued) and ``requests_by_day`` (its
    checkpoint's, and the requests after the last checkpoint on this day)."""
    days = dict(held_requests(cp.data))
    total = sum(len(t["usage"]) for t in turns)
    new = total - sum(days.values())
    if new > 0:
        today = iso(utc_now())[:10]
        days[today] = days.get(today, 0) + new
    return {"resume": {"count": len(cp.data["resumes"]), "points": list(cp.data["resumes"])},
            "requests_by_day": days}
