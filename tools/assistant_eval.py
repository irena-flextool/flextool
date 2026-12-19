"""The assistant's level calibration on the grounding questions (P3 §6–§7).  A developer tool: not packaged, never
run in CI, never collected by pytest.

    python tools/assistant_eval.py build --out DIR
    python tools/assistant_eval.py run --project DIR --provider ID --model M --out RESULTS [...]
    python tools/assistant_eval.py run ... --out RESULTS --skip CELL --skip-reason TEXT  (or --unskip CELL)
    python tools/assistant_eval.py grade-ai RESULTS ... --dir GRADING [--accept-data-notice] [--changed]
    python tools/assistant_eval.py grade-ai RESULTS ... --dir GRADING --export-requests OUT  (then --import-replies OUT)
    python tools/assistant_eval.py review --dir GRADING [--sitting N] [--regrade #N] [--all]
    python tools/assistant_eval.py summary --dir GRADING [--record]
    python tools/assistant_eval.py calibrate [results.jsonl]

``build`` makes the synthetic grounding project (``tests/assistant/grounding_projects.py``: ``tests.json`` and its
overrides, solved with ``flextool-run``) and its marker.  ``run`` asks every question of
``tools/assistant_eval_data/grounding_set.yaml`` at every level setting through the real chat stack (the provider's
backend, the probe, the budget of the level and the model's context, the session) and writes one record per cell
(model, level setting, question, repeat) into RESULTS.  It works only on a project its own ``build`` made: the
marker and the source database's hash must match, so case data of a real project never reaches a calibration
model.  Keys come from the keyring or the owner's environment, never from the command line.  ``grade-ai`` runs
the automatic checks against the oracle's ``answer_key.yaml`` and has Claude Opus 5.5 grade every cell, blind (one
request per cell; a cell without a final answer is failed in code); ``review`` shows the owner the queued cells
(low confidence, a number without a tool source, an injection hint, the cells Opus wrote, a random sample) and
takes the owner's verdicts before Opus's are shown; ``summary`` prints the outcomes and the owner–Opus agreement and
with ``--record`` appends the final grades to ``tools/assistant_eval_data/results.jsonl`` (no answer or tool
text).  All grading state lives in the grading folder; results folders are only read.  ``calibrate`` turns
``results.jsonl`` into the evidence tables for the owner (``tools/assistant_eval_analysis.py``).  How to run and
read it: ``docs/dev/assistant_evaluation.md``.

Exit codes: 0 done (also: the daily request budget is used, run again with --resume) · 1 failed (also: an error
that is not the model's behaviour stopped a cell: after a temporary one its checkpoint is kept and --resume
continues it from the request that failed; after any other nothing of it is saved; and a run that went on past
cells kept after a tool call the service could not read, also when it then ended for the day's budget) · 2 usage
or a refused project / results folder · 3 the data notice was not accepted.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

from assistant_eval_cells import (
    CALIBRATION_SUFFIX,
    DAILY_DONE_REMOTE,
    DEFAULT_OUT,
    DEFAULT_SITTING,
    FREE_DAILY_REQUESTS,
    GRADED_STOPS,
    GRADING_FILE,
    HAS_RESULTS,
    IDENTITY_DEFAULTS,
    IDENTITY_KEYS,
    MATRIX_KEY,
    NOT_GROUNDING,
    OTHER_RESULTS,
    RUNS_KEY,
    RUN_FILE,
    Refused,
    SPENT_FILE,
    cell_id,
    cell_path,
    check_marker,
    cmd_build,
    daily_budget,
    iso,
    parse_cell_id,
    read_cells,
    read_json,
    requests_today,
    utc_now,
    write_json,
)
from assistant_eval_run import (
    NA_SCOPE_KEY,
    PARTIAL_DIR,
    QUOTA_PER_REQUEST,
    TEMPORARY_STOPS,
    TURN_KEYS,
    cmd_run,
    context_fields,
    held_requests,
    mark_skipped,
    partial_path,
    read_partials,
)
from assistant_eval_grading import (
    AGREEMENT_FILE,
    API_ROUTE,
    FILE_GRADER,
    FILE_ROUTE,
    Grading,
    GradingCell,
    LOCK_FILE,
    OLD_GRADING,
    OTHER_FOLDERS,
    START_ONLY_ALONE,
    SUMMARY_DIR,
    SkippedCell,
    _Lock,
    _refuse_incomplete,
    _refuse_stale,
    _stamps,
    _tool_text,
    _turn_views,
    cmd_grade_ai,
    load_grading,
)
from assistant_eval_review import HELPFUL_PER_LEVEL, _owner_done, cmd_review, helpful_report, review_state
import assistant_eval_scoring as scoring

__all__ = [
    "AGREEMENT_FILE",
    "CALIBRATION_SUFFIX",
    "DAILY_DONE_REMOTE",
    "GRADED_STOPS",
    "GRADING_FILE",
    "Grading",
    "GradingCell",
    "HAS_RESULTS",
    "IDENTITY_DEFAULTS",
    "IDENTITY_KEYS",
    "LOCK_FILE",
    "MATRIX_KEY",
    "NA_SCOPE_KEY",
    "NOT_GROUNDING",
    "OLD_GRADING",
    "OTHER_FOLDERS",
    "OTHER_RESULTS",
    "PARTIAL_DIR",
    "QUOTA_PER_REQUEST",
    "RUNS_KEY",
    "RUN_FILE",
    "Refused",
    "SPENT_FILE",
    "START_ONLY_ALONE",
    "SUMMARY_DIR",
    "TEMPORARY_STOPS",
    "TURN_KEYS",
    "_refuse_incomplete",
    "_stamps",
    "_tool_text",
    "_turn_views",
    "build_parser",
    "cell_id",
    "cell_path",
    "check_marker",
    "cmd_calibrate",
    "cmd_grade_ai",
    "cmd_review",
    "cmd_run",
    "cmd_summary",
    "context_fields",
    "daily_budget",
    "held_requests",
    "iso",
    "load_grading",
    "mark_skipped",
    "partial_path",
    "read_cells",
    "read_partials",
    "requests_today",
    "review_state",
    "summary_line",
    "utc_now",
    "write_json",
]


# --- summary: the final grades, the agreement and results.jsonl -------------------------------------------------
def final_grade(cell: GradingCell, review: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """The cell's grade: the owner's (the latest re-grade wins) when reviewed, else Opus's when the cell is not
    queued or Opus's grades are final (``opus_final``, the helpfulness review); ``None`` while it waits (not graded,
    or queued and not reviewed)."""
    import assistant_eval_analysis as analysis

    state = cell.state or {}
    if cell.empty and state:
        return {"grader": "none", "outcome": "failed", "verdicts": {}, "understandability": None}
    if _owner_done(state):
        owner = (state.get("regrades") or [{}])[-1].get("owner") or state["owner"]
        return {"grader": "owner", "outcome": scoring.outcome(cell.items, owner["items"]),
                "verdicts": owner["items"], "understandability": owner["understandability"]}
    if review is None or (cell.token in review["queue"] and not review.get("opus_final")) or cell.ai is None:
        return None
    ai = cell.ai
    verdicts = {k: v["verdict"] for k, v in ai["items"].items()}
    return {"grader": ai.get("grader") or analysis.GRADER_MODEL, "outcome": scoring.outcome(cell.items, verdicts),
            "verdicts": verdicts, "understandability": ai["understandability"]}


def summary_line(record: Mapping[str, Any], run: Mapping[str, Any], *, key_version: int | None,
                 cell: GradingCell | None = None, grade: Mapping[str, Any] | None = None,
                 review: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """One line of ``results.jsonl`` (``line_format`` 2): no answer or tool text (P3 §7.7).  The grade fields of
    the final grade (*grade*: the owner's when reviewed, else Opus's) and Opus's own outcome next to them; the
    run's counts the §7.6 analysis reads.  A cell not run for its context (no *cell*) is a line with outcome
    ``not_applicable``."""
    turns = record.get("turns") or []
    usage = [u for t in turns for u in t.get("usage") or []]
    reported = [u for u in usage if u.get("reported")]
    tokens_in = sum(int(u.get(k) or 0) for u in reported for k in ("input_uncached", "cache_read", "cache_write"))
    model = record["model"]
    refused = sorted({str(c.get("name")) for t in turns for c in t.get("tool_calls") or []
                      if not c.get("ok") and "not available at this assistant level" in str(c.get("result") or "")})
    graded: dict[str, Any] = {"grader": "none", "reviewed": False, "review_reasons": [], "outcome": "not_applicable",
                              "missing": [], "wrong": [], "critical_missing": [], "form_missing": [],
                              "invented_numbers": 0, "no_answer": False, "cut_off": False, "understandability": None,
                              "helpfulness": None,
                              "ai_outcome": None, "ai_understandability": None, "ai_confidence": None,
                              "ai_route": None, "items_overridden": [], "diagnostics": {}}
    if cell is not None and grade is not None:
        ai = cell.ai
        ai_verdicts = {k: v["verdict"] for k, v in ai["items"].items()} if ai else {}
        graded.update(grader=grade["grader"], reviewed=grade["grader"] == "owner",
                      review_reasons=list((review or {}).get("queue", {}).get(cell.token, [])),
                      outcome=grade["outcome"], **scoring.verdict_counts(cell.items, grade["verdicts"]),
                      no_answer=cell.empty, cut_off=scoring.cut_off(_turn_views(record)),
                      understandability=grade["understandability"],
                      helpfulness=((cell.state or {}).get("helpfulness") or {}).get("rating"),
                      ai_outcome=scoring.outcome(cell.items, ai_verdicts) if ai else None,
                      ai_understandability=ai["understandability"] if ai else None,
                      ai_confidence=ai["confidence"] if ai else None, ai_route=cell.route if ai else None,
                      items_overridden=sorted(k for k, v in grade["verdicts"].items()
                                              if ai and grade["grader"] == "owner" and ai_verdicts.get(k) != v),
                      diagnostics=dict(cell.diagnostics))
    return {
        "line_format": 2, "rubric_version": scoring.RUBRIC_VERSION, "date": str(record.get("ran_at") or "")[:10],
        "grader": graded.pop("grader"), "authoritative": True,
        "reviewed": graded.pop("reviewed"), "review_reasons": graded.pop("review_reasons"),
        "flextool_version": record.get("flextool_version"),
        "commit": (record.get("git") or {}).get("commit"), "set_version": record.get("set_version"),
        "key_version": key_version, "provider": model["preset"], "model": run.get("model"),
        "automatic_level": model.get("automatic_level"), "level_setting": record["cell"]["level_setting"],
        "window": model.get("window"), "free_tier": model.get("free_tier"),
        "knobs_relaxed": bool(model.get("knobs_relaxed")), "question": record["cell"]["question"],
        "class": record["cell"]["class"], **graded,
        "calls": sum(int(t.get("calls") or 0) for t in turns), "rounds": sum(int(t.get("rounds") or 0) for t in turns),
        "tokens_in": tokens_in, "tokens_out": sum(int(u.get("output") or 0) for u in reported),
        "tokens_not_reported": len(usage) - len(reported),
        "prompt_ratio": (record.get("budget") or {}).get("prompt_ratio"),
        "repeat": record["cell"].get("repeat", 1), "level_source": model.get("level_source"),
        "cap_hits": sum(1 for t in turns if t.get("limit_hit")),
        "length_stops": sum(1 for t in turns if (t.get("error") or {}).get("code") == "length"),
        "fit_compactions": sum(int(t.get("fit_compactions") or 0) for t in turns),
        "truncations": sum(int(t.get("truncated") or 0) for t in turns),
        "refused_tools": refused, "cpu_offload": model.get("cpu_offload"),
        # How often the cell was continued from a checkpoint (run --resume), where and after which stop.
        "resumes": int((record.get("resume") or {}).get("count") or 0),
        "resume_points": [[p.get("turn"), p.get("round")] for p in (record.get("resume") or {}).get("points") or []],
        "resume_codes": [p.get("code") for p in (record.get("resume") or {}).get("points") or []],
    }


def skipped_line(cell: SkippedCell, *, key_version: int | None) -> dict[str, Any]:
    """The ``results.jsonl`` line of a cell the owner skipped: outcome ``skipped`` with the reason and attempts,
    left out of every rate (``calibrate`` lists it apart)."""
    question, level, repeat = parse_cell_id(cell.cid)
    record = {"cell": {"model": cell.run.get("model"), "level_setting": level, "question": question,
                       "class": cell.question.cls, "repeat": repeat},
              "model": {"preset": cell.run.get("provider"), "free_tier": cell.run.get("free_tier")},
              "set_version": cell.run.get("set_version"), "ran_at": cell.entry.get("skipped_at"), "turns": []}
    line = summary_line(record, cell.run, key_version=key_version)
    line.update(outcome="skipped", skip_reason=cell.entry.get("reason"), skip_attempts=cell.entry.get("attempts"))
    return line


def append_lines(path: Path, lines: Iterable[dict]) -> int:
    lines = list(lines)
    if not lines:
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        for line in lines:
            f.write(json.dumps(line, ensure_ascii=False, sort_keys=False) + "\n")
    return len(lines)


def reviewed_cells(grading: Grading, review: Mapping[str, Any]) -> list[Any]:
    """The reviewed cells Opus's reply was read for, as agreement pairs: the owner's first verdicts (given before
    Opus's were shown) against Opus's."""
    import assistant_eval_analysis as analysis

    out = []
    for c in grading.cells:
        first = (c.state or {}).get("owner_first") or {}
        if not _owner_done(c.state) or c.ai is None or c.empty:
            continue
        ai = {k: v["verdict"] for k, v in c.ai["items"].items()}
        reasons = review["queue"].get(c.token, [])
        # Items the owner left to Opus (the review files' numbers) count in the owner's outcome with Opus's
        # verdict, and in no item pair.
        out.append(analysis.ReviewedCell(
            token=c.token, question=c.question.id,
            items=tuple((first["items"][i.id], ai[i.id]) for i in c.judged if i.id in first["items"]),
            outcome=(scoring.outcome(c.items, {**ai, **first["items"]}), scoring.outcome(c.items, ai)),
            understandability=(first["understandability"], c.ai["understandability"]),
            sample=c.token in review["sample"],
            own_matched=[r for r in reasons if r not in ("sample", "all")] == ["own_model"],
            route=c.route or API_ROUTE))
    return out


def cmd_summary(args: argparse.Namespace, *, say: Callable[[str], None] = print) -> int:
    try:
        if args.record and args.dir and not args.results:
            with _Lock(Path(args.dir), "summary --record"):       # it writes the cells' states
                return _summary(args, say)
        return _summary(args, say)
    except Refused as exc:
        print(str(exc), file=sys.stderr)
        return exc.code


def _summary(args: argparse.Namespace, say: Callable[[str], None]) -> int:
    import assistant_eval_analysis as analysis

    if args.results or not args.dir:
        raise Refused(SUMMARY_DIR)
    args.results = []
    grading = load_grading(args, create=False)
    _refuse_stale(grading)
    graded = sum(c.graded for c in grading.cells)
    review = review_state(grading) if graded == len(grading.cells) else None
    grades = {c.token: final_grade(c, review) for c in grading.cells}
    for line in analysis.mixed_settings(c.record for c in grading.cells):
        say(line)
    for folder in grading.state["results"]:
        cells = [c for c in grading.cells if c.key[0] == folder]
        run = read_json(Path(folder) / RUN_FILE)
        say(f"{run.get('provider')} {run.get('model')} ({folder})")
        table: dict[tuple[str, str], dict[str, int]] = {}
        for c in cells:
            row = table.setdefault((c.record["cell"]["level_setting"], c.question.cls), {
                "n": 0, **{o: 0 for o in scoring.OUTCOMES}, "no answer": 0, "waiting": 0, "invented": 0,
                **{f"u{u}": 0 for u in scoring.UNDERSTANDABILITY}})
            row["n"] += 1
            grade = grades[c.token]
            if grade is None:
                row["waiting"] += 1
                continue
            row[grade["outcome"]] += 1
            row["no answer"] += c.empty
            row["invented"] += scoring.verdict_counts(c.items, grade["verdicts"])["invented_numbers"]
            if grade["understandability"] is not None:
                row[f"u{grade['understandability']}"] += 1
        for level in scoring.LEVELS:
            for cls in scoring.CLASSES:
                row = table.get((level, cls))
                if row:
                    say(f"  {level:<7} {cls:<9} n {row['n']:>3}  answered {row['answered']:>3}  incomplete "
                        f"{row['incomplete']:>3}  escalated {row['escalated']:>3}  failed {row['failed']:>3} "
                        f"(no answer {row['no answer']})  waiting {row['waiting']:>3}  invented {row['invented']:>3}"
                        f"  understandability 1/2/3 {row['u1']}/{row['u2']}/{row['u3']}")
        attempts = analysis.failed_attempts_line(analysis.failed_attempt_codes(c.record for c in cells))
        if attempts:
            say(attempts)
        na = sum(1 for f, _r, _rec, _c in grading.not_applicable if str(f) == folder)
        if na:
            say(f"  not applicable (context): {na}")
        skips = [s for s in grading.skipped if str(s.folder) == folder]
        if skips:
            say(f"  skipped: {len(skips)} (by the owner, in no rate: "
                + "; ".join(f"{s.cid}: {s.entry.get('reason')}" for s in skips) + ")")
    if review is None:
        say(f"Opus has graded {graded} of {len(grading.cells)} cells; run grade-ai first.")
    else:
        pairs = reviewed_cells(grading, review)
        unreviewed = sum(1 for c in grading.cells if not c.empty and not _owner_done(c.state))
        text = analysis.agreement_report(pairs, unreviewed=unreviewed,
                                         whole_rest=len(review["sample"]) == len(review["pool"]),
                                         unparsed=sum(1 for c in grading.cells if c.unparsed),
                                         seed=int(grading.state["seed"]))
        (grading.folder / AGREEMENT_FILE).write_text(text + "\n", encoding="utf-8")
        say(text)
    if review is not None and review.get("helpfulness"):
        for line in helpful_report(grading, review["helpfulness"]["sample"]):
            say(line)
    routes: dict[str, int] = {}
    for c in grading.cells:
        if c.route is not None:
            routes[c.route] = routes.get(c.route, 0) + 1
    if routes:
        say("AI grades by route: " + ", ".join(f"{r} {routes[r]}" for r in sorted(routes))
            + f" ({API_ROUTE}: {analysis.GRADER_MODEL} through the API; {FILE_ROUTE}: {FILE_GRADER}).")
    if not args.record:
        return 0
    if review is None:
        raise Refused(f"Opus has graded {graded} of {len(grading.cells)} cells; run grade-ai first.")
    waiting = sum(1 for g in grades.values() if g is None)
    if waiting:
        raise Refused(f"{waiting} cells still wait for review.")
    lines = []
    for c in grading.cells:
        tag = f"{len(c.state.get('history') or [])}:{len(c.state.get('regrades') or [])}:{grades[c.token]['grader']}"
        if (c.state.get("helpfulness") or {}).get("rating"):
            tag += f":h{c.state['helpfulness']['rating']}"    # a rating given or changed later is a new line
        if tag in (c.state.get("recorded") or []):
            continue
        lines.append((c, tag, summary_line(c.record, c.run, key_version=grading.key.key_version, cell=c,
                                           grade=grades[c.token], review=review)))
    done_na = {tuple(x) for x in grading.state.get("recorded_not_applicable") or []}
    na_lines = [((str(f), cid), summary_line(r, run, key_version=grading.key.key_version))
                for f, run, r, cid in grading.not_applicable if (str(f), cid) not in done_na]
    done_skip = {tuple(x) for x in grading.state.get("recorded_skipped") or []}
    skip_lines = [((str(s.folder), s.cid), skipped_line(s, key_version=grading.key.key_version))
                  for s in grading.skipped if (str(s.folder), s.cid) not in done_skip]
    total = append_lines(Path(args.results_file), [line for _c, _t, line in lines] + [x for _k, x in na_lines]
                         + [x for _k, x in skip_lines])
    for c, tag, _line in lines:
        c.state.setdefault("recorded", []).append(tag)
        write_json(c.path, c.state)
    if na_lines:
        grading.state["recorded_not_applicable"] = sorted([*map(list, done_na), *(list(k) for k, _x in na_lines)])
    if skip_lines:
        grading.state["recorded_skipped"] = sorted([*map(list, done_skip), *(list(k) for k, _x in skip_lines)])
    if na_lines or skip_lines:
        write_json(grading.folder / GRADING_FILE, grading.state)
    say(f"{total} line(s) appended to {args.results_file}.")
    return 0


# --- calibrate (tools/assistant_eval_analysis.py) ---------------------------------------------------------------
def cmd_calibrate(args: argparse.Namespace, *, say: Callable[[str], None] = print) -> int:
    import assistant_eval_analysis as analysis

    return analysis.cmd_calibrate(args, say=say)


# --- the command line -----------------------------------------------------------------------------------------
def _abs_path(text: str) -> Path:
    """A command-line path made absolute at once: the runs of ``build`` work in other folders, so a relative path
    would point elsewhere there."""
    return Path(text).expanduser().resolve()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="assistant_eval.py", description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("build", help="build the synthetic grounding project and its marker (solves)")
    p.add_argument("--out", required=True, type=_abs_path, help="the folder to build the project in")

    p = sub.add_parser("run", help="ask the grounding questions at every level setting")
    p.add_argument("--project", required=True, type=_abs_path, help="a project made by build")
    p.add_argument("--provider", required=True, help="the provider preset id (ollama, openrouter, gemini, ...)")
    p.add_argument("--model", required=True)
    p.add_argument("--base-url", help="the address, for a custom endpoint or a model server elsewhere")
    p.add_argument("--levels", default="basic,standard,advanced")
    p.add_argument("--ollama-context", help="the context of each setting, e.g. basic=16384,standard=32768,"
                   "advanced=65536 (the model's variants gpt-oss-20b-16k ... made once with ollama create)")
    p.add_argument("--allow-cpu-offload", action="store_true",
                   help="run a variant that loaded with the asked context but is partly on the CPU (the share "
                        "on the CPU is recorded per cell); without it such a setting is not applicable")
    p.add_argument("--free-tier", choices=("on", "off", "auto"), default="auto")
    p.add_argument("--relax-data-collection", action="store_true",
                   help="OpenRouter: allow providers that collect the (synthetic) data; recorded per cell")
    p.add_argument("--max-requests-per-day", type=int, default=None,
                   help=f"stop after this many requests in a UTC day (default {FREE_DAILY_REQUESTS} for an "
                        "OpenRouter :free model, none otherwise)")
    p.add_argument("--questions", help="comma-separated question ids (default: all)")
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--pace", type=float, default=0.0, metavar="SECONDS",
                   help="at least this many seconds between two request starts in this run, on top of FlexTool's "
                        "own pacing (e.g. 20 for Gemma via Google); recorded, may change between resumes")
    p.add_argument("--no-stream", action="store_true",
                   help="ask for whole answers instead of streamed ones (OpenAI-compatible providers); recorded, "
                        "may change between resumes")
    p.add_argument("--accept-data-notice", action="store_true",
                   help="accept the provider's data notice for this run only (only for a grounding project)")
    p.add_argument("--resume", action="store_true", help="continue a results folder")
    p.add_argument("--skip", action="append", metavar="CELL",
                   help="record the cell (e.g. S01__small__r1) as not applicable, skipped by the owner, with "
                        "--skip-reason; nothing is asked (repeat for more cells)")
    p.add_argument("--skip-reason", metavar="TEXT", help="why the --skip cells are left out (kept with them)")
    p.add_argument("--unskip", action="append", metavar="CELL",
                   help="take a skipped cell back: the next --resume asks it (nothing is asked now)")
    p.add_argument("--out", required=True, type=_abs_path, help=f"the results folder (e.g. {DEFAULT_OUT}/<model>)")
    p.add_argument("--set", default=str(scoring.SET_PATH), help=argparse.SUPPRESS)

    p = sub.add_parser("grade-ai", help="Opus grades every cell, blind (one request per cell; continues)")
    p.add_argument("results", nargs="+", type=_abs_path, help="the results folders of every model, graded together")
    p.add_argument("--dir", required=True, type=_abs_path, help="the grading folder (all grading state lives here)")
    p.add_argument("--single-model", action="store_true", help="grade one results folder alone (not blind)")
    p.add_argument("--changed", action="store_true",
                   help="grade again the cells whose answer, key or rubric changed (their review starts over)")
    p.add_argument("--accept-data-notice", action="store_true",
                   help="accept Anthropic's data notice for this run only")
    p.add_argument("--start-only", action="store_true",
                   help="only start the grading: every check and its grading.json (the blind order), nothing sent "
                        "(no key or data notice needed); then --export-requests")
    p.add_argument("--export-requests", type=_abs_path, metavar="OUT",
                   help="the file route: write the requests grade-ai would send now to OUT (nothing is sent, "
                        "nothing written to --dir) for Claude Code subagents to grade")
    p.add_argument("--import-replies", type=_abs_path, metavar="OUT",
                   help="the file route: record the replies the subagents wrote to OUT (OUT/<n>.reply.json)")
    p.add_argument("--key", default=str(scoring.KEY_PATH), help=argparse.SUPPRESS)
    p.add_argument("--set", default=str(scoring.SET_PATH), help=argparse.SUPPRESS)

    p = sub.add_parser("review", help="the owner reviews the queued cells: own verdict first, then Opus's")
    p.add_argument("--dir", required=True, type=_abs_path, help="the grading folder")
    p.add_argument("--sitting", type=int, default=DEFAULT_SITTING, help="cells to review in one sitting")
    p.add_argument("--regrade", metavar="#N", help="review cell #N again (the latest review wins)")
    p.add_argument("--all", action="store_true", help="queue every cell (full manual grading)")
    md = p.add_mutually_exclusive_group()
    md.add_argument("--export-md", metavar="FILE", type=_abs_path,
                    help="write the queued cells to a markdown file to fill in an editor (every cell, no sitting)")
    md.add_argument("--import-md", metavar="FILE", type=_abs_path,
                    help="record the verdicts written in a review file; disagreements go to FILE.final.md")
    p.add_argument("--helpfulness", action="store_true",
                   help="rate how helpful the answers of a small sample per level are (with --export-md or "
                        "--import-md); Opus's factual grades become final")
    p.add_argument("--per-level", type=int, metavar="N",
                   help=f"cells per level setting in the helpfulness sample (default {HELPFUL_PER_LEVEL}; drawn once)")
    p.add_argument("--key", default=str(scoring.KEY_PATH), help=argparse.SUPPRESS)
    p.add_argument("--set", default=str(scoring.SET_PATH), help=argparse.SUPPRESS)

    p = sub.add_parser("summary", help="outcomes and agreement of a grading; --record appends results.jsonl")
    p.add_argument("results", nargs="*", help=argparse.SUPPRESS)
    p.add_argument("--dir", type=_abs_path, help="the grading folder")
    p.add_argument("--record", action="store_true")
    p.add_argument("--results-file", default=str(scoring.RESULTS_PATH), help=argparse.SUPPRESS)
    p.add_argument("--key", default=str(scoring.KEY_PATH), help=argparse.SUPPRESS)
    p.add_argument("--set", default=str(scoring.SET_PATH), help=argparse.SUPPRESS)

    p = sub.add_parser("calibrate", help="the evidence tables of results.jsonl for the owner")
    p.add_argument("results_file", nargs="?", default=str(scoring.RESULTS_PATH))
    return parser


COMMANDS: dict[str, Callable[[argparse.Namespace], int]] = {
    "build": cmd_build, "run": cmd_run, "grade-ai": cmd_grade_ai, "review": cmd_review, "summary": cmd_summary,
    "calibrate": cmd_calibrate,
}


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return COMMANDS[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
