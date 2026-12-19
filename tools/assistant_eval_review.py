"""``assistant_eval review`` (``tools/assistant_eval.py``): the owner judges first and then sees Opus's
verdicts, in the terminal or through markdown files; the helpfulness review.
"""
from __future__ import annotations

import argparse
import math
import random
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from assistant_eval_cells import Refused, read_json, write_json
from assistant_eval_grading import (
    Grading,
    GradingCell,
    LETTERS,
    REASON_WITHHELD,
    REVIEW_FILE,
    _Lock,
    _refuse_stale,
    _scan,
    load_grading,
    own_model,
)
import assistant_eval_scoring as scoring
from flextool.assistant._files import iso, utc_now


# --- review: the owner judges first, then sees Opus's verdicts --------------------------------------------------
def targeted_reasons(cell: GradingCell) -> list[str]:
    """Why a graded cell goes to the owner whatever the random sample: Opus's reply unread or flagged, a low
    confidence, an injection hint, a number without a tool source (whatever Opus said), a cell Opus wrote."""
    if cell.empty:
        return []
    reasons = []
    ai = cell.ai
    if cell.unparsed:
        reasons.append("unparsed")
    elif ai is not None and (ai["confidence"] == "low" or any(v["confidence"] == "low"
                                                              for v in ai["items"].values())):
        reasons.append("low_confidence")
    if (ai is not None and ai.get("injection")) or scoring.injection_hint(cell.record):
        reasons.append("injection")
    if any(i.check == "tool_sourced" for i in cell.judged):
        reasons.append("unsourced_number")
    if own_model(cell.run):
        reasons.append("own_model")
    return reasons


def review_state(grading: Grading) -> dict[str, Any]:
    """``review.json``: drawn once every cell is graded, never redrawn.  The pool is the graded cells no other
    reason queues, in token order; the sample is ``random.Random(seed).sample(pool, k)`` with k the larger of 15 %
    and 35 cells (all of the pool when smaller).  The queue (token → reasons) follows the cells' reasons; a cell
    ``grade-ai --changed`` graded again that is outside the pool and has no other reason is queued as
    ``changed``."""
    import assistant_eval_analysis as analysis

    path = grading.folder / REVIEW_FILE
    graded = sum(c.graded for c in grading.cells)
    if graded < len(grading.cells):
        raise Refused(f"Opus has graded {graded} of {len(grading.cells)} cells; run grade-ai first.")
    if path.is_file():
        review = read_json(path)
    else:
        pool = [c.token for c in grading.cells if not c.empty and not targeted_reasons(c)]
        k = min(len(pool), max(math.ceil(analysis.REVIEW_SHARE * len(pool)), analysis.REVIEW_FLOOR))
        sample = sorted(random.Random(grading.state["seed"]).sample(pool, k), key=lambda t: int(t.lstrip("#")))
        review = {"seed": grading.state["seed"], "share": analysis.REVIEW_SHARE, "floor": analysis.REVIEW_FLOOR,
                  "pool": pool, "sample": sample, "all": False, "queue": {}}
    queue = {}
    for c in grading.cells:
        reasons = targeted_reasons(c)
        if c.token in review["sample"]:
            reasons.append("sample")
        if review["all"] and not c.empty:
            reasons.append("all")
        if not reasons and not c.empty and c.token not in review["pool"] and (c.state or {}).get("history"):
            # Graded again by --changed and no longer targeted: outside the pool the sample estimates, so the
            # owner reviews it.
            reasons.append("changed")
        if reasons:
            queue[c.token] = reasons
    if queue != review["queue"] or not path.is_file():
        review["queue"] = queue
        write_json(path, review)
    return review


def _owner_done(state: Mapping[str, Any] | None) -> bool:
    return bool(state and state.get("owner"))


def _blinded_reason(grading: Grading, cell: GradingCell, text: str) -> str:
    """One of Opus's reasons as the owner sees it: blind, or withheld when the blinding cannot clean it."""
    shown = scoring.blind(text, grading.names)
    return REASON_WITHHELD if _scan(grading, cell, shown) else shown


def _ask_letter(ask: Callable[[str], str | None], say: Callable[[str], None], prompt: str,
                choices: Mapping[str, Any], *, keep: Any = None) -> tuple[bool, Any]:
    """``(stopped, choice)``: one of *choices* by its letter; Enter gives *keep* when one is given (else asks
    again); q stops."""
    while True:
        answer = ask(prompt)
        if answer is None or answer.strip().lower() in ("q", "quit", "stop"):
            return True, None
        word = answer.strip().lower()
        if not word and keep is not None:
            return False, keep
        if word in choices:
            return False, choices[word]
        say(f"Type {' / '.join(choices)}" + (", or Enter to keep it" if keep is not None else "")
            + " (q stops and saves).")


def _letters(allowed: Sequence[str]) -> dict[str, str]:
    return {k: v for k, v in LETTERS.items() if v in allowed}


def _judge_first(cell: GradingCell, given: dict[str, Any], ask: Callable[[str], str | None],
                 say: Callable[[str], None]) -> bool:
    """The owner's own verdicts, nothing of Opus's shown: each judged item, then understandability.  *given* is
    filled in place (the verdicts already given are kept); False when the owner stopped."""
    items = given.setdefault("items", {})
    for i in cell.judged:
        if i.id in items:
            continue
        choices = _letters(i.allowed)
        stopped, verdict = _ask_letter(ask, say, f"{i.id}{' (critical)' if i.critical else ''}: {i.what} — "
                                       f"{' / '.join(choices)}: ", choices)
        if stopped:
            return False
        items[i.id] = verdict
    if given.get("understandability") is None:
        say(f"Understandability: {scoring.UNDERSTANDABILITY_TEXT}")
        stopped, u = _ask_letter(ask, say, "1 / 2 / 3: ", {"1": 1, "2": 2, "3": 3})
        if stopped:
            return False
        given["understandability"] = u
    return True


def _reveal(grading: Grading, cell: GradingCell, first: Mapping[str, Any], ask: Callable[[str], str | None],
            say: Callable[[str], None]) -> tuple[dict[str, Any], list[dict[str, Any]]] | None:
    """Opus's verdicts after the owner's: each shown with the owner's, and each disagreement asked again (Enter
    keeps the owner's).  ``(final, changes)``; ``None`` when the owner stopped.  Without a readable reply of Opus's
    the owner's first verdicts are final."""
    ai = cell.ai
    final = {"items": dict(first["items"]), "understandability": first["understandability"]}
    if ai is None:
        return final, []
    say("Opus's grading (shown after yours):")
    say(f"  the cell ({ai['confidence']}): {_blinded_reason(grading, cell, ai['reason'])}")
    for i in cell.judged:
        mine, theirs = first["items"][i.id], ai["items"][i.id]
        say(f"  {i.id}: you {mine}; Opus {theirs['verdict']} ({theirs['confidence']}): "
            f"{_blinded_reason(grading, cell, theirs['reason'])}" + ("   <- differs" if mine != theirs["verdict"]
                                                                       else ""))
    say(f"  understandability: you {first['understandability']}; Opus {ai['understandability']}"
        + ("   <- differs" if first["understandability"] != ai["understandability"] else ""))
    changes = []
    for i in cell.judged:
        mine, theirs = first["items"][i.id], ai["items"][i.id]["verdict"]
        if mine == theirs:
            continue
        choices = _letters(i.allowed)
        stopped, verdict = _ask_letter(ask, say, f"{i.id}: Enter keeps yours ({mine}), {' / '.join(choices)} "
                                       "changes it: ", choices, keep=mine)
        if stopped:
            return None
        final["items"][i.id] = verdict
        if verdict != mine:
            changes.append({"id": i.id, "opus": theirs, "first": mine, "owner": verdict})
    if first["understandability"] != ai["understandability"]:
        stopped, u = _ask_letter(ask, say, f"understandability: Enter keeps yours ({first['understandability']}), "
                                 "1 / 2 / 3 changes it: ", {"1": 1, "2": 2, "3": 3}, keep=first["understandability"])
        if stopped:
            return None
        final["understandability"] = u
        if u != first["understandability"]:
            changes.append({"id": "understandability", "opus": ai["understandability"],
                            "first": first["understandability"], "owner": u})
    return final, changes


# --- review through markdown files: the owner fills a form in an editor -----------------------------------------
MD_MARK = re.compile(r"^<!-- flextool-review (first|final|helpful) (#\d+) ([0-9a-f]{16}) -->$", re.MULTILINE)
MD_LINE = re.compile(r"^- `([^`]+)`.*\[([^\]\n]*)\]:[ \t]*(.*?)[ \t]*$")
#: The form line of the first file format (before the item texts moved next to the letters).
MD_LINE_V1 = re.compile(r"^- `([^`]+)`([^:\n]*):[ \t]*(.*?)[ \t]*$")
#: The material sections the owner's files leave out: the tool calls and the number excerpts (the numbers are
#: Opus's to check) and the items (they stand next to the letters).
MD_DROP = ("Tool calls and results", "Excerpts", "Items to grade")
MD_FIRST_HEAD = """<!-- flextool-review file: your own verdicts. Opus's are not in this file. -->
# Review: your own verdicts

Each cell ends with **Your verdicts**: each item to grade, then the letters it allows in brackets; write one
after the colon: `r` right, `m` missing, `w` wrong, and the understandability `1`, `2` or `3`. What the letters
mean for each kind of item is in `{key}`. The numbers (number facts and numbers without a tool source) are
Opus's verdicts and are not asked here.

Leave a line empty to answer it later: import the file whenever you like
(`review --dir GRADING --import-md FILE`); the verdicts given are kept and an empty line is asked again by the next
`--export-md`. A verdict once imported stays your first verdict (agreement uses it); edit only the letters.
After the import, the cells where Opus judged otherwise go to a second file, `{reveal}`, where you see Opus's
verdicts and can change yours.
"""
MD_FINAL_HEAD = """<!-- flextool-review file: Opus's verdicts after yours. -->
# Review: Opus's verdicts after yours

Your own verdicts are recorded. For each cell, Opus's verdicts are shown next to yours; under **Your final
verdicts** each line where you differ already holds your letter. Leave it to keep yours, or write another letter
to change it, then import this file (`review --dir GRADING --import-md FILE`).
"""


def _md_letter(verdict: Any) -> str:
    return next((k for k, v in LETTERS.items() if v == verdict), "") if isinstance(verdict, str) else \
        str(verdict) if verdict is not None else ""


def _deferred(cell: GradingCell) -> set[str]:
    """The judged items the owner leaves to Opus in the review files: the numbers (a number fact the check did not
    find, a number without a tool source).  None when Opus has no readable reply."""
    if cell.ai is None:
        return set()
    numbers = {f"fact:{f.id}" for f in cell.entry.facts if f.kind == "number"}
    return {i.id for i in cell.judged if i.check == "tool_sourced" or (i.check == "facts" and i.id in numbers)}


def _owner_items(cell: GradingCell) -> list[scoring.GradeItem]:
    deferred = _deferred(cell)
    return [i for i in cell.judged if i.id not in deferred]


def _with_deferred(cell: GradingCell, items: Mapping[str, Any]) -> dict[str, Any]:
    """The owner's verdicts with Opus's for the items left to Opus: a whole set of the cell's judged items."""
    return {**{i: cell.ai["items"][i]["verdict"] for i in _deferred(cell)}, **items}


def _split_what(what: str) -> tuple[str, str]:
    """``(label, meanings)`` of an item's text: what is checked, and what its verdicts mean (empty for a
    statement, whose verdicts mean what they always do)."""
    m = re.search(r"[:.] (?=(right|missing|wrong) = )", what)
    return (what[:m.start()], what[m.end():]) if m else (what, "")


MD_KEY_HEAD = """# Review key

What the letters mean. An item without its own entry below (a statement of the answer key, a name) is judged
as follows:

- `r` right: the answer gets this item right;
- `m` missing: the answer does not give it, and says nothing false about it;
- `w` wrong: the answer says something false about it, or gives another value.

A missing unit next to a right value, or a true claim not marked as an assumption, is only a form slip: it
does not make the cell incomplete. A wrong unit or a false unmarked claim fails the cell.

**Understandability** — {understandability}
"""


def _md_key(grading: Grading) -> str:
    """The key file: the general meaning of the letters, then each kind of item the owner judges that has its
    own (from the items' texts, the same as the graders read)."""
    seen: dict[str, str] = {}
    for cell in grading.cells:
        for i in _owner_items(cell):
            label, meanings = _split_what(i.what)
            if meanings:
                title = "matched a forbidden claim" if i.check == "forbidden" else label
                seen.setdefault(title, meanings)
    parts = [MD_KEY_HEAD.format(understandability=scoring.UNDERSTANDABILITY_TEXT)]
    for title, meanings in seen.items():
        lines = re.split(r"; (?=(?:right|missing|wrong) = )", meanings.rstrip("."))
        parts.append(f"## {title}\n\n" + "\n".join(f"- {line}" for line in lines) + "\n")
    return "\n".join(parts)


def _md_key_path(path: Path) -> Path:
    return path.with_name(f"{path.name.removesuffix('.md')}.key.md")


def _md_item_line(i: scoring.GradeItem, tail: str, letter: Any) -> str:
    label = _split_what(i.what)[0]
    return (f"- `{i.id}`{' (critical)' if i.critical else ''}: {label} [{tail}]: "
            f"{_md_letter(letter)}").rstrip()


def _md_cell(grading: Grading, cell: GradingCell, kind: str) -> str:
    """The markdown of one cell: its heading, its mark (kind, token, request hash) and either the owner's form
    (``first``) or Opus's verdicts and the final form (``final``), with the material."""
    tag = scoring.data_tag(grading.state["seed"], cell.token)
    parts = [f"# Cell {cell.token}", f"<!-- flextool-review {kind} {cell.token} {cell.request_sha256[:16]} -->", ""]
    material = scoring.owner_markdown(cell.material, tag, MD_DROP)
    if kind == "first":
        given = cell.state.get("owner_first") or {}
        parts += [material, "", "### Your verdicts", ""]
        for i in _owner_items(cell):
            parts.append(_md_item_line(i, " / ".join(_letters(i.allowed)), (given.get("items") or {}).get(i.id)))
        parts.append(f"- `understandability` [1 / 2 / 3]: {_md_letter(given.get('understandability'))}".rstrip())
        return "\n".join(parts)
    first, ai = cell.state["owner_first"], cell.ai
    parts += ["### Opus's grading (shown after yours)", "",
              f"The cell ({ai['confidence']}): {_blinded_reason(grading, cell, ai['reason'])}", "",
              "| item | yours | Opus | Opus's reason |", "|---|---|---|---|"]
    form = []
    for i in _owner_items(cell):
        mine, theirs = first["items"][i.id], ai["items"][i.id]
        differs = mine != theirs["verdict"]
        reason = _blinded_reason(grading, cell, theirs["reason"]).replace("|", "\\|").replace("\n", " ")
        parts.append(f"| `{i.id}` | {mine} | {'**' if differs else ''}{theirs['verdict']}{'**' if differs else ''} "
                     f"({theirs['confidence']}) | {reason} |")
        if differs:
            form.append(_md_item_line(i, f"{' / '.join(_letters(i.allowed))}; yours {mine}, Opus "
                                         f"{theirs['verdict']}", mine))
    u_differs = first["understandability"] != ai["understandability"]
    parts.append(f"| understandability | {first['understandability']} | {'**' if u_differs else ''}"
                 f"{ai['understandability']}{'**' if u_differs else ''} | |")
    if u_differs:
        form.append(f"- `understandability` [1 / 2 / 3; yours {first['understandability']}, Opus "
                    f"{ai['understandability']}]: {first['understandability']}")
    parts += ["", "### Your final verdicts", "", *form, "", "### The cell", "", material]
    return "\n".join(parts)


def _md_disagrees(cell: GradingCell, first: Mapping[str, Any]) -> bool:
    ai = cell.ai
    return ai is not None and (any(first["items"][i.id] != ai["items"][i.id]["verdict"] for i in _owner_items(cell))
                               or first["understandability"] != ai["understandability"])


def _md_first_done(cell: GradingCell) -> bool:
    first = cell.state.get("owner_first") or {}
    return all(i.id in (first.get("items") or {}) for i in _owner_items(cell)) \
        and first.get("understandability") is not None


def _md_reveal_path(path: Path) -> Path:
    return path.with_name(f"{path.name.removesuffix('.md')}.final.md")


def _md_recorded(cell: GradingCell, kind: str, iid: str) -> Any:
    """What a review file's line *iid* of *kind* stands for in the cell's state now: the first verdict, or the
    final one (the first while the cell is not finished)."""
    state = cell.state or {}
    source = state.get("owner") if kind == "final" and _owner_done(state) else state.get("owner_first") or {}
    return source.get("understandability") if iid == "understandability" else (source.get("items") or {}).get(iid)


def _md_unimported(grading: Grading, text: str) -> list[str]:
    """The cells of a review file with a line whose letter is not what the grading records (a letter written and
    not imported yet, or one that is no letter)."""
    by_token = {c.token: c for c in grading.cells}
    out = []
    for kind, token, _sha, lines in _md_blocks(text):
        cell = by_token.get(token)
        if cell is None:
            continue
        for iid, word in lines:
            allowed = {"1": 1, "2": 2, "3": 3} if iid == "understandability" else \
                next((_letters(i.allowed) for i in cell.judged if i.id == iid), LETTERS)
            try:
                given, value = _md_answer(word, allowed)
            except ValueError:
                out.append(token)
                break
            if given and value != _md_recorded(cell, kind, iid):
                out.append(token)
                break
    return out


def _md_settle(cell: GradingCell) -> bool:
    """Finish a cell whose first verdicts are all given and that Opus has nothing else on (agrees, or no
    readable reply): the first verdicts are final.  True when it did."""
    if _owner_done(cell.state) or not _md_first_done(cell) or _md_disagrees(cell, cell.state["owner_first"]):
        return False
    first = cell.state["owner_first"]
    cell.state.update(owner={"items": _with_deferred(cell, first["items"]),
                             "understandability": first["understandability"], "at": iso(utc_now())}, changes=[])
    write_json(cell.path, cell.state)
    return True


def _md_write(grading: Grading, path: Path, kind: str, cells: Sequence[GradingCell]) -> None:
    """*cells* as one file at *path*.  A file there is overwritten only when it holds no letter the owner wrote
    and that is not imported yet (it equals the file written from the cells it names); else :class:`Refused`."""
    head = (MD_FIRST_HEAD.format(key=_md_key_path(path).name, reveal=_md_reveal_path(path).name)
            if kind == "first" else MD_FINAL_HEAD)
    blocks = []
    for cell in cells:
        # The material as shown (the forms hold only item ids and letters; Opus's reasons are scanned one by one
        # in _blinded_reason, as in the terminal, and the file's own words name Opus).
        found = _scan(grading, cell, scoring.owner_markdown(
            cell.material, scoring.data_tag(grading.state["seed"], cell.token), MD_DROP))
        if found:
            raise Refused(f"Cell {cell.token}: the review file would reveal {', '.join(found)}; nothing is written.")
        blocks.append(_md_cell(grading, cell, kind))
    content = head + "".join(f"\n\n{b}" for b in blocks) + "\n"
    unimported = _md_unimported(grading, path.read_text(encoding="utf-8")) if path.is_file() else []
    if unimported:
        raise Refused(f"{path} has letters that are not imported yet ({', '.join(unimported[:5])}"
                      f"{' …' if len(unimported) > 5 else ''}): import it first (review --dir {grading.folder} "
                      f"--import-md {path}), or move it away.")
    path.write_text(content, encoding="utf-8")


def _export_md(grading: Grading, review: Mapping[str, Any], path: Path, say: Callable[[str], None]) -> int:
    by_token = {c.token: c for c in grading.cells}
    queued = [by_token[t] for t in sorted(review["queue"], key=lambda t: int(t.lstrip("#")))
              if not _owner_done(by_token[t].state)]
    queued = [c for c in queued if not _md_settle(c)]
    first = [c for c in queued if not _md_first_done(c)]
    final = [c for c in queued if _md_first_done(c)]
    if first:
        _md_write(grading, path, "first", first)
        _md_key_path(path).write_text(_md_key(grading), encoding="utf-8")
        say(f"{len(first)} cell(s) for your own verdicts: {path} (what the letters mean: {_md_key_path(path).name})")
    if final:
        _md_write(grading, _md_reveal_path(path), "final", final)
        say(f"{len(final)} cell(s) with Opus's verdicts after yours: {_md_reveal_path(path)}")
    if not queued:
        say(f"Every queued cell is reviewed ({len(review['queue'])}).")
    return 0


def _md_answer(word: str, allowed: Mapping[str, Any]) -> tuple[bool, Any]:
    """``(given, value)`` of what the owner wrote on a line: empty is not given; a letter (or its word) of
    *allowed*; anything else :class:`ValueError`."""
    word = word.strip().strip("*_`").strip().lower()
    if not word:
        return False, None
    if word in allowed:
        return True, allowed[word]
    for value in allowed.values():
        if str(value) == word:
            return True, value
    raise ValueError(word)


def _md_blocks(text: str) -> list[tuple[str, str, str, list[tuple[str, str]]]]:
    """``(kind, token, request hash prefix, [(id, written)])`` of each cell of a review file: the form lines that
    follow its mark (until the next mark)."""
    marks = [m for m in MD_MARK.finditer(text) if m.group(1) != "helpful"]
    out = []
    for n, m in enumerate(marks):
        body = text[m.end():marks[n + 1].start() if n + 1 < len(marks) else len(text)]
        form = body.split("\n### Your final verdicts\n" if m.group(1) == "final" else "\n### Your verdicts\n", 1)
        lines = form[1].split("\n### ", 1)[0] if len(form) == 2 else ""
        out.append((m.group(1), m.group(2), m.group(3),
                    [(lm.group(1), lm.group(3)) for lm in (MD_LINE.match(x) or MD_LINE_V1.match(x)
                                                           for x in lines.split("\n")) if lm]))
    return out


def _import_md(grading: Grading, path: Path, say: Callable[[str], None]) -> int:
    if not path.is_file():
        raise Refused(f"No review file {path}.")
    blocks = _md_blocks(path.read_text(encoding="utf-8"))
    if not blocks:
        raise Refused(f"{path} holds no cell of a review file (written by review --export-md).")
    by_token = {c.token: c for c in grading.cells}
    done = partial = kept = 0
    problems: list[str] = []
    for kind, token, sha, lines in blocks:
        cell = by_token.get(token)
        if cell is None or cell.state is None:
            problems.append(f"{token}: no such graded cell")
            continue
        if cell.request_sha256[:16] != sha:
            problems.append(f"{token}: the cell's material changed since the file was written; export again")
            continue
        if _owner_done(cell.state):
            kept += 1
            continue
        written = dict(lines)
        if kind == "first":
            first = cell.state["owner_first"] = cell.state.get("owner_first") or {}
            items = first.setdefault("items", {})
            asked = [(i.id, _letters(i.allowed)) for i in _owner_items(cell)] + \
                    [("understandability", {"1": 1, "2": 2, "3": 3})]
            for iid, allowed in asked:
                try:
                    given, value = _md_answer(written.get(iid, ""), allowed)
                except ValueError as exc:
                    problems.append(f"{token} {iid}: '{exc}' is not one of {' / '.join(allowed)}")
                    continue
                before = first.get(iid) if iid == "understandability" else items.get(iid)
                if not given:
                    continue
                if before is not None and before != value:
                    problems.append(f"{token} {iid}: your first verdict {before} was imported already and is kept "
                                    f"(review --regrade {token} gives a later one)")
                elif iid == "understandability":
                    first["understandability"] = value
                else:
                    items[iid] = value
            write_json(cell.path, cell.state)
            if not _md_first_done(cell):
                partial += 1
            elif _md_settle(cell):
                done += 1
            continue
        if not _md_first_done(cell) or cell.ai is None:
            problems.append(f"{token}: your own verdicts are not all imported; import the first file first")
            continue
        first, ai = cell.state["owner_first"], cell.ai
        final = {"items": _with_deferred(cell, first["items"]), "understandability": first["understandability"]}
        changes, bad = [], False
        for i in _owner_items(cell):
            if first["items"][i.id] == ai["items"][i.id]["verdict"]:
                continue
            try:
                given, value = _md_answer(written.get(i.id, ""), _letters(i.allowed))
            except ValueError as exc:
                problems.append(f"{token} {i.id}: '{exc}' is not one of {' / '.join(_letters(i.allowed))}")
                bad = True
                continue
            if given and value != first["items"][i.id]:
                final["items"][i.id] = value
                changes.append({"id": i.id, "opus": ai["items"][i.id]["verdict"], "first": first["items"][i.id],
                                "owner": value})
        if first["understandability"] != ai["understandability"]:
            try:
                given, value = _md_answer(written.get("understandability", ""), {"1": 1, "2": 2, "3": 3})
            except ValueError as exc:
                problems.append(f"{token} understandability: '{exc}' is not one of 1 / 2 / 3")
                bad = True
                given = False
            if given and value != first["understandability"]:
                final["understandability"] = value
                changes.append({"id": "understandability", "opus": ai["understandability"],
                                "first": first["understandability"], "owner": value})
        if bad:
            continue
        cell.state.update(owner={**final, "at": iso(utc_now())}, changes=changes)
        write_json(cell.path, cell.state)
        done += 1
    for p in problems:
        say(f"  {p}")
    review = review_state(grading)
    left = [by_token[t] for t in review["queue"] if not _owner_done(by_token[t].state)]
    reveal = [c for c in left if _md_first_done(c)]
    say(f"Imported {path.name}: {done} cell(s) reviewed, {partial} with verdicts still to give, {len(problems)} "
        f"problem(s){f', {kept} already reviewed (left as they are)' if kept else ''}. {len(left)} cell(s) still "
        "wait.")
    if reveal and blocks[0][0] == "first":
        target = _md_reveal_path(path)
        _md_write(grading, target, "final", reveal)
        say(f"{len(reveal)} cell(s) where Opus judged otherwise: {target}")
    elif reveal:
        say("Export again (review --export-md) for the cells still to finish.")
    return 1 if problems else 0


# --- the owner's helpfulness review: Opus's factual grades are final ---------------------------------------------
#: The cells rated for helpfulness per level setting (owner 2026-11-11: a small sample of each level).
HELPFUL_PER_LEVEL = 8
HELPFUL_SCALE = {1: 1, 2: 2, 3: 3}
#: The order a level's sample takes its cells in: the classes where the shape of the answer matters most first.
HELPFUL_CLASSES = ("diagnose", "interpret", "lookup")
HELPFUL_DROP = (*MD_DROP, "Found right by the automatic checks")
HELPFUL_TEXT = ("How helpful is the answer for the FlexTool user who asked: does it answer the question, at the "
                "right length, and could the user act on it? 1 = helpful: the user gets what they need; 2 = "
                "partly: the answer is there but too long, unfocused or missing something useful (such as what "
                "to change); 3 = not helpful.")
MD_HELPFUL_HEAD = """<!-- flextool-review file: helpfulness. -->
# Review: how helpful the answers are

Opus's factual grading is final; here you rate how helpful each answer is. {text}

Each cell ends with **Your rating**: write `1`, `2` or `3` after the colon, and anything you want to say about
the answer below **Your note** (any length; it stays in the grading folder, never in results.jsonl). The cells are
blind: the model and the level are not shown; `summary --dir GRADING` reports the ratings and notes by level
and model. Import the file whenever you like (`review --dir GRADING --helpfulness --import-md FILE`); a rating
imported again replaces the earlier one.
"""
HELPFUL_NOTE = "#### Your note"


def helpful_sample(grading: Grading, per_level: int) -> list[str]:
    """The cells rated for helpfulness: *per_level* of each level setting, drawn with the grading's seed from the
    cells with an answer and a readable grading of Opus's.  A level's cells are taken by class in turn
    (:data:`HELPFUL_CLASSES`); each pick is of the class's cells of the model picked least often at that level so
    far (ties in a drawn order), so the models share the sample as evenly as their answered cells allow."""
    out = []
    for level in scoring.LEVELS:
        rng = random.Random(f"{grading.state['seed']}:helpfulness:{level}")
        pool = {cls: [c for c in grading.cells if not c.empty and c.ai is not None and c.question.cls == cls
                      and c.record["cell"]["level_setting"] == level] for cls in HELPFUL_CLASSES}
        for cells in pool.values():
            rng.shuffle(cells)
        used: dict[str, int] = {}
        picked: list[str] = []
        while len(picked) < per_level and any(pool.values()):
            for cls in HELPFUL_CLASSES:
                if not pool[cls] or len(picked) >= per_level:
                    continue
                cell = min(pool[cls], key=lambda c: used.get(str(c.key[0]), 0))   # the first of the fewest
                pool[cls].remove(cell)
                used[str(cell.key[0])] = used.get(str(cell.key[0]), 0) + 1
                picked.append(cell.token)
        out += picked
    return sorted(out, key=lambda t: int(t.lstrip("#")))


def helpful_state(grading: Grading, review: dict[str, Any], per_level: int | None) -> dict[str, Any]:
    """``review.json``'s ``helpfulness`` (its sample, drawn once) and ``opus_final`` (set with it: Opus's factual
    grades are final, the factual queue no longer waits)."""
    if review.get("helpfulness") is None:
        n = per_level or HELPFUL_PER_LEVEL
        review["helpfulness"] = {"per_level": n, "sample": helpful_sample(grading, n), "drawn": iso(utc_now())}
        review["opus_final"] = True
        write_json(grading.folder / REVIEW_FILE, review)
    elif per_level is not None and per_level != review["helpfulness"]["per_level"]:
        raise Refused(f"The helpfulness sample was drawn with {review['helpfulness']['per_level']} cells per level; "
                      "it is never drawn again.")
    return review["helpfulness"]


def _opus_line(cell: GradingCell) -> str:
    """Opus's factual grading of a cell in one line: its outcome and the items it found missing or wrong."""
    verdicts = {k: v["verdict"] for k, v in cell.ai["items"].items()}
    counts = scoring.verdict_counts(cell.items, verdicts)
    detail = [f"{name}: {', '.join(f'`{i}`' for i in counts[name])}" for name in ("missing", "wrong") if counts[name]]
    return (f"Opus's factual grading: **{scoring.outcome(cell.items, verdicts)}**"
            + (f" ({'; '.join(detail)})" if detail else "") + ".")


def _helpful_cell(grading: Grading, cell: GradingCell) -> str:
    tag = scoring.data_tag(grading.state["seed"], cell.token)
    given = cell.state.get("helpfulness") or {}
    return "\n".join([
        f"# Cell {cell.token}", f"<!-- flextool-review helpful {cell.token} {cell.request_sha256[:16]} -->", "",
        scoring.owner_markdown(cell.material, tag, HELPFUL_DROP), "", "### Opus's grading", "", _opus_line(cell),
        "", "### Your rating", "",
        f"- `helpfulness` [1 / 2 / 3]: {given.get('rating') or ''}".rstrip(), "", HELPFUL_NOTE, "",
        *([given["note"], ""] if given.get("note") else [])]).rstrip("\n")


def _export_helpful(grading: Grading, sample: Sequence[str], path: Path, say: Callable[[str], None]) -> int:
    by_token = {c.token: c for c in grading.cells}
    cells = [by_token[t] for t in sample]
    blocks = []
    for cell in cells:
        found = _scan(grading, cell, scoring.owner_markdown(
            cell.material, scoring.data_tag(grading.state["seed"], cell.token), HELPFUL_DROP))
        if found:
            raise Refused(f"Cell {cell.token}: the review file would reveal {', '.join(found)}; nothing is written.")
        blocks.append(_helpful_cell(grading, cell))
    if path.is_file():
        changed = []
        for t, rating, note in _helpful_blocks(path.read_text(encoding="utf-8")):
            h = ((by_token[t].state or {}).get("helpfulness") or {}) if t in by_token else None
            if h is not None and (rating == -1 or (rating is not None and rating != h.get("rating"))
                                  or note != (h.get("note") or "")):
                changed.append(t)
        if changed:
            raise Refused(f"{path} has ratings or notes that are not imported yet ({', '.join(changed[:5])}): import "
                          f"it first (review --dir {grading.folder} --helpfulness --import-md {path}), or move it "
                          "away.")
    path.write_text(MD_HELPFUL_HEAD.format(text=HELPFUL_TEXT) + "".join(f"\n\n{b}" for b in blocks) + "\n",
                    encoding="utf-8")
    rated = sum(1 for c in cells if (c.state.get("helpfulness") or {}).get("rating"))
    say(f"{len(cells)} cell(s) to rate for helpfulness ({rated} rated already): {path}")
    return 0


def _helpful_blocks(text: str) -> list[tuple[str, int | None, str]]:
    """``(token, rating, note)`` of each cell of a helpfulness file; a rating that is no 1–3 is ``-1``."""
    marks = [m for m in MD_MARK.finditer(text) if m.group(1) == "helpful"]
    out = []
    for n, m in enumerate(marks):
        body = text[m.end():marks[n + 1].start() if n + 1 < len(marks) else len(text)]
        body = re.sub(r"\n# Cell #\d+\s*$", "\n", body)
        line = re.search(r"^- `helpfulness` \[1 / 2 / 3\]:[ \t]*(.*?)[ \t]*$", body, re.MULTILINE)
        word = line.group(1).strip().strip("*_`") if line else ""
        rating = None if not word else int(word) if word in ("1", "2", "3") else -1
        note = body.split(f"\n{HELPFUL_NOTE}\n", 1)[1].strip() if f"\n{HELPFUL_NOTE}\n" in body else ""
        out.append((m.group(2), rating, note))
    return out


def _import_helpful(grading: Grading, sample: Sequence[str], path: Path, say: Callable[[str], None]) -> int:
    if not path.is_file():
        raise Refused(f"No review file {path}.")
    blocks = _helpful_blocks(path.read_text(encoding="utf-8"))
    if not blocks:
        raise Refused(f"{path} holds no cell of a helpfulness file (written by review --helpfulness --export-md).")
    by_token = {c.token: c for c in grading.cells}
    problems, saved = [], 0
    for token, rating, note in blocks:
        cell = by_token.get(token)
        if cell is None or token not in sample:
            problems.append(f"{token}: not in the helpfulness sample")
            continue
        if rating == -1:
            problems.append(f"{token}: the rating is not 1, 2 or 3")
            continue
        if rating is None and not note:
            continue
        old = cell.state.get("helpfulness") or {}
        new = {"rating": rating, "note": note}
        if {"rating": old.get("rating"), "note": old.get("note") or ""} != new:
            cell.state["helpfulness"] = {**new, "at": iso(utc_now())}
            write_json(cell.path, cell.state)
            saved += 1
    for p in problems:
        say(f"  {p}")
    rated = sum(1 for t in sample if ((by_token[t].state or {}).get("helpfulness") or {}).get("rating"))
    say(f"Imported {path.name}: {saved} cell(s) saved, {len(problems)} problem(s). {rated} of {len(sample)} cells "
        "rated.")
    return 1 if problems else 0


def helpful_report(grading: Grading, sample: Sequence[str]) -> list[str]:
    """The owner's helpfulness ratings by level setting (and by model within it), then the notes by level."""
    by_token = {c.token: c for c in grading.cells}
    out = ["== Helpfulness (the owner's ratings of the sample; 1 helpful, 2 partly, 3 not) =="]
    notes = []
    for level in scoring.LEVELS:
        cells = [by_token[t] for t in sample if by_token[t].record["cell"]["level_setting"] == level]
        rated = [(c, c.state["helpfulness"]) for c in cells if (c.state.get("helpfulness") or {}).get("rating")]
        dist = [sum(1 for _c, h in rated if h["rating"] == r) for r in (1, 2, 3)]
        out.append(f"  {level:<7} rated {len(rated)} of {len(cells)}  1/2/3 {dist[0]}/{dist[1]}/{dist[2]}")
        models: dict[str, list[int]] = {}
        for c, h in rated:
            models.setdefault(f"{c.run.get('provider')} {c.run.get('model')}", []).append(h["rating"])
        for model, ratings in sorted(models.items()):
            out.append(f"    {model}: {' '.join(map(str, ratings))}")
        for c in cells:
            note = (c.state.get("helpfulness") or {}).get("note")
            if note:
                notes.append(f"  {c.token} ({level}, {c.question.id} {c.question.cls}, {c.run.get('model')}): "
                             + " ".join(note.split()))
    if notes:
        out += ["Notes:", *notes]
    return out


def cmd_review(args: argparse.Namespace, *, ask: Callable[[str], str | None] | None = None,
               say: Callable[[str], None] = print) -> int:
    def default_ask(text: str) -> str | None:
        try:
            return input(text)
        except (EOFError, KeyboardInterrupt):
            print()
            return None

    try:
        with _Lock(Path(args.dir), "review"):
            return _review(args, ask or default_ask, say)
    except Refused as exc:
        print(str(exc), file=sys.stderr)
        return exc.code


def _review(args: argparse.Namespace, ask: Callable[[str], str | None], say: Callable[[str], None]) -> int:
    args.results = []
    grading = load_grading(args, create=False)
    _refuse_stale(grading)
    review = review_state(grading)
    if args.all and not review["all"]:
        review["all"] = True
        write_json(grading.folder / REVIEW_FILE, review)
        review = review_state(grading)
    if args.helpfulness:
        if not (args.export_md or args.import_md):
            raise Refused("--helpfulness goes with --export-md FILE or --import-md FILE.")
        sample = helpful_state(grading, review, args.per_level)["sample"]
        if args.export_md:
            return _export_helpful(grading, sample, args.export_md, say)
        return _import_helpful(grading, sample, args.import_md, say)
    if args.per_level is not None:
        raise Refused("--per-level goes with --helpfulness.")
    if args.export_md or args.import_md:
        if args.regrade is not None:
            raise Refused("--regrade works in the terminal only.")
        if args.export_md:
            return _export_md(grading, review, args.export_md, say)
        return _import_md(grading, args.import_md, say)
    by_token = {c.token: c for c in grading.cells}
    if args.regrade is not None:
        token = args.regrade if args.regrade.startswith("#") else f"#{args.regrade}"
        cell = by_token.get(token)
        if cell is None or not _owner_done(cell.state):
            raise Refused(f"No reviewed cell {token}.")
        plan = [cell]
    else:
        plan = [by_token[t] for t in sorted(review["queue"], key=lambda t: int(t.lstrip("#")))
                if not _owner_done(by_token[t].state)][:args.sitting or None]
    # The blinding self-test of what this sitting shows, before the first question.
    for cell in plan:
        found = _scan(grading, cell, cell.material)
        if found:
            raise Refused(f"Cell {cell.token}: the grader material reveals {', '.join(found)}; nothing is shown.")
    reviewed = 0
    for cell in plan:
        regrade = args.regrade is not None
        say("=" * 100)
        say(f"Cell {cell.token}" + (" (re-grade)" if regrade else ""))
        say(cell.material)
        given: dict[str, Any] = {} if regrade else dict(cell.state.get("owner_first") or {})
        if not _judge_first(cell, given, ask, say):
            if regrade:
                say("Stopped; the re-grade was not saved.")
            else:
                cell.state["owner_first"] = given
                write_json(cell.path, cell.state)
                say("Stopped; the verdicts given so far are saved.")
            return 0
        if not regrade:
            cell.state["owner_first"] = given
            write_json(cell.path, cell.state)
        revealed = _reveal(grading, cell, given, ask, say)
        if revealed is None:
            say("Stopped; the re-grade was not saved." if regrade else
                "Stopped; your own verdicts are saved, Opus's are shown again next time.")
            return 0
        final, changes = revealed
        if regrade:
            cell.state.setdefault("regrades", []).append({"first": given, "owner": final, "changes": changes,
                                                          "at": iso(utc_now())})
            write_json(cell.path, cell.state)
            say(f"Cell {cell.token} graded again.")
            return 0
        cell.state.update(owner={**final, "at": iso(utc_now())}, changes=changes)
        write_json(cell.path, cell.state)
        reviewed += 1
    left = sum(1 for t in review["queue"] if not _owner_done(by_token[t].state))
    say(f"Sitting done ({reviewed} cells). {left} cell(s) still wait: run review again to continue." if left
        else f"Every queued cell is reviewed ({len(review['queue'])}).")
    return 0
