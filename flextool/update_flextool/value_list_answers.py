"""The value-list repair tool's answers: the answers CSV, answer checks and the plan of a run.

**Answers CSV** (``--write-answers`` / ``--answers``, the partial answers file on a quit, the applied-answers side
file).  Written in UTF-8 with a BOM and ``,``; read as ``utf-8-sig`` with ``,`` or ``;`` sniffed (Excel with a
Finnish locale saves ``;``), any other encoding refused ("save as CSV UTF-8").  One row per suspect, keyed by
``item`` (``pv:<id>``, ``def:<id>``); rows are never matched by line.

- ``file_key`` (every row) = ``k<end_commit>-<end date YYYYMMDD>-<snapshot max commit id>``.  The letter keeps it
  text in Excel.  A file whose key differs was made for another copy of the database: refused.
- Strict per row: ``kind``, ``class``, ``parameter``, ``current`` (the member the suspect reads now in its own
  list).  A mismatch makes the row stale: reported, not applied, no record.  An ``item`` that is no suspect is an
  error (the file is refused), except a ``def:`` row: the warning :data:`NOT_ASKED`, and the row is ignored (a file
  of an earlier run whose defaults are not asked in this one).
- Lenient: ``entity`` / ``alternative`` that differ only the way Excel changes a value (surrounding spaces, or both
  parse as the same number, ``001`` vs ``1``, ``1.5`` vs ``1,5``) give a warning, and the row is applied.
- ``answer``: ``keep``, ``set:<member>``, ``skip``, or empty (no answer), in any case.  ``set:`` must name a member
  of the suspect's own list, or a member the write restores into R's list; a method parameter default takes only
  FlexTool's default (``set:not_allowed``) and no ``keep``.  ``--write-answers`` leaves ``answer`` empty:
  a pre-selected answer (the ``suggestion`` column) is never an answer until the user writes it there.

**Plan** (:func:`make_plan`): what the write sets, keeps and skips, and whether the record is due.  It counts only
explicit answers; a ``set:`` to the member the item reads already counts as ``keep`` (with a warning).  The record
is due when every suspect has ``keep`` or ``set:`` (no skip, no stale row, no missing answer).

Standard library and the tool's own modules only; no database is written here.

TODO(v5.0.0): remove with W-0490 (see ``value_list_history``).
"""
from __future__ import annotations

import contextlib
import csv
import io
import math
from dataclasses import dataclass
from pathlib import Path

from flextool.update_flextool import value_list_repair as vr
from flextool.update_flextool import value_list_suspects as vs

COLUMNS = ("item", "file_key", "kind", "class", "parameter", "entity", "alternative", "current", "answer",
           "evidence", "context", "archive", "suggestion")
_STRICT = ("kind", "class", "parameter", "current")
KEEP, SET, SKIP = "keep", "set", "skip"
NOT_ASKED = "no longer asked: left as it is"
NOT_UTF8 = "{path} is not UTF-8 text: save it as \"CSV UTF-8\" (in Excel: Save As, CSV UTF-8) and try again."


class AnswersError(Exception):
    """An answers file or an answer that cannot be used; the message says why.  Nothing is written."""


@dataclass(frozen=True)
class Answer:
    action: str  # KEEP, SET or SKIP
    member: str | None = None

    def text(self) -> str:
        return f"set:{self.member}" if self.action == SET else self.action


def file_key(a: vr.Analysis) -> str:
    """The answers file's fingerprint for the analysed snapshot, which has a finding (module docstring)."""
    from flextool.update_flextool.frozen import _connect_ro

    with contextlib.closing(_connect_ro(a.path)) as con:
        (top,) = con.execute('SELECT max(id) FROM "commit"').fetchone()
    f = a.finding
    return f"k{f.end_commit}-{f.date.replace('-', '')}-{top or 0}"


def choices(a: vr.Analysis, suspects) -> dict[str, tuple[str, ...]]:
    """The members ``set:`` may name, per suspect item: its own list's members, plus the members the write restores
    when that list is R's; only FlexTool's default for a method parameter default."""
    from flextool.update_flextool.frozen import _connect_ro

    with contextlib.closing(_connect_ro(a.path)) as con:
        lists: dict[int, list[str]] = {}
        for lid, value in con.execute('SELECT parameter_value_list_id, value FROM list_value ORDER BY "index", id'):
            if (text := vr._text(value)) is not None:
                lists.setdefault(lid, []).append(text)
    out = {}
    for s in suspects:
        if s.kind == vs.DEFAULT:
            out[s.item] = (vs.FLEXTOOL_DEFAULT,)
            continue
        own = list(lists.get(s.list_id, ()))
        if s.list_id == a.list_id:
            own += [m for m in a.restore if m not in own]
        out[s.item] = tuple(own)
    return out


def suggestion_cell(s: vs.Suspect) -> str:
    """The CSV ``suggestion`` cell: the pre-selected answer with its reason (empty when there is none)."""
    if s.suggestion is None:
        return ""
    return f"{s.suggestion} ({s.reason})" if s.reason else s.suggestion


def check_answer(s: vs.Suspect, text: str, allowed: tuple[str, ...]) -> Answer | None:
    """The answer *text* for suspect *s* (``None`` when empty), checked against the members *allowed* for it
    (:func:`choices`); raises :class:`AnswersError` for anything else.  The whole ``suggestion`` cell counts as its
    answer (copied over in a spreadsheet)."""
    word = text.strip()
    if word and s.suggestion is not None and word == suggestion_cell(s):
        word = s.suggestion
    low = word.lower()
    if not low:
        return None
    if low == KEEP and s.kind == vs.DEFAULT:
        raise AnswersError(f"{s.item}: the default of {s.cls}.{s.parameter} cannot be kept, because FlexTool runs with "
                           f"its own defaults (set:{vs.FLEXTOOL_DEFAULT}, skip or empty).")
    if low in (KEEP, SKIP):
        return Answer(low)
    if low.startswith("set:"):
        wanted = word[4:].strip()
        hits = [m for m in allowed if m == wanted] or [m for m in allowed if m.lower() == wanted.lower()]
        if len(hits) == 1:
            return Answer(SET, hits[0])
        raise AnswersError(f"{s.item}: '{wanted}' is not a member it can be set to ({', '.join(allowed) or 'none'}).")
    raise AnswersError(f"{s.item}: '{text.strip()}' is not an answer (keep, set:<member>, skip or empty).")


def accept_certain(suspects) -> dict[str, Answer]:
    """``--accept-certain``: the pre-selected answer of every "certain" suspect, as an explicit answer.  Method
    parameter defaults are never certain, so they are never answered here."""
    return {s.item: Answer(SET, s.suggestion[4:]) for s in suspects
            if s.certain and s.suggestion and s.suggestion.startswith("set:")}


def write_answers(path: str | Path, suspects, key: str, answers=None) -> None:
    """Write the answers file: one row per suspect, ``answer`` from *answers* (``{item: Answer}``; empty when
    missing)."""
    answers = answers or {}
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        out = csv.writer(f)
        out.writerow(COLUMNS)
        for s in suspects:
            ans = answers.get(s.item)
            out.writerow([s.item, key, s.kind, s.cls, s.parameter, s.entity, s.alternative, s.current,
                          ans.text() if ans else "", s.label, s.context.text(), s.archive_note, suggestion_cell(s)])


def free_path(path: str | Path) -> Path:
    """*path*, or the first of ``<stem>-1<suffix>``, ``-2``, … that does not exist (never overwrite)."""
    path = Path(path)
    n = 0
    while (p := path if n == 0 else path.with_name(f"{path.stem}-{n}{path.suffix}")).exists():
        n += 1
    return p


def _same_number(x: str, y: str) -> bool:
    try:
        a, b = (float(v.strip().replace(",", ".")) for v in (x, y))
    except ValueError:
        return False
    return math.isfinite(a) and a == b


@dataclass(frozen=True)
class ReadAnswers:
    answers: dict[str, Answer]
    stale: tuple[tuple[str, str], ...]  # (item, why)
    warnings: tuple[str, ...]


def read_answers(path: str | Path, a: vr.Analysis, suspects) -> ReadAnswers:
    """Read and check an answers file against the analysed snapshot's *suspects* (module docstring).  Raises
    :class:`AnswersError` for a file that cannot be used (encoding, columns, fingerprint, unknown or repeated item,
    an invalid answer)."""
    raw = Path(path).read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise AnswersError(NOT_UTF8.format(path=path)) from None
    header = text.splitlines()[0] if text else ""
    names = {d: next(csv.reader([header], delimiter=d), []) for d in (",", ";")}
    delim = next((d for d, cols in names.items() if "item" in cols), None)
    if delim is None:
        raise AnswersError(f"{path} has no 'item' column: it is not a value-list answers file.")
    if missing := [c for c in COLUMNS[:9] if c not in names[delim]]:
        raise AnswersError(f"{path} lacks the column(s) {', '.join(missing)}.")
    by_item = {s.item: s for s in suspects}
    key, allowed = file_key(a), choices(a, suspects)
    answers, stale, warnings, seen, bad = {}, [], [], set(), []
    for row in csv.DictReader(io.StringIO(text, newline=""), delimiter=delim):
        cells = {k: (v or "") for k, v in row.items() if k is not None}
        if not any(v.strip() for v in cells.values()):
            continue  # an empty line Excel left
        item = cells["item"].strip()
        if cells["file_key"].strip() != key:
            raise AnswersError(f"{path} was made for another copy of the database (its key "
                               f"'{cells['file_key'].strip()}' is not this file's '{key}'): write a new one with "
                               "--dry-run --write-answers.")
        if item in seen:
            raise AnswersError(f"{path}: '{item}' appears twice.")
        seen.add(item)
        s = by_item.get(item)
        if s is None and item.startswith("def:"):
            warnings.append(f"{item}: {NOT_ASKED}")
            continue
        if s is None:
            raise AnswersError(f"{path}: '{item}' is not an item of this database.")
        now = {"kind": s.kind, "class": s.cls, "parameter": s.parameter, "current": s.current}
        changed = [c for c in _STRICT if cells[c] != now[c]]
        for col, value in (("entity", s.entity), ("alternative", s.alternative)):
            if cells[col] == value:
                continue
            if cells[col].strip() == value or _same_number(cells[col], value):
                warnings.append(f"{item}: {col} '{cells[col]}' read as '{value}' (changed by a spreadsheet)")
            else:
                changed.append(col)
        if changed:
            stale.append((item, "changed since the file was written: " + ", ".join(
                f"{c} '{cells[c]}' is now '{now.get(c, getattr(s, c, ''))}'" for c in changed)))
            continue
        try:
            ans = check_answer(s, cells["answer"], allowed[item])
        except AnswersError as exc:
            bad.append(str(exc))
            continue
        if ans is not None:
            answers[item] = ans
    if bad:
        raise AnswersError(f"{path}: " + " ".join(bad))
    return ReadAnswers(answers, tuple(stale), tuple(warnings))


@dataclass(frozen=True)
class Decision:
    suspect: vs.Suspect
    answer: Answer | None  # None: no answer (empty, missing or stale); the write leaves it as it is

    @property
    def action(self) -> str:
        return self.answer.action if self.answer else SKIP


@dataclass(frozen=True)
class Plan:
    """What a run writes.  *decisions* has one entry per suspect, in suspect order; *restore* the members the write
    adds to R's list; *record*: the repair record is due."""

    key: str
    restore: tuple[str, ...]
    decisions: tuple[Decision, ...]
    stale: tuple[tuple[str, str], ...]
    warnings: tuple[str, ...]
    record: bool
    #: The record is the user's confirmation of the W-0490 checklist (``--checked-by-hand``).
    checked_by_hand: bool = False

    @property
    def answers(self) -> dict[str, Answer]:
        """The explicit answers (for the applied-answers CSV)."""
        return {d.suspect.item: d.answer for d in self.decisions if d.answer}

    @property
    def sets(self) -> tuple[Decision, ...]:
        """The ``set:`` decisions the write applies."""
        return tuple(d for d in self.decisions if d.action == SET)

    def counts(self) -> dict[str, int]:
        """``set`` / ``kept``, for the record."""
        return {"set": len(self.sets), "kept": sum(d.action == KEEP for d in self.decisions)}


def make_plan(a: vr.Analysis, suspects, answers, *, stale=(), warnings=(), key: str | None = None,
              checked_by_hand: bool = False) -> Plan:
    """The plan for the analysed snapshot from the explicit *answers* (``{item: Answer}``, from the prompt,
    :func:`accept_certain` or :func:`read_answers`; a suggestion is never one).  Each answer is checked again
    (:class:`AnswersError`).  *checked_by_hand*: the user confirmed the W-0490 checklist for an ``unclear`` file
    (:func:`~value_list_repair.by_hand_refusal` must give ``""``); the write then changes nothing and only records."""
    if checked_by_hand and (why := vr.by_hand_refusal(a)):
        raise AnswersError(why)
    if a.state == vr.UNCLEAR and not checked_by_hand:
        raise AnswersError("The state is unclear: nothing can be written (use the checklist).")
    by_item = {s.item: s for s in suspects}
    if unknown := sorted(set(answers) - set(by_item)):
        raise AnswersError(f"Not an item of this database: {', '.join(unknown)}.")
    allowed = choices(a, suspects)
    stale_items = {item for item, _ in stale}
    decisions, warnings = [], list(warnings)
    for s in suspects:
        ans = None if s.item in stale_items else answers.get(s.item)
        if ans is not None:  # check again: a prompt or a caller may pass any answer
            ans = check_answer(s, ans.text(), allowed[s.item])
            if ans.action == SET and ans.member == s.current:  # nothing to write: the same as keep
                ans = Answer(KEEP)
                warnings.append(f"{s.item}: set:{s.current} is what it reads already; counted as keep")
        decisions.append(Decision(s, ans))

    record = a.finding is not None and (checked_by_hand or a.state in (
        vr.HIT, vr.HIT_UNANCHORED, vr.RENAMED_BACK, vr.NOT_HIT)) and all(d.action in (KEEP, SET) for d in decisions)
    return Plan(key if key is not None else file_key(a), () if checked_by_hand else a.restore, tuple(decisions),
                tuple(stale), tuple(warnings), record, checked_by_hand)
