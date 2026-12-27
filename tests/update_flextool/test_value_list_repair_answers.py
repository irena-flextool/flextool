"""The value-list repair tool's answers CSV, answer checks and plan (package P4).

Every database is a made-up copy of the schema database (``_value_list_cases``).  Oracles from the construction
(written by hand, never from the tool's output):

- ``make_hit``: R is the schema's ``not_allowed`` row, now reading ``cumulative_limits``; ``not_allowed`` is the
  member the write restores, so ``set:not_allowed`` is allowed on R's list (the only answer but skip for a default); the unit, connection and node
  ``invest_method`` defaults point to R (three default suspects, recommended ``set:not_allowed`` with the reason);
  "before" values are certain ``set:not_allowed``; "after" values have no suggestion.  The group default is
  ``not_active`` in ``group_invest_methods`` (v82), whose members (schema) hold ``not_active`` and
  ``cumulative_limits`` but not ``not_allowed``.
- ``file_key`` = ``k<end_commit>-<session date 20240919>-<max commit id>``.  The max id is read here with raw SQL.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from flextool.update_flextool import value_list_answers as va
from flextool.update_flextool import value_list_repair as vr
from flextool.update_flextool import value_list_suspects as vs
from tests.update_flextool._value_list_cases import HIT_DATE, add_commit, make_hit, sql, write_values

LATER = "2025-01-10"


def _analyse(path: Path, tmp_path: Path, name: str = "snap"):
    folder = tmp_path / name
    folder.mkdir(parents=True, exist_ok=True)
    a = vr.analyse(vr.snapshot(path, folder))
    return a, vs.suspects(a)


def _max_commit(path: Path) -> int:
    return sql(path, 'SELECT max(id) FROM "commit"')[0][0]


def _rows(path: Path, delim: str = ",") -> list[list[str]]:
    import csv

    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.reader(f, delimiter=delim))


def _save(path: Path, rows, delim: str = ",", encoding: str = "utf-8-sig") -> None:
    import csv

    with open(path, "w", encoding=encoding, newline="") as f:
        csv.writer(f, delimiter=delim).writerows(rows)


def _hit(tmp_path, schema_db_url, **kwargs):
    case = make_hit(tmp_path, schema_db_url, before=[("unit", "001", "base", "not_allowed"),
                                                     ("unit", "U3", "base", "not_allowed")],
                    after=[("unit", "U2", "base", "cumulative_limits")], **kwargs)
    a, found = _analyse(case.path, tmp_path)
    return case, a, found


def _item(found, cls: str, kind: str = vs.DEFAULT, entity: str = "") -> str:
    (s,) = [s for s in found if (s.cls, s.kind, s.entity) == (cls, kind, entity)]
    return s.item


def test_round_trip_and_a_preselection_is_no_answer(tmp_path, schema_db_url) -> None:
    case, a, found = _hit(tmp_path, schema_db_url)
    key = f"k{case.end_commit}-{HIT_DATE.replace('-', '')}-{_max_commit(a.path)}"
    assert va.file_key(a) == key
    unit, conn, node = (_item(found, c) for c in ("unit", "connection", "storage"))
    u1, u2, u3 = (_item(found, "unit", vs.VALUE, e) for e in ("001", "U2", "U3"))
    assert len(found) == 6
    # dry run: suggestions filled, every answer empty; nothing counts as answered
    dry = tmp_path / "dry.csv"
    va.write_answers(dry, found, key)
    assert dry.read_bytes().startswith(b"\xef\xbb\xbf" + ",".join(va.COLUMNS).encode())
    rows = {r[0]: dict(zip(va.COLUMNS, r)) for r in _rows(dry)[1:]}
    assert all(r["answer"] == "" and r["file_key"] == key for r in rows.values())
    assert rows[unit]["suggestion"] == f"set:not_allowed ({vs.DEFAULT_REASON})"
    assert rows[u1]["suggestion"] == "set:not_allowed" and rows[u2]["suggestion"] == ""
    assert (rows[u1]["current"], rows[u1]["entity"], rows[u1]["evidence"]) == ("cumulative_limits", "001",
                                                                               vs.CERTAIN)
    read = va.read_answers(dry, a, found)
    assert (read.answers, read.stale, read.warnings) == ({}, (), ())
    plan = va.make_plan(a, found, read.answers)
    assert (plan.record, plan.sets, plan.answers) == (False, (), {})
    assert {d.action for d in plan.decisions} == {va.SKIP} and plan.restore == ("not_allowed",)
    # --accept-certain answers the two certain values only
    assert va.accept_certain(found) == {u1: va.Answer(va.SET, "not_allowed"), u3: va.Answer(va.SET, "not_allowed")}
    # explicit answers round trip
    answers = {unit: va.Answer(va.SET, "not_allowed"), conn: va.Answer(va.SET, "not_allowed"),
               node: va.Answer(va.SKIP), u1: va.Answer(va.SET, "not_allowed"), u2: va.Answer(va.KEEP)}
    out = tmp_path / "answers.csv"
    va.write_answers(out, found, key, answers)
    read = va.read_answers(out, a, found)
    assert read.answers == answers
    assert va.make_plan(a, found, read.answers) == va.make_plan(a, found, answers)
    plan = va.make_plan(a, found, answers)
    assert sorted(d.suspect.item for d in plan.sets) == sorted([unit, conn, u1])
    assert plan.record is False  # node skipped, U3 unanswered
    assert plan.counts() == {"set": 3, "kept": 1}


def test_excel_semicolons_case_and_number_names(tmp_path, schema_db_url) -> None:
    """Finnish Excel: ``;``, ``Keep``, entity ``001`` turned into ``1`` → warning, applied.  Another entity text, or
    a changed ``current``, makes the row stale: not applied, no record."""
    _, a, found = _hit(tmp_path, schema_db_url)
    key = va.file_key(a)
    path = tmp_path / "a.csv"
    va.write_answers(path, found, key)
    rows = _rows(path)
    col = {c: i for i, c in enumerate(va.COLUMNS)}
    for r in rows[1:]:
        r[col["answer"]] = "Keep" if r[col["kind"]] == vs.VALUE else "SET:not_allowed"
        if r[col["entity"]] == "001":
            r[col["entity"]], r[col["alternative"]] = "1", " base"
            r[col["answer"]] = "SET:Not_Allowed"
    _save(path, rows + [[""] * len(va.COLUMNS)], ";")
    assert b";" in path.read_bytes().splitlines()[0]
    read = va.read_answers(path, a, found)
    u1 = _item(found, "unit", vs.VALUE, "001")
    assert read.stale == () and len(read.warnings) == 2 and all(w.startswith(u1) for w in read.warnings)
    assert read.answers[u1] == va.Answer(va.SET, "not_allowed")
    assert {v for k, v in read.answers.items() if k.startswith("pv:") and k != u1} == {va.Answer(va.KEEP)}
    assert len(read.answers) == 6
    assert va.make_plan(a, found, read.answers).record is True

    u2 = _item(found, "unit", vs.VALUE, "U2")
    for change in (("entity", "U2b"), ("current", "not_allowed")):
        bad = [list(r) for r in rows]
        for r in bad:
            if r[0] == u2:
                r[col[change[0]]] = change[1]
        _save(path, bad, ";")
        read = va.read_answers(path, a, found)
        assert [item for item, _ in read.stale] == [u2] and u2 not in read.answers
        assert va.make_plan(a, found, read.answers, stale=read.stale).record is False


def test_refused_files_and_answers(tmp_path, schema_db_url) -> None:
    case, a, found = _hit(tmp_path, schema_db_url)
    key = va.file_key(a)
    path = tmp_path / "a.csv"
    va.write_answers(path, found, key)
    rows = _rows(path)
    unit = _item(found, "unit")
    # cp1252 (Excel's plain "CSV" in Finland) with a non-ASCII name
    _save(path, rows[:1] + [[*r[:5], "Hämeenlinna", *r[6:]] for r in rows[1:]], ";", "cp1252")
    with pytest.raises(va.AnswersError, match="CSV UTF-8"):
        va.read_answers(path, a, found)
    for row, match in (([*rows[1][:1], *rows[1][1:]], "twice"), (["pv:999999", *rows[1][1:]], "not an item"),
                       ([rows[1][0], "k1-20240919-1", *rows[1][2:]], "another copy")):
        _save(path, rows + [row])
        with pytest.raises(va.AnswersError, match=match):
            va.read_answers(path, a, found)
    allowed = va.choices(a, found)[unit]
    assert allowed == ("not_allowed",)
    of_value = va.choices(a, found)[_item(found, "unit", vs.VALUE, "U2")]
    assert {"not_allowed", "cumulative_limits"} <= set(of_value) and "not_active" not in of_value
    for answer, match in (("set:not_active", "not a member"), ("set:cumulative_limits", "not a member"),
                          ("keep", "cannot be kept"), ("yes", "not an answer")):
        bad = [list(r) for r in rows]
        bad[[r[0] for r in bad].index(unit)][8] = answer
        _save(path, bad)
        with pytest.raises(va.AnswersError, match=match):
            va.read_answers(path, a, found)
    with pytest.raises(va.AnswersError, match="not a member"):
        va.make_plan(a, found, {unit: va.Answer(va.SET, "not_active")})
    with pytest.raises(va.AnswersError, match="cannot be kept"):
        va.make_plan(a, found, {unit: va.Answer(va.KEEP)})
    # a sibling copy with one more commit refuses the file written for the first one
    sibling = tmp_path / "sibling.sqlite"
    shutil.copy2(case.path, sibling)
    add_commit(sibling, "Updated", LATER)
    va.write_answers(path, found, key)
    b, found_b = _analyse(sibling, tmp_path, "snap_b")
    with pytest.raises(va.AnswersError, match="another copy"):
        va.read_answers(path, b, found_b)


def test_carried_group_value_is_checked_against_its_own_list(tmp_path, schema_db_url) -> None:
    case = make_hit(tmp_path, schema_db_url)
    write_values(case.path, [("group", "G1", "base", "cumulative_limits")])
    v77 = add_commit(case.path, "v77: schema batch", LATER)
    sql(case.path, "UPDATE parameter_value SET commit_id = ? WHERE entity_id = (SELECT id FROM entity WHERE "
                   "name = 'G1')", (v77,))
    a, found = _analyse(case.path, tmp_path)
    g1 = _item(found, "group", vs.CARRIED, "G1")
    s = next(s for s in found if s.item == g1)
    allowed = va.choices(a, found)[g1]
    assert va.check_answer(s, "set:cumulative_limits", allowed) == va.Answer(va.SET, "cumulative_limits")
    assert va.check_answer(s, "set:not_active", allowed) == va.Answer(va.SET, "not_active")
    with pytest.raises(va.AnswersError):
        va.check_answer(s, "set:not_allowed", allowed)


def test_every_default_set_gives_a_record_one_skip_none(tmp_path, schema_db_url) -> None:
    """Defaults-only hit: three default suspects.  All set → record due; one skip → none.  A file with no overwrite
    (not-hit) and no suspects → record due with no answers."""
    case = make_hit(tmp_path, schema_db_url)
    a, found = _analyse(case.path, tmp_path)
    assert [s.kind for s in found] == [vs.DEFAULT] * 3
    answers = {s.item: va.Answer(va.SET, "not_allowed") for s in found}
    plan = va.make_plan(a, found, answers)
    assert (plan.record, plan.counts()) == (True, {"set": 3, "kept": 0})
    assert va.make_plan(a, found, {**answers, found[0].item: va.Answer(va.SKIP)}).record is False
    (tmp_path / "n").mkdir()
    not_hit = make_hit(tmp_path / "n", schema_db_url, overwrite=False)
    b, none = _analyse(not_hit.path, tmp_path, "snap_n")
    assert (b.state, none) == (vr.NOT_HIT, ())
    assert va.make_plan(b, none, {}).record is True


def test_a_default_row_not_asked_gives_a_warning(tmp_path, schema_db_url) -> None:
    """S5: an answers file whose key matches, with a ``def:`` row that is no suspect of this run (``solve.solve_mode``),
    is not refused: the row gives a warning and is ignored, the other rows apply."""
    case = make_hit(tmp_path, schema_db_url)
    a, found = _analyse(case.path, tmp_path)
    path = tmp_path / "old.csv"
    va.write_answers(path, found, va.file_key(a), {s.item: va.Answer(va.SET, "not_allowed") for s in found})
    rows = _rows(path)
    (mode,) = sql(case.path, "SELECT pd.id FROM parameter_definition pd JOIN entity_class ec ON ec.id = "
                             "pd.entity_class_id WHERE ec.name = 'solve' AND pd.name = 'solve_mode'")[0]
    _save(path, rows + [[f"def:{mode}", rows[1][1], "default", "solve", "solve_mode", "", "", "", "set:single_solve"]])
    read = va.read_answers(path, a, found)
    assert set(read.answers) == {s.item for s in found}
    assert read.warnings == (f"def:{mode}: {va.NOT_ASKED}",)


def test_set_to_the_member_it_reads_is_keep(tmp_path, schema_db_url) -> None:
    """U2 (after the overwrite) reads ``cumulative_limits``; ``set:cumulative_limits`` writes
    nothing, so the plan holds it as ``keep`` (counted kept, not set) with a warning naming the item."""
    case, a, found = _hit(tmp_path, schema_db_url)
    u2 = _item(found, "unit", vs.VALUE, "U2")
    plan = va.make_plan(a, found, {u2: va.Answer(va.SET, "cumulative_limits")})
    (d,) = [d for d in plan.decisions if d.suspect.item == u2]
    assert d.answer == va.Answer(va.KEEP) and plan.sets == ()
    assert plan.counts() == {"set": 0, "kept": 1}
    assert plan.warnings == (f"{u2}: set:cumulative_limits is what it reads already; counted as keep",)
