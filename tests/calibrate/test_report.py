"""Unit tests for the pure calibration report renderer (C2).

Construct a synthetic :class:`CalibResult` directly — no solve — and assert
that :func:`write_report` produces the two CSVs with the pinned columns, the
right rows, and deterministic order, and that :func:`format_summary` mentions
the convergence status, the final adders, and the flagged node under the
resource-capped section.
"""

from __future__ import annotations

import csv
from pathlib import Path

from flextool.calibrate._loop import CalibResult, IterRecord
from flextool.calibrate._margins_file import save_margins
from flextool.calibrate._report import (
    LONG_COLUMNS,
    LONG_FILENAME,
    SUMMARY_COLUMNS,
    SUMMARY_FILENAME,
    format_summary,
    write_report,
)


def _synthetic_result() -> CalibResult:
    """A two-iteration run: 'west' keeps shedding and is flagged capped."""
    baseline = IterRecord(
        iteration=0,
        adders={},
        residual={"west": 100.0, "east": 10.0},
        curtailment={"west": 5.0, "east": 0.0},
        penalty_total=2.0,
        penalty_by_node={"west": 1.5, "east": 0.5},
    )
    step1 = IterRecord(
        iteration=1,
        adders={"west": 50.0, "east": 5.0},
        residual={"west": 80.0, "east": 0.0},
        curtailment={"west": 40.0, "east": 0.0},
        penalty_total=1.2,
        penalty_by_node={"west": 1.2, "east": 0.0},
    )
    return CalibResult(
        iterations_run=2,
        final_adders={"west": 50.0, "east": 5.0},
        trajectory=[baseline, step1],
        guard_flagged_nodes=["west"],
    )


def test_the_report_of_a_finished_calibration_replaces_margins_that_were_not_written(tmp_path: Path):
    save_margins({"west": 2.5}, tmp_path)
    write_report(_synthetic_result(), out_dir=tmp_path)
    assert {file.name for file in tmp_path.iterdir()} == {LONG_FILENAME, SUMMARY_FILENAME}


def test_write_report_long_csv(tmp_path: Path):
    result = _synthetic_result()
    long_path, summary_path = write_report(result, out_dir=tmp_path)

    assert long_path == tmp_path / LONG_FILENAME
    assert summary_path == tmp_path / SUMMARY_FILENAME

    with long_path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))

    assert rows[0] == LONG_COLUMNS
    body = rows[1:]
    # 2 iterations x 2 nodes, ordered iterations ascending then node sorted.
    assert [(r[0], r[1]) for r in body] == [
        ("0", "east"),
        ("0", "west"),
        ("1", "east"),
        ("1", "west"),
    ]
    # Spot-check the iteration-0 west row content.
    west0 = body[1]
    assert west0[2] == "100.0"  # residual_mwh
    assert west0[3] == "0.0"  # adder_mwh (baseline snapshot)
    assert west0[4] == "5.0"  # curtailment_mwh
    assert west0[5] == "1.5"  # penalty_meur
    assert west0[6] == "True"  # flagged (west is in the final guard set)
    # east is never flagged.
    east0 = body[0]
    assert east0[6] == "False"


def test_write_report_summary_csv(tmp_path: Path):
    result = _synthetic_result()
    _, summary_path = write_report(result, out_dir=tmp_path)

    with summary_path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))

    assert rows[0] == SUMMARY_COLUMNS
    body = rows[1:]
    assert [r[0] for r in body] == ["0", "1"]

    # iteration 0: total unserved 110, penalty 2.0, both nodes shed, 1 flagged.
    assert body[0][1] == "110.0"
    assert body[0][2] == "2.0"
    assert body[0][3] == "2"  # n_shedding
    assert body[0][4] == "1"  # n_flagged (run-level count)
    # body[*][5] is solve_seconds (0.0 for synthetic records).
    assert body[0][6] == "False"  # not converged
    # iteration 1: only west sheds now.
    assert body[1][1] == "80.0"
    assert body[1][3] == "1"
    assert body[1][6] == "False"


def test_write_report_creates_out_dir(tmp_path: Path):
    nested = tmp_path / "a" / "b" / "report"
    result = _synthetic_result()
    paths = write_report(result, out_dir=nested)
    assert all(p.exists() for p in paths)


def test_format_summary_contents():
    result = _synthetic_result()
    text = format_summary(result)

    assert "NOT CONVERGED" in text
    # Final adders appear, largest (west) listed.
    assert "west" in text
    assert "east" in text
    # Resource-capped section names the flagged node.
    assert "Resource-capped" in text
    lines = text.splitlines()
    capped_idx = next(i for i, ln in enumerate(lines) if "Resource-capped" in ln)
    capped_block = "\n".join(lines[capped_idx:])
    assert "west" in capped_block
    # Baseline->final unserved figures present.
    assert "110" in text and "80" in text


def test_format_summary_converged_and_no_flags():
    baseline = IterRecord(
        iteration=0,
        adders={},
        residual={"west": 100.0},
        curtailment={"west": 0.0},
        penalty_total=1.0,
        penalty_by_node={"west": 1.0},
    )
    final = IterRecord(
        iteration=1,
        adders={"west": 40.0},
        residual={"west": 0.0},
        curtailment={"west": 0.0},
        penalty_total=0.0,
        penalty_by_node={"west": 0.0},
    )
    result = CalibResult(
        iterations_run=2,
        final_adders={"west": 40.0},
        trajectory=[baseline, final],
        guard_flagged_nodes=[],
        stop_reason="converged",
    )
    text = format_summary(result)
    assert "CONVERGED" in text and "NOT CONVERGED" not in text
    assert "UNSERVED" not in text
    # No flagged nodes -> the resource-capped section says none.
    lines = text.splitlines()
    capped_idx = next(i for i, ln in enumerate(lines) if "Resource-capped" in ln)
    assert lines[capped_idx + 1].strip() == "none"


def _stalled_result() -> CalibResult:
    """'west' went from 100 to 60 to 59 MWh (a drop of 1 of 60, below 5 %): capped, 59 MWh left."""
    records = [IterRecord(iteration=k, adders=adders, residual={"west": mwh}, curtailment={"west": 0.0},
                          penalty_total=mwh / 100, penalty_by_node={"west": mwh / 100})
               for k, (adders, mwh) in enumerate([({}, 100.0), ({"west": 40.0}, 60.0), ({"west": 64.0}, 59.0)])]
    return CalibResult(iterations_run=3, final_adders={"west": 64.0}, trajectory=records, guard_flagged_nodes=["west"],
                       stop_reason="stalled")


def test_a_stalled_run_is_converged_and_its_summary_says_what_stays_unserved():
    """The status holds both: converged, and the MWh that no margin removes, with the reason.  It is neither a run
    that needs more iterations nor one without a shortage."""
    result = _stalled_result()
    assert result.converged and result.remaining_unserved == 59.0
    lines = format_summary(result).splitlines()
    status = next(i for i, ln in enumerate(lines) if ln.startswith("Status:"))
    assert lines[status] == ("Status: CONVERGED, WITH 59.0 MWh STILL UNSERVED, after 3 solve(s) (2 adjustment "
                             "iteration(s)).")
    assert lines[status + 1] == (
        "The calibration cannot remove it: 59.0 MWh on 1 resource-capped node(s), where a larger margin did not help: "
        "they need firm capacity, imports or storage. More iterations would only repeat the last solve.")
    text = "\n".join(lines)
    assert "NOT CONVERGED" not in text and "raise --iterations" not in text
    # The node stands in the resource-capped section with its shortage.
    capped = text[text.index("Resource-capped nodes"):]
    assert "west" in capped and "59.0 MWh" in capped


def test_the_summary_csv_of_a_stalled_run_has_the_shortage_beside_converged(tmp_path: Path):
    """The last row, and only it, is converged; its total is the energy that stays unserved."""
    _, summary_path = write_report(_stalled_result(), out_dir=tmp_path)
    with summary_path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert [(r["total_unserved_mwh"], r["converged"]) for r in rows] == [
        ("100.0", "False"), ("60.0", "False"), ("59.0", "True")]


def test_a_run_that_could_place_no_margin_is_not_converged():
    """Timed sizing had no investment step for the shortage: not converged, and the summary names the other sizing."""
    result = CalibResult(iterations_run=1, final_adders={}, stop_reason="no_step_to_size", trajectory=[
        IterRecord(iteration=0, adders={}, residual={"west": 100.0}, curtailment={}, penalty_total=1.0,
                   penalty_by_node={"west": 1.0})])
    assert not result.converged
    text = format_summary(result)
    assert "NOT CONVERGED" in text and "--sizing uniform" in text
