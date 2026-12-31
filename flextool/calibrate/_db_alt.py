"""The calibration alternative of a scenario in the input database.

Each iteration of the calibrator gives nodes an ``energy_margin_adder`` (and the ``energy_margin_method = inflow_adder`` that
uses it) without touching the user's own alternatives: they go to an alternative of their own, ``<scenario>_adeq_calib``, on top
of the scenario's others, so that its values win.

Everything is written with :mod:`flextool.input_writer`: a step is in the database as a whole or not at all, a value replaces
the stored one as a whole, and the ranks of the other alternatives stay as they are.  The first write of a calibration clears the
node values of the alternative, so the margins of an earlier calibration do not stay on nodes that this one leaves alone.
The earlier values are kept (:func:`keep_calib_alt`), and a calibration that fails puts them back as they were stored
(:func:`restore_calib_alt`): the database holds the latest calibration that finished.

A calibration is a long run, so a database that another program is using is waited for longer than usual
(:data:`~flextool.calibrate._ending.LONG_WAIT`).
"""

from __future__ import annotations

from collections import defaultdict

from flextool.calibrate._ending import LONG_WAIT
from flextool.input_data import MapValue, MapView, load_when_free
from flextool.input_writer import (
    AddAlternative,
    AddToScenario,
    Change,
    KeptValues,
    PutBack,
    RemoveValues,
    SetValue,
    Wait,
    keep_values,
    write_input,
)
from flextool.sqlite_url import as_db_url

# Suffix appended to a scenario name to form its calibration alternative.
_CALIB_ALT_SUFFIX = "_adeq_calib"

#: The energy margin of a node: the MWh of every time step, or those for each ``(period, time)``.
Adder = float | dict[tuple[str, str], float]


def _adder_map(cells: dict[tuple[str, str], float]) -> MapValue:
    """The map ``period -> time -> number`` of the *cells*, in the order of the names, so the same margins are the same value."""
    by_period: dict[str, dict[str, float]] = defaultdict(dict)
    for (period, time), value in sorted(cells.items()):
        by_period[period][time] = float(value)
    return MapValue("period", "str", list(by_period), [
        MapValue("time", "str", list(steps), list(steps.values())) for steps in by_period.values()])


def calib_alt_name(scenario: str) -> str:
    """The name of the calibration alternative of *scenario*."""
    return f"{scenario}{_CALIB_ALT_SUFFIX}"


def write_calib_alt(url: str, scenario: str, per_node_adder: dict[str, Adder], *, clear: bool = False) -> None:
    """Give each node of *per_node_adder* its energy margin in the calibration alternative of *scenario*, in one commit.

    The alternative is made and put on top of the scenario if it is not there, also when *per_node_adder* is empty: the
    baseline is solved with the same alternatives as every later iteration.  A database that has it all already is not
    changed.  *clear* first removes the node values of the alternative (those of other classes stay): the first write of a
    calibration does so.

    Raises :class:`~flextool.input_writer.InputWriteError` when the database cannot be written, also after :data:`LONG_WAIT`
    of waiting for another program, and :class:`~flextool.input_writer.WaitStopped` for a stop during the wait; the database is
    then as it was."""
    alt = calib_alt_name(scenario)
    changes: list[Change] = [AddAlternative(alt), AddToScenario(scenario, alt)]
    if clear:
        changes.append(RemoveValues("node", alt))
    for node, adder in per_node_adder.items():
        value = _adder_map(adder) if isinstance(adder, dict) else float(adder)
        changes += [SetValue("node", (node,), "energy_margin_method", alt, "inflow_adder"),
                    SetValue("node", (node,), "energy_margin_adder", alt, value)]
    write_input(url, changes, f"Calibration of {scenario}: energy margins", wait=LONG_WAIT)


def keep_calib_alt(url: str, scenario: str, wait: float | Wait | None = None) -> KeptValues:
    """The node values of *scenario*'s calibration alternative as they are stored, for :func:`restore_calib_alt`: what a new
    calibration replaces.  Empty without the alternative.  *wait* is :data:`LONG_WAIT` when it is not given."""
    return keep_values(url, "node", calib_alt_name(scenario), wait=LONG_WAIT if wait is None else wait)


def restore_calib_alt(url: str, scenario: str, kept: KeptValues, wait: float | Wait) -> None:
    """Put the *kept* node values (:func:`keep_calib_alt`) back into *scenario*'s calibration alternative, exactly as they were
    stored; those that a failed calibration wrote go.  A database in use is waited for as *wait* says."""
    write_input(url, [PutBack(kept)], f"Calibration of {scenario} did not finish: the earlier energy margins", wait=wait)


def own_energy_margins(url: str, scenario: str) -> dict[str, str]:
    """The nodes that have an energy margin of their own under *scenario*: ``{node: what it is}``, e.g.
    ``"inflow_multiplier 1.1"``.

    A margin of its own is ``energy_margin_method = inflow_multiplier`` with a multiplier other than 1, or
    ``inflow_adder`` with an adder other than 0 (a per-period or per-time-step adder with any value other than 0).
    The calibrator reads this after clearing its own alternative, so what it finds is the user's.
    """
    wanted = ("energy_margin_method", "energy_margin_multiplier", "energy_margin_adder")
    values: dict[str, dict[str, object]] = defaultdict(dict)
    data = load_when_free(as_db_url(url), scenario, wait=LONG_WAIT, parameters=[("node", name) for name in wanted], classes=["node"])
    for name in wanted:
        for stored in data.values("node", name):
            values[stored.entity[0]][name] = stored.value
    own: dict[str, str] = {}
    for node in sorted(values):
        method = values[node].get("energy_margin_method")
        if method == "inflow_multiplier":
            multiplier = values[node].get("energy_margin_multiplier", 1.0)
            if isinstance(multiplier, (int, float)) and multiplier != 1.0:
                own[node] = f"inflow_multiplier {multiplier:g}"
        elif method == "inflow_adder":
            adder = values[node].get("energy_margin_adder", 0.0)
            if isinstance(adder, (int, float)):
                if adder != 0.0:
                    own[node] = f"inflow_adder {adder:g}"
            elif _any_nonzero(adder):
                own[node] = "inflow_adder (per period or time step)"
    return own


def _any_nonzero(value: object) -> bool:
    """Whether a (nested) map holds a number other than 0."""
    if isinstance(value, (MapValue, MapView)):
        return any(_any_nonzero(v) for v in value.values)
    return isinstance(value, (int, float)) and value != 0.0


__all__ = ["Adder", "calib_alt_name", "keep_calib_alt", "own_energy_margins", "restore_calib_alt", "write_calib_alt"]
