"""Cross-scenario axis-bounds manifest for the result viewer.

Background
----------
:class:`~flextool.plot_outputs.plan.PlotPlan` records a per-scenario
``subplot_y_ranges`` list so the y-axis stays stable while the user
scrolls the time slider **within** a scenario.  Switching scenarios in
single-viewer mode loads a different plan whose y-ranges are computed
from that scenario alone, so the axis can still jump.

This module produces a side-car manifest, written once per batch run at
``<project_path>/output_parquet/_axis_bounds.json``, that stores
each scenario's per-subplot y-ranges.  The viewer takes the union at
read time, filtered to the scenarios the user has currently selected —
so checking/unchecking scenarios in the executed list naturally adjusts
the shared axis without a manifest rewrite.

Schema
------

.. code-block:: json

    {
      "plan_version": <PLAN_SCHEMA_VERSION>,
      "<result_key>": {
        "<sub_config>": {
          "<subplot_key>": {
            "<scenario_name>": [min, max],
            ...
          }
        }
      }
    }

``<subplot_key>`` (:func:`_subplot_key`) is the subplot *title*; for a part of a
split subplot (``n1_1``) also the items it shows, since another scenario, or an
edit of the order in the plot settings, can put other items in the part of that
name.  A file of another plan version is ignored without a message: its plots
could show something else under the same title.

Bar-chart plans are intentionally skipped — bars don't use time-scrolling
so cross-scenario y-axis stability isn't a concern for them.

Atomicity
---------
:meth:`ManifestAccumulator.write` serialises via a temp-file + rename so
concurrent readers (e.g. the viewer polling the file) never observe a
half-written JSON document.
"""

from __future__ import annotations

import json
import logging
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

from flextool import project_paths

if TYPE_CHECKING:
    from flextool.plot_outputs.plan import PlotPlan


logger = logging.getLogger(__name__)


# Sentinel for subplots with no title (single-subplot plans where no
# subplot levels are present).  These plans always have exactly one
# subplot, so a single sentinel per (result_key, sub_config) is safe.
_UNTITLED_KEY = "<untitled>"

#: The key beside the result keys that holds the version of the plans the ranges come from.
_VERSION_KEY = "plan_version"


def _subplot_key(plan: "PlotPlan", index: int) -> str:
    """The key of subplot *index* of *plan* in the manifest: its title, and for a part of a split subplot the items it
    shows too."""
    subplot = plan.subplots[index]
    if subplot.title is None:
        return _UNTITLED_KEY
    if subplot.title == " | ".join(subplot.values) or not any(plan.series[i] for i in subplot.series):
        return subplot.title
    return f"{subplot.title} [{', '.join(sorted(' | '.join(plan.series[i]) for i in subplot.series))}]"


class ManifestAccumulator:
    """Collects per-subplot y-axis bounds across scenarios.

    One accumulator instance lives for the entire batch run.  The caller
    invokes :meth:`add_plan` with a ``scenario_name`` so the per-scenario
    slice is recorded distinctly.  Subsequent runs of the same scenario
    replace that slice (rather than union it), making the newest
    computation authoritative for that scenario.

    The accumulator seeds from any existing on-disk manifest so that
    re-running a single scenario's batch doesn't wipe out other
    scenarios' entries.

    The target path is
    ``<project_path>/output_parquet/_axis_bounds.json``.  The
    ``output_parquet`` directory is created on :meth:`write` if missing.
    """

    def __init__(self, project_path: Path):
        self.project_path = Path(project_path)
        self._manifest_path = (
            project_paths.parquet_dir(self.project_path) / "_axis_bounds.json"
        )
        # Four-level nested dict:
        #   result_key -> sub_config -> subplot_key -> scenario_name -> [lo, hi]
        self._data: dict[str, dict[str, dict[str, dict[str, list[float]]]]] = {}
        # Scenarios this accumulator has seen during the current batch.
        # Any previously-stored entries for these scenarios are cleared on
        # first add so the new plans fully replace the old slice.
        self._replaced_scenarios: set[str] = set()
        # Seed accumulator with any bounds already on disk so re-running a
        # single scenario doesn't wipe the others' slices.
        self._load_existing()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def add_plan(
        self,
        result_key: str,
        sub_config: str,
        plan: "PlotPlan",
        scenario_name: str,
    ) -> None:
        """Record one plan's subplot_y_ranges under *scenario_name*.

        Subplot keying (:func:`_subplot_key`): we use the subplot *title*.  Rationale:

        - ``title`` is a plain string or ``None`` — directly JSON-safe.
        - When the same entity is present in two scenarios, the title is
          identical, so the reader's union picks up both ranges.
        - When one scenario drops an entity (e.g. zero-filtered), its
          subplot simply doesn't contribute — the other scenario's
          bounds still govern, which is the desired behaviour.
        - Subplot *indices* would misalign in exactly that dropped-entity
          case, so we avoid index-based keying.
        - ``None`` titles (single-subplot plans without subplot levels)
          are mapped to a single ``<untitled>`` sentinel, which is safe
          because such plans always have exactly one subplot.

        Bar-chart plans are skipped — see module docstring.

        Replacement semantics: the first call for a given
        ``scenario_name`` within this accumulator's lifetime clears any
        previously-stored entries for that scenario across *all*
        (result_key, sub_config, subplot) triples.  Subsequent calls for
        the same scenario simply add/overwrite entries for the specific
        subplots touched.  This way a re-run authoritative picture of the
        scenario doesn't leave stale subplot entries lingering from a
        previous run.
        """
        if plan.chart_type == 'bar':
            return
        if not plan.subplot_y_ranges:
            return
        if not scenario_name:
            logger.warning(
                "ManifestAccumulator.add_plan called with empty scenario_name; "
                "dropping entries for %s/%s",
                result_key, sub_config,
            )
            return

        # One range per subplot (see _time_plan).  Guard anyway to avoid silent misalignment if that ever breaks.
        ranges = plan.subplot_y_ranges
        if len(plan.subplots) != len(ranges):
            logger.warning(
                "PlotPlan %s/%s: subplots (%d) and subplot_y_ranges (%d) length mismatch — skipping",
                result_key, sub_config, len(plan.subplots), len(ranges),
            )
            return

        # On first touch of this scenario in this accumulator lifetime,
        # drop any disk-seeded entries that belong to it — the current
        # batch is now the authoritative picture of the scenario.
        if scenario_name not in self._replaced_scenarios:
            self._purge_scenario_in_memory(scenario_name)
            self._replaced_scenarios.add(scenario_name)

        result_entry = self._data.setdefault(result_key, {})
        sub_entry = result_entry.setdefault(sub_config, {})

        for i, (lo, hi) in enumerate(ranges):
            key = _subplot_key(plan, i)
            try:
                lo_f = float(lo)
                hi_f = float(hi)
            except (TypeError, ValueError):
                continue
            subplot_entry = sub_entry.setdefault(key, {})
            subplot_entry[scenario_name] = [lo_f, hi_f]

    def write(self) -> None:
        """Atomically write the accumulated manifest to disk.

        Creates the ``output_parquet`` directory if missing.  Writes to a
        temp file in the same directory, then ``os.replace``-renames it
        into place so concurrent readers never see a partial document.
        """
        if not self._data:
            # Nothing to write — don't create an empty file.
            return
        _atomic_write_manifest(self._manifest_path, self._data)

    # ------------------------------------------------------------------
    # Introspection helpers (primarily for tests)
    # ------------------------------------------------------------------

    @property
    def manifest_path(self) -> Path:
        return self._manifest_path

    @property
    def data(self) -> dict[str, dict[str, dict[str, dict[str, list[float]]]]]:
        """Read-only view of the accumulated data.  Don't mutate."""
        return self._data

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _purge_scenario_in_memory(self, scenario_name: str) -> None:
        """Drop *scenario_name*'s entries from ``self._data`` in place.

        Removes empty subplot / sub_config / result_key entries as it
        prunes.  Used when a scenario's first ``add_plan`` call arrives
        and the disk-seeded data for that scenario needs to be cleared
        before the new batch's values take its place.
        """
        for result_key in list(self._data.keys()):
            sub_map = self._data[result_key]
            for sub_config in list(sub_map.keys()):
                subplot_map = sub_map[sub_config]
                for subplot_key in list(subplot_map.keys()):
                    scen_map = subplot_map[subplot_key]
                    if scenario_name in scen_map:
                        del scen_map[scenario_name]
                    if not scen_map:
                        del subplot_map[subplot_key]
                if not subplot_map:
                    del sub_map[sub_config]
            if not sub_map:
                del self._data[result_key]

    def _load_existing(self) -> None:
        """Seed the accumulator from an on-disk manifest if present.

        Tolerant of malformed files — anything that doesn't fit the
        four-level per-scenario layout is silently dropped.  A corrupt
        previous write can't permanently break the next batch run.
        """
        loaded = load_axis_bounds_manifest(self.project_path)
        if loaded is None:
            return
        # Shape-validate as we copy in so downstream code can trust the structure.
        for rk, rk_val in loaded.items():
            if not isinstance(rk_val, dict):
                continue
            rk_entry: dict[str, dict[str, dict[str, list[float]]]] = {}
            for sc, sc_val in rk_val.items():
                if not isinstance(sc_val, dict):
                    continue
                sc_entry: dict[str, dict[str, list[float]]] = {}
                for sp, sp_val in sc_val.items():
                    if not isinstance(sp_val, dict):
                        continue
                    scen_entry: dict[str, list[float]] = {}
                    for scenario_name, bounds in sp_val.items():
                        if not isinstance(scenario_name, str) or not scenario_name:
                            continue
                        if (
                            isinstance(bounds, (list, tuple))
                            and len(bounds) == 2
                        ):
                            try:
                                scen_entry[scenario_name] = [
                                    float(bounds[0]), float(bounds[1]),
                                ]
                            except (TypeError, ValueError):
                                continue
                    if scen_entry:
                        sc_entry[str(sp)] = scen_entry
                if sc_entry:
                    rk_entry[str(sc)] = sc_entry
            if rk_entry:
                self._data[str(rk)] = rk_entry


# ---------------------------------------------------------------------------
# Reader API (used by the result viewer)
# ---------------------------------------------------------------------------

def load_axis_bounds_manifest(project_path: Path) -> dict | None:
    """Load the shared axis-bounds manifest for *project_path*.

    Returns the ranges (a nested ``dict`` by result key) or ``None`` when the
    manifest does not exist, is of another plan version, cannot be read, or is malformed.  The function
    never raises — a corrupt or missing manifest simply means "no
    cross-scenario axis data available", and the viewer falls back to the
    per-plan y-ranges.

    The expected manifest path is
    ``<project_path>/output_parquet/_axis_bounds.json``.
    """
    manifest_path = (
        project_paths.parquet_dir(project_path) / "_axis_bounds.json"
    )
    if not manifest_path.is_file():
        return None
    try:
        with open(manifest_path, "r", encoding="utf-8") as f:
            loaded = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning(
            "Ignoring unreadable shared manifest %s: %s",
            manifest_path, exc,
        )
        return None
    if not isinstance(loaded, dict):
        logger.warning(
            "Shared manifest %s is not a JSON object — ignoring",
            manifest_path,
        )
        return None
    from flextool.plot_outputs.plan import PLAN_SCHEMA_VERSION

    if loaded.pop(_VERSION_KEY, None) != PLAN_SCHEMA_VERSION:
        return None
    return loaded


def manifest_document(data: dict) -> dict:
    """The ranges *data* as they are written to the file: with the version of the plans they come from."""
    from flextool.plot_outputs.plan import PLAN_SCHEMA_VERSION

    return {_VERSION_KEY: PLAN_SCHEMA_VERSION, **data}


def apply_manifest_to_plan(
    plan: "PlotPlan",
    manifest: dict | None,
    result_key: str,
    sub_config: str,
    scenarios: set[str] | list[str] | None = None,
) -> bool:
    """Set ``plan.subplot_y_ranges`` to ranges that hold the plan's own data and that of the scenarios *scenarios* in
    *manifest*.

    Mutates *plan* in-place, and keeps its own ranges in ``plan.own_y_ranges``, so that a later call with other scenarios
    starts from them again.  Returns ``True`` when the ranges differ from before the call.  Bar-chart plans are skipped
    (matching the writer).

    *scenarios* controls which scenarios contribute to the union:

    - ``None`` — *all* scenarios present in the manifest (the
      full cross-scenario fallback).  Use this only when the caller has
      no explicit scope; in the result viewer's comparison mode the
      caller should always pass the **viewer scenarios** set so the y-axis
      stays frozen while the user toggles individual scenarios.
    - A non-empty ``set``/``list`` — only the named scenarios.
    - An empty ``set``/``list`` — none: the plan's own ranges.

    An entry of the manifest is used only for a subplot that shows the same (:func:`_subplot_key`); a subplot without one keeps
    its own range, as all do without a manifest.
    """
    if plan is None or plan.chart_type == "bar" or not plan.subplots:
        return False
    if plan.own_y_ranges is None:
        plan.own_y_ranges = [tuple(r) for r in plan.subplot_y_ranges]
    scenarios_set = None if scenarios is None else set(scenarios)
    sub_entry = (manifest or {}).get(result_key)
    title_map = sub_entry.get(sub_config) if isinstance(sub_entry, dict) else None
    ranges = list(plan.own_y_ranges)
    if isinstance(title_map, dict):
        ranges += [(0.0, 0.0)] * (len(plan.subplots) - len(ranges))     # a range for every subplot, whatever the plan has
        for i, (lo, hi) in enumerate(ranges):
            scen_map = title_map.get(_subplot_key(plan, i))
            others = _union_scenarios(scen_map, scenarios_set) if isinstance(scen_map, dict) else None
            if others is not None:
                ranges[i] = (min(lo, others[0]), max(hi, others[1]))
    changed = ranges != plan.subplot_y_ranges
    plan.subplot_y_ranges = ranges
    return changed


def _union_scenarios(
    scen_map: dict, scenarios: set[str] | None,
) -> tuple[float, float] | None:
    """Union per-scenario bounds, filtering to *scenarios*.

    Returns ``None`` when no valid bounds remain after filtering.
    """
    los: list[float] = []
    his: list[float] = []
    for scenario_name, bounds in scen_map.items():
        if scenarios is not None and scenario_name not in scenarios:
            continue
        if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
            continue
        try:
            lo = float(bounds[0])
            hi = float(bounds[1])
        except (TypeError, ValueError):
            continue
        los.append(lo)
        his.append(hi)
    if not los:
        return None
    return (min(los), max(his))


# ---------------------------------------------------------------------------
# Scenario removal helper
# ---------------------------------------------------------------------------

def filter_manifest_to_scenarios(data: dict, keep) -> dict:
    """A copy of the manifest *data* with only the scenarios (run folders) in *keep*.

    Empty subplot / sub_config / result_key entries are pruned.  Used by the project export, so a package does not carry
    the names and value ranges of runs left out of it.
    """
    keep = set(keep)
    out: dict = {}
    for result_key, sub_map in data.items():
        if not isinstance(sub_map, dict):
            continue
        for sub_config, subplot_map in sub_map.items():
            if not isinstance(subplot_map, dict):
                continue
            for subplot_key, scen_map in subplot_map.items():
                if not isinstance(scen_map, dict):
                    continue
                kept = {name: bounds for name, bounds in scen_map.items() if name in keep}
                if kept:
                    out.setdefault(result_key, {}).setdefault(sub_config, {})[subplot_key] = kept
    return out


def remove_scenario_from_manifest(
    project_path: Path, scenario_name: str,
) -> bool:
    """Strip all entries for *scenario_name* from the on-disk manifest.

    Atomically rewrites ``<project_path>/output_parquet/_axis_bounds.json``
    with the scenario's slice removed.  Empty subplot / sub_config /
    result_key entries are pruned.  Returns ``True`` if the file was
    modified (including being deleted when empty), ``False`` when the
    manifest is missing, unreadable, or already free of the scenario.

    Safe to call when the manifest doesn't exist — it just returns
    ``False``.  Intended for callers that delete a scenario's output so
    its slice doesn't continue to pull y-range data in the viewer.
    """
    if not scenario_name:
        return False
    manifest_path = (
        project_paths.parquet_dir(project_path) / "_axis_bounds.json"
    )
    if not manifest_path.is_file():
        return False

    loaded = load_axis_bounds_manifest(project_path)
    if not isinstance(loaded, dict):
        return False

    changed = False
    for result_key in list(loaded.keys()):
        sub_map = loaded.get(result_key)
        if not isinstance(sub_map, dict):
            continue
        for sub_config in list(sub_map.keys()):
            subplot_map = sub_map.get(sub_config)
            if not isinstance(subplot_map, dict):
                continue
            for subplot_key in list(subplot_map.keys()):
                scen_map = subplot_map.get(subplot_key)
                if not isinstance(scen_map, dict):
                    continue
                if scenario_name in scen_map:
                    del scen_map[scenario_name]
                    changed = True
                if not scen_map:
                    del subplot_map[subplot_key]
            if not subplot_map:
                del sub_map[sub_config]
        if not sub_map:
            del loaded[result_key]

    if not changed:
        return False

    if not loaded:
        # Nothing left — drop the file entirely.
        try:
            manifest_path.unlink()
        except OSError as exc:
            logger.warning(
                "Failed to delete now-empty manifest %s: %s",
                manifest_path, exc,
            )
            return False
        return True

    _atomic_write_manifest(manifest_path, loaded)
    return True


# ---------------------------------------------------------------------------
# Shared atomic writer
# ---------------------------------------------------------------------------

def _atomic_write_manifest(manifest_path: Path, data: dict) -> None:
    """Temp-file + rename write shared by the accumulator and remove helper."""
    parent_dir = manifest_path.parent
    try:
        parent_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        logger.warning(
            "Failed to create manifest parent directory %s: %s",
            parent_dir, exc,
        )
        return

    try:
        fd, tmp_path = tempfile.mkstemp(
            dir=str(parent_dir),
            prefix="axis_bounds_",
            suffix=".tmp",
        )
        tmp_path = Path(tmp_path)
        try:
            with open(fd, "w", encoding="utf-8") as f:
                json.dump(manifest_document(data), f, indent=2, sort_keys=True)
            tmp_path.replace(manifest_path)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise
    except Exception as exc:
        logger.warning(
            "Failed to write shared axis-bounds manifest %s: %s",
            manifest_path, exc,
        )
