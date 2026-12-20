""":class:`FlexDataProvider` — single carrier for preprocessing artefacts.

The Provider is the single abstraction by which loaders, writers,
post-processing readers, and orchestration exchange preprocessing
artefacts.  Dict-backed: ``put(name, frame)`` stores a frame;
``get(name)`` / ``has(name)`` look it up by exact-match key.

Name conventions
----------------

* The Provider keys frames by their **parent-qualified key**
  (``"<parent>/<stem>"``).  Producers emit qualified keys
  (``"solve_data/p_flow_max"``, ``"input/timeline"``, ``"derived/..."``,
  ``"handoff/..."``) and consumers query the same form — typically via
  the typed constants in ``_provider_keys.py`` (``K.SOLVE_DATA_...``)
  or via ``_provider_io._provider_key(path)``.
* The same basename can appear under multiple parents (the canonical
  example is ``timeline.csv`` which exists in both ``input/`` and
  ``solve_data/``); each is stored under its qualified key and looked
  up by the same.
* ``get`` is an exact-match lookup against the stored key (after
  ``.csv``-suffix stripping).  A typo or unqualified key returns
  ``None`` — the Phase 0a-era bare↔qualified fallback was dropped in
  Phase 4.2-2 to give one canonical key form and one lookup path.
* ``has(name)`` returns ``True`` iff ``get(name)`` would return a
  non-``None`` frame.

Suffix handling
---------------

The Provider stores keys *without* the ``.csv`` suffix.  ``get`` /
``has`` / ``put`` accept either form — a trailing ``.csv`` is stripped
before keying.

Source tagging
--------------

``put(key, frame, *, source=None)`` accepts an optional free-form
``source`` string that is retained alongside the frame and surfaced by
:meth:`FlexDataProvider.get_source`.  The natural cascade leaves
``source`` unset; external-override writes (see
:func:`flextool.engine.preprocess._provider_translators.translate_overrides_to_provider`)
tag their entries with ``"external_override"`` so downstream audit
tooling can distinguish overridden keys from naturally-produced ones.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Iterator

import polars as pl

from flextool.engine.preprocess._dump_stamp import write_dump_stamp


def _strip_csv(name: str) -> str:
    """Drop a trailing ``.csv`` suffix if present."""
    if name.endswith(".csv"):
        return name[: -len(".csv")]
    return name


class FlexDataProvider:
    """Dict-backed carrier of preprocessing artefacts.

    Interface contract — see the handoff (Step 1 section).  This is the
    scaffolding class for the migration; subsequent steps will replace
    its consumers and eventually evolve it into the single data pathway
    of the cascade.

    The class is intentionally minimal and "dumb" — no caching beyond
    the dict, no lazy loading, no eviction, no indexing.
    """

    def __init__(self) -> None:
        self._frames: dict[str, pl.DataFrame] = {}
        # Phase 6a — opt-in source-tagging.  ``put(key, frame, source=...)``
        # records the tag here; ``get_source(key)`` looks it up.  Entries
        # with ``source=None`` (the default) are *not* added to this map
        # so the natural cascade pays zero memory overhead.
        self._sources: dict[str, str] = {}
        # Phase 4 — axis enum vocabulary + contract.  Populated by
        # ``input_derivation.run`` against the active SpineDBBackend, or
        # lazy-built by ``load_flextool`` against the workdir sqlite when
        # the cascade entry point bypasses input_derivation.  ``None``
        # means activation is off (legacy behaviour).
        self.axis_enums: "dict[str, pl.Enum] | None" = None
        self.contract: "object | None" = None

    # ------------------------------------------------------------------
    # Mutation
    # ------------------------------------------------------------------

    def put(
        self,
        name: str,
        frame: pl.DataFrame,
        *,
        source: str | None = None,
    ) -> None:
        """Store *frame* under *name*.

        *name* may be bare (``"p_flow_max"``), qualified
        (``"solve_data/p_flow_max"``), and may include the ``.csv``
        suffix in either form — the suffix is stripped before keying.

        Parameters
        ----------
        source:
            Optional free-form tag retained alongside the frame and
            surfaced via :meth:`get_source`.  ``None`` (the default)
            leaves no source entry — the natural-cascade case.  Phase 6a
            of ``specs/provider_consolidation.md`` adds this so the
            external-override layer can mark its writes with a stable
            ``"external_override"`` tag for downstream audit.
        """
        key = _strip_csv(name)
        self._frames[key] = frame
        if source is None:
            # Overwriting a previously-tagged entry with an untagged put
            # must clear the stale tag — the new frame is the new truth.
            self._sources.pop(key, None)
        else:
            self._sources[key] = source

    # ------------------------------------------------------------------
    # Lookup
    # ------------------------------------------------------------------

    def get(self, name: str) -> pl.DataFrame | None:
        """Return the frame for *name*, or ``None`` if unavailable.

        Exact match on the supplied (suffix-stripped) key.  Returns ``None`` if no candidate matches.  The Phase 0a-era
        bare↔qualified fallback was dropped in Phase 4.2-2 — callers
        must pass the canonical parent-qualified key (typically a
        ``K.*`` constant from ``_provider_keys.py`` or the result of
        ``_provider_io._provider_key(path)``).
        """
        return self._frames.get(_strip_csv(name))

    def has(self, name: str) -> bool:
        """Return ``True`` iff :meth:`get` would return a non-``None``
        frame for *name*."""
        return self.get(name) is not None

    def get_source(self, name: str) -> str | None:
        """Return the source tag recorded for *name*, or ``None``.

        Phase 6a — opt-in source-tagging.  ``None`` is returned both for
        keys that were ``put`` without a ``source`` argument and for
        keys that have never been ``put``.  This
        accessor never raises.
        """
        return self._sources.get(_strip_csv(name))

    # ------------------------------------------------------------------
    # Iteration helpers (handy for tests + future snapshot impls).
    # ------------------------------------------------------------------

    def keys(self) -> list[str]:
        return list(self._frames.keys())

    def __contains__(self, name: str) -> bool:  # pragma: no cover - trivial
        return self.has(name)

    def __iter__(self) -> Iterator[str]:  # pragma: no cover - trivial
        return iter(self._frames)

    def items(self) -> Iterable[tuple[str, pl.DataFrame]]:  # pragma: no cover
        return self._frames.items()

    # ------------------------------------------------------------------
    # Snapshot — one-way disk dumps for ``--csv-dump`` debug runs.
    # ------------------------------------------------------------------

    def snapshot_processed_inputs(self, work_folder: Path, *, stamp: bool = True) -> None:
        """Write every stored frame to ``work_folder/{name}.csv``.

        Bare-keyed frames go directly under *work_folder*; parent-qualified
        keys (``"solve_data/foo"``) materialise into subdirectories
        (``work_folder/solve_data/foo.csv``).

        With ``stamp=True`` (a CSV dump) the folder also gets the dump
        format stamp ``_dump_meta.json`` (:mod:`._dump_stamp`).  Pass
        ``stamp=False`` when the folder is not a dump (the region-input
        CLI export).
        """
        work_folder = Path(work_folder)
        work_folder.mkdir(parents=True, exist_ok=True)
        for name, frame in self._frames.items():
            target = work_folder / f"{name}.csv"
            target.parent.mkdir(parents=True, exist_ok=True)
            frame.write_csv(target)
        if stamp:
            write_dump_stamp(work_folder, writer="snapshot_processed_inputs")


__all__ = ["FlexDataProvider"]
