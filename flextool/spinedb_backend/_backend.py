""":class:`SpineDBBackend` — the rows of a scenario for the input derivations.

The backend opens a :class:`spinedb_api.DatabaseMapping`, applies the scenario filter and passes the mapping's
``find_*`` calls through, without the arcs that the input derivation does not see.  The frames of the spec lists do not
come from here: they are made from the run's input (:mod:`flextool.input_derivation._input_frames`).
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from flextool.sqlite_url import sqlite_url_string

if TYPE_CHECKING:
    from flextool.engine.input._timeline_rules import TimeStructure


#: Classes with entities the input derivation does not see: the ``unit__inputNode`` arcs with
#: ``startup_input_method`` ``startup_only`` (not an arc of the model: the unit only takes start-up energy from the
#: node; the engine reads it through ``SpineDbReader.startup_arcs``).  Entities switched off by an entity alternative
#: are dropped by the scenario filter itself.
_HIDING_CLASSES: frozenset[str] = frozenset({"unit__inputNode"})


class SpineDBBackend:
    """The entities, values and definitions of a scenario.

    Opens the database and applies the scenario filter once.

    Parameters
    ----------
    db_url : str
        SpineDB URL.  Bare paths are auto-prefixed with ``sqlite:///``.
    scenario_name : str | None
        Scenario filter name.  ``None`` disables filtering (matches the
        ``write_input`` semantics: when no scenario is supplied the DB
        is consumed as-is).

    Notes
    -----
    The Backend holds an open :class:`spinedb_api.DatabaseMapping` only
    inside the ``with``-block.  Use it as a context manager:

    .. code-block:: python

        with SpineDBBackend(db_url, scenario) as backend:
            nodes = backend.find_entities(entity_class_name="node")
    """

    # Class-level defaults so ``__new__`` paths (``flextool.input_derivation.run`` bypasses ``__init__`` and
    # attaches ``_db`` / ``_api`` itself) still have every attribute.  ``_scenario_name`` defaults to ``None``
    # (unfiltered backend); callers that want a scenario filter construct via ``__init__``.
    _scenario_name: str | None = None
    _db_url: str = ""
    # Lazy cache of the hidden ``startup_only`` arc ids (:meth:`_hidden_entity_ids`).  Lifetime is tied to
    # ``_open`` / ``close`` of this Backend instance (single scenario filter).
    _hidden_entity_ids_cache: frozenset[int] | None = None

    def __init__(
        self,
        db_url: str,
        scenario_name: str | None = None,
    ) -> None:
        url = str(db_url)
        if "://" not in url:
            url = sqlite_url_string(url)
        self._db_url = url
        self._scenario_name = scenario_name
        self._db: Any | None = None
        self._open()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def _open(self) -> None:
        """Open the DB and apply the scenario filter.

        spinedb-api now requires the ``DatabaseMapping`` to be inside a
        ``with`` block before ``self.query()`` works — the underlying
        ``Session`` is only created in ``__enter__``.  Pre-v56 code
        could call ``scenario_filter_from_dict`` against a freshly
        constructed ``DatabaseMapping``; modern spinedb-api raises
        ``SpineDBAPIError("session is None; did you forget to use the
        DB map inside a 'with' block?")``.  We therefore enter the
        mapping's context here and keep it open for the lifetime of
        this Backend — :meth:`close` exits the context.  The
        ``_context_open_count`` machinery in ``DatabaseMapping`` lets
        nested call sites (e.g. ``fetch_all`` → internal ``with self``)
        re-enter without closing prematurely.
        """
        import spinedb_api as api  # late import: keeps cold-import cheap

        from flextool.spinedb_backend._time_series_maps import read_time_series_as_maps
        from flextool.update_flextool.db_handle import database_mapping

        self._api = api
        db = database_mapping(self._db_url)
        # Enter the mapping's context so ``self._session`` is created.
        # Required by ``scenario_filter_from_dict`` (which calls
        # ``db.query()`` while building the filter's subqueries) and by
        # downstream ``find_*`` calls.  Matched by :meth:`close`.
        db.__enter__()
        # Spine time series are read as time maps (before anything is read).
        read_time_series_as_maps(db)
        # No ``fetch_all`` before the filter: installing the scenario filter
        # resets the mapping's cache, so the first filtered read fetches anyway.
        if self._scenario_name:
            scen_config = api.filters.scenario_filter.scenario_filter_config(
                self._scenario_name,
            )
            api.filters.scenario_filter.scenario_filter_from_dict(db, scen_config)
        self._db = db

    def close(self) -> None:
        """Close the underlying DB connection.  Idempotent."""
        if self._db is not None:
            # Exit the mapping's context manager entered by :meth:`_open`,
            # so the Session that was created in ``__enter__`` is closed.
            try:
                self._db.__exit__(None, None, None)
            except Exception:
                pass
            try:
                self._db.connection.close()
            except Exception:
                pass
            try:
                self._db.close()
            except Exception:
                pass
            self._db = None
        self._hidden_entity_ids_cache = None

    def __enter__(self) -> "SpineDBBackend":
        if self._db is None:
            self._open()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Diagnostic properties
    # ------------------------------------------------------------------

    @property
    def db_url(self) -> str:
        return self._db_url

    @property
    def scenario_name(self) -> str | None:
        return self._scenario_name

    def __repr__(self) -> str:  # pragma: no cover - trivial
        return (
            f"SpineDBBackend(db_url={self._db_url!r}, "
            f"scenario_name={self._scenario_name!r})"
        )

    # ------------------------------------------------------------------
    # Raw EAV accessors — for input_derivation consumers
    # ------------------------------------------------------------------

    def find_entities(self, *, entity_class_name: str) -> list:
        """Return all entity rows of *entity_class_name*.

        Thin passthrough over the underlying
        :meth:`spinedb_api.DatabaseMapping.find_entities`, exposed so
        consumers in :mod:`flextool.input_derivation` (DC power flow,
        process method, commodity ladder) can perform DB-driven
        derivations without reaching past the Backend boundary.  The
        ``startup_only`` arcs of :data:`_HIDING_CLASSES` are left out.
        """
        if self._db is None:
            raise RuntimeError("SpineDBBackend is closed")
        entities = list(
            self._db.find_entities(entity_class_name=entity_class_name)
        )
        if entity_class_name in _HIDING_CLASSES:
            disabled_ids = self._hidden_entity_ids(entity_class_name)
            if disabled_ids:
                entities = [e for e in entities if e["id"] not in disabled_ids]
        return entities

    def _hidden_entity_ids(self, entity_class_name: str) -> frozenset[int]:
        """Entity IDs of *entity_class_name* the input derivation does not see: for ``unit__inputNode`` the arcs
        whose ``startup_input_method`` is ``startup_only`` under the active scenario filter (lazy-cached)."""
        if entity_class_name != "unit__inputNode":
            return frozenset()
        if self._hidden_entity_ids_cache is not None:
            return self._hidden_entity_ids_cache
        if self._db is None:
            raise RuntimeError("SpineDBBackend is closed")
        pv_rows = self._db.find_parameter_values(
            entity_class_name="unit__inputNode",
            parameter_definition_name="startup_input_method",
        )
        result = frozenset(pv["entity_id"] for pv in pv_rows
                           if pv.get("type") == "str" and pv.get("parsed_value") == "startup_only")
        self._hidden_entity_ids_cache = result
        return result

    def find_parameter_values(
        self,
        *,
        entity_class_name: str,
        parameter_definition_name: str,
    ) -> list:
        """Return all parameter-value rows for *(entity_class_name,
        parameter_definition_name)*.

        Same role as :meth:`find_entities`: a Backend-owned passthrough
        so :mod:`flextool.input_derivation` derivations don't have to
        re-implement the DB access layer.
        """
        if self._db is None:
            raise RuntimeError("SpineDBBackend is closed")
        return self._db.find_parameter_values(
            entity_class_name=entity_class_name,
            parameter_definition_name=parameter_definition_name,
        )

    def find_parameter_definitions(self, **kwargs: Any) -> list:
        """The parameter definitions matching *kwargs* (a passthrough, as :meth:`find_parameter_values`)."""
        if self._db is None:
            raise RuntimeError("SpineDBBackend is closed")
        return self._db.find_parameter_definitions(**kwargs)

    def find_list_values(self, **kwargs: Any) -> list:
        """The value-list members matching *kwargs* (a passthrough, as :meth:`find_parameter_values`)."""
        if self._db is None:
            raise RuntimeError("SpineDBBackend is closed")
        return self._db.find_list_values(**kwargs)

    @property
    def api(self):
        """Expose the underlying :mod:`spinedb_api` module.

        Several derivations need ``api.convert_map_to_table`` /
        ``api.parameter_value.from_database_to_dimension_count`` to
        flatten nested Spine maps.  Re-exposing the same module the
        Backend imported avoids a duplicate import in every derivation
        site (and keeps that import path single-sourced).
        """
        if self._db is None:
            raise RuntimeError("SpineDBBackend is closed")
        return self._api


# ---------------------------------------------------------------------------
# The time structure, for the input checks and the axis names (``engine.input._timeline_rules``)
# ---------------------------------------------------------------------------

def _name(row: Any) -> str:
    byname = row.get("entity_byname")
    return byname[0] if isinstance(byname, (tuple, list)) else str(byname)


def time_structure_from_backend(backend: Any) -> "TimeStructure":
    """The :class:`~flextool.engine.input._timeline_rules.TimeStructure` of the scenario *backend* is bound to
    (``find_entities`` / ``find_parameter_values`` of a :class:`SpineDBBackend` or a view of its rows).  A null or
    empty value and a null entry of a map are no value (``_db_reader.without_nulls``)."""
    from flextool.engine.input._db_reader import without_nulls
    from flextool.engine.input._timeline_rules import TimeStructure

    def given(entity_class: str, parameter: str) -> dict[str, tuple[str, Any]]:
        """``{entity: (stored type, value)}`` of the values that say something."""
        rows = backend.find_parameter_values(entity_class_name=entity_class, parameter_definition_name=parameter)
        found = {_name(row): (row.get("type"), without_nulls(row.get("parsed_value"))) for row in rows}
        return {entity: (kind, value) for entity, (kind, value) in found.items() if value is not None}

    def arrays(entity_class: str, parameter: str) -> dict[str, list[str]]:
        """``{entity: [value, ...]}`` of a 1-D array parameter; other shapes (2-D maps) are left out."""
        return {entity: [str(v) for v in value.values]
                for entity, (kind, value) in given(entity_class, parameter).items() if kind == "array"}

    def names(entity_class: str) -> list[str]:
        return [row["name"] for row in backend.find_entities(entity_class_name=entity_class)]

    return TimeStructure(
        period_timeset={solve: [(str(period), str(timeset)) for period, timeset in zip(value.indexes, value.values)]
                        for solve, (kind, value) in given("solve", "period_timeset").items() if kind == "map"},
        model_solves=list(arrays("model", "solves").items()),
        models=names("model"),
        solves=names("solve"),
        timesets=names("timeset"),
        timesets_with_duration=frozenset(given("timeset", "timeset_duration")),
        n_timelines=len(given("timeline", "timestep_duration")),
        invest_periods=arrays("solve", "invest_periods"),
        realized_periods=arrays("solve", "realized_periods"),
        periods_available=arrays("model", "periods_available"),
        contained_solves=frozenset(s for solves in arrays("solve", "contains_solves").values() for s in solves),
    )


__all__ = ["SpineDBBackend", "time_structure_from_backend"]
