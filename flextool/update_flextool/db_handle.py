"""Open a Spine database and release its file when done.

``with DatabaseMapping(url) as db`` closes only the session: the engine's
pooled connection keeps the SQLite file open until ``close()`` disposes it
(or the garbage collector happens to).  On Windows an open file cannot be
deleted or replaced, so a temporary folder holding the database cannot be
removed.  :func:`open_database_mapping` closes the engine on exit.

``DatabaseMapping(url)`` of a file that is no readable Spine database raises after it has connected, without
closing its engine: :func:`database_mapping` closes it before it hands the error on, so an unreadable file is not
left open either.

Every FlexTool site opens a database through :func:`database_mapping` (or
:func:`open_database_mapping`): a ``sqlite:///<path>`` string is turned into a
SQLAlchemy URL object first (:func:`flextool.sqlite_url.to_sqlalchemy_url`),
so a path holding ``%`` or ``#`` opens with every spinedb-api version.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from urllib.parse import urlencode

from spinedb_api import DatabaseMapping, SpineDBAPIError
from spinedb_api.filters.alternative_filter import ALTERNATIVE_FILTER_TYPE
from spinedb_api.filters.scenario_filter import SCENARIO_FILTER_TYPE
from spinedb_api.filters.tools import FILTER_IDENTIFIER, apply_filter_stack, load_filters, pop_filter_configs
from sqlalchemy.engine import URL, Engine

from flextool.sqlite_url import (
    SQLITE_PREFIX,
    read_only_sqlite_url_string,
    sqlite_file_path,
    sqlite_url,
    to_sqlalchemy_url,
)


#: The Spine filters that choose the data of a scenario or of some alternatives; the others rename or change values.
_SELECTION_FILTERS = frozenset((SCENARIO_FILTER_TYPE, ALTERNATIVE_FILTER_TYPE))


def _split_filter_query(url: str | os.PathLike[str] | URL) -> tuple[str | URL, list]:
    """*url* as :func:`~flextool.sqlite_url.to_sqlalchemy_url` reads it, without the Spine filter query of a
    ``sqlite:///`` string, and the filter configurations of that query."""
    target = to_sqlalchemy_url(url)
    if not (isinstance(url, str) and isinstance(target, URL) and FILTER_IDENTIFIER in target.query):
        return target, []
    values = target.query[FILTER_IDENTIFIER]
    values = [values] if isinstance(values, str) else list(values)
    # spinedb-api parses the filter values (a config file path, or a ``cfg:`` shorthand) of a string only.
    configs, _ = pop_filter_configs(SQLITE_PREFIX + "x?" + urlencode([(FILTER_IDENTIFIER, value) for value in values]))
    return target.difference_update_query([FILTER_IDENTIFIER]), configs


def apply_selection_filters(db: DatabaseMapping, url: str | os.PathLike[str] | URL) -> None:
    """Apply the scenario and alternative filters in the query of *url* to *db*, opened from it with
    ``selection_filters=False``."""
    _, configs = _split_filter_query(url)
    apply_filter_stack(db, [f for f in load_filters(configs) if f["type"] in _SELECTION_FILTERS])


def database_mapping(url: str | os.PathLike[str] | URL, *, selection_filters: bool = True, **kwargs) -> DatabaseMapping:
    """``DatabaseMapping(url, **kwargs)`` with a ``sqlite:///`` string *url* read as a file path as it is
    (:func:`~flextool.sqlite_url.to_sqlalchemy_url`).

    A Spine filter query of such a string (``?spinedbfilter=...``, e.g. from Spine Toolbox) is taken off the
    URL and its filters applied to the opened mapping, as ``DatabaseMapping`` does for a string
    (``apply_filters=False`` skips them).  With *selection_filters* False its scenario and alternative filters are
    left out: the mapping holds the whole database until :func:`apply_selection_filters`."""
    target, configs = _split_filter_query(url)
    apply_filters = kwargs.get("apply_filters", True)
    _refuse_missing_or_empty_sqlite_file(target, create=bool(kwargs.get("create", False)))
    try:
        db = DatabaseMapping(target, **kwargs)
    except BaseException as exc:
        _close_engines_of_failed_open(exc)
        raise
    if configs and apply_filters:
        try:
            apply_filter_stack(db, [f for f in load_filters(configs)
                                    if selection_filters or f["type"] not in _SELECTION_FILTERS])
        except BaseException:
            db.close()
            raise
    return db


def url_filters(url: str | os.PathLike[str]) -> list[dict]:
    """The filters of the Spine filter query of *url* (``?spinedbfilter=...``), as their configurations; the
    database is not opened."""
    target, configs = _split_filter_query(url)
    if isinstance(target, str) and "://" in target:     # a database server: spinedb-api reads such a URL itself
        configs, _ = pop_filter_configs(target)
    return load_filters(configs)


@contextmanager
def open_read_only(url: str | os.PathLike[str]) -> Iterator[DatabaseMapping]:
    """:func:`open_database_mapping` for reading the whole database: a SQLite file (its path or URL) is
    opened read-only, and the filters of the URL are left out (:func:`url_filters` gives them)."""
    target, _ = _split_filter_query(url)
    path = sqlite_file_path(url)
    if path is not None:
        _refuse_missing_or_empty_sqlite_file(sqlite_url(path), create=False)
        target = read_only_sqlite_url_string(path)
    with open_database_mapping(target, apply_filters=False) as db:
        yield db


def _refuse_missing_or_empty_sqlite_file(target: str | URL, *, create: bool) -> None:
    """Raise :class:`SpineDBAPIError` for a SQLite file that does not exist or is empty when *create* is false.

    ``DatabaseMapping`` would write to it before it finds no Spine database there: connecting creates an empty file
    at the path, and the transaction of its revision check turns an empty file into an empty SQLite database."""
    if create or not isinstance(target, URL) or target.drivername != "sqlite":
        return
    database = target.database
    if not database or database == ":memory:" or database.startswith("file:"):
        return
    if not os.path.exists(database):
        raise SpineDBAPIError(f"Could not open '{database}': the database file does not exist.")
    if os.path.getsize(database) == 0:
        raise SpineDBAPIError(f"Could not open '{database}': the database file is empty.")


def _close_engines_of_failed_open(exc: BaseException) -> None:
    """Close the engine that a failed ``DatabaseMapping(...)`` leaves connected.

    The constructor raises, so nobody is handed the engine: it is only a local variable of the spinedb-api functions
    *exc* came through.  A garbage collection would close it too, but only once *exc* is forgotten, and in the
    window's worker threads it could finalise objects of the window from the wrong thread."""
    tb = exc.__traceback__
    while tb is not None:
        for value in list(tb.tb_frame.f_locals.values()):
            if isinstance(value, DatabaseMapping):          # a filter that failed after the engine was made
                value = vars(value).get("_original_engine")
            if isinstance(value, Engine):
                value.dispose()
        tb = tb.tb_next


@contextmanager
def open_database_mapping(url: str | os.PathLike[str] | URL, **kwargs) -> Iterator[DatabaseMapping]:
    """:func:`database_mapping` as a context; the session and the engine are closed on exit."""
    db = database_mapping(url, **kwargs)
    try:
        with db:
            yield db
    finally:
        db.close()
