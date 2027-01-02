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

Spine Toolbox gives a tool no database URL but the address of a Spine DB server that it starts on one
(``http://127.0.0.1:50123``).  :func:`database_url` asks the server for the URL behind it; every function here does so
first, and a command that looks at the form of a URL (its file, its filters) has to.
"""

from __future__ import annotations

import os
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlencode

from spinedb_api import DatabaseMapping, SpineDBAPIError, SpineDBVersionError
from spinedb_api.filters.alternative_filter import ALTERNATIVE_FILTER_TYPE
from spinedb_api.filters.scenario_filter import SCENARIO_FILTER_TYPE, scenario_name_from_dict
from spinedb_api.filters.tools import FILTER_IDENTIFIER, apply_filter_stack, load_filters, pop_filter_configs
from spinedb_api.filters.value_transformer import VALUE_TRANSFORMER_TYPE
from spinedb_api.spine_db_client import get_db_url_from_server
from sqlalchemy.engine import URL, Engine, make_url
from sqlalchemy.exc import DatabaseError

from flextool._errors import FlexToolConfigError
from flextool.source_files import missing_text
from flextool.source_kinds import is_nodal_file, only_read_text
from flextool.sqlite_url import (
    SQLITE_PREFIX,
    is_sqlite_url,
    read_only_sqlite_url_string,
    sqlite_file_path,
    sqlite_url,
    to_sqlalchemy_url,
)
from flextool.update_flextool.left_journal import JournalLeftError, is_left_behind, take_back

#: The filters that choose among the values of a database; the others (value transformer, renamers) change its data.
_SELECTION_FILTERS = frozenset({SCENARIO_FILTER_TYPE, ALTERNATIVE_FILTER_TYPE})


class DatabaseNotOpenedError(SpineDBAPIError, FlexToolConfigError):
    """A database that cannot be opened: the file is missing, empty, damaged or of another program, or an unfinished change
    of it cannot be taken back.  The message is whole, so a command shows it without a traceback."""


class DatabaseServerError(DatabaseNotOpenedError):
    """The Spine DB server at an address does not answer."""


def database_url(url: str) -> str:
    """The URL, with its filters, of the database behind *url* when that is the address of a Spine DB server
    (``http://...``, from Spine Toolbox); any other *url* as it is.  Raises :class:`DatabaseServerError`."""
    try:
        return get_db_url_from_server(url)
    except OSError as exc:
        raise DatabaseServerError(f"The Spine database server {url} does not answer: {exc}") from exc


def shown_url(url: str) -> str:
    """*url* for a message or a record: the password of a database server is hidden."""
    return url if is_sqlite_url(url) or "://" not in url else make_url(url).render_as_string(hide_password=True)


def _split_filter_query(url: str | os.PathLike[str] | URL) -> tuple[str | URL, list]:
    """The database of *url* (:func:`database_url`) as :func:`~flextool.sqlite_url.to_sqlalchemy_url` reads it, without
    its Spine filter query, and the filter configurations of that query."""
    if isinstance(url, str):
        url = database_url(url)
    target = to_sqlalchemy_url(url)
    if isinstance(target, str) and FILTER_IDENTIFIER in target:     # no SQLite file: spinedb-api reads such a URL itself
        configs, target = pop_filter_configs(target)
        return target, configs
    if not (isinstance(url, str) and isinstance(target, URL) and FILTER_IDENTIFIER in target.query):
        return target, []
    values = target.query[FILTER_IDENTIFIER]
    values = [values] if isinstance(values, str) else list(values)
    # spinedb-api parses the filter values (a config file path, or a ``cfg:`` shorthand) of a string only.
    configs, _ = pop_filter_configs(SQLITE_PREFIX + "x?" + urlencode([(FILTER_IDENTIFIER, value) for value in values]))
    return target.difference_update_query([FILTER_IDENTIFIER]), configs


def database_mapping(url: str | os.PathLike[str] | URL, **kwargs) -> DatabaseMapping:
    """``DatabaseMapping(url, **kwargs)`` with a ``sqlite:///`` string *url* read as a file path as it is
    (:func:`~flextool.sqlite_url.to_sqlalchemy_url`).

    A Spine filter query of *url*, or of the database behind a Spine DB server, is taken off the
    URL and its filters applied to the opened mapping, as ``DatabaseMapping`` does for a string
    (``apply_filters=False`` skips them)."""
    target, configs = _split_filter_query(url)
    apply_filters = kwargs.get("apply_filters", True)
    _refuse_what_cannot_be_opened(target, create=bool(kwargs.get("create", False)))
    try:
        db = DatabaseMapping(target, **kwargs)
    except BaseException as exc:
        _close_engines_of_failed_open(exc)
        raise
    if configs and apply_filters:
        try:
            apply_filter_stack(db, load_filters(configs))
        except BaseException:
            db.close()
            raise
    return db


def url_filters(url: str | os.PathLike[str]) -> list[dict]:
    """The filters of the Spine filter query of *url* (``?spinedbfilter=...``), as their configurations; the
    database is not opened."""
    _, configs = _split_filter_query(url)
    return load_filters(configs)


def scenario_names(filters: list[dict]) -> list[str]:
    """The scenario of each scenario filter among *filters* (:func:`url_filters`)."""
    return [scenario_name_from_dict(config) for config in filters if config["type"] == SCENARIO_FILTER_TYPE]


def chooses_values(filters: list[dict]) -> bool:
    """Whether one of the *filters* (:func:`url_filters`) is a scenario or alternative filter, which
    :func:`open_read_only` leaves out."""
    return any(config["type"] in _SELECTION_FILTERS for config in filters)


@contextmanager
def open_read_only(
    url: str | os.PathLike[str], lock_timeout: float | None = None
) -> Iterator[tuple[DatabaseMapping, dict[int, list[dict]]]]:
    """:func:`open_database_mapping` for reading the whole database: a SQLite file (its path or URL) is
    opened read-only, and the scenario and alternative filters of the URL are left out (:func:`url_filters` gives
    them).  Its renamers apply to the mapping, in the order of the URL.  *lock_timeout* is how many seconds a SQLite
    file that another program has locked is waited for (``None``: as long as spinedb-api does, half an hour).

    The value transformers are for the reader to apply: the second item has their instructions by the id of the
    parameter definition.  As a filter of the mapping they fail above 500 values (each is a SELECT of its own in one
    SQL statement), and the values of all alternatives count here.

    A file that is missing, empty, damaged or no Spine database raises :class:`DatabaseNotOpenedError`, and one of another
    Spine schema ``SpineDBVersionError``, each with the path that the user knows.  An unfinished commit of a program that was
    stopped is taken back first (:mod:`flextool.update_flextool.left_journal`)."""
    if isinstance(url, str):
        url = database_url(url)
    target, configs = _split_filter_query(url)
    path = sqlite_file_path(url)
    if path is not None:
        _refuse_what_cannot_be_opened(sqlite_url(path), create=False)
        target = read_only_sqlite_url_string(path)
    options = {} if lock_timeout is None else {"sqlite_timeout": lock_timeout}
    with named_as_the_user_does(path or shown_url(str(target))), closed_after(_read_only_mapping(target, path, options)) as db:
        instructions: dict[int, list[dict]] = {}
        for config in load_filters(configs):
            if config["type"] == VALUE_TRANSFORMER_TYPE:
                for row in db.query(db.entity_parameter_definition_sq):
                    of_class = config["instructions"].get(row.entity_class_name, {})
                    instructions.setdefault(row.id, []).extend(of_class.get(row.parameter_name, ()))
            elif config["type"] not in _SELECTION_FILTERS:
                apply_filter_stack(db, [config])
        yield db, instructions


def _read_only_mapping(target: str | URL, path: Path | None, options: dict) -> DatabaseMapping:
    try:
        return database_mapping(target, **options)
    except DatabaseError as exc:
        if path is None or not is_left_behind(exc):
            raise
    try:
        take_back(path, options.get("sqlite_timeout", 30.0))
    except JournalLeftError as exc:
        raise DatabaseNotOpenedError(f"Could not open '{path}': {exc}.") from exc
    return database_mapping(target, **options)


@contextmanager
def named_as_the_user_does(name: str) -> Iterator[None]:
    """The errors of a file *name* that is no (sound) Spine database as :class:`DatabaseNotOpenedError` with that name.  Spine
    names the read-only address that it was given, and SQLite's errors no file at all.  A lock is an error of another kind."""
    try:
        yield
    except SpineDBVersionError as exc:
        raise SpineDBVersionError(name, exc.current, exc.expected, exc.upgrade_available) from exc
    except SpineDBAPIError as exc:
        if "Unable to determine db revision" not in str(exc):
            raise
        raise DatabaseNotOpenedError(f"Could not open '{name}': the file is not a database of FlexTool or Spine Toolbox.") from exc
    except DatabaseError as exc:
        if type(exc.orig) is not sqlite3.DatabaseError:         # SQLITE_NOTADB and SQLITE_CORRUPT have no class of their own
            raise
        what = ("the file is not a database of FlexTool or Spine Toolbox" if "not a database" in str(exc.orig)
                else f"the file is damaged ({exc.orig})")
        raise DatabaseNotOpenedError(f"Could not open '{name}': {what}.") from exc


def _refuse_what_cannot_be_opened(target: str | URL, *, create: bool) -> None:
    """Raise :class:`DatabaseNotOpenedError` for a nodal-db file, and for a SQLite file that does not exist or is empty
    when *create* is false.

    ``DatabaseMapping`` would write to it before it finds no Spine database there: connecting creates an empty file
    at the path, and the transaction of its revision check turns an empty file into an empty SQLite database."""
    if not isinstance(target, URL) or target.drivername != "sqlite":
        return
    database = target.database
    if not database or database == ":memory:" or database.startswith("file:"):
        return
    if is_nodal_file(database):
        raise DatabaseNotOpenedError(only_read_text(database))
    if create:
        return
    if not os.path.exists(database):
        raise DatabaseNotOpenedError(f"Could not open '{database}': " + (
            missing_text(Path(database)) if os.path.islink(database) else "the database file does not exist."))
    if os.path.getsize(database) == 0:
        raise DatabaseNotOpenedError(f"Could not open '{database}': the database file is empty.")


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
    with closed_after(database_mapping(url, **kwargs)) as db:
        yield db


@contextmanager
def closed_after(db: DatabaseMapping) -> Iterator[DatabaseMapping]:
    """The open *db*; its session and engine are closed on exit."""
    try:
        with db:
            yield db
    finally:
        db.close()
