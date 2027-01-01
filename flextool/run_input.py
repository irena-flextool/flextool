"""The input of a run: which database, of what kind, and its name in messages.

A run, its record and its checks ask this object and not the text of an address. What the kind can do is in
:mod:`flextool.source_kinds`; the input itself is read by :func:`flextool.input_data.load_input`, which takes
:attr:`RunInput.address`.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from flextool.source_kinds import NODAL, SERVER, SQLITE, SourceKind, is_nodal_file, only_read_text
from flextool.sqlite_url import as_db_url, sqlite_file_path


def input_address(given: str | os.PathLike[str]) -> str:
    """The address of the input database that the user names with a path or a URL: a nodal-db file keeps its path, any other
    path becomes a ``sqlite:///`` URL, and a URL is taken as it is."""
    text = str(given)
    return text if "://" not in text and is_nodal_file(text) else as_db_url(text)


def refuse_nodal_file(database: str | os.PathLike[str], *, also: str = "") -> None:
    """End a command that writes to its input database, or uses what only a Spine database has, when it is given a nodal-db
    file: one sentence, then *also*, and exit code 1. Anything else, and no database, is for the command itself."""
    file = sqlite_file_path(database)
    if file is not None and is_nodal_file(file):
        raise SystemExit(only_read_text(file) + also)


@dataclass(frozen=True)
class RunInput:
    """The database that a run reads."""

    #: What ``load_input`` takes: a URL with its filters, or the path of a nodal-db file.
    address: str
    kind: SourceKind
    #: The file; ``None`` for a database on a server.
    file: Path | None

    @classmethod
    def of(cls, given: str | os.PathLike[str]) -> RunInput:
        """The input at a path or a URL, or behind the address of a Spine DB server, which is what Spine Toolbox gives
        (``DatabaseServerError`` when that does not answer). The content of a file tells its kind. One that is missing or
        cannot be read counts as a Spine database, whose reader says what is wrong with it."""
        from flextool.update_flextool.db_handle import database_url

        address = input_address(given)
        if "://" in address:
            address = database_url(address)
        file = sqlite_file_path(address)
        kind = SERVER if file is None else NODAL if is_nodal_file(file) else SQLITE
        return cls(address, kind, file)

    @property
    def shown(self) -> str:
        """The address for a message or a record: without the password of a database server."""
        from flextool.update_flextool.db_handle import shown_url

        return shown_url(self.address)

    @property
    def scenario(self) -> str | None:
        """The scenario of the first scenario filter in the address; the database is not opened."""
        from flextool.update_flextool.db_handle import scenario_names, url_filters

        if "://" not in self.address:
            return None
        return next(iter(scenario_names(url_filters(self.address))), None)
