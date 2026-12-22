import json
import argparse
from spinedb_api import import_data

from flextool.sqlite_url import sqlite_url
from flextool.update_flextool.db_handle import database_mapping

from flextool.update_flextool.export_database import keep_serialized_unparse
from flextool.update_flextool.extensions import (
    SCHEMA_KEY,
    add_selection_arguments,
    extension_names,
    import_sections,
    selection_from_args,
    with_dependencies,
    without_items,
    write_installed,
)


def initialize_database(json_template, database_name="new_database.sqlite", extensions=None, *, verbose=True):
    """Create the database *database_name* from the JSON template *json_template*.

    The shipped schema (a template with the ``extensions`` section) gets core and the extensions *extensions* (and
    the ones they depend on; ``None``: every extension, ``()``: core only), and its installed list.  Any other
    template (a canonical or fixture JSON, an old template) is imported as it is: its metadata carries its installed
    list, or the migration through data version 88 marks every extension installed; a selection for it is a
    ``ValueError``.  *verbose* prints the number of imports and the database made."""
    if not str(database_name).lower().endswith(".sqlite"):
        raise ValueError(f"Give the database a name with the .sqlite file extension, not {database_name!r}.")

    with open(json_template, encoding="utf-8") as json_file:
        template = json.load(json_file)
    installed = None
    if SCHEMA_KEY in template:
        try:
            installed = with_dependencies(extension_names() if extensions is None else extensions)
        except ValueError as exc:
            raise ValueError(f"{exc}; FlexTool has the extensions {', '.join(extension_names())}") from None
        template = without_items(template, installed)
    elif extensions is not None:
        raise ValueError(f"{json_template} is not FlexTool's schema: an extension selection applies only to a new "
                         "database made from schemas/spinedb_schema.json")

    # ``with`` closes only the session; ``close()`` (below) also disposes the engine, whose pooled connection
    # otherwise keeps the file open (Windows then cannot delete or replace it).
    new_db = database_mapping(sqlite_url(database_name), create=True)
    try:
        _initialize(new_db, template, database_name, installed, verbose)
    finally:
        new_db.close()


def _initialize(new_db, template, database_name, installed, verbose):
    with new_db:
        # Remove any default alternatives created by spinedb_api (e.g. 'Base')
        # so they don't conflict with the template's own alternatives.
        for alt in new_db.find_alternatives():
            try:
                new_db.remove_alternative(name=alt['name'])
            except Exception:
                pass
        # ``keep_serialized_unparse`` handles both author styles:
        #   * raw scalars (``"no_method"``, ``None``, ``5``) used by the
        #     hand-maintained ``schemas/spinedb_schema.json`` and
        #     other static templates.
        #   * ``[json_str, type_str]`` pairs emitted by ``export_database``
        #     for canonical databases that carry full parameter values.
        # The extension tags of ``spinedb_schema.json`` never go into a database.
        (num, log) = import_data(new_db, unparse_value=keep_serialized_unparse, **import_sections(template))
        if installed is not None:
            if log:  # the schema with a selection of its extensions must import cleanly
                raise ValueError(f"Creating {database_name} failed: " + "; ".join(str(e) for e in log))
            write_installed(new_db, installed)
        if verbose:
            print(str(num) + " imports made")
            print("Initialized " + database_name)
        new_db.commit_session("Initialized")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('json_filepath',help= "The filepath of the source JSON")
    parser.add_argument('db_filepath',help= "The filepath of the new database")
    add_selection_arguments(parser)
    args = parser.parse_args()
    initialize_database(args.json_filepath, args.db_filepath, extensions=selection_from_args(args))