"""The identity of a result folder and of an input source in a FlexTool project.

A project's results live in ``output_parquet/<folder>/``.  The FlexTool window names the folder of a run
``<scenario>_<source number>`` (:func:`format_subdir`), so that two input sources with a scenario of the same name
never share a folder, and the folder name alone says which source it came from.  A run started elsewhere (the
command line, Spine Toolbox, the calibrator) writes the folder its ``--output-subdir`` names, by default the bare
scenario name; with an Output-info database it records that folder there (:func:`record_run`, read back by
:func:`recorded_runs`).

Encodings
---------

* **Folder** (on disk) -- ``<scenario>_<source number>`` (e.g. ``base_2``).
* **Compound key** (settings lists) -- ``"<source number>|<scenario>"`` (:func:`format_key`); ``|`` cannot appear
  in a scenario name.  Every scenario list of the project settings holds this form; a folder written from outside
  the window (source 0) is ``0|<folder>``.  :func:`folder_key` and :func:`key_folder` convert between a folder and
  its key.
* **Source key** -- an input source is identified by its project-relative POSIX path (:func:`source_key`:
  ``input_sources/<file>`` or the external reference's path), never by its file name: an internal and an external
  file may have the same name.

Reading a folder back
---------------------

:func:`folder_source` gives ``(source number, scenario)`` of a folder.  The run record (``_run_status.json``) names
the scenario the run solved, so a folder ``<scenario>_<N>`` is source *N* and a folder named exactly after its
scenario is a bare folder (:data:`LEGACY_SOURCE_NUMBER`), whatever digits the name ends in: a bare ``base_2030``
from the command line is scenario ``base_2030``, not ``base`` of source 2030.  A folder without a record (results of
a FlexTool before run records) is read by its suffix (:func:`parse_subdir`).  Before both, the project's
``bare_output_owners`` (folders of FlexTool versions that wrote bare folders from the window) names the source of a
bare folder.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path

LEGACY_SOURCE_NUMBER = 0

#: The folder of input sources inside a project (the source key of an internal file starts with it).
INPUT_SOURCES_DIR = "input_sources"



def format_subdir(source_number: int, scenario_name: str) -> str:
    """The result folder of *scenario_name* run from input source *source_number*: ``<scenario>_<N>``."""
    return f"{scenario_name}_{source_number}"


def parse_subdir(subdir: str, recorded_scenario: str | None = None) -> tuple[int, str]:
    """``(source number, scenario)`` of the folder name *subdir*.

    *recorded_scenario* is the scenario the folder's run record names (:func:`recorded_scenario`).  With it, the
    folder is source *N* only when it is ``<recorded_scenario>_<N>``; any other folder (the bare scenario name, or
    a name given with ``--output-subdir``) is ``(LEGACY_SOURCE_NUMBER, subdir)``.  Without it (a folder from before
    run records), a trailing ``_<digits>`` is read as the source number.
    """
    if recorded_scenario is not None:
        prefix = f"{recorded_scenario}_"
        suffix = subdir[len(prefix):]
        if subdir.startswith(prefix) and suffix.isdigit():
            return int(suffix), recorded_scenario
        return LEGACY_SOURCE_NUMBER, subdir
    base, sep, suffix = subdir.rpartition("_")
    if sep and suffix.isdigit():
        return int(suffix), base
    return LEGACY_SOURCE_NUMBER, subdir


def format_key(source_number: int, scenario_name: str) -> str:
    """Return the settings-level compound key."""
    return f"{source_number}|{scenario_name}"


def parse_key(key: str) -> tuple[int, str]:
    """Split a compound key into ``(source_number, scenario_name)``."""
    prefix, sep, rest = key.partition("|")
    if sep and prefix.isdigit():
        return int(prefix), rest
    return LEGACY_SOURCE_NUMBER, key


# ---------------------------------------------------------------------------
# Folder -> (source, scenario)
# ---------------------------------------------------------------------------

def recorded_scenario(status: Mapping | None) -> str | None:
    """The scenario a run record (``_run_status.json`` as a dict) names, or ``None`` when it names none."""
    if not isinstance(status, Mapping):
        return None
    run_input = status.get("input")
    if not isinstance(run_input, Mapping):
        return None
    scenario = run_input.get("scenario")
    return scenario if isinstance(scenario, str) and scenario else None


def resolve_source_number(
    subdir: str,
    bare_output_owners: Mapping[str, int],
    recorded: str | None = None,
) -> tuple[int, str]:
    """``(source number, scenario)`` of the folder *subdir* whose run record names the scenario *recorded*.

    A ``bare_output_owners`` entry for the folder wins (folders of FlexTool versions that wrote bare folders from
    the window, including a scenario literally named ``foo_1``); otherwise :func:`parse_subdir`.
    """
    if subdir in bare_output_owners:
        return bare_output_owners[subdir], subdir
    return parse_subdir(subdir, recorded)


def folder_source(folder: Path, bare_output_owners: Mapping[str, int]) -> tuple[int, str]:
    """``(source number, scenario)`` of the result folder *folder*, read with its run record.

    See :func:`resolve_source_number`.  A record that cannot be read counts as none (the folder is then read by
    its suffix).
    """
    from flextool.run_record import read_status_file

    return resolve_source_number(folder.name, bare_output_owners, recorded_scenario(read_status_file(folder)))


def resolve_subdir_for_read(
    bare_output_owners: Mapping[str, int],
    source_number: int,
    scenario_name: str,
) -> str:
    """The folder that holds *scenario_name* of source *source_number*: the bare folder that
    ``bare_output_owners`` gives the source, a bare folder itself for :data:`LEGACY_SOURCE_NUMBER` (the window
    numbers sources from 1, so source 0 is a folder written from outside it, its "scenario" being the folder name:
    :func:`parse_subdir`), else ``<scenario>_<N>``.  The inverse of :func:`resolve_source_number`."""
    if source_number == LEGACY_SOURCE_NUMBER or bare_output_owners.get(scenario_name) == source_number:
        return scenario_name
    return format_subdir(source_number, scenario_name)


def folder_key(folder: Path, bare_output_owners: Mapping[str, int]) -> str:
    """The settings key (:func:`format_key`) of the result folder *folder*, read with its run record
    (:func:`folder_source`)."""
    return format_key(*folder_source(folder, bare_output_owners))


def key_folder(key: str, bare_output_owners: Mapping[str, int]) -> str:
    """The result folder name of the settings key *key* (:func:`resolve_subdir_for_read`).  A folder name stored by
    an earlier FlexTool (no ``|``) reads as itself."""
    return resolve_subdir_for_read(bare_output_owners, *parse_key(key))


def release_bare_owner(
    bare_output_owners: dict[str, int],
    source_number: int,
    scenario_name: str,
) -> bool:
    """Drop the ownership record if *source_number* owns ``scenario_name``.

    Returns True if a record was removed.
    """
    if bare_output_owners.get(scenario_name) == source_number:
        del bare_output_owners[scenario_name]
        return True
    return False


# ---------------------------------------------------------------------------
# Input-source identity
# ---------------------------------------------------------------------------

def source_key(name: str, external_rel_path: str | None) -> str:
    """The identity of an input source: its project-relative POSIX path (the external reference's path, else
    ``input_sources/<name>``)."""
    return external_rel_path or f"{INPUT_SOURCES_DIR}/{name}"


def source_file_of(project_dir: Path, number: int, registry_paths: Mapping[str, str],
                   input_source_numbers: Mapping[str, int]) -> Path | None:
    """The input file of source *number* in the project *project_dir*: its path in the source registry
    (``str(number) -> project-relative path``), else the key of ``input_source_numbers`` that has the number;
    ``None`` for :data:`LEGACY_SOURCE_NUMBER` or a number neither knows."""
    if number == LEGACY_SOURCE_NUMBER:
        return None
    rel = registry_paths.get(str(number))
    if not rel:
        rel = next((key for key, value in input_source_numbers.items() if value == number), None)
        if rel is None:
            return None
    return (project_dir / rel).resolve()


def _path_key(key: str, external_refs: Mapping) -> str:
    """A source key of settings; a key without ``/`` is a file name of an earlier FlexTool and becomes the external
    reference's path when one has that name, else ``input_sources/<name>``.  (An external file in the project folder
    itself keeps its key: its path is its name.)"""
    return key if "/" in key else source_key(key, external_refs.get(key))


def path_keyed_numbers(numbers: Mapping, external_refs: Mapping) -> dict[str, int]:
    """``input_source_numbers`` keyed by :func:`source_key` (earlier FlexTool versions keyed them by file name)."""
    return {_path_key(str(key), external_refs): int(number) for key, number in numbers.items()}


def path_keyed_sources(sources: Iterable, external_refs: Mapping) -> list[str]:
    """``checked_input_sources`` as :func:`source_key` keys (earlier FlexTool versions listed file names)."""
    return list(dict.fromkeys(_path_key(str(key), external_refs) for key in sources))


# ---------------------------------------------------------------------------
# The Output-info record of a run
# ---------------------------------------------------------------------------

def recorded_runs(db_map, scenario_name: str) -> dict[str, str]:
    """``{result folder: output location}`` of the runs of *scenario_name* that the Output-info database *db_map*
    records.

    A run writes the ``scenario`` entity named after its result folder under ``output_parquet/`` (its
    ``--output-subdir``, by default the scenario name) with its ``output_location`` in the alternative named after
    the scenario, so two runs of one scenario into different folders keep a record each.  The folder names are
    returned as recorded: the caller checks them (``safe_names.check_output_name``) before it uses one as a path.
    """
    return {
        item["entity_name"]: item["parsed_value"]
        for item in db_map.get_parameter_value_items(
            entity_class_name="scenario",
            parameter_definition_name="output_location",
            alternative_name=scenario_name,
        )
    }


#: The suffix of the lock file beside a local Output-info database while a run writes its record.
RECORD_LOCK_SUFFIX = ".record.lock"


def record_run(output_db_url: str, *, folder: str, scenario_name: str, output_location: str) -> None:
    """Record a finished run in the Output-info database *output_db_url* (created when missing): the ``scenario``
    entity named after its result *folder*, its ``output_location`` and ``finish_time`` in the alternative named
    after *scenario_name* (read back by :func:`recorded_runs`).

    Runs that end together write one database: for a local sqlite file the whole write (creating the file, the
    ``scenario`` class and its parameters, the commit) holds an exclusive lock on ``<db>.record.lock``, so a second
    writer opens the database after the first committed (two writers adding the class to a database that did not
    have it collided).  Raises what the database or the lock raises.
    """
    from datetime import datetime

    from spinedb_api import DateTime, to_database
    from spinedb_api.exception import NothingToCommit

    from flextool._file_lock import exclusive_file_lock
    from flextool.sqlite_url import sqlite_file_path
    from flextool.update_flextool.db_handle import database_url, open_database_mapping

    output_db_url = database_url(output_db_url)      # (Spine Toolbox gives the address of a Spine DB server)
    path = sqlite_file_path(output_db_url)

    def _write() -> None:
        with open_database_mapping(output_db_url, create=path is None or not path.exists()) as db:
            db.add_or_update_entity_class(name="scenario")
            db.add_or_update_parameter_definition(entity_class_name="scenario", name="output_location",
                                                  description="Full path to the working directory")
            db.add_or_update_parameter_definition(entity_class_name="scenario", name="finish_time",
                                                  description="Timestamp when the scenario run finished")
            db.add_or_update_entity(entity_class_name="scenario", name=folder)
            db.add_or_update_alternative(name=scenario_name)
            for parameter, value in (("output_location", str(output_location)),
                                     ("finish_time", DateTime(datetime.now()))):
                data, type_ = to_database(value)
                db.add_or_update_parameter_value(
                    entity_class_name="scenario", entity_byname=(folder,), parameter_definition_name=parameter,
                    alternative_name=scenario_name, value=data, type=type_)
            try:
                db.commit_session("Added/updated scenario information")
            except NothingToCommit:
                pass

    if path is None:
        _write()
        return
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    with exclusive_file_lock(path.with_name(path.name + RECORD_LOCK_SUFFIX)):
        _write()
