"""Where and how ``write_outputs`` writes: the write methods, output location, plot settings and results-database
URL resolved from the caller, the settings database and the fallbacks.
"""
import logging
import os

from spinedb_api import from_database, Array
from flextool.input_data._request import LONGEST_WAIT
from flextool.input_data._when_free import when_free
from flextool.update_flextool.db_handle import open_database_mapping
from flextool._yaml_file import load_yaml_file

from flextool.safe_names import describe_name, display_name_problem
from flextool.sqlite_url import is_sqlite_url, sqlite_file_path


def _parse_rename_entry(entry) -> tuple[str, bool]:
    """Parse a rename map value: ``[display_name, export_to_excel]``.

    Returns (display_name, export_to_excel).
    """
    if isinstance(entry, list) and len(entry) >= 2:
        return str(entry[0]), bool(entry[1])
    # Bare string (legacy) — treat as name with export=True
    return str(entry), True


def check_rename_names(rename_raw, config_path=None) -> None:
    """:class:`FlexToolConfigError` naming every display name of the ``rename`` section *rename_raw* (``{output:
    entry}``, :func:`_parse_rename_entry`) that cannot be a CSV file name and an Excel sheet name
    (:func:`flextool.safe_names.display_name_problem`); *config_path* names the settings file in the message."""
    bad = []
    for output, entry in (rename_raw or {}).items():
        name, _export = _parse_rename_entry(entry)
        reason = display_name_problem(name)
        if reason is not None:
            bad.append(f"{output}: {describe_name(name)} {reason}")
    if bad:
        from flextool.engine.input._solve_state import FlexToolConfigError
        where = f" of {config_path}" if config_path is not None else ""
        raise FlexToolConfigError(
            f"Display names in the 'rename' section of the output settings{where} that cannot be a file name and an "
            "Excel sheet name: " + "; ".join(bad) + ".  Change them there and run again.")


#: The default write methods of a run and of ``flextool-write-outputs`` (``flextool-run --help``, the terminal docs).
DEFAULT_WRITE_METHODS = ("plot", "parquet")

#: Names of the output configuration file that earlier FlexTools shipped under ``templates/`` (and earlier settings
#: databases still carry as ``output-config-path``): given as a relative path, they name the bundled file.
_LEGACY_CONFIG_NAMES = frozenset({"default_plots.yaml", "default_comparison_plots.yaml"})


def output_config_path(value) -> str:
    """The output configuration file (plot and output settings YAML) that *value* names, as an absolute path; the
    one naming rule of the command lines and the FlexTool window (its runs, Png settings and Result viewer).

    Unset (``None`` or empty): the bundled ``schemas/default_plots.yaml``.  A relative ``default_plots.yaml`` or
    ``default_comparison_plots.yaml``, bare or under ``templates/`` (the value earlier FlexTools wrote into settings
    databases and project settings; the comparison plots are now in ``default_plots.yaml``): the bundled file too.
    Anything else names a file of its own, relative to the working folder.  Whether it exists is the caller's
    question (:func:`resolve_output_config`).
    """
    from flextool._resources import package_data_path
    bundled = str(package_data_path("schemas/default_plots.yaml"))
    if value is None or not str(value).strip():
        return bundled
    text = str(value)
    parts = [part for part in text.replace("\\", "/").split("/") if part not in ("", ".")]
    if (not os.path.isabs(text) and parts and parts[-1] in _LEGACY_CONFIG_NAMES
            and parts[:-1] in ([], ["templates"])):
        return bundled
    return os.path.abspath(text)


def resolve_output_config(value, *, given_by: str = "given on the command line") -> str:
    """:func:`output_config_path` of *value*, which must exist: else :class:`FlexToolConfigError` naming it and
    *given_by* (where the value came from)."""
    path = output_config_path(value)
    if not os.path.isfile(path):
        from flextool.engine.input._solve_state import FlexToolConfigError
        raise FlexToolConfigError(f"The output configuration file {path} ({given_by}) does not exist.")
    return path


def _refuse_settings_server_url(results_db_url, write_methods, warn=logging.warning):
    """A results-database URL from the settings database that is not ``sqlite:`` (a database server): an error when
    the ``spinedb`` write-method runs, otherwise a warning and ``None`` (the URL is not used).  A server URL is
    taken only from the command line (``--results-db-url``); a settings database is a file that others may hand
    over, and it must not send the results to a server it names."""
    if 'spinedb' in write_methods:
        from flextool.engine.input._solve_state import FlexToolConfigError
        raise FlexToolConfigError(
            f"The settings database names the results database {results_db_url!r} (output-results-db-url), which "
            "is not a sqlite: URL. A results database server is used only from the command line: pass it with "
            "--results-db-url. In the settings database, give a sqlite: URL (a file on any drive, a network "
            "drive too) or leave output-results-db-url empty."
        )
    warn(
        "The settings database names the results database %r (output-results-db-url), which is not a sqlite: URL; "
        "it is not used (a server URL is taken only from --results-db-url).", results_db_url,
    )
    return None


def _settings_in(settings_db_url: str, lock_timeout: float) -> dict | None:
    """The values of the settings database, ``None`` when it does not have exactly one ``settings`` entity.  One that another
    program has locked is waited for *lock_timeout* seconds."""
    with open_database_mapping(settings_db_url, sqlite_timeout=lock_timeout) as settings_db:
        settings_entities = settings_db.get_entity_items(entity_class_name="settings")
        if len(settings_entities) != 1:
            return None
        settings_name = settings_entities[0]["name"]
        settings_params = {pv["parameter_definition_name"]: from_database(pv["value"], pv["type"])
                           for pv in settings_db.get_parameter_value_items(entity_class_name="settings")
                           if pv["entity_byname"] == (settings_name,)}
    logging.debug(f"Settings DB parameters: {settings_params}")
    return settings_params


def _resolve_settings(write_methods, output_config_path, active_configs, plot_rows,
                      output_location, plot_file_format, settings_db_url,
                      fallback_output_location, results_db_url=None, warn=logging.warning):
    """Resolve output settings: explicit args > settings DB > hardcoded defaults.

    *warn* (``logging.warning``-like) gets the warnings: a caller that resolves twice passes a no-op the second
    time, so each warning shows once.

    ``output-spinedb`` from the settings DB is honored on BOTH the native
    solve path and the parquet-replay path: a True flag writes the results
    SpineDB either way (the run produces it from the live solve; re-create
    rebuilds/augments it from parquet without re-solving).
    """
    db_reachable = False
    results_db_url_from_settings = False
    config_given_by = "given on the command line"
    if settings_db_url:
        if settings_db_url.startswith('sqlite:///'):
            # The file as it is after ``sqlite:///``: a drive path (``C:/a/s.sqlite``), a UNC path on a network share
            # (``//server/share/s.sqlite``, ``\\server\share\s.sqlite``) or a POSIX path.
            settings_db_path = sqlite_file_path(settings_db_url)
            db_reachable = settings_db_path is not None and settings_db_path.exists()
            if not db_reachable:
                warn("The settings database %s was not found; its output settings are not used.", settings_db_url)
        else:
            db_reachable = True  # HTTP or other remote URLs — let DatabaseMapping handle errors
    if db_reachable:
        settings_params = when_free(settings_db_url, LONGEST_WAIT, lambda seconds: _settings_in(settings_db_url, seconds))
        if settings_params is not None:
            if write_methods is None:
                method_keys = [f'output-{m}' for m in ['plot', 'parquet', 'csv', 'excel', 'spinedb']]
                if any(k in settings_params for k in method_keys):
                    write_methods = [m for m in ['plot', 'parquet', 'csv', 'excel', 'spinedb']
                                     if settings_params.get(f'output-{m}', False)]

            # CLI-supplied results_db_url wins; otherwise honor the
            # optional settings value (mirrors the write_methods
            # CLI-vs-settings precedence above).
            # A blank or None value (blanked in Toolbox rather than removed) is "not set": the default
            # ``<output_location>/results.sqlite`` is used.
            settings_results_url = settings_params.get('output-results-db-url')
            if results_db_url is None and settings_results_url is not None and str(settings_results_url).strip():
                results_db_url = str(settings_results_url)
                results_db_url_from_settings = True

            if output_config_path is None and 'output-config-path' in settings_params:
                output_config_path = str(settings_params['output-config-path'])
                config_given_by = "output-config-path of the settings database"

            if active_configs is None and 'active-output-configs' in settings_params:
                val = settings_params['active-output-configs']
                if isinstance(val, str):
                    active_configs = [val]
                elif isinstance(val, Array):
                    active_configs = list(val.values)
                else:
                    active_configs = list(val)

            if plot_rows is None:
                first = settings_params.get('plot_first_timestep')
                duration = settings_params.get('plot_duration')
                if first is not None and duration is not None:
                    plot_rows = (int(first), int(first) + int(duration))

            if output_location is None and 'output-location' in settings_params:
                output_location = str(settings_params['output-location'])

            if plot_file_format is None and 'plot-file-format' in settings_params:
                plot_file_format = str(settings_params['plot-file-format'])

    # Apply hardcoded defaults for anything still unset
    if write_methods is None:
        write_methods = list(DEFAULT_WRITE_METHODS)
    output_config_path = resolve_output_config(output_config_path, given_by=config_given_by)
    if active_configs is None:
        active_configs = ['default']
    if plot_rows is None:
        plot_rows = (0, 167)
    if output_location is None:
        output_location = fallback_output_location or ''
    if plot_file_format is None:
        plot_file_format = 'png'
    if results_db_url_from_settings and not is_sqlite_url(results_db_url):
        results_db_url = _refuse_settings_server_url(results_db_url, write_methods, warn)

    return write_methods, output_config_path, active_configs, plot_rows, output_location, plot_file_format, results_db_url


def resolve_output_settings(*, write_methods, output_location, settings_db_url, fallback_output_location,
                            results_db_url=None, warn=logging.warning, output_config_path=None):
    """Where a run's outputs land and which write methods run: ``(absolute output location, write methods)``.

    When CSV or Excel is written, the ``rename`` display names of the output settings file (*output_config_path*,
    the caller's ``--output-config``, else the settings database's or the default) are checked here, before the solve
    (:func:`check_rename_names`).

    The same rule as :func:`write_outputs` (explicit argument > settings DB > default), so a caller that resolves
    once can name the output folder before the solve (the run record) and pass both values on.  A results-database
    server URL in the settings DB is refused here already (before the solve) when ``spinedb`` runs and
    *results_db_url* (the command line's) is not given.  *warn* gets the warnings (see :func:`_resolve_settings`).
    """
    write_methods, output_config_path, _, _, output_location, _, _ = _resolve_settings(
        write_methods, output_config_path, None, None, output_location, None, settings_db_url,
        fallback_output_location, results_db_url, warn,
    )
    if "csv" in write_methods or "excel" in write_methods:
        check_rename_names((load_yaml_file(output_config_path) or {}).get("rename"), output_config_path)
    return os.path.abspath(output_location), list(write_methods)
