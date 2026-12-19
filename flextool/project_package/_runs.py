"""The result runs of a project: listing them (size, staleness, state), their axis bounds, and the run record
without this computer's paths and names."""
from __future__ import annotations

import json
import re
import socket
from pathlib import Path


from flextool.project_package._common import (
    AXIS_BOUNDS_NAME,
    INPUT_DIR,
    RESULTS_DIR,
    RunInfo,
    _folder_bytes,
    _load_settings,
)


def _source_file_of_run(project_dir: Path, run: str, settings: dict) -> Path | None:
    """The input file in the project (as it would be shipped) that the run *run* was made from."""
    from flextool.gui.scenario_key import LEGACY_SOURCE_NUMBER, resolve_source_number

    owners = {str(k): int(v) for k, v in (settings.get("bare_output_owners") or {}).items()}
    number, _scenario = resolve_source_number(run, owners)
    if number == LEGACY_SOURCE_NUMBER:
        return None
    record = (settings.get("source_registry") or {}).get(str(number)) or {}
    rel = record.get("path") if isinstance(record, dict) else None
    if not rel:
        names = {v: k for k, v in (settings.get("input_source_numbers") or {}).items()}
        name = names.get(number)
        if name is None:
            return None
        external = (settings.get("external_refs") or {}).get(name)
        rel = external or f"{INPUT_DIR}/{name}"
    return (project_dir / rel).resolve()


def _run_is_stale(project_dir: Path, run: str, settings: dict) -> bool | None:
    """Whether the input file of *run* changed after the run read it (``None`` when it cannot be told)."""
    from flextool.run_record import parse_iso

    status_path = project_dir / RESULTS_DIR / run / "_run_status.json"
    try:
        status = json.loads(status_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    recorded = status.get("input") if isinstance(status, dict) else None
    if not isinstance(recorded, dict):
        return None
    source = _source_file_of_run(project_dir, run, settings)
    if source is None or not source.is_file():
        return None
    then = recorded.get("source_file_mtime") if recorded.get("source_file") else recorded.get("db_mtime")
    stamp = parse_iso(then)
    if stamp is None:
        return None
    return int(source.stat().st_mtime) > int(stamp.timestamp())


def _run_state(folder: Path) -> str | None:
    """The state of the run record in *folder*: a ``running`` record is checked against its process and
    heartbeat (``running``, ``unknown`` or ``abandoned``)."""
    from flextool.run_record import effective_state, read_status_file

    return effective_state(read_status_file(folder))


def list_runs(project_dir: str | Path) -> list[RunInfo]:
    """The result runs of a project: the folders of ``output_parquet`` (not ``_*``), with size, staleness and the
    state of their run record."""
    project_dir = Path(project_dir)
    base = project_dir / RESULTS_DIR
    if not base.is_dir():
        return []
    settings = _load_settings(project_dir)
    runs = []
    for entry in sorted(base.iterdir(), key=lambda p: p.name):
        if not entry.is_dir() or entry.name.startswith(("_", ".")):
            continue
        runs.append(RunInfo(entry.name, _folder_bytes(entry), _run_is_stale(project_dir, entry.name, settings),
                            _run_state(entry)))
    return runs


def active_run_message(names: list[str]) -> str:
    """What to say about ticked runs that are still being written."""
    return (f"These runs are still being written (or their process ended less than 10 minutes ago without "
            f"finishing the run record): {', '.join(names)}. Wait for them to finish, or leave them out.")


def axis_bounds_for_runs(project_dir: str | Path, runs: list[str]) -> bytes | None:
    """``output_parquet/_axis_bounds.json`` cut to *runs*, as the bytes to package (``None``: nothing to ship)."""
    from flextool.plot_outputs.shared_manifest import filter_manifest_to_scenarios, load_axis_bounds_manifest

    if not runs or not (Path(project_dir) / RESULTS_DIR / AXIS_BOUNDS_NAME).is_file():
        return None
    loaded = load_axis_bounds_manifest(Path(project_dir))
    kept = filter_manifest_to_scenarios(loaded, runs) if isinstance(loaded, dict) else {}
    if not kept:
        return None
    return json.dumps(kept, indent=2, sort_keys=True).encode("utf-8")


def _path_replacements(project_dir: Path) -> list[tuple[str, str]]:
    """``(text, placeholder)`` pairs for :func:`scrub_run_status`, longest first."""
    pairs: list[tuple[str, str]] = []
    for text in {str(project_dir), project_dir.as_posix()}:
        pairs.append((text, "<project>"))
    try:
        home = Path.home()
    except (KeyError, RuntimeError):
        home = None
    if home is not None and len(str(home)) > 1:
        for text in {str(home), home.as_posix()}:
            pairs.append((text, "~"))
    return sorted(pairs, key=lambda pair: -len(pair[0]))


#: An absolute folder part of a path (POSIX or Windows) that is not the project or the home folder.  A path may
#: follow ``:`` or ``;`` (the second folder of a ``FLEXTOOL_SOLVER_CONFIG_DIR`` value); a URL's ``://`` is not one.
#: A folder name may hold one space (``D:\My Data\``): the word after the space ends at the next ``/`` or ``\``
#: and holds no comma, semicolon, bracket or ``=``, and the word before it does not end at a comma or semicolon.  So
#: text after a path is kept (``from /home/u/proj, wrote and/or copied``, ``in /usr/lib/python3.11 module
#: foo/bar.py``).  A folder name with two or more spaces is kept, with what follows it; the folders above it are
#: removed.  A folder name ends at ``;`` as it does at ``:``: each is the separator of a folder list (Windows
#: and POSIX), so the folders of a joined value are removed one by one, never merged into one.
_DIR_WORD = r"[^\s/\\\"'<>|:;*?]+"
_DIR_NAME = rf"{_DIR_WORD}(?:(?<![,;]) [^\s/\\\"'<>|:*?,;()=]+(?=[/\\]))?"
_ABS_DIR = re.compile(
    rf"(?<![\w./~>\\-])(?:(?:/{_DIR_NAME})+/|[A-Za-z]:[\\/](?:{_DIR_NAME}[\\/])*)"
    # A network share (``\\server\share\``, ``//server/share/``) or a long-path prefix (``\\?\C:\``,
    # ``\\?\UNC\server\``); a URL's ``://`` is not one.
    rf"|(?<![\w.:/~>\\-])[\\/]{{2}}(?:[?.][\\/][A-Za-z]:[\\/](?:{_DIR_NAME}[\\/])*"
    rf"|(?:[?.][\\/])?(?:{_DIR_NAME}[\\/])+)"
    # The folders of a file URL (``sqlite:////home/u/x.sqlite``, ``file:///home/u/x``); a web address has none.
    rf"|(?<=://)/?(?:/{_DIR_NAME})+/")
#: Keys of a run record that name this computer or its user.
_PERSONAL_KEYS = frozenset({"host", "hostname", "user", "username"})


def scrub_run_status(status: object, project_dir: Path) -> object:
    """A copy of the run record *status* without this computer's paths, user name and host name.

    The project folder becomes ``<project>``, the home folder ``~``, other absolute folders ``<path>/`` (the file
    name stays), the host and user name ``<host>`` / ``<user>``, and ``host`` / ``user`` fields ``None``.  The times
    and the verdict, which the GUI and the assistant read, are kept.  A solver wrapper's arguments (item 240 B2:
    they may name a licence queue or carry a token) are replaced by their count; its program stays, scrubbed.
    """
    pairs = _path_replacements(project_dir)
    words = []
    try:
        host = socket.gethostname()
    except OSError:
        host = ""
    if len(host) >= 3:
        words.append((re.compile(rf"\b{re.escape(host)}\b", re.IGNORECASE), "<host>"))
    try:
        import getpass

        user = getpass.getuser()
    except Exception:  # noqa: BLE001 — no user name (a container): nothing to remove
        user = ""
    if len(user) >= 3:
        words.append((re.compile(rf"\b{re.escape(user)}\b"), "<user>"))

    def text(value: str) -> str:
        for old, new in pairs:
            value = value.replace(old, new)
        value = _ABS_DIR.sub(lambda m: "<path>" + m.group(0)[-1], value)
        for pattern, new in words:
            value = pattern.sub(new, value)
        return value

    def walk(value: object) -> object:
        if isinstance(value, dict):
            return {k: (None if str(k).lower() in _PERSONAL_KEYS else walk(v)) for k, v in value.items()}
        if isinstance(value, list):
            return [walk(v) for v in value]
        if isinstance(value, str):
            return text(value)
        return value

    scrubbed = walk(status)
    wrappers = scrubbed.get("solver_wrappers") if isinstance(scrubbed, dict) else None
    if isinstance(wrappers, dict):
        for solver, entry in list(wrappers.items()):
            argv = entry.get("argv") if isinstance(entry, dict) else None
            if isinstance(argv, list):
                wrappers[solver] = {**entry, "argv": argv[:1], "arguments_left_out": len(argv[1:])}
    return scrubbed

