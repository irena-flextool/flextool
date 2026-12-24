"""Reading a YAML file through libyaml, parsed once per file version.

``schemas/default_plots.yaml`` (about 100 kB) takes 0.12 s with PyYAML's pure-Python loader and 0.013 s with
``yaml.CSafeLoader`` (the same result); a run, a comparison and the result viewer each read it several times.
:func:`load_yaml_file` parses a file once per (path, file id, modification time, size) and gives every caller its own
deep copy (about 1 ms), so a caller may change what it gets.  A file replaced atomically (written to a temporary file
and renamed over it) has a new file id, so it is read again even within the modification time's resolution.
:func:`parse_yaml` parses text that is not read from a file here (a caller that keeps the file's bytes, say) with the
same loader.
"""
from __future__ import annotations

import copy
import os
import threading
from pathlib import Path
from typing import Any

import yaml

_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)  # PyYAML without libyaml: the same result, slower
_cache: dict[str, tuple[tuple[int, int, int], Any]] = {}
_lock = threading.Lock()


def load_yaml_file(path: str | os.PathLike[str]) -> Any:
    """The parsed content of the YAML file *path* (``yaml.safe_load`` semantics: ``None`` for an empty file).

    Raises ``OSError`` for a file that cannot be read and ``yaml.YAMLError`` for one that does not parse, as
    reading and ``yaml.safe_load`` would.  A file changed since its last parse (file id, modification time or size) is
    parsed again."""
    key = str(Path(path).resolve())
    stat = os.stat(key)
    version = (stat.st_ino, stat.st_mtime_ns, stat.st_size)
    with _lock:
        cached = _cache.get(key)
    if cached is None or cached[0] != version:
        with open(key, encoding="utf-8") as handle:
            data = yaml.load(handle, Loader=_LOADER)  # noqa: S506 — a safe loader
        cached = (version, data)
        with _lock:
            _cache[key] = cached
    return copy.deepcopy(cached[1])


def parse_yaml(text: str) -> Any:
    """The parsed YAML *text* (``yaml.safe_load`` semantics, through libyaml), not cached.  Raises
    ``yaml.YAMLError`` for text that does not parse."""
    return yaml.load(text, Loader=_LOADER)  # noqa: S506 — a safe loader
