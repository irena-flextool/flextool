"""The scenario's rows as spinedb-api gives them, for the input derivation that still reads the database (N-1 security).

:class:`SpineDBBackend` passes the mapping's ``find_*`` calls through, :func:`time_structure_from_backend` makes the time
structure of them, and :mod:`._axis_enums` the axis names.  The input checks, the other derivations and the
engine's reader take the run's input from :mod:`flextool.input_data` instead.
"""
from __future__ import annotations

from flextool.spinedb_backend._backend import SpineDBBackend, time_structure_from_backend

__all__ = ["SpineDBBackend", "time_structure_from_backend"]
