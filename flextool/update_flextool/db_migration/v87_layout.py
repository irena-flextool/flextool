"""The descriptions that data version 87 lays out (FlexTool 4.8.0), in the layout of
``tests/docs/test_description_layout.py``: the short convention for its ``SHORT_CLASSES`` (a summary line and bullet
lines), else a summary line, then bullet lines and paragraphs separated by blank lines.  Each one replaces, at the
end of the step, the text FlexTool 4.7 shipped as the steps 85 and 86 leave it, by text alone: a description the user
edited is kept.  The texts that steps 85 to 87 write whole are laid out where they are written."""
from __future__ import annotations

from flextool.update_flextool.db_migration.v87_layout_connections import LAYOUT as _CONNECTIONS
from flextool.update_flextool.db_migration.v87_layout_system import LAYOUT as _SYSTEM
from flextool.update_flextool.db_migration.v87_layout_units import LAYOUT as _UNITS

#: ``{(class, name): (old text, laid-out text)}``, one part module per class family (``v87_layout_units``,
#: ``v87_layout_connections``, ``v87_layout_system``).
V87_DESCRIPTION_LAYOUT: dict[tuple[str, str], tuple[str, str]] = {**_UNITS, **_CONNECTIONS, **_SYSTEM}

#: The laid-out texts: earlier steps' text edits leave them alone (``common.is_laid_out``).
LAID_OUT_TEXTS: frozenset[str] = frozenset(new for _old, new in V87_DESCRIPTION_LAYOUT.values())
