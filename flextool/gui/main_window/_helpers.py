"""What the main window's modules share: the logger, the list glyphs and iid prefixes, the docs anchors, the answers of
shared questions, the output-button glyphs and the rescan timing of unreadable run records.
"""
from __future__ import annotations

import logging


logger = logging.getLogger(__name__)

# Tk-variable value of the Solver options dialog's "Default" entries (stored as ``None`` in ProjectSettings).
_SOLVER_DEFAULT = "default"


# Unicode checkbox characters for Treeview checkbox simulation.
# Checked = filled square U+25A0, unchecked = empty square U+25A1. Solid-vs-empty
# is the highest-contrast pair and both render large; the previous checked glyph
# U+25A3 differed from U+25A1 only by a small inner mark, so it read as "small /
# hard to tell if checked", most acutely on Windows.
CHECK_ON = "\u25a0"   # ■
CHECK_OFF = "\u25a1"  # □
STATUS_OK = "\u2713"      # ✓
STATUS_ERR = "\u2717"     # ✗
# The tooltip of a red row whose database has a message in the message list.
ERROR_ROW_TIP = "FlexTool cannot use this file. Double-click for what to do."
STATUS_EMPTY = "\u25cb"   # (no scenarios; Geometric Shapes circle — was U+2300 diameter sign)
STATUS_EDITING = "\u25b6" # open in editor (Geometric Shapes; was U+23F3)
STATUS_RETIRED = "\u2298" # ghost row: input file gone, only results remain
# Frozen sqlite (``flextool-freeze``; a snowflake, as Tk 8.6 cannot show the
# non-BMP lock emoji): at the current version and runnable, or older and not.
STATUS_FROZEN = "\u2744"
STATUS_FROZEN_OLD = "\u2744\u2717"

# Input-sources tree iid prefixes
_EXT_IID_PREFIX = "ext:"      # external reference
_GHOST_IID_PREFIX = "ghost:"  # retired source (file gone, results survive)


#: The docs section of database upgrades (the message list's ``database_upgraded`` spec has the same).
_DOCS_MIGRATION = "flextool_gui_interface.md#migration-and-frozen-databases"
#: The install troubleshooting section (a solver library that crashes).
_DOCS_TROUBLESHOOTING = "install_gui.md#troubleshooting"
#: The Execution window's section of the GUI page.
_DOCS_EXECUTION = "flextool_gui_interface.md#execution-jobs"
#: The answers of the "jobs are still running" questions.
_STOP_AND_SWITCH = (("Stop and switch", "stop"), ("Cancel", None))
_STOP_AND_CLOSE = (("Stop and close", "stop"), ("Cancel", None))
#: Spine Toolbox (the Spine DB Editor), updating FlexTool and the Excel interface.
_DOCS_TOOLBOX = "install_toolbox.md"
_DOCS_UPDATING = "install_gui.md#updating-flextool"
_DOCS_EXCEL = "excel_interface.md"
#: The answers of the "Spine Toolbox is not installed" questions.
_INSTALL_TOOLBOX = (("Open Update FlexTool", "update"), ("Open with another program", "other"), ("Cancel", None))


def _source_name_from_iid(iid: str) -> str:
    """Strip the ``ext:`` prefix used for external-reference tree iids."""
    if iid.startswith(_EXT_IID_PREFIX):
        return iid[len(_EXT_IID_PREFIX):]
    return iid


def _is_ghost_iid(iid: str) -> bool:
    """True for a retired "ghost" input-source row (no live file)."""
    return iid.startswith(_GHOST_IID_PREFIX)


# Animated spinner frames for output action progress indication
_SPINNER_FRAMES = ["\u25d0", "\u25d3", "\u25d1", "\u25d2"]  # rotating circle (Geometric Shapes; render on Windows Tk, unlike the old U+29D6/7 hourglasses)

# Glyphs for the File-outputs "Gen." button. The button is clickable to
# (re-)generate the output; the recycle ring (U+21BB) is the persistent
# affordance that signals "press me", and the trailing mark reports state.
_GEN_RING = "\u21bb"                  # recycle ring -- the clickable affordance
# The status slot is ALWAYS filled (ring + mark) so the ring and the mark keep a
# fixed horizontal position in every row; a "no data yet" row shows an en-dash
# placeholder rather than a blank, which would otherwise re-centre the ring.
_GEN_PENDING = f"{_GEN_RING} \u2013"  # not produced yet (ring + en-dash placeholder)
_GEN_EXISTS = f"{_GEN_RING} \u2713"   # produced (ring + check)
_GEN_FAILED = f"{_GEN_RING} \u2717"   # last run failed (ring + cross)

#: When a row's run record could not be read, the executed list is scanned again after this many ms, at most
#: ``UNREADABLE_RESCANS`` times in a row.
UNREADABLE_RESCAN_MS = 1500
UNREADABLE_RESCANS = 3
