# GUI rules (`flextool/gui/`)

- Never open Tk windows on the owner's live display: run anything that creates a Tk root (including `tests/gui`)
  under `xvfb-run -a`.
- xvfb maps windows faster than a real window manager, so timing bugs (grab, focus, map order) don't reproduce
  headless.  Example: `grab_set()` on a Toplevel not yet viewable raises `TclError` out of the constructor and the
  dialog silently does nothing.  A modal dialog takes its grab through `ModalGrab` (`dialogs/_modal_base.py`: once
  viewable, handed back to the dialog underneath at close); `tests/gui/test_dialog_grabs.py` keeps `grab_set` there.
- No native message boxes (`tests/gui/test_no_native_messagebox.py`).
- The window reads an input database in one place, `input_facts.py`: a new fact is a function there that goes through
  `kept_fact` (one read per file state, any thread) with `load_input(..., classes=, parameters=, lock_timeout=)`.  Only
  the sqlite3 probes (version, frozen marker) are outside it.
- What kind of source a file is, and what can be done with it, is said in `flextool/source_kinds.py`: ask `source.kind`
  (`InputSourceInfo`, `ScenarioInfo`), `kind_of_file(path)` (by the content too) or `kind_of(name)`, never test a suffix
  (`tests/test_invariant_guards.py`).  FlexTool only reads a nodal-db source (`kind.only_read`): an action that would write
  to it is greyed out with `NOT_FOR_NODAL`.  Whether a program has a source locked: `input_facts.locked`.
