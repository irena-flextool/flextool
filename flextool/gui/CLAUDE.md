# GUI rules (`flextool/gui/`)

- Never open Tk windows on the owner's live display: run anything that creates a Tk root (including `tests/gui`)
  under `xvfb-run -a`.
- xvfb maps windows faster than a real window manager, so timing bugs (grab, focus, map order) don't reproduce
  headless.  Example: `grab_set()` on a Toplevel not yet viewable raises `TclError` out of the constructor and the
  dialog silently does nothing.  A modal dialog takes its grab through `ModalGrab` (`dialogs/_modal_base.py`: once
  viewable, handed back to the dialog underneath at close); `tests/gui/test_dialog_grabs.py` keeps `grab_set` there.
- No native message boxes (`tests/gui/test_no_native_messagebox.py`).
