"""A worker thread does not free the Tk objects that an earlier window left (``tests/gui/conftest.py``)."""
from __future__ import annotations

import gc
import threading
import tkinter as tk
import weakref

import pytest

pytestmark = pytest.mark.gui


def test_a_thread_that_allocates_does_not_collect_a_destroyed_window() -> None:
    """The root is garbage in a cycle.  With the garbage collector on, the thread's 200 000 lists make it run there,
    and Tk aborts the process: ``Tcl_AsyncDelete: async handler deleted by the wrong thread``."""
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"No display available: {exc}")
    root.itself = [root]
    left = weakref.ref(root)
    root.destroy()
    del root

    worker = threading.Thread(target=lambda: [[i] for i in range(200_000)])
    worker.start()
    worker.join()
    assert left() is not None
    gc.collect()        # on this thread, which made it
    assert left() is None
