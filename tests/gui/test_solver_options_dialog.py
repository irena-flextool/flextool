"""The Solver options dialog: no MIP-gap control, and "Default" entries for scaling and presolve.

The dialog handler is bound to a plain Tk root carrying the main window's solver variables, without building a
full ``MainWindow``.

Run headless (no Tk on the live display):
    xvfb-run -a ~/venv-spi/bin/python -m pytest tests/gui/test_solver_options_dialog.py -q --run-gui
"""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk

import pytest

from flextool.gui import main_window as mw
from flextool.gui.main_window import _settings

pytestmark = pytest.mark.gui


@pytest.fixture()
def root():
    try:
        r = tk.Tk()
    except tk.TclError:
        pytest.skip("No display available")
    r.withdraw()
    r.solver_log_level_var = tk.StringVar(master=r, value="normal")
    r.solver_time_limit_var = tk.IntVar(master=r, value=0)
    r.scaling_var = tk.StringVar(master=r, value="basic")
    r.scaling_guard_var = tk.StringVar(master=r, value="warn")
    r.presolve_var = tk.StringVar(master=r, value="choose")
    yield r
    r.destroy()


def _widgets(widget):
    for child in widget.winfo_children():
        yield child
        yield from _widgets(child)


def _open_dialog(root) -> tk.Toplevel:
    mw.MainWindow._open_solver_options_dialog(root)
    (dlg,) = [w for w in root.winfo_children() if isinstance(w, tk.Toplevel)]
    return dlg


def test_dialog_has_no_mip_gap_control_and_offers_default_entries(root):
    dlg = _open_dialog(root)
    texts = " ".join(str(w.cget("text")) for w in _widgets(dlg)
                     if isinstance(w, (ttk.Label, ttk.Checkbutton, ttk.Radiobutton)))
    assert "MIP gap" not in texts.replace("the MIP gap is set per solve", "")
    assert not [w for w in _widgets(dlg) if isinstance(w, ttk.Checkbutton)]

    radios = [w for w in _widgets(dlg) if isinstance(w, ttk.Radiobutton)]
    by_var: dict[str, dict[str, str]] = {}
    for w in radios:
        by_var.setdefault(str(w.cget("variable")), {})[str(w.cget("text"))] = str(w.cget("value"))
    scaling = next(v for v in by_var.values() if "Solver only" in v)
    presolve = next(v for v in by_var.values() if "Choose" in v)
    assert scaling["Default (solve's scaling)"] == _settings._SOLVER_DEFAULT
    assert set(scaling.values()) == {_settings._SOLVER_DEFAULT, "off", "solver_only", "basic", "full"}
    assert presolve["Default (on)"] == _settings._SOLVER_DEFAULT
    assert set(presolve.values()) == {_settings._SOLVER_DEFAULT, "on", "off", "choose"}
    guard = next(v for v in by_var.values() if "Default (error)" in v)
    assert guard == {"Default (error)": _settings._SOLVER_DEFAULT, "Error": "error", "Warn": "warn", "Off": "off"}
    labels = [str(w.cget("text")) for w in _widgets(dlg) if isinstance(w, ttk.Label)]
    assert labels.index("Scaling:") < labels.index("Scaling guard:") < labels.index("Presolve:")
    dlg.destroy()


def test_choosing_default_and_ok_stores_no_value(root):
    dlg = _open_dialog(root)
    for w in _widgets(dlg):
        if isinstance(w, ttk.Radiobutton) and str(w.cget("value")) == _settings._SOLVER_DEFAULT:
            w.invoke()
    (ok,) = [w for w in _widgets(dlg) if isinstance(w, ttk.Button) and str(w.cget("text")) == "OK"]
    ok.invoke()
    assert root.scaling_var.get() == _settings._SOLVER_DEFAULT
    assert root.scaling_guard_var.get() == _settings._SOLVER_DEFAULT
    assert _settings._var_to_choice(root.scaling_guard_var.get(), _settings.SCALING_GUARD_CHOICES) is None
    assert root.presolve_var.get() == _settings._SOLVER_DEFAULT
    assert _settings._var_to_choice(root.scaling_var.get(), _settings.SCALING_CHOICES) is None
    assert _settings._var_to_choice(root.presolve_var.get(), _settings.PRESOLVE_CHOICES) is None


@pytest.mark.parametrize("choice", ["error", "warn", "off"])
def test_picking_a_scaling_guard_mode_and_ok_stores_it(root, choice):
    dlg = _open_dialog(root)
    radios = [w for w in _widgets(dlg) if isinstance(w, ttk.Radiobutton)]
    guard_var = next(str(w.cget("variable")) for w in radios if str(w.cget("text")) == "Default (error)")
    (pick,) = [w for w in radios if str(w.cget("variable")) == guard_var and str(w.cget("value")) == choice]
    pick.invoke()
    (ok,) = [w for w in _widgets(dlg) if isinstance(w, ttk.Button) and str(w.cget("text")) == "OK"]
    ok.invoke()
    assert _settings._var_to_choice(root.scaling_guard_var.get(), _settings.SCALING_GUARD_CHOICES) == choice
    assert root.scaling_var.get() == "basic"  # the other settings are untouched


def test_cancel_keeps_the_scaling_guard_mode(root):
    dlg = _open_dialog(root)
    radios = [w for w in _widgets(dlg) if isinstance(w, ttk.Radiobutton)]
    guard_var = next(str(w.cget("variable")) for w in radios if str(w.cget("text")) == "Default (error)")
    (off,) = [w for w in radios if str(w.cget("variable")) == guard_var and str(w.cget("value")) == "off"]
    off.invoke()
    (cancel,) = [w for w in _widgets(dlg) if isinstance(w, ttk.Button) and str(w.cget("text")) == "Cancel"]
    cancel.invoke()
    assert root.scaling_guard_var.get() == "warn"
