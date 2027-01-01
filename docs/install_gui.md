# Install FlexTool with the FlexTool GUI

This page describes how to install IRENA FlexTool using the built-in FlexTool GUI. This is the simplest installation path — it does not require Spine Toolbox (though you can optionally add it).

For the Spine Toolbox installation path, see [Install with Spine Toolbox](install_toolbox.md).

## Requirements

- **Python ≥ 3.11** (see `requires-python` in `pyproject.toml` for up-to-date requirements)
- **64-bit Windows 10 or 11, Linux or macOS.** Windows 7 and 8.1 cannot run FlexTool 4 (its libraries need Windows 10). If a library reports "DLL load failed" on Windows, install the Microsoft Visual C++ Redistributable (x64, https://aka.ms/vs/17/release/vc_redist.x64.exe).
- **Processor (Intel/AMD):** at least SSE4.2 and POPCNT (x86-64-v2: Intel Core i3/i5/i7 from 2009 on, AMD FX or Ryzen; Core 2 and Phenom II are not supported). AVX2 (most processors from 2013 on) runs the fastest build. Without AVX2 (for example Celeron/Pentium laptops up to about 2021, Intel Core before 2013, AMD FX), FlexTool uses the compatible build of the `polars` data library (about 10-30% slower): add the `compat` extra (`pip install "flextool[compat]"`). Without it, FlexTool says why it needs the compatible build and gives the pip command: in a terminal it asks before running it, the GUI asks at startup (in its terminal, or in a small yes/no dialog when started from a shortcut) before it loads polars and closes if you decline, a Spine Toolbox tool stops with the message, and `flextool-update` installs it. Run `python -m flextool.env_check` to see what FlexTool found.
- **Git** (optional, but recommended for easy updates)

## Installation Steps

### 1. Install Python

Download and install Python from [python.org](https://www.python.org/downloads/). Make sure to check **"Add Python to PATH"** during installation on Windows.

> **Note:** If you already have Python in your PATH (check with `python --version` in a terminal) and it is older than 3.11, you need to install a supported version. On Windows, you may need to use the full path to the new Python (e.g. `C:\Python312\python.exe`) unless you update your PATH to point to it.

### 2. Install Git (optional)

Git makes it easy to update FlexTool in the future. The alternative is to download zip files manually.

- Download and install from [https://git-scm.com/downloads](https://git-scm.com/downloads) or use your system's package manager.
- **Windows tips:** During git installation, the defaults are fine for most questions. Exceptions:
  - Text editor: switch from VIM to Nano (scroll upward) — unless you know and like VIM.
  - Use Windows' default console window (unless you know what you are doing).

### 3. Get FlexTool

Either clone with Git (recommended):
```bash
git clone https://github.com/irena-flextool/flextool.git
```

Or download and unzip from [GitHub](https://github.com/irena-flextool/flextool/archive/refs/heads/main.zip).

### 4. Enter the FlexTool directory

All the remaining steps must be run from inside the FlexTool directory:

```bash
cd flextool
```

(Substitute the extracted folder name if you used the zip download.)

### 5. Create a Virtual Environment

**Linux (Debian / Ubuntu / Mint):** The system Python may not include `venv` with `pip` by default. Install it first:

```bash
sudo apt install python3-venv
```

Create a virtual environment inside the FlexTool directory:

```bash
python -m venv .venv
```

Activate the virtual environment:

Linux / macOS:
```bash
source .venv/bin/activate
```

Windows:
```
.venv\Scripts\activate
```

### 6. Install FlexTool

**Recommended** — install FlexTool with Spine Toolbox (includes Spine DB Editor for editing input databases):

```bash
pip install ".[toolbox]"
```

This installs FlexTool with the built-in GUI, HiGHS solver (via highspy), and Spine Toolbox with its dependencies (Spine DB Editor, Spine Items, Spine Engine, PySide6, etc.).

#### Lighter weight install (without Spine Toolbox)

If you prefer a leaner installation or have issues installing Spine Toolbox dependencies:

```bash
pip install .
```

This installs FlexTool and the GUI, but without Spine DB Editor. You can run scenarios and view results, but editing `.sqlite` input sources from the GUI requires Spine DB Editor. You can upgrade to the full install at any time by running the recommended command above.

#### Install from PyPI

If you do not need a clone of the source tree, FlexTool can be installed directly from PyPI:

```bash
pip install flextool                # lean / GUI only
pip install "flextool[toolbox]"     # with Spine Toolbox
pip install "flextool[nodal]"       # lean, and reads nodal-db files (experimental)
```

The extra `nodal` is needed only to run a scenario of a [nodal-db file](how_to/nodal_db.md). Extras can be combined: `"flextool[toolbox,nodal]"`.

**Test builds.** TestPyPI sometimes carries pre-release test builds that are not yet on PyPI. To try one, point pip at the TestPyPI index, keep PyPI as a fallback for dependencies that are not mirrored on TestPyPI, and add `--pre` so pip accepts a pre-release:

```bash
pip install --pre \
    --index-url https://test.pypi.org/simple/ \
    --extra-index-url https://pypi.org/simple/ \
    flextool
```

A test build uses a copy `<name>.<tag>.sqlite` (e.g. `input.v85test.sqlite`) of each input source of a project, made once next to it, so the released FlexTool keeps working on the original. A copy that an earlier test build upgraded to the current data version, with parameters that differ from this build's, is copied again from its original when the input sources are refreshed; the old copy is kept as `<copy>.v<version>.bak`. When the original itself was upgraded by an earlier test build, the message list says so: rebuild the original, or restore it from the copy its upgrade kept (`<name>.sqlite.v84.bak`).

The PyPI install does not include the `update_flextool.py` script of a clone (the installed command `flextool-update` is the same program), nor the example databases: the GUI makes them at its first start (next step).

### 7. Initialize FlexTool

Nothing to do for the GUI: at its first start in a folder, it makes there what it needs that is not yet there — the `templates/` folder (with `time_settings_only.sqlite`, the seed of the [tutorial](tutorial.md), and `examples.sqlite`), the `how to example databases/` folder, `solver_config/`, `projects/` and the settings and results databases. While it works, a line at the bottom of the window says "Setting up FlexTool's files in this folder (first start): …"; the window can be used meanwhile. With no project yet, the project dialog opens: create one there (see the [tutorial](tutorial.md#setting-up-the-project)).

To make the same files from a terminal, e.g. for the [Terminal CLI](terminal_workflow.md) or Spine Toolbox, run in the FlexTool folder:

```bash
python update_flextool.py --skip-git
```

(`flextool-update --skip-git` in a PyPI install.)

### 8. Verify the install

Confirm the CLI is wired up:

```bash
flextool-run --help
```

This should print the FlexTool CLI usage. If it does, the venv is healthy.

### 9. Launch FlexTool

Start the FlexTool GUI:

```bash
flextool-gui
```

(Equivalent to `python -m flextool.gui`.)

If you also installed Spine Toolbox, you can launch it with:

```bash
spinetoolbox
```

Then open FlexTool project from the menu: File... Open project... Choose FlexTool folder.

## Updating FlexTool

FlexTool update process will get the latest FlexTool version and then run a migration script that updates the databases to the latest version. 

If you installed with Git:

```bash
cd flextool
source .venv/bin/activate   # Linux / macOS
.venv\Scripts\activate      # Windows
python update_flextool.py
```

If you installed from a zip file, download the latest zip, extract it over the existing directory, and run:

```bash
python update_flextool.py --skip-git
```

### From the GUI

Click **Update FlexTool…** in the top-right of the main window (next to **UI settings…**). FlexTool detects how it is installed and runs the right upgrade automatically — for a git checkout the pull of `flextool-update` (the Spine Toolbox files under `.spinetoolbox/` put back first, your project's settings merged back, `git pull --ff-only`) plus an editable reinstall, or `pip install --upgrade` for a PyPI install — and streams the output to the Execution window. **Restart FlexTool when it finishes** for the new version to take effect.

The installed [add-ons](#add-ons) are updated too, to the newest versions that FlexTool allows.

### Add-ons

The **Update FlexTool…** dialog lists the programs that can be installed beside FlexTool, in FlexTool's own Python environment:

- **Spine Toolbox**: its Spine DB Editor edits `.sqlite` input sources (**Edit**) and opens `results.sqlite`. It takes about 800 MB on the disk.
- **nodal-editor**, an editor for nodal-db files: not available for installation yet.

A ticked box is an installed add-on, with its version beside it. To install one, tick its box; to remove it, clear the box. Nothing happens until you press **Apply**, which lists what will be done and asks once. The work runs as a job in the Execution window, and a message then says what was done and whether FlexTool needs a restart. After a **Check**, each row also shows the newest version that this FlexTool allows, and an older add-on gets an **update to …** box.

- *Removing* an add-on also removes the packages that only it needed. The question lists them with their sizes, and says in one line what stays and why. When in doubt, a package stays:
    - what FlexTool or another installed package needs, and what FlexTool can use without needing it (`networkx`, for the network view);
    - what shares files with a package that stays;
    - what was installed by its own name, as far as pip has noted it. pip notes nothing when the package was there already: if you installed Spine Toolbox first and then ran `pip install ipykernel`, `ipykernel` is still on the list. If you use one of the listed packages yourself, for example in notebooks, clear **Remove also the … packages**, and they all stay.
- *While something is open*, **Apply** and **Update** are greyed out and the dialog names it: running or waiting scenarios and other jobs, and every program that runs from the same Python environment, such as a Spine DB Editor, another FlexTool window, a notebook, or an AI agent that is connected to FlexTool. Close it; the dialog closes nothing itself. If a program cannot be closed, or is named wrongly, tick **Go on all the same**: an open program can then stop working, and on Windows the change can fail in the middle. This does not skip FlexTool's own jobs.
- *While the packages are changed*, scenarios and other jobs wait, and **Edit** says why it does not open a database.
- *If it fails or is stopped*, for example without a network, FlexTool keeps working in most cases, and the message has the command that goes on. Packages that are left without the add-on are counted in its row: tick **remove them**, or run `flextool-update --remove toolbox` again. If pip was stopped while it moved files, it leaves folders whose names start with `~`. FlexTool names them, and removes no packages until they are deleted: the dialog offers that with the next removal, and `flextool-update --clean-up` does it in a terminal.
- *If other programs in the environment no longer fit together* after a change, the message names them. FlexTool and the add-on work all the same.
- *In the Windows bundle* Spine Toolbox is a program of its own (`spinetoolbox.exe`): its box is fixed.
- A Spine Toolbox that you installed from a folder or a Git address is shown with that address, and is never updated here.

The same from a terminal, with the FlexTool environment active:

```bash
flextool-update --list                # the add-ons, their versions and the newest one that FlexTool allows
flextool-update --add toolbox         # install Spine Toolbox, or update it
flextool-update --remove toolbox      # remove it; lists the packages and asks (--yes: does not ask; --keep-packages: only the add-on)
flextool-update --clean-up            # delete what a stopped pip left, and install again what FlexTool then misses
```

`--even-if-open` goes on while programs of the environment are open.

Do not use `pip install spinetoolbox`: pip then does not look at FlexTool's limits, and can install a version of `spinedb-api` that FlexTool cannot use. `flextool-update --add toolbox` also repairs that.

### Update notifications

By default FlexTool makes one lightweight check at startup — against PyPI, or your git remote for a git checkout — for a newer version. When one is available the **Update FlexTool…** button is highlighted. For a FlexTool installed from PyPI, the [message list](flextool_gui_interface.md#messages) also shows "A newer FlexTool is available" until you update or dismiss it. The check fails silently if you are offline or the network is restricted.

The dialog's **Check** button asks again, and asks PyPI for the add-ons' versions.  Its **Update** button is on when a newer version is known or nothing was checked yet, and off when FlexTool is up to date or a check could not tell (offline, or no answer): then the status says so, and **Update** stays off until a check finds a newer version.

To disable it, untick **Check for updates on startup** in the Update FlexTool dialog (the choice is remembered), or set the environment variable `FLEXTOOL_NO_UPDATE_CHECK=1` to suppress the check entirely.

## Troubleshooting

### "command not found: flextool-gui" / "flextool-run"

Make sure your virtual environment is activated. The `flextool-gui` and `flextool-run` console scripts are only on PATH when the venv where FlexTool was installed is active.

### "No module named '_tkinter'" (macOS / Linux)

The FlexTool GUI uses `tkinter`, which is part of Python's standard library but depends on Tcl/Tk system libraries. Some platforms do not bundle these by default.

**macOS (Homebrew Python):** Install the Tcl/Tk binding for your Python version:

```bash
brew install python-tk@3.12
```

Replace `3.12` with your Python version (check with `python3 --version`).

**Linux (Debian / Ubuntu):** Install the system package:

```bash
sudo apt install python3-tk
```

### Import errors or missing modules

Try reinstalling:
```bash
pip install . --force-reinstall
```

### Solver issues

FlexTool uses **HiGHS** by default — installed automatically via the `highspy` Python bindings, no additional setup needed.

It is also possible to wire in commercial solvers (e.g. CPLEX) for licensed users; see the documentation for details.
