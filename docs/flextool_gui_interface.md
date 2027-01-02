# FlexTool GUI

The FlexTool GUI is a standalone Tkinter application and the **primary** way to use FlexTool. It manages projects, input sources, scenario execution, and output generation in a single window. Start it from the FlexTool installation directory with:

```
python -m flextool.gui
```

See [Install with FlexTool GUI](install_gui.md) for installation, and [Architecture](dev/architecture.md) for what the GUI does under the hood. [Spine Toolbox](spine_toolbox.md) is the workflow-oriented alternative interface, and [Excel / LibreOffice](excel_interface.md) is the parallel spreadsheet editor for the same input sources. For headless / CI use see the [Terminal CLI](terminal_workflow.md).

![FlexTool GUI main window](./img/gui/flextool_new_gui.png)

## Workflow at a glance

```mermaid
flowchart TD
    P[Project<br/>load / create]
    I[Input sources<br/>.sqlite or .xlsx]
    A[Available scenarios<br/>filtered by checked sources]
    Q[Execution queue]
    X[Executed scenarios<br/>parquet on disk]
    O[File outputs<br/>pngs / Excel / CSV / comparison]
    R[Result viewer<br/>to browse directly]

    P --> I --> A
    A -- Add checked --> Q
    Q -- Execute --> X
    X --> O
    X --> R

    I -. Edit .-> E[Spine DB editor<br/>or Excel / LibreOffice]
    Q -. Auto-gen<br/>after each run .-> O
```

Editing an input source jumps out to the Spine database editor or a spreadsheet application. The **Auto-gen** column of the **File outputs** table controls which derived artefacts are produced automatically after each successful execution.

## Top bar: Project

Each project lives in `projects/<name>/` and owns its own input sources, execution history, and `settings.yaml`. The **Project** drop-down switches between projects; **Projects…** next to it opens the project dialog. **Create** makes an empty project and opens it. Under the list of projects, **Rename…** (or F2) and **Delete** act on the selected project, **Export…** writes it to a project package, **Verify…** checks a package file and **Import…** unpacks one (see [Sharing a project](#sharing-a-project)); **Open the selected project** opens it.

At the top right are **Messages** (see [Messages](#messages)), **UI settings…** and **Update FlexTool…** ([Update notifications](install_gui.md#update-notifications), and [Add-ons](install_gui.md#add-ons): install or remove Spine Toolbox). **UI settings…** opens a menu with:

- **UI font size** (not on Windows, where the theme's fonts ignore it; use the display scaling there) — radio choices (8, 9, 10, 11, 12, 14 pt; default 9 pt) plus **Custom…** to enter any integer between 6 and 32. The chosen size is applied live to every named Tk font (body / menu / heading / tooltip / fixed) and persisted to `projects/projects.yaml`. See [Display and fonts](#display-and-fonts).
- **Code/log font size** — the size of the fixed-width font of the logs: **Auto (match UI)**, the same choices, or **Custom…**.
- **Theme** — **OS theme** follows the desktop's light or dark setting (Windows, macOS, GNOME; dark when it cannot be read), or **Dark** / **Light**. Takes effect on the next launch and is persisted to `projects/projects.yaml`.
- **Open the execution window when a run starts** (off by default) — the [Execution jobs](#execution-jobs) window opens by itself for each run and each other job (a conversion, **Gen.**). Off, the progress shows beside the run button and the window opens when you ask.
- **Reset window layout** — clears saved window sizes and sash positions for the result viewer and execution window. Any open viewer or execution window is closed; their defaults apply the next time they open.

The drop-down lists as many projects as fit on the monitor (at least ten; more scroll). F2 or double-click on the drop-down renames the current project. A project name is one folder name that works on every system: no `/` or `\`, no leading `.`, none of `< > : " | ? *`, no Windows device name (`CON`, `NUL`, ...) and no trailing dot or space; the same holds for the name of a new input source file. The open project cannot be renamed or deleted while its jobs run or wait in the Execution window, and a project cannot be renamed while one of its databases is open in the database editor (close the editor first). The most recently used project is reopened on the next launch.

## Messages

The **Messages** button at the top right opens the list of FlexTool's notices about the open project, its databases and this installation. The button shows how many messages there are, and it is highlighted while a message needs your attention or is new. The list shows one message at a time: **Previous** and **Next** page through them, and **Open documentation** opens the page that explains the message.

When you open a project or press **Refresh**, the list opens by itself if a message is waiting that you have not seen yet. It also opens by itself when a database that needs checking is added. Otherwise only the button changes, so the list never pops up over a run.

- **Close dialog** (or Escape) closes the list. The messages come back the next time you open the project or start FlexTool.
- **Dismiss message** removes a message for good. Only messages that report something have it, such as "This database was upgraded" or "A newer FlexTool is available".
- A message without **Dismiss message** stays as long as its cause does, and says in its text what ends it.

A message that only reports something opens the list by itself at the first two project opens; after that it waits in the list until you dismiss it. A message that needs your attention ("Please check this database", "FlexTool cannot read this database file") opens the list at every project open.

The list can show:

- **Please check this database**: the database may have been changed by a library bug when it was upgraded ([W-0490](reference/warnings.md#w-0490)). It also appears, with a general text, for a database whose upgrade history FlexTool cannot read (it reads it again at each refresh). It has no **Dismiss message**: it ends only when a repaired copy is in the database's place. **Copy repair command** copies the command that repairs this database; paste it into a terminal (PowerShell on Windows) and follow [Repairing a value list (W-0490)](terminal_workflow.md#repairing-a-value-list-w-0490). The repair tool writes a repaired copy and never changes the database itself. On Linux, paste the command before you close FlexTool: the copied text is lost when FlexTool exits.
- **A run of this database stops**: a parameter default or an *active by default* setting in the database is not FlexTool's. The message names them, at most ten. **Copy reset command** copies the command that puts the database right; paste it into a terminal (PowerShell on Windows) and see [Resetting changed defaults](terminal_workflow.md#resetting-changed-defaults). The button is missing when the command cannot help: see [A value list that is not FlexTool's](terminal_workflow.md#a-value-list-that-is-not-flextools). The message goes away at the next refresh after that. **Dismiss message** hides it until other defaults differ.
- **FlexTool cannot read this database file**: the data version of a database could not be read, or the file is not a database or is damaged (the message then says so first). When only its frozen marker could not be read (most often because another program holds the file), the message is **FlexTool cannot tell whether this file is frozen**. Either goes away once FlexTool can read the file.
- **This database was upgraded**: FlexTool upgraded it to the current data version (see [Migration and frozen databases](#migration-and-frozen-databases)). When several databases of the project were upgraded, one message, **N databases were upgraded**, lists them all, one line each with its data versions before and after (or the frozen database an upgraded copy was made of), followed by the notes of each database under headings that name it; **Dismiss message** dismisses it for all of them, and a database upgraded later joins the message and shows it again. The message also lists the behaviour notes the upgrade added to the database, in two groups: the changes that affect the results of this model, and the other notes. The other notes are [W-0601](reference/warnings.md#w-0601), [W-0634](reference/warnings.md#w-0634) and [W-0642](reference/warnings.md#w-0642): where the upgrade wrote a `storage_start_end_method`, a `minimum_time_method` or a `lifetime_method`, results stay the same; such a note is listed also when the upgrade wrote nothing and only left some entities undecided. The first group names the entities left undecided (the first ten of each kind). When the upgrade could not decide the minimum up/down time method of some units, they run without those limits until you choose a `minimum_time_method` (the run's [W-0231](reference/warnings.md#w-0231) names all of them). When it could not decide the `storage_start_end_method` of some storage nodes, a run that uses them stops with an error naming them until you set `storage_state_start` / `storage_state_end` or choose another method. When it did not write the `lifetime_method` of some units, connections or storages (a scenario takes their method from an alternative that the written value would override), their capacity retires at the end of its `lifetime_technical` until you set a `lifetime_method` (the run's [W-0642](reference/warnings.md#w-0642) names them). Each run names the affected entities in its Notes; delete a note's marker in the database's **Metadata** tab once checked. When a database is upgraded again before you dismiss the message, the new message keeps the earlier notes and names; it does not check whether a unit or node named earlier has been decided since.
- **This project's solver settings were updated**: see [Solver options → On this computer](#solver-options-on-this-computer).
- **This project's settings could not be read**: the project's `settings.yaml` is not valid YAML (or not readable) and the project opened with default settings, so external input sources, source numbers, solver and resource settings are not those you had. FlexTool kept the file as `settings.yaml.damaged-<date>-<time>` in the project folder: fix that copy in a text editor and put it back as `settings.yaml` with FlexTool closed. When the file could not be opened at all, FlexTool does not save the project's settings over it until it can read it.
- **A newer FlexTool is available**: see [Update notifications](install_gui.md#update-notifications).

A red row in the **Input sources** list is a file FlexTool cannot use. When the list has a message about that database, the row's tooltip says so, and double-clicking the row (or pressing Enter on it) opens the list at that message. A database that is not at this FlexTool's data version (a newer one, or an older one that was not upgraded) is also a red row: its tooltip names both data versions, and its scenarios are not listed. Their check marks are kept and come back after the upgrade.

Dismissals are kept per user in `gui_messages.json` in FlexTool's user settings folder (`~/.config/flextool/` on Linux, `%LOCALAPPDATA%\flextool\` on Windows, `~/Library/Application Support/flextool/` on macOS), never in a database. A database is known by its full path, so a copy of a database starts with no dismissals. To bring back every dismissed message, close FlexTool and delete that file.

## Input sources

The **Input sources** panel lists every `.sqlite` and `.xlsx` file in the project's `input_sources/` directory plus any registered external references. It also takes [nodal-db files](how_to/nodal_db.md) (`.duckdb`, experimental). Each input source contributes one or more scenarios. A backup is not listed: a file with `.bak` just before its extension, such as `model.20261222_121535.bak.sqlite` or the copy an update keeps, `model.v68.bak.xlsx`.

| Action | Effect |
| --- | --- |
| Add… | Opens the **Add input sources** dialog: copy a file into the project, refer to one outside it, make an empty database or Excel, or convert a FlexTool 2.0 file (the sections below). Its **Close** button closes it. Imports are migrated to the current FlexTool DB version automatically. |
| Edit | SQLite opens in the Spine database editor; Excel opens in the OS default spreadsheet app. Double-click does the same. |
| Convert | Convert an `.xlsx` input source to a SQLite database, or a `.sqlite` source to an Excel file. Tick **Only needed sheets and parameters** in the question to leave out the sheets without data rows and the parameter columns without values (see [Exporting to Excel](excel_interface.md#exporting-to-excel), also for how to get a sheet back). |
| Delete | Remove the selected source from the project. External references unlink the reference; the file on disk is untouched. |
| Refresh | Rescan `input_sources/` on disk; the line at the bottom of the window says "Refreshed hh:mm:ss". |
| Properties… (right-click) | The file's location, size, when it was created (where the system records it) and last modified, its format, FlexTool data version and [extensions](#database-extensions), whether it is frozen, and how many scenarios it has. |

The list has four columns: the check box (its header **▽** only marks the column; it is not a button), the name, **#** and an untitled status column. The check box decides whether the source's scenarios appear in **Available scenarios**; with no source ticked the list is empty and says "Tick an input source to list its scenarios". A source you add arrives ticked, with all its scenarios checked. The status column shows ✓ for a source FlexTool can use, ○ for one without scenarios (a yellow row), ✗ for one it cannot use (a red row, see [Messages](#messages)), ▶ while the source is open in the database editor or a spreadsheet program, ❄ for a frozen database and ❄✗ for a frozen one at an older version (see below), and ⊘ for a source whose file is gone while its results remain (a grey row). The **#** column is the source's persistent number — it is assigned the first time the source is seen and stored in `settings.yaml` (`input_source_numbers`). When a source is deleted its number is freed only when no executed-scenario folder on disk still references it; the next new source picks the lowest free number, so a deleted slot is reused once its outputs are also cleaned up. While a source is open in the database editor (or a spreadsheet program), its status shows ▶ and its scenarios in **Available scenarios** have a blue background, with a tooltip that says so; the marks clear within about 2 s of the editor closing. A source that another program is writing when the list is refreshed shows ▶ too, without its scenarios: FlexTool reads it by itself within about 2 s of the file being free, and the check marks and the order of its scenarios are kept. An editor left open while FlexTool was restarted, or one you started yourself, is found when the project opens. Hovering over a row with an error, empty, "editing" or frozen status shows a Toplevel tooltip explaining the status; external references show their POSIX path relative to the project root and a reminder that **Delete** only removes the reference.

Right-click a row for the same actions as the buttons. Column headers sort the list; the active sort direction is shown by a small arrow. While no project is open, the input-source and scenario lists are empty and say to choose or create a project; **Add** and **Refresh** wait for one.

### Excel sources of an older version

An Excel source (`.xlsx` or `.ods`) whose FlexTool data version is not this FlexTool's shows the version after its name, e.g. `model.xlsx (v68)`; hovering over the row says what it means. Such a file runs as it is: each run converts it to a database and upgrades that database, and the file itself is not changed. Each conversion, update or run-time conversion is a job in the [Execution window](#execution-jobs), and its log lists what the upgrade steps changed or removed (e.g. "v77: solve_mode single_shot is now single_solve"). A file from a newer FlexTool does not run; update FlexTool.

Right-click an older `.xlsx` in `input_sources/` → **Update to current version…** rewrites the file at the current version, after a confirm: FlexTool reads it into a database, upgrades that, and exports it again in the current layout. The file as it was is kept beside it as `<name>.v<version>.bak.xlsx` (e.g. `model.v68.bak.xlsx`), which is not listed as an input source; the new file replaces the old one only when the export has succeeded. Close the file in your spreadsheet program first. The data is the same after the update, but the layout is the current one: renamed sheets get their new names, and a file from before data version 88 (which does not list its extensions) gets the sheets of every [extension](#database-extensions), as an upgraded database does. A workbook that was converted with **Only needed sheets and parameters** (or exported with `--omit-empty-sheets` or `--omit-empty-columns`) keeps that form: its `navigate` sheet names the options, and the new file has the sheets and parameters that have data at the current version, also those of a sheet you added by hand. To get back a sheet that was left out, **Convert** the file to a database and that back to Excel with the box unticked. Any other file gets all sheets; for the short form, **Convert** it to a database and that back to Excel with the box ticked. An `.ods` is not rewritten (FlexTool writes no `.ods`): **Convert** makes it a database. An external reference is never rewritten from the project.

### Migration and frozen databases

When the list is refreshed, a `.sqlite` source older than this FlexTool (or at the current version but with an older SpineDB schema, e.g. after a `spinedb_api` update) is migrated to the current version: a source in `input_sources/` without asking (a safety copy, `<source>.premigration.bak`, is kept until the migration has finished and put back if it fails, so the source is either migrated or as it was; see [Migrate database schema](terminal_workflow.md#migrate-database-schema)), an external reference after asking whether to upgrade it in place or copy it into the project first (**Upgrade in place**, **Copy into project and upgrade**, the default, or **Cancel**: then its scenarios are not listed, and the next refresh asks again). A symbolic link in `input_sources/` to a file outside the project folder gets the same question, which names that file, as other projects may use it too: **Upgrade in place** upgrades the file, and **Copy into project and upgrade** puts a copy in the place of the link and leaves the file as it is. Checking the version reads the file read-only, so nothing in the file changes before you agree. Adding scenarios to the execution list, or opening **Calibrate investments**, checks their sources again and migrates any that changed since the last refresh; FlexTool does not run a database that is not at the current version. After an upgrade, the [message list](#messages) has one message that lists every upgraded database with its data versions before and after ("This database was upgraded" for one, "N databases were upgraded" for several); an upgrade that failed gets a box at once. The message also lists the behaviour notes the upgrade added; an `.xlsx` source migrated when it is imported or converted gets the notes too, but no message: they appear in the run's Notes only.

A released model can be **frozen** so that it is never migrated in place without asking: right-click a `.sqlite` source → **Freeze database…** and give a label, e.g. `Reference case 1.0` (at most 170 characters). Only a database at the current version can be frozen. A frozen source shows ❄ in the status column; the tooltip shows the label, the version and the date it was frozen. **Unfreeze database** removes the marker. The same can be done in a terminal with `flextool-freeze` (see [Freeze a released database](terminal_workflow.md#freeze-a-released-database)).

When a frozen source is older than this FlexTool (or has an older SpineDB schema), the refresh asks what to do with it. A source (frozen or not) newer than this FlexTool is left as it is: when the project opens or the sources are refreshed, a warning names its data version and this FlexTool's (once per database in a session), and running it asks you to update FlexTool.

- **Upgrade a copy** (default): the copy, `input_sources/<name>_v<version>.sqlite`, is migrated and added as a new input source. It has its own source number, so its results go to new result folders. The copy is not frozen; it records the label, the old version and the SHA-256 of the frozen file it was made from. The frozen file stays unchanged and is not asked about again while the copy is there.
- **Upgrade in place**: after a second confirm, the frozen file itself is migrated. Its frozen marker is kept with the new version.
- **Cancel**: the source is not migrated. Until the project is reopened (or FlexTool restarted) it shows ❄✗ (frozen, older version), its scenarios are not listed and it is not asked about again; right-click → **Migrate frozen database…** asks again.

Editing a frozen database in the database editor is not prevented; a frozen database is protected from migration only.

### Database extensions

Some parts of the data structure are extensions — user constraints, reserves, transfer physics (DC power flow), complex investments and retirements, stochastics and complex solves (Benders, representative periods and the detail reduction of a solve) —
that a database has only when it uses them; the table in [Database extensions](terminal_workflow.md#database-extensions)
lists what each holds. A database without an extension runs as one with it in which none of its parameters has a
value. Upgraded databases, the example databases and the tutorial seed have every extension.

Right-click a `.sqlite` source → **Database extensions…** lists FlexTool's extensions with their titles and what each
needs: the ones the database has are ticked and greyed. Tick the ones to add and press **Add**: FlexTool writes their
classes, parameters and value-list entries into the database (as `flextool-extensions add` does), and a finished
job "Database extensions: <file>" in the Execution window says what was added. Ticking an extension ticks the ones it needs. An extension cannot be removed. **Add** is disabled,
with the reason below the list, when the database has every extension, is frozen, or is not at this FlexTool's data
version (refresh the input sources to upgrade it first); a database with uncommitted changes in the database editor
asks you to commit or discard them first.

Excel input is described in [Excel interface](excel_interface.md); the Spine database editor is described in [Spine database](spine_database.md).

### Copy an input file into the project

**Add… → Copy from FlexTool template** (its button **Choose and copy templates...**) opens the file chooser in FlexTool's `templates` folder (in the
folder FlexTool was started from: `time_settings_only.sqlite`, the seed of the [tutorial](tutorial.md), and
`examples.sqlite`). **Add… → Copy existing FlexTool input file to the project** (**Choose and copy files...**) opens it in the folder
FlexTool was started from. Both copy the files you choose into the project's `input_sources/` folder. To give the
copy another name, type it in the section's **New name** field before you click its button and choose one file: the copy keeps the file's extension (`tutorial` or `tutorial.sqlite` both give
`tutorial.sqlite`); the field is emptied once the copy is made. With the field empty, every chosen file keeps its own name. A line at the bottom of the dialog names the files just added. A file already in the input sources
with that name is replaced only after you agree, and stays until the new copy is complete. A database that another program is writing is not copied: close it there and add it again. An older `.xlsx` asks first whether to convert it to a database or
update it as Excel (the update keeps the copy as it was, see [Excel sources of an older version](#excel-sources-of-an-older-version)); an older `.ods` is only converted; an older `.sqlite` is migrated when the list is refreshed (above).

### Reference a file outside the project

**Add… → Add outside input file to the project (reference only, not copied)** (**Choose external files...**) lists
the files you choose as input sources and leaves them where they are: the project reads them from there, its own
`settings.yaml` records the path, and **Delete** only removes the reference. Editing such a source changes the file
itself, also for other projects that use it. A file in FlexTool's `templates` folder is copied into the project's
`input_sources/` folder instead, as above and with a notice, so that your edits do not change FlexTool's own template.

### Add an empty FlexTool input database or Excel

In the sections **Add empty FlexTool input database** and **Add empty FlexTool input Excel**, type the file's **Name:** and press their **Add**. They first ask which [extensions](#database-extensions) the new file
gets: every extension is ticked (as for `flextool-extensions new`); **Core only** unticks them all, and ticking an
extension ticks the ones it needs. **Cancel** creates nothing. An Excel file made this way lists its extensions and
has only their sheets; importing it gives the database the same extensions. Add more later with **Database
extensions…**.

After the extensions, an empty Excel opens the dialog **Choose parameter groups**. Every parameter group from the FlexTool template is listed as a checkbox row. Required groups (currently `timeline`, `model`, `solve_basics`, `basics`) are highlighted at the top of the list with a yellow tint and a hover tooltip explaining that they are required for a functioning model, but can still be unchecked when assembling a model from several input sources. **Select all**, **Required only** and **Clear all** tick the groups in bulk. The highlight colour adapts to the active dark / light theme.

See [Excel interface](excel_interface.md) for the resulting file structure.

### Convert a FlexTool 2.0 model

**Add… → Convert from FlexTool 2.0 input file** (**Convert input data file (and its sensitivities)...**) asks for the FlexTool 2 input data file (one of the master workbook's `InputData/*.xlsm`), then whether to import its sensitivities too; if yes, pick the FlexTool 2 master workbook (the one with the `Sensitivity definitions` sheet). The sensitivities become alternatives and scenarios on top of `base`. Converting an `.xlsx` FlexTool 2 file in the input sources list asks the same question. The conversion runs as one job in the Execution window: it imports the data and the sensitivities, migrates the database to the current version and ends with an import report that lists, by topic, every FlexTool 2 input that was not carried over or works differently in FlexTool 4, with the entities that use it and what to do. The database is written in the project's `intermediate` folder and moved into `input_sources` only when the conversion has succeeded; the new input source and its scenarios are then ticked. See [Import old FlexTool v2 files](terminal_workflow.md#import-old-flextool-v2-files) for what the report lists and how must-run (fix / min / max generation) and storage start / finish are translated.

## Available scenarios `[V]`

Lists every scenario found in the **checked** input sources. The header text `[V]` is the keyboard shortcut: press **V** to focus the list.

The keys below work wherever the focus is in the main window, except while you type in a text field (which gets the key); a focused button, check box or radio button keeps Space to press itself, and in the Input sources and Executed scenarios lists Space checks / unchecks their own selected rows.

| Key | Action |
| --- | --- |
| V | Focus the Available scenarios list |
| A | Select all rows (and focus the list) |
| Ctrl-A | Select all rows of the list that has the focus (each of the three lists) |
| Space | Check / uncheck the selected rows |
| Alt-C | Same as Space |
| F9 | Add the checked scenarios to the execution list |
| Click column header | Sort by that column |
| Right-click | Check selected / Add selected to execution jobs |

The **Add N checked scenarios to the execution list [F9]** button queues every checked row; N is how many are checked, and with none it is disabled.  Beside it the progress of the execution list shows: how many jobs are to run and running on the first line, done, stopped and failed (in red) on the second, e.g. "4 to run · 2 running" over "3 done · 1 failed".  A click on it opens the [Execution jobs](#execution-jobs) window. The rows stay checked, so after a change to the input the same press runs the same set again. A scenario already waiting is not queued twice. One already running is left alone, unless its input source was opened in the database editor from FlexTool after it started: then FlexTool asks whether to **Restart all checked scenarios** (the running ones are stopped and run again), **Add only the ones not yet running**, or **Cancel**. A change made with another program does not trigger the question.

## Executed scenarios `[X]`

A row appears here as soon as a scenario produces a parquet result tree under `output_parquet/<scenario>_<src#>/`. Parquet is the canonical result format — every other output is derived from it.

| Key | Action |
| --- | --- |
| X | Focus the Executed scenarios list |
| E | Check / uncheck all rows (from anywhere in the main window, as above) |
| Space | Check / uncheck the selected rows (when this list has the focus) |
| Right-click | Check selected / View results / Delete irrevocably |
| Click the row's ▶ (the untitled column after the name) | Open the [Result viewer](#result-viewer) in Single mode on the scenario's results, adding them to its list when missing, also when the row is not checked (the run log when its latest run has no usable results) |

A row's look says what its latest run left; hovering the row says why:

- *No mark*: the run succeeded and nothing below applies.
- *Orange name*: the run has warnings that change what the model did (an input value it ignored, a capacity margin met only by paying its penalty, …); the tooltip lists them. The same run's row in the [Execution jobs](#jobs-table-and-progress-pane) window is orange too. Notes and warnings that do not change the model leave the row as it is; they are in the run's log. Change the input until the name is no longer orange; see [Check the warnings](tutorial.md#check-the-warnings).
- *Italic name* (in the normal colour): the run's input file changed after the run. The tooltip gives the time of the run and of the file, and says that FlexTool cannot tell which scenarios the change affects: a change to one alternative marks every run of that file.
- *Red, with ✗ in the check column*: the latest run failed, was stopped, or its run record could not be written; a run that failed before it wrote its result folder has a row too (until FlexTool is closed). Such a row cannot be checked, and its ▶ opens the run's log.
- *Blue, with …*: the run is still going (or its record is being written). *Grey, with –*: the run succeeded but left no results of its own.

Rows whose `#` (source number) no longer matches any current input source are shown greyed. The row stays so the outputs are visible and can be deleted explicitly with **Delete selected results irrevocably**.

## File outputs

The **File outputs** table has one row for each derived artefact:

| Column | Meaning |
| --- | --- |
| **Output** | Display name (Scenario pngs, Scenario Excels, Scenario csvs, Comparison pngs, Comparison SpineDB, Comparison Excel). |
| **Auto-gen** | Checkbox: produce this output automatically after every successful scenario run. Persisted to `settings.yaml`. |
| **Gen.** | Button that (re-)generates the output for the **checked** executed scenarios. The **↻** is followed by – when the output is not made yet, ✓ when it is made, ✗ when the last attempt failed, and an animated spinner while it runs. The ✓ says that the files exist, not that they are up to date: it stays after the input, the **Png settings…** or the colours change, so press **Gen.** again to make them anew. The ✓ of **Comparison pngs** and **Comparison Excel** is italic when one of the compared scenarios ran again after the comparison was made; hovering says so. **Comparison SpineDB** (`results.sqlite` in the project folder) is written only while scenarios run (tick its Auto-gen and run them): it cannot be made from the parquet results, so its button only shows whether the file exists. |
| (no title) | **Show** opens the output folder in the system file manager; **Open** opens the single file of **Comparison SpineDB** (in the Spine database editor) and **Comparison Excel** (the workbook the last comparison wrote). |

Parquet is always written for an executed scenario, regardless of any Auto-gen tick, and so is the solve summary `summary_solve.csv` in `output_csv/<scenario>_<source number>/` (see [Reading results](reading_results.md)); the ✓ of **Scenario csvs** counts the other CSV files. Auto-gen only controls the derived artefacts; png / Excel / CSV outputs can always be (re-)generated later with the **Gen.** button of the relevant row.

The Auto-gen of **Comparison pngs** and **Comparison Excel** compares, after a batch, the scenarios checked in **Executed scenarios** (the set **Gen.** uses), and only when at least two of them have usable results and the batch re-ran one of them; a batch of one unchecked scenario leaves the comparison you made as it is.

## Side menu

The narrow column to the left of the **File outputs** table is split into a top group (run settings) and a bottom group (windows) by a flexible spacer:

- **Save memory** — checkbox that passes `--save-memory` to scenario runs. After the LP is built, polar-high's polars / numpy LP source is dropped, the LP is written to a temp MPS file, and HiGHS solves it in a separate subprocess (via `cmd_solve_mps`) so the solver's working set lives outside the FlexTool address space. Trades ~30-60 s of file I/O per sub-solve for ~5–10 GB lower peak RSS. Also disables warm-LP reuse across cascade iterations (every sub-solve cold-rebuilds).
- **Solver options…** — opens the [Solver options](#solver-options-on-this-computer) dialog.
- **Debug:** **Off** / **Basic** / **Full** — what scenario runs and comparisons pass as `--debug`. **Off** passes nothing. **Basic** passes `--debug=basic`: DEBUG-level engine logging and memory checkpoints. **Full** passes `--debug=full --csv-dump`: Basic plus tracemalloc-backed memory diagnostics (`solve_data/memory_diagnostics.csv`; it slows allocation-heavy phases 2-5 times) and the cascade's processed inputs and the results of every solve or roll (`output_raw/<table>__<solve>.parquet`) kept on disk after the run. With Basic or Full, a comparison with **Dispatch plots** on also draws them for every node.
- **Png settings…** — opens the plot configuration dialog (see [Png settings](#png-settings)).
- **AI assistant…** — opens the [AI assistant](ai_assistant.md), with its settings button next to it.
- **Execution jobs…** — opens the [Execution jobs](#execution-jobs) window.
- **Results viewer…** — opens the [Result viewer](#result-viewer). When the viewer is already open the button relabels to **Update view scenarios**.

### Png settings

The **Png settings…** dialog (titled "Plot settings") sets how the png files of **Scenario pngs** and **Comparison pngs** are drawn; one section serves both:

- **Colors, order...** (at the top) opens the editor of the project's `plot_settings.yaml`: the colours of the entities and categories and the stacking order of the dispatch plots, for every plot, the Result viewer's included (it has the same button). It writes the file only after an edit (then without its comments) and does not change a file it cannot read, but says why. See [Configuration](terminal_workflow.md#configuration).
- **Start timestep** — first timestep to include in the plot range.
- **Duration** — number of timesteps to plot (0 = until the end of the data).
- **Plot config file** (**Change** picks another) — YAML config defining what plots to render and how. The shipped default is the bundled `flextool/schemas/default_plots.yaml`. A file of your own is stored relative to the folder FlexTool was started in, and the runs and the Result viewer read it from there; if it is missing, a run stops with an error naming it and the viewer shows the bundled plots (with a warning in the log).
- **Dispatch plots** — whether a comparison also draws the dispatch time-series plots of the node groups that have `print_dispatch`. In a multi-period scenario the periods follow one another along the time axis (the period names below the time steps), with a gap where a period does not continue the previous one; *Start timestep* and *Duration* count the time steps across the periods, so the default window shows only the start of the first period of a long run. With dispatch plots on, the comparison also draws the ramp envelope and ramp frequency plots of the same node groups (and, with **Debug**, nodes); see [Ramp envelope](results.md#ramp-envelope).
- **Just one file per plot** — render only the first file of a plot that is split into several files (a quick overview).
- **Write plotted data (CSV)** — also write the data drawn in each plot as a CSV file next to its image, with the same name (see [Plotted data as CSV](results.md#plotted-data-as-csv)). A `write_plot_data: true` in the project's `plot_settings.yaml` turns this on whatever the checkbox says; the checkbox then shows as checked and greyed out, with "on in plot_settings.yaml" next to it.
- **Active configs** — checkbox list of named configurations from the chosen file. Only checked configs are rendered.

**OK** saves the settings. The dialog draws nothing: the pngs are made by the **Gen.** button of their row in **File outputs** (or after each run through **Auto-gen**), and the Result viewer does not use these settings.

### Solver options → On this computer

The **Solver options…** dialog sets the log level, the time limit, the scaling, the scaling guard and HiGHS' presolve of the project's runs (saved in the project's `settings.yaml`). **Scaling guard** (`--scaling-guard`) decides what a solve does when its limits and bounds are too far apart for the solver even after FlexTool's scaling: *Default (error)* sends nothing and stops before such a solve, as a terminal run does; *Warn* prints the message and solves; *Off* does not check (see [The scaling guard](dev/scaling.md#the-scaling-guard)). Its **On this computer…** button opens the solver settings of this computer, which are saved in `solver_settings.json` in FlexTool's user settings folder and never travel with a project, a workspace or a database:

- **Solver wrapper** of Gurobi, CPLEX, Xpress and COPT: the full path of a program that starts in front of the solver (for example to hold a floating licence), and its arguments, one per line. OK checks each program and shows what is wrong (a missing file, a relative path, a `.bat` / `.cmd` or PowerShell script). A wrapper set by its environment variable (`FLEXTOOL_SOLVER_WRAPPER_GUROBI`, `FLEXTOOL_SOLVER_WRAPPER_CPLEX`, ...) is shown greyed out: the variable wins. See [Running a solver through a wrapper](solvers/index.md#running-a-solver-through-a-wrapper).
- **Allow solver parameter names that are not in FlexTool's list from input databases** (off by default; greyed out when `FLEXTOOL_ALLOW_UNLISTED_SOLVER_PARAMETERS` is set). See [What the database may set](solvers/index.md#what-the-database-may-set).
- **Trust this workspace's solver option files**: the files of the workspace's `solver_config/` may then name files anywhere and solver servers. The dialog lists the files that differ from FlexTool's defaults; read them first if the workspace came from someone else. FlexTool ticks this by itself for a workspace whose `solver_config/` it created. The tick trusts this folder as the dialog found it when it opened (if a file changed before OK, nothing is saved and the dialog says which file): a folder put at its path later is not trusted, and a file changed later is trusted only when your account wrote it and no other account can change it. The box shows unticked, with the reason, when the folder was replaced or such a file changed; tick it again to trust them as they are. The terminal twin is `flextool-trust-workspace <folder>`. See [Which option folders are trusted](solvers/index.md#which-option-folders-are-trusted).
- **Trust this project's solver option files** (shown with a project open): the same for the project's own `solver_config/`, whose files the project's runs use ahead of the workspace's. The dialog lists its edited files, and each received file that waits for review (`<solver>.opt.review`, see [Sharing a project](#sharing-a-project)) with "Review this file: it came with an imported project". FlexTool ticks this by itself for a project it created, and when it opens a project whose `solver_config/` is missing or holds only FlexTool's defaults and no received file waits for review; an imported project's shipped files are never trusted until you tick it. OK writes each box only when you changed it, and changes only that folder's entry: the other folders on the list are kept. Spaces at the ends of a wrapper argument line are removed; the run log shows the wrapper program and the number of its arguments only.

## Execution jobs

The **Execution jobs** window is a separate `Toplevel` dedicated to queue management. It coexists with the main window — actions in the main window keep working while the jobs window is open. It opens from **Execution jobs…** in the side menu or a click on the progress beside the run button; with *UI settings → Open the execution window when a run starts* it also opens by itself when a job starts. It opens beside the main window when there is room, else at the right edge of the screen, on the running job (its log shows at once). **Close** closes it at any time: the jobs go on. A dialog that is open stays above it.

### Resource controls

The top of the window holds five spinboxes and the **Memory guard** switch, their names on one row and the controls under them; each spinbox is a per-project setting persisted to `settings.yaml`. Their defaults are deliberately conservative — one job at a time, one thread per run, auto-budget — so the GUI never starves the host machine by default:

| Control | Default | Meaning |
| --- | --- | --- |
| Max. parallel executions | **1** | Number of scenario subprocesses that may run concurrently. |
| Threads per run | **1** | Threads of each run: FlexTool's data processing and the solver (every solver's thread count: HiGHS, Gurobi, CPLEX, Xpress, COPT; it replaces the value in the solver's option file). Passed to each subprocess as `--threads`; runs executed in parallel each use this many. |
| Memory budget/job (GB, 0=auto) | **0.0** (auto) | Soft target. Jobs are allowed to exceed it when memory is available. Only enforced when free RAM drops below the reserve **and** swap growth reaches the allowance — the watchdog then kills whichever running job is most over its budget. In **auto** mode, every successful run records its measured peak × 1.05 as the budget for the next run, persisted under `scenario_resource_history`. First-run fallback is `(system memory − reserve) ÷ max parallel jobs`. |
| Min free RAM (GB) | **0.5** | Floor for system free memory. The watchdog acts only when this floor is breached **and** the swap allowance is exhausted. |
| Allow swap (GB) | **0.0** | How much swap **growth** to tolerate, measured since FlexTool started (pre-existing swap is ignored). 0 means kill as soon as free RAM dips below the reserve. |
| Memory guard | **On** | Off, nothing is killed for memory (Allow swap is then greyed out); the limit on starting new jobs stays. For this session only: it is on again the next time the project opens. To start one waiting scenario past the memory limit, use **Force start selected** instead. |

Together these settings let FlexTool absorb oversized-scenario pressure without taking the host system down.

### Memory enforcement

On all platforms the in-process `MemoryWatchdog` (5-second poll) is the sole memory enforcer. It tracks per-job peak RSS and kills the most-over-budget running job only when free RAM falls below **Min free RAM** *and* swap growth reaches **Allow swap**. A job killed for memory shows "(!)" after its Peak GB value. On Linux every job is launched via a transient `systemd-run --user --scope`; the `FLEXTOOL_SLICE` environment variable can place the scope in a user-defined cgroup slice (e.g. `heavy.slice`) for scheduling isolation. No `MemoryHigh` / `MemoryMax` property is set — they would stall or abort large polars `collect_all` calls. Windows and macOS launch the subprocess directly.

### Jobs table and progress pane

The horizontal split has the Jobs tree on the left and a per-job log on the right; the sash position is persisted globally. The jobs tree has columns Status icon (▶ running, … waiting, ✓ done, ✗ failed or stopped), source `#`, Scenario, Peak GB, and Timestamp. Failed and stopped rows are red, a run with warnings that change what the model did is orange (as in **Executed scenarios**), and a waiting job set to force start is amber; a selected row keeps its colour on the selection's blue. The colours have a light and a dark theme value.

A status label at the bottom of the window shows the progress, as beside the run button, then `running/max threads | used/total GB`, e.g. `3 to run · 1 running | 1/1 threads | 4.0/16.0 GB`. Jobs waiting for a free thread are the normal queue. When waiting jobs are held back by free memory the label appends `| Memory limited` (admission blocked by the reserve), and with the memory guard off `| Memory guard OFF`; then the label text turns theme-aware red — `#c62828` on the light theme, `#ff6b6b` on dark / OS-theme. The colour clears as soon as there are no waiting jobs or the limit is no longer active.

The spinboxes take only numbers as you type (a decimal point in the GB fields).

### Per-job actions

- **▲ / ▼** (or **PgUp / PgDn**) — reorder pending jobs.
- **Force start selected** — let the selected waiting scenarios start ahead of the queue as soon as a slot of **Max. parallel executions** is free, without the free-memory check (the memory guard still applies); press it again to cancel. Such a row is amber until it starts.
- **Kill selected** — terminate selected running or pending jobs.
- **Remove selected** — drop finished or killed rows from the list.
- **Pause executions / Continue executions** — pause the scheduler so already-running jobs finish but no new ones start.
- **Kill all** — terminate everything that is running or pending.
- **Copy log text** — copy the selected lines of the log, or the whole log when none are selected.

The log pane appends lines as the selected job produces stdout and auto-scrolls only when the user is already at (or near) the bottom; scrolling up to read older output suppresses the auto-scroll.

## Result viewer

The **Result viewer** is its own window. It reads scenarios directly from parquet, so navigation is live and is **not** constrained by the Png settings (start timestep, duration, etc.); the Png settings only affect pre-rendered PNG output.

| Key | Action |
| --- | --- |
| S | Focus the Scenarios list |
| P | Focus the Plots list |
| ↑ / ↓ | Navigate scenarios / plots |
| PgUp / PgDn | Previous / next file of the plot ("File n/m") |
| ← / → | Previous / next file, like PgUp / PgDn, except in the lists and text fields: in the Plots list → opens a group or moves to the variant grid and ← closes a group or goes to its parent; in the variant grid they choose the previous / next variant; in the Scenarios list they scroll; in the Duration box they move its cursor |
| Enter | In the Duration box or on the Start slider: back to the Plots list |
| Ctrl-A | Select all comparison rows |
| Alt-↑ / Alt-↓ | Reorder comparison rows |
| Tab | Cycle focus between the three panes |

The **Single**, **Comparison**, **Dispatch** and **Network** buttons next to the file arrows choose the view. **Network** draws the nodes of the scenario's input database at their location, which it reads from node parameters `latitude` and `longitude` (or `lat` and `lon`); FlexTool's input data does not define them, so without them the view says which nodes have no location. It needs the Python package `networkx` (the `viewer` extra).

The Plots list shows the plot groups and their plots by name. Their order comes from the `group` and `order` numbers of the plot settings (`default_plots.yaml`, or your own), except that the **Storages** group (10) comes after **Nodes** (7); the numbers are not shown, but they still identify the plot the viewer remembers between sessions. Its rows are 0.8 × the height of the other lists' rows, so more plots fit on screen. The letters next to each plot are its variants, other views of the same result; click a letter (or move to it with →) to show that view. The plot settings define them; in the shipped `default_plots.yaml` they are:

| Letter | View |
| --- | --- |
| `p` | one value per period (bars) |
| `a` | the total over all periods |
| `h` | each time step (stacked areas or lines over time) |
| `w` | weekly averages over time |
| `l` | each time step, one line per item |

Hovering a letter or the plot name lists the plot's variants with their units and scope. A greyed letter has no data in the selected scenario. A greyed plot name has no data in any variant: the scenario does not have what the plot shows (no storage, no reserve, no investment, …), and the arrow keys skip it.

In **Dispatch** mode a selector next to the time range chooses what the selected node or node group shows: **Dispatch** (the stacked flows), **Ramp envelope** (how much the flows could still change toward the next step, over the Start / Duration window, with the demand ramp as a solid yellow line and the net-load ramp as a dotted black one) or **Ramp frequency** (a histogram of how fast the net load and the demand change, over every period of the selected scenario). See [Ramp envelope](results.md#ramp-envelope).

Click the **Results viewer…** button in the side menu, or **View results** in the right-click menu of an executed scenario, to open it. Closing the main window also closes the viewer.

Two behaviour notes worth knowing:

- **Style scoping.** The plot tree's selection highlight is mapped on a dedicated `PlotTree.Treeview` ttk style, so opening the viewer no longer overwrites the main window's global Treeview selection colours. The main window's blue selection survives a viewer open / close cycle.
- **Off-UI-thread figure builds.** Plan-path figure construction (`build_figure_from_plan`) runs on a background executor. Most plots are essentially instant, but bar plots with hundreds of items per file can take tens of seconds; running them off the Tk main thread keeps the GUI responsive during the render and avoids the "freeze" the user would otherwise see.

## Display and fonts

All text-rendering widgets share six named Tk fonts that are configured at startup from `GlobalSettings.font_size_pt` (body / menu / text — default 9 pt) and `GlobalSettings.code_font_size_pt` (`TkFixedFont` used by logs; 0 = auto = the body size). Headings are body + 1 pt bold; tooltips are body − 1. Sizes are points, so Tk's scaling factor DPI-scales them (on Linux they are given to Tk in pixels when the DPI is capped, see below).

**Display scaling.** At startup FlexTool finds the display DPI and sets Tk's scaling to DPI / 72 pixels per point; the theme's own fonts, which are given in pixels for 96 DPI, are multiplied by DPI / 96, so both kinds of text grow together. The DPI is `FLEXTOOL_DPI` when set; on Windows the system DPI (the display scale); on Linux the desktop's `Xft.dpi` (which GNOME, KDE and Xfce set from their text scaling: 120 at 125 %), else `GDK_SCALE` × 96, else the DPI of the monitor from `xrandr`, else the X server's DPI — these last three never below 96. On Linux the DPI the X server reports is not used while `Xft.dpi` is set: it comes from the screen's physical size (208 on a 4K laptop panel, say) and is not the desktop's scale. Without `FLEXTOOL_DPI`, on Linux the DPI is also capped so that FlexTool's 100 % layout (about 1280 × 800 pixels with the desktop's panel and the title bar) still fits the primary monitor: at most 96 DPI on 1366 × 768, 130 on 1920 × 1080, 173 on 2560 × 1440 (the desktop's text scaling applies to every monitor, so a 200 % setting meant for a 4K panel would otherwise not fit a 1080p one). The Tk fonts are then given in pixels, because Tk draws a font size in points at `Xft.dpi`, and on Linux the font size setting (UI settings → UI font size) scales the theme's fonts too, so it changes all text. On macOS Tk scales by itself.

**Result viewer layout.** Without a saved position the Scenarios / Plots column takes a quarter of the viewer's width (at least 32 characters, at most half); a divider dragged off that default is saved when the viewer closes, and **Reset window layout** forgets it. A plot's `subplots_per_row` and its drawing width are maximums on screen: a line, area or bar plot uses fewer columns when they would not fit the plot area without a horizontal scroll bar (the same subplots in more rows), then (at one column) narrows its drawing area, to at least 3 inches; below that the plot area scrolls. Horizontal bar plots narrow their bars, and the dispatch, ramp envelope and ramp frequency plots their drawing area, the same way. Labels and legends keep their size. It goes back to more columns and the full width when the viewer is made wider. Heights are maximums too: the subplot height of a line or area plot (`base_length`), the value axis of a vertical bar plot (`base_length`) and the drawing area of a dispatch, ramp envelope or ramp frequency plot shrink until the plot fits the plot area without a vertical scroll bar, to at least 2 inches; titles, labels, legends and the bars' thickness keep their size. When the subplot rows do not fit even at 2 inches, the file is shown as pages of fewer rows (the File buttons step through them; the ramp frequency plot pages its periods), and a single row taller than the plot area scrolls. Horizontal bar plots keep their height (it comes from the number of bars, whose labels set the bar spacing): their rows that do not fit are pages, and a single subplot taller than the plot area scrolls. A plot with `fixed_layout: true` in its plot settings (the *NodeGroup indicators*) keeps its columns and all its rows on one page: it narrows and shrinks to 3 and 2 inches, then scrolls. A plot split into files (`f` in `map_dimensions_for_plots`, e.g. one file per node group) shows each file as its own pages, titled with its member. The plot text is drawn at the size of the GUI text of the plot list. A plot never grows beyond its configured size. The plot is redrawn when a resize changes what fits. The PNG files keep the configured sizes.

Changing the size via **UI settings → UI font size** calls `setup_fonts` and recomputes the Treeview row heights (and the Plots list's tighter one) live — every widget that uses the named fonts updates without restart. The new size is persisted to `projects/projects.yaml`.

**Per-monitor DPI.** When the main window is moved between monitors with different scaling factors, the `<Configure>` handler reads `winfo fpixels 1i` and, if the effective DPI has changed by more than 10 %, re-applies the configured font sizes so points render at the new DPI. Already-placed widgets keep their pixel positions until the user resizes or re-opens the window; this is intentionally a partial fix — it beats leaving text frozen-tiny or frozen-huge until restart. If auto-detection picks the wrong monitor, setting `FLEXTOOL_DPI` at startup forces a value.

## Sharing a project

A project can be sent to another computer as one file, `<Name>_<YYYYMMDD>.flextool.zip`. In the project dialog (**Projects…**) select the project and click **Export…**:

- **Always in the package** (greyed): the input sources, `settings.yaml` without the settings of this machine (execution limits, parallel executions, learned memory budgets), `plot_settings.yaml`, and the solver option files the project's runs use: per solver the `<solver>.opt` of the project's `solver_config` folder, else the workspace's (only the five solver files `highs.opt`, `gurobi.opt`, `cplex.opt`, `xpress.opt`, `copt.opt`; an unedited FlexTool template is left out, since it holds the default options).
- **Copy external input files into the package** (on by default): input files that the project reads from outside its folder are copied into `input_sources/` of the package. They keep their source numbers, so a shipped result `base_2` and a re-run of the same scenario on the other computer pair up.
- **Result runs**: tick the runs to include, or use **None** / **All**. The size of each run is shown, and the total is the uncompressed size (parquet files barely compress). A run whose input file changed after the run is marked *input changed after the run* in amber: its results do not match the input being shipped. The package lists such runs. A run that is still being written — by this window, Spine Toolbox or the terminal, as its run record says — is marked *running* in red and cannot be exported until it ends. The viewer's shared y-axis ranges (`output_parquet/_axis_bounds.json`) go with the package cut to the ticked runs, so the names and ranges of the other runs stay home.
- The run records: each result run has a run record (`_run_status.json`) and a run log (`_run.log`) that show this computer's folder paths, user name and host name. **Remove this computer's folder paths, user name and host name from the run records, and leave the run logs out** is on by default: the project folder becomes `<project>`, the home folder `~`, other folders `<path>/`, and the host and user `<host>` / `<user>`; the verdict, times and solver stay. Untick it to ship the records and logs as they are.
- Only the input sources of `input_sources/` go into the package: a backup there (such as the copy an Excel update keeps, `model.v68.bak.xlsx`) or any other file is left out, and the dialog lists what is left out.
- Plots, CSV and Excel outputs, `results.sqlite` and the scratch folders (`work/`, `converted/`, `intermediate/`) are not packaged. The plots and the CSV and Excel outputs are made again from the results on the other computer; `results.sqlite` is written only when a scenario runs, or with `flextool-write-outputs --write-methods spinedb` from the terminal.

A `.sqlite` input that a program may be writing to (it has a `-journal` or `-wal` file next to it) is copied through SQLite, so the package holds a consistent database; otherwise it is copied byte for byte and keeps its SHA-256. A file that changes while it is being copied stops the export, and an input open in Excel is noted. File names that Windows cannot hold (`CON`, `NUL`, `COM1`…, the characters `< > : " | ? *`, a trailing dot or space, two names that differ only in case) stop the export with the names to change, because a package must unpack on Windows, macOS and Linux. When the package file exists already, Export asks before replacing it. The plot settings travel as they are: if they hold a folder path of this computer, the receiver has to change it. A solver `.opt` file with an option that names a file or folder by its path, or that connects the solver to another computer (a server, cloud or licence service, or its password), or that sets a CPLEX name starting with `set` (which a run refuses), is left out of the package: the dialog names the file and its lines before and after the export (a server option's value shown as `<hidden>`); remove those lines (or send the file another way) to ship it.

Export is refused while the project has running or pending jobs. Frozen databases go into the package as they are and stay frozen. A `manifest.json` in the package records the FlexTool, polar-high, HiGHS, polars and spinedb_api versions, the data version and frozen marker of each input database, and the SHA-256, size and modification time of every file.

To check a package before you send it or after you receive it, click **Verify…** and pick the package: the dialog shows the project, the FlexTool and library versions it was made with, the data version of each database, the result runs and the warnings, and whether every file matches its checksum (a damaged file is named in red). Nothing is unpacked.

To import, click **Import…** in the project dialog (**Projects…**) and pick the package. The dialog shows the project name, when and with which FlexTool it was made, the data version of each database and the result runs, without unpacking anything. The name is filled in from the package; when a project of that name exists (compared without case), the first free `<Name>_2`, `<Name>_3`… is suggested, and **Import** stays disabled while the name is taken. Warnings are shown in amber: a package made with a newer FlexTool (results and inputs may use features this version lacks), and databases that are migrated when the project opens (FlexTool asks first for a frozen one, as for any frozen database). A database newer than this FlexTool cannot be opened, and Import is disabled until FlexTool is updated. An input that was outside the project folder and not copied in is named: its scenarios cannot be run again until the receiver adds that file. Every checksum, every name and the free disk space are checked before anything is written; files keep their modification times, so the results are not reported as made from a changed input (a FAT32 disk keeps times only to 2 s, so there a result can show as made from a changed input). On success the new project opens; an import that was stopped leaves a hidden `.<name>.partial` folder, which is not listed as a project and is removed by the next import of that name.

The shipped solver options are unpacked to `solver_config/` in the project, where the project's runs use them ahead of the workspace's, file by file (delete a file there to use the workspace's); the workspace's own `.opt` files are never changed. A package carries solver options only in its top-level `solver_config/`: import refuses one with a `solver_config` folder anywhere else (in any spelling), and export leaves such a folder inside the project out (the export dialog lists it with the other files it leaves out). An imported project is not one this computer set up, so its runs give the shipped files the input database's rules (a file option takes only a plain file name; no server or licence settings; only parameter names in FlexTool's list) until you tick "Trust this project's solver option files" (Solver options → On this computer, with the project open). A shipped file with a line those rules refuse (an option that names a file or folder by its path, that connects the solver to another computer, a parameter name not in FlexTool's list, a CPLEX name starting with `set`) is kept as `<solver>.opt.review`, which no run reads: the import message names its lines. To use such a file as it is, read it, rename it to `<solver>.opt` and tick that box. Copying a shipped file into the workspace's `solver_config/` makes it trusted there (when the workspace is): read it first. The import message also says whether the shipped files differ from the workspace's, with the lines that differ. The same can be done from the terminal with `flextool-project` (see [Sharing a project](terminal_workflow.md#sharing-a-project)).

## Where things live on disk

- `projects/projects.yaml` — global settings (theme, font sizes, last project, jobs-window sash).  FlexTool writes this file and `settings.yaml` whole through a temporary file, so a crash never leaves half a file; a file it cannot read is kept as `<name>.damaged-<date>-<time>` before the defaults are used (for a project, the message list says so).
- `projects/<project>/settings.yaml` — project settings: Auto-gen flags, the Debug level and the Save-memory checkbox, per-project `execution_limits` and `max_workers`, `input_source_numbers`, `bare_output_owners`, `scenario_resource_history`, viewer state.
- `projects/<project>/input_sources/` — `.xlsx` and `.sqlite` input files.
- `projects/<project>/solver_config/` (optional) and `solver_config/` in the FlexTool workspace (the folder FlexTool is started from) — the solver option files (`highs.opt`…) that every run and calibration started from the GUI uses, file by file: each solver's file comes from the project's folder, else the workspace's, else FlexTool's default (the GUI passes both folders to each run as `--workspace-solver-config-dir`, so it does not matter where a project's input database is); `$FLEXTOOL_SOLVER_CONFIG_DIR`, set before the GUI starts, replaces the workspace's folder (the project's stays first). The files of each folder are trusted (full file paths, server settings) only when this computer set up its workspace or project: for the workspace, FlexTool created its `solver_config/`, or found only its own default files there, or you ticked "Trust this workspace's solver option files" (Solver options → On this computer). Otherwise they get the input database's rules, file by file; see [Which option folders are trusted](solvers/index.md#which-option-folders-are-trusted). The folders of `$FLEXTOOL_SOLVER_CONFIG_DIR` are trusted. Each run copies the files it used to `projects/<project>/work/<run>/solve_data/solver_config/`. An imported project has the options it was shipped with in its `solver_config/`.
- `output_parquet/<scenario>_<src#>/` — canonical results, always written. New writes always carry the `_<src#>` suffix so the folder name itself records which source produced it. Pre-existing bare-name folders from older projects are still readable via `bare_output_owners`; the GUI flags rows whose source no longer exists as **orphan**.
- `output_plots/<scenario>_<src#>/` — PNGs from scenario plots.
- `output_excel/output_<scenario>_<src#>.xlsx` — Excel export of one scenario, named after its result folder (before FlexTool 4.4, `output_<scenario>.xlsx`, shared by all sources of the scenario).
- `output_csv/<scenario>_<src#>/` — CSV export of one scenario.
- `output_plot_comparisons/` — comparison plots.
- `compare_<N>_scens.xlsx` in the project folder — the comparison Excel workbook of `N` result folders, from the **Gen.** button and from the comparison made after a batch alike. Two comparisons of as many folders write the same file; **Open** opens the one the last comparison wrote, which the project settings record (`comp_excel_workbook`).
- `output_parquet_comparison/` — parquet feeding the comparison plots and viewer.

## See also

- [Install with FlexTool GUI](install_gui.md)
- [Interface overview](interface_overview.md) — which interface to pick
- [Terminal CLI](terminal_workflow.md) — headless / CI usage
- [Excel interface](excel_interface.md) — the parallel spreadsheet editor
- [Spine database](spine_database.md) — the SQLite input format
- [Spine Toolbox](spine_toolbox.md) — the workflow alternative
- [Architecture](dev/architecture.md) — what runs under the hood
