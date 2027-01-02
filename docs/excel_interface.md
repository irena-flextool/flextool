# Excel as input/output

FlexTool stores its data in Spine SQLite databases. The default editor is the
[Spine database editor](spine_database.md), but the same data can also be
round-tripped through a single Excel (`.xlsx`) workbook. The *modelling
content* is identical regardless of which editor you use — only the editing
UX changes. The same workbook can be exported, edited, and re-imported any
number of times.

!!! note "Excel is a stand-in for any compatible spreadsheet"
    Everywhere this page says "Excel", LibreOffice Calc works the same way.
    FlexTool reads and writes the OpenXML `.xlsx` format directly via
    `openpyxl`; no Microsoft Office installation is required at any step.

## When to choose Excel over the database editor

- You like to keep your scenario data in spreadsheets.
- You want a single, self-contained file for review and
  for sharing.
- You are doing bulk edits — copy/paste, fill-down, find-and-replace — that
  are awkward in the relational editor (although you can copy paste from
  spreadsheet to the Spine DB editor)
- You need to hand the file to a collaborator who does not have Spine Toolbox
  installed.

If none of these apply, stay in the Spine database editor: edits are
type-checked and committed directly to the DB, with no export/import step.

## The export, edit, import loop

```mermaid
flowchart LR
    DB[(Spine SQLite<br/>input DB)]
    DB -->|export| PICK{Parameter-group<br/>picker}
    PICK -->|template.xlsx| EDIT[Edit in Excel<br/>or LibreOffice]
    EDIT -->|import| DB2[(Spine SQLite<br/>input DB)]
    DB2 --> RUN[Run scenarios]
```

Exporting produces a workbook whose every sheet carries the metadata needed
to read it back later (the *v2 self-describing* format). Edit the file in
any spreadsheet, then import it into a fresh or existing Spine DB. Sheets
that were dropped during export — for example because their parameter group
was unchecked — simply remain absent from the workbook and are not touched
on import.

## Exporting to Excel

### Your model, from the FlexTool GUI

Select a `.sqlite` input source and press **Convert** (or right-click it →
**Convert**). FlexTool exports the database to `<name>.xlsx` in the
project's `input_sources` folder, and the workbook takes the database's
place in the input sources: the database is **moved** to the project's
`converted` folder, so nothing is lost, but it is no longer listed. To keep
the database as the input source and get a workbook beside it, use the
[terminal export](#from-the-terminal) instead.

Tick **Only needed sheets and parameters** in the question for a short
workbook: the sheets without data rows and the parameter columns without
values are left out (`--omit-empty-sheets` and `--omit-empty-columns`
[below](#from-the-terminal)). A sheet that only names entities stays, as
the model needs them. The import gives the same database as that of the full
workbook. Leave it unticked when you want to fill in sheets that are empty now.

To get back a sheet that was left out, **Convert** the workbook to a database
and that back to Excel with the box unticked. You can also add the sheet by hand,
under its usual name and with its usual heading rows (copy them from a full
workbook): the import reads it, and **Update to current version** keeps it.

### An empty template, from the FlexTool GUI

In the **Add input source** dialog, choose **Add empty FlexTool input
Excel**. This makes a new, empty workbook from FlexTool's template; it does
not export an existing model. The GUI asks which
[extensions](flextool_gui_interface.md#database-extensions) the workbook
gets, then reads the template's parameter groups and opens the **group
picker**:

- The picker is **DB-driven** — the checkbox list is built from the input
  DB's actual schema, so it always matches the parameters the running
  FlexTool version knows about.
- The **required** groups for a functioning model — `timeline`, `model`,
  `solve_basics`, `basics` — are pinned to the top, highlighted, and
  pre-checked. A hover tooltip explains why they are recommended.
- Bulk buttons let you switch between **Select all**, **Required only**, and
  **Clear all**.
- Colours follow the active ttk theme, so the picker stays readable in
  both light and dark modes.

!!! tip "Smaller is usually better"
    Unchecking groups you don't intend to edit produces a slimmer workbook
    with fewer sheets to navigate. You can always re-export with more
    groups later — the underlying DB is unchanged.

After clicking **OK**, the workbook is saved into your project's
`input_sources` directory.

### From the terminal

`cmd_export_to_tabular` exports any FlexTool database (your model or a
template) and leaves the database where it is:

```bash
python -m flextool.cli.cmd_export_to_tabular \
    sqlite:///input_data.sqlite \
    input_template.xlsx
```

The workbook holds every value of the database (with `--groups`, of the listed groups). When a value has no place in
it, no workbook is written and the message names the value and the reason: the parameter does not take a value of that
type, a cell cannot keep the value (a text with a space at its start or end), or the value cannot be read. Only a
Spine time series that repeats or ignores the year, which FlexTool cannot read, is left out with a warning.

The database must be one that this FlexTool can run. [Upgrade](terminal_workflow.md#migrate-database-schema) an older
one first, and set changed parameter defaults back (the message names them and the command that does it). The whole
database is exported: an address with a scenario or alternative filter is refused.

Useful flags:

| Flag | Effect |
|------|--------|
| `--groups timeline,model,solve_basics,basics` | Restrict to the listed parameter groups (same semantics as the GUI picker). Sheets that lose all their columns are dropped, unless listed in `always_include_with_groups` in `export_settings.yaml`. |
| `--include-advanced` | Include advanced sheets (solve sequences, periods available, stochastic data) even when empty. |
| `--omit-empty-sheets` | Leave out the sheets that have no data rows, advanced ones included, for a shorter workbook of an existing model. A row that only names an entity is a data row, so the import gives the same database. The `navigate`, `scenario` and `alternative` sheets always stay, and so do those listed for a selected group in `always_include_with_groups`. To get back a sheet that was left out, import the workbook and export the database without the flag, or add the sheet by hand with its usual heading rows. |
| `--omit-empty-columns` | Leave out the parameter columns that have no value on their sheet, for a narrower workbook of an existing model. The reference list to the right of each sheet still names every parameter: to add one, insert a column before the blank column and type its name in the parameter row and its data type in the data type row. A sheet with no values at all keeps its columns. |
| `--units-row` | Show only each parameter's unit (MW, CUR/MWh, `-` for a share; empty for a choice or a name) in the first row of the parameter sheets, labelled `unit`, instead of the description bracket (`[MW]`, `[choice]`). The full description is in the notes as without it. |

A realistic minimal-template export:

```bash
python -m flextool.cli.cmd_export_to_tabular \
    sqlite:///input_data.sqlite \
    starter.xlsx \
    --groups timeline,model,solve_basics,basics
```

## Editing in Excel or LibreOffice

The exported workbook uses the **v2 self-describing** format. Each sheet
embeds its own header describing what it contains:

- A **definition row** labels each column (`alternative`, `entity: node`,
  `parameter: ...`, `index: ...`, etc.).
- A **definition column** labels metadata rows (`description`,
  `data type`, `parameter`, ...).
- Their intersection — the **crossing point** — is auto-discovered by the
  reader, so adding rows or columns above the data block is safe as long
  as the header keywords stay intact.

A few practical notes:

- The header rows and the key columns (alternative, entity, index) stay in view while you scroll; the
  definition column scrolls away. Every other parameter column has a slightly different background.
- The parameter columns are ordered by parameter group; the name of each parameter has its group's colour.
  Every group after the first is an Excel outline group (the +/- buttons above the column letters). A group
  with no value on the sheet starts collapsed; open it with +.
- The `index:` column holds the index of the sheet's maps (period, time step, solver argument, ...). When the
  parameters of one sheet have different index names, an `index name` row under the data types gives each
  column's own.
- The rows of a map or an array are in its order, and the import keeps the row order: the order of the time steps
  of a timeline, of a solve's periods and of `market_stages` is the order of their rows, whatever the names (`t1`,
  `t2`, …, `t10`). The maps and arrays of one entity in one alternative share rows; one whose order differs from
  the others' (or an array that repeats an element) is on rows of its own below them. One exception on import: a
  level of a ladder or of a multi-index map whose keys are all whole numbers (the tiers `1`, `2`, …, `10`) is put
  in numeric order.
- Two cell texts stand for values that have no cells of their own:
    - `(null)` is a null value, which clears the value of a lower-ranked alternative of the scenario. In a row
      with an index it is a null entry of that map; in a row without one (or whose index cell is `(null)` too,
      as on the time-series sheets) it is the whole value. An array takes no null entry: the run stops with a
      message that names it.
    - `(empty)` is an empty array or map (`solve.contains_solves` with no solves, `solve.fixes` that fixes
      nothing), in a row without an index or whose index cell is `(empty)`. In a column of texts it is an empty
      text: a blank cell is no value.

    A column with a dropdown list accepts only its choices when typed: paste `(null)` there. The export writes
    each whole null or empty value once, on the first sheet of its parameter. Two kinds have no place in a workbook
    and stop the export with a message: a null at an outer level of a multi-index map (a whole period of a
    period-and-time map; leave the period out of the map in the database), and a null or empty value of a
    parameter that has only a ladder sheet (the commodity price ladders; remove it in the database).
- The sheet with a class's `entity existence` column (its first constant sheet, a link sheet, or for `timeline`
  its periodic sheet) has an `entity description` column next to it: the description is on the entity's first
  row. The `scenario` sheet has a `description` row below the alternative rows.
- A parameter that takes a ladder of tiers, each with a `price` and a `quantity` (the commodity price ladders, the
  compliance fees `fee_above` / `fee_below` of a user constraint and of a profile, the four compliance fees of a
  flow group and the two of a CO2 cap), has a ladder sheet of its own: an `index: tier`
  column (with an `index: period` column before it when the ladder changes by period), the columns `price` and
  `quantity`, and a `ladder` row above the column names that names the parameter. The sheet is named
  `<class>_<parameter>` (`constraint_fee_above`, `unit_node_profile_fee_below`, `group_fee_above_co2_max_annual`),
  the commodity ladders after their parameter (`price_ladder_annual`). Where `<class>_<parameter>` is longer than
  Excel's 31 characters, the name is shortened: `group_fee_above_co2_max_cumul`, and for the flow-group fees
  `fg_fee_above_max_cumul`, `fg_fee_below_min_cumul`, `fg_fee_above_max_inst` and `fg_fee_below_min_inst`. A tier without a `quantity` (unlimited) has a blank cell there. The import reads the
  parameter from the `ladder` row, so the sheet name may change. A fee
  given as a number, a period map or a time series is on the class's own sheets (`constraint_sense_c`, `_p`, `_t`;
  `group_c` / `group_p` for the CO2 fees),
  a fee over period and time on a multi-index sheet (`constraint_sense_s_fee_above`), which an export makes when the
  database holds such a fee.
- A map of several index levels is on a multi-index sheet with one `index:` column per level, `<class>_s` (with
  `_<parameter>` added when the class has several such parameters, or for some parameters always, such as
  `node_s_inflow`). One sheet holds maps of one number of levels: the
  period + time maps of a parameter that also takes stochastic maps (branch, analysis time, time) are on
  `<class>_pt` (`_pt_<parameter>`). For a class with several dimensions (such as `reserve__upDown__group`), the
  entity takes one header row per dimension.
- The description row shows the unit of each parameter, the bracket its description starts with (`[MW]`,
  `[choice]`). The full description is in the note (comment) on that cell and on the parameter name: hover over
  either to read it. The parameter reference right of the data, a white box, shows each description in full, formatted:
  each line on a row of its own (a line of more than 120 characters goes on in the next rows), so the rows of the data keep
  their normal height.

- Sheets whose parameter group was not selected at export time are simply
  absent. Re-export later if you decide to start editing them.
- When **any** parameter on a sheet carries a database default, a
  **default-value row** is rendered above the data. `Map`- and `Array`-
  typed defaults are stringified for display; do not edit this
  row: the import ignores it, and the new database has FlexTool's defaults.
- The `alternative` sheet lists every alternative of the database with its description, also one that holds no
  data and is in no scenario, so the import gives them all back. Add a row to add an alternative; an alternative
  that the data or the `scenario` sheet names is added also when it is not listed there. A workbook of an
  earlier FlexTool has no such sheet and still imports.
- A `navigate` sheet names every sheet of the workbook with a link to it, and the schema
  version is recorded there as well. The importer skips `navigate` and
  `version` on read.
- Tab colours mirror the navigate groups configured in
  `export_settings.yaml`, which makes related sheets easy to spot.

!!! warning "Locale and scientific notation"
    LibreOffice and Excel can disagree on number locale (comma vs. dot)
    and on whether very large or very small numbers are rendered in
    scientific notation. If you exchange files across both tools, lock the
    spreadsheet locale to one convention (typically English/US) and the
    column format to plain `Number` for data columns.

!!! note "Number precision"
    The export writes every number exactly, so a value such as 0.30000000000000004 reads back unchanged.
    LibreOffice keeps only 15 significant digits when it saves an xlsx file again, so a workbook re-saved in
    LibreOffice reads back such values rounded to 15 digits.

## Importing edited data back

!!! note "Workbooks from FlexTool 4.7.1 need FlexTool 4.7.1 or later"
    A link sheet (a relationship without parameters, such as `group_node`) has `alternative` and
    `entity existence` columns when an entity is switched on or off in an alternative. FlexTool 4.7.0 reads those
    cells as part of the entity names, so it loses the memberships and their activity. Import such a workbook
    with FlexTool 4.7.1 or later.

### From the FlexTool GUI

Add the edited `.xlsx` as an input source via the **Add input source**
dialog. The GUI treats a workbook the same way it treats a Spine DB input
— when a scenario runs, FlexTool reads the workbook and feeds the merged
data to the engine. If you prefer a persistent DB, use the **Convert**
action to materialise the workbook into a Spine SQLite file once, then
keep editing the DB directly.

### From the terminal

For v2 (self-describing) workbooks — the canonical format going forward:

```bash
python -m flextool.cli.cmd_read_self_describing_tabular_input \
    edited.xlsx \
    sqlite:///input_data.sqlite
```

This import first deletes the data of the target database (entities, alternatives, scenarios and parameter
values) and then writes the workbook's data. To add a workbook's data to a database instead, give `--no-purge`:
see [How to replace a dataset and keep the old one as an alternative](how_to/outputs.md#how-to-replace-a-dataset-and-keep-the-old-one-as-an-alternative).
The workbook and the database must be at the same data version: for another one the import stops before it changes
anything.  An older workbook goes through `cmd_read_tabular_input` (below), or is updated first (*Update to current
version…* in the FlexTool window).

Sheets of your own (calculations, notes) can stay in the workbook: the import leaves out every sheet that is not a
FlexTool sheet and names them in one line of its log.  If a sheet you meant to import is named there, its
definition rows (the rows above the data that the export wrote) were changed.

The import checks the whole workbook before it writes anything.  When the database refuses some items (a parameter name it
does not have, say after a header was edited, a row without an alternative, a time step that stands twice in a series, a constant that
stands on two rows with different values, or a `NaN`), it lists them with their sheets and cells and says how much the rest is:

```text
The database refuses 12 items of the workbook:
  - sheet 'node_c', cells H5 to H14, H29: node has no parameter 'penalty_upp' (did you mean 'penalty_up'?) (11 items)
  - sheet 'node_c', cell F7: node 'west', parameter 'node_type' (alternative 'base'): 'ballance' is not in the list of node_type: balance, balance_within_period, commodity
The rest that can be written: 585 values, 226 entities, 22 alternatives and 40 scenarios.
Write the rest, without the refused items?  Otherwise nothing is written. [y/N]
```

What needs a refused item, such as the values of an entity that is refused, is listed below the refused items and left out with
them.  A long list is shortened in a terminal; the whole one is then in the file `<workbook>.refused.txt` beside the workbook.

Only `y` writes the rest.  Otherwise, also after Ctrl+C, the database stays as it was, also with its old data.  In the FlexTool
window a dialog asks the same.  Where nobody can answer (Spine Toolbox, a script), nothing is written and the command ends with
the list and exit status 3 (so do `flextool-read-tabular-input` and `flextool-execute-workflow`); the option `--skip-refused`
writes the rest without asking.  With `--no-purge` the rest counts only what the database does not have yet.  A frozen
database is refused.

For a workbook of any format — v2 of any version, v1 specification-driven, or a FlexTool 2.x `.xlsm` —
`cmd_read_tabular_input` does what the FlexTool window does: it builds the database from the matching template,
migrates it to the current version and replaces the target database's data with it (Spine Toolbox's **Read input
spreadsheet** step runs this):

```bash
python -m flextool.cli.cmd_read_tabular_input \
    sqlite:///input_data.sqlite \
    --tabular-file-path edited.xlsx
```

!!! note "v2 is the canonical format"
    FlexTool writes only v2 workbooks. The v1 reader stays available for files
    produced before the self-describing layout was introduced, and a
    separate reader handles legacy `.xlsm` files from very old FlexTool
    releases — but no new features are being added to either of them.

## Round-trip and version control

On a well-formed DB, **export followed by re-import is idempotent** at the
modelling-content level: only the edits you actually make should show up
as a meaningful diff. That makes Excel a reasonable medium for PR-based
review of model data — reviewers can open the workbook, flip through the
sheets, and compare two checked-in versions side by side.

The workbook keeps the database's extensions (see
[Database extensions](terminal_workflow.md#database-extensions)): the export writes only the sheets of the
parameters the database has, and lists its extensions on the navigate sheet below the version
(`flextool_extension:<name>` rows). The import gives the new database exactly those extensions. A workbook that
holds data of an extension it does not list (a sheet copied from another workbook) gets that extension too, and the
import log says so: `Installed the extension User constraints (user_constraints): the workbook has data of ...`.
A workbook that FlexTool 4.8.0 or a later version exported keeps this choice when it is upgraded.
Workbooks from before FlexTool 4.8.0 import with every extension.

## Limitations

- Very large time-series sheets (tens of thousands of rows) render slowly
  in both Excel and LibreOffice. Consider editing them as CSV or keeping
  them in the database when bulk data is involved.
- The export stops with a message naming the sheet when Excel could not open the workbook: a sheet over
  1 048 576 rows or 16 384 columns (a time-series sheet has a column per entity, parameter and alternative), or a
  dropdown list of choices over 255 characters or with a choice that holds a comma or a double quote.
- The `--groups` flag drops sheets whose columns are *all* filtered out;
  if you need a structural sheet to stay around even when empty, add it
  to `always_include_with_groups` in `export_settings.yaml`.
- Multi-dimensional parameters (`2d_map`, `3d_map`, `4d_map`) are laid out
  with extra index columns; reshape these with care, and re-export if you
  want a clean baseline.
- Excel and LibreOffice may disagree on number locale and scientific
  notation — see the warning above.

## See also

- [Spine database editor](spine_database.md) — the default alternative
  editor.
- [FlexTool GUI](flextool_gui_interface.md) — where the Excel-related
  actions live.
- [Terminal / CLI](terminal_workflow.md) — for scripted export and import.
- [Choosing an interface](interface_overview.md) — high-level comparison.
