# nodal-db files as input (experimental)

[nodal-db](https://github.com/nodal-tools/nodal-db) is a file format for the input data of energy system models, built on [DuckDB](https://duckdb.org/). FlexTool can run the scenarios of a FlexTool database that has been converted to a nodal-db file (`.duckdb`). A large database is read faster from it than from a Spine database, and the results of a converted file are the same.

**This is an experiment, and there is no complete way to use it yet:**

- **The program that makes a nodal-db file from a FlexTool database is not part of FlexTool yet.** This page is for those who have been given such a file.
- **FlexTool only reads these files.** You edit the data in the Spine database, and the file is made again from it. Of a file that was changed with nodal-db's own tools, FlexTool refuses what a Spine database would refuse, such as a value outside its list of allowed values.
- **The files cannot be upgraded.** Each file belongs to one data version of FlexTool and one version of nodal-db's format. When either changes, the file is made again from the Spine database. FlexTool refuses a file of another version and says so.

**Keep the Spine database.** FlexTool's tools can edit and upgrade only that one, and there is no way back from a nodal-db file to a Spine database.

## How to run a scenario of a nodal-db file

Install FlexTool with the extra `nodal`, which adds the package `nodal-db` (version 0.2):

```bash
pip install "flextool[nodal]"
```

Give the path of the file to `flextool-run`, and the scenario, which has to be named:

```bash
flextool-run model.duckdb --scenario-name S
```

The options are those of any other run ([model execution](../terminal_workflow.md#run_flextoolpy-model-execution)), and so are the results: parquet files, plots, and `results.sqlite` if you ask for it. FlexTool knows the file by its content, so it can have any name.

While another program has the file open for writing, the run waits for it, for half an hour at most. After 30 seconds the log says so.

A program that is stopped while it saves can leave a second file beside the first, such as `model.duckdb.wal`, with its last changes. FlexTool reads both. Keep the two together when you move them: FlexTool does not copy such a file into a project until the program has put the changes into the file itself. If you replace `model.duckdb` by another file, delete the old `model.duckdb.wal`.

## In the FlexTool window

Add the file to a project like any other input source ([the FlexTool window](../flextool_gui_interface.md)), as a copy or as a reference to where it is. Its name has to end with `.duckdb`. Its scenarios are listed and run beside those of other sources, and the results can be compared. The tooltip of its row shows the data version.

- A file that cannot be run has a red row without scenarios, and the tooltip says why: another version, a damaged file, or the package `nodal-db` not installed.
- While another program has the file open for writing, the row shows ▶. The scenarios are listed when the program closes it.
- *Edit*, upgrading, database extensions, freezing and *Calibrate investments...* are not available for these files.
- *Convert* makes an Excel workbook of the file and moves the file to the folder `converted`.

## What works and what does not

| With a nodal-db file | |
|---|---|
| `flextool-run`, `flextool-execute-workflow`, `flextool-time-runs` | Work |
| `flextool-export-to-tabular` (to an Excel workbook) | Works |
| The FlexTool window, with the AI assistant and project packages | Works, without the actions named above |
| Spine Toolbox | Does not take these files as input |
| Upgrade: `flextool-migrate-database`, and `--migrate` of a run | Refused: make the file again from the upgraded Spine database |
| Import of workbooks, MATPOWER cases and FlexTool 2.x files into the file | Refused |
| `flextool-extensions`, `flextool-freeze`, `flextool-repair-value-list`, `flextool-reset-defaults`, `flextool-flatten-storages` | Refused |
| Investment calibration, selection of representative periods, net-load iteration | Refused: they write their result to the input database |

A command that refuses the file leaves it as it is and says to use the Spine database instead. Do there what the command does, and have the file made again.
