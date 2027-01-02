# Model outputs

After every successful solve, the HiGHS solution is handed back to FlexTool in-memory together with the polars `FlexData` bundle that produced the LP. `flextool.process_outputs.write_outputs` then turns that pair into the result tables documented on this page.

The result tables are stored as **parquet** (the canonical store) and a configurable mix of derived artefacts:

| Location | Format | When written | Notes |
| --- | --- | --- | --- |
| `output_parquet/<scenario>/*.parquet` | parquet | always (canonical) | one file per result table; read by the GUI, the scenario-comparison tools, and `read_parquet_dir=True` re-runs |
| `output_csv/<scenario>/*.csv` | CSV | when `output-csv` is enabled; `summary_solve.csv` (diagnostic overview) and `timings.csv` by every run | one CSV per parquet, plus `summary_solve.csv`, `units.csv` and `datapackage.json` (see [Units in the files](#units-in-the-files)) |
| `output_excel/output_<scenario>.xlsx` | Excel | when `output-excel` is enabled | one workbook per result folder (in the FlexTool window `output_<scenario>_<source number>.xlsx`): the `Units` and `_output_metadata` sheets, then the result sheets in alphabetical order |
| `output_plots/<scenario>/*.png` (or svg/pdf) | image | when `output-plot` is enabled | driven by the bundled `flextool/schemas/default_plots.yaml` |
| `<output-location>/results.sqlite` (or `--results-db-url`) | SpineDB | when `output-spinedb` is enabled (`--write-methods spinedb`) | the processed result tables written into a SpineDB using the FlexTool results schema (`flextool/schemas/spinedb_results_schema.json`); one Spine **alternative** per run (named after the scenario) so multiple runs coexist in one file. Time series land as nested Spine `Map` values on the model entity classes (node / storage / unit / connection / group / model). |

`output_parquet/<scenario>/timeline_breaks.parquet` (columns `period`, `time`) lists the realized steps at which time-series plots start a new line, so a plot leaves a gap there instead of drawing a straight line across it: the step after a gap in the timeline, the start of every representative period (also when two representative periods are adjacent on the timeline, since they represent different base periods), and the first step of a period that does not continue the previous one (also a later year that reuses the same timeset). Rolling windows that follow each other on the timeline, and periods that continue the previous one, are drawn as one line. The file is written also when there are no breaks. Results saved before this file had the `period` and `time` columns are drawn without gaps until the scenario is run again. In scenario comparison plots the scenarios share one time axis, so a break of any selected scenario cuts every scenario's line at that step.

In the CSV files, the `solve` column of the per-period tables (`…__d`) names the last complete solve that realized the period's dispatch; a rolling solve is named without its roll number (`dispatch_fullYear_roll`, not `dispatch_fullYear_roll_roll_17`). The capacity tables (`unit_capacity__d`, `connection_capacity__d`, `storage_capacity__d`) the investment marginal values (`…_invest_marginal__d`) and the capacity-margin shortfall (`group` `slack_capacity_margin`) name the solve that realized the period's investments instead, for example the investment solve of an investment → dispatch chain. The per-step tables (`…__dt`) name the solve or roll that realized each step. The sheets of the Excel workbooks do not get this column; only tables that have the solve in themselves show it there: the prices of the nodes and reserves per time step, the capacity margins, the market stages and the storage plans. In the results database the solve is the first index of a value over periods (below the category, where it has one). Results saved before this version label the capacity tables with the dispatch solve until the scenario is run again.

A result table that is too large for a sheet of Excel (1,048,576 rows, 16,384 columns) is left out of the workbook, and the run's log names it; the parquet and CSV files have it in full.

Excel limits a sheet name to 31 characters. The longer table names get short sheet names (for example `unit_curtailment__outputNode__dt` is the sheet `unit_VRE_curtailment__dt` and `process__reserve__upDown__node__dt` is `process__reserve__node__dt`; the full list is `SHEET_NAMES` in `flextool/process_outputs/_sheet_names.py`); a longer name of your own is shortened in front of its `__d` / `__dt` suffix. The CSV and parquet file names keep the table names.

Every result table, with its parquet and CSV file names, its index and column levels, the unit of each column and its name in the results database, is listed in the [Results catalogue](results_catalogue.md), generated from the code. Below, a result is named by its results-database parameter (`class` entity `parameter`) where it is written to the results database, else by its table name.

The Excel workbooks hold names (entities, scenarios, alternatives) as text: a name that starts with `=` stays that text and never becomes a formula or a link. The CSV files hold the names exactly as they are, for the programs that read them. A spreadsheet program that opens a CSV file can take a name that starts with `=`, `+`, `-` or `@` for a formula; open the CSV files of a model from someone else as data (an import that sets the columns to text), or use the Excel workbook.

The CSV / Excel / plot files are **derived** from the parquets, so deleting or regenerating them is safe. `summary_solve.csv` is a diagnostic file aimed at a quick overview of a solve — it lists objective decomposition, period weighting, CO2 total, and any non-zero slack uses.


All annualized numbers are scaled to **a full year of operation** by dividing through by `complete_period_share_of_year`. All values are returned in user units — auto-scaling (see [LP scaling pipeline](dev/scaling.md)) and time-block aggregation under flex-temporal decomposition are unwound before they reach the parquets, so users always read MW / MWh / [CUR] in the original problem space.

For stochastic models the parquets carry only the **realised / committed** results of each solve by default — the investment decisions, the operations of the periods before the reveal and, where a branch is designated realized, the realization dispatch of the fan — not the individual forecast branches. A forecasts-only fan has no realized operation, so its operational results are empty (the period label of the fan has no dispatch) and its operating costs and CO2 total are zero; its results hold the investment decisions and the investment and fixed costs (see [Costs of a run of several solves](#costs-of-a-run-of-several-solves)). The same holds for a rolling solve: only the realized steps of each roll (up to `rolling_solve_jump`) are reported, never its look-ahead. This does not depend on the `model` parameter `output_horizon` — the unrealized rows are only in its separate raw dump, below (see also [How to use stochastics](how_to/stochastics.md#how-to-use-stochastics-representing-uncertainty)).

With `output_horizon = yes` (a debug option), `output_parquet/<scenario>/horizon/` holds a **raw LP dump**: one parquet per LP variable and constraint, named as in the model (`v_flow.parquet`, `v_invest_p.parquet`, `nodeBalance_eq.parquet`, …), with every row of every solve — realized and unrealized (forecast branches, rolling look-ahead) alike — appended over the solves and rolls. Columns: the LP index columns (`p`, `n`, `d`, `t`, …), `solve`, `roll`, `realized` (`true` for the rows that also reach the normal results; empty for a variable or constraint without a period index), and `value` + `reduced_cost` for a variable or `dual` for a constraint. The values are raw solver values: primal values per unitsize as in the LP (with the solver noise of each value set to 0 as the solution is read, and the operation of a unit or connection without capacity set to 0, see below), duals and reduced costs only divided by `scale_the_objective` (HiGHS sign convention, probability and time weights included; empty for a solve without prices, see [Prices of a solve with integers](#prices-of-a-solve-with-integers)) — no unitsize, price or cost conversion. A solve decomposed with Benders is dumped from its final solve (the whole model with the Benders investments fixed, see [Results of a Benders solve](#results-of-a-benders-solve)); with `--benders-final-solve off` it is not dumped, and a warning says so. The dump keeps every constraint's index until the solve's outputs are written, so it raises peak memory on large models.

**Values within the solver's tolerance are exactly 0.** A solver meets its constraints only to a tolerance, so a value that should be 0 can come back as 1e-9 (or, after an interior-point solve without crossover, as 1e-5 or more). Every value read from the solution is set to exactly 0 when it is within the solver's primal feasibility tolerance in the variable's own units (the tolerance the solve used, e.g. HiGHS' 1e-7, times the scaling FlexTool applied; 1e-6 when a commercial solver's tolerance is not set). After an interior-point or PDLP solve without crossover (`run_crossover=off`) a value is also 0 (or its bound) when its reduced cost shows it at its bound or when it is at most 100 times that tolerance. A unit or connection without capacity in a period has no flow, reserve or units online there (after any solve), in the results and in what a solve hands to the next solve or roll. A result computed as a difference of such values (curtailment, a net flow, a loss, a ramp) is 0 within the sum of its operands' tolerances. A real value larger than that is kept however small: a 0.01 MW curtailment of a 14 571 MW plant is reported. Plots leave out a series only when it is exactly 0. The developer page `docs/dev/scaling.md` (section *Solver noise*) has the rule in full.

- [Results of an earlier FlexTool](#results-of-an-earlier-flextool)
- [Units in the files](#units-in-the-files)
- [Result files in a Python script](#result-files-in-a-python-script)
- [Costs](#costs)
- [Cost by entity](#cost-by-entity)
- [Prices](#prices)
- [Energy flows](#energy-flows)
- [Capacity factors](#capacity-factors)
- [Energy balance in nodes](#energy-balance-in-nodes)
- [Unit online and startup](#unit-online-and-startup)
- [Connection online and startup](#connection-online-and-startup)
- [Unit curtailment and VRE potential](#unit-curtailment-and-vre-potential)
- [Node group results](#node-group-results)
- [Flow group results](#flow-group-results)
- [Capacity and investment results](#capacity-and-investment-results)
- [CO2 emissions](#co2-emissions)
- [Reserves](#reserves)
- [Inertia and non-synchronous generation](#inertia-and-non-synchronous-generation)
- [Ramps](#ramps)
- [DC power flow](#dc-power-flow)
- [Slack and penalty values](#slack-and-penalty-values)
- [Compliance fees](#compliance-fees)
- [Results of a Benders solve](#results-of-a-benders-solve)
- [Plotted data as CSV](#plotted-data-as-csv)

## Results of an earlier FlexTool

FlexTool plots, compares and reads (in the AI assistant) the results of FlexTool 4.8.0 and later. The run
status file of a result folder (`_run_status.json`) records the results format as `outputs.results_format`: 3 since
FlexTool 4.8.4, 2 for 4.8.0-4.8.3, and results of earlier versions (which record none) are format 1. Results of format
1 are refused with "FlexTool cannot plot results from an earlier FlexTool version", naming the FlexTool that wrote
them and this one: in the FlexTool window their row cannot be checked for plots or comparison (the tooltip says
why), `flextool-write-outputs --read-parquet-dir` and `flextool-scenario-results` stop with that error, and the AI
assistant does not read them. Run the scenario again to get results this FlexTool can use. A result folder without
a run status file (written before FlexTool 4.3, or by a Python call that records no run) is offered as before, since
nothing says which FlexTool wrote it.

A run also saves its plots ready to draw for the result viewer (`plot_plans/` in the result folder). The viewer reads
those of its own version only. For results that it can use but another version saved, it makes each plot from the
result tables when you open it, without a message.

Results written by a later FlexTool (a higher results format, for example a folder from a newer FlexTool opened in
an older one) are not refused: FlexTool shows them as far as it can, after a warning that names the FlexTool that
wrote them and this one. Some plots or tables may then be missing or wrong; update FlexTool to see them fully. The
result viewer shows the warning in a dialog once per result folder in a session (a comparison started from the
FlexTool window shows it in the comparison's output), `flextool-write-outputs --read-parquet-dir` and
`flextool-scenario-results` print it as a warning line, and the AI assistant adds it as a note to every result it
reads from such a folder.

## Units in the files

The unit of measure of every value column is written with the results; it follows the convention of [Units of measure](reference/entities_and_time.md#units-of-measure) (a column without a unit, such as a share, says `per unit`).

- **Excel, a sheet with several header rows** (a table with two or more column levels, such as `unit__outputNode__dt` with the levels `unit` and `node`; a scenario comparison adds the `scenario` level, so most of its sheets are such sheets): the last header row is `unit of measure` and gives the unit of each column right above its data. A sheet of a table without declared units gets no `unit of measure` row. `pd.read_excel(path, sheet_name=..., header=[0, 1, 2], index_col=[0, 1])` reads such a sheet back, with one more header row than the table has column levels.
- **Excel, a sheet with one header row** (for example `annualized_costs__d`, `storage_state__dt`, and in a scenario comparison a table such as `costs_discounted` whose only columns are the scenarios): the header row at `A1` holds the column names, and the data is an Excel Table named `tbl_<sheet name>` (characters other than letters, digits, `_` and `.` become `_`). The row index values are repeated on every row, not merged. To the right of the Table, one empty column apart, a small block gives the units: `all value columns` and the unit when every value column has the same unit, else one line per value column. Power Query reads the Table (`Excel.Workbook(...){[Item="tbl_annualized_costs__d", Kind="Table"]}[Data]`), so the unit block does not enter the query. `pd.read_excel` reads the whole sheet, the unit block included: pass `usecols` with the Table's columns, or drop the columns after the first empty one.
- **Excel, the first sheet `Units`**: one row per result sheet with the sheet name (a link to the sheet), the table name, the unit(s) (a table whose units differ by column lists them with `(by column)`), the semantics (instantaneous, annualized, discounted, …) and a description. `_output_metadata` follows with one row per value column (unit, semantics, tooltip, formula; in a scenario comparison the scenario of the column in its own `scenario` column). The header cells carry no comments: LibreOffice cannot save a workbook with them.
- **CSV**: the CSV files are written as before; `units.csv` next to them has one row per value column: `file`, `position` (the 0-based column of the file), `header_1`, `header_2`, … (the labels of the column in the file's header rows, empty below the file's last header row), `unit` and `semantics`. `summary_solve.csv` has one row (`M CUR`) for its costs. `datapackage.json` is a Frictionless descriptor of every CSV file: the field names are the labels of a column joined with `|` as a Frictionless reader joins them (`coal|east`; a label equal to the one above it is a merged cell and is not repeated, so the index column `period` of a file with three header rows is `period|`), a file with several header rows says so in its `dialect` (`headerRows`, `headerJoin`; header rows that are blank in every column, as in a wide file without value columns, are `commentRows`), and each value field has its `unit`. `frictionless validate datapackage.json` passes. The names `units.csv` and `datapackage.json` cannot be given to a result in the `rename` section of the output settings. A display name there is a CSV file name and an Excel sheet name, so it must not hold `/`, `\`, `< > : " | ? *`, `[ ]` or a control character, start or end with `'`, end with a dot or a space, or be a device name of Windows (`CON`, `NUL`, ...): such a name stops the run before the solve when CSV or Excel results are written.

**Nodes with their own unit of measure.** When a node sets `unit_of_measure` (see
[Units of measure](reference/entities_and_time.md#units-of-measure)), the units of its results follow it in every
file: a flow into a water node in m3 is `m3/h`, its storage `m3`, its annual flow `m3/a`, its price `CUR/m3`. A
sum over nodes of different units (a nodeGroup's flows over an electricity and a water node, a connection's net flow
and losses between them) is labelled `Mixed units of measure!`. Reserves, inertia, the non-synchronous share and
the capacity margin stay in MW. A table whose rows are of different units (`unit_capacity__d`,
`connection_capacity__d`, `storage_capacity__d`, the nodeGroup and flowGroup tables) gets the units of each row: the
Excel Table ends in a column `unit of measure` with the row's units (for the nodeGroup tables, whose columns differ,
the units of the row's columns joined, for example `m3; m3/a`), `units.csv` gets a `row` column and one row per
column and row entity, and the parquet footer holds them (`flextool_row_units`). With every node in MWh, none of
these is written and the files are as before. The scenario's parquet folder then also holds `_unit_context.json`
(the node units and which nodes each result follows), which the plots, the GUI and the scenario comparison read; a
run whose nodes are all MWh, or a run that writes no parquets, deletes it. A replay (`flextool-write-outputs`) takes
the units from the parquet footers. In a scenario comparison each scenario's columns keep that scenario's units,
and the combined comparison parquets carry them in their footer; a column whose unit differs between the scenarios
gets a note.

In the results database, a run with such a node defines the parameter `node` `unit_of_measure` (default `MWh`) and
writes its value for the nodes that are not MWh; the descriptions of the other parameters give the units of an
MWh node. A results database without this definition comes from runs whose nodes were all MWh.

The plot labels follow the nodes too. The labels of `default_plots.yaml` are unit templates: `{A}` is the node's
amount unit, `{R}` its rate, `{kR}` and `{kA}` the per-kW and per-kWh forms (`{A}/h`, `{A} (annualized)`,
`Currency/{A}`, `CUR/{kR}`). For MWh nodes they read as before (`MWh/h`, `MWh (annualized)`, `CUR/kW`). With a node
in another unit each subplot gets the unit of its nodes; a plot that sums, stacks or averages nodes of different
units says `Mixed units of measure!`, and lines of several units list them (`MWh/h; m3/h`). The dispatch plots'
y-axis is `m3/h` for a water node and `MWh/h` by default. A label without tokens in your own `plot_settings.yaml`
(or in a copy of the old default settings) is shown as written and does not follow the nodes.

## Result files in a Python script

A parquet file has a column per column of the result table, named by its labels, for example `('my_scenario', 'coal_plant', 'west')` (a table with one row of headings: `my_scenario`), and after them the row labels (`period`, `time`) as columns of their own. The names of the headings are in the metadata of the file. Without FlexTool, a script rebuilds the row and column headings of any result table like this (pandas reads parquet files with pyarrow, so both are there):

```python
import ast
import json
import pandas as pd
import pyarrow.parquet as pq

path = "output_parquet/my_scenario/unit_outputNode_dt_ee.parquet"
df = pd.read_parquet(path)
headings = json.loads(pq.read_metadata(path).metadata[b"flextool"])
rows = headings.get("idx", list(df.columns))              # a set of names (group_node) has row labels only
df = df.set_index(list(df.columns[len(df.columns) - len(rows):])).rename_axis(rows)
if "col" in headings:
    df.columns = pd.MultiIndex.from_tuples([ast.literal_eval(column) for column in df.columns], names=headings["col"])
else:
    df.columns.name = headings.get("col_name")
```

`read_lean_parquet` of FlexTool does this. It returns FlexTool's own table (`flextool.result_table.ResultTable`), which has the row labels, the column labels and the values as three polars tables: `rows`, `columns` and `values`. As a pandas table:

```python
import pandas as pd
from flextool.lean_parquet import read_lean_parquet

table = read_lean_parquet("output_parquet/my_scenario/unit_outputNode_dt_ee.parquet")
df = pd.DataFrame(table.values.to_numpy().reshape(table.rows.height, table.columns.height),
                  index=pd.MultiIndex.from_tuples(table.rows.rows(), names=table.rows.columns),
                  columns=pd.MultiIndex.from_tuples(table.columns.rows(), names=table.columns.columns))
```

(A set of names has row labels only: `table.rows`.)

## Costs

- `model` entity `cost_annualized` parameter — M[CUR] (millions of user-chosen currency); annualized total cost broken down by category:
    - *investment* — M[CUR] the capital of new capacity, at its start of operation: its level yearly cost (the
      `invest_cost` annuity over `payback_time` at `discount_rate`, spread evenly over `lifetime_technical`) for
      each year it is in service inside the horizon
    - *replacement* — M[CUR] the same for a later plant of a `reinvest_automatic` chain (the plant that replaces the
      one before at its end of life, at the values of the period it comes online), when it comes online; a
      retirement before a replacement comes online gives the replacement's capital back here, in that period
      (the replacement is never built: for new capacity the line nets to 0 there; for pre-existing capacity it
      nets against *investment pre-existing*)
    - *extension* — M[CUR] the extension cost part of a life extension's price, when the extension starts
    - *retirement* — M[CUR] the contract settlement of the retired plant in service, in the retirement period:
      the payments of its loan up to then and the balance still owed, less the capital its years in service were
      charged (0 when `discount_rate` equals the `social_discount_rate`); the replacements of a
      `reinvest_automatic` plant that the retirement avoids are taken back under *replacement*
    - *salvage* — M[CUR] the salvage of new capacity (negative for a positive `net_salvage_value`): the salvage
      credit of a plant (its `net_salvage_value`, levelled over its lifetime, for its years in service inside the
      horizon) at its end of life, also for a plant of a `reinvest_automatic` chain that is replaced then (a
      retirement gives back here the credit of the years the plant no longer serves); the salvage value a life
      extension gives up (the parent's `net_salvage_value` at its end of life, which the extension finances at
      `discount_rate` over `life_extension_years`: its share inside the horizon), part of the extension's price,
      when the extension starts; and the salvage value received when capacity is retired, in the retirement
      period. With a `discount_rate` different from the `social_discount_rate` the salvage given up by an
      extension and the parent's credit do not cancel, so the period's *salvage* can be positive. `summary_solve.csv` shows the four apart as *Salvage end of life*, *Salvage replaced*,
      *Salvage extended* and *Salvage economic*; the capacity that leaves service by cause is in the
      [retirement tables](#capacity-by-cohort-and-retirements)
    - *fixed cost pre-existing* — M[CUR] fixed O&M for pre-existing capacity
    - *investment pre-existing* — M[CUR] the replacement of pre-existing capacity at its end of life
      (`lifetime_method` *reinvest_automatic*), at the `invest_cost` of the period the replacement comes online;
      reported in that period. Only where there is one.
    - *salvage pre-existing* — M[CUR] the salvage credit of pre-existing capacity that may be retired (and of the
      replacements of *reinvest_automatic* capacity), at its end of life. Only where there is one. Like *fixed
      cost pre-existing* and *investment pre-existing* it is not in the optimised objective (no decision changes
      it); a retirement of that capacity gives it back in *salvage* and *replacement*, which are.
    - *fixed cost invested* — M[CUR] fixed O&M for newly invested capacity, in each period it is paid
    - *fixed cost reduction of divestments* — M[CUR] fixed O&M removed by divestments, in each period it is saved
    - *commodity cost* / *commodity sales* — M[CUR] cost of buying / revenue from selling commodities
    - *co2* — M[CUR] cost of CO2 emissions caused by commodities with CO2 content, net of the removal credit (negative cost) for flows into the same priced group's node(s)
    - *other operational* — M[CUR] other variable O&M costs
    - *starts* — M[CUR] start-up costs
    - *ramps* — M[CUR] ramp costs: the cost of changing the flow of units with a `ramp_cost`
    - *upward / downward slack penalty* — M[CUR] cost of involuntary demand reduction / increase
    - *inertia slack penalty* — M[CUR] cost of not meeting the inertia constraint
    - *non-synchronous slack penalty* — M[CUR] cost of not meeting the non-synchronous constraint
    - *capacity margin penalty* — M[CUR] cost of not meeting the capacity margin constraint
    - *upward / downward reserve slack penalty* — M[CUR] cost of not meeting the reserve constraint
    - *flow fix slack penalty* / *reserve fix slack penalty* — M[CUR] cost of the flows and reserve awards that a
      stage of a market design fixed but a later stage could hold only in part (at the node's `penalty_up` /
      `penalty_down`, the reserve's `penalty_reserve`; see [Market stages](#market-stages)); only in a run that
      used such a slack in a realized time step.
    - *N-1 overload penalty* — M[CUR] cost of the flows above the lines' ratings after an outage, at `penalty_n_1_overload`
      (see [N-1 security](#n-1-security)); only in a run with such an overload in a realized time step.
    - *user constraint fee* / *user constraint period fee* — M[CUR] compliance fees of the user constraints with a
      `fee_above` / `fee_below`, of their rows per time step / per period (see [Compliance fees](#compliance-fees));
      only in a run with a fee. They are part of the total cost, not of the slack penalties.
    - *instant flow fee* / *cumulative flow fee* — M[CUR] compliance fees of the flow groups' instant and
      cumulative flow limits (the cumulative fee settled from the realized flow of each period); only in a run with
      such a fee.
    - *profile fee* — M[CUR] compliance fees of the profiles with a `fee_above` / `fee_below` (e.g. a curtailment
      cost); only in a run with such a fee, part of the total cost.
    - *CO2 fee* — M[CUR] compliance fees of the CO2 caps with `fee_above_co2_max_annual` /
      `fee_above_co2_max_cumulative`, settled from the realized emissions; only in a run with such a fee.

    The investment-type categories (*investment* … *salvage pre-existing*) are events: each is reported in the
    period it happens, at the amount the objective charges for it, so the discounted costs add up to the
    objective (`summary_solve.csv` has the total as *Total cost counted in the objective*: the calculated total
    without the pre-existing constants). For one deterministic solve that realizes every period it optimises, the
    total is the solver objective. The operation of a look-ahead period that no solve realizes is in the solver
    objective but in no cost table, so with look-ahead periods the total is the realized part of the solver
    objective. An investment and its salvage are charged inside the horizon only: for
    capacity whose life ends at or after the end of the horizon, *investment* and *salvage* are the shares of
    its years in service inside the horizon, and the salvage is reported in the last period (no period holds its
    end of life). The fixed costs of new and retired capacity are reported in each period they are paid or saved,
    from the capacity in service ([Capacity by cohort](#capacity-by-cohort-and-retirements)).

    Annualized, every category is its discounted value divided by the period's discount factor (the investment
    factor for the investment-type categories, the operations factor for the others): an event is spread evenly
    over the years of the period it happens in, and a fixed cost is its yearly amount.

- `model` entity `cost_t` parameter — [CUR] (currency, not millions) same categories as above but per timestep: the cost incurred during the step, with the step duration and timestep weight applied but not scaled to a full year (no investment / fixed terms). The CSV / parquet output `costs__dt` has the same values and unit.
- `model` entity `cost_discounted_solve` parameter — M[CUR] costs for the solve considering discounting and years represented (NPV currency)
- `model` entity `cost_discounted_total` parameter — M[CUR] same, totalled over all realised periods
- table `years_represented__d` (not in the results database) — [a] the years each period represents; an annualized per-period value times these years gives the period's total over the horizon
- table `period_share_of_year__d` (not in the results database) — [per unit] for each realised period, the share of a year it covers (its complete hours / 8760, in the solve that realises it; a period that the solves of a chain each realize a part of: all the hours the run realizes of it / 8760): the annualized per-period (`…__d`) results (flows, energy, annualized costs, emissions, start-ups) are the period's weighted sums over its time steps divided by this share; capacities, prices, averages, ratios and discounted costs are not scaled. A 48-hour period has 0.005479, so its annualized per-period values are 182.5 times its 48-hour sums; a full-year period has 1. Results saved before this version have no such table.

### Costs of a run of several solves

When `model.solves` holds several solves (a chain of investment solves, an investment solve and its dispatch
solves, a stochastic solve and its realization solve), the reported costs are those of the run as a whole, the same
as one solve over the same periods with the same decisions would report:

- **One discount base, the start of the run.** Every discounted cost counts its years from the first period of the
  run, not from the first period of the solve that reports it.
- **Each realized period is reported once, by the solve that realizes it**: its operating and penalty costs come
  from that solve's dispatch, except the capacity margin penalty.
- **The capacity margin penalty** (and its slack, `slack__capacity_margin__d`) of a period is that of the solve that
  decided the period's investments, also when a later dispatch solve realizes the period (a dispatch solve has no
  capacity margin). The forecast branch periods of a stochastic fan are not realized, so their shortfalls and
  penalties stay out of the costs; `capacity_margin__d` has them.
- **New capacity** is reported in the period where it starts to operate (the decision period without a
  `construction_lead_time`; during the lead time it is only `in_construction`, at no cost). Its *investment* (its
  yearly investment cost for each year it is in service within the run, at the `invest_cost`, `payback_time`,
  `discount_rate` and `lifetime_technical` of that period) and its *salvage* come once, from the solve that
  decided it, and are reported only once a solve realizes the period it starts to operate in; its *salvage* is
  reported at its end of life (or the last period of the run). With `reinvest_automatic` each
  replacement of the plant at its end of life is reported as *replacement* in the period it comes online (its own
  yearly cost for its years in service, at the values of that period). The fixed cost of new capacity is reported
  in each period it operates, from the solve that realizes the period. Capacity carried from an earlier solve is
  therefore not charged again as existing capacity.
- **Retirements** are reported as the objective of the retiring solve charges them: *retirement* and *salvage*
  (*Salvage economic* in `summary_solve.csv`) in the retirement period, the credits given back at the end of life of the plant they belong to, and
  the fixed cost saved in each period the retirement counts in. The fixed cost of existing capacity (*fixed cost
  pre-existing*) is that of the capacity given in `existing`, aged over its lifetime, in every period of the run,
  also in the last solve's look-ahead periods that no solve realizes. Each solve prices a retirement against its
  own horizon (the credits and yearly prices given back are those of the years it sees), so the settlement of a
  retirement in a chain can differ from the same retirement in one solve over all the periods.
- **Inside a stochastic fan** the investment-type costs and the fixed cost of the new capacity of the fan's branch
  periods are reported, weighted by each branch's probability weight, at the fan's period label (with or without a
  `construction_lead_time`, and also without a realization solve). A shared investment (every period under
  `invest_solve_branching_method` `operations_only`, the reveal period under `investments_after_reveal_period`) is
  one decision whose branch weights sum to 1, so it is reported at its full amount. A per-forecast investment (the
  periods after the reveal period under `investments_after_reveal_period`, from the reveal period on under
  `investments_at_reveal_period`) is in a period that cannot be realized, so it is not in the normal results; the
  `model.output_horizon` dump holds it. The operations of the forecast branches are not reported, so for a stochastic solve *Total cost
  counted in the objective* is the realized run's total, not the solver objective.
- In a stochastic solve with a realization solve, the investments come from the stochastic solve and the
  operations and the fixed cost of existing capacity from the realization solve. A fan without a realization
  solve reports no operating or penalty costs; the fixed cost of existing capacity is reported in the fan's
  period labels.

Every solve also discounts its own objective from the start of the run (as one solve over the same periods
does), so the printed objective of each solve, the cumulative CO2 cap price and the investment duals
(`invest_marginal`, the value of one more MW of capacity) of every solve are on the run's discount base. The
printed objectives still cover each solve's own horizon (its look-ahead periods too), so `cost_discounted_total` is
not the sum of the solves' objectives. The CO2 price of a period is its dual divided by the discount factor of the
solve that realizes the period.

## Cost by entity

The system [Costs](#costs) above are also broken down **per entity at the period level**, so you can see which unit, connection or node drives each cost category. Eight result tables are produced — one for each entity type (`unit`, `connection`, `node`, `storage`) in each of two flavours:

- *annualized* — M[CUR/a], scaled to a full year of operation (the same basis as `cost_annualized`)
- *discounted* — M[CUR], net present value over the horizon (the same basis as `cost_discounted_total`)

Each table is indexed by `(period, entity)` — the entity level is named after its type (`unit`, `connection`, `node`, `storage` or `group`) — and carries one column per cost `category`:

- `unit` entity `cost_annualized` / `cost_discounted` parameters — per-unit cost break-down
- `connection` entity `cost_annualized` / `cost_discounted` parameters — per-connection cost break-down
- `node` entity `cost_annualized` / `cost_discounted` parameters — per-node cost break-down (the balance slack penalties)
- `storage` entity `cost_annualized` / `cost_discounted` parameters — per-storage cost break-down (investment-type and fixed costs)
- `group` entity `cost_annualized` / `cost_discounted` parameters — per-group cost break-down (the group-level penalties)

The categories mirror the system [Costs](#costs) decomposition, restricted to those that apply to the entity type:

- *commodity cost* / *commodity sales* — M[CUR] cost of buying / revenue from selling commodities
- *co2* — M[CUR] cost of CO2 emissions caused by the entity's flows
- *other operational* — M[CUR] other variable O&M costs
- *starts* — M[CUR] start-up costs (units)
- *ramps* — M[CUR] ramp costs (units with a `ramp_cost`)
- the investment-type categories — M[CUR] *investment*, *replacement*, *extension*, *retirement*, *salvage* and (only for entities with one) *investment pre-existing* / *salvage pre-existing*, as in the system [Costs](#costs), with the same names in the `storage` table (where the capacity is storage energy); only for a class with investment-type costs
- *fixed cost pre-existing* / *fixed cost invested* / *fixed cost reduction of divestments* — M[CUR] fixed O&M for pre-existing, newly invested and divested capacity
- in the *annualized* tables every category is the discounted one divided by the period's discount factor, as in the system [Costs](#costs)
- *upward slack penalty* / *downward slack penalty* (`node` table only) — M[CUR] cost of involuntary demand reduction / increase at the node
- *flow fix slack penalty* / *reserve fix slack penalty* (`unit`, `connection` and `storage` tables) — M[CUR] cost of the part of a flow or reserve award fixed by a stage of a market design that a later stage could not hold, on the unit or connection whose fix it is (a storage's built-in connection in the `storage` table); only in a run that used such a slack
- *N-1 overload penalty* (`connection` table only) — M[CUR] cost of the line's flow above its rating after its worst outage; only in a run with such an overload
- *upward / downward reserve slack penalty*, *inertia slack penalty*, *non-synchronous slack penalty* and *capacity margin penalty* (`group` table only) — M[CUR] the cost of not meeting the group's reserve requirements (summed over its reserves), inertia limit, non-synchronous limit and capacity margin; the capacity margin penalty is the `penalty_cost` of `capacity_margin__d` in the realized investment periods

Attribution rules (matching the LP objective):

- **Fuel / commodity cost** is attributed to the **consuming process** — the unit or connection that draws the commodity — not to the source node.  A commodity bought on a price ladder is priced for the node's net purchase in the period; each process gets the period's average tier price times its own net purchase (what it takes from the node less what it delivers there, so a process that sells to the node gets a credit).  A solve buys from the ladder for its own time steps of the period; when several rolls or solves each realize a part of a period, each counts the part of its purchase that its realized time steps draw (their net purchase over the solve's whole purchase of the period, every tier in that proportion), as the purchase carried to the next roll is counted, and the period's ladder cost is their sum.
- **CO2 cost** for a process is the **sum over every priced group the process touches**, so a flow that contributes emissions to several priced groups carries the full cost of each. A flow into a priced group's node (removal) carries a negative cost (credit) the same way.

By construction these tables are purely additive collapses of the same per-entity intermediates the system summary uses, so **summing any category over all entities reproduces the system summary**: the `unit` + `connection` + `node` + `storage` + `group` contributions for a given category and period add up to the matching `cost_annualized` / `cost_discounted_total` category value (`annualized_costs_d_p` / `costs_discounted_d_p` in the parquet store). The compliance fees (*user constraint fee*, *user constraint period fee*, *instant flow fee*, *cumulative flow fee*, *profile fee*, *CO2 fee*) are the exception: they are in the system tables only, and per user constraint, flow group, profile or group in their own fee tables (see [Compliance fees](#compliance-fees)).

These are period-level tables only — there are no per-timestep per-entity cost tables.

## Prices

A solve with integer variables has prices too: see [Prices of a solve with integers](#prices-of-a-solve-with-integers), which also says what they do not count
and when a solve has none. The cells of a solve without prices are empty in every table of prices and marginal values (node, reserve and CO2 prices, the price of
the capacity margin, `invest_marginal`), also when other solves of the run have prices, and the run log names the solve. A CO2 price averaged over rolls is that
of the rolls with a price.

- `node` entity `price_t` parameter — [CUR/MWh] the cost of one more MWh of demand at that node and time step (the dual of the node's energy balance; positive when more demand would cost more), for every node that maintains an energy balance in each time step (a `balance_within_period` node has its price in `price_period`). It is in the price base of the cost inputs: the discount factor of the period and the years it represents are removed, and it is not weighted by the timestep weight (`timeset_weights`, representative-period weights) or by the branch probability — in a stochastic solve each forecast branch reports its own price, not its probability-weighted contribution (the cost outputs per step are probability-weighted, so price × flow is not the branch's cost row). A step that the objective does not weigh (e.g. a step that `timeset_weights` leaves out) has no price (empty). A node of a group with a coarser `new_stepduration` (and a `bind_intraperiod_blocks` storage node) has one balance per coarse step (per timeset block); its price is that balance's dual, the same at every time step of the coarse step when the steps have the same weight. Within a coarse step the energy may be moved freely between time steps, so for such a node the hour at which a slack (or any flow that only the coarse balance limits) is reported is one of several equally good choices; with a time-varying penalty the solver picks the cheapest hour. For a storage node the price is the value of stored energy.
- `node` entity `price_period` parameter (table `node_prices_d_e`) — [CUR/MWh] for each `balance_within_period` node, the cost of one more MWh of demand in the period (the dual of the node's period balance), per solve and period; the table and the parameter are written only when the model has such nodes. It is in the same price base as `price_t` (the discount factor of the period and the years it represents removed, not weighted by the branch probability). Like `price_t` it is not weighted by the timestep weight (the period balance adds up the steps' energy weighted by `timeset_weights`). In a rolling solve each roll balances the node over its own window, so each roll reports its own price for the periods it realizes. There is no per-step price for these nodes: the energy may be moved freely between the steps of the period.
- `group__reserve__upDown` entity `price_t` parameter (table `reserve_prices_dt_ppg`) — [CUR/MWh] the cost of one more MW of reserve requirement held for one hour (in the same price base and with the same weights removed as the node `price_t`): the sum of the duals of the group's requirement constraints at the step (the timeseries requirement, the dynamic requirement and the large-failure requirement of every failing unit or connection), i.e. the cost of one more MW of every requirement of the group at once. Reported for every group with a requirement. When the requirement is not met it equals `penalty_reserve`.
- table `co2_price_annual_d_g` (`group`, not in the results database) — [CUR/tCO2] shadow price of the annual CO2 cap (nominal currency, sign-flipped so a binding cap shows positive; with `fee_above_co2_max_annual` at most the fee). In a rolling solve where a period's hours are split across more than one roll, the reported price is the hour-weighted average of the rolls that realize it (weighted by the hours each roll keeps of the period). In a stochastic solve each scenario path reports its own price, not its price times the path's branch probability.
- table `co2_price_cumulative_d_g` (`group`, not in the results database) — [CUR/tCO2] shadow price of the cumulative CO2 cap, per tonne over the represented years (NPV currency; with `fee_above_co2_max_cumulative` at most the fee times the average discount factor of the represented years). One solve that holds all the periods has one price for them; with a total per period, the price of a period is what one more tonne in all the totals from its end on is worth. In a rolling solve or a chain of solves each period shows the price in the rolls or solves that realize it, the average weighted by the hours they realize. In a stochastic solve each scenario path has its own cumulative cap (the same budget, the path's own emissions); the price is the sum of the paths' shadow prices (each already weighted by its path's branch probability): the value of one more tonne of the budget in every path. With identical paths it equals the deterministic price.

### Prices of a solve with integers

Integer variables are the units online and the start-ups with `startup_method` *integer*, the direction of a connection with *exclusive_mip* or of a storage with
*round_trip_exclusive_mip*, connections built in [whole units](reference/connections.md#capacity-in-whole-units), and the methods *full_subunit_when_online* and
*exact_subunit* of [`large_failure_method`](reference/reserves.md#what-fails-in-a-large_failure-requirement). A solve with them has no prices of its own, because a
whole unit cannot change by a little. HiGHS therefore solves it twice: FlexTool fixes every integer at the value that the first solve found, and solves the rest once
more. The prices and all other results are those of the second solve. Its cost is that of the first one or a little lower.

What a solve hands on, to the next roll or to a nested solve, also comes from the second solve. Where several solutions cost the same, the storage levels handed on can
therefore be others than those of the first solve, and the solves after it can run other units.

- **A price is the cost of one more MWh with the units online and the whole lines as they are.** It does not say what it would cost to start one more unit or to build
  one more line.
- **Start-up costs are not in it.** A unit can therefore run at a loss at these prices: what it earns need not cover its start-up, nor its fuel while it waits at its
  minimum load. This is not a fault of the results.
- **The second solve is usually short** beside the first one. `_run.log` has the time of both. The time limit holds for each of the two
  ([Time and other limits](solvers/index.md#time-and-other-limits)).

There are still no prices

- **with a commercial solver**: FlexTool does the second solve only with HiGHS. (Without integers CPLEX gives prices; Gurobi, COPT and Xpress give FlexTool none for any solve.)
- **when the second solve fails**, for example at a time limit, or costs more than the first one. The results are then those of the first solve. They are valid, and warning
  W-0670 says that the prices are missing and why.
- **when the first solution is not in whole numbers**, because the HiGHS option `solve_relaxation` is on. That solution is the result, and the run log says why it has no prices.

`invest_marginal` stays empty for a unit, connection or storage whose own operation has integers (see its description under the investment outputs below).

You do not need to leave the integers out to get prices. Leaving them out (`startup_method` *linear*, or for one solve `reduce_unit_detail_method` *integers* and
`reduce_network_detail_method` *whole_units*, see [Leaving out detail in a solve](reference/entities_and_time.md#leaving-out-detail-in-a-solve)) makes the solve faster.
It also gives other prices: a part of a unit can then be started, so start-up costs can be in them.

FlexTool 4.8.4 to 4.9.0 left the prices of a solve with integers empty, and earlier versions wrote 0.

## Energy flows

- `unit__node` entity `flow_annualized` parameter — [MWh] cumulative flow from the node (if node is input) or to the node (if node is output), annualized to a full year; the input includes the start-up input. A unit that takes from and gives to the same node has one value there: what it gives less what it takes
- `unit__node` entity `flow_t` parameter — [MW] flow at each timestep, to the node positive, from the node negative; for a unit with an input and an output at the same node what it gives less what it takes (the parquet and CSV tables have the two apart, as for `flow_annualized`, `ramp_t` and `cf`)
- `connection__node__node` entity `flow_annualized` parameter — [MWh] annualized cumulative flow through the connection (left-to-right is positive)
- `connection__node__node` entity `flow_t` parameter — [MW] flow through the connection at each timestep
- table `connection_losses_d_eee` (not in the results database) — [MWh] annualized losses on the connection
- table `connection_losses_dt_eee` (not in the results database) — [MW] losses on the connection at each timestep

### Optional output: output_connection_flows_separate

- `connection__node__node` entity `flow_to_first_node_annualized` parameter — [MWh] annualized cumulative flow only to the left (first) node
- `connection__node__node` entity `flow_to_second_node_annualized` parameter — [MWh] annualized cumulative flow only to the right (second) node
- `connection__node__node` entity `flow_to_first_node_t` parameter — [MW] flow to the left (first) node at each timestep
- `connection__node__node` entity `flow_to_second_node_t` parameter — [MW] flow to the right (second) node at each timestep

## Capacity factors

- `unit__node` entity `cf` parameter — [per unit] average capacity factor of the flow: the energy of a full year (`flow_annualized`, so with the timestep weights) divided by the unit's capacity [MW] and 8760 h. The capacity is on the unit's output side; so the input cf of a unit at full load is 1/`efficiency`. The input cf includes the start-up input of a *startup_and_input* arc, as `flow_annualized` does; a node that the unit takes from only at start-ups (*startup_only*) has no cf. For a unit with its input and its output at the same node, `cf` in the results database is that of the output, while `flow_t` and `flow_annualized` are the output less the input. One table per direction (`unit_cf__inputNode`, `unit_cf__outputNode`).
- `connection__node__node` entity `cf` parameter — [per unit] average capacity factor of the absolute flow (flows in either direction count as utilization): its energy of a full year, with the timestep weights, divided by the connection capacity and 8760 h

## Energy balance in nodes

- `node` entity `balance` parameter — [MWh] annualized period sum of all balance contributions: *From units*, *From connections*, *To units*, *To connections*, *Self discharge*, *Loss of load* (upward slack), *Excess load* (downward slack), *Inflow*
- In a run with a built-in storage (any `storage_method` but *node_is_the_storage*) the node it charges from and discharges to has two
  more categories: *From storages* (the discharge into the node) and *To storages* (the charging draw from the
  node, negative). Its flows are not among *From / To connections* or *From / To units*.
- `node` entity `balance_t` parameter — [MW] same categories per timestep. *Self discharge* is the energy the storage lost in the step (the loss the optimisation used) divided by the step length; the loss of a coarse step (`new_stepduration` group) or of a `bind_intraperiod_blocks` block is spread evenly over its time steps.

## Storage results

Storage results are keyed by the storage's name (a storage on a node of another name reports under its own name;
a migrated database names each storage as its node). The node tables keep the node's balance: its flows, self
discharge, prices and slacks. In the result viewer the storage plots (state and marginal investment value) are in
the **Storages** group, after Nodes, *Storage capacity* is in **Capacities** after *Capacity connections*, and
*Cost by storage* is in Costs. A built-in storage's flows are with the other flows: *Storage flows* (in **Flows**,
after *Flows connection*) shows them at the storage's node as the unit flows are shown, the storages stacked in a
subplot per node with the discharge above zero and the charging draw below it (per step the net flow
`storage_node_flow__dt`; per period and for the horizon the charge and the discharge apart, `storage_node_flow__d`),
and *Storage flow capacity* (in **Capacities**, after *Storage capacity*) its flow capacity
(`storage_flow_capacity__d`); a *node_is_the_storage* storage has neither (its flows are in the unit and connection
plots). The storage's own flows with their losses (`storage_flow__dt`) are in the `debug` plot *Storage flows and
losses* of the Storages group. *Storage state*, *Storage flows* and *Storage marginal investment value* take their
colours from the `entities: storage:` section of the project's `plot_settings.yaml`; *Storage flows and losses* is
coloured by `categories: storage_flows:` and *Cost by storage* by `categories: costs:`, as the unit and connection
cost plots are.  *Storage capacity* and *Storage flow capacity* are drawn as the other capacity plots, one colour
per period (see [Capacity and investment results](#capacity-and-investment-results)). Plot settings of your own that still name an old
node table (`node_state_dt_e`, `node_capacity_ed_p`, …) give warning W-0407: this FlexTool no longer writes that
table, so its results have nothing for that plot; the warning names the table that replaces it. Results written by
an earlier FlexTool are not plotted at all (see [Results of an earlier FlexTool](#results-of-an-earlier-flextool)).

- `storage` entity `state_t` parameter — [MWh] stored energy of the storage at each timestep (`storage_state__dt`; the state of its node times the unit size, in storage MWh, not the scaled LP variable)
- `storage` entity `flow_t` parameter — [MW] the flows of a built-in storage in each timestep (`storage_flow__dt`;
  per period, scaled to a full year, in `storage_flow__d` [MWh]): *charge* into the storage, *discharge* into its
  node (both measured where they arrive, as the flow size is), *charge_loss* and *discharge_loss* (what the losses
  take on each way: the energy drawn less the flow) and *self_discharge*. A *node_is_the_storage* storage has none:
  its flows are those of your own units and connections.
- `storage_node_flow__dt` / `storage_node_flow__d` (tables `storage_node_flow_dt_ee`, `storage_node_flow_d_eep`, not
  in the results database) — [MW; MWh scaled to a full year] a built-in storage's flows at its node, in the node's
  unit, as the node balance's *From storages* / *To storages*: per step the net flow (the discharge into the node
  less the charging draw from it, negative while charging), per period *discharge* (positive) and *charge*
  (negative) apart.
- `storage` entity `flow_capacity` parameter — [MW] the flow capacity of a built-in storage by period
  (`storage_flow_capacity__d`; the largest charge into the storage and the largest discharge into its node):
  *existing*, *invested*, *in_construction*, *divested*, *total*.
- `slack__upward__storage__dt` / `slack__downward__storage__dt` (and `__d`, MWh scaled to a full year; tables
  `storage_slack_{up,down}_{dt,d}_e`) — [MW] negative `inflow` of a built-in storage left unserved and positive
  `inflow` spilled. A *node_is_the_storage* storage's slack is its node's (`slack__upward__node_state__dt`, …).
- The costs of a built-in storage's flow capacity and flows (`invest_cost_flow`, `fixed_cost_flow`,
  `other_operational_cost`) are in its rows of `cost_storage_*`, added to the energy
  part's in each category.
- `storage_state_rp__dt.csv` (table `storage_state_rp_dt_e`, not in the results database) — [MWh] with representative
  periods, the stored energy of each `*_blended_weights` storage on the time steps of its base periods (the original
  periods of the timeline the representative blocks stand for): the base period's level plus the weighted deviation
  of its blocks from their ends, the level FlexTool keeps between empty and full. `storage_state__dt` holds each
  representative block's own level, from a start the solve chooses for the block (within the capacity), not the
  level of the base periods the block stands for. It covers the realised periods and the periods of
  `plans_to_lower_solve_periods`: the level plan the solves it contains follow, also in an investment solve that
  realises no dispatch.
- `storage_plan__dt.csv` (table `storage_plan_dt_ep`, not in the results database) — [MWh] what the plan of an upper
  solve set for each storage at the horizon ends and period ends of the solves it contains, one row per solve and such
  step (most of them look-ahead steps of a roll, so not realised; two rolls can plan the same step): `target` (the planned level that *fix_quantity* from a
  solve with representative periods fixes, or that *follow_quantity* reaches or pays a shortfall for), `floor` (the
  hard floor of *follow_quantity* at the end of the model and at period ends), `level` (the level reached),
  `shortfall` (below the target, *follow_quantity*) and `clipped` (the part of the plan above the solve's storage
  capacity, warning W-0645). The cost of a shortfall is in the solve's objective (`storage_nested_shortfall_penalty`,
  or half the node's `penalty_up`); a shortfall at a look-ahead step is not in the realised cost tables. The run log
  names each sub-solve that ends a horizon below the plan, with the MWh.
- `storage_usage__dt.csv` (table `storage_usage_dt_e`, not in the results database) — [MWh] net use of each storage with `storage_nested_method` *fix_usage* in each realised step: the flows out of its node minus the flows into it, times the step duration (the quantity an upper-level *fix_usage* caps)

## Unit online and startup

- `unit` entity `online_t` parameter — [count] number of units online at each timestep
- `unit` entity `online_average` parameter — [count] average online status over the period, each time step weighted by its duration and its timestep weight (`timeset_weights`, representative-period weights)
- `unit` entity `startup_cumulative` parameter — [count] startups during the period scaled to a full year (weighted by `rp_cost_weight` to handle representative periods correctly)
- `unit__node` entity `startup_energy_t` parameter — [MWh] energy that the unit's start-ups take from the node in each timestep (`unit__inputNode` `startup_input_method` *startup_and_input* or *startup_only*: `startup_energy` × MW started)
- `unit__node` entity `startup_energy_annualized` parameter — [MWh] the same summed over the period and scaled to a full year. The start-up input is also in the unit's input flow from the node (`flow_t`, `flow_annualized`), the commodity cost, the CO2 emissions and the node balance; a *startup_only* arc has no other flow

## Connection online and startup

Only for connections with a `startup_method`:

- `connection` entity `online_t` parameter — [count] units of the connection online at each timestep
- `connection` entity `online_average` parameter — [count] average online status over the period, each time step weighted by its duration and its timestep weight (`timeset_weights`, representative-period weights)
- `connection` entity `startup_cumulative` parameter — [count] startups during the period scaled to a full year (as for units)

## Unit curtailment and VRE potential

For VRE units (units that use an `upper_limit` profile) the model also reports curtailment and potential generation against each output node:

- table `unit_VRE_potential_outputNode_dt_ee` (not in the results database) — [MW] potential VRE generation at the timestep (`capacity × profile`)
- table `unit_VRE_potential_outputNode_d_ee` (not in the results database) — [MWh/a] potential VRE generation summed over the period's time steps (with the timestep weights) and scaled to a full year, like the flows
- `unit__node` entity `curtailment_t` parameter — [MW] potential minus actual generation at the timestep
- table `unit_curtailment_outputNode_d_ee` (not in the results database) — [MWh/a] curtailed energy summed over the period's time steps (with the timestep weights) and scaled to a full year, like the flows; the *total* plot multiplies each period by its years represented
- table `unit_curtailment_share_outputNode_dt_ee` (not in the results database) — [0–1] timestep curtailment / potential
- `unit__node` entity `curtailment_share` parameter — [0–1] period curtailment / period potential

## Node group results

`group` entities with `print_indicators = yes` produce indicator tables aggregating flows / inflows / slacks over their member nodes:

- `group` entity `indicator` (period table) — gives a set of indicators for all `node` members. Each share is a ratio of two energies summed over the period, weighted by the time-step weights: `share = Σ_t w·X / Σ_t w·Y` (never a sum or an average of the time-step shares):
    - *Loss of load share* — [0–1] upward slack ÷ inflow over the period
    - *VRE share of demand* — [≥ 0] VRE generation into the member nodes ÷ inflow over the period (can exceed 1 when VRE is exported out of the group)
    - *Excess load share* — [0–1] downward slack ÷ inflow over the period
    - *Curtailed VRE of demand* — [≥ 0] curtailed VRE ÷ inflow over the period (can exceed 1 when the curtailment is larger than the demand)
    - *Annualized inflow* — [MWh] sum of `inflow` to member nodes scaled to a year
    - *Curtailed VRE of potential VRE* — [0–1] curtailed VRE ÷ potential VRE generation over the period, both on the arcs of the VRE units with an `upper_limit` profile into the member nodes (the group sum of `unit_curtailment_outputNode` and `unit_VRE_potential_outputNode`)
- table `nodeGroup_g_p` (`group_node__horizon`, not in the results database) — the same indicators over the whole horizon: each share is the ratio of the energies over all periods, each period's weighted sum scaled to a year and multiplied by its years represented (`Σ_d y·Σ_t w·X / share_d ÷ Σ_d y·Σ_t w·Y / share_d`), not an average of the period shares; *Inflow (horizon total)* [MWh] replaces the annualized inflow. In a stochastic fan each branch period counts with its years, so the horizon total adds up all the paths
- table `nodeGroup_gdt_p` (timestep table, not in the results database) — exposes the timestep-level building blocks of the above: *Loss of load* [MWh/step], *VRE generation* [MWh/step], *Excess load* [MWh/step], *Curtailed VRE* [MWh/step], *Timestep inflow* [MWh/step], *Curtailed VRE of potential VRE* [0–1], *Annualized inflow* [MWh], *VRE share of demand* [0–1]
- `group` entity `VRE_share_t` parameter — [≥ 0] share of inflow served by VRE sources at each timestep (one column per node group; 0 at a time step without inflow)
- table `nodeGroup_VRE_share_d_g` (not in the results database) — [≥ 0] VRE share of the period's inflow: VRE generation ÷ inflow, both summed over the period with the time-step weights (equals *VRE share of demand* above)
- table `nodeGroup_VRE_share_g` (`group_node_VRE_share__horizon`, not in the results database) — [≥ 0] VRE share over the whole horizon: the total VRE energy ÷ the total inflow, each period scaled to a year and multiplied by its years represented
- `group` entity `flow_annualized` parameter — [MWh] annualized sum of `inflow` to member nodes
- `group` entity `flow_t` parameter — [MWh/step] timestep inflow to member nodes

`group` entities with `print_dispatch = yes` produce a multi-column dispatch table over the group:

- `group` entity `sum_flow_t` parameter — [MWh/step] dispatch decomposed by `(type, item)` where `type` is one of: *slack* (upward/downward), *from_unit*, *from_unitGroup*, *to_unit*, *to_unitGroup*, *from_connection*, *from_connectionGroup*, *to_connection*, *to_connectionGroup*, *from_storage* / *to_storage* (a built-in storage, under its name), *inflow*, *internal_losses* (units/connections/storages)
- `group` entity `sum_flow_annualized` parameter — [MWh] same decomposition, annualized period totals
- `group` entity `ramp_envelope_t` parameter — [MW] the room of the group's flows to change toward the next step, next to the net-load ramp (see [Ramp envelope](#ramp-envelope))

## Flow group results

`flowGroup` entities whose `flow_aggregator` is `standalone_aggregator_only` or `both` produce aggregate flow statistics over their member `(process, node)` legs (listed via `flowGroup__unit__node` / `flowGroup__connection__node`, and a built-in storage's net flow at its node via `flowGroup__storage`):

- `group_flow__d.csv` — per-(flowGroup, period) totals:
    - `cumulative_flow` parameter — [MWh/a] sum of |flow| over the period for all member legs, with the time-step weights, scaled to a full year
    - `average_flow` parameter — [MW] average power (`cumulative_flow` / 8760 h)
- `group_flow__dt.csv` — per-(flowGroup, period, time) **signed net flow** [MW] (sign convention: flow *into* the group's nodes is positive, flow *out of* them is negative). Intended for spreadsheet post-processing; because the values are signed they do not stack, so this series is not meant for stacked dispatch plots.

(For member flows shown as aggregated bands inside a node group's dispatch table, set `flow_aggregator` to `dispatch_plots_only` or `both` instead — see [Node group results](#node-group-results) and the [reference](reference/flow_groups.md).)

## Capacity and investment results

- `unit`, `connection`, `storage` entities `capacity` parameter — [MW, or MWh of energy for a storage] decomposed into:
    - *existing* — capacity assumed at the start of the period: the `existing` capacity in service in the period (as its lifetime and a period-varying `existing` give), before any retirement; retirements, also those decided by earlier solves of the run, are in *divested* of the period they happen in (a life extension carried from an earlier solve is an extension cohort, see below, not existing capacity)
    - *invested* — capacity that comes online in the period (without a construction lead time, the capacity invested in that period)
    - *in_construction* — capacity decided but not yet operating in the period; always present, empty without a construction lead time
    - *divested* — capacity the model decided to retire at the start of the period
    - *total* — capacity in service: `existing + invested − divested`, cumulated over the periods; capacity in construction is not included

    In combined solves (e.g. a chain of solves, or invest then dispatch), each realized investment is counted once, in the period it comes online.

    Period axis covers every period in which an investment **or** a divestment decision occurs (both the invest-eligible and divest-eligible periods feed into `d_realize_invest`), so divest-only periods are visible even when no new capacity is added.

    The capacity plots (*Capacity units*, *Capacity connections*, *Storage capacity*, *Storage flow capacity*) draw a
    subplot per kind (existing, invested, in_construction, divested, total: those with data, in that order, set by
    `subplot_order` in the plot settings) and the periods side by side in each entity's row, one colour per period.
    A subplot holds at most `max_items_per_plot` bars (every period's bar counts); the entities that do not fit flow
    on to the next subplot (`existing_1`, `existing_2`, …).  In a scenario comparison the bars are
    `scenario | period`, each scenario in its colour (`scenarios:` of `plot_settings.yaml`), its periods shaded from
    dark (first) to light (last).

- `unit`, `connection`, `storage` entities `invest_marginal` parameter — [CUR/kW, CUR/kWh for storages, as `invest_cost` / `invest_cost_energy`] effective dual of the investment decision, the value of one more unit of capacity less its cost. For an investment of any size (a connection in whole units: see below) zero means the model is at the unconstrained optimum; positive means an active upper bound (per-entity, per-group, period, total or cumulative caps are summed automatically); negative means the entity is not built and is unprofitable to build (the v_invest column's own reduced cost) — this is the ordinary reading for an unbuilt entity, not an artefact; a numerical artefact instead looks like a non-zero value on a *built* (or at-bound) entity, or an inconsistent sign across these regimes, and is worth investigating.

    *It is empty for a unit or connection whose own operation has integers* in the solve that decides the investment: `startup_method` *integer*, a connection with *exclusive_mip*, a storage with *round_trip_exclusive_mip* and a unit with `large_failure_method` *exact_subunit*. The prices hold for the units online and the directions as they are, and with those more capacity could not be used: it would look worthless, whatever it is worth. Empty means not known, not 0. Other units and connections in the same solve have their value. To get one, leave the integers out (`startup_method` *linear*, or `reduce_unit_detail_method` *integers* in the solve). A storage that is connected through a separate *exclusive_mip* connection, or one with integer start-ups, keeps a value, but it holds for the directions and the units online of the plan: where the storage is not built it can be too low.

    *A connection in whole units* (`capacity_integrality_method` *integer*) is different: its value is **not 0 at the best plan**, and a non-zero value on a built connection is normal. It tells why the connection has the size it has, and is not a result like a market price. It is what one more kW would save less what it costs, with the other whole units, and the units online where they are integers, as the solve chose them:

    - *positive*: more would lower the cost. If the connection could have any size, the best one would be the chosen size or a larger one, but a whole unit more does not pay, or a limit does not allow it. A link that is used fully is a typical case.
    - *negative*: less would lower the cost. The best size would be the chosen one or a smaller one. A link that is not used fully has minus the cost of its capacity. For a connection that is not built it means that no size pays.
    - *empty*: the connection has no capacity in the period and none is decided in it, and the value is not negative. Such a value proves nothing, and it can be far too high: without the connection the price at its end can be undetermined, and an AC line would change the other flows, which the value does not count. The value is also empty when the solve has no prices.

    With several investment periods the value of a period is that of capacity decided in it, over all later periods of the solve in which it is in service, with the retirements as they are. In a solve that leaves out the whole units (`reduce_network_detail_method` *whole_units*) the value is that of an investment of any size.

## Capacity by cohort and retirements

A *cohort* is capacity that came into service together: the existing capacity of an entity, the capacity of one
investment decision, a later plant of a `reinvest_automatic` chain (the plant that replaces the one before at its
end of life) or a life extension. These tables are written when the run has investment, retirement or lifetime
data (a cohort table); they cover the periods of the capacity tables.

- `unit_cohort_capacity__d.csv` / `connection_cohort_capacity__d.csv` / `storage_cohort_capacity__d.csv` (not in the
  results database) — [MW or MWh] the capacity of each cohort in each period it is in service, net of its
  retirements so far. Rows:
    - *cohort* — its name: `existing:<first period>`, `invest:<decision period>`, `gen:<chain>:<k>` (the k-th plant
      of a `reinvest_automatic` chain, `<chain>` the existing capacity or the investment it renews),
      `extend:<period>:<cohort>` (a life extension of `<cohort>` starting in `<period>`)
    - *kind* — *existing* (the existing capacity, and the first plant of its chain), *invested* (an investment,
      and the first plant of its chain), *replacement* (a later plant of a chain), *extension* (a life extension)
    - *period_online* — the period the cohort (plant) started to operate in; *period_end_of_life* — the period
      its life ends at (`end_of_life_method` rounding), empty when it lives to or past the end of the horizon
    - *period* — the period of the value

  Summed over the cohorts of an entity, the capacity is the *total* of the capacity table.
- `unit`, `connection`, `storage` entities `retirement` parameter (table `unit_retirement__d` /
  `connection_retirement__d` / `storage_retirement__d`) — [MW or MWh] the capacity leaving service at the start of
  each period, by cause:
    - *end_of_life* — cohorts reaching the end of their lifetime (and the fall of a period-varying `existing`;
      a rise is no cause), less the capacity a life extension keeps
    - *economic* — capacity the model retired (the *divested* of the capacity table)
    - *replaced* — the capacity of a `reinvest_automatic` plant taken over by its replacement: the capacity
      stays (as a *replacement* cohort)
    - *extended* — the capacity kept in service by a life extension: it stays (as an *extension* cohort)

  From one period to the next the *total* capacity changes by *invested* − *end_of_life* − *economic* (plus a
  rise of a period-varying `existing`).

## CO2 emissions

- table `CO2__` (not in the results database) — [Mt] horizon-total CO2 across all groups and units (uses `years_represented_d` to convert annualized emissions to horizon totals). In a stochastic solve with more than one scenario path this is reported per path (one column per path) instead of pooling every path's emissions into one number — the anchor's shared pre-reveal history and each forecast branch's own periods are alternative futures, not consecutive years to add together.
- `model` entity `CO2_annualized` parameter (table `CO2_d`, `co2__d.csv`) — [t/yr] annualized CO2 emissions of the whole model in each period (plot "Emissions CO2 whole model per period"). Each period times its `years_represented`, summed over the periods and divided by 10^6, gives `CO2__`.
- `group` entity `CO2_annualized` parameter (table `CO2_d_g`, `group_CO2__d.csv`) — [t/yr] annualized CO2 emissions caused (or removed) by units and connections in the group, for every group with node members (`group__node`), whether or not it has a CO2 price or cap. The emissions of a fuel count in the groups of the node the fuel leaves (the commodity node), so a group without commodity nodes has no row. Only the groups with a CO2 price or cap have a CO2 cost.
- `unit` entity `CO2_annualized` parameter — [t/yr] annualized CO2 emissions of the unit's flows, by commodity and node
- `group__co2_plan__period__t.csv` (table `group_co2_plan_dt_gp`, not in the results database, no default plot: "Extras CO2 plan of an upper solve" in group 9) — [t] for the groups with `co2_max_nested_method` *cap_from_upper_level*, per solve, period and time step: `planned` (in the solve that hands the plan: its CO2 from its own first step of the period to the end of each step), `realised` (in each roll that follows the plan: the realised CO2 of the period up to each realised step, earlier rolls and solves included), `limit` (what may have been emitted in the period by the roll's horizon end, earlier rolls and solves included, at that step, mostly a look-ahead step) and `limit_cumulative` (the same for `co2_max_cumulative`, in tonnes times `years_represented` / period share, at the roll's last step).

## Reserves

A built-in storage is listed among the units and connections by its name. Where a unit or connection of the scenario has the same name, the storage
is `<name> (storage)` (with one more " (storage)" when that name is taken too) in the tables `process_reserve_upDown_node_dt_eppe`, `process_reserve_average_d_eppe` and `nodeGroup_reserve_provider_dt_eegee`,
and in the lists of the flow group members; the results database keeps them apart by their classes. The names are chosen for each run on its own: when
only one of two compared scenarios has both a storage and a unit of one name, the comparison can show the storage of the other scenario and that unit in one column.

- `unit__reserve__upDown__node`, `connection__reserve__upDown__node` and `storage__reserve__upDown` (a built-in storage, at its node) `reservation_t` parameter — [MW] reserve provision at each timestep
- `unit__reserve__upDown__node`, `connection__reserve__upDown__node` and `storage__reserve__upDown` `reservation_average` parameter — [MW] the time-step-weighted average MW over the period's realized steps: Σ_t w·Δt·MW / Σ_t w·Δt with `w` the time-step weight (representative periods weigh by the base periods they stand for). The steps of a solve that left reserves out (`reduce_system_detail_method`) are left out of both sums, not counted as 0 MW. This table does not multiply by `reliability`; the group tables below do.
- `group__reserve__upDown` entity `requirement_t` parameter — the reserve requirement of each reserve, direction and group at each time step (`reserve__upDown__group__dt`, table `nodeGroup_reserve_dt_eegp`), from the group's requirement constraints evaluated at the solution, by quantity [MW]:
    - *requirement_timeseries*, *requirement_dynamic*, *requirement_n_1* — the need of each method the group has (`reserve_method`; a column of a method the group does not have is left out): the `reservation`; the flows into and out of the group's nodes × `increase_reserve_ratio` plus the group's demand × its `increase_reserve_ratio`; the largest failure, the flow of a failing unit or connection × `large_failure_ratio`, or the part of it that fails by its `large_failure_method` ([What fails](reference/reserves.md#what-fails-in-a-large_failure-requirement)). With a full subunit, and with *exact_subunit*, the number is all that the failure takes away, the flow and the reserve that fails with it, and all of *provided* counts against it (one requirement per failing process; the raw parquet `output_raw/reserve_group__<solve>.parquet` of a run with `--csv-dump` names the largest one in `n_1_process`)
    - *requirement* — the need of the binding requirement, the one with the largest deficit (need − counted reserve; among equal ones timeseries, then dynamic, then the failing processes by name; the raw parquet names it in `binding_method` and, for a failure, `binding_process`). This is not always the largest need: when no requirement is short, the binding one is the one closest to being short, and its need can be below another method's. For example, a timeseries need of 90 MW with 100 MW counted (10 MW to spare) and a large-failure need of 80 MW with 85 MW counted (5 MW to spare) give *requirement* = 80 MW. The largest need of the group is the largest of the *requirement_timeseries*, *requirement_dynamic* and *requirement_n_1* columns
    - *provided* — the reserve of the group's providers: Σ reserve × unitsize × `reliability` over the units and connections that hold the reserve at a node of the group (a provider at a node counts in every group that has the node)
    - *counted* — the reserve the binding requirement counts: *provided*, but for a large-failure requirement without the own reserve of what fails: all of the process's, or the share of the one subunit or circuit that fails (it cannot cover its own failure); nothing is left out where the requirement holds that reserve already (*requirement_n_1* above). For the failure of a line it includes the free capacity of new lines beside it ([New lines beside a failing line](reference/reserves.md#reserve-that-must-come-through-the-lines)), so it can be more than *provided*. In a time step with a shortfall, only what the lines of a [`dc_power_flow_n_1`](reference/groups.md#n-1-security) network can bring to the failed unit. So *shortfall* = *requirement* − *counted* when there is a shortfall
    - *shortfall* — [MW] the requirement not met (the same as `slack_reserve_t`)
- `group__reserve__upDown` entity `requirement` parameter — the same per period (`reserve__upDown__group__d`, table `nodeGroup_reserve_d_eegp`): *requirement_avg*, *provided_avg*, *counted_avg* and *shortfall_avg* are time-step-weighted averages over the period's realized steps (Σ_t w·Δt·X / Σ_t w·Δt, the steps of a solve that left reserves out not counted), *requirement_max* and *shortfall_max* the largest step values (not weighted). Compare *requirement_avg* with *counted_avg*, not with *provided_avg*: with a large-failure requirement the failing unit's own reserve is in *provided* but not in *counted*. *requirement_avg* averages the binding requirement, which can come from a different method at different steps.
- The reserve price of the group (the sum of the duals of its requirements) is `reserve_price__upDown__group__dt` (results database: `group__reserve__upDown` `price_t`; table `reserve_prices_dt_ppg`, see [Prices](#prices)).
- table `nodeGroup_reserve_provider_dt_eegee` (`reserve__group__provider__dt`, not in the results database) — [MW] the counted reserve (× `reliability`) of each unit or connection at each node for each reserve, direction and group at each time step; per group they add up to *provided*. With `reliability` below 1 it is less than the reserve the unit holds (`reservation_t`).

**More reserve than the requirement is not a fault.** Where the surplus costs nothing, the solver can report any amount between the requirement and what the units can hold.

A step whose solve left reserves out has empty cells in these tables. A reserve held by storage with a `reserve_duration` adds no requirement; it shows as a lower *provided*. After each solve the run log prints `reserve requirement check: solve ..., reserve ..., group ..., step (...): deficit ... MW, shortfall ... MW` for a step where the evaluated requirement and the solver's shortfall disagree (that should not happen; on an accepted near-optimal solve it can be solver tolerance, and the line says so).

## Inertia and non-synchronous generation

- `group` entity `inertia_t` parameter — [MWs] total inertia in the group of nodes at each timestep
- `group` entity `inertia_largest_flow_t` parameter — [MW] largest individual flow coming into the group of nodes with `has_inertia`
- `group` entity `inertia_unit_node_t` parameter — [MWs] inertia contribution per (unit, node) at each timestep, one column per contributing `(unit, node)`; a unit with an `inertia_constant` on both its input and its output at the node has the sum of the two

## Ramps

A ramp is how much a unit's flow changed from the previous time step: the flow at this step minus the flow at
the previous step. It is positive when the flow rose and negative when it fell. FlexTool writes it for every input
and output of every unit, whether or not the unit has ramp limits.

| Table (results database: `unit__node` `ramp_t`) | Unit | Sign | Empty when |
|---|---|---|---|
| `unit_ramp__outputNode__dt`: each unit output | MW per time step (or the node's unit) | + the output rose, − it fell | the step has no previous step: the first step of a solve, the step after a gap in the timeline, the first step of a representative period, or a period that does not continue the previous one |
| `unit_ramp__inputNode__dt`: each unit input | MW per time step (or the node's unit) | + the unit took more from the node, − less | as above |

A unit with an input and an output at the same node has one `ramp_t` in the results database: the change of what it gives less what it takes.

In a rolling solve, the first step of a window is compared with the last realized step of the previous window. No
column is a sum of the others. The room the system has to ramp is in the [ramp envelope](#ramp-envelope) below.

**From MW per step to the ramp speed.** `ramp_speed_up` and `ramp_speed_down` are a share of capacity per minute
(see [Units](reference/units.md)). To compare, divide the ramp by the capacity of that input or output and by the
minutes between the two step centres (60 × the average of the two step durations in hours). Example: a 500 MW
unit on hourly steps has `ramp_t` = −30 MW. That is 30 / 500 / (60 × 1) = 0.001, so it ramped down at 0.1 % of
its capacity per minute, or 30 / 60 = 0.5 MW per minute. With 3-hour steps the same −30 MW is
30 / 500 / 180 ≈ 0.00033. The ramp limit also counts the reserve the unit holds in that direction, so a unit can be
at its limit with a `ramp_t` smaller than its ramp speed allows.

### Ramp envelope

The ramp envelope shows how much each node, and each node group with `print_dispatch` *yes*, could still change its
supply toward the next time step, next to how much the net load changes. It is written for every run; there is no
option to turn it on.

| Table | Results database | Rows and columns | Unit |
|---|---|---|---|
| `node_ramp_envelope_dt_ep` | `node` `ramp_envelope_t` | one column per node and band; every node with a balance, except storage nodes (also the internal state node of a built-in storage) | MW (the node's rate unit, for example `m3/h` for a water node) |
| `nodeGroup_ramp_envelope_dt_gp` | `group` `ramp_envelope_t` | one column per node group (`print_dispatch` *yes*) and band | MW (`Mixed units of measure!` over nodes of different units) |
| `timestep_hours_dt` | `model` `timestep_hours_t` | one value per realized step: the hours a year the step stands for (step duration × timestep weight ÷ the share of the year the period covers) | h/year |
| `transition_hours_dt` | `model` `transition_hours_t` | one value per realized step: the length of the transition to the next step, (duration of t + duration of t⁺) / 2 | h |

**Row t is the change from step t toward the next realized step t⁺** (the values are not per hour: a change of
30 MW between two 3-hour steps is 30). A row is empty when t has no single next step: the last step of the run, the
last step before a gap in the timeline, the end of a representative period, the last step of a period that the next
period does not continue, and a step that more than one shown step continues. In a rolling solve, the last realized
step of a window is filled from the first step of the next window. In a stochastic solve the rows follow the realized
results (the realization dispatch), so the step before the reveal is filled from the realized branch.

The bands (the down bands are stored as negative numbers):

- *ramp_net_load* — net load at t⁺ − net load at t, where net load = demand − the potential of the VRE units (the
  output their profiles allow). Positive: the other units, storages and connections must supply more. The
  potential of a VRE unit that also touches a storage node is not subtracted: that unit is in the storage band.
- *ramp_demand* — the same for the demand alone (demand = −`inflow`).
- *units_up* / *units_down* — how much the units with a flow at the node can raise / lower the supply at t⁺: up to
  their capacity × availability at t⁺ (units with online variables: also within the capacity of the units online in
  both steps, at full output) and down to their minimum load, within their ramp limits, minus the reserve
  they hold at t⁺ in that direction. A unit that takes from the node (an input) raises the supply by consuming less;
  its input is converted with the efficiency of each step. Units with online variables count only the units online
  in both steps: the output of a unit that starts at t⁺, and the drop of a unit that stops at t⁺, is forced
  movement and in no band.
- *storage_up* / *storage_down* — the same for the units and connections between a storage node and the node, and for
  a built-in storage's charge and discharge at its node, also
  limited by what the storage holds at the end of t (and the room left in it) over the duration of t⁺. The
  storage's inflow, self-discharge and state profiles are not considered.
- *vre_up* ("curtailment release") / *vre_down* ("extra curtailment") — the VRE units' room measured against their
  potential, since the net-load line already holds the change of the potential. *vre_up* is the curtailed output
  that can be taken back at t⁺: it is 0 on every step without curtailment, however much the weather rises (the
  rise is in the net-load line). *vre_down* is how much less than the potential allows the VRE units can give at
  t⁺; it can be larger than the VRE's own output, because it includes curtailing the coming rise of the potential.
- *connections_up* / *connections_down* — how much the connections can raise / lower the flow into the node at
  t⁺, within their capacity × availability at t⁺ in each direction (with online variables: also within the
  capacity of the units online; losses on the sending side: an export at full
  capacity draws capacity ÷ efficiency), minus the reserve the connection holds at the node at t⁺. The far end of
  the connection is not considered.

Everything is measured at t⁺: the capacity, availability and efficiency of t⁺, the reserve held at t⁺ and the ramp
limits of the solve that realized t⁺ (a solve that leaves the ramp limits out, `reduce_unit_detail_method`, has no
ramp cap). A node group sums the bands of its member nodes; a unit or connection with all of its nodes in the group
counts 0, and member storage nodes (and built-in storages) count as outside the group.

**A band is never negative.** Each flow's room is clipped at 0 before the flows are added up: a forced movement
shows 0 room, not a negative room, and one flow's forced movement does not take room from another. Examples: a
unit that stops at t⁺, an availability or a potential that falls below the current flow, a reserve at t⁺ larger
than the current flow allows, an efficiency change that raises a unit's consumption at the same output, curtailment
that disappears at sunset.

**Reading the plot.** The net-load ramp should lie inside the envelope: −(sum of the down bands) ≤ *ramp_net_load*
≤ sum of the up bands, after the change of the node's slack (loss of load − excess load) is taken out. The room
between the line and the edge is the spare ramping capability. Where a flow was clipped, the envelope is wider than
what the system can really do: the line cannot reach that edge. The line can be outside the envelope when:

- a unit with a flow at the node (or in the group) starts or stops at t⁺;
- a storage in the storage band has an inflow, a self-discharge or a state profile;
- the node's slack (loss of load or excess load) changes between the two steps;
- in a node group, a unit or connection inside the group has losses: it counts 0 in the bands, so the change of its
  losses is in no band (a lossy connection between two member nodes, for example).

**Ramp frequency.** The ramp frequency (histogram) of a node or node group shows, per period, how often the net
load and the demand change how fast: the rate is *ramp_net_load* (or *ramp_demand*) ÷ *transition_hours* [MW/h],
and each step weighs its *timestep_hours* [h/year], so the bars add up to the hours a year of the filled rows (empty
rows, such as the last step of a block or period, are dropped). One
set of bins serves every series of the plot (both rates, every compared scenario): from −M to +M, M the largest
rate, the bin width the smallest of 1, 2 or 5 × 10ⁿ MW/h that gives at most about 40 bins, one bin centred on 0. The
vertical lines are the smallest up room and the smallest down room over the shown steps, per transition divided by
its *transition_hours*: a net-load rate beyond them was close to the limit at least once.

**Where to see it.** In the [Result viewer](flextool_gui_interface.md#result-viewer), Dispatch mode, the view
selector next to the time range chooses *Dispatch*, *Ramp envelope* (the bands stacked over the Start / Duration
window, up above zero and down below, units nearest zero, then storage, VRE and connections; the demand ramp as a
solid yellow line and the net-load ramp as a dotted black one over them) or
*Ramp frequency* (the histogram of the selected scenario, every period) for the selected node or node group. The
scenario comparison with dispatch plots writes `ramp_envelope_nodeGroup_<group>_<scenario>.png` (one per scenario)
and `ramp_frequency_nodeGroup_<group>.png` (every compared scenario in one histogram) to `output_plot_comparisons/`
for every node group with `print_dispatch` *yes*, and `ramp_envelope_node_<node>_<scenario>.png` /
`ramp_frequency_node_<node>.png` for every node when the GUI's **Debug** option is on (`--debug` of
`flextool-scenario-results`), as for the per-node dispatch plots; with [Write plotted data](#plotted-data-as-csv)
each comes with a CSV file. The colours are `categories: ramp_envelope_bands:` in the project's
`plot_settings.yaml` (keys `connections`, `vre`, `storage`, `units` — a band's up and down part alike —,
`ramp_demand` and `ramp_net_load`; by default connections pink, VRE green, storage blue, units brown, the demand
ramp yellow and the net-load ramp black). A project file without that section uses the bundled colours.

## DC power flow

When the network contains DC-power-flow connections / nodes (`is_dc_power_flow = yes`):

- table `dc_angle_dt_e` (not in the results database) — [rad] voltage angle at each timestep
- table `dc_angle_diff_dt_e` (not in the results database) — [rad] angle difference across the connection at each timestep

### N-1 security

A `dc_power_flow_n_1` group ([N-1 security](reference/groups.md#n-1-security)) has these tables, for the realized time steps. In the
results database they are parameters of the `connection`: `n_1_loading_t`, `n_1_loading`, `n_1_worst_outage_t` and `n_1_worst_outage`, and of the `model`:
`n_1_lost_t` and `n_1_lost`, with the name of the outage as the first index. For each protected line they show the **worst outages**, of all outages that are checked: the one after which
the line is fullest, and the one with the largest overload. **Read them together with the reserve shortfall** (`reserve__upDown__group__dt`): the network
is N-1 secure only where no line has an overload and reserve covers every outage. Power that nothing replaces flows on no line, so a
loss without enough reserve shows as a shortfall, not as a loading. The warning W-0411 looks at both. The two outages can differ. When one circuit of a line of 2 × 100 MW
fails, 150 MW on the circuit that is left is a loading of 1.5 and an overload of 50 MW. When the line beside it fails, 285 MW on both
circuits is a loading of 1.43 and an overload of 85 MW. Of equally bad outages the first by name is shown.

Where the solve decides on AC lines in whole units (`capacity_integrality_method` *integer*), the tables are those of the network that it built. A line that is not
there has no values and is no outage. An overload can then follow an outage that the solve did not check, and it is not priced:
one that a new line keeps from splitting the network. Where a solve that leaves out whole units (`reduce_network_detail_method` *whole_units*) builds such a line in part, nothing is known about the lines of its
network in that period: they have no values, and the solve is not known to be N-1 secure. What the solve paid for their overloads is still in *overload_energy* and in the costs.

- `n_1_loading_dt_e` — each time step × (connection, parameter):
    - *loading* — [-] the largest of the flows after an outage divided by the rating after it. Above 1 the network is not N-1 secure; at most 1 is not enough for it (see above).
      Empty where the line has no rating.
    - *flow_after* — [MW] the flow after the outage of the loading, positive from the line's first node to its second, with the dispatch of before the outage. After the outage of a
      unit, a storage, an `is_DC` connection that leaves the network or a line that splits it, it includes the reserve that replaces the power, as the solve chose
      it. Another use of the reserve could load the lines less, so a loading below 1 or of 1 does not say that this line limits the result.
    - *rating_after* — [MW] what the line may carry after that outage: capacity × `availability` × `post_outage_rating_ratio`. When
      it is an outage of one of the line's own circuits, it is the part of the circuits that are left.
    - *overload* — [MW] the largest flow above the rating after an outage, 0 when the line stays within its rating after all of them.
- `n_1_worst_outage_dt_e` — each time step × (connection, parameter): the names of the outages. *outage* is the one of the loading and
  *overload_outage* the one of the overload, empty without an overload. The name is that of the line or `is_DC` connection that fails, with
  `__all_circuits` when all its circuits or units fail together (`large_failure_method` *whole_flow* with `virtual_unitsize`), and ` (of <line>)` behind that if another connection has this name. Of a line with *whole_flow* the outage of one circuit is
  there for the line itself only: the loading of the other lines is the one after the outage of all circuits. In two cases it is there for the other lines too, because the outage of all circuits does not cover it: when that outage would
  split the network without a line that the solve can build, and when the line has coarse time steps (`new_stepduration`) and other lines are in service in only a part of a coarse step. A unit, a storage or an `is_DC` connection
  that leaves the network, and a line with a `large_failure_ratio` that splits it, has the reserve that replaces its power behind its name, *coal (primary up)*, and also the node or the reserve
  group where it has several; a storage with the name of a unit or connection is called *coal (storage) (primary up)*, with *(storage)* as in the [reserve tables](#reserves). It is no outage in a time step in which it loses nothing, as a storage that charges.
- `n_1_loading_d_e` — each period × (connection, parameter): *loading_max* [-], the largest loading; *overload_hours* [h/a], the hours a
  year with an overload; *overload_energy* [MWh/a], the overload that the model paid `penalty_n_1_overload` for, summed over the period
  and scaled to a full year. The energy times the penalty is the *N-1 overload penalty* of the costs.
- `n_1_worst_outage_d_e` — each period × (connection, parameter): the *outage* behind the largest loading, its *time* step, and in
  *outage_kind* what fails: *line*, *circuit* (one circuit of the line; all of it where only one is in service), *all_circuits*, *link* (an `is_DC` connection), *link_unit* (one of its
  circuits), *link_all_units*, *unit* or *storage* (the part of it that its `large_failure_method` lets fail). *overload_outage*, *overload_outage_kind* and *overload_time* are the same for the largest overload of the period.
- `n_1_lost_dt_e` and `n_1_lost_d_e` — [MW] each time step, and the largest of each period, × outage: the power lost by an outage that
  splits the network: the flow of what fails, less what reserve replaces on the side that received it. Reserve replaces it only where the line has a
  `large_failure_ratio` at that end ([Outages that split the network](reference/groups.md#n-1-security)). The part without a ratio has no price, and no line is checked after it. Empty in the time steps
  where the outage does not split the network.

The *overload_energy* can differ from the *overload* of the time steps times their hours:

- It is more where one outage overloads the line in one direction and another outage in the other direction, in the same time step. The
  model pays for both, and *overload* shows the larger one.
- It can be less for a line with coarse time steps (`new_stepduration`), when some outages change its flow within a coarse step. The model
  pays for the average overload of the coarse step after some outages and for the overload of each time step after others.

A period can be shared by two solves, one of which leaves N-1 security out (`reduce_network_detail_method`). The time steps of that solve were
not checked. They are empty in the tables per time step, and in the tables per period they do not count as hours with an overload. So 0
*overload_hours* then says nothing about them.

A solve that is not N-1 secure, or not known to be, gives one warning in the run log (W-0411), with the number of lines and time steps and the largest overload,
its line and its outage, and with the number of outages that reserve does not cover and the largest part, in MW, that is missing. An outage does not count there when
another one of the same requirement misses as much or more in the step and the units could cover it with the capacity that they have free. The power
lost by an outage that splits the network gives none where the line has no `large_failure_ratio`; with one, the part that reserve does not cover counts as that of a unit does. An overload also has the cost line *N-1 overload penalty* in the [cost tables](#costs). The cells of a solve that leaves N-1 security out (`reduce_network_detail_method`) are empty.

Where demand is unserved and N-1 security may be the cause, one warning per solve says so (W-0419), with the nodes and how to find out.
There is none where power is as scarce in all of the network that lines join to the node.

## Compliance fees

A user constraint with `fee_above` or `fee_below` may deviate from its constant at the fee (see the User
constraints reference, "Compliance fees"); a flow group's flow limit, a profile or a CO2 cap with a fee may be
violated at the fee ([Compliance fees](compliance_fees.md) describes what all fees share). Only a run with a fee has
these tables and cost lines.

- `constraint_fee_dt_cstp` — each realized time step × (constraint, side, tier, quantity): `deviation`, in the
  constraint's own unit, of the rows per time step, and `cost` [CUR] = deviation · fee · step duration · timestep
  weight.
- `constraint_fee_d_cstp` — each period × (constraint, side, tier, quantity): `deviation` (a row per time step: per
  year, Σ deviation · step duration · weight / period share; a period row its own deviation: per year for a
  `period_total` row, in the constraint's unit for a row of capacity terms only) and `cost` [CUR/a].
- The cost tables: *user constraint fee* (rows per time step, in `costs__dt` and annualised / discounted like the
  operating costs) and *user constraint period fee* (period rows, a year's fee discounted like operations).

A flow group with a fee on a flow limit (see the Flow groups reference, "Compliance fees"):

- `flowGroup_fee_dt_glstp` — each realized time step × (flowGroup, limit, side, tier, quantity): the instant-flow
  limits, `deviation` [MW] of the net flow above the max / below the min, and `cost` [CUR] = deviation · fee · step
  duration · timestep weight.
- `flowGroup_fee_d_glstp` — each period × (flowGroup, limit, side, tier, quantity), per year: `deviation` [MWh/a]
  (an instant limit: Σ deviation · step duration · weight / period share; a cumulative limit: the settled violation)
  and `cost` [CUR/a]. A cumulative limit is settled once from the realized flow of the period, by the last roll or
  solve that realizes steps of it: the violation is the realized flow beyond the limit times the realized hours,
  priced through the fee ladder, and annualised by the period share like the operating costs. It is not the sum of
  the rolls' planned violations.
- The cost tables: *instant flow fee* (per time step, in `costs__dt`, annualised / discounted like the operating
  costs) and *cumulative flow fee* (the settled fee per year, discounted like operations).

A profile with `fee_above` or `fee_below` (a curtailment cost, a soft profile, a soft target; see the Units
reference, "Compliance fees on profiles"):

- `profile_fee_dt_eefstp` — each realized time step × (entity, node, profile, side, tier, quantity): the unit,
  connection or storage (a built-in storage's internal parts are shown as the storage), the node of the profiled
  flow (the node the flow goes to, or comes from on an input or a charge; a direct unit's one flow shows its output
  node) or of the storage state (a built-in storage's internal state node), and the profile; `deviation` [MW; MWh of
  storage level on a state profile] — for a curtailment cost the curtailment, profile × availability × capacity −
  flow, reserve headroom included — and `cost` [CUR] = deviation · fee · step duration · timestep weight. A
  curtailment cost of a unit whose flow is decided once per coarse step (a coarser `new_stepduration` of its
  nodes) is evaluated in each time step against that step's profile, so a single step can show a negative
  curtailment where the profile is below the coarse step's flow; the sum over the coarse step is its
  curtailment.  Where a fee is on a side that the `profile_method` makes hard and the unit, connection or storage holds
  reserve, two more quantities follow: `reserve_deviation` and `reserve_cost`, the parts of `deviation` and `cost` that are
  reserve held beyond the profile and not flow. The flow's own deviation takes the cheapest tiers of a ladder.
- `profile_fee_d_eefstp` — the same per period and year: Σ deviation · step duration · weight / period share
  [MWh/a] and the cost [CUR/a].
- The cost tables: *profile fee* (in `costs__dt`, annualised and discounted like the operating costs).

A group with a fee on a CO2 cap (see the Groups reference, "Compliance fees on the CO2 caps"):

- `group_fee_d_glstp` — each period × (group, limit, side, tier, quantity), per year: `deviation` [t/a] and `cost`
  [CUR/a] of the emissions above the cap, settled from the realized emissions. *annual* (`co2_max_annual`): the
  excess of the realized emissions of the period over the cap times the share of the period realized, by the last
  roll or solve that realizes steps of the period, annualised by the period share. *cumulative* (`co2_max_cumulative`): the
  excess of the run's realized emissions (each period's annual emissions times its `years_represented`) over the cap
  times the share of the horizon realized, spread over the realized periods by their represented years and divided by
  `years_represented`. Neither is the sum of the rolls' planned excess.
- The cost tables: *CO2 fee* (the settled fees of both caps per year, discounted like operations).
- The CO2 prices `co2_price_annual_d_g` / `co2_price_cumulative_d_g` are then at most the fee (the cumulative cap's in discounted
  currency per horizon tonne).

A tier is one tier of a fee ladder, `1` for a fee given as a constant, a period or a time map.

## Market stages

A `market_design` solve (extension *complex solves*; [How to simulate day-ahead, intraday and real-time
markets](how_to/solve_sequences.md#how-to-simulate-day-ahead-intraday-and-real-time-markets)) writes the results of
its realization stage (the last one) as the run's results, like any solve. The other stages write only these tables,
in a run with a market design. Their rows are (`solve`, `period`, `time`): `solve` is the stage, `period` and `time`
the time steps of the design solve. A stage with longer time steps repeats its value on each time step it covers;
where the fixing windows of a stage overlap (`fixing_duration` longer than the jump), a time step has the value of the
stage's latest roll that holds it. None of them is in the results database.

- `market_online__dt` (table `market_online_dt_e`, `process`) — [units] the units online that each stage fixed
  (`fixes` `online`) over the fixing window of each of its rolls, as the stage decided them: before a later stage
  lowered or released a fix (the run log lists those, note W-0599).
- `market_flow__dt` (table `market_flow_dt_eee`, `process`, `source`, `sink`) — [MW] the flows each stage fixed
  (`fixes` `flow`): the flows into a node (a unit's outputs, a connection's flow, a unit without an output: its
  inputs); a two-way connection with one flow variable shows its signed flow, one with two variables each
  direction.
- `market_reserve__dt` (table `market_reserve_dt_eppe`, `process`, `reserve`, `updown`, `node`) — [MW] the reserve
  awards each stage fixed (`fixes` `reserve`).
- `market_prices__dt` (table `market_prices_dt_e`, `node`) — [CUR/MWh] the price of each stage: the shadow price of the
  node balance of each of its rolls (as `node_prices__dt`) over the roll's fixing window, the realization's over its
  jump (there it equals `node_prices__dt`). A stochastic stage gives the probability-weighted mean over its forecasts.
  The prices of a stage with integer variables are those with the units online as the stage decided them, see
  [Prices of a solve with integers](#prices-of-a-solve-with-integers). A roll without prices has no rows (where a stage's
  fixing windows overlap, a time step has the price of the latest roll that holds it, so none from a roll without
  prices, never an earlier roll's). The price of a later
  stage is the cost of re-dispatching the system with what the earlier stages fixed, not an imbalance price: FlexTool
  does not settle deviations.
- `market_imbalance_online__dt`, `market_imbalance_flow__dt`, `market_imbalance_reserve__dt` (tables
  `market_imbalance_online_dt_e`, `market_imbalance_flow_dt_eee`, `market_imbalance_reserve_dt_eppe`) — what the
  realization ran (units online, MW, MW) minus the last value a stage fixed, at each realized time step that some
  stage fixed: the value of the stage that decided last for that time step, as decided (a lowered or released fix
  therefore shows as an imbalance); a realized time step longer than the design's time steps compares with their
  duration-weighted mean. `solve` is the realization stage.

The fixes a stage holds only in part through the last-resort slack cost the node's or the reserve's penalty: the cost
tables show it as *flow fix slack penalty* and *reserve fix slack penalty*, and the run log lists each such fix
(notes W-0700, W-0701).

## Slack and penalty values

Slack uses are listed in the [Energy balance in nodes](#energy-balance-in-nodes) section (`Loss of load`, `Excess load` and per-node `slack_up` / `slack_down` parameters with `_t` and annualized variants) and aggregated in [Costs](#costs). Group-level slack tables:

- `group` entity `slack_capacity_margin` parameter — [MW] capacity-margin shortfall in investment periods. It is the shortfall of the solve that decided the investments: in an investment → dispatch chain it is the investment solve's, shown under the investment solve, and its penalty is in the costs (*capacity margin penalty*). The forecast branch periods of a stochastic fan are not realized, so this table and the costs leave out their shortfalls; `capacity_margin__d` has them.
- `group` entity `capacity_margin` parameter — the capacity margin of every solve with investment periods, rolling solves excepted (`capacity_margin__d`, table `nodeGroup_capacity_margin_d_g`), per solve, group and investment period (look-ahead and forecast branch periods included, not only realized ones) at the binding step `binding_time`, the time step with the largest deficit (requirement − counted; on a group whose row is averaged over coarse steps, the first time step of the coarse step): *margin* [MW] (the `capacity_margin_absolute`, or `capacity_margin_relative` × the peak), *peak_demand* [MW] (the peak demand of the group's nodes over the period's original timeline), *demand* [MW] (at the binding step), *requirement* [MW] (margin + demand), *firm* and *vre* [MW] (the counted capacity of firm units and of VRE units at their profile, with availability), *storage_flow*, *unit_flow*, *connections_net* and *consumption* [MW] (the flows of storage-backed units minus the slack energy of the storage nodes feeding the group, of the other units counted by their flow, of connections and of the group's consumption, signed as in the node balance), *dumped* [MW] (minus the downward slack), *counted* [MW] (their sum), *shortfall* [MW] (max(0, requirement − counted) at the binding step: 0 when the margin holds), *penalty_cost* [M CUR] (shortfall × `penalty_capacity_margin` × 1000 × the operational discount factor, as in the costs) and *capacity_price* [CUR/kW/a] (the shadow price of the margin: what one more kW of margin would cost; it equals `penalty_capacity_margin` while there is a shortfall, and is empty for a solve without [prices](#prices)). In the results database the binding step is not carried (the value is category → solve → period); it is in the CSV and parquet tables.
- `group` entity `capacity_margin_contribution` parameter — [MW] what each unit, connection and node counts in the group's capacity margin at its binding step (`capacity_margin_entity__d`, table `nodeGroup_capacity_margin_entity_d_g`), by class: *firm*, *vre*, *storage*, *storage_slack* (minus the slack energy of a storage node feeding the group, per hour of the step), *unit_by_flow*, *connection*, *consumption* and *dumped* (a node's downward slack; a node that dumped nothing is left out). They add up to the columns of `capacity_margin__d`: *firm* → *firm*, *vre* → *vre*, *storage* and *storage_slack* → *storage_flow*, *unit_by_flow* → *unit_flow*, *connection* → *connections_net*, *consumption* → *consumption*, *dumped* → *dumped*. A row sums to *counted*. A unit that you expect to count but that is missing, or counts by its flow, shows which rule of the [capacity margin](reference/groups.md#the-capacity-margin) applies to it.
- `group` entity `slack_inertia_t` / `slack_inertia` — [MWs] inertia shortfall, timestep / annualized
- `group` entity `slack_nonsync_t` / `slack_nonsync` — [MW] non-synchronous-share shortfall, timestep / annualized
- `group__reserve__upDown` entity `slack_reserve_t` / `slack_reserve` — [MW] reserve shortfall, timestep / annualized; the requirement it falls short of, and what each provider counts, is in [Reserves](#reserves) (`reserve__upDown__group__dt`)
- table `n_1_loading_d_e` (not in the results database), *overload_energy* — [MWh/a] flow of the lines above their ratings after an outage, as the model priced it; see [N-1 security](#n-1-security)

For the sign / direction conventions of slacks, see [Slack convention](dev/slack_convention.md). For how block-aware solves (flex-temporal decomposition) feed into these tables, see [Decomposition](dev/decomposition.md) — the result writers operate on the fine-timeline solution, so the tables look as those of a solve without coarse groups. For a solve decomposed with Benders, see the next section.

## Results of a Benders solve

A solve with `decomposition` = *benders* (see [How to use Benders decomposition](how_to/performance.md#how-to-use-benders-decomposition-spatial)) ends with a **final solve**: after the Benders loop, FlexTool solves the whole model once with every investment, retirement and life-extension decision fixed to the Benders result. The log says so in two lines (`[benders <solve>] final solve: the whole model with these investments fixed` and a reminder of `--benders-final-solve off`). The final solve is an ordinary solve of the undecomposed model under the Benders solve's name, so it writes every result table — dispatch, prices, costs, `summary_solve`, capacities and the investment marginal values — and hands the next solve the same results as an undecomposed solve would (capacities, cumulative CO2 and commodity totals, storage levels and targets of nested solves). Its tables equal those of the same model solved without decomposition up to the Benders optimality gap (`benders_tolerance`): the investments are the Benders ones, the dispatch and prices are those of the whole model with them. A Benders solve that did not converge (it reached `benders_max_iter`) still runs the final solve with its best investments; the run says the solve did not converge, and the run status file (`_run_status.json`) records the solve as `not_converged`. The final solve's outcome is in that file under the solve's `benders.final_solve` (`accepted`, `model_status`, `objective`). The solve's own `objective` in that file stays the Benders upper bound; `summary_solve` and `benders.final_solve.objective` give the final solve's objective, which differs from it by at most the optimality gap.

The final solve needs the memory of the whole model. It runs like the run's other solves: in FlexTool's process, or with `--save-memory` in a separate solver process (HiGHS), where running out of memory is a failed final solve rather than a stopped run. If the whole model does not fit, `--benders-final-solve off` (`FLEXTOOL_BENDERS_FINAL_SOLVE=off`) skips it:

- **A Benders solve followed by other solves** writes its investment and retirement decisions, their costs, its capacity tables and its row of `summary_solve` (objective = the Benders upper bound); the `solve` column names the Benders solve. Its dispatch, prices and operational costs come from the solves after it: a period the Benders solve covers but no later solve does has no dispatch rows. The investment marginal values (`*_invest_marginal__d`, `dual_invest_*`) are not written for it (note W-0571). The next solve receives the invested capacity.
- **A Benders solve that is the last solve** writes the same investment results (warning W-0570). Its periods have no dispatch: the dispatch tables (flows, node balances, prices, storage, slacks, emissions) have no rows for them, and their operation and penalty cost cells are empty; the earlier solves' results are as usual. When it is the run's only solve, the dispatch tables and the tables per time step are not written, the cost tables have only the investment and fixed cost categories, and `summary_solve` gives the Benders upper bound as the objective with only the investment and fixed cost lines. Add a dispatch solve after it to get the dispatch.

If the final solve fails (infeasible, stopped by a time limit without a solution, the separate solver process of `--save-memory` stopped, or the whole model does not fit in memory while FlexTool builds it, scales it or reads its solution), the run says so (warning W-0572) and goes on: the Benders solve writes its investment results as with `off` (whether other solves follow, precede it or not). If the final solve's objective is outside the Benders bounds, W-0572 says so too and the final solve's results are written. The Benders investments are a feasible plan of the whole model, so either case points to numerical trouble or a fault in the decomposition.

## Order in plots

The result viewer and the image files show the labels of a plot (rows, lines, bars, subplots, files, legend) in one order:

- What `plot_settings.yaml` lists comes first, in the order of the file; **Colors, order...** in the result viewer edits it.
- Other units, nodes, connections, storages, groups and scenarios follow alphabetically. Upper and lower case count as
  the same, and numbers are compared as numbers (`node2` before `node10`).
- Periods, time steps and solves always stand in the order of the timeline. FlexTool's own categories (cost types,
  existing / invested / total, …) keep the order of the result table.
- A scenario comparison merges the timelines of the scenarios: a time step they share is at the same place for all, and a
  step that only some of them have stands at its place in the timeline. The combined tables and the comparison
  workbook have their rows in the same order.
- The legend of a stacked plot lists the items as they are on the stack: for areas and vertical bars from the top down to
  zero, then the negative ones from zero down; for horizontal bars from left to right.
- A legend at the end of a row of subplots counts for all subplots of the row that show the same items. A subplot with
  other items has its own legend beside it, with its own colours, unless the plot gives its items fixed colours.

## Zero and empty in bar plots

In a bar plot, in the result viewer and in the image files alike:

- **"0"** at the place of a bar means that the result is exactly zero. A plot with value labels writes it in their format
  (`0%`). A stacked bar gets one "0" when it has values and all of them are zero.
- **A blank place** means that there is no value: the result does not have this combination (for example a period in
  which only another scenario has results), or its value is not known (for example the capacity factor of a unit
  without capacity).
- A value that is too small to be seen beside the others never gets a "0". In a plot without value labels its bar is
  a hairline or not visible at all: take the number from the [plotted data](#plotted-data-as-csv) or the result table.
  The same holds for a part of a stack, or a whole stack. Its name is on the axis or in the legend all the same.

Many plots leave out what has nothing to show. With `skip_data_with_only_zeroes: true` in the plot configuration
(`default_plots.yaml`, or your own copy of it; the default is `false`), a bar label, a legend entry or a line whose
values are zero **or empty** throughout is not in the plot at all: it has neither a place nor a "0". Empty values count
like zeros here, so the plot does not tell which of the two they were. A zero beside other bars of the same label stays,
with its "0". Set it to `false` to see everything.

`value_label` in the same file writes the value at the tip of each bar (`dynamic`, or a format such as `'.0%'`), except
on stacked bars. Only a true zero reads as zero there: a value that the format would round to it gets more decimals.

## Plotted data as CSV

With **Write plotted data (CSV)** in the GUI's Png settings, `--write-plot-data` on `flextool-run`,
`flextool-write-outputs` or `flextool-scenario-results` (Spine Toolbox users can add it to the tool's command-line
arguments), or a top-level `write_plot_data: true` in the project's `plot_settings.yaml`, each plot file gets a CSV
file next to it with the data drawn in it: `output_plots/<scenario>/<plot>.png` comes with `<plot>.csv`, a plot
split into several files writes `<plot>_01.csv`, `<plot>_02.csv`, … with the data of each file, and the comparison
plots and dispatch plots in `output_plot_comparisons/` get theirs too. Any one of these turns it on. It is off by
default and then costs nothing.

- Rows are the x axis of the plot (the time steps, or the bars), with the row index levels (for example `period`,
  `time`) as the first columns. Only the plotted time window is written, and the gap rows that leave a gap in a
  line at a [timeline break](#model-outputs) are not.
- Columns are the plotted series (lines, stacks, bars), with one header row. When a series is named by several
  dimensions, its header is their values joined with ` | `, in the order of the result's dimensions; the dimension
  names themselves are not written. For example, in a comparison plot of unit output with the scenario first and the
  unit second, the column `base | coal_plant` is unit `coal_plant` in scenario `base`. A series named like one of
  the first columns (for example an entity called `time`) gets ` (series)` added to its name.
- A leading `subplot` column names the subplot of each row when the file has more than one subplot.
- Values are as plotted, after `multiply_by` (the unit is in the plot's axis label). For a stacked plot, each
  column is that series' own value, not the stacked total, so do not add the columns up again. Where a line is drawn
  as the sum over a dimension the plot does not show, the column is that sum. A cell that is empty in the
  results stays empty, and a zero is `0`; a bar plot shows them apart too (see [Zero and empty in bar
  plots](#zero-and-empty-in-bar-plots)).
- A dispatch plot's CSV has a `period` and a `time` column for the steps of the plotted time window (the periods
  one after another), the flows, and the demand line as a `Demand` column, as in the legend (`Demand (line)` if a
  flow is already called `Demand`). `dispatch_data.xlsx` (scenario comparison with `--write-dispatch-xlsx`) has one
  sheet per dispatch plot with the same `period` and `time` columns, a value on every row.
- A ramp envelope plot's CSV has the `period` and `time` columns of the plotted window, the eight bands (the down
  bands negative) and `ramp_net_load` / `ramp_demand`. A ramp frequency plot's CSV has one row per bin
  (`bin_from`, `bin_to`, MW/h), the hours a year of each `<scenario> | net load [h/year]` and
  `<scenario> | demand [h/year]`, and the `smallest up room` / `smallest down room` lines, with a `subplot` column
  (the period) when the run has several periods.
- If a CSV cannot be written, the log has a warning naming the file, and the plots are still made.
- In `plot_settings.yaml`, only `write_plot_data: true` (no quotes) turns this on; a quoted `"true"` or any value
  that is not `true` or `false` leaves it off with a warning.

The CSVs are removed with the plots when the plots are made again.
