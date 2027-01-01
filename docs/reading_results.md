# Reading results

A FlexTool run writes many result tables. This page says where to look first, in which order, and what the main tables and their units mean. [Model outputs](results.md) describes every result, and the [Results catalogue](results_catalogue.md) lists every table with its files, columns and units.

!!! warning "Before you read the results"
    In **Executed scenarios**, an orange scenario name means that FlexTool changed or ignored part of the input to run the model; hover the name to see what. Change the input until the name is no longer orange, and skim the run log too: its other warnings do not colour the name but can still matter. See [Check the warnings](tutorial.md#check-the-warnings).

## Where the results are

- **Results viewer.** In the FlexTool window, **Results viewer…** in the side menu opens the viewer for the scenarios checked in **Executed scenarios**; the ▶ of a row there opens it on that scenario, also when the row is not checked. Its **Single** button shows the plots of one scenario and **Comparison** compares several; see [Result viewer](flextool_gui_interface.md#result-viewer). The viewer lists plots by title (*Loss of load (upward slack)*, *Capacity units*, …), not by the table names this page uses.
- **Files.** Each run writes its tables as parquet files to `output_parquet/<scenario>_<source number>/` (the FlexTool window adds the number of the input source to the folder name; a run from the terminal uses the scenario name alone), and on request as CSV (`output_csv/<scenario>_<source number>/`), Excel (`output_excel/`) and plots (`output_plots/`).
- **Plot data.** With **Write plotted data (CSV)**, each plot comes with a CSV file of the data drawn in it, which is often the easiest table to take into a report; see [Plotted data as CSV](results.md#plotted-data-as-csv).

**Table names.** This page uses the names of the CSV files, which are also the sheet names of the Excel workbook. The name says what a table holds: the entity classes first (`unit`, `node`, `connection`, `group`), then the resolution. `__dt` is per period and time step, `__d` per period. For example, `unit__outputNode__dt` is the output of each unit to each node in each time step, and `unit_capacity__d` the capacity of each unit in each period. The parquet files keep FlexTool's internal names (`unit__outputNode__dt.csv` is `unit_outputNode_dt_ee.parquet`, `unit_capacity__d.csv` is `unit_capacity_ed_p.parquet`); the [Results catalogue](results_catalogue.md) gives both names of every table.

**Tables that need a feature.** A table marked *(when used)* below is written only when the model has what it describes (an investment, a reserve, a capacity margin, representative periods, …); a run without it has no such file.

## Check the results in this order

### 1. Did the run succeed?

A run that did not finish has no usable results. The FlexTool window shows the run's state in **Executed scenarios**: a red row failed, an orange one has warnings that change what the model did (its tooltip lists them) and an italic one was made from an input file that changed since (see [Executed scenarios](flextool_gui_interface.md#executed-scenarios-x)). `_run_status.json` in the scenario's `output_parquet` folder holds it, and `_run.log` the messages of the run. Read the warnings in the log: they name data that the model did not use as you may have meant.

`summary_solve.csv` gives an overview of each solve: the objective, the costs split into operations, investments, fixed costs and penalties, the discount factors of the periods, the CO2 total and every slack the model used. It is in `output_csv/<scenario>_<source number>/`, written by every run, also when **Scenario csvs** has its **Auto-gen** unticked (CSV output off): then it is the only result file there, next to the run's `timings.csv`. A later **Gen.** of the csvs from the parquet results keeps it but cannot make it again. The same summary ends the run's log, and it is not in the viewer or the comparison workbook.

### 2. Are there slacks?

A slack is a requirement the model could not meet, at a penalty cost: unserved demand, excess energy, a reserve, inertia or capacity margin shortfall. With a slack, the results show a system that does not work, so find the cause before reading on.

- `summary_solve.csv` lists the slacks used and the *Penalty (slack) costs*. Its Created / Removed / Inertia / NonSync / Reserve / N1Overload lines are the period's slack summed over the time steps as Σ w·Δt·slack (time step duration Δt and timestep weight w, as the penalty in the objective): the amount over the time steps the model solves, not scaled to a year. With timeset weights or representative periods this is the represented sample (the weights have mean 1 by step count, so for equal step durations Σ w·Δt is the solved time). The CapMargin line is per period. N1Overload is the flow of a line above its rating after an outage (N-1 security).
- `slack__upward__node_state__dt` and `slack__downward__node_state__dt` [MW]: unserved demand (*loss of load*) and excess energy at each node. The `__d` tables give each period's slack summed over its time steps and scaled to a full year [MWh/a].
- `slack__reserve__upDown__group__dt`, `slack__inertia_group__dt`, `slack__nonsync_group__dt` and `slack__capacity_margin__d`: the shortfalls of reserves, inertia, the non-synchronous limit and the capacity margin. The `__d` tables of reserves, inertia and the non-synchronous limit are, like those of the nodes, summed over the period and scaled to a full year; `slack__capacity_margin__d` is the shortfall in MW in each investment period, not scaled.
- For a reserve shortfall, `reserve__upDown__group__dt` *(when used)* has, per reserve, direction, group and time step, the requirement of each method the group has (timeseries, dynamic, large failure), the reserve provided and counted, and the shortfall; `reserve__upDown__group__d` has their period averages and maxima, and `reserve__group__provider__dt` what each unit and connection counts. A large-failure requirement does not count the failing unit's own reserve, so compare the shortfall with *requirement* − *counted*, not with *requirement* − *provided*.
- For an adequacy shortfall (the capacity margin of a group), the run log has the warning W-0530 (`capacity margin not met in solve '<solve>'; penalty paid`), once per solve, naming each `group, period` with a shortfall. The debug log gives the shortfall in MW, the time step that binds and the penalty. `capacity_margin__d` *(when used)* has, per solve, group and investment period, the requirement at the binding time step, what each class of units and connections counts there and the shortfall; `capacity_margin_entity__d` has what each unit, connection and node counts. An investment solve keeps its rows under its own name, also when a dispatch solve realizes the period.
- For a DC power-flow network that is not N-1 secure, the run log has the warning W-0411. `n_1_loading_d_e` *(when used)* has each line's largest loading after an outage and its overload, and `n_1_worst_outage_d_e` the outages and the time steps behind the largest loading and the largest overload. The warning also names a loss that reserve does not cover; that is a reserve shortfall, above ([N-1 security](results.md#n-1-security)).

Penalties are large on purpose, so a small slack can dominate the costs. See [Slack and penalty values](results.md#slack-and-penalty-values).

### 3. What does the system cost?

- `annualized_costs__d` [M CUR per year]: the costs of one year of each period by category (investment annuities, fixed costs, fuel, CO2, other operating costs, start-ups, penalties). Use it to compare periods.
- `costs_discounted__d` and `costs_discounted` [M CUR]: the same costs discounted with `social_discount_rate` and multiplied by the years each period represents, per period and in total. This is what the model minimises.
- `cost_unit_annualized__d`, `cost_connection_annualized__d`, `cost_node_annualized__d`, `cost_storage_annualized__d` and `cost_group_annualized__d`: the costs of each entity (the group table holds the group-level penalties).

See [Costs](results.md#costs) and [Discounting between milestone years](advanced_concepts.md#discounting-between-milestone-years).

### 4. What capacity is there?

- `unit_capacity__d` and `connection_capacity__d` [MW], `storage_capacity__d` [MWh, storage energy; empty when the model has no storage]: the *existing* capacity, the capacity *invested* (coming online in the period), *divested* and the *total* in service.
- `unit_invest_marginal__d`, `connection_invest_marginal__d` and `storage_invest_marginal__d` *(when used: with an investment)*: the value of one more kW of capacity (CUR/kW; CUR/kWh for a storage), in the units of `invest_cost`. Negative for a technology the model does not build: it does not pay off. A connection in whole units has a value other than 0 also where it is built ([Results](results.md#capacity-and-investment-results)). In the results database the same value is the parameter `invest_marginal` of the unit, connection or storage.

See [Capacity and investment results](results.md#capacity-and-investment-results).

### 5. How is it operated?

- `unit__outputNode__dt` and `unit__inputNode__dt` [MW]: the output and input of each unit in each time step; `connection__dt` the flows on connections.
- `node__dt` [MW] and `node__d` [MWh per year]: the energy balance of each node by category (from and to units, from and to connections, from and to storages (in a run with storages), self discharge, inflow, loss of load and excess load).
- `storage_state__dt` [MWh]: the content of each storage (empty when the model has no storage).
- `storage_state_rp__dt` *(when used)* [MWh]: with representative periods, the content of each `*_blended_weights` storage on the
  time steps of the base periods its blocks stand for (`storage_state__dt` holds each block's own level, from a
  start the solve chooses for the block, not the level of the base periods it stands for).
- `storage_usage__dt` [MWh]: the net use (outflows of its node minus inflows) in each realised time step of each storage with `storage_nested_method` *fix_usage*, the quantity an upper-level solve caps.
- The dispatch plots of a node group with `print_dispatch` *yes* stack all flows into and out of the group.

See [Energy flows](results.md#energy-flows) and [Energy balance in nodes](results.md#energy-balance-in-nodes).

### 6. Prices and emissions

- `node_prices__dt` [CUR/MWh]: the price of energy at each node and time step, the cost of one more MWh of demand there. A price at the level of the penalty means there was a slack. In a solve with integers, start-up costs are not in the price ([Prices of a solve with integers](results.md#prices-of-a-solve-with-integers)).
- `node_prices__d` *(when used: `balance_within_period` nodes)* [CUR/MWh]: the price of energy at each such node per solve and period, the cost of one more MWh of demand in the period.
- `group_CO2__d` [t per year]: the CO2 of each CO2 group; `co2.csv` [Mt]: the CO2 total over the years the periods represent. The CO2 price of a binding cap is in `group_CO2_price_annual__d` [CUR/t] for an annual cap, and in `group_CO2_price_cumulative__d` [CUR/t, discounted] for a cumulative cap over all periods.

See [Prices](results.md#prices) and [CO2 emissions](results.md#co2-emissions).

## Units

| Unit | Used for |
|---|---|
| MW | flows and capacities, in each time step (the plots write flows as MWh/h, the same number) |
| MWh | storage capacity and content; flows summed over a period (`__d`), usually scaled to a full year |
| M CUR | costs per period and in total (millions of the currency of your inputs) |
| CUR | costs per time step (`costs__dt`) |
| CUR/MWh | prices |
| t/a, Mt | CO2 per year, CO2 over the whole run |

**Annualized or discounted.** An *annualized* value is for one year of the period: the hours of the period are scaled to the 8760 hours of a year. A *discounted* value is a present value: it is multiplied by the years the period represents and by the period's discount factor.

**Where the units are written.** In the Excel workbook the first sheet, `Units`, gives the unit of every sheet; a sheet with several header rows has the unit of each column as its last header row (`unit of measure`), and a sheet with one header row has its units in a small block to the right of its data. In the CSV output, `units.csv` gives the unit of every column of every file. See [Units in the files](results.md#units-in-the-files).

**Your units.** FlexTool does not convert units: a flow is in MW only if your inputs are in MW and MWh. A water node in m³ gives flows in m³/h. Set the node's `unit_of_measure` (m3) and the files, plots and the AI assistant label its results so (m³/h, m³, CUR/m³); a sum over nodes of different units says *Mixed units of measure!* (see [Units of measure](reference/entities_and_time.md#units-of-measure)). A results database without the `node` parameter `unit_of_measure` comes from runs whose nodes were all MWh. The parameter units are in the [Parameter catalogue](parameter_catalogue.md).
