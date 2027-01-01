# How-to recipes

How-to section contains examples on how to include common energy system components in your model. The examples assume that you have sufficient understanding of FlexTool basics (e.g. by doing the tutorial).
Each example will either include an example database file that is located in the `how to example databases` folder (in the FlexTool folder) or the example is included in the examples.sqlite as a scenario. FlexTool makes both at its first start in a folder.

- **In the FlexTool GUI**, add the database to a project with **Add…**: `examples.sqlite` and `time_settings_only.sqlite` are under **Copy from FlexTool template**; for a database of `how to example databases`, use **Copy existing FlexTool input file to the project** and open that folder in the file chooser. Double-click the new input source to open it in the database editor, and run its scenarios from **Available scenarios**. See [FlexTool GUI](../flextool_gui_interface.md#copy-an-input-file-into-the-project).
- **In Spine Toolbox**, select the *Input data* data store in the workflow and change the database by clicking the folder icon next to the current database file path in the *Data Store Properties* dock. Navigate to the `how to example databases` folder and choose the appropriate database.

## [Basics: time, VRE, network and demand](basics.md)

- [How to create basic temporal structures for your model](basics.md#how-to-create-basic-temporal-structures-for-your-model)
- [How to create a PV, wind or run-of-river hydro power plant](basics.md#how-to-create-a-pv-wind-or-run-of-river-hydro-power-plant)
- [How to connect nodes in the same energy network](basics.md#how-to-connect-nodes-in-the-same-energy-network)
- [How to set the demand in a node](basics.md#how-to-set-the-demand-in-a-node)
- [How to create a delay between two nodes](basics.md#how-to-create-a-delay-between-two-nodes)
- [How to use timeset weights (non-RP weighted timesteps)](basics.md#how-to-use-timeset-weights-non-rp-weighted-timesteps)
- [How to run a sensitivity (one alternative on top of a scenario)](basics.md#how-to-run-a-sensitivity-one-alternative-on-top-of-a-scenario)

## [Storage and hydro](storage_hydro.md)

- [How to add a storage unit (battery)](storage_hydro.md#how-to-add-a-storage-unit-battery)
- [How to add a built-in battery (round_trip) and size it](storage_hydro.md#how-to-add-a-built-in-battery-round_trip-and-size-it)
- [How to add a built-in hydrogen storage in its own unit (kg)](storage_hydro.md#how-to-add-a-built-in-hydrogen-storage-in-its-own-unit-kg)
- [How to create a hydro reservoir](storage_hydro.md#how-to-create-a-hydro-reservoir)
- [How to create a hydro pump storage](storage_hydro.md#how-to-create-a-hydro-pump-storage)

## [Demand response](demand_response.md)

- [How to model price-sensitive demand reduction](demand_response.md#how-to-model-price-sensitive-demand-reduction)
- [How to model a price-elastic demand (stepwise price blocks)](demand_response.md#how-to-model-a-price-elastic-demand-stepwise-price-blocks)
- [How to make demand response available only part of the time](demand_response.md#how-to-make-demand-response-available-only-part-of-the-time)
- [How to model load shifting as a storage](demand_response.md#how-to-model-load-shifting-as-a-storage)
- [How to model EV smart charging](demand_response.md#how-to-model-ev-smart-charging)

## [Thermal, CHP and reserves](thermal_chp.md)

- [How to create combined heat and power (CHP)](thermal_chp.md#how-to-create-combined-heat-and-power-chp)
- [How to model cogeneration with desalination](thermal_chp.md#how-to-model-cogeneration-with-desalination)
- [How to add a reserve](thermal_chp.md#how-to-add-a-reserve)
- [How to add a minimum load, start-up and ramp](thermal_chp.md#how-to-add-a-minimum-load-start-up-and-ramp)
- [How to give a unit a start-up fuel or start-up heat](thermal_chp.md#how-to-give-a-unit-a-start-up-fuel-or-start-up-heat)
- [How to add minimum uptime and downtime](thermal_chp.md#how-to-add-minimum-uptime-and-downtime)
- [How to make a unit run all the time (must-run)](thermal_chp.md#how-to-make-a-unit-run-all-the-time-must-run)

## [Investment and multi-year models](investment.md)

- [How to make investments (storage/unit)](investment.md#how-to-make-investments-storageunit)
- [How to create a multi-year model](investment.md#how-to-create-a-multi-year-model)
- [How to model CSP with thermal storage](investment.md#how-to-model-csp-with-thermal-storage)

## [Solve sequences, rolling and nested solves](solve_sequences.md)

- [How to run solves in a sequence (investment + dispatch)](solve_sequences.md#how-to-run-solves-in-a-sequence-investment-dispatch)
- [How to make an LP investment and a detailed dispatch check](solve_sequences.md#how-to-make-an-lp-investment-and-a-detailed-dispatch-check)
    - [Several milestones: representative-period investment, then a full-year dispatch of each](solve_sequences.md#several-milestones-representative-period-investment-then-a-full-year-dispatch-of-each)
- [How to use a rolling window for a dispatch model](solve_sequences.md#how-to-use-a-rolling-window-for-a-dispatch-model)
- [How to simulate day-ahead, intraday and real-time markets](solve_sequences.md#how-to-simulate-day-ahead-intraday-and-real-time-markets)
- [How to use Nested Rolling window solves (investments and long-term storage)](solve_sequences.md#how-to-use-nested-rolling-window-solves-investments-and-long-term-storage)
    - [How to force-include adequacy-critical weeks in representative-period selection](solve_sequences.md#how-to-force-include-adequacy-critical-weeks-in-representative-period-selection)
    - [How to cluster representative periods on net load](solve_sequences.md#how-to-cluster-representative-periods-on-net-load)
    - [How to add an energy margin for investment adequacy](solve_sequences.md#how-to-add-an-energy-margin-for-investment-adequacy)
- [How to use representative-period clustering with scalar profiles](solve_sequences.md#how-to-use-representative-period-clustering-with-scalar-profiles)

## [Stochastics](stochastics.md)

- [How to use stochastics (representing uncertainty)](stochastics.md#how-to-use-stochastics-representing-uncertainty)

## [Stochastic examples](stochastic_examples.md)

- [How to compare the realization methods of a stochastic rolling dispatch](stochastic_examples.md#how-to-compare-the-realization-methods-of-a-stochastic-rolling-dispatch)
- [How to compare stochastic investment choices](stochastic_examples.md#how-to-compare-stochastic-investment-choices)

## [Emissions and system limits](emissions.md)

- [How to add CO2 emissions, costs and limits](emissions.md#how-to-add-co2-emissions-costs-and-limits)
- [How to compare emission trajectories](emissions.md#how-to-compare-emission-trajectories)
- [How to create a non-synchronous limit](emissions.md#how-to-create-a-non-synchronous-limit)
- [How to set a minimum inertia](emissions.md#how-to-set-a-minimum-inertia)

## [N-1 security and new lines](n_1_security.md)

- [How to check a network for N-1 security](n_1_security.md#how-to-check-a-network-for-n-1-security)
- [How to include the loss of plants](n_1_security.md#how-to-include-the-loss-of-plants)
- [How to handle a line whose loss splits the network](n_1_security.md#how-to-handle-a-line-whose-loss-splits-the-network)
- [How to plan new lines](n_1_security.md#how-to-plan-new-lines)
- [How to make N-1 security fast](n_1_security.md#how-to-make-n-1-security-fast)
- [How to state a rule for the supply of a town](n_1_security.md#how-to-state-a-rule-for-the-supply-of-a-town)
- [How to cover the loss of an interconnection without a network model](n_1_security.md#how-to-cover-the-loss-of-an-interconnection-without-a-network-model)

## [Outputs, diagnostics and Excel templates](outputs.md)

- [How to see the VRE curtailment and VRE share results for a node](outputs.md#how-to-see-the-vre-curtailment-and-vre-share-results-for-a-node)
- [How to create aggregate outputs](outputs.md#how-to-create-aggregate-outputs)
- [How to enable/disable outputs](outputs.md#how-to-enabledisable-outputs)
- [How to read the LP scaling diagnostic report](outputs.md#how-to-read-the-lp-scaling-diagnostic-report)
- [How to export a partial Excel template (parameter-group picker)](outputs.md#how-to-export-a-partial-excel-template-parameter-group-picker)
- [How to replace a dataset and keep the old one as an alternative](outputs.md#how-to-replace-a-dataset-and-keep-the-old-one-as-an-alternative)
- [How to make a data dictionary for your model](outputs.md#how-to-make-a-data-dictionary-for-your-model)

## [Performance and solvers](performance.md)

- [How to use CPLEX as the solver](performance.md#how-to-use-cplex-as-the-solver)
- [How to make the Flextool run faster](performance.md#how-to-make-the-flextool-run-faster)
- [How to use Benders decomposition (spatial)](performance.md#how-to-use-benders-decomposition-spatial)

## [nodal-db files as input (experimental)](nodal_db.md)

- [How to run a scenario of a nodal-db file](nodal_db.md#how-to-run-a-scenario-of-a-nodal-db-file)

## Elsewhere: running, reading results and limitations

- [Run several scenarios in a batch (terminal)](../terminal_workflow.md#7-run-several-scenarios-in-a-batch)
- [Reading results](../reading_results.md)
- [Model limitations](../limitations.md)
