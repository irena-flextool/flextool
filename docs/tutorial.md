# IRENA FlexTool tutorial

This tutorial walks you through building a small Coal + Wind power system from scratch over a 48-hour timeline. You will create one node at a time, add generation, connect a small transmission network, and watch each change move the dispatch and the slack penalties. Allow roughly 30–45 minutes the first time through. The tutorial assumes the **FlexTool GUI** is already installed — if not, follow [Install with FlexTool GUI](install_gui.md) first.

!!! tip "Alternative execution interface: Spine Toolbox"
    If you prefer the Spine Toolbox workflow editor — typically for integrating FlexTool with other models, or for building custom input / output processing steps — the same Coal + Wind example can be built there. See [Spine Toolbox](spine_toolbox.md) and [Install with Spine Toolbox](install_toolbox.md).

!!! tip "Alternative data editor: Excel / LibreOffice"
    The model data shown in the screenshots below is edited in the **Spine database editor**, which the FlexTool GUI launches when you double-click an input source. If you would rather edit in a spreadsheet, export an Excel template, edit it, and re-import. See [Excel as input/output](excel_interface.md). The modelling concepts in this tutorial are identical regardless of the editor.

!!! note "Just want to see the finished version?"
    `templates/examples.sqlite` has scenarios built the same way: *coal* (*init*, *west*, *coal*), *wind* (*init*, *west*, *wind*), *network_coal_wind* (*init*, *west*, *coal*, *wind*, *network*) and *wind_battery_invest*. Their data are close to, but not the same as, the values used below. Add that file as an input source in a fresh project (FlexTool copies it into the project, so the original stays as it is) to run them without building anything by hand. Building the model step by step is the recommended way to learn the concepts.

## What you're building

A three-node electricity system with a coal plant, a wind plant, and three interconnections, dispatched over a two-day timeline:

![System graph](./img/tutorial/tutorial_fig.png)

The model grows one **alternative** at a time. Each alternative is a self-contained piece of data — the first node, the coal plant, the wind plant, the three-node network — and scenarios are assembled by stacking alternatives on top of each other. That way every step can be run on its own and compared to the previous one.

## Setting up the project

1. **Launch the FlexTool GUI.** Start it from the FlexTool installation directory, with its virtual environment active:

    ```
    flextool-gui
    ```

    (`python -m flextool.gui` does the same.) At the first start in a folder, FlexTool makes its templates and example databases there; a line at the bottom of the window says so while it works. With no project yet, the project dialog opens by itself.

2. **Create a new project.** In the project dialog (or **Projects…** at the top of the window), under **Create an empty project**, type `tutorial` as the **Name:** and click **Create**. The GUI creates `projects/tutorial/` in the folder you started FlexTool from, with an empty `input_sources/` folder and the folders for results, and opens it.

3. **Copy the seed input source into the project.** Click **Add…** next to the **Input sources** panel. In the dialog, under **Copy from FlexTool template** (the last section), type `tutorial` in the **New name:** field and click **Choose and copy templates...**. The file chooser opens in FlexTool's template folder: pick `time_settings_only.sqlite`. The GUI copies it into the project's `input_sources/` as `tutorial.sqlite` (with the New name field empty, the copy keeps the name `time_settings_only.sqlite`), and the line at the bottom of the dialog says "'tutorial.sqlite' is copied into the project's input sources." Click **Close**.

    ![Add input sources dialog](./img/tutorial/add_input_source.png)

    This seed database already contains the basic time settings that every FlexTool model needs: the alternatives *init* (a full year) and *init_2day-test* (48 hours, t0001–t0048), *init_5week-invest* (five weeks for investment runs), an empty *base*, and a scenario *Test-scenario* that you will fill in Step 1. It has no nodes yet, so a run of it as it is stops with "This scenario has no nodes; add a node with an inflow (see the tutorial, Step 1)." See [How to create basic temporal structures](how_to/basics.md#how-to-create-basic-temporal-structures-for-your-model) if you want to know how those were built.

4. **Open the input source in the Spine database editor.** Double-click the `tutorial.sqlite` row in **Input sources** (or select it and press **Edit**). The Spine database editor opens in its own window — that is where the rest of the modelling steps happen. It comes with the recommended install (`flextool[toolbox]`); the lighter install without Spine Toolbox does not have it.

!!! warning "Always commit before running"
    The Spine database editor stages changes locally until you **commit** them with **Ctrl-Enter** (or *Session → Commit…* from the menu). Until you commit, the FlexTool GUI sees the previous, uncommitted state. Every step below ends with a commit reminder for this reason.

## Step 1 — A node with no units

The first alternative holds nothing but a single demand node. Running it on its own forces the model to fall back on slack variables, which is a useful sanity check: it shows what happens when there is no way to meet demand.

### Add the alternative

In the **Alternative** dock of the Spine database editor, click *Type new alternative name here...* below the existing alternatives and type *west*. Every entity and parameter added in this step will live under this alternative, so it can be combined into scenarios cleanly later on. The top row of the dock is the database, named after its file (*tutorial*).

Keep *west* selected: the Add entities dialog below then puts new entities in *west*, and the parameter table shows only the values of *west*.

![Add alternative](./img/toolbox/add_alternative.png)

### Add the entity

Right-click the `node` class in the **Entity tree** and choose **Add entities...** (or click the green **+** next to the class name). Type *west* as the **entity name**. The **alternative** column already says *west*, the alternative selected in the Alternative dock; if it says something else (for example *base*, when no alternative is selected), change it to *west*. Click **OK**.

![Add entities in the entity tree menu](./img/toolbox/add_object_dialog.png)
![Add entities dialog](./img/toolbox/add_object_dialog2.png)

The alternative column makes the node active in *west*: the **Entity alternative** table now has the row *node*, *west*, *west*, *true*. An entity takes part in a scenario only when it is active in one of the scenario's alternatives; parameter values have their own alternative column and are independent. Entities of classes that are active by default (`commodity`, `profile` and the relationship classes such as `unit__outputNode`) need no Entity alternative row: for them the dialog leaves the alternative column empty, and you can leave it so.

![Entity alternative](./img/concept/entity_alternative.png)

### Add parameters

Set the following parameters on the *west* node, all under the *west* alternative:

- `inflow` — a map of negative values, one per timestep, representing demand. A Map value is a table: the first column has the timestep names (*t0001*, *t0002*, …, the names of the timeline in *init*) and the second the values. Typing 48 rows by hand is tedious, so copy the map of the *west* node from `examples.sqlite` as shown in the box below. It covers t0001–t0072, which includes the 48 hours that *init_2day-test* solves.
- `penalty_up` — e.g. `9000`. Cost of unmet upward demand. If nothing else can meet demand, the model "creates" energy at this price using an upward slack variable.
- `penalty_down` — e.g. `8000`. Cost of unabsorbed downward energy.
- `node_type` — *balance*. Forces the node to maintain an energy balance at every timestep. This is the default, so it can be left blank.

!!! tip "Copying a time series map from examples.sqlite"
    1. Open `examples.sqlite` next to `tutorial.sqlite`: add it with **Add…** → **Copy from FlexTool template** (New name empty) and double-click it in **Input sources**. It opens in a database editor window of its own. (In the database editor, *File → Open in new tab…* does the same in a new tab.)
    2. In the `examples.sqlite` editor, select the alternative *west* in the **Alternative** dock. The **Parameter value** table then shows only the values of *west*. Double-click **Map** in the *west*, `inflow` row. The **Edit value** window shows the map as a table: click a cell of the table, press **Ctrl-A** and **Ctrl-C**, and close the window with **Cancel**.
    3. In the `tutorial.sqlite` editor, with *west* selected in the Alternative dock, fill the empty last row of the **Parameter value** table: class *node*, entity *west*, parameter *inflow* (the alternative is already *west*). Right-click its **value** cell and choose **Edit…** (on a new row a double-click starts typing in the cell instead), choose **Map** as the **Parameter type**, click the first cell of the table and press **Ctrl-V**: the table grows to the 72 rows. Click **OK**.

    The `profile` of Step 3 is copied the same way (alternative *wind*, *wind_profile*, `profile`).

Penalties and slack variables keep the LP feasible at every timestep even when supply and demand do not match. They default to `10000` if not set; you change them only when you have real values, or when you want one node to be preferred over another for last-resort balancing (Step 4 uses this).

![First node parameters](./img/tutorial/west_node.png)

Commit with **Ctrl-Enter** and write an informative commit message. Until you commit, the staged changes are invisible to the FlexTool GUI.

### Execute and inspect

Back in the FlexTool GUI:

1. You need a scenario to execute. The seed already has *Test-scenario* with the alternatives *init*, *init_2day-test* and *base*. In the Spine database editor's **Scenario tree** dock, expand *Test-scenario*, click *Type scenario alternative name here...* below *base* and type *west* (or drag *west* from the Alternative dock onto *Test-scenario*). *base* is empty, so it can stay. Commit.

    ![Add scenario](./img/toolbox/add_scenario.png)

2. Press **Refresh** in the **Input sources** panel. The FlexTool GUI reads the scenarios of an input source when the project opens, when the source is added and when you press Refresh, so a scenario committed later appears only after a Refresh.
3. In **Available scenarios**, check *Test-scenario* and click **Add 1 checked scenario to the execution list [F9]** (or press **F9**); the button counts the checked scenarios. While `tutorial.sqlite` is open in the database editor (its row in **Input sources** shows ▶), FlexTool asks *Run with uncommitted changes?*: if you have committed, click **Run anyway**. FlexTool knows of the editors it started and of those it finds open when the project opens; it does not ask about an editor you start yourself after that. The run starts by itself; beside the button its progress shows ("1 running", then "1 done"), and a click on it, or **Execution jobs…** in the side menu, opens the window with the run's log. When it finishes, *Test-scenario* appears in **Executed scenarios** and its results are in `output_parquet/Test-scenario_1/` (the scenario name and the input source number).
4. Click **Results viewer…** in the side menu. In the **Single** view, open **Infeasibilities** in the Plots list and choose *Loss of load (upward slack)*: with no generators present, the upward slack takes the full demand at penalty cost. The **Dispatch** view has nothing to show in this model: it draws node groups that have `print_dispatch`, and the tutorial's model has none, so it says so; the flows of each node are in the Single view.

    The viewer shows the scenarios that are checked in **Executed scenarios** when you press the button; a run that finishes is checked there automatically. While the viewer is open, the side-menu button reads **Update view scenarios**: press it after each new run to bring the new scenario into the viewer.

### Check the warnings

Before you read the results of a run, look at its scenario name in **Executed scenarios**. An orange name means that FlexTool changed or ignored part of your input to run the model; hover the name to see what. Change the input until the name is no longer orange: otherwise the results are not those of the model you meant. Also skim the run's log (click the progress beside the run button, or **Execution jobs…**): it has further warnings that do not make the name orange but can still matter. Neither check catches every mistake in the input, so read the results with care too.

!!! info "Alternative order matters"
    Lower alternatives override higher ones if they touch the same parameter. *Test-scenario* uses *init_2day-test* below *init*, so the 2-day solve wins over *init*'s full-year solve — only 48 hours are solved.

## Step 2 — Add a coal unit

Add a coal power plant feeding the *west* node from a fuel commodity.

### Alternative and entities

Add a new alternative *coal* and keep it selected. Then add the following entities; the Add entities dialog puts the unit and the node in *coal*, and the `commodity` and the relationships are active by default:

- `unit` *coal_plant*
- `node` *coal_market*
- `commodity` *coal*
- `unit__inputNode` *coal_plant, coal_market* — the coal plant draws from the coal market.
- `unit__outputNode` *coal_plant, west* — and outputs electricity to *west*.
- `commodity__node` *coal, coal_market* — links the *coal* commodity to its market node.

### Parameters

On *coal_plant* (all under *coal*):

- `efficiency` = `0.4` — 40 % thermal efficiency.
- `existing` = `500` — 500 MW of existing capacity.

On *coal_market*:

- `node_type` = *commodity* — the node buys the fuel at the commodity's price. Left at the default *balance*, the node would need its own supply and the coal would come from its slack.

On the *coal* commodity:

- `price` = `20` — €/MWh of fuel.

![Add unit](./img/toolbox/add_unit.png)

Commit with **Ctrl-Enter**.

### Execute and inspect

In the Spine database editor's **Scenario tree**, click *Type new scenario name here...*, type *coal* and give it the alternatives *init*, *init_2day-test*, *west*, *coal* (in that order). Commit. In the FlexTool GUI:

1. Press **Refresh** in **Input sources**, check *coal* in **Available scenarios** and click **Add 1 checked scenario to the execution list [F9]**. Check that the scenario's name in **Executed scenarios** is not orange (see [Check the warnings](#check-the-warnings)).
2. When the run has finished, press **Update view scenarios** in the side menu (**Results viewer…** if you closed the viewer), choose **Comparison** and select *Test-scenario* and *coal* to compare them side by side. The coal scenario should show the coal plant doing most of the work and the upward slack falling sharply.

## Step 3 — Add a wind plant

Wind generation is modelled as a unit whose maximum output follows a time-varying profile instead of consuming a fuel.

### Alternative and entities

Add alternative *wind* and keep it selected, then:

- `unit` *wind_plant*
- `profile` *wind_profile* — time-varying capacity factor (no commodity).
- `unit__node__profile` *wind_plant, west, wind_profile* — binds the profile to this unit and node.
- `unit__outputNode` *wind_plant, west*

The Add entities dialog puts *wind_plant* in *wind*. `profile` is active by default and is only used when bound through `unit__node__profile`.

### Parameters

On *wind_plant* (under *wind*):

- `conversion_method` = *none* — the unit has no inputs: its output is limited by its capacity and the profile.
- `efficiency` = `1`.
- `existing` = `1000` — 1000 MW of installed capacity.

On *wind_profile*:

- `profile` — a map of hourly capacity factors (0–1). Copy the map of *wind_profile* (alternative *wind*) from `examples.sqlite` the same way you copied the `inflow` map (the tip in Step 1).

On the *wind_plant, west, wind_profile* relationship:

- `profile_method` = *upper_limit*. The wind plant generates at or below the available capacity factor every hour.

![Add wind plant](./img/toolbox/add_unit2.png)

Commit with **Ctrl-Enter**.

### Execute and inspect

Create a scenario *wind* with alternatives *init*, *init_2day-test*, *west*, *coal*, *wind*. Commit, then in the FlexTool GUI press **Refresh**, check *wind* and add it to the execution list. Check that the scenario's name in **Executed scenarios** is not orange (see [Check the warnings](#check-the-warnings)). With both coal and wind feeding *west*, the upward slack should be zero across all 48 hours — demand is fully met. Press **Update view scenarios** and, in the Results viewer, compare *coal* against *wind* to see the wind output displacing coal during high-wind hours.

## Step 4 — Connect a three-node network

The final alternative widens the model from one demand node to three, joined by three transmission connections of different capacities.

### Alternative and entities

Add alternative *network* and keep it selected. Then add:

- `node` *east*
- `node` *north*
- `connection` *east_north*
- `connection` *west_east*
- `connection` *west_north*
- `connection__node__node` *east_north, east, north*
- `connection__node__node` *west_east, west, east*
- `connection__node__node` *west_north, west, north*

The Add entities dialog puts the five new entities (two nodes + three connections) in *network*.

### Parameters

On *east* and *north* (under *network*):

- `node_type` = *balance* (default, can be left blank).
- `inflow` — a constant negative number (demand).
- `penalty_up`, `penalty_down` — give *north* a lower `penalty_up` than *east* and *west*. The optimiser will then prefer to shed unmet demand at *north* whenever the transmission network is not strong enough to deliver everything, which makes the comparison plots more interesting.

On each of the three connections (under *network*):

- `existing` — interconnection capacity (MW). Pick values that occasionally constrain flow.
- `efficiency` = `0.9` — 90 % transfer efficiency.

![Add network](./img/toolbox/add_network.png)

Commit with **Ctrl-Enter**.

### Execute and inspect

Create a scenario *network* with alternatives *init*, *init_2day-test*, *west*, *coal*, *wind*, *network*. Commit, refresh and add it to the execution list. Check that the scenario's name in **Executed scenarios** is not orange (see [Check the warnings](#check-the-warnings)). Press **Update view scenarios**, and in the Results viewer:

- Choose **Comparison** and select all four executed scenarios — *Test-scenario*, *coal*, *wind*, *network*.
- Watch the flows shift (*Flows: unit to node*, *Flows connection* and the slack plots): with a wider network and the *north* node providing the cheapest slack, you should see the model trade off transmission limits against slack penalty at *north*.
- Use **PgUp / PgDn** to page through the files of a plot (for example one file per node).

!!! tip "Enable Auto-gen for repeated runs"
    The **Auto-gen** checkboxes in the **File outputs** panel of the main window (Scenario pngs, Scenario Excels, Comparison pngs, Comparison Excel, …) make the same outputs automatically after each run. Tick them once and every later run produces a fresh set of PNGs and workbooks without further input.

## Step 5 — Let the model invest

So far the model has only dispatched the capacity you gave it. Now let it decide how much wind capacity to build.

### Alternative and parameters

Add alternative *wind_invest*. On *wind_plant* (under *wind_invest*):

- `invest_method` = *invest_no_limit* — the model may build any amount of new capacity.
- `invest_cost` = `1000` — the overnight cost of new capacity [CUR/kW].
- `lifetime_technical` = `25` — years the new capacity operates. Without a `payback_time`, the investment is also
  paid back over these years.
- `discount_rate` = `0.04` — the cost of capital, 4 %.

The model turns the investment cost into a yearly payment (an annuity) over the payback time, here the technical
lifetime:
1000 × 0.04 / (1 − 1.04^−25) / 1.04 ≈ 61.5 CUR/kW per year, paid at the start of each year (the `/ 1.04` makes the
payments worth the 1000 CUR/kW at 4 % when the capacity starts to operate).

On the solve *2day-dispatch* (under *wind_invest*):

- `invest_periods` = an array with *p2020* — the periods in which the model may invest.

Commit with **Ctrl-Enter**.

### Execute and inspect

Create a scenario *wind_invest* with alternatives *init*, *init_2day-test*, *west*, *coal*, *wind*, *network*, *wind_invest*. Commit, refresh and add it to the execution list. Check that the scenario's name in **Executed scenarios** is not orange (see [Check the warnings](#check-the-warnings)). In the results:

- **Capacity.** The unit capacity table (`unit_capacity__d`) shows the *existing* capacity of *wind_plant*, the capacity *invested* and the *total*. The model builds wind until one more MW would save less in fuel and penalties than its annuity.
- **Costs.** The annualized costs (`annualized_costs__d`) now have an *investment* category: in this one-year period, the annuity of the new capacity for its one year in the model, in M CUR.
- **Flows.** Compare *network* and *wind_invest* in the comparison view (*Flows: unit to node*): more wind output and less coal.

!!! note "One period, two days"
    The model weighs one year of the annuity against the costs of the two days scaled to a full year. Two days are far too short a sample for a real investment decision: the [investment how-tos](how_to/investment.md) use longer samples and several periods, and [How to make investments (storage/unit)](how_to/investment.md#how-to-make-investments-storageunit) adds a battery (the scenario *wind_battery_invest* in `templates/examples.sqlite`).

See [Reading results](reading_results.md) for the order in which to check the results of a run.

## Inspecting and comparing results

The **Results viewer** reads the parquet results directly: changing scenarios or plots does not re-run anything. It shows the scenarios that were checked in **Executed scenarios** when its side-menu button was last pressed; press **Update view scenarios** to bring in new runs or a changed selection. The **Single**, **Comparison**, **Dispatch** and **Network** buttons choose the view.

- **Single** — one scenario at a time. Use **↑ / ↓** to move in the plot list; **PgUp / PgDn** page through the files of the current plot. **S** and **P** move the focus to the Scenarios and Plots lists.
- **Comparison** — several scenarios side by side: Ctrl-A selects all rows, Alt-↑ / Alt-↓ reorder them. Useful for stacking *Test-scenario*, *coal*, *wind*, *network* and reading the story top to bottom.

For files, use the **File outputs** panel of the main window: check the scenarios in **Executed scenarios** and click the **Gen.** button of a row. It makes the files of the checked scenarios.

- **Scenario pngs** writes PNGs into `output_plots/<scenario>_<source number>/`.
- **Scenario Excels** writes the results to `output_excel/output_<scenario>_<source number>.xlsx`.
- **Comparison pngs** writes comparison plots into `output_plot_comparisons/`, and **Comparison Excel** writes a cross-scenario workbook `compare_<N>_scens.xlsx` in the project folder.
- The same outputs are made automatically after each run if their **Auto-gen** checkboxes are ticked.

If you want PNGs trimmed to a specific window of the timeline, click **Png settings…** in the side menu and set **Start timestep** and **Duration**. The Results viewer ignores these settings — they only constrain pre-rendered PNGs.

## Cleaning up between runs

After many iterations the database accumulates committed alternatives and scenarios you no longer need. Two cleanup paths:

- *Inside the Spine database editor*: right-click an alternative in the **Alternative** dock, or a scenario in the **Scenario tree**, and choose **Remove**. Removing an alternative also removes the parameter values and entity alternatives it holds and takes it out of the scenarios (the entities themselves stay); removing a scenario leaves its alternatives. Commit afterwards. Do not use **Purge** for this: it deletes *every* item of each type you tick, and *Select scenario items* ticks all alternatives, scenarios and entity alternatives, which leaves every node, unit and connection inactive. Purge is only for emptying a database completely. *Edit → Vacuum* shrinks the file after large removals.
- *From the FlexTool GUI*: select an executed scenario and click **Delete selected results irrevocably** to drop its parquet plus any derived plots / Excel / CSV from disk. Input data is untouched.

## More functionality

You now have the building blocks: alternatives, scenarios, units, profiles, connections, commodities, and the FlexTool GUI's execute / inspect loop.

- [How-to recipes](how_to/index.md) — small focused examples (storage, investments, reserves, CHP, hydro, …).
- [Model parameters](reference/index.md) — every entity class and parameter, organised by topic.
- [Reading results](reading_results.md) — where to look first in the results of a run.
- [Model outputs](results.md) — what every parquet column means.
- [Advanced concepts](advanced_concepts.md) — stochastics, representative periods, multi-year solves.
- [FlexTool GUI](flextool_gui_interface.md) — full reference for the GUI used here.
- [Spine database](spine_database.md) — the data model behind the database editor.
