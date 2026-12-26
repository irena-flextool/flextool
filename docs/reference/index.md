# Model parameters

These pages list the entity classes of a FlexTool model and the parameters you can give them, one page per topic.

Many parameters have a default, which FlexTool uses for an entity without a value of its own. Do not change a default in the database: a run stops if one differs from FlexTool's. Give the value to the entities instead.

- [Entities and time structure](entities_and_time.md) — the main entities, the timeline, periods, timesets, solves and the units of measure.
- [Nodes](nodes.md) — balance nodes: inflow, penalties, unit of measure, energy margin.
- [Storages](storages.md) — storages on their nodes: size, state methods, investment, retirement and lifetime.
- [Units](units.md) — conversion units, their inputs and outputs, investment, retirement and profile limits.
- [Connections](connections.md) — transfers between nodes, their transfer methods and investment parameters.
- [Commodities](commodities.md) — fuels and other commodities bought or sold at a price.
- [Groups](groups.md) — capacity, investment and emission limits, stochastics, decomposition and outputs for a set of entities.
- [Flow groups](flow_groups.md) — cumulative and instant limits on summed flows.
- [Reserves](reserves.md) — reserve requirements and the units and connections that provide them.
- [User constraints](user_constraints.md) — linear constraints you write yourself over flows, states and capacities.
- [Parameter groups and conventions](parameter_groups.md) — the parameter group labels, the behaviour-change notices of upgraded databases and the input checks a run makes before it starts.
- [Parameter catalogue (web docs)](../parameter_catalogue.md) — every parameter in one table per entity class: unit, allowed shapes, default, allowed values and group, generated from the schema of this FlexTool version. `python -m flextool.docs_build --xlsx catalogue.xlsx` writes it as an Excel data dictionary (see [How to make a data dictionary for your model](../how_to/outputs.md#how-to-make-a-data-dictionary-for-your-model)).
