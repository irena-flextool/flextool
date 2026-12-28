"""Value-axis labels of ``flextool/schemas/default_plots.yaml`` say what the numbers are.

* A plot that sums the periods with ``y`` (years represented × the annual value) shows a horizon total: its value
  label says "(horizon total".
* A per-period plot of an annualized table (``OUTPUT_TRANSFORM`` semantics ``annualized``) says "(annualized)" or
  "/a".
* No table is a plain sample sum any more (``ENERGY_PERIOD``): a ``y`` total of such a table would multiply a sample
  sum by years. The root rule: a ``y`` total is only drawn of an annualized table (or an annualized count).
* A per-subplot label list has one label per subplot (the length of the per-subplot ``axis_tick_format`` /
  ``axis_bounds`` lists), and every label has balanced parentheses: an unquoted comma inside a YAML ``[...]`` item
  splits the label in two, which these catch.

Each config is checked in single mode and in comparison mode (``comparison_overrides`` merged over the config).
Some configs put the value label on the axis the comparison view swaps to, so a check passes when either axis
label says it.
"""
from __future__ import annotations

import yaml

from flextool._resources import package_data_path
from flextool.process_outputs._output_meta import ENERGY_PERIOD, OUTPUT_TRANSFORM, Semantics


def _configs():
    with open(package_data_path("schemas/default_plots.yaml"), encoding="utf-8") as f:
        plots = yaml.safe_load(f)["plots"]
    for heading, tables in plots.items():
        for table, variants in tables.items():
            if not isinstance(variants, dict) or table in ("group", "order"):
                continue
            for variant, cfg in variants.items():
                if not isinstance(cfg, dict) or "map_dimensions_for_plots" not in cfg:
                    continue
                yield f"{heading}/{table}/{variant}", table, cfg
                overrides = cfg.get("comparison_overrides")
                if overrides:
                    yield f"{heading}/{table}/{variant} (comparison)", table, {**cfg, **overrides}


def _period_rule(cfg) -> str | None:
    """The rule of the period level (``d``), in the row or the column part."""
    index_types, rules = cfg["map_dimensions_for_plots"]
    types, rules = index_types.replace("_", ""), rules.replace("_", "")
    return rules[types.index("d")] if "d" in types else None


def _axis_labels(cfg) -> list[str]:
    """The x and y labels of a config (a per-subplot list counts element by element)."""
    out: list[str] = []
    for key in ("xlabel", "ylabel"):
        label = cfg.get(key)
        if label is not None:
            out.extend(str(x) for x in label) if isinstance(label, list) else out.append(str(label))
    return out


def test_horizon_totals_are_labelled() -> None:
    bad = [f"{where}: {labels}" for where, _t, cfg in _configs() if _period_rule(cfg) == "y"
           for labels in [_axis_labels(cfg)] if not any("(horizon total" in x for x in labels)]
    assert not bad, "\n".join(bad)


def test_annualized_tables_are_labelled_per_year() -> None:
    bad = []
    for where, table, cfg in _configs():
        transform = OUTPUT_TRANSFORM.get(table)
        if getattr(transform, "semantics", None) != Semantics.ANNUALIZED or _period_rule(cfg) in ("y", "z", "m"):
            continue
        labels = _axis_labels(cfg)
        if labels and not any("(annualized)" in x or "/a" in x for x in labels):
            bad.append(f"{where}: {labels}")
    assert not bad, "\n".join(bad)


def test_no_table_is_a_plain_sample_sum() -> None:
    users = [key for key, t in OUTPUT_TRANSFORM.items()
             if t is ENERGY_PERIOD or (isinstance(t, dict) and any(v is ENERGY_PERIOD for v in t.values()))]
    assert users == []


def _semantics(table: str) -> set:
    transform = OUTPUT_TRANSFORM.get(table)
    transforms = transform.values() if isinstance(transform, dict) else [transform]
    return {getattr(t, "semantics", None) for t in transforms if t is not None}


def test_horizon_totals_are_of_annualized_tables() -> None:
    allowed = {Semantics.ANNUALIZED, Semantics.COUNT}
    bad = [f"{where}: {sorted(map(str, sem))}" for where, table, cfg in _configs() if _period_rule(cfg) == "y"
           for sem in [_semantics(table)] if not sem or not sem <= allowed]
    assert not bad, "\n".join(bad)


def _per_subplot_lengths(cfg) -> set[int]:
    return {len(cfg[k]) for k in ("axis_tick_format", "axis_bounds") if isinstance(cfg.get(k), list)}


def test_label_lists_have_one_label_per_subplot() -> None:
    bad = []
    for where, _t, cfg in _configs():
        counts = _per_subplot_lengths(cfg)
        for key in ("xlabel", "ylabel"):
            label = cfg.get(key)
            if isinstance(label, list) and (len(counts) != 1 or len(label) not in counts):
                bad.append(f"{where}: {key} has {len(label)} labels, per-subplot lists have {sorted(counts)}")
    assert not bad, "\n".join(bad)


def test_labels_have_balanced_parentheses() -> None:
    bad = [f"{where}: {x!r}" for where, _t, cfg in _configs() for x in _axis_labels(cfg)
           if x.count("(") != x.count(")")]
    assert not bad, "\n".join(bad)


def test_the_value_axis_of_bars_has_a_label() -> None:
    """The unit stands on the value axis: x of horizontal bars, y of vertical ones.  (The discount factors have none.)"""
    bad = [where for where, table, cfg in _configs()
           if not set("ti") & set(cfg["map_dimensions_for_plots"][1]) and table != "discountFactors_d_p"
           and not cfg.get("ylabel" if cfg.get("bar_orientation") == "vertical" else "xlabel")]
    assert not bad, "\n".join(bad)


def test_the_configs_name_every_level_of_their_table() -> None:
    """``map_dimensions_for_plots`` has one letter and one rule per row and column level of the table catalogue (a
    comparison's has the scenario before the column levels; a table without column levels has one column)."""
    from flextool.process_outputs._output_meta import OUTPUT_DIMS

    bad = []
    for where, table, cfg in _configs():
        dims = OUTPUT_DIMS.get(table)
        if dims is None:
            continue
        letters, rules = cfg["map_dimensions_for_plots"]
        rows, columns = letters.split("_")
        scenario = letters != dict((w, c) for w, _t, c in _configs())[where.removesuffix(" (comparison)")][
            "map_dimensions_for_plots"][0]
        if (len(rows), len(columns) - scenario) != (len(dims.rows), max(len(dims.columns), 1)) or len(
                rules.replace("_", "")) != len(rows) + len(columns):
            bad.append(f"{where}: {letters} {rules}, the table has {dims}")
    assert not bad, "\n".join(bad)


#: Levels with 'x' whose values a bar chart adds up on purpose: (table, level) -> why.
_SUMMED_WITH_X = {
    ("CO2_d", "scope"): "one label, the whole model",
    ("process_co2_d_eee", "type"): "a process is a unit or a connection",
    ("process_co2_d_eee", "commodity"): "the emissions of a process from all its fuels",
    ("process_co2_d_eee", "node"): "the emissions of a process at all its nodes",
}


def _undrawn(rules: str) -> set[str]:
    """The rule letters among *rules* that the chart draws nothing for, so that it could only add the labels up.  ('m', 'y' and 'z'
    sum on purpose.)  A time chart draws files, subplots and either stack parts or lines; bars draw files, subplots, outer
    labels and either bars side by side or stack parts."""
    if set("ti") & set(rules):
        return set("eg") | ({"l"} if "s" in rules else set())
    return {"l"} | ({"s"} if "g" in rules else set())


def test_every_level_is_drawn_or_summed_on_purpose() -> None:
    """Bars and time charts, single plots and comparisons: the scenarios above all."""
    from flextool.process_outputs._output_meta import OUTPUT_DIMS
    from flextool.scenario_comparison.plan_union import derive_comparison_config

    bad = []
    for where, table, cfg in _configs():
        if "(comparison)" in where:
            continue
        views = {"": cfg}
        if cfg.get("scenario_rule") or "map_dimensions_for_plots" in (cfg.get("comparison_overrides") or {}):
            views[" (comparison)"] = derive_comparison_config(cfg)
        for view, shown in views.items():
            letters, rules = shown["map_dimensions_for_plots"]
            columns = [*OUTPUT_DIMS[table].columns] or [None]
            if len(letters.split("_")[1]) > len(columns):
                columns.insert(0, "scenario")
            levels, rules = [*OUTPUT_DIMS[table].rows, *columns], rules.replace("_", "")
            time_chart = bool(set("ti") & set(rules))
            for level, rule in zip(levels, rules, strict=True):
                on_purpose = time_chart or level in OUTPUT_DIMS[table].rows or (table, level) in _SUMMED_WITH_X
                if rule in _undrawn(rules) or rule == "x" and not on_purpose:
                    bad.append(f"{where}{view}: {rules}, nothing is drawn by {level} ('{rule}')")
    assert not bad, "\n".join(bad)


#: How the labels write the units of the table catalogue.
_WRITTEN = {"MWh/h": "MW", "MWs": "MW·s", "Currency": "CUR", "Currency/MWh": "CUR/MWh", "Currency/t": "CUR/t"}
#: Tables of counts, whose labels are words.
_COUNTS = {"units", "units/a"}


def _unit_of(label: str) -> str:
    """The unit a label for MWh nodes states, as the catalogue writes it: ``MWh (annualized)`` is ``MWh/a``."""
    from flextool.plot_outputs.unit_labels import fill_default

    text = fill_default(label).replace(" / ", "/").replace("tCO2", "t").replace(" CO2", "")
    unit = text.split(" (")[0].strip()
    unit = _WRITTEN.get(unit, unit)
    return f"{unit}/a" if "(annualized)" in text and not unit.endswith("/a") else unit


def test_the_labels_state_the_unit_of_their_table() -> None:
    """The value axis has the unit of the table catalogue ('y' over the periods: without the ``/a``), and the other axis
    none.  Single plots and comparisons."""
    from flextool.plot_outputs.config import default_ylabel_for
    from flextool.scenario_comparison.plan_union import derive_comparison_config

    bad = []
    for where, table, cfg in _configs():
        unit = default_ylabel_for(table)
        if unit is None or unit in _COUNTS or "; " in unit or "(comparison)" in where:
            continue
        views = {"": cfg}
        if cfg.get("scenario_rule") or "map_dimensions_for_plots" in (cfg.get("comparison_overrides") or {}):
            views[" (comparison)"] = derive_comparison_config(cfg)
        for view, shown in views.items():
            rules = shown["map_dimensions_for_plots"][1]
            on_y = bool(set("ti") & set(rules)) or shown.get("bar_orientation") == "vertical"
            value, other = (shown.get(axis) for axis in (("ylabel", "xlabel") if on_y else ("xlabel", "ylabel")))
            expected = unit.removesuffix("/a") if _period_rule(shown) == "y" else unit
            if value is not None and _unit_of(value) != expected:
                bad.append(f"{where}{view}: {value!r}, the table has {expected}")
            if other is not None and _unit_of(other) in (unit, expected):
                bad.append(f"{where}{view}: the unit {other!r} on the axis of the " + ("steps or bars" if on_y else "bars"))
    assert not bad, "\n".join(bad)
