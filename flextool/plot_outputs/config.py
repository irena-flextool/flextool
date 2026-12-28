from collections.abc import Mapping
from dataclasses import dataclass, field

# Dimension rule characters come from templates/default_plots.yaml and must remain unchanged.
# This dict documents their meaning for readability in code (e.g. DIMENSION_RULES['t'] → 'time axis (x)').
DIMENSION_RULES: dict[str, str] = {
    't': 'time axis (x, datetime)',
    'i': 'time-like axis (x, chunk-average)',
    'b': 'bar/line column stack',
    'e': 'expand (separate y-axes)',
    'g': 'group (grouped bars)',
    's': 'stack (stacked segments)',
    'u': 'subplot (separate plot panel)',
    'l': 'line series',
    'f': 'file (separate file per member)',
    'x': 'no role: a row level labels the bars, the values of a column level are added up',
    'm': 'merge (sum and collapse)',
    'a': 'average and collapse',
    'y': 'weight by years_represented, then sum and collapse (period row only)',
    'z': 'years_represented weighted average and collapse (period row only)',
}

#: Result tables removed in 4.8.0 → the table that holds their results now (storage results moved to tables keyed by
#: the storage).  A plot setting that names one gets W-0407 (no longer written, the replacing table named); the
#: setting is not rewritten.  Results written by an earlier FlexTool are not plotted (``run_record.RESULTS_FORMAT``).
REMOVED_RESULT_TABLES: dict[str, str] = {
    'node_state_dt_e': 'storage_state_dt_e',
    'node_storage_usage_dt_e': 'storage_usage_dt_e',
    'node_capacity_ed_p': 'storage_capacity_ed_p',
    'node_cohort_capacity_ed_p': 'storage_cohort_capacity_ed_p',
    'node_retirement_ed_p': 'storage_retirement_ed_p',
    'dual_invest_effective_node_d_e': 'dual_invest_effective_storage_d_e',
}

# Field names for plot settings — used by _is_single_config() to detect config dicts.
PLOT_FIELD_NAMES = {
    'plot_name', 'map_dimensions_for_plots', 'subplots_per_row', 'legend',
    'bar_orientation', 'base_length', 'max_subplots_per_file', 'max_items_per_plot',
    'max_items_per_subplot_column', 'subplot_order',
    'time_average_duration', 'xlabel', 'ylabel', 'value_label', 'axis_bounds',
    'axis_scale_min_max',  # backward compat alias for axis_bounds
    'axis_tick_format', 'always_include_zero_in_axis', 'skip_data_with_only_zeroes',
    'multiply_by', 'full_timeline', 'subplots_by_magnitudes', 'fixed_layout',
    'variant',  # used by plot_config_reader to override variant letter derivation
    'color_category', 'color_entity_class',  # color-template hints (chunk D)
    'scenario_rule', 'comparison_overrides',  # comparison-mode add-ons
}


@dataclass
class PlotConfig:
    """Typed, default-carrying wrapper for a single plot's settings dict.

    Callers that pass raw dicts (e.g. scenario_results.py) need no change:
    ``PlotConfig(**raw_dict)`` works as long as the dict only contains known fields.
    """
    plot_name: str = ''
    map_dimensions_for_plots: dict = field(default_factory=dict)
    subplots_per_row: int = 2
    legend: str = 'right'  # 'right', 'all', or 'shared'
    bar_orientation: str = 'horizontal'
    base_length: float = 4.0
    max_subplots_per_file: int = 6
    max_items_per_plot: int = 10
    max_items_per_subplot_column: int = 40
    # The subplot values shown first, in this order (the others after them alphabetically); None: alphabetical.
    subplot_order: list | None = None
    time_average_duration: str | None = None
    xlabel: str | None = None
    ylabel: str | None = None
    value_label: str | None = None
    axis_bounds: dict | list | str | None = None
    axis_tick_format: str = 'dynamic'
    always_include_zero_in_axis: bool = True
    skip_data_with_only_zeroes: bool = False
    multiply_by: float | None = None
    full_timeline: bool = False
    subplots_by_magnitudes: bool = False
    # The result viewer keeps the configured subplot columns and all rows of a file on one page: the drawing
    # width and the free vertical length still shrink to fit the plot area, then it scrolls.
    fixed_layout: bool = False
    # Hints for the color-template resolver (see flextool.plot_outputs.color_template).
    # Default None means "no hint" — fall back to the tab10/tab20 palette as today.
    color_category: str | None = None
    color_entity_class: str | None = None

    # --- Comparison-mode add-ons ---
    # The compared scenarios' tables side by side have `scenario` as the outermost column level.
    # `scenario_rule` is the dim-rule character applied to that scenario level
    # when building the comparison PlotPlan (see
    # flextool.scenario_comparison.plan_union.derive_comparison_config).
    # Common choices: 'g' (grouped/coloured bars), 'l' (line series), 'u'
    # (subplot per scenario), 'f' (file per scenario), 's' (stack — rare).
    # When None, the config has no comparison rendering — comparison view
    # surfaces "no comparison rule defined" for this plot.
    scenario_rule: str | None = None
    # Optional per-mode overrides applied on top of the single-mode values when
    # rendering the comparison view (e.g. fewer ``max_subplots_per_file``
    # because each subplot now has scenario-many more bars).  Any field listed
    # in PLOT_FIELD_NAMES is allowed.  Plain dict so the YAML stays terse.
    comparison_overrides: dict | None = None


def default_ylabel_for(
    result_key: str, variant_letter: str | None = None
) -> str | None:
    """Derive a default y-axis label (the displayed unit) for a plot.

    Single source: the output-metadata catalog
    (:func:`flextool.process_outputs._output_meta.result_key_summary`).
    Returns the unit string when one is declared and non-trivial, else
    ``None`` so callers leave an explicit ylabel untouched.  Imported lazily
    to keep ``plot_outputs`` free of a ``process_outputs`` import at module
    load.

    When *variant_letter* is given, the variant-adjusted unit is used
    (:func:`~flextool.process_outputs._output_meta.result_variant_summary`)
    so the ``a`` (total → ``/a`` stripped) and ``w`` (weekly, unchanged)
    plot variants get the correct value-axis unit; otherwise the base
    output unit is used unchanged.
    """
    try:
        if variant_letter is None:
            from flextool.process_outputs._output_meta import result_key_summary
            summary = result_key_summary(result_key)
        else:
            from flextool.process_outputs._output_meta import (
                result_variant_summary,
            )
            summary = result_variant_summary(result_key, variant_letter)
    except Exception:
        return None
    if not summary:
        return None
    unit = summary[0]
    if not unit or unit == 'ratio':
        return None
    return unit


def default_axis_label_for(result_key: str, variant_letter: str | None = None) -> str | None:
    """The default value-axis label of a plot: :func:`default_ylabel_for`, as a unit template (``{R}``,
    ``{A}``) when the table's unit follows its nodes' ``unit_of_measure``, so it is filled per subplot like the
    labels of ``default_plots.yaml`` (for MWh nodes the text of :func:`default_ylabel_for`)."""
    unit = default_ylabel_for(result_key, variant_letter)
    if unit is None:
        return None
    return _unit_template(result_key, variant_letter) or unit


#: The kinds of quantity (``_output_meta.Semantics``) that add up over periods and steps.
_AMOUNTS = frozenset({"per_step", "per_period", "horizon", "discounted"})


def drawn_axis_label_for(result_key: str, rules: Mapping[str, str]) -> str | None:
    """The unit of the values that a plot with *rules* (level -> rule letter) draws from the table *result_key*, as
    :func:`default_axis_label_for` writes it, or ``None`` when it is not certainly the unit of the table: a missing unit is
    better than a wrong one.

    A mean keeps the unit.  Amounts add up over anything; the sum of annual amounts over the periods is a total when each
    counts the years it represents ('y'), and nothing with a unit when not; power and stocks add up over entities, not over
    time; prices over nothing.  The columns of a mixed table have several units."""
    from flextool.process_outputs._output_meta import result_key_summary

    summary = result_key_summary(result_key)
    if summary is None or "; " in summary[0]:
        return None
    unit, semantics, _ = summary
    over_time = {rules[level] for level in ("period", "time") if level in rules}
    if "y" in over_time:
        return default_axis_label_for(result_key, "a") if unit.endswith("/a") else None
    if "m" in over_time and semantics not in _AMOUNTS or "m" in rules.values() and semantics == "price":
        return None
    return default_axis_label_for(result_key)


def _unit_template(result_key: str, variant_letter: str | None) -> str | None:
    """The unit template (``{A}/a``, ``{R}``) of a table whose unit follows its nodes' ``unit_of_measure``, so
    the default label is filled per subplot like the labels of ``default_plots.yaml``; ``None`` for a table
    that does not follow its nodes (or has several units).  The ``a`` variant drops ``/a`` as
    :func:`~flextool.process_outputs._output_meta.result_variant_summary` does."""
    from flextool.process_outputs._output_meta import (
        DEFAULT_UNITS_ONLY, OUTPUT_TRANSFORM, UNIT_SOURCE, Transform,
    )
    tf = OUTPUT_TRANSFORM.get(result_key)
    if (not isinstance(tf, Transform) or not tf.template or result_key in DEFAULT_UNITS_ONLY
            or result_key not in UNIT_SOURCE):
        return None
    template = tf.template
    if variant_letter == 'a' and template.endswith('/a'):
        template = template[:-2]
    return template


def _is_single_config(d: dict) -> bool:
    """Return True if *d* is a single-plot config (has known field names), not a named-config dict."""
    return any(k in PLOT_FIELD_NAMES for k in d)


def unknown_settings(setting: dict) -> list[str]:
    """The names in the plot *setting* that no plot has (they are ignored)."""
    return [name for name in setting if name not in PLOT_FIELD_NAMES and name != '_entry_name']


def plot_config(setting: dict) -> PlotConfig:
    """The raw plot *setting* as a :class:`PlotConfig`: its known fields (``axis_scale_min_max`` is an old name of
    ``axis_bounds``), without ``variant``, which only names the plot."""
    known = {name: value for name, value in setting.items() if name in PLOT_FIELD_NAMES and name != 'variant'}
    if 'axis_scale_min_max' in known:
        known.setdefault('axis_bounds', known.pop('axis_scale_min_max'))
    return PlotConfig(**known)


def _is_new_format_entry(d: dict) -> bool:
    """Return True if *d* is an entry-name-based config (has 'group' and 'order' keys)."""
    return 'group' in d and 'order' in d


def flatten_new_format(plots: dict) -> dict:
    """Convert entry-name-based format to flat result_key-based format.

    Entries have ``group`` and ``order`` keys; result_keys are nested
    underneath.  The flattened output maps each result_key directly to
    its sub-config dict (same shape the orchestrator/plan code expects).

    When the same result_key appears under multiple entry names (e.g.
    ``costs_dt_p`` under both "Costs" and "Costs lines"), the sub-configs
    from each entry are merged into a single dict for that result_key.

    Sub-configs that lack an explicit ``plot_name`` get the entry name
    (e.g. "Node flows") injected as ``_entry_name`` so the orchestrator
    can use it as a filename fallback instead of the raw result_key.

    Already-flat entries (result_key → config dict without group/order)
    pass through unchanged for programmatic callers.

    A result_key of :data:`REMOVED_RESULT_TABLES` gets W-0407, once per key in a run (in the GUI, a session),
    naming the table that replaces it.  It stays in the output (the config is not rewritten); results of this
    FlexTool have no such table, and the orchestrator leaves it out of its debug line on plots without results.
    """
    flat: dict = {}
    for key, value in plots.items():
        if not isinstance(value, dict):
            continue
        if _is_new_format_entry(value):
            for rk, rk_val in value.items():
                if rk in ('group', 'order') or not isinstance(rk_val, dict):
                    continue
                # Inject entry name into sub-configs that lack plot_name
                enriched = dict(rk_val)
                for setting_name, setting in enriched.items():
                    if isinstance(setting, dict) and 'plot_name' not in setting:
                        setting['_entry_name'] = key
                if rk in flat:
                    flat[rk].update(enriched)
                else:
                    flat[rk] = enriched
        else:
            # Already flat (result_key → config dict) — pass through
            flat[key] = value
    _warn_removed(flat)
    return flat


def _warn_removed(flat: dict) -> None:
    """W-0407 for each key of *flat* that names a table of :data:`REMOVED_RESULT_TABLES`."""
    removed = [key for key in flat if key in REMOVED_RESULT_TABLES]
    if not removed:
        return
    from flextool import run_warnings
    for key in removed:
        run_warnings.warn("W-0407", key, per_run=True, table=REMOVED_RESULT_TABLES[key])
