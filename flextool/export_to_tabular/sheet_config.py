"""Build SheetSpec objects describing every sheet to generate in the Excel output.

Takes DatabaseContents (from db_reader) and YAML settings to produce an ordered
list of SheetSpec, each encoding the layout, entity columns, parameter columns,
and special rules for one Excel sheet.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from flextool._yaml_file import load_yaml_file
from flextool.export_to_tabular.db_reader import DatabaseContents, has_uniform_depth, map_depth, value_type
from flextool.update_flextool import FLEXTOOL_DB_VERSION


@dataclass
class SheetSpec:
    """Description of a single Excel sheet to generate."""

    sheet_name: str
    layout: str  # 'constant', 'periodic', 'timeseries', 'link', 'scenario', 'alternative', 'navigate'
    entity_classes: list[str]  # DB entity classes that contribute data
    entity_columns: list[str]  # Column header names for entity dimensions
    parameter_names: list[str] = field(default_factory=list)
    direction_column: str | None = None  # e.g. 'input_output' for merged unit__inputNode/outputNode
    direction_map: dict[str, str] = field(default_factory=dict)  # entity_class -> direction value
    extra_entity_columns: list[str] = field(default_factory=list)  # e.g. ['left_node', 'right_node']
    extra_entity_class: str | None = None  # class to get extra elements from
    unpack_index_column: str | None = None  # e.g. 'constraint' for unpacked Map params
    has_entity_alternative: bool = True  # whether to include Entity Alternative column
    pre_ea_params: list[str] = field(default_factory=list)  # params before Entity Alternative column
    index_name_default: str | None = None  # fallback index column name for this layout
    descriptions: dict[str, str] = field(default_factory=dict)  # param_name -> description text
    # Periodic-layout only: params whose SCALAR values are written on a sibling
    # constant sheet (e.g. node.existing lives on both node_c and node_p because
    # it is float for some entities, 1d-map for others).  The periodic writer
    # MUST NOT re-emit a scalar-only row for these — doing so duplicates the
    # value and collides on import round-trip.  Empty for split-params periodic
    # sheets (e.g. 'solve'), where scalar params have no constant home and the
    # scalar-only row is the only carrier.
    scalar_params_on_constant_sibling: set[str] = field(default_factory=set)
    # Multi-index sheets of a parameter split by depth: True holds only its 2-level maps (period + time, ``_pt``),
    # False only its maps of 3 levels or more (stochastic, ``_s``); None any depth (an unsplit ``_s`` sheet).
    period_time: bool | None = None
    # Parameters left off the sheet by --omit-empty-columns: still listed in the reference block.
    omitted_params: list[str] = field(default_factory=list)
    # (class, parameter) pairs whose null or empty values this sheet writes as markers: it is their home sheet
    # (assign_marker_homes).
    marker_params: set[tuple[str, str]] = field(default_factory=set)


def load_settings() -> dict:
    """Load export_settings.yaml from the same directory as this module."""
    settings_path = Path(__file__).parent / "export_settings.yaml"
    return load_yaml_file(settings_path)


class UnexportableValueError(ValueError):
    """The database holds a value that the workbook has no place for; the message names it."""


def sheet_types(db_contents: DatabaseContents, entity_classes: list[str], param_name: str) -> tuple[str, ...]:
    """The types the sheets and data type labels of a parameter are made for: the type list of its definition in
    *entity_classes*, with the map types of its values that the list lacks, so that such a value has a sheet too.

    A definition without a type list takes any type (Spine's rule; upgraded databases had some): the types of its
    values, else text when it has a value list, else a number."""
    pdefs = [pdef for cls in entity_classes for pdef in db_contents.parameter_definitions.get(cls, [])
             if pdef["name"] == param_name]
    declared = {t for pdef in pdefs for t in pdef.get("parameter_type_list") or ()}
    held = {t for cls in entity_classes for t in db_contents.held_types.get((cls, param_name), ())}
    if declared:
        return tuple(sorted(declared | {t for t in held if t.endswith("d_map")}))
    listed = any(pdef.get("parameter_value_list_name") for pdef in pdefs)
    return tuple(sorted(held)) or (("str",) if listed else ("float",))


def _ladder_kind(entity_class: str, param_name: str) -> str | None:
    """How ``(entity_class, param_name)`` takes tier ladders (``LeafKind.FACET_PRICE_QUANTITY`` shapes in
    :data:`PARAM_ALLOWED_SHAPES`): ``"only"`` (``commodity.price_ladder_*``), ``"mixed"`` (a number or a ladder,
    :data:`LADDER_PARAMS`: the compliance fees) or None.

    Consults the registry lazily to avoid pulling polars on the export hot path.
    """
    if not entity_class or not param_name:
        return None
    from flextool.engine.input._param_shapes import LADDER_PARAMS, PARAM_ALLOWED_SHAPES, LeafKind, shape_to_axes

    allowed = PARAM_ALLOWED_SHAPES.get((entity_class, param_name))
    if not allowed or not any(shape_to_axes(s).leaf is LeafKind.FACET_PRICE_QUANTITY for s in allowed):
        return None
    return "mixed" if (entity_class, param_name) in LADDER_PARAMS else "only"


def numeric_type_list(entity_class: str, param_name: str) -> tuple[str, ...]:
    """The schema type list of the number shapes of a :data:`LADDER_PARAMS` parameter: its registered non-ladder
    shapes, plus a rank-3 map when it also takes a stochastic-time map (:data:`STOCHASTIC_TIME_PARAMS`).  The
    schema's own type list cannot tell: a ladder's map ranks (2, 3) are also those of a period + time map and a
    stochastic-time map."""
    from flextool.engine.input._param_shapes import (
        PARAM_ALLOWED_SHAPES,
        STOCHASTIC_TIME_PARAMS,
        LeafKind,
        Shape,
        shape_rank,
        shape_to_axes,
    )

    types: set[str] = set()
    for shape in PARAM_ALLOWED_SHAPES[(entity_class, param_name)]:
        if shape_to_axes(shape).leaf is LeafKind.FACET_PRICE_QUANTITY:
            continue
        rank = shape_rank(shape)
        types.add(f"{rank}d_map" if rank else ("str" if shape is Shape.SCALAR_STR else "float"))
    if (entity_class, param_name) in STOCHASTIC_TIME_PARAMS:
        types.add("3d_map")
    return tuple(sorted(types))


def is_ladder_value(entity_class: str, param_name: str, value: Any) -> bool:
    """Whether *value* of a parameter that takes a number or a tier ladder (:data:`LADDER_PARAMS`, the compliance
    fees) is a ladder: its tier level is named ``tier`` (:func:`is_ladder_path`), as the model reads it.  Such a
    value goes to the parameter's ladder sheet, any other to the sheets of the number shapes."""
    from flextool.engine.input._param_shapes import LADDER_PARAMS, is_ladder_path
    from flextool.engine.input._spinedb_reader import SpineDbReader
    from spinedb_api import Map

    if (entity_class, param_name) not in LADDER_PARAMS or not isinstance(value, Map):
        return False
    return is_ladder_path(tuple(SpineDbReader._index_name_path(value)))


def classify_param_types(
    param_type_list: tuple | None,
    entity_class: str = "",
    param_name: str = "",
) -> set[str]:
    """Given a parameter's type_list tuple, return which sheet layouts it can appear on.

    Returns a set that may contain ``'constant'``, ``'periodic'``,
    ``'timeseries'``, ``'stochastic'``, or ``'ladder'``.

    A parameter that takes only tier ladders (``commodity.price_ladder_*``) gets ``{'ladder'}``: its third map
    level is the ``{price, quantity}`` facet, not a temporal axis, so it never shares a sheet with constants and
    never goes to a stochastic sheet.  A parameter that takes a number or a ladder (:data:`LADDER_PARAMS`, the
    compliance fees) gets the layouts of its number shapes (:func:`numeric_type_list`; ``'timeseries'`` when it
    takes a time map, so that a blank template has the sheet) and ``'ladder'``; each writer takes only its own kind
    of value (:func:`is_ladder_value`).
    """
    kind = _ladder_kind(entity_class, param_name)
    if kind == "only":
        return {"ladder"}
    if kind == "mixed":
        from flextool.engine.input._param_shapes import PARAM_ALLOWED_SHAPES, Shape

        layouts = classify_param_types(numeric_type_list(entity_class, param_name)) | {"ladder"}
        if Shape.MAP_TIME in PARAM_ALLOWED_SHAPES[(entity_class, param_name)]:
            layouts.add("timeseries")
        return layouts

    if param_type_list is None:
        return {"constant"}

    result: set[str] = set()
    types = set(param_type_list)

    if "float" in types or "str" in types:
        result.add("constant")
    if "array" in types:
        result.add("constant")
    if "2d_map" in types:
        result.add("constant")

    if "1d_map" in types:
        # If 1d_map coexists with 3d_map but has no float/str constant fallback,
        # the 1d_map variant is a simpler time-series (not period-indexed).
        # Only add 'periodic' when there's also a constant type or no 3d_map.
        if "3d_map" in types and not (types & {"float", "str"}):
            # Pure time-series param (e.g. profile: ('1d_map', '3d_map'))
            result.add("timeseries")
        else:
            result.add("periodic")
            if "3d_map" in types:
                result.add("timeseries")

    if "3d_map" in types:
        result.add("stochastic")
        result.add("timeseries")

    if "4d_map" in types:
        result.add("stochastic")

    return result


def _has_time_indexed_values(
    db_contents: DatabaseContents,
    entity_class: str,
    param_name: str,
) -> bool:
    """Check whether any actual parameter value for this param is time-indexed.

    Uses the IndexClassifier from excel_writer if available, falling back to
    a simple index_name=='time' check.
    """
    from flextool.export_to_tabular.excel_writer import _is_time_indexed_map
    from spinedb_api import Map

    for (cls, _byname, pname, _alt), value in db_contents.parameter_values.items():
        if cls == entity_class and pname == param_name and isinstance(value, Map):
            if _is_time_indexed_map(value) and not is_ladder_value(cls, pname, value):
                return True
    return False


def _has_period_time_values(
    db_contents: DatabaseContents,
    entity_class: str,
    param_name: str,
) -> bool:
    """Whether any value of this parameter is a 2-level Map (period → time).

    Such values have no place on a constant, periodic or (1-D) timeseries sheet, nor on the stochastic sheet of
    3-level maps: a multi-index ``_pt`` sheet holds them.  A tier ladder of a parameter that takes a number or a
    ladder is not one: the ladder sheet holds it.
    """
    for (cls, _byname, pname, _alt), value in db_contents.parameter_values.items():
        if cls == entity_class and pname == param_name and map_depth(value) == 2 and not is_ladder_value(
                cls, pname, value):
            return True
    return False


def _is_string_param(pname: str, entity_class: str, db_contents: DatabaseContents) -> bool:
    """Check if a parameter is string-valued (type_list contains 'str')."""
    for pdef in db_contents.parameter_definitions.get(entity_class, []):
        if pdef["name"] == pname:
            type_list = pdef.get("parameter_type_list")
            if type_list and "str" in type_list:
                return True
            return False
    return False


def order_parameters(
    param_names: list[str],
    entity_class: str,
    db_contents: DatabaseContents,
) -> list[str]:
    """Sort parameters by parameter group priority (ungrouped last), then string-typed first, then name.

    The parameters of one group stay together, so each group can be one outline group.
    """
    def group_key(pname: str) -> tuple[int, bool, str]:
        group_name = db_contents.param_to_group.get((entity_class, pname))
        group = db_contents.parameter_groups.get(group_name) if group_name else None
        priority = (group or {}).get("priority") or 999
        return (priority, not _is_string_param(pname, entity_class, db_contents), pname)
    return sorted(param_names, key=group_key)


def _get_param_defs_dict(
    db_contents: DatabaseContents, entity_class: str
) -> dict[str, dict]:
    """Return {param_name: pdef_dict} for a given entity class."""
    return {
        pdef["name"]: pdef
        for pdef in db_contents.parameter_definitions.get(entity_class, [])
    }


def _get_dimension_names(db_contents: DatabaseContents, class_name: str) -> tuple:
    """Get dimension_name_list for a class."""
    for ec in db_contents.entity_classes:
        if ec["name"] == class_name:
            return ec["dimension_name_list"]
    return ()


def _make_base_name(class_name: str, drop_dims: list[str]) -> str:
    """Convert a DB entity class name to a sheet base name.

    Replaces ``__`` with ``_`` and drops any dimension names in *drop_dims*.
    """
    parts = class_name.split("__")
    filtered = [p for p in parts if p not in drop_dims]
    return "_".join(filtered)


def _add_multi_index_params(layout_params: dict[str, list[str]], types: set[str], db_contents: DatabaseContents,
                            classes: list[str], pname: str) -> None:
    """Route a parameter to the multi-index sheets.  One that takes a stochastic map has its _s sheet, and a _pt
    sheet for its 2-level (period + time) values when the database holds one of *classes*: one sheet holds maps of
    one depth.  One that takes no stochastic map has its _s sheet for its 2-level values (a period + time map, a
    part-load curve per period), only when the database holds one."""
    period_time = any(_has_period_time_values(db_contents, cls, pname) for cls in classes)
    if "stochastic" in types or period_time:
        layout_params["stochastic"].append(pname)
    if "stochastic" in types and period_time:
        layout_params["period_time"].append(pname)


def _multi_index_specs(display_name: str, layout_params: dict[str, list[str]], classes: list[str],
                       entity_cols: list[str], param_defs: dict[str, dict], sheet_order: list[str],
                       direction_col: str | None = None, direction_map: dict[str, str] | None = None,
                       ) -> list[SheetSpec]:
    """One multi-index sheet per parameter and kind: ``<name>_s`` (any depth, or 3 levels and more when the
    parameter also has a _pt sheet) or ``<name>_pt`` (2 levels) when the class has one parameter of the kind (unless
    sheet_order names its ``<name>_<kind>_<parameter>`` sheet), else ``<name>_<kind>_<parameter>``.  Merged classes
    (*direction_map*) get the filter row that tells them apart."""
    split = set(layout_params["period_time"])
    specs: list[SheetSpec] = []
    for kind, params in (("s", layout_params["stochastic"]), ("pt", layout_params["period_time"])):
        for pname in params:
            specs.append(_multi_index_spec(display_name, kind, pname, len(params) == 1, classes, entity_cols,
                                           param_defs, sheet_order, direction_col, direction_map))
            specs[-1].period_time = (kind == "pt") if pname in split else None
    return specs


def _multi_index_spec(display_name: str, kind: str, pname: str, only: bool, classes: list[str],
                      entity_cols: list[str], param_defs: dict[str, dict], sheet_order: list[str],
                      direction_col: str | None, direction_map: dict[str, str] | None) -> SheetSpec:
    one = only and f"{display_name}_{kind}_{pname}" not in sheet_order
    spec = SheetSpec(
        sheet_name=f"{display_name}_{kind}" if one else f"{display_name}_{kind}_{pname}",
        layout="stochastic",
        entity_classes=list(classes),
        entity_columns=entity_cols,
        direction_column=direction_col,
        direction_map=dict(direction_map or {}),
        has_entity_alternative=False,
    )
    spec._raw_params = [pname]  # type: ignore[attr-defined]
    spec._primary_class = classes[0]  # type: ignore[attr-defined]
    spec._all_param_defs = param_defs  # type: ignore[attr-defined]
    return spec


def build_sheet_specs(
    db_contents: DatabaseContents,
    settings: dict | None = None,
    include_groups: set[str] | None = None,
) -> list[SheetSpec]:
    """Build the ordered list of SheetSpec objects for all Excel sheets.

    Args:
        db_contents: Database contents from :func:`db_reader.read_database`.
        settings: Parsed YAML settings dict, or *None* to load from disk.
        include_groups: When given, restrict output to parameters whose
            ``parameter_group_name`` is in the set.  Parameters without a
            group are dropped.  Sheets whose column set goes empty are
            dropped, unless listed under a selected group in
            ``always_include_with_groups``.

    Returns:
        Ordered list of :class:`SheetSpec` objects.
    """
    if settings is None:
        settings = load_settings()

    # ---- Build lookup structures from settings ----
    merge_rules: dict[str, dict] = settings.get("merge_classes", {})
    split_rules: dict[str, dict] = settings.get("split_params", {})
    unpack_rules: dict[str, dict] = settings.get("unpack_map_params", {})
    element_rules: dict[str, dict] = settings.get("add_entity_elements", {})
    sheet_order: list[str] = settings.get("sheet_order", [])
    drop_dims: list[str] = settings.get("drop_dimensions", [])
    rename_sheets: dict[str, str] = settings.get("rename_sheets", {})
    # Every class gets one "entity existence" column, on its (first) constant sheet; a class with only a link sheet
    # gets it there (write_link_sheet_v2).
    ea_assigned: set[str] = set()
    pre_ea_rules: dict[str, list[str]] = settings.get("pre_entity_alternative_params", {})
    index_name_defaults: dict[str, str] = settings.get("index_name_defaults", {})

    # Classes that are used as extra entity element sources (skip in generic path)
    element_source_classes: set[str] = set()
    for _cls, erule in element_rules.items():
        element_source_classes.add(erule["from_class"])

    # Sets of classes handled by merge/split/unpack so the generic path skips them
    merged_classes: set[str] = set()
    for _group_name, rule in merge_rules.items():
        for cls_name in rule["classes"]:
            merged_classes.add(cls_name)

    split_classes: set[str] = set(split_rules.keys())

    # Map from source class -> list of unpack rules
    unpack_source_classes: dict[str, list[dict[str, Any]]] = {}
    # Track which params are unpacked per class
    unpacked_params_per_class: dict[str, set[str]] = {}
    for group_name, rule in unpack_rules.items():
        for src_cls in rule["source_classes"]:
            unpack_source_classes.setdefault(src_cls, []).append(
                {"group_name": group_name, **rule}
            )
            unpacked_params_per_class.setdefault(src_cls, set()).update(rule["params"])

    handled_classes: set[str] = set()
    specs: list[SheetSpec] = []

    # ---- 1. Process merge_classes rules ----
    for group_name, rule in merge_rules.items():
        classes_map: dict[str, str] = rule["classes"]  # class_name -> direction_value
        direction_col: str = rule["direction_column"]
        class_names = list(classes_map.keys())

        # Collect ALL param defs from the merged classes (they share the same params)
        all_param_defs: dict[str, dict] = {}
        for cls_name in class_names:
            for pdef in db_contents.parameter_definitions.get(cls_name, []):
                all_param_defs[pdef["name"]] = pdef

        # Filter out unpacked params
        unpacked: set[str] = set()
        for cls_name in class_names:
            unpacked.update(unpacked_params_per_class.get(cls_name, set()))
        remaining_params = {
            k: v for k, v in all_param_defs.items() if k not in unpacked
        }

        # Classify params by eligible layouts
        layout_params: dict[str, list[str]] = {
            "constant": [],
            "periodic": [],
            "timeseries": [],
            "stochastic": [],
            "period_time": [],
        }
        for pname in remaining_params:
            types = classify_param_types(
                sheet_types(db_contents, class_names, pname),
                entity_class=class_names[0],
                param_name=pname,
            )
            if "constant" in types:
                layout_params["constant"].append(pname)
            if "periodic" in types:
                layout_params["periodic"].append(pname)
            if "timeseries" in types:
                layout_params["timeseries"].append(pname)
            _add_multi_index_params(layout_params, types, db_contents, class_names, pname)
            # Check for actual time-indexed values across merged classes
            if "periodic" in types and "timeseries" not in types:
                for cls_name in class_names:
                    if _has_time_indexed_values(db_contents, cls_name, pname):
                        layout_params["timeseries"].append(pname)
                        break

        # Determine entity_columns from first class (all merged should match)
        dims = _get_dimension_names(db_contents, class_names[0])
        entity_cols = list(dims) if dims else [class_names[0]]

        # Determine suffix rules
        has_layouts = [k for k in ("constant", "periodic", "timeseries") if layout_params[k]]
        use_suffix = len(has_layouts) > 1

        direction_map = dict(classes_map)
        layout_to_suffix = {"constant": "_c", "periodic": "_p", "timeseries": "_t"}

        for layout_key in ("constant", "periodic", "timeseries"):
            params = layout_params[layout_key]
            if not params:
                continue

            suffix = layout_to_suffix[layout_key] if use_suffix else ""
            if not use_suffix and layout_key == "constant":
                if f"{group_name}_c" in sheet_order:
                    suffix = "_c"

            sheet_nm = f"{group_name}{suffix}"
            has_ea = layout_key == "constant"

            spec = SheetSpec(
                sheet_name=sheet_nm,
                layout=layout_key,
                entity_classes=class_names,
                entity_columns=entity_cols,
                direction_column=direction_col,
                direction_map=direction_map,
                has_entity_alternative=has_ea,
            )
            if layout_key == "periodic":
                spec.scalar_params_on_constant_sibling = (
                    set(params) & set(layout_params["constant"])
                )
            spec._raw_params = params  # type: ignore[attr-defined]
            spec._primary_class = class_names[0]  # type: ignore[attr-defined]
            spec._all_param_defs = all_param_defs  # type: ignore[attr-defined]
            specs.append(spec)
        specs.extend(_multi_index_specs(group_name, layout_params, class_names, entity_cols, all_param_defs,
                                        sheet_order, direction_col, direction_map))

        for cls_name in class_names:
            handled_classes.add(cls_name)

    # ---- 2. Process split_params rules ----
    for entity_class, sub_groups in split_rules.items():
        class_pdefs = _get_param_defs_dict(db_contents, entity_class)
        dims = _get_dimension_names(db_contents, entity_class)
        entity_cols = list(dims) if dims else [entity_class]

        for sub_name, sub_rule in sub_groups.items():
            sub_params = sub_rule["params"]
            # An explicit ``layout:`` key in the sub-rule overrides type
            # inference.  Used to route a nested-Map param that the schema
            # declares as ``2d_map`` (which type inference would treat as
            # periodic, where the Map value is dropped) onto the multi-index
            # stochastic writer instead — e.g. timeset_s /
            # representative_period_weights.
            explicit_layout = sub_rule.get("layout")
            # Determine layout from param types in the sub-group
            has_periodic = False
            has_stochastic = False
            for pname in sub_params:
                pdef = class_pdefs.get(pname)
                if pdef:
                    type_list = pdef.get("parameter_type_list")
                    if type_list and ("1d_map" in type_list or "2d_map" in type_list):
                        has_periodic = True
                    if type_list and ("3d_map" in type_list or "4d_map" in type_list):
                        has_stochastic = True

            if explicit_layout:
                layout = explicit_layout
            elif has_stochastic:
                layout = "stochastic"
            elif has_periodic:
                layout = "periodic"
            else:
                layout = "constant"

            spec = SheetSpec(
                sheet_name=sub_name,
                layout=layout,
                entity_classes=[entity_class],
                entity_columns=entity_cols,
                has_entity_alternative=(layout == "constant" and entity_class not in ea_assigned),
            )
            if layout == "constant":
                ea_assigned.add(entity_class)
            # Only include params that actually exist in the DB schema
            existing_params = [p for p in sub_params if p in class_pdefs]
            spec._raw_params = existing_params  # type: ignore[attr-defined]
            spec._primary_class = entity_class  # type: ignore[attr-defined]
            spec._all_param_defs = class_pdefs  # type: ignore[attr-defined]
            specs.append(spec)

        handled_classes.add(entity_class)

    # ---- 2b. Create solve_period_period sheet for nested Map params ----
    # Look for a spec named 'solve_period' and clone it for nested Maps
    for spec in list(specs):
        if spec.sheet_name == "solve_period":
            nested_spec = SheetSpec(
                sheet_name="solve_period_period",
                layout="nested_periodic",
                entity_classes=list(spec.entity_classes),
                entity_columns=list(spec.entity_columns),
                has_entity_alternative=False,
            )
            raw = getattr(spec, "_raw_params", None)
            if raw is not None:
                nested_spec._raw_params = list(raw)  # type: ignore[attr-defined]
            pclass = getattr(spec, "_primary_class", None)
            if pclass is not None:
                nested_spec._primary_class = pclass  # type: ignore[attr-defined]
            all_pdefs = getattr(spec, "_all_param_defs", None)
            if all_pdefs is not None:
                nested_spec._all_param_defs = dict(all_pdefs)  # type: ignore[attr-defined]
            specs.append(nested_spec)
            break

    # ---- 3. Process unpack_map_params rules ----
    for group_name, rule in unpack_rules.items():
        source_classes: list[str] = rule["source_classes"]
        unpack_params: list[str] = rule["params"]
        index_column: str = rule["index_column"]
        direction_col_name: str | None = rule.get("direction_column")

        # Get entity_columns from first source class
        dims = _get_dimension_names(db_contents, source_classes[0])
        entity_cols = list(dims) if dims else [source_classes[0]]

        # Build direction_map if source classes are merged
        dir_map: dict[str, str] = {}
        if direction_col_name:
            for _mg_name, mg_rule in merge_rules.items():
                for cls_name, dir_val in mg_rule["classes"].items():
                    if cls_name in source_classes:
                        dir_map[cls_name] = dir_val

        # Collect param defs for descriptions
        all_pdefs: dict[str, dict] = {}
        for src_cls in source_classes:
            for pdef in db_contents.parameter_definitions.get(src_cls, []):
                if pdef["name"] in unpack_params:
                    all_pdefs[pdef["name"]] = pdef
        # Only the parameters the database defines: a database without the extension of a rule's parameters (user
        # constraints) gets no sheet for it.
        unpack_params = [name for name in unpack_params if name in all_pdefs]
        if not unpack_params:
            continue

        sheet_nm = f"{group_name}_c"
        spec = SheetSpec(
            sheet_name=sheet_nm,
            layout="constant",
            entity_classes=source_classes,
            entity_columns=entity_cols,
            parameter_names=unpack_params,
            direction_column=direction_col_name,
            direction_map=dir_map,
            unpack_index_column=index_column,
            has_entity_alternative=False,
        )
        spec._all_param_defs = all_pdefs  # type: ignore[attr-defined]
        specs.append(spec)

    # ---- 4. Process remaining entity classes (generic path) ----
    for ec in db_contents.entity_classes:
        cls_name = ec["name"]
        if cls_name in handled_classes:
            continue
        if cls_name in merged_classes:
            continue
        if cls_name in split_classes:
            continue

        dims = ec["dimension_name_list"]
        entity_cols = list(dims) if dims else [cls_name]
        pdefs = db_contents.parameter_definitions.get(cls_name, [])

        # Filter out params that went to unpack rules
        unpacked = unpacked_params_per_class.get(cls_name, set())
        remaining_pdefs = [p for p in pdefs if p["name"] not in unpacked]
        remaining_param_names = [p["name"] for p in remaining_pdefs]
        remaining_param_defs = {p["name"]: p for p in remaining_pdefs}

        base_name = _make_base_name(cls_name, drop_dims)

        if not remaining_param_names:
            # No params remaining: either link sheet or skip
            if not dims:
                # Zero-dim class with no params — skip (upDown, reserve, etc.)
                continue
            # Multi-dim relationship class -> link sheet (its entity existence column is there)
            spec = SheetSpec(
                sheet_name=base_name,
                layout="link",
                entity_classes=[cls_name],
                entity_columns=entity_cols,
                has_entity_alternative=True,
            )
            specs.append(spec)
            continue

        # Has parameters: classify by layout
        layout_params: dict[str, list[str]] = {
            "constant": [],
            "periodic": [],
            "timeseries": [],
            "stochastic": [],
            "period_time": [],
            "ladder": [],
        }
        for pdef in remaining_pdefs:
            pname = pdef["name"]
            types = classify_param_types(
                sheet_types(db_contents, [cls_name], pname),
                entity_class=cls_name,
                param_name=pname,
            )
            if "ladder" in types:
                # Ladder values get a dedicated sheet per parameter; the number values of a parameter that takes
                # both (the compliance fees) go to the sheets of the other layouts as well.
                layout_params["ladder"].append(pname)
                if types == {"ladder"}:
                    continue
            if "constant" in types:
                layout_params["constant"].append(pname)
            if "periodic" in types:
                layout_params["periodic"].append(pname)
            if "timeseries" in types:
                layout_params["timeseries"].append(pname)
            _add_multi_index_params(layout_params, types, db_contents, [cls_name], pname)
            # For params with periodic capability but no 3d_map: check actual DB values
            if "periodic" in types and "timeseries" not in types:
                if _has_time_indexed_values(db_contents, cls_name, pname):
                    layout_params["timeseries"].append(pname)

        has_layouts = [k for k in ("constant", "periodic", "timeseries") if layout_params[k]]

        if not has_layouts:
            # Fallback: treat as constant
            has_layouts = ["constant"]
            layout_params["constant"] = remaining_param_names

        # Apply rename_sheets
        display_name = rename_sheets.get(base_name, base_name)

        use_suffix = len(has_layouts) > 1
        layout_to_suffix = {"constant": "_c", "periodic": "_p", "timeseries": "_t"}

        for layout_key in ("constant", "periodic", "timeseries"):
            params = layout_params[layout_key]
            if not params:
                continue

            suffix = layout_to_suffix[layout_key] if use_suffix else ""
            # When only one layout, check sheet_order for suffix convention
            if not use_suffix:
                candidate = f"{display_name}{layout_to_suffix[layout_key]}"
                if candidate in sheet_order:
                    suffix = layout_to_suffix[layout_key]

            sheet_nm = f"{display_name}{suffix}"
            has_ea = layout_key == "constant"

            spec = SheetSpec(
                sheet_name=sheet_nm,
                layout=layout_key,
                entity_classes=[cls_name],
                entity_columns=entity_cols,
                has_entity_alternative=has_ea,
            )

            # Apply add_entity_elements rules (only to constant sheets)
            if cls_name in element_rules and layout_key == "constant":
                erule = element_rules[cls_name]
                spec.extra_entity_columns = erule["columns"]
                spec.extra_entity_class = erule["from_class"]

            # Mark params that also have a constant sibling sheet so the
            # periodic writer skips their scalar-only rows (avoids the
            # node.existing-style round-trip duplication).
            if layout_key == "periodic":
                spec.scalar_params_on_constant_sibling = (
                    set(params) & set(layout_params["constant"])
                )

            spec._raw_params = params  # type: ignore[attr-defined]
            spec._primary_class = cls_name  # type: ignore[attr-defined]
            spec._all_param_defs = remaining_param_defs  # type: ignore[attr-defined]
            specs.append(spec)

        specs.extend(_multi_index_specs(display_name, layout_params, [cls_name], entity_cols, remaining_param_defs,
                                        sheet_order))

        # Ladder sheets: one per parameter that takes tier ladders, named ``<class>_<parameter>`` (e.g.
        # ``constraint_fee_above``), as several classes have fee parameters of one name; ``rename_sheets`` may
        # give it a name of its own.  The ``ladder`` writer renders the price / quantity facet as two Excel
        # parameter columns sharing the entity / [period] / tier index columns and names the parameter in a
        # ``ladder`` row, so the importer does not depend on the sheet name (cut to 31 characters when longer).
        for ladder_pname in layout_params["ladder"]:
            ladder_sheet = f"{base_name}_{ladder_pname}"
            ladder_spec = SheetSpec(
                sheet_name=rename_sheets.get(ladder_sheet, ladder_sheet),
                layout="ladder",
                entity_classes=[cls_name],
                entity_columns=entity_cols,
                has_entity_alternative=False,
            )
            ladder_spec._raw_params = [ladder_pname]  # type: ignore[attr-defined]
            ladder_spec._primary_class = cls_name  # type: ignore[attr-defined]
            ladder_spec._all_param_defs = remaining_param_defs  # type: ignore[attr-defined]
            specs.append(ladder_spec)

    # ---- 4b. A class without a constant sheet (timeline) has its entity existence on its first periodic sheet ----
    with_existence = {cls for spec in specs if spec.has_entity_alternative for cls in spec.entity_classes}
    for spec in specs:
        if (spec.layout == "periodic" and len(spec.entity_classes) == 1
                and spec.entity_classes[0] not in with_existence):
            spec.has_entity_alternative = True
            with_existence.add(spec.entity_classes[0])

    # ---- 5. Add special sheets ----
    specs.append(SheetSpec(
        sheet_name="scenario",
        layout="scenario",
        entity_classes=[],
        entity_columns=[],
        has_entity_alternative=False,
    ))
    specs.append(SheetSpec(
        sheet_name="alternative",
        layout="alternative",
        entity_classes=[],
        entity_columns=[],
        has_entity_alternative=False,
    ))
    specs.append(SheetSpec(
        sheet_name="navigate",
        layout="navigate",
        entity_classes=[],
        entity_columns=[],
        has_entity_alternative=False,
    ))

    # ---- 6. Populate parameter_names using order_parameters ----
    for spec in specs:
        raw_params: list[str] | None = getattr(spec, "_raw_params", None)
        if raw_params is None:
            continue
        primary_class: str = getattr(spec, "_primary_class", "")
        spec.parameter_names = order_parameters(raw_params, primary_class, db_contents)

        # Move pre-EA params out of parameter_names into pre_ea_params
        if spec.has_entity_alternative and spec.layout == "constant":
            for cls in spec.entity_classes:
                pre_ea = pre_ea_rules.get(cls, [])
                if pre_ea:
                    spec.pre_ea_params = [p for p in pre_ea if p in spec.parameter_names]
                    spec.parameter_names = [
                        p for p in spec.parameter_names if p not in spec.pre_ea_params
                    ]
                    break

    # ---- 7. Populate descriptions ----
    for spec in specs:
        all_pdefs_attr: dict[str, dict] | None = getattr(spec, "_all_param_defs", None)
        if all_pdefs_attr is None:
            continue
        for pname in list(spec.parameter_names) + spec.pre_ea_params:
            pdef = all_pdefs_attr.get(pname)
            if pdef and pdef.get("description"):
                spec.descriptions[pname] = pdef["description"]

    # ---- 7b. Set index_name_default from layout type ----
    for spec in specs:
        default = index_name_defaults.get(spec.layout)
        if default:
            spec.index_name_default = default

    # ---- 8. Clean up temporary attributes ----
    for spec in specs:
        for attr in ("_raw_params", "_primary_class", "_all_param_defs"):
            if hasattr(spec, attr):
                delattr(spec, attr)

    # ---- 9. Sort by sheet_order ----
    order_map = {name: i for i, name in enumerate(sheet_order)}
    max_order = len(sheet_order)

    def sort_key(spec: SheetSpec) -> tuple[int, int, str]:
        if spec.sheet_name in order_map:
            return (order_map[spec.sheet_name], 0, spec.sheet_name)
        # An unlisted multi-index sheet (<base>_s_<parameter>, <base>_pt[_<parameter>]) follows its class's
        # listed sheets: its _s sheets first, then its _pt sheets.
        match = re.match(r"(.+?)_(s|pt)(_.*)?$", spec.sheet_name) if spec.layout == "stochastic" else None
        if match:
            base = match.group(1)
            listed = [i for n, i in order_map.items()
                      if n in (f"{base}_c", f"{base}_p", f"{base}_t", f"{base}_s", f"{base}_pt")
                      or n.startswith((f"{base}_s_", f"{base}_pt_"))]
            if listed:
                return (max(listed), 1 if match.group(2) == "s" else 2, spec.sheet_name)
        return (max_order, 0, spec.sheet_name)

    specs.sort(key=sort_key)

    # ---- 10. Optional parameter-group filter ----
    if include_groups is not None:
        always_include_cfg: dict[str, list[str]] = settings.get(
            "always_include_with_groups", {}
        ) or {}
        specs = _filter_specs_by_groups(
            specs, db_contents, include_groups, always_include_cfg,
        )

    # ---- 11. Sheet names Excel accepts (at most 31 characters) ----
    for spec, name in zip(specs, fit_sheet_names([spec.sheet_name for spec in specs])):
        spec.sheet_name = name

    return specs


# Excel refuses (or repairs) a workbook with a sheet name longer than this.
MAX_SHEET_NAME = 31


def fit_sheet_names(names: list[str]) -> list[str]:
    """*names* with every name longer than 31 characters cut to 31, unique.

    A cut name that collides with a name already taken ends in ``~2``, ``~3``, ... instead.  Shorter names stay
    as they are.  The reader does not identify a parameter by its sheet name (the sheet's own definition row and
    column name it), so the cut needs no way back.
    """
    taken = {n for n in names if len(n) <= MAX_SHEET_NAME}
    out: list[str] = []
    for name in names:
        if len(name) > MAX_SHEET_NAME:
            fitted = name[:MAX_SHEET_NAME]
            n = 2
            while fitted in taken:
                suffix = f"~{n}"
                fitted = name[:MAX_SHEET_NAME - len(suffix)] + suffix
                n += 1
            taken.add(fitted)
            name = fitted
        out.append(name)
    return out


# The layouts whose writers write the markers of a null or empty value.
MARKER_LAYOUTS = ("constant", "periodic", "timeseries", "stochastic")


def assign_marker_homes(specs: list[SheetSpec], db_contents: DatabaseContents) -> None:
    """Give each (class, parameter) one home sheet for its null and empty values: the first of *specs* (in sheet
    order) of a :data:`MARKER_LAYOUTS` layout that lists the parameter for that class.  Such a value has no cells
    of its own, so it is written once, as a marker, on that sheet (``SheetSpec.marker_params``).

    Raises :class:`UnexportableValueError` for a null or empty value of a parameter that is on the workbook's sheets
    but on none of those layouts (a tier ladder), which the workbook could not carry.
    """
    from flextool.export_to_tabular.excel_writer._common import value_marker

    homes: dict[tuple[str, str], SheetSpec] = {}
    on_sheets: set[tuple[str, str]] = set()
    for spec in specs:
        for cls in spec.entity_classes:
            for pname in (*spec.pre_ea_params, *spec.parameter_names):
                on_sheets.add((cls, pname))
                if spec.layout in MARKER_LAYOUTS:
                    homes.setdefault((cls, pname), spec)
    for spec in specs:
        spec.marker_params = set()
    for pair, spec in homes.items():
        spec.marker_params.add(pair)
    for (cls, byname, pname, alt), value in db_contents.parameter_values.items():
        if (cls, pname) in on_sheets and (cls, pname) not in homes and value_marker(value) is not None:
            raise UnexportableValueError(
                f"The workbook cannot hold the {'null' if value is None else 'empty'} value of {cls} "
                f"{', '.join(map(str, byname))} {pname} in alternative {alt}: its sheet has no place for one.  "
                "Remove the value (or give it content) in the database and export again.")


def check_every_value_written(db_contents: DatabaseContents, include_groups: set[str] | None) -> None:
    """Raise :class:`UnexportableValueError` naming the values that no sheet writer wrote
    (``DatabaseContents.written_values``): a workbook without them would lose them on import without a word.

    Not missing: the values of the parameters that *include_groups* leaves out, and ``model.version`` (the data
    version is on the navigate sheet)."""
    def text(key: tuple) -> str:
        cls, byname, pname, alt = key
        value = db_contents.parameter_values[key]
        depth = map_depth(value)
        kind = value_type(value) if not depth or has_uniform_depth(value, depth) else "map with uneven branches"
        return f"{cls} {', '.join(map(str, byname))} {pname} in alternative {alt}" + (f" ({kind})" if kind else "")

    missing = [key for key in db_contents.parameter_values
               if key not in db_contents.written_values and (key[0], key[2]) != ("model", "version")
               and (include_groups is None or db_contents.param_to_group.get((key[0], key[2])) in include_groups)]
    if not missing:
        return
    if db_contents.version is not None and db_contents.version < FLEXTOOL_DB_VERSION:
        what_to_do = (f"The database is at data version {db_contents.version:g} and the sheets are for version "
                      f"{FLEXTOOL_DB_VERSION}: upgrade the database first (flextool-migrate-database), then export it.")
    else:
        what_to_do = ("The sheets take no value of this type for the parameter, or the parameter is not FlexTool's.  "
                      "Correct or remove the value in the database and export again.")
    raise UnexportableValueError(
        f"The workbook has no place for {len(missing)} value{'s' if len(missing) > 1 else ''} of the database, so it is "
        f"not written: {'; '.join(map(text, missing[:5]))}{' and more' if len(missing) > 5 else ''}.  {what_to_do}")


def _filter_specs_by_groups(
    specs: list[SheetSpec],
    db_contents: DatabaseContents,
    include_groups: set[str],
    always_include_with_groups: dict[str, list[str]],
) -> list[SheetSpec]:
    """Filter specs so only parameters belonging to *include_groups* survive.

    - Drops names from ``parameter_names`` and ``pre_ea_params`` whose
      ``(class, name)`` group (per ``db_contents.param_to_group``) is not
      in ``include_groups``.  For multi-class specs (merge / unpack), a
      column is kept if ANY class places it in an allowed group.
    - Drops any data-layout spec that ends up with no surviving columns,
      unless its sheet name is listed under a selected group in
      ``always_include_with_groups``.
    - Keeps ``navigate``, ``scenario``, ``alternative`` untouched.
    - Keeps ``link`` sheets only when every dimension class still owns a
      retained data sheet (or the link sheet itself is force-kept).
    """
    always_include: set[str] = set()
    for g in include_groups:
        for sheet_name in always_include_with_groups.get(g, []):
            always_include.add(sheet_name)

    def _allowed(class_names: list[str], param_name: str) -> bool:
        for c in class_names:
            g = db_contents.param_to_group.get((c, param_name))
            if g is not None and g in include_groups:
                return True
        return False

    data_layouts = {
        "constant", "periodic", "timeseries", "stochastic",
        "nested_periodic", "ladder",
    }
    structural_layouts = {"navigate", "scenario", "alternative"}

    # Pass 1: filter data-layout specs; defer link sheets to pass 2.
    kept: list[SheetSpec] = []
    deferred_links: list[SheetSpec] = []
    retained_classes: set[str] = set()

    for spec in specs:
        if spec.layout in structural_layouts:
            kept.append(spec)
            continue
        if spec.layout == "link":
            deferred_links.append(spec)
            continue
        if spec.layout in data_layouts:
            spec.parameter_names = [
                p for p in spec.parameter_names
                if _allowed(spec.entity_classes, p)
            ]
            spec.pre_ea_params = [
                p for p in spec.pre_ea_params
                if _allowed(spec.entity_classes, p)
            ]
            if (
                spec.parameter_names
                or spec.pre_ea_params
                or spec.sheet_name in always_include
            ):
                kept.append(spec)
                retained_classes.update(spec.entity_classes)
            continue
        # Unknown layouts: keep as-is (defensive).
        kept.append(spec)

    # Pass 2: link sheets are kept when:
    #   - the sheet is in always_include, or
    #   - the link's own entity class has parameter definitions in the
    #     schema AND those produced a retained data sheet (i.e. the
    #     class is in retained_classes), or
    #   - the link's own entity class has no parameter definitions at
    #     all (pure topology) AND every dimension class still has a
    #     retained data sheet.
    #
    # The first sub-rule is what drops e.g. ``connection_node`` when its
    # only schema parameters live in a non-selected group such as
    # ``constraint``.  The third covers pure relationships like
    # ``commodity_node`` and ``group_node`` — they survive while their
    # endpoint classes own data, and disappear together with the
    # endpoint when the endpoint's params are all filtered out.
    class_dims: dict[str, tuple] = {
        ec["name"]: ec["dimension_name_list"] for ec in db_contents.entity_classes
    }
    for spec in deferred_links:
        if spec.sheet_name in always_include:
            kept.append(spec)
            continue
        cls = spec.entity_classes[0] if spec.entity_classes else None
        if cls is None:
            continue
        has_own_params = bool(db_contents.parameter_definitions.get(cls))
        if has_own_params:
            if cls not in retained_classes:
                continue
        else:
            dims = class_dims.get(cls, ())
            if not dims or not all(d in retained_classes for d in dims):
                continue
        kept.append(spec)

    # Preserve the prior sort order from build_sheet_specs (specs was already
    # sorted before this filter ran).  Re-running the same key keeps it stable.
    return kept
