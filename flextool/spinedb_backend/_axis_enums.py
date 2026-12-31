"""Build axis enums from the canonical contract + the run's input.

It reads the contract at schemas/flextool_axis_contract.json, takes the
entity names and parameter-map keys of the axes from the run's
:class:`~flextool.input_data.InputData`, and emits a dict[str, pl.Enum]
keyed by axis name.

The cast helper :func:`cast_against_contract` validates frames at the
SpineDbReader emit boundary. On vocabulary
miss, it raises :class:`FlexDataIntegrityError` with a beginner-friendly
4-paragraph message that names the offending token, where it appeared,
and a short list of next-step suggestions.

The contract is the authoritative source of axis names + sources;
this module never invents an axis. Synthetic-token allowlist entries
declared in the contract are folded into the relevant axis enum so
literal tokens introduced by cascade writers (e.g. ``eff`` / ``noEff``
for the branch axis, ``default`` for the block axis) round-trip
without integrity errors.

Public API
----------

* :class:`AxisSpec` — one parsed axis row.
* :class:`AxisContract` — full parsed contract.
* :func:`load_axis_contract` — parse the JSON file.
* :func:`build_axis_enums` — emit ``{axis_name: pl.Enum}``.
* :func:`build_scenario_axis_enums` — the vocabulary + contract of a
  run's input (what ``FLEXTOOL_AXIS_ENUMS=1`` activates).
* :func:`cast_against_contract` — cast a frame's dim columns; raise
  :class:`FlexDataIntegrityError` on vocabulary miss.
* :class:`FlexDataIntegrityError` — beginner-friendly cast failure.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator

import polars as pl

from flextool.input_data import ArrayValue, InputData, MapValue


_DTYPE_BY_NAME: dict[str, pl.DataType] = {
    "Float64": pl.Float64,
    "Utf8": pl.Utf8,
    "Boolean": pl.Boolean,
}


# ---------------------------------------------------------------------------
# Contract path resolution
# ---------------------------------------------------------------------------


def _default_contract_path() -> Path:
    """Return the bundled ``flextool/schemas/flextool_axis_contract.json``.

    Resolved via :mod:`importlib.resources` so the lookup works in both
    editable and wheel installs.
    """
    from flextool._resources import package_data_path
    return package_data_path("schemas/flextool_axis_contract.json")


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AxisSpec:
    """One axis entry parsed from the contract.

    Mirrors the JSON shape directly — every field corresponds to a
    ``axes[i]`` key, with sensible empties when the key is absent.

    Attributes
    ----------
    name : str
        The short axis name (e.g. ``"n"``, ``"p"``, ``"branch"``).
    label : str
        Human-readable label (e.g. ``"node"``, ``"process"``).  Used in
        :class:`FlexDataIntegrityError` to render beginner messages.
    source_type : str
        One of ``"entity_class"``, ``"entity_class_union"``,
        ``"parameter_keys"``, ``"parameter_value_list"``, ``"synthetic"``.
    source : Any
        Raw ``source`` field from the contract.  Shape depends on
        ``source_type`` (see contract JSON schema).
    filter : str | None
        Free-text filter description.  Informational only — vocabulary
        construction does not apply scenario filters here (the Backend
        does that upstream).
    tokens : list[str] | None
        Hardcoded tokens for ``source_type == "synthetic"`` axes.
    column_synonyms : list[str]
        Column names that should be cast against this axis enum.  The
        axis ``name`` itself is always implicit.
    note : str | None
        Free-text note for human readers.
    """

    name: str
    label: str
    source_type: str
    source: Any
    filter: str | None
    tokens: list[str] | None
    column_synonyms: list[str]
    note: str | None


@dataclass(frozen=True)
class AxisContract:
    """The full parsed contract.

    Attributes
    ----------
    axes : tuple[AxisSpec, ...]
        All axis rows in declaration order.
    synthetic_token_allowlist : tuple[dict, ...]
        Raw entries from ``synthetic_token_allowlist`` — each is a
        ``{"axis": str, "tokens": list[str], ...}`` dict.  The
        ``build_axis_enums`` folds these into the right axis enum.
    mixed_vocab_columns : dict
        Raw ``mixed_vocab_columns`` block — ``{"confirmed": [...],
        "pending_audit": [...]}``.  Columns in ``confirmed`` are cast
        against the ``e`` (entity union) axis enum.
    non_dim_columns : dict
        Raw ``non_dim_columns`` block — ``{"confirmed": [...]}``.
        These columns are NOT cast (they hold data values, not
        dimension tokens).
    """

    axes: tuple[AxisSpec, ...]
    synthetic_token_allowlist: tuple[dict, ...]
    mixed_vocab_columns: dict
    non_dim_columns: dict
    parameter_value_dtypes: dict = field(default_factory=dict)

    def value_dtype_for(
        self, entity_class: str, parameter: str,
    ) -> pl.DataType:
        """Return the leaf polars dtype declared for a parameter's value
        column.  Falls back to the contract's ``default`` (``Float64``
        when the section is absent).

        The dtype names in the contract (``"Float64"``, ``"Utf8"``,
        ``"Boolean"``) are mapped here to polars types.  An unknown
        name in the contract raises ``ValueError`` — caller bug,
        not user data.
        """
        section = self.parameter_value_dtypes or {}
        overrides = section.get("overrides", {})
        name = overrides.get(f"{entity_class}.{parameter}")
        if name is None:
            name = section.get("default", "Float64")
        return _DTYPE_BY_NAME[name]

    def by_name(self, name: str) -> AxisSpec:
        """Look up an axis by its short name.

        Raises
        ------
        KeyError
            If *name* is not declared in the contract.
        """
        for axis in self.axes:
            if axis.name == name:
                return axis
        raise KeyError(
            f"axis {name!r} is not declared in the contract"
        )

    def column_to_axis(self, column_name: str) -> AxisSpec | None:
        """Map a column name to the axis whose enum should cast it.

        Resolution order:
        1. If *column_name* is in ``non_dim_columns.confirmed``, return
           ``None`` (the column is NOT a dim — leave its dtype alone).
        2. If *column_name* is in ``mixed_vocab_columns.confirmed``,
           return the ``e`` (entity union) axis.
        3. If a declared axis has *column_name* in its
           ``column_synonyms``, return that axis.
        4. If *column_name* matches an axis ``name`` directly, return
           that axis.
        5. Otherwise return ``None``.
        """
        if column_name in self.non_dim_columns.get("confirmed", []):
            return None
        if column_name in self.mixed_vocab_columns.get("confirmed", []):
            try:
                return self.by_name("e")
            except KeyError:
                return None
        for axis in self.axes:
            if column_name in axis.column_synonyms:
                return axis
        for axis in self.axes:
            if axis.name == column_name:
                return axis
        return None


# ---------------------------------------------------------------------------
# Contract loader
# ---------------------------------------------------------------------------


def load_axis_contract(path: Path | None = None) -> AxisContract:
    """Parse ``schemas/flextool_axis_contract.json`` into an :class:`AxisContract`.

    Parameters
    ----------
    path : Path | None
        Override the default contract path (used for testing).  When
        ``None``, defaults to ``<repo>/schemas/flextool_axis_contract.json``.

    Raises
    ------
    FileNotFoundError
        If *path* does not exist.
    json.JSONDecodeError
        If the file is not valid JSON.
    """
    if path is None:
        path = _default_contract_path()
    path = Path(path)
    with path.open() as fh:
        raw = json.load(fh)
    axes_list = []
    for row in raw.get("axes", []):
        axes_list.append(AxisSpec(
            name=row["name"],
            label=row.get("label", row["name"]),
            source_type=row["source_type"],
            source=row.get("source"),
            filter=row.get("filter"),
            tokens=row.get("tokens"),
            column_synonyms=list(row.get("column_synonyms", [])),
            note=row.get("note"),
        ))
    return AxisContract(
        axes=tuple(axes_list),
        synthetic_token_allowlist=tuple(
            raw.get("synthetic_token_allowlist", [])
        ),
        mixed_vocab_columns=dict(raw.get("mixed_vocab_columns", {})),
        non_dim_columns=dict(raw.get("non_dim_columns", {})),
        parameter_value_dtypes=dict(raw.get("parameter_value_dtypes", {})),
    )


# ---------------------------------------------------------------------------
# Vocabulary builders
# ---------------------------------------------------------------------------


def _dedup_keep_order(items: Iterable[str]) -> list[str]:
    """The *items* without duplicates, in first-occurrence order."""
    return list(dict.fromkeys(items))


def _entity_names(data: InputData, entity_class: str) -> list[str]:
    """The names of the active entities of *entity_class* (a class without dimensions)."""
    return [byname[0] for byname in data.entities(entity_class)]


def _allowlist_tokens_for(contract: AxisContract, axis_name: str) -> list[str]:
    """Return the synthetic-allowlist tokens for *axis_name*, in
    declaration order, deduplicated.
    """
    out: list[str] = []
    for entry in contract.synthetic_token_allowlist:
        if entry.get("axis") == axis_name:
            out.extend(entry.get("tokens", []))
    return _dedup_keep_order(out)


def _maps(data: InputData, entity_class: str, parameter: str) -> Iterator[tuple[str, MapValue]]:
    """``(entity, map)`` of the values of a parameter that are maps."""
    return ((stored.entity[0], stored.value) for stored in data.values(entity_class, parameter)
            if isinstance(stored.value, MapValue))


def _map_keys(data: InputData, entity_class: str, parameter: str) -> list[str]:
    """The top-level keys of the maps of a parameter, as text, in first-occurrence order without duplicates."""
    return _dedup_keep_order(str(key) for _, value in _maps(data, entity_class, parameter) for key in value.indexes)


def _array_entries(data: InputData, entity_class: str, parameter: str) -> list[str]:
    """The entries of the arrays of a parameter (``solve.realized_periods``), as :func:`_map_keys`."""
    return _dedup_keep_order(str(entry) for stored in data.values(entity_class, parameter)
                             if isinstance(stored.value, ArrayValue) for entry in stored.value.values)


def _scalars(data: InputData, entity_class: str, parameter: str) -> list[str]:
    """The scalar values of a parameter, as :func:`_map_keys`."""
    return _dedup_keep_order(str(stored.value) for stored in data.values(entity_class, parameter)
                             if stored.type in ("str", "float", "bool"))


def _is_filled_map(value: object) -> bool:
    return isinstance(value, MapValue) and value.size > 0


def _tier_level(ladder: MapValue) -> Iterator[str]:
    """The keys of the tier level of *ladder*: its own, or those of its child maps when one of these holds a map (they
    are the ladders of the periods)."""
    children = [child for child in ladder.values if _is_filled_map(child)]
    if any(_is_filled_map(leaf) for child in children for leaf in child.values):
        for child in children:
            yield from _tier_level(child)
    else:
        yield from map(str, ladder.indexes)


def _discover_tier_vocabulary(data: InputData, entity_class: str, parameter_prefix: str) -> list[str]:
    """The ``i`` (tier index) vocabulary: the distinct tier keys of the parameters of *entity_class* whose name starts
    with *parameter_prefix*, ascending when all are integers, else in first-occurrence order.

    A ``commodity.price_ladder_*`` map is ``tier → {price, quantity}`` or ``period → tier → {price, quantity}``: the
    tier keys sit at the level *immediately above the {price, quantity} leaves*, i.e. the level whose child maps hold
    no map with content.  An empty map inside a ladder gives nothing there, so it tells no level."""
    unique = _dedup_keep_order(tier for cls, name in data.definitions
                               if cls == entity_class and name.startswith(parameter_prefix)
                               for _, ladder in _maps(data, cls, name) if _is_filled_map(ladder)
                               for tier in _tier_level(ladder))
    try:
        return sorted(unique, key=int)
    except ValueError:
        return unique


def _discover_curve_line_vocabulary(data: InputData, entity_class: str, parameter: str) -> list[str]:
    """The ``seg`` (curve line) vocabulary: ``"0"`` .. ``"K"``, K = the largest number of points of one curve
    (a map over load shares) in *entity_class*.*parameter* (``unit.piecewise_linear_efficiency``), over every
    entity and every period of a curve per period.  ``"0"`` is the origin line, ``"k"`` segment k.  Empty when no
    entity has a curve."""
    def points(curve: MapValue) -> int:
        values = curve.values
        if values and all(isinstance(value, MapValue) for value in values):
            return max(map(points, values))
        return len(values)

    most = max((points(curve) for _, curve in _maps(data, entity_class, parameter)), default=0)
    return [str(k) for k in range(most + 1)] if most else []


def _collect_stochastic_branch_period_tokens(data: InputData) -> list[str]:
    """The names of the forecast-branch periods, ``"{period}_{branch}"``, from ``solve.stochastic_branches``
    (``period → branch → timestep → realized``); empty without stochastic branches.

    The cascade makes these labels (``_stochastic.py``) and puts them in the period column of many frames
    (``period__branch.csv``, ``period_in_use_set.csv``, ``nodeBalance_eq`` ...), so a non-strict cast against an
    Enum without them drops those rows silently.  They are

    * each (period, branch) pair of the map, and
    * each period of the declaring solve with each of its branch names: after the branching period the cascade
      extends the branches through the rest of the solve's periods, and ``period__branch.csv`` has the realized
      branches there too.  The periods of a solve without ``period_timeset`` are those of the fallback rules
      (:func:`~flextool.engine.input._timeline_rules.solve_period_timesets`).

    A name without rows costs nothing."""
    # Imported here: ``flextool.engine`` imports this module while it initialises.
    from flextool.engine.input._timeline_rules import solve_period_timesets, time_structure

    branches_of = list(_maps(data, "solve", "stochastic_branches"))
    if not branches_of:
        return []
    solve_periods = {solve: [str(period) for period in value.indexes]
                     for solve, value in _maps(data, "solve", "period_timeset")}
    structure = time_structure(data)
    out: list[str] = []
    for solve, periods in branches_of:
        pairs = [(str(period), str(branch)) for period, branches in zip(periods.indexes, periods.values, strict=True)
                 if isinstance(branches, MapValue) for branch in branches.indexes]
        out += [f"{period}_{branch}" for period, branch in pairs]
        if solve not in solve_periods:
            solve_periods[solve] = [period for period, _timeset in solve_period_timesets(solve, structure) or []]
        out += [f"{period}_{branch}" for period in solve_periods[solve] for _, branch in pairs]
    return _dedup_keep_order(out)


def _build_period_vocab(data: InputData, spec_source: dict) -> list[str]:
    """The ``d`` (period) vocabulary: the keys of the maps and the entries of the arrays of the contract's ``solve``
    parameters (``years_represented``, ``realized_periods``, ``invest_periods``, ``realized_invest_periods``), and the
    forecast-branch periods (:func:`_collect_stochastic_branch_period_tokens`)."""
    entity_class = spec_source.get("entity_class", "solve")
    out: list[str] = []
    for parameter in spec_source.get("parameters", []):
        out += _map_keys(data, entity_class, parameter) + _array_entries(data, entity_class, parameter)
    return _dedup_keep_order(out + _collect_stochastic_branch_period_tokens(data))


def _build_block_vocab(data: InputData, spec_source: dict) -> list[str]:
    """The ``block`` vocabulary (``axes/block.source`` of the contract: ``group.new_stepduration``).

    With ``key_kind`` ``values_plus_default`` the names of the entities that have a value, a map per period or one
    number; the ``default`` block comes from the allowlist (:func:`_allowlist_tokens_for`).  Otherwise the keys of the
    maps."""
    entity_class = spec_source.get("entity_class", "group")
    parameter = spec_source.get("parameter", "new_stepduration")
    if spec_source.get("key_kind") == "values_plus_default":
        return _dedup_keep_order(stored.entity[0] for stored in data.values(entity_class, parameter))
    return _map_keys(data, entity_class, parameter)


def _fixed_share_profiles(data: InputData, profiles: list[str]) -> list[str]:
    """The names of the *profiles* of units with a ``fixed_flow_share``, times the share."""
    from flextool.input_derivation._fixed_flow_share import PARAMETER, SIDES, shared_profile_names

    given = [{stored.entity: stored.value for stored in data.values(cls, PARAMETER)} for cls in SIDES.values()]
    return shared_profile_names(given, profiles)


def build_axis_enums(
    data: InputData,
    contract: AxisContract,
) -> dict[str, pl.Enum]:
    """Build the ``{axis_name: pl.Enum}`` mapping from *contract* + the input *data*, whose entities and values are
    taken as they are (:func:`build_scenario_axis_enums` gives it the input with the storages as nodes).

    For each axis in the contract:
      * ``entity_class`` — vocabulary = the active entities of the class
        (for ``f`` also the profiles times a ``fixed_flow_share``).
      * ``entity_class_union`` — union across the listed classes.
      * ``parameter_keys`` — vocabulary depends on the specific axis:
        - ``t``: keys of ``timeline.timestep_duration`` map.
        - ``d``: union of period keys/values across the four solve
          parameters (see :func:`_build_period_vocab`).
        - ``i``: the tier keys of the ``commodity.price_ladder_*``
          maps (see :func:`_discover_tier_vocabulary`).
        - ``seg``: ``"0"``...``"K"``, K = the most points of one
          ``unit.piecewise_linear_efficiency`` curve.
        - ``block``: the groups with a ``group.new_stepduration``.
        - ``d_anchor``: the ``d`` vocabulary (anchors are periods).
      * ``parameter_value_list`` — scalar values of the named parameter
        (e.g. ``solve.stochastic_branches`` for ``branch``; ``branch``
        also covers every ``d`` token, since ``period__branch.b`` holds
        period labels).
      * ``synthetic`` — use ``spec.tokens`` verbatim.

    Synthetic-allowlist tokens (e.g. ``eff``/``noEff`` for ``branch``,
    ``default`` for ``block``) are added to every axis's vocabulary.

    Every vocabulary is de-duplicated and lexically sorted (Python
    ``sorted``: code-point = UTF-8 byte order, the polars Utf8 sort
    order), so an Enum run orders periods, timesteps and entities —
    and so the LP — exactly as the production Utf8 run does.

    Returns
    -------
    dict[str, pl.Enum]
        Keyed by axis ``name``.  Every contract axis appears in the
        result; axes with empty vocabulary get an empty enum (still a
        valid Enum dtype, just with zero categories).
    """
    out: dict[str, list[str]] = {}
    for axis in contract.axes:
        vocab: list[str] = []
        st = axis.source_type
        src = axis.source
        spec_src = src if isinstance(src, dict) else {}
        if st == "entity_class":
            vocab = _entity_names(data, src)
            if axis.name == "f" and vocab:
                vocab = vocab + _fixed_share_profiles(data, vocab)
        elif st == "entity_class_union":
            vocab = [name for cls in src or [] for name in _entity_names(data, cls)]
        elif st == "parameter_keys":
            if axis.name == "t":
                vocab = _map_keys(
                    data,
                    spec_src.get("entity_class", "timeline"),
                    spec_src.get("parameter", "timestep_duration"),
                )
            elif axis.name == "d":
                vocab = _build_period_vocab(data, spec_src)
            elif axis.name == "i":
                vocab = _discover_tier_vocabulary(
                    data,
                    spec_src.get("entity_class", "commodity"),
                    spec_src.get("parameter_prefix", "price_ladder_"),
                )
            elif axis.name == "seg":
                vocab = _discover_curve_line_vocabulary(
                    data,
                    spec_src.get("entity_class", "unit"),
                    spec_src.get("parameter", "piecewise_linear_efficiency"),
                )
            elif axis.name == "block":
                vocab = _build_block_vocab(data, spec_src)
            elif axis.name == "d_anchor":
                # The ``d`` vocabulary, added after the loop.
                vocab = []
            elif "entity_class" in spec_src:
                # Generic fallback: union over listed parameters.
                params = [spec_src["parameter"]] if "parameter" in spec_src else spec_src.get("parameters") or []
                vocab = [key for name in params for key in _map_keys(data, spec_src["entity_class"], name)]
        elif st == "parameter_value_list":
            if "entity_class" in spec_src and "parameter" in spec_src:
                vocab = _scalars(data, spec_src["entity_class"], spec_src["parameter"])
        elif st == "synthetic":
            vocab = list(axis.tokens or [])
        # (An unknown source_type gives an empty vocabulary; the contract's schema validation prevents it.)

        # Merge synthetic-allowlist tokens.
        out[axis.name] = list(vocab) + _allowlist_tokens_for(contract, axis.name)
    # Period labels on the derived axes.  ``d_anchor`` holds the anchor period of a
    # ``period__branch`` row, so its vocabulary is the ``d`` vocabulary.  The cascade column
    # ``b`` (``branch`` axis) holds period labels too: the trunk self-rows ``(d, d)`` of
    # ``period__branch`` in every run, and the ``"{period}_{branch}"`` sibling periods of a
    # stochastic run (already in ``d``, see :func:`_build_period_vocab`), so ``branch``
    # covers every ``d`` token.
    if "d" in out:
        if "d_anchor" in out:
            out["d_anchor"] = out["d_anchor"] + out["d"]
        if "branch" in out:
            out["branch"] = out["branch"] + out["d"]
    # Lexical category order: polars sorts an Enum column by category order, the production
    # (Utf8) run sorts the same labels lexically.  Python ``sorted`` on str is code-point order
    # = UTF-8 byte order = the polars Utf8 sort, so every sort, "first" / "previous" pick and
    # LP column / row order of an Enum run matches the Utf8 run.
    return {name: pl.Enum(sorted(set(vocab))) for name, vocab in out.items()}


def build_scenario_axis_enums(data: InputData) -> tuple[dict[str, pl.Enum], AxisContract]:
    """Return the axis Enum vocabulary of a run and the contract it was built from.

    *data* is the run's input as the loader made it.  The vocabulary covers its active entities and parameter keys,
    with the storages as the engine models them (:func:`~flextool.engine.input._storage_step.with_storages`): a
    built-in storage's internal state node and flow connection are in it.  A run in axis-Enum mode
    sets both on its ``FlexDataProvider`` (``provider.axis_enums`` / ``provider.contract``); ``load_flextool`` and
    the cascade reader then cast every axis column to these Enums.
    """
    # Imported here: ``flextool.engine`` imports this module while it initialises.
    from flextool.engine.input._storage_step import with_storages
    from flextool.input_derivation._validators._value_types import validate_value_types

    contract = load_axis_contract()
    # As input_derivation.run: the value types first (a wrong type is its own input error, not a storage view one).
    validate_value_types(data)
    # (the input derivation that follows gives the storages' warnings)
    with_view, _view = with_storages(data)
    return build_axis_enums(with_view, contract), contract


# ---------------------------------------------------------------------------
# Cast helper + integrity error
# ---------------------------------------------------------------------------


_BANNER = "=" * 72


class FlexDataIntegrityError(ValueError):
    """A column carried a token not in its axis enum vocabulary.

    Raised by :func:`cast_against_contract` when a strict cast fails.
    The message is a 4-paragraph beginner-friendly explanation: what
    the unknown token is, where it appeared, the size of the declared
    vocabulary, and a short list of next steps.
    """

    @classmethod
    def from_cast_failure(
        cls,
        *,
        axis_name: str,
        axis_friendly: str,
        bad_token: str,
        vocabulary_size: int,
        parameter: str | None = None,
        entity: str | None = None,
        map_index: str | None = None,
        scenario: str | None = None,
    ) -> "FlexDataIntegrityError":
        """Render the canonical 4-paragraph error message.

        Parameters
        ----------
        axis_name : str
            Short axis name (e.g. ``"n"``) — used to build the
            ``axis_friendly`` plural in the third paragraph.
        axis_friendly : str
            Human-readable axis label (e.g. ``"node"``) — used in the
            opening line and the cardinality sentence.
        bad_token : str
            The token that wasn't in the enum vocabulary.
        vocabulary_size : int
            Number of declared tokens; rendered in the cardinality
            sentence (``"Your input database lists {N} nodes."``).
        parameter, entity, map_index, scenario : str | None
            Origin breadcrumbs.  Each becomes a line in the "Where it
            appeared" block; missing breadcrumbs are replaced with a
            ``(unknown)`` placeholder so the message shape stays
            stable.
        """
        # Plural: just append 's' — the axis labels in the contract are
        # all simple nouns (node, process, commodity, ...) that
        # pluralise cleanly.  If a future label breaks this rule, the
        # cast helper still raises the error correctly — only the
        # cardinality sentence reads slightly off.
        plural = axis_friendly + "s" if not axis_friendly.endswith("s") else axis_friendly

        where_lines = [
            f"  In parameter:    {parameter or '(unknown)'}",
            f"  On entity:       {entity or '(unknown)'}",
            f"  Inside a map at: key index {map_index or '(unknown)'}",
            f"  Active scenario: {scenario or '(unknown)'}",
        ]

        bullets = [
            f"  - Check {axis_friendly} name {bad_token!r} for a typo against your DB.",
            f"  - If {bad_token!r} is truly new, add it to the source DB under "
            f"the {axis_friendly} entity class.",
        ]

        para3_tail = (
            f' is not one of them. This token appeared while the cascade was '
            f'reading {parameter or "an input parameter"} and casting it to '
            f'the {axis_friendly} axis enum.'
        )

        msg = (
            f"\n{_BANNER}\n"
            f"Found an unknown {axis_friendly} name {bad_token!r} "
            f"in your input data.\n"
            f"\n"
            f"Where it appeared:\n"
            + "\n".join(where_lines) + "\n"
            f"\n"
            f"Your input database lists {vocabulary_size} {plural}. "
            f"{bad_token!r}{para3_tail}\n"
            f"\n"
            f"What to do:\n"
            + "\n".join(bullets) + "\n"
            f"{_BANNER}"
        )
        return cls(msg)


def cast_against_contract(
    frame: pl.DataFrame,
    *,
    contract: AxisContract,
    axis_enums: dict[str, pl.Enum],
    origin: dict | None = None,
) -> pl.DataFrame:
    """Cast every dim column of *frame* to its canonical enum dtype.

    For each column in ``frame.columns``:
      * If :meth:`AxisContract.column_to_axis` resolves it to an
        :class:`AxisSpec`, cast the column to ``axis_enums[axis.name]``
        with ``strict=True``.
      * On cast failure (a token not in the enum vocabulary), raise
        :class:`FlexDataIntegrityError` with the *origin* breadcrumbs
        threaded in.
      * If no axis maps the column, leave it alone.

    Parameters
    ----------
    frame : pl.DataFrame
        Eager frame to cast.  Returned unchanged if no dim columns are
        present.
    contract : AxisContract
        The canonical axis contract.
    axis_enums : dict[str, pl.Enum]
        Result of :func:`build_axis_enums`.
    origin : dict | None
        Optional breadcrumb dict — supported keys: ``parameter``,
        ``entity``, ``map_index``, ``scenario``.  Threaded into
        :meth:`FlexDataIntegrityError.from_cast_failure`.

    Returns
    -------
    pl.DataFrame
        The cast frame (or the original if no dim columns were
        present).
    """
    origin = dict(origin or {})
    cast_exprs = []
    cast_pairs: list[tuple[str, AxisSpec]] = []
    for col in frame.columns:
        axis = contract.column_to_axis(col)
        if axis is None:
            continue
        dtype = axis_enums.get(axis.name)
        if dtype is None:
            continue
        # Polars' numeric → Enum cast interprets the numeric value as a
        # POSITIONAL INDEX into the enum's categories — so a Float64 / Int
        # column whose name happens to match an axis synonym (e.g. a
        # Spine 1d_map[<constraint-like-key-name>] where the keys are
        # numeric durations) would silently get reinterpreted as
        # category-by-position.  That is a contract-axis bug, not a
        # vocabulary mismatch: numeric columns are never dim columns
        # under this contract.  Skip the cast.
        src_dtype = frame.schema[col]
        if src_dtype.is_numeric():
            continue
        cast_pairs.append((col, axis))
        cast_exprs.append(pl.col(col).cast(dtype, strict=True))

    if not cast_exprs:
        return frame

    try:
        return frame.with_columns(cast_exprs)
    except pl.exceptions.InvalidOperationError as exc:
        # Find which column / token failed.  Polars only reports the
        # column / value, not the axis — we walk the cast pairs ourself
        # and raise on the first miss.
        bad_axis: AxisSpec | None = None
        bad_token: str = "<unknown>"
        for col, axis in cast_pairs:
            dtype = axis_enums[axis.name]
            vocab = set(dtype.categories.to_list())
            values = frame[col].to_list()
            for v in values:
                if v is None:
                    continue
                if v not in vocab:
                    bad_axis = axis
                    bad_token = str(v)
                    break
            if bad_axis is not None:
                break

        if bad_axis is None:
            # Couldn't identify the offending value — re-raise with a
            # softer integrity error using the original exception text.
            raise FlexDataIntegrityError(
                f"polars rejected the dim-column cast: {exc}"
            ) from exc

        raise FlexDataIntegrityError.from_cast_failure(
            axis_name=bad_axis.name,
            axis_friendly=bad_axis.label,
            bad_token=bad_token,
            vocabulary_size=len(axis_enums[bad_axis.name].categories),
            parameter=origin.get("parameter"),
            entity=origin.get("entity"),
            map_index=origin.get("map_index"),
            scenario=origin.get("scenario"),
        ) from exc


__all__ = [
    "AxisSpec",
    "AxisContract",
    "load_axis_contract",
    "build_axis_enums",
    "cast_against_contract",
    "FlexDataIntegrityError",
]
