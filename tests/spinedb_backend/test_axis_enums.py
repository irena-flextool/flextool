"""Tests for ``flextool.spinedb_backend._axis_enums``.

The module (sibling test ``test_axis_contract.py`` covers the
JSON shape) implements:

  * :func:`load_axis_contract` — parse the JSON.
  * :func:`build_axis_enums` — emit per-axis :class:`pl.Enum`.
  * :func:`cast_against_contract` — boundary cast helper.
  * :class:`FlexDataIntegrityError` — beginner-friendly cast failure.

These tests pin every behaviour above against the canonical contract
and a small DB fixture (``test_a_lot``).

Most vocabularies here are those of the whole database (an input with
every alternative and entity); ``base_scenario_enums`` is what a run
builds.  The databases are made from the JSON fixtures by the
``scenario_workdir`` factory (``tests/conftest.py``).
"""
from __future__ import annotations

import polars as pl
import pytest

from flextool.input_data import InputData, MapValue, load_input
from flextool.spinedb_backend._axis_enums import (
    AxisContract,
    AxisSpec,
    FlexDataIntegrityError,
    build_axis_enums,
    build_scenario_axis_enums,
    cast_against_contract,
    load_axis_contract,
)


# ---------------------------------------------------------------------------
# Module-scoped fixtures — one load, reused across tests.
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def contract() -> AxisContract:
    return load_axis_contract()


@pytest.fixture(scope="module")
def whole(scenario_workdir) -> InputData:
    """The input with every alternative and entity of test_a_lot's database."""
    return load_input(scenario_workdir("test_a_lot") / "tests.sqlite", alternatives="all")


def _names(data: InputData, entity_class: str) -> list[str]:
    return [byname[0] for byname in data.entities(entity_class)]


@pytest.fixture(scope="module")
def axis_enums(
    whole: InputData, contract: AxisContract,
) -> dict[str, pl.Enum]:
    return build_axis_enums(whole, contract)


# ---------------------------------------------------------------------------
# 1. load_axis_contract
# ---------------------------------------------------------------------------


def test_load_axis_contract_parses_and_returns_dataclass() -> None:
    """``load_axis_contract`` parses the canonical JSON, returns an
    :class:`AxisContract` instance with populated fields.

    The contract currently declares 17 axes; the assertion is
    written as ``>= 15`` so new axis additions don't churn the test.
    """
    c = load_axis_contract()
    assert isinstance(c, AxisContract)
    assert len(c.axes) >= 15, (
        f"contract should declare ≥15 axes; got {len(c.axes)}"
    )
    # Every axis is an AxisSpec with the required fields populated.
    for axis in c.axes:
        assert isinstance(axis, AxisSpec)
        assert axis.name
        assert axis.source_type in (
            "entity_class", "entity_class_union",
            "parameter_keys", "parameter_value_list", "synthetic",
        )
    # mixed_vocab + synthetic_allowlist + non_dim blocks are present.
    assert "confirmed" in c.mixed_vocab_columns
    assert c.synthetic_token_allowlist  # non-empty
    assert "method" in c.non_dim_columns.get("confirmed", [])


def test_column_to_axis_lookup(contract: AxisContract) -> None:
    """``column_to_axis`` resolves friendly column names + mixed-vocab
    columns to the right axis."""
    assert contract.column_to_axis("entity").name == "e"
    assert contract.column_to_axis("source").name == "e"
    assert contract.column_to_axis("sink").name == "e"
    assert contract.column_to_axis("node").name == "n"
    assert contract.column_to_axis("process").name == "p"
    assert contract.column_to_axis("period").name == "d"
    # Direct axis-name match.
    assert contract.column_to_axis("n").name == "n"
    assert contract.column_to_axis("cn").name == "constraint"
    assert contract.column_to_axis("bk").name == "block"
    # Non-dim columns are not mapped.
    assert contract.column_to_axis("method") is None
    assert contract.column_to_axis("value") is None
    assert contract.column_to_axis("scenario") is None
    # Unknown columns return None (no axis match).
    assert contract.column_to_axis("definitely_not_a_dim") is None


# ---------------------------------------------------------------------------
# 2. build_axis_enums — vocabulary sourcing
# ---------------------------------------------------------------------------


def test_build_axis_enums_entity_class(
    whole: InputData, axis_enums: dict[str, pl.Enum],
) -> None:
    """For ``n`` (node entity_class), the enum vocab matches
    entities of the class."""
    expected = set(_names(whole, "node"))
    actual = set(axis_enums["n"].categories.to_list())
    assert expected.issubset(actual), (
        f"node enum missing entities: {expected - actual}"
    )


def test_build_axis_enums_entity_class_union(
    whole: InputData, axis_enums: dict[str, pl.Enum],
) -> None:
    """For ``p`` (entity_class_union), the enum vocab is the union of
    the ``unit`` and ``connection`` entity classes."""
    units = set(_names(whole, "unit"))
    conns = set(_names(whole, "connection"))
    expected = units | conns
    actual = set(axis_enums["p"].categories.to_list())
    assert actual == expected, (
        f"process enum mismatch: missing={expected - actual}, "
        f"extra={actual - expected}"
    )


def test_build_axis_enums_parameter_keys_t(
    whole: InputData, axis_enums: dict[str, pl.Enum],
) -> None:
    """``t`` enum sources from the keys of
    ``timeline.timestep_duration`` map."""
    tokens = set(axis_enums["t"].categories.to_list())
    # test_a_lot has timeline ``y2020`` whose timestep_duration map has
    # keys ``t0001``, ``t0002``, ....
    assert "t0001" in tokens
    assert "t0002" in tokens
    # Cardinality matches the largest timestep set in the DB.
    expected_keys = {str(step) for stored in whole.values("timeline", "timestep_duration")
                     if isinstance(stored.value, MapValue) for step in stored.value.indexes}
    assert tokens == expected_keys


def test_build_axis_enums_parameter_keys_d(
    whole: InputData, axis_enums: dict[str, pl.Enum],
) -> None:
    """``d`` enum unions period keys from the four solve parameters
    (years_represented, realized_periods, invest_periods,
    realized_invest_periods)."""
    tokens = set(axis_enums["d"].categories.to_list())
    # test_a_lot has periods p2020..p2035.
    assert "p2020" in tokens
    assert "p2025" in tokens
    assert "p2030" in tokens
    assert "p2035" in tokens


def test_build_axis_enums_parameter_keys_i_runtime_depth(
    contract: AxisContract, scenario_workdir,
) -> None:
    """``i`` enum cardinality matches the runtime-discovered tier count
    of the ``commodity.price_ladder_*`` maps.  Uses the ``coal_ladder_annual``
    scenario (formerly ``work_commodity_ladder_annual``) which has a
    known 3-tier ladder so this gates the discovery logic instead of
    measuring "≥1"."""
    fixture = scenario_workdir("coal_ladder_annual")
    enums = build_axis_enums(load_input(fixture / "tests.sqlite", alternatives="all"), contract)
    i_vocab = enums["i"].categories.to_list()
    # coal_ladder_annual has a 3-tier ladder (keys "1", "2", "3").
    assert i_vocab == ["1", "2", "3"], (
        f"i axis vocab should be ['1','2','3']; got {i_vocab}"
    )


def test_build_axis_enums_synthetic(axis_enums: dict[str, pl.Enum]) -> None:
    """Synthetic axes use the contract's ``tokens`` field verbatim."""
    assert axis_enums["side"].categories.to_list() == ["sink", "source"]
    assert axis_enums["ud"].categories.to_list() == ["down", "up"]
    assert axis_enums["klass"].categories.to_list() == ["connection", "unit"]


def test_every_vocabulary_is_lexically_sorted(axis_enums: dict[str, pl.Enum]) -> None:
    """Category order = the polars Utf8 sort order, so an Enum run sorts axis labels as the Utf8 run does."""
    for name, enum in axis_enums.items():
        cats = enum.categories.to_list()
        assert cats == sorted(cats), name
        assert cats == pl.Series(cats, dtype=pl.Utf8).sort().to_list(), name


@pytest.fixture(scope="module")
def base_scenario_enums(test_db_url: str) -> dict[str, pl.Enum]:
    """The scenario-filtered vocabulary of the deterministic ``base`` scenario (what a run builds)."""
    return build_scenario_axis_enums(load_input(test_db_url, "base"))[0]


def test_group_axis_covers_flowgroup(test_db_url: str, base_scenario_enums: dict[str, pl.Enum]) -> None:
    """``g`` keys the flow-group families too, so it holds the flowGroup class names (v58 carve-out)."""
    of_scenario = load_input(test_db_url, "base")
    flow_groups, groups = set(_names(of_scenario, "flowGroup")), set(_names(of_scenario, "group"))
    assert flow_groups
    g = set(base_scenario_enums["g"].categories.to_list())
    assert flow_groups <= g
    assert groups <= g


def test_anchor_and_branch_axes_cover_periods(base_scenario_enums: dict[str, pl.Enum]) -> None:
    """``d_anchor`` (anchor periods) is the ``d`` vocabulary; ``branch`` covers every period, since the
    ``period__branch`` trunk self-rows put period labels in ``b`` also in a deterministic run."""
    d = base_scenario_enums["d"].categories.to_list()
    assert d
    assert base_scenario_enums["d_anchor"].categories.to_list() == d
    assert set(d) <= set(base_scenario_enums["branch"].categories.to_list())


def test_synthetic_allowlist_merged_into_branch(
    axis_enums: dict[str, pl.Enum],
) -> None:
    """The ``branch`` enum carries the schema-derived branch labels
    PLUS the ``eff`` / ``noEff`` synthetic allowlist tokens introduced
    by ``_co2_accumulators``.

    test_a_lot has no ``solve.stochastic_branches`` rows, so the only
    tokens in the branch enum are the allowlist entries.  The pin
    asserts that the allowlist is folded in regardless of whether the
    DB has stochastic data — the writer literally introduces these
    tokens and the enum must accept them.
    """
    tokens = axis_enums["branch"].categories.to_list()
    assert "eff" in tokens
    assert "noEff" in tokens


def test_build_axis_enums_parameter_value_list_branch(
    contract: AxisContract, axis_enums: dict[str, pl.Enum],
) -> None:
    """``branch`` axis sources from ``solve.stochastic_branches``
    scalar values per the contract.  On a fixture with no stochastic
    rows the enum equals only the allowlist.

    The shape — that the loader RAN ``parameter_value_list`` discovery
    against the contract — is gated by the existing
    :func:`test_synthetic_allowlist_merged_into_branch`; this test
    additionally pins the axis ``source_type`` so future contract
    edits can't silently swap to ``synthetic`` and lose DB-sourced
    branch labels.
    """
    branch_spec = contract.by_name("branch")
    assert branch_spec.source_type == "parameter_value_list"


# ---------------------------------------------------------------------------
# 3. cast_against_contract — happy path + miss handling
# ---------------------------------------------------------------------------


def test_cast_against_contract_happy_path(
    contract: AxisContract, axis_enums: dict[str, pl.Enum],
    whole: InputData,
) -> None:
    """A frame with ``n, p, d, t`` columns whose values are in the DB
    casts cleanly to Enum dtypes."""
    nodes = _names(whole, "node")[:2]
    units = _names(whole, "unit")[:2]
    frame = pl.DataFrame({
        "n": nodes,
        "p": units,
        "d": ["p2020", "p2025"],
        "t": ["t0001", "t0002"],
        "value": [1.0, 2.0],
    })
    out = cast_against_contract(
        frame, contract=contract, axis_enums=axis_enums,
    )
    assert out.schema["n"] == axis_enums["n"]
    assert out.schema["p"] == axis_enums["p"]
    assert out.schema["d"] == axis_enums["d"]
    assert out.schema["t"] == axis_enums["t"]
    # value column is untouched.
    assert out.schema["value"] == pl.Float64


def test_cast_against_contract_skips_non_dim_columns(
    contract: AxisContract, axis_enums: dict[str, pl.Enum],
) -> None:
    """Columns named ``method`` / ``value`` / ``scenario`` stay Utf8."""
    frame = pl.DataFrame({
        "method": ["m1", "m2"],
        "value": ["v1", "v2"],
        "scenario": ["s1", "s2"],
    })
    out = cast_against_contract(
        frame, contract=contract, axis_enums=axis_enums,
    )
    assert out.schema["method"] == pl.Utf8
    assert out.schema["value"] == pl.Utf8
    assert out.schema["scenario"] == pl.Utf8


def test_cast_against_contract_mixed_vocab(
    contract: AxisContract, axis_enums: dict[str, pl.Enum],
    whole: InputData,
) -> None:
    """``source`` and ``sink`` columns hold entity names (mixed
    node + process vocab) — cast against the ``e`` (entity union)
    enum, not against ``n`` or ``p``."""
    # source is a unit, sink is a node — both must be in the 'e' union.
    src = _names(whole, "unit")[0]
    snk = _names(whole, "node")[0]
    frame = pl.DataFrame({"source": [src], "sink": [snk], "v": [1.0]})
    out = cast_against_contract(
        frame, contract=contract, axis_enums=axis_enums,
    )
    assert out.schema["source"] == axis_enums["e"]
    assert out.schema["sink"] == axis_enums["e"]


def test_flex_data_integrity_error_message_format() -> None:
    """Snapshot the 4-paragraph rendering — every section header and
    every breadcrumb line is present."""
    err = FlexDataIntegrityError.from_cast_failure(
        axis_name="n",
        axis_friendly="node",
        bad_token="mystery_node",
        vocabulary_size=11,
        parameter="p_inflow",
        entity="north",
        map_index="t0001",
        scenario="test_a_lot",
    )
    msg = str(err)
    # Paragraph 1: opener with bad token + axis name.
    assert "Found an unknown node name 'mystery_node'" in msg
    # Paragraph 2: breadcrumb block.
    assert "Where it appeared:" in msg
    assert "p_inflow" in msg
    assert "north" in msg
    assert "t0001" in msg
    assert "test_a_lot" in msg
    # Paragraph 3: cardinality sentence.
    assert "11 nodes" in msg
    # Paragraph 4: the two next steps.
    assert "What to do:" in msg
    assert "Check node name 'mystery_node' for a typo against your DB." in msg
    assert "If 'mystery_node' is truly new, add it to the source DB under the node entity class." in msg
