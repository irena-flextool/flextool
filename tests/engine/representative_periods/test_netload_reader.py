"""DB-reader tests for ``read_netload_inputs`` (invariant #3: build from schema).

Builds a minimal model on the shipped schema (``new_db``), then asserts the
reader returns the right aggregation units, VRE set (including the default
``upper_limit`` case — item (e)), demand series, profiles, and durations.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from spinedb_api import Array, Map

from flextool.representative_periods.netload_inputs import VreUnit, _print_unit_count_capacity_note, read_netload_inputs
from flextool.update_flextool.db_handle import open_database_mapping

from tests.db_utils import new_db

_KEYS = ["t01", "t02", "t03", "t04"]


@pytest.fixture
def netload_db(tmp_path: Path) -> str:
    """A minimal two-node model with a demand node and two VRE units.

    * ``n_load`` — a demand node (time-varying negative inflow).
    * ``n_vre``  — the VRE injection node.
    * ``wind``   — a VRE unit whose ``unit__node__profile`` sets NO
      ``profile_method`` (schema-default ``upper_limit`` → must read as VRE);
      investable (``invest_no_limit``), existing 3.0 units of virtual_unitsize 1.5
      (capacity 3 × 1.5 = 4.5).
    * ``solar``  — a VRE unit with an EXPLICIT ``profile_method == upper_limit``;
      non-investable (default ``not_allowed``), existing 2.0.
    * ``gas``    — a NON-VRE unit whose profile arc is ``profile_method ==
      fixed`` → must be EXCLUDED from the VRE set.
    """

    demand = Map(_KEYS, [-10.0, -40.0, -20.0, -30.0])
    wind_pf = Map(_KEYS, [0.2, 0.4, 0.6, 0.8])
    solar_pf = Map(_KEYS, [0.1, 0.5, 0.9, 0.3])
    gas_pf = Map(_KEYS, [1.0, 1.0, 1.0, 1.0])
    timeline = Map(_KEYS, [1.0, 1.0, 1.0, 1.0])

    return new_db(tmp_path / "netload.sqlite", alternatives=[["base", ""]],
                  entities=[
                      ["node", ["n_load"], None],
                      ["node", ["n_vre"], None],
                      ["profile", ["wind_profile"], None],
                      ["profile", ["solar_profile"], None],
                      ["profile", ["gas_profile"], None],
                      ["unit", ["wind"], None],
                      ["unit", ["solar"], None],
                      ["unit", ["gas"], None],
                      ["timeline", ["main"], None],
                      ["unit__outputNode", ["wind", "n_vre"], None],
                      ["unit__outputNode", ["solar", "n_vre"], None],
                      ["unit__outputNode", ["gas", "n_vre"], None],
                      ["unit__node__profile", ["wind", "n_vre", "wind_profile"], None],
                      ["unit__node__profile", ["solar", "n_vre", "solar_profile"], None],
                      ["unit__node__profile", ["gas", "n_vre", "gas_profile"], None],
                  ],
                  parameter_values=[
                      ["node", "n_load", "inflow", demand, "base"],
                      ["profile", "wind_profile", "profile", wind_pf, "base"],
                      ["profile", "solar_profile", "profile", solar_pf, "base"],
                      ["profile", "gas_profile", "profile", gas_pf, "base"],
                      ["timeline", "main", "timestep_duration", timeline, "base"],
                      # wind: NO profile_method (schema default upper_limit → VRE).
                      ["unit", "wind", "existing", 3.0, "base"],
                      ["unit", "wind", "virtual_unitsize", 1.5, "base"],
                      ["unit", "wind", "invest_method", "invest_no_limit", "base"],
                      # solar: explicit upper_limit, non-investable (default), existing.
                      [
                          "unit__node__profile",
                          ["solar", "n_vre", "solar_profile"],
                          "profile_method",
                          "upper_limit",
                          "base",
                      ],
                      ["unit", "solar", "existing", 2.0, "base"],
                      # gas: profile_method fixed → NOT VRE.
                      [
                          "unit__node__profile",
                          ["gas", "n_vre", "gas_profile"],
                          "profile_method",
                          "fixed",
                          "base",
                      ],
                  ])


def test_reader_node_granularity_fallback(netload_db: str):
    """No group flag exists yet → per-node granularity, each node its own unit."""
    with open_database_mapping(netload_db) as db:
        inputs = read_netload_inputs(db)

    assert inputs.granularity == "node"
    # Every node is its own aggregation unit (sorted).
    assert inputs.units_by_group == {
        "n_load": ["n_load"],
        "n_vre": ["n_vre"],
    }


def test_reader_vre_set_and_default_upper_limit(netload_db: str, capsys):
    """wind (default upper_limit) and solar (explicit) are VRE; gas is not.

    With virtual_unitsize, existing is the number of units: wind's capacity is 3 × 1.5 = 4.5.  solar has no
    virtual_unitsize, so its existing 2.0 is the capacity.  The reader names wind (virtual_unitsize ≠ 1) in a note.
    """
    with open_database_mapping(netload_db) as db:
        inputs = read_netload_inputs(db)
    notes = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("Note: net-load clustering")]
    assert len(notes) == 1, notes
    assert "wind (3 × 1.5 = 4.5 MW)" in notes[0]
    assert "solar" not in notes[0]

    assert set(inputs.vre) == {"wind", "solar"}  # gas (fixed) excluded

    wind = inputs.vre["wind"]
    assert wind.node == "n_vre"
    assert wind.profile == "wind_profile"
    assert wind.existing_cap == 4.5
    assert wind.unitsize == 1.5
    assert wind.investable is True  # invest_no_limit

    solar = inputs.vre["solar"]
    assert solar.node == "n_vre"
    assert solar.profile == "solar_profile"
    assert solar.existing_cap == 2.0
    assert solar.unitsize == 1.0  # virtual_unitsize unset → 1.0 placeholder
    assert solar.investable is False  # default not_allowed


def test_reader_demand_and_profiles(netload_db: str):
    with open_database_mapping(netload_db) as db:
        inputs = read_netload_inputs(db)

    # Demand: time-varying inflow on n_load, no scalar demand.
    assert inputs.demand_ts["n_load"] == [
        ("t01", -10.0),
        ("t02", -40.0),
        ("t03", -20.0),
        ("t04", -30.0),
    ]
    assert inputs.demand_scalar == {}

    # Profiles: all three time-varying series present (VRE + gas).
    assert set(inputs.profiles) == {"wind_profile", "solar_profile", "gas_profile"}
    assert inputs.profiles["wind_profile"] == [
        ("t01", 0.2),
        ("t02", 0.4),
        ("t03", 0.6),
        ("t04", 0.8),
    ]

    # Step durations from the single timeline.
    assert inputs.step_durations == {k: 1.0 for k in _KEYS}


def test_reader_end_to_end_builds_matrix(netload_db: str):
    """Reader output drives the pure builders without a shape error."""
    from flextool.representative_periods.netload import (
        build_group_capacities,
        build_netload_matrix,
        demand_match_default_caps,
    )

    with open_database_mapping(netload_db) as db:
        inputs = read_netload_inputs(db)

    default_caps = demand_match_default_caps(inputs, _KEYS)
    # Only the investable VRE unit (wind) is sized by the demand-match default.
    assert set(default_caps) == {"wind"}

    caps = build_group_capacities(inputs, default_caps, solved_caps=None)
    assert caps["solar"] == 2.0  # non-investable → existing
    assert caps["wind"] == default_caps["wind"]

    C, n_base, names = build_netload_matrix(inputs, caps, _KEYS, period_length=2)
    # 2 aggregation units (n_load, n_vre) × period_length 2 = 4 rows;
    # 4 timesteps / period_length 2 = 2 base periods.
    assert names == ["n_load", "n_vre"]
    assert n_base == 2
    assert C.shape == (4, 2)


def test_a_split_unit_gives_each_node_its_share(tmp_path: Path) -> None:
    """100 MW of wind, profile 0.5 and 1 at A only, with ``fixed_flow_share`` 0.6 at A and 0.4 at B: 30 and 60 MW at A, 20 and 40 at B.  Demands of 100 and 130 at A and of 100 and
    120 at B leave 70 and 80 MW in both steps, which is a series without a change: 0.  Demand matching: a MW gives 0.6 · 1.5 = 0.9 MWh at A and 0.6 at B, so for 230 and 220 MWh B asks for
    the most, 220 / 0.6 MW."""
    from flextool.representative_periods.netload import build_netload_matrix, demand_match_default_caps

    keys = ["t1", "t2"]
    nodes = [["node", [n]] for n in "AB"]
    arcs = [["unit__outputNode", ["wind", n]] for n in "AB"]
    url = new_db(tmp_path / "split.sqlite", alternatives=[["base", ""]],
                 entities=[*nodes, ["profile", ["p"]], ["unit", ["wind"]], ["timeline", ["main"]], *arcs, ["unit__node__profile", ["wind", "A", "p"]]],
                 parameter_values=[*(["node", n, "inflow", Map(keys, [-100.0, -mw]), "base"] for n, mw in (("A", 130.0), ("B", 120.0))), ["profile", "p", "profile", Map(keys, [0.5, 1.0]), "base"],
                                   ["timeline", "main", "timestep_duration", Map(keys, [1.0, 1.0]), "base"], ["unit", "wind", "existing", 100.0, "base"],
                                   *(["unit__outputNode", ["wind", n], "fixed_flow_share", share, "base"] for n, share in (("A", 0.6), ("B", 0.4)))])
    with open_database_mapping(url) as db:
        inputs = read_netload_inputs(db)
    wind = inputs.vre["wind"]
    assert (wind.share_at({"A"}), wind.share_at({"B"}), wind.share_at({"A", "B"})) == pytest.approx((0.6, 0.4, 1.0))
    matrix, _periods, names = build_netload_matrix(inputs, {"wind": 100.0}, keys, 1)
    assert names == ["A", "B"] and matrix.tolist() == [[0.0, 0.0], [0.0, 0.0]]
    investable = replace(inputs, vre={"wind": replace(wind, existing_cap=0.0, investable=True)})
    assert demand_match_default_caps(investable, keys) == {"wind": pytest.approx(220.0 / 0.6)}


def test_unit_count_note_skips_unset_virtual_unitsize(capsys):
    """A virtual_unitsize of 0 is unset (existing 5 is MW), so the note does not name the unit and does not divide."""
    _print_unit_count_capacity_note({"pv": VreUnit(node="n", profile="p", existing_cap=5.0, unitsize=0.0,
                                                   investable=False)})
    assert "Note: net-load clustering" not in capsys.readouterr().out


def test_reader_array_inflow_skipped(tmp_path, capsys):
    """An Array-typed inflow (keyless value list) is skipped, not crashed on.

    ``params_to_dict`` returns an ``Array`` as a bare list of values (no keys),
    which the downstream ``for key, value in ts`` unpack cannot consume. The
    reader must detect the non-``(key, value)`` shape and skip it with a warning.
    """

    url = new_db(tmp_path / "array_inflow.sqlite", alternatives=[["base", ""]],
                 entities=[
                     ["node", ["n_map"], None],
                     ["node", ["n_array"], None],
                 ],
                 parameter_values=[
                     # Map-typed inflow → normal (key, value) series.
                     ["node", "n_map", "inflow", Map(_KEYS, [-1.0, -2.0, -3.0, -4.0]), "base"],
                     # Array-typed inflow → keyless value list → must be skipped.
                     ["node", "n_array", "inflow", Array([-1.0, -2.0, -3.0, -4.0]), "base"],
                 ])

    with open_database_mapping(url) as db:
        inputs = read_netload_inputs(db)  # must not raise

    out = capsys.readouterr().out
    assert "Skipping the inflow of 'n_array': an Array" in out
    # The Map series survives; the Array node is absent from both maps.
    assert "n_map" in inputs.demand_ts
    assert "n_array" not in inputs.demand_ts
    assert "n_array" not in inputs.demand_scalar


# --- Group-granularity path (use_for_representative_periods flag) ---------


def _build_grouped_db(tmp_path: Path) -> str:
    """A four-node model with two flagged region groups.

    * ``r_north`` (flagged 'yes') → nodes {n_a, n_shared}.
    * ``r_south`` (flagged 'yes') → nodes {n_b, n_shared}.
    * ``r_off``   (flagged 'no')  → node  {n_c} — must NOT be used.

    ``n_shared`` belongs to both flagged groups, exercising the
    multi-membership warning + count-in-each behaviour. ``n_c`` (a member
    only of the un-flagged ``r_off``) and any un-grouped node must not
    appear as an aggregation unit under group granularity.
    """

    return new_db(tmp_path / "grouped.sqlite", alternatives=[["base", ""]],
                  entities=[
                      ["node", ["n_a"], None],
                      ["node", ["n_b"], None],
                      ["node", ["n_c"], None],
                      ["node", ["n_shared"], None],
                      ["group", ["r_north"], None],
                      ["group", ["r_south"], None],
                      ["group", ["r_off"], None],
                      ["group__node", ["r_north", "n_a"], None],
                      ["group__node", ["r_north", "n_shared"], None],
                      ["group__node", ["r_south", "n_b"], None],
                      ["group__node", ["r_south", "n_shared"], None],
                      ["group__node", ["r_off", "n_c"], None],
                  ],
                  parameter_values=[
                      ["group", "r_north", "use_for_representative_periods", "yes", "base"],
                      ["group", "r_south", "use_for_representative_periods", "yes", "base"],
                      ["group", "r_off", "use_for_representative_periods", "no", "base"],
                  ])


def test_reader_group_granularity(tmp_path: Path, capsys):
    """Flagged groups become aggregation units; 'no' groups are excluded, a
    shared node is counted in each flagged group and triggers a warning."""
    url = _build_grouped_db(tmp_path)
    with open_database_mapping(url) as db:
        inputs = read_netload_inputs(db)

    # (a) granularity flips to group.
    assert inputs.granularity == "group"

    # (c) the 'no' group r_off (and its lone member n_c) is not an agg unit.
    assert set(inputs.units_by_group) == {"r_north", "r_south"}

    # (b) n_shared counted in BOTH flagged groups; members sorted.
    assert inputs.units_by_group["r_north"] == ["n_a", "n_shared"]
    assert inputs.units_by_group["r_south"] == ["n_b", "n_shared"]

    # (b) multi-membership warning on stdout naming the shared node + groups.
    out = capsys.readouterr().out
    assert "n_shared" in out
    assert "r_north" in out and "r_south" in out
    assert "counted in each" in out


def test_reader_flag_present_but_all_no_falls_back(tmp_path: Path):
    """The flag is defined but no group carries 'yes' → per-node fallback."""

    url = new_db(tmp_path / "all_no.sqlite", alternatives=[["base", ""]],
                 entities=[
                     ["node", ["n_x"], None],
                     ["node", ["n_y"], None],
                     ["group", ["r_off"], None],
                     ["group__node", ["r_off", "n_x"], None],
                 ],
                 parameter_values=[
                     ["group", "r_off", "use_for_representative_periods", "no", "base"],
                 ])

    with open_database_mapping(url) as db:
        inputs = read_netload_inputs(db)

    # (d) no flagged group → per-node; every node is its own unit.
    assert inputs.granularity == "node"
    assert inputs.units_by_group == {"n_x": ["n_x"], "n_y": ["n_y"]}


def test_reader_flag_undefined_falls_back(tmp_path: Path):
    """A pre-v68 DB (flag definition absent) still falls back to per-node.

    Simulates the un-migrated schema window by removing the
    ``use_for_representative_periods`` parameter definition after building a
    current-schema DB: the reader's definition-probe must detect the genuine
    absence and use the per-node fallback without raising.
    """
    url = new_db(tmp_path / "no_flag_def.sqlite", alternatives=[["base", ""]],
                 entities=[["node", ["n_p"], None], ["node", ["n_q"], None]])

    with open_database_mapping(url) as db:
        # Remove the flag definition to emulate a pre-v68 database.
        pdef = db.get_parameter_definition_item(
            entity_class_name="group",
            name="use_for_representative_periods",
        )
        assert pdef, "flag definition must exist in the current schema"
        db.remove_items("parameter_definition", pdef["id"])
        db.commit_session("drop rp flag definition")

    with open_database_mapping(url) as db:
        # Definition gone → probe returns falsy → per-node, no raise.
        assert not db.get_parameter_definition_item(
            entity_class_name="group",
            name="use_for_representative_periods",
        )
        inputs = read_netload_inputs(db)

    assert inputs.granularity == "node"
    assert inputs.units_by_group == {"n_p": ["n_p"], "n_q": ["n_q"]}
