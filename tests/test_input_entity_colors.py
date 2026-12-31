"""The seeding of the entity colors of the input sources (:mod:`flextool.scenario_comparison.input_entity_colors`).

``seed_input_entity_colors`` writes the names of the sources into a project ``plot_settings.yaml`` (existing entries and
their values stay), removes the entities that no source has when every source was read, changes nothing on a second run
and never writes the bundled package file.  How the names are read: ``tests/gui/test_input_facts.py``.
"""

from __future__ import annotations

from pathlib import Path

import yaml

from flextool.scenario_comparison.input_entity_colors import (
    RELEVANT_ENTITY_CLASSES,
    seed_input_entity_colors,
)

# A structured project plot_settings.yaml with one pre-existing user entry to
# prove additive / value-preserving behavior.
_SEED_FILE = """\
scenarios: {}

entities:
  nodeGroup: {}
  flowGroup:
    solar: "#F4B400"
  unit: {}
  connection: {}
  node: {}
"""


def _load(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def test_relevant_classes_match_schema_subsections():
    # The output buckets: group is split into nodeGroup/flowGroup; the rest
    # map 1:1 to top-level SpineDB classes (storage since data version 85).
    assert set(RELEVANT_ENTITY_CLASSES) == {
        "nodeGroup", "flowGroup", "unit", "connection", "node", "storage",
    }


# --------------------------------------------------------------------------
# seed_input_entity_colors
# --------------------------------------------------------------------------


def _project_with_settings(tmp_path: Path) -> Path:
    project = tmp_path / "project"
    project.mkdir()
    (project / "plot_settings.yaml").write_text(_SEED_FILE, encoding="utf-8")
    return project


def test_seed_adds_entities_additively(tmp_path):
    source = {
        "unit": ["coal_plant", "battery"],
        "connection": ["AC_link"],
        "node": ["elec_A"],
        "flowGroup": ["solar", "wind"],  # solar already present (flowGroup)
    }
    project = _project_with_settings(tmp_path)
    before = (project / "plot_settings.yaml").read_text(encoding="utf-8")

    changed = seed_input_entity_colors(project, [source])
    assert changed is True

    data = _load(project / "plot_settings.yaml")
    # Existing user entry preserved with its value.
    assert data["entities"]["flowGroup"]["solar"] == "#F4B400"
    # New names added under each class.
    assert "coal_plant" in data["entities"]["unit"]
    assert "battery" in data["entities"]["unit"]
    assert "AC_link" in data["entities"]["connection"]
    assert "elec_A" in data["entities"]["node"]
    assert "wind" in data["entities"]["flowGroup"]
    # solar (already present) NOT duplicated.
    assert list(data["entities"]["flowGroup"].keys()).count("solar") == 1
    # The file changed.
    assert before != (project / "plot_settings.yaml").read_text(encoding="utf-8")


def test_seed_prunes_entities_no_longer_in_db(tmp_path):
    """The sources are the full set: an entity of the file that none of them has is removed."""
    project = _project_with_settings(tmp_path)
    # A flowGroup entry that no source has.
    pf = project / "plot_settings.yaml"
    data = _load(pf)
    data["entities"]["flowGroup"]["stale_group"] = "#dddddd"
    pf.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")

    source = {"flowGroup": ["solar", "wind"], "unit": ["coal_plant"]}
    changed = seed_input_entity_colors(project, [source])
    assert changed is True

    after = _load(pf)
    grp = after["entities"]["flowGroup"]
    # stale_group pruned (in no source), solar kept, wind added.
    assert "stale_group" not in grp
    assert grp["solar"] == "#F4B400"
    assert "wind" in grp
    assert "coal_plant" in after["entities"]["unit"]


def test_seed_is_idempotent(tmp_path):
    source = {"unit": ["coal_plant"], "node": ["elec_A"], "flowGroup": ["wind"]}
    project = _project_with_settings(tmp_path)

    assert seed_input_entity_colors(project, [source]) is True
    first = (project / "plot_settings.yaml").read_text(encoding="utf-8")
    # Second run with the same names makes no change (byte-identical).
    assert seed_input_entity_colors(project, [source]) is False
    second = (project / "plot_settings.yaml").read_text(encoding="utf-8")
    assert first == second


def test_seed_unions_multiple_distinct_dbs(tmp_path):
    source_a = {"unit": ["u_a"]}
    source_b = {"unit": ["u_b"], "node": ["n_b"]}
    project = _project_with_settings(tmp_path)

    changed = seed_input_entity_colors(project, [source_a, source_b, source_a])
    assert changed is True
    after = (project / "plot_settings.yaml").read_text(encoding="utf-8")
    assert "u_a:" in after
    assert "u_b:" in after
    assert "n_b:" in after


def test_seed_writes_new_names_in_the_order_of_the_plots(tmp_path):
    """Units u10, U3 and u2, coal of two sources: coal, u2, U3, u10 (case ignored, 2 < 3 < 10; by text U3, coal, u10,
    u2).  solar is in the file already and keeps its place before the new flow groups."""
    source_a = {"unit": ["u10", "U3"], "flowGroup": ["solar", "f10", "f9"]}
    source_b = {"unit": ["u2", "coal"]}
    project = _project_with_settings(tmp_path)
    assert seed_input_entity_colors(project, [source_a, source_b])
    entities = _load(project / "plot_settings.yaml")["entities"]
    assert list(entities["unit"]) == ["coal", "u2", "U3", "u10"]
    assert list(entities["flowGroup"]) == ["solar", "f9", "f10"]


def test_a_source_that_was_not_read_prunes_nothing(tmp_path):
    """The names of the other source are added; ``solar``, which no source that was read has, stays."""
    project = _project_with_settings(tmp_path)
    before = (project / "plot_settings.yaml").read_text(encoding="utf-8")
    assert seed_input_entity_colors(project, [None]) is False
    assert (project / "plot_settings.yaml").read_text(encoding="utf-8") == before

    assert seed_input_entity_colors(project, [None, {"flowGroup": ["wind"]}]) is True
    assert list(_load(project / "plot_settings.yaml")["entities"]["flowGroup"]) == ["solar", "wind"]


def test_seed_never_writes_bundled_default(tmp_path):
    # A project with NO plot_settings.yaml resolves to the bundled default;
    # seeding must create + write the PROJECT copy, never the package file.
    from flextool.plot_outputs import color_template

    bundled = color_template._default_path()
    bundled_before = bundled.read_text(encoding="utf-8")

    project = tmp_path / "fresh_project"
    project.mkdir()
    assert not (project / "plot_settings.yaml").exists()

    source = {"unit": ["new_unit"]}
    changed = seed_input_entity_colors(project, [source])
    assert changed is True

    # Project copy created and contains the new entity.
    proj_file = project / "plot_settings.yaml"
    assert proj_file.is_file()
    assert "new_unit:" in proj_file.read_text(encoding="utf-8")
    # Bundled package file untouched.
    assert bundled.read_text(encoding="utf-8") == bundled_before


def test_seed_without_sources_returns_false(tmp_path):
    project = _project_with_settings(tmp_path)
    assert seed_input_entity_colors(project, []) is False


def test_seed_storage_defaults_never_equal_connection_defaults(tmp_path):
    """Storages and connections stack side by side in a dispatch plot: storages take the tab20b palette, the
    connections tab20, so no storage gets a connection's default color, whatever the counts (25 each wraps both
    palettes).  A color the user set stays."""
    from matplotlib import colormaps
    from matplotlib.colors import to_hex

    connections = [f"c{i:02d}" for i in range(25)]
    storages = [f"s{i:02d}" for i in range(25)]
    source = {"connection": connections, "storage": storages}
    project = _project_with_settings(tmp_path)
    pf = project / "plot_settings.yaml"
    data = _load(pf)
    data["entities"]["storage"] = {"s00": "#1f77b4"}  # the user's pick: tab20's first color, as c00's default
    pf.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")

    assert seed_input_entity_colors(project, [source]) is True

    after = _load(pf)["entities"]
    tab20 = [to_hex(c) for c in colormaps["tab20"].colors]
    tab20b = [to_hex(c) for c in colormaps["tab20b"].colors]
    # By hand: the names sorted, each takes the first color of its class's palette that the class has not used,
    # then the least used (the palette again from its start).  Connections: c00..c19 tab20[0..19], c20..c24
    # tab20[0..4].  Storages: s00 keeps the user's color (not in tab20b), so s01..s20 take tab20b[0..19] and
    # s21..s24 tab20b[0..3].
    assert after["connection"] == {name: tab20[i % 20] for i, name in enumerate(connections)}
    assert after["storage"]["s00"] == "#1f77b4"
    assert {k: v for k, v in after["storage"].items() if k != "s00"} == {
        name: tab20b[(i - 1) % 20] for i, name in enumerate(storages) if name != "s00"
    }
    assert not set(tab20) & set(tab20b)
