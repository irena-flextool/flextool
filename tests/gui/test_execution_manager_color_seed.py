"""Stage 5: ExecutionManager.add_jobs upfront input-DB color seeding hook.

Verifies the GUI-execution hook:

* an sqlite-source scenario batch (input DB exists on disk) seeds entity
  colors into the project ``plot_settings.yaml`` once;
* an xlsx-source batch (intermediate/<stem>.sqlite not yet created) is
  skipped without error (known limitation);
* the seeding is best-effort and never breaks job queuing.
"""

from __future__ import annotations

from pathlib import Path


from flextool.gui.data_models import ProjectSettings, ScenarioInfo
from flextool.gui.execution_manager import ExecutionManager
from flextool.update_flextool.db_handle import open_database_mapping


def _make_project(tmp_path: Path) -> Path:
    project = tmp_path / "project"
    for sub in ("input_sources", "intermediate"):
        (project / sub).mkdir(parents=True, exist_ok=True)
    # Minimal project plot_settings.yaml (so seeding writes the project copy).
    (project / "plot_settings.yaml").write_text(
        "scenarios:\n\nentities:\n  group:\n  unit:\n  connection:\n  node:\n",
        encoding="utf-8",
    )
    return project


def _build_input_db(path: Path, units: list[str]) -> None:
    url = "sqlite:///" + str(path)
    with open_database_mapping(url, create=True) as db:
        db.add_update_item("entity_class", name="unit")
        for u in units:
            db.add_update_item(
                "entity", entity_class_name="unit", name=u, entity_byname=(u,)
            )
        db.commit_session("color-seed hook test fixture")


def test_add_jobs_seeds_sqlite_source(tmp_path: Path) -> None:
    project = _make_project(tmp_path)
    db_path = project / "input_sources" / "in.sqlite"
    _build_input_db(db_path, ["coal_plant", "battery"])

    mgr = ExecutionManager(project_path=project, settings=ProjectSettings())
    jobs = mgr.add_jobs([
        ScenarioInfo(name="base", source_number=1, source_name="in.sqlite", source_path=db_path),
    ])
    assert len(jobs) == 1

    settings_text = (project / "plot_settings.yaml").read_text(encoding="utf-8")
    assert "coal_plant:" in settings_text
    assert "battery:" in settings_text


def test_add_jobs_skips_xlsx_intermediate_not_built(tmp_path: Path) -> None:
    project = _make_project(tmp_path)
    # xlsx source present, but intermediate/<stem>.sqlite NOT yet created.
    (project / "input_sources" / "data.xlsx").write_bytes(b"not a real xlsx")
    before = (project / "plot_settings.yaml").read_text(encoding="utf-8")

    mgr = ExecutionManager(project_path=project, settings=ProjectSettings())
    jobs = mgr.add_jobs([
        ScenarioInfo(name="base", source_number=1, source_name="data.xlsx",
                     source_path=project / "input_sources" / "data.xlsx"),
    ])
    # Job is still queued (best-effort: skipping the seed never blocks it).
    assert len(jobs) == 1
    after = (project / "plot_settings.yaml").read_text(encoding="utf-8")
    assert before == after


def test_a_batch_over_one_source_keeps_the_colors_of_another(tmp_path: Path) -> None:
    """Two sources: a.sqlite (coal_plant) and b.sqlite (ro_desal, a color the user picked).  A batch of a's scenario
    seeds from both sources (all the project's), so ro_desal keeps its color and place (before: pruned, as only the
    batch's database was read) and coal_plant is added with the first unit color nobody has (tab20[0])."""
    import yaml
    from matplotlib import colormaps
    from matplotlib.colors import to_hex

    project = _make_project(tmp_path)
    a = project / "input_sources" / "a.sqlite"
    b = project / "input_sources" / "b.sqlite"
    _build_input_db(a, ["coal_plant"])
    _build_input_db(b, ["ro_desal"])
    (project / "plot_settings.yaml").write_text(
        "scenarios:\n\nentities:\n  unit:\n    ro_desal: '#123456'\n", encoding="utf-8")

    mgr = ExecutionManager(project_path=project, settings=ProjectSettings())
    mgr.add_jobs([ScenarioInfo(name="base", source_number=1, source_name="a.sqlite", source_path=a)])

    units = yaml.safe_load((project / "plot_settings.yaml").read_text(encoding="utf-8"))["entities"]["unit"]
    assert units == {"ro_desal": "#123456", "coal_plant": to_hex(colormaps["tab20"].colors[0])}


def test_an_unconverted_workbook_source_prunes_nothing(tmp_path: Path) -> None:
    """A workbook source whose intermediate database does not exist yet: its entities cannot be read, so an entry
    no readable source has (only_in_workbook) stays."""
    import yaml

    project = _make_project(tmp_path)
    a = project / "input_sources" / "a.sqlite"
    _build_input_db(a, ["coal_plant"])
    (project / "input_sources" / "book.xlsx").write_bytes(b"not a real xlsx")
    (project / "plot_settings.yaml").write_text(
        "scenarios:\n\nentities:\n  unit:\n    only_in_workbook: '#123456'\n", encoding="utf-8")

    mgr = ExecutionManager(project_path=project, settings=ProjectSettings())
    mgr.add_jobs([ScenarioInfo(name="base", source_number=1, source_name="a.sqlite", source_path=a)])

    units = yaml.safe_load((project / "plot_settings.yaml").read_text(encoding="utf-8"))["entities"]["unit"]
    assert list(units) == ["only_in_workbook", "coal_plant"]
