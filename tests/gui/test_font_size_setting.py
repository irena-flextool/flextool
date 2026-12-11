"""The UI font size setting: 9 pt until the user picks another, and a size the user saved is kept."""
from __future__ import annotations

from pathlib import Path

import yaml

from flextool.gui.data_models import GlobalSettings
from flextool.gui.settings_io import GLOBAL_SETTINGS_FILENAME, load_global_settings, save_global_settings


def test_a_new_installation_starts_at_9_pt(tmp_path: Path):
    assert GlobalSettings().font_size_pt == 9
    assert load_global_settings(tmp_path).font_size_pt == 9    # no projects.yaml yet


def test_a_projects_yaml_without_a_font_size_gives_9_pt(tmp_path: Path):
    (tmp_path / GLOBAL_SETTINGS_FILENAME).write_text(yaml.safe_dump({"theme": "light"}), encoding="utf-8")
    assert load_global_settings(tmp_path).font_size_pt == 9


def test_a_saved_font_size_is_kept(tmp_path: Path):
    save_global_settings(tmp_path, GlobalSettings(font_size_pt=10))
    assert load_global_settings(tmp_path).font_size_pt == 10
    save_global_settings(tmp_path, GlobalSettings(font_size_pt=8))
    assert load_global_settings(tmp_path).font_size_pt == 8
