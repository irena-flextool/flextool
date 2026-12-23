"""``flextool._yaml_file.load_yaml_file`` parses a YAML file once per version through libyaml and gives each caller
its own copy.  By hand: the bundled ``default_plots.yaml`` gives what ``yaml.safe_load`` gives; a file rewritten
with ``a: 2`` (another size, a later mtime) gives ``{'a': 2}``; a caller that changes its copy does not change the
next caller's."""
from __future__ import annotations

import os

import pytest
import yaml

from flextool._resources import package_data_path
from flextool._yaml_file import load_yaml_file


def test_the_bundled_plot_config_reads_as_safe_load_reads_it():
    path = package_data_path("schemas/default_plots.yaml")
    assert load_yaml_file(path) == yaml.safe_load(path.read_text(encoding="utf-8"))


def test_a_changed_file_is_read_again(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("a: 1\n", encoding="utf-8")
    assert load_yaml_file(path) == {"a": 1}
    path.write_text("a: 22\n", encoding="utf-8")
    os.utime(path, ns=(path.stat().st_atime_ns, path.stat().st_mtime_ns + 1_000_000))
    assert load_yaml_file(path) == {"a": 22}


def test_each_caller_gets_its_own_copy(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("plots: {x: {plot_name: X}}\n", encoding="utf-8")
    first = load_yaml_file(path)
    first["plots"]["x"]["plot_name"] = "changed"
    assert load_yaml_file(path) == {"plots": {"x": {"plot_name": "X"}}}


def test_errors_are_those_of_reading_and_parsing(tmp_path):
    with pytest.raises(OSError):
        load_yaml_file(tmp_path / "missing.yaml")
    bad = tmp_path / "bad.yaml"
    bad.write_text("a: [\n", encoding="utf-8")
    with pytest.raises(yaml.YAMLError):
        load_yaml_file(bad)
    empty = tmp_path / "empty.yaml"
    empty.write_text("", encoding="utf-8")
    assert load_yaml_file(empty) is None


def test_a_file_replaced_atomically_is_read_again_within_one_mtime(tmp_path):
    """A same-size file renamed over the read one with the same modification time (a write inside the clock's
    resolution) is a new file (its file id differs): ``{'a': 2}``, not the cached ``{'a': 1}``."""
    path = tmp_path / "c.yaml"
    path.write_text("a: 1\n", encoding="utf-8")
    assert load_yaml_file(path) == {"a": 1}
    stat = path.stat()
    replacement = tmp_path / "c.yaml.tmp"
    replacement.write_text("a: 2\n", encoding="utf-8")
    os.utime(replacement, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    os.replace(replacement, path)
    assert load_yaml_file(path) == {"a": 2}


def test_text_parses_as_safe_load_parses_it():
    from flextool._yaml_file import parse_yaml

    assert parse_yaml("a: [1, x]\nb:\n") == {"a": [1, "x"], "b": None}
    assert parse_yaml("") is None
    with pytest.raises(yaml.YAMLError):
        parse_yaml("a: [\n")
    with pytest.raises(yaml.YAMLError):
        parse_yaml("!!python/object:os.system {}\n")    # a safe loader: no Python objects
