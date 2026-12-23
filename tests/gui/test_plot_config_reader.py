from __future__ import annotations

from textwrap import dedent

import pytest

from flextool._resources import package_data_path
from flextool.gui.plot_config_reader import (
    PlotGroup,
    parse_plot_config,
)

# After commit ``ec3c95af`` the YAML templates were moved into the
# ``flextool`` package (``flextool/schemas/``) and are reached
# via :mod:`importlib.resources`; the historical repo-root location is gone.
_DEFAULT_PLOTS = package_data_path("schemas/default_plots.yaml")


class TestParseDefaultPlots:
    """Integration tests using the real default_plots.yaml."""

    @pytest.fixture()
    def groups(self) -> list[PlotGroup]:
        assert _DEFAULT_PLOTS.is_file(), f"Missing {_DEFAULT_PLOTS}"
        return parse_plot_config(_DEFAULT_PLOTS).groups

    def test_has_ten_groups(self, groups):
        assert len(groups) >= 10

    def test_group_numbers_in_display_order(self, groups):
        """Groups keep their numbers; Storages (10, added in 4.8.0) is shown after Nodes (7)."""
        numbers = [g.number for g in groups]
        assert numbers == ["0", "1", "2", "3", "4", "5", "6", "7", "10", "8", "9"]

    def test_group_names(self, groups):
        assert groups[0].name == "Infeasibilities"
        assert groups[3].name == "Costs"
        assert groups[7].name == "Nodes"
        assert groups[8].name == "Storages"
        assert groups[-1].name == "Extras"

    def test_entry_0_0_has_variants_d_and_t(self, groups):
        entry = None
        for g in groups:
            for e in g.entries:
                if e.number == "0.0":
                    entry = e
                    break
        assert entry is not None, "Entry 0.0 not found"
        letters = {v.letter for v in entry.variants}
        assert "p" in letters
        assert "h" in letters

    def test_total_entry_count(self, groups):
        total = sum(len(g.entries) for g in groups)
        # Verify a reasonable number of entries exist (exact count varies with config changes)
        assert total >= 40

    def test_entry_5_0_has_variant_a(self, groups):
        """Entry 5.0 (CO2 total) has variant letter 'a'."""
        entry = None
        for g in groups:
            for e in g.entries:
                if e.number == "5.0":
                    entry = e
                    break
        assert entry is not None
        assert any(v.letter == "a" for v in entry.variants)


class TestHiddenEntriesWithoutMapDimensions:
    """Verify that entries without map_dimensions_for_plots are hidden."""

    def test_entries_without_map_are_hidden(self, tmp_path):
        yaml_content = dedent("""\
            plots:
              'Some result':
                group: 1
                order: 0
                has_map_d_e:
                  default:
                    map_dimensions_for_plots: [d_e, s_b]
              'Another result':
                group: 1
                order: 1
                no_map_d_e:
                  default:
                    xlabel: MWh
              'Nested with map':
                group: 2
                order: 0
                nested_has_map_dt_e:
                  default:
                    map_dimensions_for_plots: [dt_e, tt_l]
              'Nested without map':
                group: 2
                order: 1
                nested_no_map_dt_e:
                  default:
                    xlabel: MWh
        """)
        config_file = tmp_path / "test_plots.yaml"
        config_file.write_text(yaml_content)
        groups = parse_plot_config(config_file).groups

        all_numbers = set()
        for g in groups:
            for e in g.entries:
                all_numbers.add(e.number)

        assert "1.0" in all_numbers
        assert "1.1" not in all_numbers
        assert "2.0" in all_numbers
        assert "2.1" not in all_numbers


class TestShortNameEqualsFullName:
    """Test that short_name is not truncated (equals full_name)."""

    def test_short_name_equals_full_name(self, tmp_path):
        yaml_content = dedent("""\
            plots:
              'A very long plot name that would have been truncated before':
                group: 1
                order: 0
                result_key_d_e:
                  default:
                    map_dimensions_for_plots: [d_e, s_b]
        """)
        config_file = tmp_path / "test.yaml"
        config_file.write_text(yaml_content)
        groups = parse_plot_config(config_file).groups
        entry = groups[0].entries[0]
        assert entry.short_name == entry.full_name


class TestMissingFile:
    """Test behaviour with missing or invalid files."""

    def test_missing_file_returns_empty(self, tmp_path):
        result = parse_plot_config(tmp_path / "nonexistent.yaml").groups
        assert result == []

    def test_invalid_yaml_returns_empty(self, tmp_path):
        bad_file = tmp_path / "bad.yaml"
        bad_file.write_text(": : : invalid yaml [[[")
        result = parse_plot_config(bad_file).groups
        assert result == []

    def test_empty_plots_returns_empty(self, tmp_path):
        config_file = tmp_path / "empty.yaml"
        config_file.write_text("plots:\n")
        result = parse_plot_config(config_file).groups
        assert result == []


def test_a_group_number_of_a_user_comes_after_the_shipped_groups(tmp_path):
    """A user's own group number (not in the display order) is shown after the shipped groups, by number."""
    entries = "".join(f"  'e{n}':\n    group: {n}\n    order: 0\n    k{n}_d_e:\n      default:\n"
                      f"        map_dimensions_for_plots: [d_e, s_b]\n" for n in (12, 10, 11, 7))
    path = tmp_path / "plots.yaml"
    path.write_text("plots:\n" + entries, encoding="utf-8")
    assert [g.number for g in parse_plot_config(path).groups] == ["7", "10", "11", "12"]
