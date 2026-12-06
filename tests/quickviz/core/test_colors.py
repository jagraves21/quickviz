from matplotlib import colormaps
from matplotlib.colors import to_rgba
import numpy as np
import pytest

from quickviz.core.colors import (
	OTHER_COLOR,
	cycle_colors,
	resolve_bar_colors,
	resolve_category_colors,
	resolve_colormap,
	resolve_colors,
	resolve_column_colors,
	resolve_group_colors,
)


class TestResolveColormap:
	def test_name(self):
		assert resolve_colormap("viridis").name == "viridis"

	def test_object(self):
		cmap = colormaps["magma"]
		assert resolve_colormap(cmap) is cmap

	def test_color_name_that_is_also_a_colormap_is_a_color(self):
		assert resolve_colormap("gray") is None

	def test_plain_color(self):
		assert resolve_colormap("red") is None


class TestResolveColors:
	def test_shape(self):
		assert resolve_colors("red", 3).shape == (3, 4)
		assert resolve_colors("red", 0).shape == (0, 4)

	def test_default_is_first_cycle_color(self):
		np.testing.assert_allclose(resolve_colors(None, 2), [to_rgba("C0")] * 2)

	def test_single_color_is_repeated(self):
		np.testing.assert_allclose(
			resolve_colors("#ff0000", 2), [(1, 0, 0, 1)] * 2
		)

	def test_list_is_cycled(self):
		colors = resolve_colors(["red", "blue"], 3)
		np.testing.assert_allclose(colors[2], to_rgba("red"))

	def test_empty_list_is_rejected(self):
		with pytest.raises(ValueError, match="empty"):
			resolve_colors([], 2)

	def test_colormap_spreads_evenly(self):
		cmap = colormaps["viridis"]
		colors = resolve_colors("viridis", 3)
		np.testing.assert_allclose(colors[0], cmap(0.0))
		np.testing.assert_allclose(colors[-1], cmap(1.0))

	def test_colormap_single_item_uses_middle(self):
		np.testing.assert_allclose(
			resolve_colors("viridis", 1)[0], colormaps["viridis"](0.5)
		)

	def test_values_map_through_colormap(self):
		cmap = colormaps["viridis"]
		colors = resolve_colors("viridis", 3, values=[10, 20, 30])
		np.testing.assert_allclose(colors[1], cmap(0.5))

	def test_values_with_explicit_range(self):
		cmap = colormaps["viridis"]
		colors = resolve_colors("viridis", 1, values=[5], vmin=0, vmax=10)
		np.testing.assert_allclose(colors[0], cmap(0.5))

	def test_values_default_to_viridis(self):
		colors = resolve_colors(None, 2, values=[0, 1])
		np.testing.assert_allclose(colors[1], colormaps["viridis"](1.0))

	def test_values_need_a_colormap(self):
		with pytest.raises(ValueError, match="needs a colormap"):
			resolve_colors("red", 2, values=[0, 1])

	def test_values_length_is_checked(self):
		with pytest.raises(ValueError, match="length 1, expected 2"):
			resolve_colors("viridis", 2, values=[0])

	def test_garbage_is_rejected(self):
		with pytest.raises(ValueError, match="Not a color"):
			resolve_colors("not-a-color", 2)

	def test_negative_count(self):
		with pytest.raises(ValueError, match="non-negative"):
			resolve_colors("red", -1)


class TestResolveColumnColors:
	def test_single_spec_applies_to_all(self):
		assert resolve_column_colors("red", ["a", "b"]) == {
			"a": "red",
			"b": "red",
		}

	def test_dict_fills_missing_with_none(self):
		result = resolve_column_colors({"a": "viridis"}, ["a", "b"])
		assert result == {"a": "viridis", "b": None}

	def test_dict_with_unplotted_column(self):
		with pytest.raises(KeyError, match="'z'"):
			resolve_column_colors({"z": "red"}, ["a", "b"])


class TestGroupColors:
	def test_cycle_is_distinct(self):
		colors = cycle_colors(3)
		assert len({tuple(c) for c in colors}) == 3
		np.testing.assert_allclose(colors[1], to_rgba("C1"))

	def test_cycle_repeats_after_ten(self):
		colors = cycle_colors(11)
		np.testing.assert_allclose(colors[10], colors[0])

	def test_explicit_color(self):
		np.testing.assert_allclose(
			resolve_group_colors("red", 2)[1], to_rgba("red")
		)

	def test_other_is_grey(self):
		colors = resolve_category_colors(["a", "(other)", "b"])
		assert tuple(colors[1]) == to_rgba(OTHER_COLOR)
		np.testing.assert_allclose(colors[2], to_rgba("C1"))

	def test_dict_fixes_colors(self):
		colors = resolve_category_colors(
			["b", "(other)"], {"a": "red", "b": "blue"}
		)
		assert colors == [to_rgba("blue"), to_rgba(OTHER_COLOR)]

	def test_dict_can_color_other(self):
		colors = resolve_category_colors(["(other)"], {"(other)": "black"})
		assert colors == [to_rgba("black")]

	def test_dict_must_cover_every_label(self):
		with pytest.raises(ValueError, match=r"no entry for \['b'\]"):
			resolve_category_colors(["a", "b"], {"a": "red"})


class TestResolveBarColors:
	def test_colormap_by_count(self):
		colors = resolve_bar_colors("viridis", [1.0, 3.0, 2.0])
		np.testing.assert_allclose(colors[0], colormaps["viridis"](0.0))
		np.testing.assert_allclose(colors[1], colormaps["viridis"](1.0))

	def test_colormap_by_position(self):
		colors = resolve_bar_colors("viridis", [3.0, 1.0], color_by="position")
		np.testing.assert_allclose(colors[0], colormaps["viridis"](0.0))

	def test_single_color_ignores_color_by(self):
		colors = resolve_bar_colors("red", [1.0, 2.0])
		np.testing.assert_allclose(colors, [to_rgba("red")] * 2)

	def test_default_color(self):
		np.testing.assert_allclose(
			resolve_bar_colors(None, [1.0])[0], to_rgba("C0")
		)

	def test_bad_color_by(self):
		with pytest.raises(ValueError, match="color_by"):
			resolve_bar_colors("viridis", [1.0], color_by="height")
