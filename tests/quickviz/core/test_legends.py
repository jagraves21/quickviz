from matplotlib.colors import to_rgba
import numpy as np
import pandas as pd
import pytest

from quickviz.core.legends import (
	category_handles,
	category_palette,
	patch_handles,
	size_handles,
)


class TestCategoryPalette:
	def test_sorted_values_get_cycle_colors(self):
		categories, palette = category_palette(pd.Series(["b", "a", "b"]))
		assert categories == ["a", "b"]
		np.testing.assert_allclose(palette["b"], to_rgba("C1"))

	def test_categorical_keeps_all_categories_in_order(self):
		values = pd.Series(pd.Categorical(["hi"], categories=["lo", "hi"]))
		categories, palette = category_palette(values)
		assert categories == ["lo", "hi"]
		np.testing.assert_allclose(palette["hi"], to_rgba("C1"))

	def test_colormap(self):
		_, palette = category_palette(pd.Series([1, 2, 3]), "viridis")
		assert len({tuple(c) for c in palette.values()}) == 3


class TestCategoryHandles:
	def test_labels_and_colors(self):
		handles = category_handles(["a", None], {"a": "red", None: "blue"})
		assert [h.get_label() for h in handles] == ["a", "(missing)"]
		assert handles[0].get_color() == "red"


class TestPatchHandles:
	def test_labels_and_colors(self):
		handles = patch_handles(["a", 2], ["red", "blue"])
		assert [h.get_label() for h in handles] == ["a", "2"]
		assert handles[1].get_facecolor() == to_rgba("blue")


class TestSizeHandles:
	def test_round_values_up_to_max(self):
		handles, labels = size_handles(2.0, scale=10.0)
		assert labels == ["0.5", "1", "1.5", "2"]
		assert handles[-1].get_markersize() == pytest.approx(np.sqrt(20.0))

	def test_nothing_for_zero(self):
		assert size_handles(0.0, scale=10.0) == ([], [])
