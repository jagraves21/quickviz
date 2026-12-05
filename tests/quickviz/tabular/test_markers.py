from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
import pytest

from quickviz.tabular.markers import (
	add_figure_keys,
	point_encoding,
	scatter_options,
)


@pytest.fixture
def frame():
	return pd.DataFrame(
		{
			"score": [600.0, 700.0, 800.0, np.nan],
			"group": ["b", "a", "b", "c"],
			"weight": [1.0, 2.0, 4.0, 1.0],
		}
	)


class TestPointEncoding:
	def test_nothing_requested(self, frame):
		encoding = point_encoding(frame)
		assert not encoding.used

	def test_numeric_colors_get_whole_range(self, frame):
		encoding = point_encoding(frame, color_values="score")
		assert encoding.kind == "numeric"
		assert (encoding.vmin, encoding.vmax) == (600.0, 800.0)

	def test_categories_are_fixed_for_every_panel(self, frame):
		encoding = point_encoding(frame, color_values="group")
		assert list(encoding.colors_by.cat.categories) == ["a", "b", "c"]
		subset = encoding.colors_by.iloc[[0]]
		assert list(subset.cat.categories) == ["a", "b", "c"]

	def test_size_max_from_whole_column(self, frame):
		assert point_encoding(frame, size_values="weight").size_max == 4.0

	def test_weights_size_markers_without_size_values(self, frame):
		encoding = point_encoding(frame, weights="weight")
		assert encoding.sizes.name == "weight"

	def test_size_values_win_over_weights(self, frame):
		encoding = point_encoding(frame, size_values="score", weights="weight")
		assert encoding.sizes.name == "score"


class TestScatterOptions:
	def test_rows_and_shared_scales(self, frame):
		encoding = point_encoding(
			frame, color_values="score", size_values="weight"
		)
		options = scatter_options(encoding, [0, 2])
		assert options["color_values"].tolist() == [600.0, 800.0]
		assert options["size_max"] == 4.0
		assert (options["vmin"], options["vmax"]) == (600.0, 800.0)
		assert options["colorbar"] is False and options["legend"] is False


class TestAddFigureKeys:
	def test_colorbar_for_numbers(self, frame):
		fig, axes = plt.subplots(1, 2, layout="constrained")
		add_figure_keys(
			fig, axes, point_encoding(frame, color_values="score"), 4.0
		)
		assert len(fig.axes) == 3
		assert fig.axes[2].get_ylabel() == "Score"

	def test_legends_for_categories_and_sizes(self, frame):
		fig, axes = plt.subplots(1, 2, layout="constrained")
		encoding = point_encoding(
			frame, color_values="group", size_values="weight"
		)
		add_figure_keys(fig, axes, encoding, 4.0)
		titles = [legend.get_title().get_text() for legend in fig.legends]
		assert titles == ["Group", "Weight"]
