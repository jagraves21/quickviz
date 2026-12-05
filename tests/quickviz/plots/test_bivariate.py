import numpy as np
import pandas as pd
import pytest

from quickviz.plots.bivariate import hexbin, line, scatter


def draw(plot, *args, **kwargs):
	"""Call a plot without showing it and return its axes."""
	_, _, ax = plot(*args, show=False, return_fig=True, **kwargs)
	return ax


@pytest.fixture
def xy():
	rng = np.random.default_rng(0)
	x = pd.Series(rng.normal(size=500), name="height_cm")
	y = pd.Series(2 * x + rng.normal(size=500), name="weight")
	return x, y


class TestScatter:
	def test_all_points_drawn(self, xy):
		ax = draw(scatter, *xy)
		assert len(ax.collections[0].get_offsets()) == 500
		assert not ax.texts

	def test_labels_from_names(self, xy):
		ax = draw(scatter, *xy)
		assert (ax.get_xlabel(), ax.get_ylabel()) == ("Height cm", "Weight")

	def test_missing_rows_are_dropped(self):
		ax = draw(scatter, [1.0, np.nan, 3.0], [1.0, 2.0, np.nan])
		assert len(ax.collections[0].get_offsets()) == 1

	def test_large_data_is_sampled_and_noted(self, xy):
		ax = draw(scatter, *xy, max_points=100)
		assert len(ax.collections[0].get_offsets()) == 100
		assert ax.texts[0].get_text() == "100 of 500 points"

	def test_sampling_can_be_disabled(self, xy):
		ax = draw(scatter, *xy, max_points=None)
		assert len(ax.collections[0].get_offsets()) == 500

	def test_sample_is_reproducible(self, xy):
		first = draw(scatter, *xy, max_points=50).collections[0].get_offsets()
		second = draw(scatter, *xy, max_points=50).collections[0].get_offsets()
		np.testing.assert_array_equal(first, second)

	def test_weights_scale_marker_area(self):
		ax = draw(
			scatter, [0.0, 1.0], [0.0, 1.0], weights=[1.0, 3.0], marker_size=10
		)
		np.testing.assert_allclose(ax.collections[0].get_sizes(), [5.0, 15.0])

	def test_color_by_value(self, xy):
		ax = draw(scatter, *xy, color="viridis", color_by_value=True)
		assert len(np.unique(ax.collections[0].get_facecolors(), axis=0)) > 1

	def test_single_color(self, xy):
		ax = draw(scatter, *xy, color="red")
		assert (
			len(np.unique(ax.collections[0].get_facecolors()[:, :3], axis=0))
			== 1
		)

	def test_length_mismatch(self):
		with pytest.raises(ValueError, match="y=2, x=3"):
			scatter([1, 2, 3], [1, 2], show=False)

	def test_no_complete_rows(self):
		with pytest.raises(ValueError, match="no rows"):
			scatter([np.nan], [1.0], show=False)


class TestHexbin:
	def test_counts_and_colorbar(self, xy):
		ax = draw(hexbin, *xy, gridsize=10)
		cells = ax.collections[0]
		assert cells.get_array().sum() == 500
		assert len(ax.figure.axes) == 2
		assert ax.figure.axes[1].get_ylabel() == "Count"

	def test_weights_are_summed(self, xy):
		ax = draw(hexbin, *xy, weights=np.full(500, 2.0), gridsize=10)
		assert ax.collections[0].get_array().sum() == pytest.approx(1000)
		assert ax.figure.axes[1].get_ylabel() == "Weighted count"

	def test_no_colorbar(self, xy):
		ax = draw(hexbin, *xy, colorbar=False)
		assert len(ax.figure.axes) == 1

	def test_needs_a_colormap(self, xy):
		with pytest.raises(ValueError, match="must be a colormap"):
			hexbin(*xy, color="red", show=False)

	def test_needs_numbers(self):
		with pytest.raises(TypeError, match="x must be numeric"):
			hexbin(["a", "b"], [1, 2], show=False)


class TestLine:
	def test_sorted_by_x(self):
		ax = draw(line, [3.0, 1.0, 2.0], [30.0, 10.0, 20.0])
		np.testing.assert_array_equal(ax.lines[0].get_xdata(), [1.0, 2.0, 3.0])
		np.testing.assert_array_equal(
			ax.lines[0].get_ydata(), [10.0, 20.0, 30.0]
		)

	def test_keep_order(self):
		ax = draw(line, [3.0, 1.0], [30.0, 10.0], sort_x=False)
		np.testing.assert_array_equal(ax.lines[0].get_xdata(), [3.0, 1.0])

	def test_marker_and_labels(self, xy):
		ax = draw(line, *xy, marker="o", xlabel="X")
		assert ax.lines[0].get_marker() == "o"
		assert (ax.get_xlabel(), ax.get_ylabel()) == ("X", "Weight")
