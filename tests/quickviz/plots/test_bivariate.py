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

	def test_colormap_needs_color_values(self, xy):
		with pytest.raises(ValueError, match="color_values"):
			scatter(*xy, color="viridis", show=False)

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


@pytest.fixture
def frame():
	rng = np.random.default_rng(1)
	n = 200
	return pd.DataFrame(
		{
			"income": rng.normal(50, 10, n),
			"loan": rng.normal(20, 5, n),
			"score": rng.normal(680, 50, n),
			"weight": rng.uniform(0.5, 2.0, n),
			"employment": rng.choice(["b", "a", "c"], n),
		}
	)


class TestScatterSize:
	def test_area_is_proportional_to_value(self):
		ax = draw(
			scatter,
			[0.0, 1.0],
			[0.0, 1.0],
			size_values=[1.0, 3.0],
			marker_size=10,
		)
		np.testing.assert_allclose(ax.collections[0].get_sizes(), [40 / 3, 40])

	def test_weights_are_shorthand_for_size_values(self):
		ax = draw(
			scatter, [0.0, 1.0], [0.0, 1.0], weights=[1.0, 3.0], marker_size=10
		)
		np.testing.assert_allclose(ax.collections[0].get_sizes(), [40 / 3, 40])

	def test_zero_is_invisible(self):
		ax = draw(scatter, [0.0, 1.0], [0.0, 1.0], size_values=[0.0, 2.0])
		assert ax.collections[0].get_sizes()[0] == 0

	def test_shared_size_max(self):
		ax = draw(
			scatter,
			[0.0],
			[0.0],
			size_values=[1.0],
			size_max=4.0,
			marker_size=10,
		)
		np.testing.assert_allclose(ax.collections[0].get_sizes(), [10.0])

	def test_size_legend(self, frame):
		ax = draw(
			scatter, frame["income"], frame["loan"], size_values=frame["weight"]
		)
		legend = ax.get_legend()
		assert legend.get_title().get_text() == "Weight"
		# Reference values stop at the largest weight (just under 2).
		labels = [t.get_text() for t in legend.get_texts()]
		assert labels == ["0.5", "1", "1.5"]

	def test_no_legend(self, frame):
		ax = draw(
			scatter,
			frame["income"],
			frame["loan"],
			size_values=frame["weight"],
			legend=False,
		)
		assert ax.get_legend() is None

	def test_weights_and_size_values_together(self, frame):
		with pytest.raises(ValueError, match="give only one"):
			scatter(
				frame["income"],
				frame["loan"],
				weights=frame["weight"],
				size_values=frame["weight"],
				show=False,
			)

	def test_negative_sizes(self):
		with pytest.raises(ValueError, match="non-negative"):
			scatter([0.0, 1.0], [0.0, 1.0], size_values=[-1.0, 1.0], show=False)


class TestScatterColor:
	def test_numbers_use_colormap_and_colorbar(self, frame):
		ax = draw(
			scatter, frame["income"], frame["loan"], color_values=frame["score"]
		)
		points = ax.collections[0]
		assert points.get_cmap().name == "viridis"
		np.testing.assert_allclose(points.get_array(), frame["score"])
		assert ax.figure.axes[1].get_ylabel() == "Score"
		assert ax.figure.axes[1].collections[0].get_alpha() in (None, 1)

	def test_numbers_with_chosen_colormap_and_limits(self, frame):
		ax = draw(
			scatter,
			frame["income"],
			frame["loan"],
			color_values=frame["score"],
			color="magma",
			vmin=600,
			vmax=800,
		)
		points = ax.collections[0]
		assert points.get_cmap().name == "magma"
		assert points.get_clim() == (600, 800)

	def test_numbers_need_a_colormap(self, frame):
		with pytest.raises(ValueError, match="need a colormap"):
			scatter(
				frame["income"],
				frame["loan"],
				color_values=frame["score"],
				color="red",
				show=False,
			)

	def test_no_colorbar(self, frame):
		ax = draw(
			scatter,
			frame["income"],
			frame["loan"],
			color_values=frame["score"],
			colorbar=False,
		)
		assert len(ax.figure.axes) == 1

	def test_categories_get_colors_and_legend(self, frame):
		from matplotlib.colors import to_rgba

		ax = draw(
			scatter,
			frame["income"],
			frame["loan"],
			color_values=frame["employment"],
		)
		legend = ax.get_legend()
		assert legend.get_title().get_text() == "Employment"
		assert [t.get_text() for t in legend.get_texts()] == ["a", "b", "c"]
		colors = ax.collections[0].get_facecolors()[:, :3]
		first = frame["employment"].iloc[0]
		expected = to_rgba(f"C{['a', 'b', 'c'].index(first)}")[:3]
		np.testing.assert_allclose(colors[0], expected)

	def test_color_and_size_together(self, frame):
		ax = draw(
			scatter,
			frame["income"],
			frame["loan"],
			size_values=frame["weight"],
			color_values=frame["employment"],
		)
		titles = [ax.get_legend().get_title().get_text()]
		titles += [artist.get_title().get_text() for artist in ax.artists]
		assert sorted(titles) == ["Employment", "Weight"]

	def test_numeric_color_and_size_together(self, frame):
		ax = draw(
			scatter,
			frame["income"],
			frame["loan"],
			size_values=frame["weight"],
			color_values=frame["score"],
			marker_size=10,
		)
		legend = ax.get_legend()
		assert legend.get_title().get_text() == "Weight"
		largest = legend.legend_handles[-1].get_markersize() ** 2
		expected = 40 * 1.5 / frame["weight"].max()
		assert largest == pytest.approx(expected)

	def test_rows_with_missing_color_are_dropped(self):
		ax = draw(scatter, [0.0, 1.0], [0.0, 1.0], color_values=[1.0, np.nan])
		assert len(ax.collections[0].get_offsets()) == 1

	def test_datetimes_are_not_colors(self, frame):
		times = pd.Series(
			pd.date_range("2024", periods=len(frame)), name="when"
		)
		with pytest.raises(TypeError, match="numbers or categories"):
			scatter(
				frame["income"], frame["loan"], color_values=times, show=False
			)
