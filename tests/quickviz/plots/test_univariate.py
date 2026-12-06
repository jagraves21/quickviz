from matplotlib import pyplot as plt
from matplotlib.colors import to_rgba
import numpy as np
import pandas as pd
import pytest

from quickviz.plots.univariate import bar, box, hist, pareto, violin


def draw(plot, *args, **kwargs):
	"""Call a plot without showing it and return its axes."""
	_, _, ax = plot(*args, show=False, return_fig=True, **kwargs)
	return ax


def tick_texts(labels):
	return [label.get_text() for label in labels]


@pytest.fixture
def numbers():
	return pd.Series(
		np.random.default_rng(0).normal(size=300), name="sale_price"
	)


class TestHist:
	def test_one_bar_per_bin(self, numbers):
		ax = draw(hist, numbers, bins=12)
		assert len(ax.patches) == 12
		assert sum(p.get_height() for p in ax.patches) == pytest.approx(300)

	def test_missing_values_are_ignored(self):
		ax = draw(hist, [1.0, 2.0, np.nan, 3.0], bins=3)
		assert sum(p.get_height() for p in ax.patches) == 3

	def test_weights(self, numbers):
		ax = draw(hist, numbers, weights=np.full(300, 2.0), bins=5)
		assert sum(p.get_height() for p in ax.patches) == pytest.approx(600)
		assert ax.get_ylabel() == "Weighted Count"

	def test_density_area_is_one(self, numbers):
		ax = draw(hist, numbers, density=True, bins=10)
		area = sum(p.get_height() * p.get_width() for p in ax.patches)
		assert area == pytest.approx(1.0)
		assert ax.get_ylabel() == "Density"

	def test_cumulative_label(self, numbers):
		ax = draw(hist, numbers, cumulative=True)
		assert ax.get_ylabel() == "Cumulative count"

	def test_horizontal_bars(self, numbers):
		ax = draw(hist, numbers, bins=5, orientation="horizontal")
		assert sum(p.get_width() for p in ax.patches) == pytest.approx(300)
		assert ax.get_xlabel() == "Count"
		assert ax.get_ylabel() == "Sale price"

	def test_default_labels_and_no_title(self, numbers):
		ax = draw(hist, numbers)
		assert ax.get_xlabel() == "Sale price"
		assert ax.get_ylabel() == "Count"
		assert ax.get_title() == ""

	def test_explicit_and_blank_labels(self, numbers):
		ax = draw(hist, numbers, title="Prices", xlabel="", ylabel="n")
		assert (ax.get_title(), ax.get_xlabel(), ax.get_ylabel()) == (
			"Prices",
			"",
			"n",
		)

	def test_array_input_has_no_label(self):
		ax = draw(hist, np.arange(10.0))
		assert ax.get_xlabel() == ""

	def test_single_color(self, numbers):
		ax = draw(hist, numbers, bins=3, color="red")
		assert all(p.get_facecolor() == to_rgba("red") for p in ax.patches)

	def test_colormap_colors_by_count(self):
		from matplotlib import colormaps

		ax = draw(hist, [0.0, 1.0, 1.0, 2.0, 2.0, 2.0], bins=3, color="viridis")
		viridis = colormaps["viridis"]
		colors = [p.get_facecolor() for p in ax.patches]
		np.testing.assert_allclose(colors[0], viridis(0.0))
		np.testing.assert_allclose(colors[2], viridis(1.0))

	def test_equal_counts_get_equal_colors(self):
		ax = draw(hist, [0.0, 0.0, 2.0, 2.0], bins=2, color="viridis")
		assert ax.patches[0].get_facecolor() == ax.patches[1].get_facecolor()

	def test_colormap_by_position(self):
		from matplotlib import colormaps

		ax = draw(
			hist,
			[0.0, 0.0, 2.0, 2.0],
			bins=2,
			color="viridis",
			color_by="position",
		)
		np.testing.assert_allclose(
			ax.patches[1].get_facecolor(), colormaps["viridis"](1.0)
		)

	def test_color_by_ignored_for_single_color(self, numbers):
		ax = draw(hist, numbers, bins=3, color="red", color_by="position")
		assert all(p.get_facecolor() == to_rgba("red") for p in ax.patches)

	def test_bad_color_by(self, numbers):
		with pytest.raises(ValueError, match="color_by must be one of"):
			hist(numbers, color="viridis", color_by="value", show=False)

	def test_outlines_only_with_few_bins(self, numbers):
		assert draw(hist, numbers, bins=10).patches[0].get_linewidth() == 0.5
		assert draw(hist, numbers, bins=60).patches[0].get_linewidth() == 0

	def test_draws_on_given_axes(self, numbers):
		_, ax = plt.subplots()
		hist(numbers, ax=ax)
		assert len(ax.patches) > 0

	def test_non_numeric_values(self):
		with pytest.raises(TypeError, match="values must be numeric"):
			hist(pd.Series(["a", "b"]), show=False)

	def test_empty_values(self):
		with pytest.raises(ValueError, match="empty"):
			hist([np.nan, np.nan], show=False)

	def test_bad_orientation(self, numbers):
		with pytest.raises(ValueError, match="orientation"):
			hist(numbers, orientation="sideways", show=False)

	def test_unknown_argument(self, numbers):
		with pytest.raises(TypeError, match="edge_color"):
			hist(numbers, edge_color="black", show=False)


@pytest.fixture
def grades():
	return pd.Series(["b", "a", "b", "c", "b", "a", None], name="grade")


class TestBar:
	def test_heights_sorted_by_count(self, grades):
		ax = draw(bar, grades)
		assert [p.get_height() for p in ax.patches] == [3, 2, 1, 1]
		assert tick_texts(ax.get_xticklabels()) == ["b", "a", "c", "(missing)"]

	def test_dropna(self, grades):
		ax = draw(bar, grades, dropna=True)
		assert "(missing)" not in tick_texts(ax.get_xticklabels())

	def test_sort_by_index(self, grades):
		ax = draw(bar, grades, sort="index", dropna=True)
		assert tick_texts(ax.get_xticklabels()) == ["a", "b", "c"]

	def test_categorical_order(self):
		values = pd.Series(
			pd.Categorical(["hi", "lo"], categories=["lo", "mid", "hi"])
		)
		ax = draw(bar, values, sort=None, weights=[1.0, 1.0])
		assert tick_texts(ax.get_xticklabels()) == ["lo", "mid", "hi"]

	def test_normalize(self, grades):
		ax = draw(bar, grades, normalize=True)
		assert sum(p.get_height() for p in ax.patches) == pytest.approx(1.0)
		assert ax.get_ylabel() == "Proportion"

	def test_weights(self):
		ax = draw(bar, ["x", "y", "x"], weights=[1.0, 10.0, 2.0])
		assert [p.get_height() for p in ax.patches] == [10.0, 3.0]
		assert ax.get_ylabel() == "Weighted Count"

	def test_rows_with_missing_weight_are_skipped(self):
		ax = draw(bar, ["x", "y"], weights=[1.0, np.nan])
		assert tick_texts(ax.get_xticklabels()) == ["x"]

	def test_top_n(self, grades):
		ax = draw(bar, grades, top_n=2)
		assert len(ax.patches) == 2

	def test_numbers_default_to_value_order(self):
		ax = draw(bar, pd.Series([3, 1, 1, 2, 2, 2]))
		assert tick_texts(ax.get_xticklabels()) == ["1", "2", "3"]

	def test_top_n_with_value_order_keeps_most_common(self):
		ax = draw(bar, pd.Series([3, 3, 1, 2, 2, 2]), top_n=2)
		assert tick_texts(ax.get_xticklabels()) == ["2", "3"]

	def test_horizontal_lists_first_category_on_top(self, grades):
		ax = draw(bar, grades, orientation="horizontal")
		assert ax.yaxis_inverted()
		assert tick_texts(ax.get_yticklabels())[0] == "b"
		assert ax.get_ylabel() == "Grade"

	def test_label_rotation_override(self, grades):
		ax = draw(bar, grades, label_rotation=90)
		assert ax.get_xticklabels()[0].get_rotation() == 90

	def test_colormap_colors_by_count(self, grades):
		ax = draw(bar, grades, color="viridis")
		colors = [p.get_facecolor() for p in ax.patches]
		assert colors[2] == colors[3]
		assert colors[0] != colors[1]

	def test_colormap_by_position(self, grades):
		ax = draw(bar, grades, color="viridis", color_by="position")
		assert len({p.get_facecolor() for p in ax.patches}) == 4

	def test_empty(self):
		with pytest.raises(ValueError, match="empty"):
			bar(pd.Series([], dtype=object), show=False)


class TestPareto:
	def test_bars_and_cumulative_line(self, grades):
		ax = draw(pareto, grades)
		twin = [other for other in ax.figure.axes if other is not ax][0]
		cumulative = twin.lines[0].get_ydata()
		assert cumulative[-1] == pytest.approx(100.0)
		assert np.all(np.diff(cumulative) >= 0)
		assert twin.get_ylabel() == "Cumulative %"

	def test_largest_first(self, grades):
		ax = draw(pareto, grades)
		heights = [p.get_height() for p in ax.patches]
		assert heights == sorted(heights, reverse=True)

	def test_top_n_stops_short_of_100(self, grades):
		ax = draw(pareto, grades, top_n=2)
		twin = [other for other in ax.figure.axes if other is not ax][0]
		assert twin.lines[0].get_ydata()[-1] == pytest.approx(100 * 5 / 7)

	def test_colormap_colors_by_count(self, grades):
		ax = draw(pareto, grades, color="viridis")
		colors = [p.get_facecolor() for p in ax.patches]
		assert colors[2] == colors[3]

	def test_horizontal_uses_top_axis(self, grades):
		ax = draw(pareto, grades, orientation="horizontal")
		twin = [other for other in ax.figure.axes if other is not ax][0]
		assert twin.get_xlabel() == "Cumulative %"


@pytest.fixture
def grouped():
	rng = np.random.default_rng(0)
	return pd.DataFrame(
		{
			"value": np.concatenate(
				[rng.normal(0, 1, 100), rng.normal(5, 1, 100)]
			),
			"group": ["low"] * 100 + ["high"] * 100,
		}
	)


def median_of_box(ax):
	"""y of the median line: the horizontal line as wide as the box."""
	for line in ax.lines:
		xs, ys = line.get_xdata(), line.get_ydata()
		if len(xs) == 2 and ys[0] == ys[1] and abs(xs[1] - xs[0] - 0.6) < 1e-9:
			return ys[0]
	raise AssertionError("no median line found")


class TestBox:
	def test_single_box_has_no_category_ticks(self, numbers):
		ax = draw(box, numbers)
		assert len(ax.patches) == 1
		assert list(ax.get_xticks()) == []
		assert ax.get_ylabel() == "Sale price"

	def test_one_box_per_group(self, grouped):
		ax = draw(box, grouped["value"], by=grouped["group"])
		assert len(ax.patches) == 2
		assert tick_texts(ax.get_xticklabels()) == ["high", "low"]
		assert ax.get_xlabel() == "Group"
		assert ax.get_ylabel() == "Value"

	def test_median_position(self):
		ax = draw(box, [1.0, 2.0, 3.0, 4.0, 100.0])
		assert median_of_box(ax) == pytest.approx(3.0)

	def test_weights_move_the_median(self):
		plain = draw(box, [1.0, 2.0, 3.0], show_fliers=False)
		weighted = draw(
			box, [1.0, 2.0, 3.0], weights=[1, 1, 50], show_fliers=False
		)
		assert median_of_box(weighted) > median_of_box(plain)

	def test_horizontal(self, grouped):
		ax = draw(
			box, grouped["value"], by=grouped["group"], orientation="horizontal"
		)
		assert tick_texts(ax.get_yticklabels()) == ["high", "low"]
		assert ax.yaxis_inverted()
		assert ax.get_xlabel() == "Value"

	def test_show_mean(self, numbers):
		ax = draw(box, numbers, show_mean=True)
		assert any(line.get_marker() == "D" for line in ax.lines)

	def test_colors_per_box(self, grouped):
		ax = draw(
			box, grouped["value"], by=grouped["group"], color=["red", "blue"]
		)
		assert ax.patches[0].get_edgecolor() == to_rgba("red")
		assert ax.patches[1].get_edgecolor() == to_rgba("blue")

	def test_rows_with_missing_group_are_dropped(self):
		ax = draw(box, [1.0, 2.0, 3.0], by=["a", None, "a"])
		assert tick_texts(ax.get_xticklabels()) == ["a"]

	def test_hide_fliers(self):
		ax = draw(box, [1.0, 2.0, 3.0, 100.0], show_fliers=False)
		assert not any(line.get_marker() == "o" for line in ax.lines)

	def test_unnamed_by_with_one_group_still_labels_it(self):
		ax = draw(box, [1.0, 2.0], by=["only", "only"])
		assert tick_texts(ax.get_xticklabels()) == ["only"]

	def test_by_all_missing(self):
		with pytest.raises(
			ValueError, match="no rows where both values and by"
		):
			box([1.0, 2.0], by=[None, None], show=False)

	def test_non_numeric(self):
		with pytest.raises(TypeError, match="values must be numeric"):
			box(["a", "b"], show=False)

	def test_by_length_must_match(self, numbers):
		with pytest.raises(ValueError, match="by=2, values=300"):
			box(numbers, by=["a", "b"], show=False)


class TestViolin:
	def test_single_violin(self, numbers):
		ax = draw(violin, numbers)
		assert len(ax.collections) >= 1
		assert list(ax.get_xticks()) == []

	def test_one_violin_per_group(self, grouped):
		ax = draw(violin, grouped["value"], by=grouped["group"])
		bodies = [
			c
			for c in ax.collections
			if c.get_paths() and len(c.get_paths()[0].vertices) > 10
		]
		assert len(bodies) == 2
		assert tick_texts(ax.get_xticklabels()) == ["high", "low"]

	def test_constant_group_is_a_line(self):
		ax = draw(violin, [1.0, 1.0, 2.0, 3.0], by=["flat", "flat", "x", "x"])
		flat_lines = [
			line for line in ax.lines if list(line.get_ydata()) == [1.0, 1.0]
		]
		assert len(flat_lines) == 1

	def test_all_groups_constant(self):
		ax = draw(violin, [1.0, 1.0])
		assert len(ax.lines) == 1

	def test_weighted_and_horizontal(self, grouped):
		ax = draw(
			violin,
			grouped["value"],
			by=grouped["group"],
			weights=np.ones(200),
			orientation="horizontal",
		)
		assert tick_texts(ax.get_yticklabels()) == ["high", "low"]
		assert ax.yaxis_inverted()
		assert ax.get_xlabel() == "Value"

	def test_summary_lines_can_be_hidden(self, numbers):
		with_lines = draw(violin, numbers)
		without = draw(violin, numbers, show_median=False, show_extrema=False)
		assert len(without.collections) < len(with_lines.collections)
