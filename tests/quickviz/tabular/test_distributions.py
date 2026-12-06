from matplotlib.colors import to_rgba
import numpy as np
import pandas as pd
import pytest

from quickviz.core.type_checks import is_list
from quickviz.tabular.distributions import (
	bar,
	box,
	distribution,
	distributions,
	hist,
	pareto,
	violin,
)


def draw(function, *args, **kwargs):
	"""Call a DataFrame-level plot without showing it; return (fig, axes)."""
	result, fig, axes = function(*args, show=False, return_fig=True, **kwargs)
	assert result is None
	return fig, axes


def titles(axes):
	return [ax.get_title() for ax in axes]


@pytest.fixture
def weighted_df(mixed_df):
	return mixed_df.assign(w=np.linspace(1.0, 2.0, len(mixed_df)))


class TestHist:
	def test_one_panel_per_numeric_column(self, mixed_df):
		_, axes = draw(hist, mixed_df)
		assert titles(axes) == ["Num", "Big int"]

	def test_weights_column_is_not_plotted(self, weighted_df):
		_, axes = draw(hist, weighted_df, weights="w")
		assert titles(axes) == ["Num", "Big int"]
		assert axes[0].get_ylabel() == "Weighted Count"

	def test_weights_as_array(self, mixed_df):
		_, axes = draw(
			hist, mixed_df, weights=np.full(len(mixed_df), 2.0), bins=4
		)
		assert sum(p.get_height() for p in axes[1].patches) == pytest.approx(
			400
		)

	def test_explicit_columns(self, mixed_df):
		_, axes = draw(hist, mixed_df, ["big_int"])
		assert titles(axes) == ["Big int"]

	def test_explicit_column_of_wrong_type(self, mixed_df):
		with pytest.raises(ValueError, match="hist plots numeric columns"):
			hist(mixed_df, ["num", "cat"], show=False)

	def test_column_types_override(self, mixed_df):
		_, axes = draw(hist, mixed_df, column_types={"small_int": "numeric"})
		assert "Small int" in titles(axes)

	def test_bins_and_density_are_passed_on(self, mixed_df):
		_, axes = draw(hist, mixed_df, ["big_int"], bins=7, density=True)
		assert len(axes[0].patches) == 7
		assert axes[0].get_ylabel() == "Density"

	def test_color_per_column(self, mixed_df):
		_, axes = draw(hist, mixed_df, color={"num": "red"})
		assert axes[0].patches[0].get_facecolor() == to_rgba("red")
		assert axes[1].patches[0].get_facecolor() == to_rgba("C0")

	def test_color_for_unplotted_column(self, mixed_df):
		with pytest.raises(KeyError, match="cat"):
			hist(mixed_df, color={"cat": "red"}, show=False)

	def test_value_axis_label_is_left_to_title(self, mixed_df):
		_, axes = draw(hist, mixed_df)
		assert [ax.get_xlabel() for ax in axes] == ["", ""]

	def test_inner_ylabels_blank(self, mixed_df):
		_, axes = draw(hist, mixed_df, ncols=1)
		assert [ax.get_ylabel() for ax in axes] == ["Count", "Count"]
		_, axes = draw(hist, mixed_df, ncols=2)
		assert [ax.get_ylabel() for ax in axes] == ["Count", ""]

	def test_separate_figures(self, mixed_df):
		figs, axes = draw(hist, mixed_df, grid=False)
		assert is_list(figs) and len(figs) == 2
		assert axes[1].figure is figs[1]

	def test_needs_a_dataframe(self):
		with pytest.raises(TypeError, match="df must be a pandas DataFrame"):
			hist([1, 2, 3], show=False)


class TestBar:
	def test_one_panel_per_categorical_column(self, mixed_df):
		_, axes = draw(bar, mixed_df)
		assert titles(axes) == ["Small int", "Cat", "Flag"]

	def test_options_are_passed_on(self, mixed_df):
		_, axes = draw(
			bar, mixed_df, ["cat"], top_n=2, dropna=True, normalize=True
		)
		assert len(axes[0].patches) == 2
		assert axes[0].get_ylabel() == "Proportion"

	def test_weights(self, weighted_df):
		_, axes = draw(bar, weighted_df, ["flag"], weights="w")
		total = sum(p.get_height() for p in axes[0].patches)
		assert total == pytest.approx(weighted_df["w"].sum())


class TestPareto:
	def test_panels_with_cumulative_line(self, mixed_df):
		fig, axes = draw(pareto, mixed_df, ["cat", "flag"])
		assert titles(axes) == ["Cat", "Flag"]
		assert len(fig.axes) == 4


class TestBoxAndViolin:
	@pytest.mark.parametrize("function", [box, violin])
	def test_one_panel_per_numeric_column(self, mixed_df, function):
		_, axes = draw(function, mixed_df)
		assert titles(axes) == ["Num", "Big int"]
		assert axes[0].get_ylabel() == ""

	@pytest.mark.parametrize("function", [box, violin])
	def test_by_column_name(self, mixed_df, function):
		_, axes = draw(function, mixed_df, by="small_int")
		labels = [label.get_text() for label in axes[0].get_xticklabels()]
		assert labels == ["0", "1", "2", "3", "4"]
		assert axes[0].get_xlabel() == "Small int"

	def test_by_numeric_column_name_is_not_plotted(self, mixed_df):
		_, axes = draw(
			box, mixed_df, by="big_int", column_types={"big_int": "numeric"}
		)
		assert titles(axes) == ["Num"]

	def test_by_array(self, mixed_df):
		groups = np.where(np.arange(len(mixed_df)) % 2 == 0, "even", "odd")
		_, axes = draw(box, mixed_df, ["num"], by=groups)
		assert [t.get_text() for t in axes[0].get_xticklabels()] == [
			"even",
			"odd",
		]

	def test_horizontal(self, mixed_df):
		_, axes = draw(violin, mixed_df, ["num"], orientation="horizontal")
		assert axes[0].get_xlabel() == ""

	def test_options_are_passed_on(self, mixed_df):
		_, axes = draw(box, mixed_df, ["num"], show_mean=True)
		assert any(line.get_marker() == "D" for line in axes[0].lines)


class TestDistributions:
	def test_numeric_and_categorical_columns(self, mixed_df):
		_, axes = draw(distributions, mixed_df)
		assert titles(axes) == ["Num", "Small int", "Big int", "Cat", "Flag"]

	def test_panel_type_follows_column_type(self, mixed_df):
		_, axes = draw(distributions, mixed_df, ["num", "cat"], bins=5)
		assert len(axes[0].patches) == 5
		assert [t.get_text() for t in axes[1].get_xticklabels()][
			-1
		] == "(missing)"

	def test_top_n(self, mixed_df):
		_, axes = draw(distributions, mixed_df, ["small_int"], top_n=2)
		assert len(axes[0].patches) == 2

	def test_datetime_column_by_name(self, mixed_df):
		with pytest.raises(ValueError, match="'when': 'datetime'"):
			distributions(mixed_df, ["when"], show=False)


class TestDistribution:
	def test_default_is_the_corner_layout(self, mixed_df):
		fig, axes = draw(distribution, mixed_df, "num")
		hist_ax, box_ax, violin_ax = axes
		assert hist_ax.get_title() == "Num"
		assert violin_ax.get_xlabel() == "Num"
		hist_position = hist_ax.get_position()
		assert box_ax.get_position().x0 > hist_position.x1 - 1e-6
		assert violin_ax.get_position().y1 < hist_position.y0 + 1e-6

	def test_corner_violin_shares_the_value_axis(self, mixed_df):
		_, (hist_ax, _, violin_ax) = draw(distribution, mixed_df, "num")
		hist_ax.set_xlim(-10, 10)
		assert violin_ax.get_xlim() == (-10, 10)

	def test_corner_box_starts_aligned_with_histogram(self, mixed_df):
		_, (hist_ax, box_ax, _) = draw(distribution, mixed_df, "num")
		assert box_ax.get_ylim() == pytest.approx(hist_ax.get_xlim())

	def test_corner_box_follows_zoom_both_ways(self, mixed_df):
		_, (hist_ax, box_ax, _) = draw(distribution, mixed_df, "num")
		hist_ax.set_xlim(-1, 1)
		assert box_ax.get_ylim() == (-1, 1)
		box_ax.set_ylim(-2, 2)
		assert hist_ax.get_xlim() == (-2, 2)

	def test_corner_horizontal_is_mirrored(self, mixed_df):
		_, (hist_ax, box_ax, violin_ax) = draw(
			distribution, mixed_df, "num", orientation="horizontal"
		)
		hist_ax.set_ylim(-3, 3)
		assert violin_ax.get_ylim() == (-3, 3)
		assert box_ax.get_xlim() == (-3, 3)
		assert box_ax.get_position().y1 < hist_ax.get_position().y0 + 1e-6

	def test_stacked_layout_shares_one_axis(self, mixed_df):
		_, axes = draw(distribution, mixed_df, "num", layout="stacked")
		axes[0].set_xlim(-10, 10)
		assert axes[1].get_xlim() == axes[2].get_xlim() == (-10, 10)
		assert axes[2].get_xlabel() == "Num"

	def test_stacked_horizontal(self, mixed_df):
		_, axes = draw(
			distribution,
			mixed_df,
			"num",
			layout="stacked",
			orientation="horizontal",
		)
		axes[0].set_ylim(-10, 10)
		assert axes[1].get_ylim() == axes[2].get_ylim() == (-10, 10)
		assert axes[2].get_ylabel() == "Num"

	def test_value_axis_is_labelled_once(self, mixed_df):
		_, (hist_ax, box_ax, violin_ax) = draw(distribution, mixed_df, "num")
		assert not any(
			t.get_visible() and t.get_text() for t in hist_ax.get_xticklabels()
		)
		assert [
			hist_ax.get_xlabel(),
			box_ax.get_xlabel(),
			box_ax.get_ylabel(),
		] == [
			"",
			"",
			"",
		]

	def test_categorical_column_is_a_pareto_chart(self, mixed_df):
		fig, axes = draw(distribution, mixed_df, "cat")
		assert len(axes) == 1
		assert len(fig.axes) == 2

	def test_categorical_horizontal(self, mixed_df):
		_, axes = draw(distribution, mixed_df, "cat", orientation="horizontal")
		assert axes[0].yaxis_inverted()

	def test_weights(self, weighted_df):
		_, axes = draw(distribution, weighted_df, "num", weights="w")
		assert axes[0].get_ylabel() == "Weighted Count"

	def test_unsupported_column(self, mixed_df):
		with pytest.raises(ValueError, match="'user_id': 'id'"):
			distribution(mixed_df, "user_id", show=False)

	def test_datetime_column(self, mixed_df):
		with pytest.raises(ValueError, match="'when': 'datetime'"):
			distribution(mixed_df, "when", show=False)

	def test_bad_layout(self, mixed_df):
		with pytest.raises(
			ValueError, match="layout must be one of 'corner', 'stacked'"
		):
			distribution(mixed_df, "num", layout="grid", show=False)

	def test_figsize(self, mixed_df):
		fig, _ = draw(distribution, mixed_df, "num", figsize=(4.0, 4.0))
		assert tuple(fig.get_size_inches()) == (4.0, 4.0)


class TestStyle:
	def test_per_call_style_reaches_every_panel(self, mixed_df):
		_, axes = draw(hist, mixed_df, style={"axes.titlesize": 20})
		assert [ax.title.get_fontsize() for ax in axes] == [20, 20]


class TestShowAndClose:
	def test_defaults_show_and_return_none(self, mixed_df, monkeypatch):
		from matplotlib import pyplot as plt

		calls = []
		monkeypatch.setattr(plt, "show", lambda: calls.append(True))
		assert hist(mixed_df) is None
		assert calls == [True]

	def test_close_every_separate_figure(self, mixed_df):
		from matplotlib import pyplot as plt

		_, figs, _ = hist(
			mixed_df, grid=False, show=False, close=True, return_fig=True
		)
		assert not any(plt.fignum_exists(fig.number) for fig in figs)


class TestIndexHandling:
	def test_shuffled_index_with_array_weights(self, shuffled_df):
		weights = np.arange(len(shuffled_df), dtype=float)
		_, axes = draw(bar, shuffled_df, ["flag"], weights=weights)
		total = sum(p.get_height() for p in axes[0].patches)
		assert total == pytest.approx(weights.sum())

	def test_series_by_in_other_order(self, shuffled_df):
		by = pd.Series(
			np.where(shuffled_df["flag"], "yes", "no"), index=shuffled_df.index
		)
		_, axes = draw(box, shuffled_df, ["num"], by=by.sort_index())
		assert [t.get_text() for t in axes[0].get_xticklabels()] == [
			"no",
			"yes",
		]


class TestColorBy:
	def test_grids_color_by_count_with_a_colormap(self, mixed_df):
		_, axes = draw(bar, mixed_df, ["flag"], color="viridis")
		heights = [p.get_height() for p in axes[0].patches]
		colors = [p.get_facecolor() for p in axes[0].patches]
		assert (colors[0] == colors[1]) == (heights[0] == heights[1])

	def test_grid_by_position(self, mixed_df):
		from matplotlib import colormaps

		_, axes = draw(
			hist,
			mixed_df,
			["num"],
			bins=5,
			color="viridis",
			color_by="position",
		)
		np.testing.assert_allclose(
			axes[0].patches[0].get_facecolor(), colormaps["viridis"](0.0)
		)

	def test_distributions_passes_color_by(self, mixed_df):
		from matplotlib import colormaps

		_, axes = draw(
			distributions,
			mixed_df,
			["num"],
			bins=5,
			color="viridis",
			color_by="position",
		)
		np.testing.assert_allclose(
			axes[0].patches[0].get_facecolor(), colormaps["viridis"](0.0)
		)

	def test_distribution_passes_color_by(self, mixed_df):
		from matplotlib import colormaps

		_, (hist_ax, _, _) = draw(
			distribution,
			mixed_df,
			"num",
			bins=5,
			color="viridis",
			color_by="position",
		)
		np.testing.assert_allclose(
			hist_ax.patches[0].get_facecolor(), colormaps["viridis"](0.0)
		)
