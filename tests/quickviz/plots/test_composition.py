import numpy as np
import pandas as pd
import pytest

from quickviz.plots.composition import cumulative, stacked_bar


def draw(plot, *args, **kwargs):
	_, _, ax = plot(*args, show=False, return_fig=True, **kwargs)
	return ax


@pytest.fixture
def grouped():
	values = pd.Series(["x", "x", "y", "y", "y", "z"], name="grade")
	groups = pd.Series(["g1", "g1", "g1", "g2", "g2", "g2"], name="cluster")
	return values, groups


class TestStackedBar:
	def test_bars_add_up_to_one(self, grouped):
		ax = draw(stacked_bar, *grouped)
		heights = np.array([p.get_height() for p in ax.patches]).reshape(3, 2)
		np.testing.assert_allclose(heights.sum(axis=0), [1.0, 1.0])
		assert [t.get_text() for t in ax.get_xticklabels()] == ["g1", "g2"]
		assert ax.get_ylim() == (0, 1)

	def test_legend_lists_categories(self, grouped):
		ax = draw(stacked_bar, *grouped)
		legend = ax.get_legend()
		assert [t.get_text() for t in legend.get_texts()] == ["y", "x", "z"]
		assert legend.get_title().get_text() == "Grade"

	def test_other_band_is_grey(self, grouped):
		from matplotlib.colors import to_rgba

		ax = draw(stacked_bar, *grouped, top_n=1)
		assert [t.get_text() for t in ax.get_legend().get_texts()] == [
			"y",
			"(other)",
		]
		assert ax.patches[-1].get_facecolor() == to_rgba("0.75")

	def test_horizontal(self, grouped):
		ax = draw(stacked_bar, *grouped, orientation="horizontal")
		assert ax.get_xlim() == (0, 1)
		assert ax.yaxis_inverted()
		assert ax.get_ylabel() == "Cluster"

	def test_weights(self):
		ax = draw(stacked_bar, ["x", "y"], ["g", "g"], weights=[3.0, 1.0])
		assert [p.get_height() for p in ax.patches] == [0.75, 0.25]

	def test_color_dict(self, grouped):
		from matplotlib.colors import to_rgba

		palette = {"x": "red", "y": "green", "z": "blue"}
		ax = draw(stacked_bar, *grouped, color=palette)
		colors = {
			c.get_label(): c.patches[0].get_facecolor() for c in ax.containers
		}
		assert colors == {k: to_rgba(v) for k, v in palette.items()}

	def test_no_legend(self, grouped):
		assert draw(stacked_bar, *grouped, legend=False).get_legend() is None


@pytest.fixture
def importances():
	return pd.Series([1.0, 5.0, 3.0, 1.0], index=["a", "b", "c", "d"])


class TestCumulative:
	def test_sorted_running_share(self, importances):
		ax = draw(cumulative, importances)
		np.testing.assert_allclose(
			ax.lines[0].get_ydata(), [0.5, 0.8, 0.9, 1.0]
		)
		assert [t.get_text() for t in ax.get_xticklabels()] == [
			"b",
			"c",
			"a",
			"d",
		]
		assert ax.get_ylabel() == "Cumulative Share"

	def test_keep_order_and_totals(self, importances):
		ax = draw(cumulative, importances, sort=None, normalize=False)
		np.testing.assert_allclose(ax.lines[0].get_ydata(), [1, 6, 9, 10])
		assert ax.get_ylabel() == "Cumulative Total"

	def test_already_cumulative(self):
		curve = pd.Series([0.2, 0.7, 1.0], name="coverage")
		ax = draw(cumulative, curve, accumulate=False, normalize=False)
		np.testing.assert_allclose(ax.lines[0].get_ydata(), [0.2, 0.7, 1.0])
		assert ax.get_ylabel() == "Coverage"

	def test_threshold_marks_first_item_reaching_it(self, importances):
		ax = draw(cumulative, importances, threshold=0.8)
		assert ax.texts[0].get_text().strip() == "2 of 4 reach 80%"
		assert len(ax.lines) == 3

	def test_highlight(self, importances):
		ax = draw(cumulative, importances, highlight=["c"])
		assert len(ax.collections) == 2
		assert len(ax.collections[1].get_offsets()) == 1

	def test_many_items_show_counts(self):
		ax = draw(
			cumulative,
			pd.Series(np.ones(50), index=[f"f{i}" for i in range(50)]),
		)
		np.testing.assert_array_equal(ax.lines[0].get_xdata(), np.arange(1, 51))
		assert not any(
			t.get_text().startswith("f") for t in ax.get_xticklabels()
		)
		assert ax.get_xlabel() == "Items"

	def test_zero_total(self):
		with pytest.raises(ValueError, match="sum to zero"):
			cumulative([0.0, 0.0], show=False)

	def test_bad_sort(self, importances):
		with pytest.raises(ValueError, match="sort must be one of"):
			cumulative(importances, sort="random", show=False)
