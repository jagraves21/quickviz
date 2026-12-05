import numpy as np
import pandas as pd
import pytest

from quickviz.plots.comparison import grouped_bar, overlay_hist


def draw(plot, *args, **kwargs):
	_, _, ax = plot(*args, show=False, return_fig=True, **kwargs)
	return ax


@pytest.fixture
def numeric_samples():
	rng = np.random.default_rng(0)
	return {
		"train": pd.Series(rng.normal(size=400), name="age"),
		"test": pd.Series(rng.normal(1, 1, size=100), name="age"),
	}


class TestOverlayHist:
	def test_one_outline_and_fill_per_sample_on_shared_bins(
		self, numeric_samples
	):
		ax = draw(overlay_hist, numeric_samples, bins=10)
		assert len(ax.patches) == 4
		edges = [tuple(p.get_data().edges) for p in ax.patches]
		assert len(set(edges)) == 1

	def test_density_makes_sizes_comparable(self, numeric_samples):
		ax = draw(overlay_hist, numeric_samples, bins=10)
		for patch in ax.patches[1::2]:
			heights, edges = patch.get_data().values, patch.get_data().edges
			assert np.sum(heights * np.diff(edges)) == pytest.approx(1.0)
		assert ax.get_ylabel() == "Density"

	def test_counts(self, numeric_samples):
		ax = draw(overlay_hist, numeric_samples, bins=5, density=False)
		assert ax.patches[1].get_data().values.sum() == 400
		assert ax.get_ylabel() == "Count"

	def test_legend_and_shared_name(self, numeric_samples):
		ax = draw(overlay_hist, numeric_samples)
		assert [t.get_text() for t in ax.get_legend().get_texts()] == [
			"train",
			"test",
		]
		assert ax.get_xlabel() == "Age"

	def test_weights(self, numeric_samples):
		weights = {"train": np.full(400, 2.0), "test": np.ones(100)}
		ax = draw(overlay_hist, numeric_samples, weights=weights, density=False)
		assert ax.patches[1].get_data().values.sum() == pytest.approx(800)

	def test_weights_need_same_names(self, numeric_samples):
		with pytest.raises(ValueError, match="same names"):
			overlay_hist(
				numeric_samples, weights={"train": np.ones(400)}, show=False
			)

	def test_needs_a_dict(self):
		with pytest.raises(TypeError, match="dict"):
			overlay_hist([1.0, 2.0], show=False)

	def test_empty_sample(self):
		with pytest.raises(ValueError, match="'b'\\] is empty"):
			overlay_hist({"a": [1.0], "b": [np.nan]}, show=False)

	def test_no_legend(self, numeric_samples):
		assert (
			draw(overlay_hist, numeric_samples, legend=False).get_legend()
			is None
		)


@pytest.fixture
def category_samples():
	return {
		"train": pd.Series(["a", "a", "b", "c"], name="grade"),
		"test": pd.Series(["a", "b", "b", "d", None], name="grade"),
	}


class TestGroupedBar:
	def test_shares_per_sample(self, category_samples):
		ax = draw(grouped_bar, category_samples, dropna=True)
		labels = [t.get_text() for t in ax.get_xticklabels()]
		train = dict(
			zip(labels, [p.get_height() for p in ax.patches[:4]], strict=True)
		)
		assert train["a"] == pytest.approx(0.5)
		assert train["d"] == 0
		assert ax.get_ylabel() == "Share"

	def test_missing_is_a_category(self, category_samples):
		ax = draw(grouped_bar, category_samples)
		assert "(missing)" in [t.get_text() for t in ax.get_xticklabels()]

	def test_counts(self, category_samples):
		ax = draw(grouped_bar, category_samples, normalize=False, dropna=True)
		assert sum(p.get_height() for p in ax.patches[:4]) == 4

	def test_top_n_across_samples(self, category_samples):
		ax = draw(grouped_bar, category_samples, top_n=2, dropna=True)
		assert [t.get_text() for t in ax.get_xticklabels()] == ["a", "b"]

	def test_integers_in_value_order(self):
		ax = draw(
			grouped_bar, {"x": pd.Series([3, 1, 1]), "y": pd.Series([2, 3])}
		)
		assert [t.get_text() for t in ax.get_xticklabels()] == ["1", "2", "3"]
