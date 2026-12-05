from matplotlib.colors import to_rgba
import numpy as np
import pandas as pd
import pytest

from quickviz.tabular.clusters import OVERALL_LABEL, clusters, with_overall


@pytest.fixture
def clustered():
	rng = np.random.default_rng(0)
	n = 300
	cluster = rng.choice([2, 0, 1], n)
	return pd.DataFrame(
		{
			"spend": rng.normal(cluster * 10, 1),
			"segment": np.where(cluster == 0, "retail", "business"),
			"cluster": cluster,
		}
	)


def draw(*args, **kwargs):
	result, fig, axes = clusters(*args, show=False, return_fig=True, **kwargs)
	assert result is None
	return fig, axes


def tick_texts(ax):
	return [t.get_text() for t in ax.get_xticklabels()]


class TestWithOverall:
	def test_overall_first_then_groups(self):
		values = pd.Series([1.0, 2.0, 3.0], name="v")
		groups = pd.Series(["b", "a", "b"], name="g")
		long_values, long_groups, long_weights = with_overall(values, groups)
		assert len(long_values) == 6
		assert list(long_groups.cat.categories) == [OVERALL_LABEL, "a", "b"]
		assert long_weights is None

	def test_without_overall(self):
		_, long_groups, _ = with_overall(
			pd.Series([1.0]), pd.Series(["a"]), include_overall=False
		)
		assert list(long_groups.cat.categories) == ["a"]


class TestClusters:
	def test_panels_skip_cluster_column(self, clustered):
		_, axes = draw(clustered, "cluster")
		assert [ax.get_title() for ax in axes] == ["Spend", "Segment"]

	def test_numeric_panel_has_overall_then_clusters(self, clustered):
		_, axes = draw(clustered, "cluster", ["spend"])
		assert tick_texts(axes[0]) == [OVERALL_LABEL, "0", "1", "2"]

	def test_overall_is_grey(self, clustered):
		_, axes = draw(clustered, "cluster", ["spend"], kind="box")
		assert axes[0].patches[0].get_edgecolor() == to_rgba("0.6")

	def test_categorical_panel_is_stacked_shares(self, clustered):
		_, axes = draw(clustered, "cluster", ["segment"])
		heights = np.array([p.get_height() for p in axes[0].patches]).reshape(
			2, 4
		)
		np.testing.assert_allclose(heights.sum(axis=0), 1.0)
		assert tick_texts(axes[0]) == [OVERALL_LABEL, "0", "1", "2"]

	def test_cluster_labels_as_array(self, clustered):
		labels = clustered.pop("cluster").to_numpy()
		_, axes = draw(clustered, labels, ["spend"])
		assert tick_texts(axes[0])[1:] == ["0", "1", "2"]

	def test_without_overall(self, clustered):
		_, axes = draw(clustered, "cluster", ["spend"], include_overall=False)
		assert tick_texts(axes[0]) == ["0", "1", "2"]

	def test_weights(self, clustered):
		_, axes = draw(
			clustered.assign(w=1.0), "cluster", weights="w", kind="box"
		)
		assert [ax.get_title() for ax in axes] == ["Spend", "Segment"]

	def test_bad_kind(self, clustered):
		with pytest.raises(ValueError, match="kind must be one of"):
			clusters(clustered, "cluster", kind="bar", show=False)

	def test_by_is_required(self, clustered):
		with pytest.raises(TypeError, match="by must be"):
			clusters(clustered, None, show=False)
