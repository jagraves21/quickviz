import numpy as np
import pandas as pd
import pytest

from quickviz.tabular.relationships import correlations, pairs


@pytest.fixture
def numeric_df():
	rng = np.random.default_rng(0)
	x = rng.normal(size=300)
	return pd.DataFrame(
		{
			"a": x,
			"b": 2 * x + rng.normal(size=300),
			"c": rng.normal(size=300),
			"d": rng.normal(size=300),
			"label": rng.choice(["p", "q"], size=300),
		}
	)


def draw_pairs(*args, **kwargs):
	_, fig, axes = pairs(*args, show=False, return_fig=True, **kwargs)
	return fig, axes


def diagonal_hist(fig, axes, i):
	"""The twin axes that holds the histogram in diagonal cell ``i``."""
	cell = axes[i, i]
	(twin,) = [
		ax
		for ax in fig.axes
		if ax is not cell
		and ax.get_position().bounds == cell.get_position().bounds
	]
	return twin


class TestPairs:
	def test_square_grid_of_numeric_columns(self, numeric_df):
		_, axes = draw_pairs(numeric_df)
		assert axes.shape == (4, 4)
		assert [ax.get_xlabel() for ax in axes[-1]] == ["A", "B", "C", "D"]

	def test_diagonal_histograms_and_off_diagonal_scatter(self, numeric_df):
		fig, axes = draw_pairs(numeric_df, ["a", "b"])
		assert len(diagonal_hist(fig, axes, 0).patches) > 0
		assert len(axes[0, 0].patches) == 0
		points = axes[1, 0].collections[0].get_offsets()
		np.testing.assert_allclose(points[:, 0], numeric_df["a"])
		np.testing.assert_allclose(points[:, 1], numeric_df["b"])

	def test_hexbin(self, numeric_df):
		fig, axes = draw_pairs(numeric_df, ["a", "b"], kind="hexbin")
		assert axes[0, 1].collections[0].get_array().sum() == 300
		assert len(fig.axes) == 6  # 4 cells + 2 diagonal twins

	def test_too_many_columns_are_cut_and_noted(self, numeric_df):
		fig, axes = draw_pairs(numeric_df, max_columns=2)
		assert axes.shape == (2, 2)
		assert "first 2 of 4 numeric columns" in fig.get_supxlabel()

	def test_explicit_columns_are_not_cut(self, numeric_df):
		_, axes = draw_pairs(numeric_df, ["a", "b", "c"], max_columns=2)
		assert axes.shape == (3, 3)

	def test_scatter_rows_are_sampled_and_noted(self, numeric_df):
		fig, axes = draw_pairs(numeric_df, ["a", "b"], max_points=50)
		assert len(axes[1, 0].collections[0].get_offsets()) == 50
		assert "50 of 300 rows" in fig.get_supxlabel()
		hist = diagonal_hist(fig, axes, 0)
		assert sum(p.get_height() for p in hist.patches) == 300

	def test_no_note_when_nothing_cut(self, numeric_df):
		fig, _ = draw_pairs(numeric_df, ["a", "b"])
		assert fig.get_supxlabel() == ""

	def test_every_row_labeled_on_left(self, numeric_df):
		_, axes = draw_pairs(numeric_df, ["a", "b", "c"])
		assert [ax.get_ylabel() for ax in axes[:, 0]] == ["A", "B", "C"]
		assert all(ax.yaxis.get_label_position() == "left" for ax in axes[:, 0])
		assert [ax.get_ylabel() for ax in axes[:, -1]] == ["", "", ""]

	def test_weights_column_is_left_out(self, numeric_df):
		_, axes = draw_pairs(numeric_df.assign(w=1.0), weights="w")
		assert axes.shape == (4, 4)

	def test_bad_kind(self, numeric_df):
		with pytest.raises(ValueError, match="kind must be one of"):
			pairs(numeric_df, kind="kde", show=False)

	def test_categorical_column_by_name(self, numeric_df):
		with pytest.raises(ValueError, match="'label': 'categorical'"):
			pairs(numeric_df, ["a", "label"], show=False)


def draw_corr(*args, **kwargs):
	_, _, ax = correlations(*args, show=False, return_fig=True, **kwargs)
	return ax


class TestCorrelations:
	def test_matches_pandas(self, numeric_df):
		ax = draw_corr(numeric_df)
		np.testing.assert_allclose(
			ax.images[0].get_array().data,
			numeric_df[["a", "b", "c", "d"]].corr(),
		)

	def test_uses_numeric_dtypes_not_inferred_types(self, mixed_df):
		ax = draw_corr(mixed_df)
		labels = [t.get_text() for t in ax.get_xticklabels()]
		assert labels == ["Num", "Small int", "Big int"]

	def test_scale_is_minus_one_to_one(self, numeric_df):
		ax = draw_corr(numeric_df)
		assert ax.images[0].get_clim() == (-1, 1)

	def test_spearman(self, numeric_df):
		ax = draw_corr(numeric_df, method="spearman")
		np.testing.assert_allclose(
			ax.images[0].get_array().data,
			numeric_df[["a", "b", "c", "d"]].corr(method="spearman"),
		)
		assert ax.figure.axes[1].get_ylabel() == "Spearman Correlation"

	def test_weights_column_is_left_out(self, numeric_df):
		ax = draw_corr(numeric_df.assign(w=np.linspace(1, 2, 300)), weights="w")
		assert len(ax.get_xticklabels()) == 4

	def test_explicit_non_numeric(self, numeric_df):
		with pytest.raises(
			ValueError, match=r"needs numeric columns, but got \['label'\]"
		):
			correlations(numeric_df, ["a", "label"], show=False)

	def test_needs_two_columns(self, numeric_df):
		with pytest.raises(ValueError, match="at least two"):
			correlations(numeric_df[["a", "label"]], show=False)

	def test_draws_on_given_axes(self, numeric_df):
		from matplotlib import pyplot as plt

		_, ax = plt.subplots()
		correlations(numeric_df, ax=ax)
		assert len(ax.images) == 1


class TestAssociations:
	@pytest.fixture
	def mixed(self):
		rng = np.random.default_rng(0)
		n = 400
		segment = rng.choice(["a", "b", "c"], n)
		return pd.DataFrame(
			{
				"spend": np.where(segment == "a", 10.0, 0.0)
				+ rng.normal(size=n),
				"other": rng.normal(size=n),
				"segment": segment,
				"copy": segment,
			}
		)

	def draw(self, *args, **kwargs):
		from quickviz.tabular.relationships import associations

		_, _, ax = associations(*args, show=False, return_fig=True, **kwargs)
		return ax.images[0].get_array().data, ax

	def test_scale_and_labels(self, mixed):
		values, ax = self.draw(mixed)
		assert ax.images[0].get_clim() == (0, 1)
		assert [t.get_text() for t in ax.get_xticklabels()] == [
			"Spend",
			"Other",
			"Segment",
			"Copy",
		]
		np.testing.assert_allclose(np.diag(values), 1.0)
		np.testing.assert_allclose(values, values.T)

	def test_measure_per_pair(self, mixed):
		values, _ = self.draw(mixed)
		assert values[2, 3] == pytest.approx(1.0)
		assert values[0, 2] > 0.9
		assert values[1, 2] < 0.15
		assert values[0, 1] == pytest.approx(
			abs(mixed["spend"].corr(mixed["other"]))
		)

	def test_weights_column_left_out(self, mixed):
		values, _ = self.draw(mixed.assign(w=1.0), weights="w")
		assert values.shape == (4, 4)

	def test_needs_two_columns(self, mixed):
		from quickviz.tabular.relationships import associations

		with pytest.raises(ValueError, match="at least two"):
			associations(mixed, ["spend"], show=False)


class TestPairsColorAndSize:
	@pytest.fixture
	def frame(self, numeric_df):
		return numeric_df.assign(score=np.linspace(0, 1, 300), w=1.0)

	def test_numeric_colors_one_colorbar(self, frame):
		fig, axes = draw_pairs(frame, ["a", "b"], color_values="score")
		assert len(fig.axes) == 7  # 4 cells + 2 diagonal twins + colorbar
		assert fig.axes[-1].get_ylabel() == "Score"
		assert axes[1, 0].collections[0].get_clim() == (0.0, 1.0)

	def test_categories_one_legend(self, frame):
		fig, axes = draw_pairs(frame, ["a", "b"], color_values="label")
		assert [legend.get_title().get_text() for legend in fig.legends] == [
			"Label"
		]
		assert axes[1, 0].get_legend() is None

	def test_sizes_one_legend(self, frame):
		fig, _ = draw_pairs(frame, ["a", "b"], size_values="w")
		assert [legend.get_title().get_text() for legend in fig.legends] == [
			"W"
		]

	def test_color_and_size_columns_are_not_plotted(self, frame):
		_, axes = draw_pairs(frame, color_values="score", size_values="w")
		assert axes.shape == (4, 4)

	def test_diagonal_keeps_plain_color(self, frame):
		from matplotlib.colors import to_rgba

		fig, axes = draw_pairs(frame, ["a", "b"], color_values="score")
		hist = diagonal_hist(fig, axes, 0)
		assert hist.patches[0].get_facecolor() == to_rgba("C0")

	def test_hexbin_cannot_color_points(self, frame):
		with pytest.raises(ValueError, match='need kind="scatter"'):
			pairs(frame, kind="hexbin", color_values="score", show=False)
