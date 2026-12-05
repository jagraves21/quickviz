import numpy as np
import pandas as pd
import pytest

from quickviz.tabular.missing import missing, missing_matrix


def draw(function, *args, **kwargs):
	_, _, ax = function(*args, show=False, return_fig=True, **kwargs)
	return ax


class TestMissing:
	def test_bars_for_columns_with_gaps_largest_first(self, mixed_df):
		ax = draw(missing, mixed_df)
		labels = [t.get_text() for t in ax.get_yticklabels()]
		assert labels == ["num", "cat"]
		widths = [p.get_width() for p in ax.patches]
		assert widths == pytest.approx([5 / 200, 3 / 200])

	def test_first_column_on_top_and_bars_keep_their_thickness(self):
		ax = draw(missing, pd.DataFrame({"a": [1.0, np.nan]}))
		assert ax.yaxis_inverted()
		assert ax.get_ylim() == (3.5, -0.5)

	def test_bar_labels_are_percentages(self, mixed_df):
		ax = draw(missing, mixed_df)
		assert [t.get_text() for t in ax.texts] == ["2.5%", "1.5%"]

	def test_all_columns(self, mixed_df):
		ax = draw(missing, mixed_df, only_missing=False)
		assert len(ax.patches) == len(mixed_df.columns)

	def test_nothing_missing(self):
		ax = draw(missing, pd.DataFrame({"a": [1, 2]}))
		assert ax.texts[0].get_text() == "No missing values"
		assert not ax.patches

	def test_subset_and_title(self, mixed_df):
		ax = draw(missing, mixed_df, ["cat"], title="Gaps")
		assert [t.get_text() for t in ax.get_yticklabels()] == ["cat"]
		assert ax.get_title() == "Gaps"


class TestMissingMatrix:
	def test_cells_mark_missing_values(self):
		df = pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": [None, "x", "y"]})
		ax = draw(missing_matrix, df)
		np.testing.assert_array_equal(
			ax.images[0].get_array(),
			[[False, True], [True, False], [False, False]],
		)
		assert [t.get_text() for t in ax.get_xticklabels()] == ["a", "b"]
		assert ax.get_ylabel() == "3 rows"

	def test_many_rows_are_thinned_in_order(self, mixed_df):
		ax = draw(missing_matrix, mixed_df, max_rows=50)
		assert ax.images[0].get_array().shape == (50, len(mixed_df.columns))
		assert ax.get_ylabel() == "50 of 200 rows"
		assert ax.images[0].get_array()[0, 0]

	def test_every_row(self, mixed_df):
		ax = draw(missing_matrix, mixed_df, max_rows=None)
		assert ax.images[0].get_array().shape[0] == 200

	def test_empty(self):
		with pytest.raises(ValueError, match="at least one row"):
			missing_matrix(pd.DataFrame({"a": []}), show=False)
