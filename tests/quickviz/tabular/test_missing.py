import numpy as np
import pandas as pd
import pytest

from quickviz.tabular.missing import missing, missing_matrix


def draw(function, *args, **kwargs):
	_, _, ax = function(*args, show=False, return_fig=True, **kwargs)
	return ax


class TestMissing:
	def test_every_column_by_default_largest_first(self, mixed_df):
		ax = draw(missing, mixed_df)
		labels = [t.get_text() for t in ax.get_yticklabels()]
		assert len(labels) == len(mixed_df.columns)
		assert labels[:2] == ["num", "cat"]
		widths = [p.get_width() for p in ax.patches]
		assert widths[:2] == pytest.approx([5 / 200, 3 / 200])
		assert widths[2:] == [0.0] * (len(widths) - 2)

	def test_only_missing_keeps_columns_with_gaps(self, mixed_df):
		ax = draw(missing, mixed_df, only_missing=True)
		labels = [t.get_text() for t in ax.get_yticklabels()]
		assert labels == ["num", "cat"]
		widths = [p.get_width() for p in ax.patches]
		assert widths == pytest.approx([5 / 200, 3 / 200])

	def test_first_column_on_top_and_bars_keep_their_thickness(self):
		ax = draw(missing, pd.DataFrame({"a": [1.0, np.nan]}))
		assert ax.yaxis_inverted()
		assert ax.get_ylim() == (2.0, -2.0)

	def test_few_bars_are_centered(self):
		frame = pd.DataFrame({"a": [1.0, np.nan], "b": [np.nan, np.nan]})
		ax = draw(missing, frame)
		bottom, top = ax.get_ylim()
		assert bottom - 1 == 0 - top
		assert bottom - top == 4

	def test_many_bars_fill_the_axes(self):
		frame = pd.DataFrame({name: [np.nan, 1.0] for name in "abcdef"})
		ax = draw(missing, frame)
		assert ax.get_ylim() == (5.5, -0.5)

	def test_bar_labels_are_percentages(self, mixed_df):
		ax = draw(missing, mixed_df, only_missing=True)
		assert [t.get_text() for t in ax.texts] == ["2.5%", "1.5%"]

	def test_nothing_missing_shows_zero_bars(self):
		ax = draw(missing, pd.DataFrame({"a": [1, 2], "b": [3, 4]}))
		assert [p.get_width() for p in ax.patches] == [0.0, 0.0]
		assert [t.get_text() for t in ax.texts] == ["0.0%", "0.0%"]

	def test_nothing_missing_with_only_missing(self):
		ax = draw(missing, pd.DataFrame({"a": [1, 2]}), only_missing=True)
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
		assert ax.get_ylabel() == "3 Rows"

	def test_many_rows_are_thinned_in_order(self, mixed_df):
		ax = draw(missing_matrix, mixed_df, max_rows=50)
		assert ax.images[0].get_array().shape == (50, len(mixed_df.columns))
		assert ax.get_ylabel() == "50 of 200 Rows"
		assert ax.images[0].get_array()[0, 0]

	def test_every_row(self, mixed_df):
		ax = draw(missing_matrix, mixed_df, max_rows=None)
		assert ax.images[0].get_array().shape[0] == 200

	def test_empty(self):
		with pytest.raises(ValueError, match="at least one row"):
			missing_matrix(pd.DataFrame({"a": []}), show=False)
