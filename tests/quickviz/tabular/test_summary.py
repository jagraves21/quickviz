import numpy as np
import pandas as pd
import pytest

from quickviz.tabular.summary import SUMMARY_COLUMNS, format_summary, summary


class TestSummaryTable:
	def test_one_row_per_column(self, mixed_df):
		table = summary(mixed_df)
		assert list(table.index) == list(mixed_df.columns)
		assert tuple(table.columns) == SUMMARY_COLUMNS

	def test_types(self, mixed_df):
		table = summary(mixed_df)
		assert table.loc["num", "type"] == "numeric"
		assert table.loc["small_int", "type"] == "categorical"
		assert table.loc["when", "type"] == "datetime"
		assert table.loc["user_id", "type"] == "id"

	def test_missing(self, mixed_df):
		table = summary(mixed_df)
		assert table.loc["num", "missing"] == 5
		assert table.loc["num", "missing_share"] == pytest.approx(0.025)
		assert table.loc["flag", "missing"] == 0

	def test_numeric_statistics(self, mixed_df):
		table = summary(mixed_df)
		assert table.loc["num", "mean"] == pytest.approx(mixed_df["num"].mean())
		assert table.loc["num", "max"] == pytest.approx(mixed_df["num"].max())
		assert pd.isna(table.loc["num", "top"])

	def test_most_common_value(self):
		df = pd.DataFrame({"c": ["a", "b", "b", None]})
		table = summary(df)
		assert table.loc["c", "top"] == "b"
		assert table.loc["c", "top_share"] == pytest.approx(2 / 3)
		assert table.loc["c", "unique"] == 2

	def test_datetime_range(self, mixed_df):
		table = summary(mixed_df)
		assert table.loc["when", "min"] == mixed_df["when"].min()

	def test_column_types_and_subset(self, mixed_df):
		table = summary(
			mixed_df, ["small_int"], column_types={"small_int": "numeric"}
		)
		assert list(table.index) == ["small_int"]
		assert table.loc["small_int", "type"] == "numeric"

	def test_empty_column(self):
		table = summary(pd.DataFrame({"a": [np.nan, np.nan]}))
		assert table.loc["a", "missing_share"] == 1.0
		assert pd.isna(table.loc["a", "mean"])


class TestFormatSummary:
	def test_text_has_percentages(self, mixed_df):
		text = format_summary(summary(mixed_df))
		assert "2.5%" in text
		assert "missing %" in text
		assert "nan" not in text.lower().replace("num", "")

	def test_long_values_are_shortened(self):
		text = format_summary(summary(pd.DataFrame({"c": ["x" * 40] * 3})))
		assert "x" * 40 not in text
		assert "…" in text
