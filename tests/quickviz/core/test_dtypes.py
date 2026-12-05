import numpy as np
import pandas as pd
import pytest

from quickviz.core.dtypes import (
	CATEGORICAL,
	DATETIME,
	ID,
	NUMERIC,
	OTHER,
	columns_of_type,
	infer_column_type,
	infer_column_types,
)


class TestInferColumnType:
	@pytest.mark.parametrize(
		("column", "expected"),
		[
			("num", NUMERIC),
			("small_int", CATEGORICAL),
			("big_int", NUMERIC),
			("cat", CATEGORICAL),
			("flag", CATEGORICAL),
			("when", DATETIME),
			("user_id", ID),
		],
	)
	def test_fixture_columns(self, mixed_df, column, expected):
		assert infer_column_type(mixed_df[column]) == expected

	def test_category_dtype(self):
		assert (
			infer_column_type(pd.Series(["x", "y"], dtype="category"))
			== CATEGORICAL
		)

	def test_nullable_dtypes(self):
		assert (
			infer_column_type(pd.Series([1, None, 3], dtype="Int64"))
			== CATEGORICAL
		)
		assert (
			infer_column_type(pd.Series([True, None], dtype="boolean"))
			== CATEGORICAL
		)

	def test_string_dtype(self):
		assert (
			infer_column_type(pd.Series(["a", "b", "a"], dtype="string"))
			== CATEGORICAL
		)

	def test_timezone_aware_datetime(self):
		series = pd.Series(pd.date_range("2024", periods=3, tz="UTC"))
		assert infer_column_type(series) == DATETIME

	def test_timedelta_is_other(self):
		assert (
			infer_column_type(pd.Series(pd.to_timedelta([1, 2], unit="s")))
			== OTHER
		)

	def test_max_categories_threshold(self):
		series = pd.Series(np.arange(30))
		assert infer_column_type(series) == NUMERIC
		assert infer_column_type(series, max_categories=30) == CATEGORICAL

	def test_few_unique_strings_are_never_ids(self):
		assert infer_column_type(pd.Series(["a", "b", "c"])) == CATEGORICAL

	def test_empty_and_all_missing(self):
		assert infer_column_type(pd.Series([], dtype=float)) == NUMERIC
		assert (
			infer_column_type(pd.Series([None, None], dtype=object))
			== CATEGORICAL
		)


class TestInferColumnTypes:
	def test_all_columns(self, mixed_df):
		types = infer_column_types(mixed_df)
		assert list(types) == list(mixed_df.columns)

	def test_subset(self, mixed_df):
		assert infer_column_types(mixed_df, columns=["num"]) == {"num": NUMERIC}

	def test_overrides_win(self, mixed_df):
		types = infer_column_types(
			mixed_df, column_types={"small_int": NUMERIC}
		)
		assert types["small_int"] == NUMERIC

	def test_bad_override_kind(self, mixed_df):
		with pytest.raises(
			ValueError, match=r"column_types\['num'\] must be one of"
		):
			infer_column_types(mixed_df, column_types={"num": "continuous"})

	def test_override_for_unknown_column(self, mixed_df):
		with pytest.raises(KeyError, match="nope"):
			infer_column_types(mixed_df, column_types={"nope": NUMERIC})

	def test_overrides_must_be_a_dict(self, mixed_df):
		with pytest.raises(TypeError, match="column_types must be a dict"):
			infer_column_types(mixed_df, column_types=["num"])


class TestColumnsOfType:
	def test_filters_in_order(self, mixed_df):
		types = infer_column_types(mixed_df)
		assert columns_of_type(types, NUMERIC) == ["num", "big_int"]
		assert columns_of_type(types, CATEGORICAL, DATETIME) == [
			"small_int",
			"cat",
			"flag",
			"when",
		]

	def test_unknown_kind(self):
		with pytest.raises(ValueError, match="kind must be one of"):
			columns_of_type({}, "continuous")
