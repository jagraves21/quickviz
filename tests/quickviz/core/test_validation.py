import numpy as np
import pandas as pd
import pytest

from quickviz.core.validation import (
	require_columns,
	require_dataframe,
	require_list_like,
	require_numeric,
	require_one_of,
	require_positive_int,
	require_positive_number,
	require_same_length,
	require_series,
	require_string,
)


class TestTypeRequirements:
	def test_returns_input_unchanged(self):
		df = pd.DataFrame({"a": [1]})
		assert require_dataframe(df) is df
		assert require_string("x") == "x"

	@pytest.mark.parametrize(
		("func", "bad", "expected"),
		[
			(require_string, 1, "must be a string, got int"),
			(require_series, [1], "must be a pandas Series, got list"),
			(
				require_dataframe,
				{"a": 1},
				"must be a pandas DataFrame, got dict",
			),
			(require_list_like, "abc", "must be list-like"),
		],
	)
	def test_error_names_the_argument(self, func, bad, expected):
		with pytest.raises(TypeError, match=f"weights {expected}"):
			func(bad, "weights")


class TestNumberRequirements:
	def test_positive_int(self):
		assert require_positive_int(np.int64(3)) == 3

	@pytest.mark.parametrize(
		("value", "error"),
		[(0, ValueError), (2.0, TypeError), (True, TypeError)],
	)
	def test_positive_int_rejects(self, value, error):
		with pytest.raises(error, match="bins"):
			require_positive_int(value, "bins")

	def test_positive_number(self):
		assert require_positive_number(0.5) == 0.5
		with pytest.raises(ValueError, match="whis must be positive"):
			require_positive_number(-1, "whis")


class TestChoiceRequirements:
	def test_one_of(self):
		assert require_one_of("h", ("h", "v")) == "h"

	def test_one_of_lists_choices(self):
		with pytest.raises(
			ValueError, match="orientation must be one of 'h', 'v'; got 'x'"
		):
			require_one_of("x", ("h", "v"), "orientation")


class TestStructureRequirements:
	def test_columns_present(self):
		df = pd.DataFrame({"a": [1], "b": [2]})
		assert require_columns(df, ["a", "b"]) == ["a", "b"]

	def test_missing_columns_are_listed(self):
		df = pd.DataFrame({"a": [1]})
		with pytest.raises(KeyError, match=r"\['z', 'y'\]"):
			require_columns(df, ["a", "z", "y"])

	def test_same_length(self):
		require_same_length([[1, 2], np.zeros(2)], ["x", "y"])
		with pytest.raises(ValueError, match="x=2, y=3"):
			require_same_length([[1, 2], [1, 2, 3]], ["x", "y"])


class TestRequireNumeric:
	def test_numbers_pass(self):
		series = pd.Series([1.5, 2.0])
		assert require_numeric(series) is series
		require_numeric(pd.Series([1, None], dtype="Int64"))

	@pytest.mark.parametrize(
		"series", [pd.Series(["a"]), pd.Series([True, False])]
	)
	def test_non_numbers_fail(self, series):
		with pytest.raises(TypeError, match="x must be numeric"):
			require_numeric(series, "x")
