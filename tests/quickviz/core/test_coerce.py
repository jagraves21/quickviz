import numpy as np
import pandas as pd
import pytest

from quickviz.core.coerce import (
	align_to_index,
	drop_missing,
	ensure_array,
	ensure_list,
	ensure_series,
	prepare_series,
	resolve_columns,
	resolve_series,
)


class TestEnsureList:
	@pytest.mark.parametrize(
		("value", "expected"),
		[
			(None, []),
			("abc", ["abc"]),
			(3, [3]),
			((1, 2), [1, 2]),
			(np.array([1, 2]), [1, 2]),
			(pd.Index(["a", "b"]), ["a", "b"]),
		],
	)
	def test_conversions(self, value, expected):
		assert ensure_list(value) == expected

	def test_returns_a_copy(self):
		original = [1, 2]
		assert ensure_list(original) is not original


class TestEnsureArray:
	def test_none_is_empty(self):
		assert ensure_array(None).shape == (0,)

	def test_scalar_becomes_one_element(self):
		np.testing.assert_array_equal(ensure_array(5), [5])

	def test_series_and_list(self):
		np.testing.assert_array_equal(ensure_array(pd.Series([1, 2])), [1, 2])
		np.testing.assert_array_equal(ensure_array((1, 2)), [1, 2])

	def test_dtype(self):
		assert ensure_array([1, 2], dtype=float).dtype == float


class TestEnsureSeries:
	def test_series_is_kept(self):
		series = pd.Series([1, 2], name="x")
		assert ensure_series(series) is series

	def test_list_becomes_series(self):
		result = ensure_series([1, 2], name="x")
		assert result.name == "x"
		assert result.tolist() == [1, 2]

	def test_single_column_dataframe_is_unwrapped(self):
		result = ensure_series(pd.DataFrame({"x": [1, 2]}))
		assert result.name == "x"

	def test_multi_column_dataframe_is_rejected(self):
		with pytest.raises(ValueError, match="2 columns"):
			ensure_series(pd.DataFrame({"x": [1], "y": [2]}))

	def test_index_is_applied_and_checked(self):
		result = ensure_series([1, 2], index=["a", "b"])
		assert list(result.index) == ["a", "b"]
		with pytest.raises(ValueError, match="Lengths do not match"):
			ensure_series([1, 2], index=["a"])

	def test_pandas_arrays_keep_their_dtype(self):
		categorical = pd.Categorical(["b", "a"], categories=["b", "a"])
		assert list(ensure_series(categorical).cat.categories) == ["b", "a"]
		assert (
			ensure_series(pd.array([1, None], dtype="Int64")).dtype == "Int64"
		)
		assert ensure_series(pd.Index(["x"])).tolist() == ["x"]

	def test_2d_array_is_rejected(self):
		with pytest.raises(ValueError, match="must be 1D"):
			ensure_series(np.zeros((2, 2)))

	def test_scalar_is_rejected(self):
		with pytest.raises(TypeError, match="weights must be list-like"):
			ensure_series(5, arg_name="weights")


class TestResolveSeries:
	def test_none_passes_through(self, mixed_df):
		assert resolve_series(None, mixed_df) is None

	def test_column_name(self, mixed_df):
		pd.testing.assert_series_equal(
			resolve_series("num", mixed_df), mixed_df["num"]
		)

	def test_unknown_column(self, mixed_df):
		with pytest.raises(KeyError, match="weights not found"):
			resolve_series("nope", mixed_df, arg_name="weights")

	def test_array_gets_dataframe_index(self, shuffled_df):
		weights = np.arange(len(shuffled_df), dtype=float)
		result = resolve_series(weights, shuffled_df)
		assert result.index.equals(shuffled_df.index)
		np.testing.assert_array_equal(result.to_numpy(), weights)

	def test_array_length_is_checked(self, mixed_df):
		with pytest.raises(ValueError, match="weights=3"):
			resolve_series([1, 2, 3], mixed_df, arg_name="weights")

	def test_series_in_other_order_is_realigned(self, shuffled_df):
		weights = pd.Series(
			np.arange(len(shuffled_df)), index=shuffled_df.index
		)
		reordered = weights.sort_index()
		result = resolve_series(reordered, shuffled_df)
		pd.testing.assert_series_equal(result, weights)

	def test_series_with_foreign_index_is_rejected(self, shuffled_df):
		weights = pd.Series(np.arange(len(shuffled_df)))
		with pytest.raises(ValueError, match="does not match"):
			resolve_series(weights, shuffled_df)


class TestResolveColumns:
	def test_none_means_all(self, mixed_df):
		assert resolve_columns(mixed_df, None) == list(mixed_df.columns)

	def test_single_name(self, mixed_df):
		assert resolve_columns(mixed_df, "num") == ["num"]

	def test_unknown_column(self, mixed_df):
		with pytest.raises(KeyError, match="nope"):
			resolve_columns(mixed_df, ["num", "nope"])


class TestDropMissing:
	def test_drops_rows_missing_in_any(self):
		x = pd.Series([1.0, np.nan, 3.0, 4.0])
		y = pd.Series([1.0, 2.0, np.nan, 4.0])
		x_out, y_out = drop_missing(x, y)
		assert x_out.index.tolist() == [0, 3]
		assert y_out.index.tolist() == [0, 3]

	def test_none_passes_through(self):
		x = pd.Series([1.0, np.nan])
		x_out, weights = drop_missing(x, None)
		assert weights is None
		assert x_out.tolist() == [1.0]

	def test_nothing_missing_returns_inputs(self):
		x = pd.Series([1.0, 2.0])
		(x_out,) = drop_missing(x)
		assert x_out is x

	def test_mismatched_index_is_rejected(self):
		with pytest.raises(ValueError, match="share an index"):
			drop_missing(pd.Series([1.0]), pd.Series([1.0], index=[5]))


class TestAlignToIndex:
	def test_none_passes_through(self):
		assert align_to_index(None, pd.Index([1, 2])) is None

	def test_array_takes_index(self):
		result = align_to_index([5, 6], pd.Index(["a", "b"]))
		assert result.to_dict() == {"a": 5, "b": 6}

	def test_series_is_reordered(self):
		series = pd.Series([1, 2], index=["b", "a"])
		result = align_to_index(series, pd.Index(["a", "b"]))
		assert result.tolist() == [2, 1]

	def test_error_names_both_inputs(self):
		with pytest.raises(ValueError, match="weights=1, x=2"):
			align_to_index([1], pd.Index([0, 1]), "weights", reference_name="x")


class TestPrepareSeries:
	def test_aligns_and_drops_missing(self, shuffled_df):
		weights = np.ones(len(shuffled_df))
		values, aligned = prepare_series(
			shuffled_df["num"], weights, names=("values", "weights")
		)
		assert values.name == "num"
		assert values.index.equals(aligned.index)
		assert len(values) == shuffled_df["num"].notna().sum()

	def test_optional_input_stays_none(self):
		values, weights = prepare_series(
			[1.0, np.nan], None, names=("values", "weights")
		)
		assert weights is None
		assert values.tolist() == [1.0]

	def test_keep_missing(self):
		(values,) = prepare_series(
			[1.0, np.nan], names=("values",), dropna=False
		)
		assert len(values) == 2

	def test_names_must_cover_inputs(self):
		with pytest.raises(ValueError, match="names must label"):
			prepare_series([1.0], [2.0], names=("values",))
