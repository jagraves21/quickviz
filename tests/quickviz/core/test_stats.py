import numpy as np
import pandas as pd
import pytest

from quickviz.core.stats import (
	OTHER_LABEL,
	acf_confidence,
	autocorrelation,
	box_stats,
	correlation_matrix,
	correlation_ratio,
	cramers_v,
	effective_sample_size,
	group_values,
	has_spread,
	histogram,
	kde,
	kde_bandwidth,
	ks_distance,
	sample_indices,
	share_table,
	top_categories,
	total_variation,
	value_counts,
	violin_stats,
	weighted_mean,
	weighted_quantile,
	weighted_std,
)


@pytest.fixture
def normal_values():
	return np.random.default_rng(0).normal(loc=2.0, scale=3.0, size=5000)


class TestInputChecks:
	def test_empty_values(self):
		with pytest.raises(ValueError, match="empty"):
			weighted_mean([])

	def test_nan_values(self):
		with pytest.raises(ValueError, match="drop them first"):
			weighted_mean([1.0, np.nan])

	def test_negative_weights(self):
		with pytest.raises(ValueError, match="non-negative"):
			weighted_mean([1.0, 2.0], weights=[1.0, -1.0])

	def test_weight_length(self):
		with pytest.raises(ValueError, match="values=2, weights=1"):
			weighted_mean([1.0, 2.0], weights=[1.0])

	def test_2d_values(self):
		with pytest.raises(ValueError, match="1D"):
			weighted_mean(np.zeros((2, 2)))


class TestMoments:
	def test_mean_and_std_unweighted(self):
		assert weighted_mean([1, 2, 3]) == pytest.approx(2.0)
		assert weighted_std([1, 2, 3]) == pytest.approx(np.std([1, 2, 3]))

	def test_integer_weights_match_repetition(self):
		values = [1.0, 2.0, 5.0]
		weights = [1, 3, 2]
		repeated = np.repeat(values, weights)
		assert weighted_mean(values, weights) == pytest.approx(repeated.mean())
		assert weighted_std(values, weights) == pytest.approx(repeated.std())

	def test_effective_sample_size(self):
		assert effective_sample_size(None, n=10) == 10
		assert effective_sample_size([1, 1, 1, 1]) == pytest.approx(4)
		assert effective_sample_size([1, 0, 0, 0]) == pytest.approx(1)


class TestWeightedQuantile:
	def test_unweighted_matches_numpy(self, normal_values):
		quantiles = [0.1, 0.5, 0.9]
		np.testing.assert_allclose(
			weighted_quantile(normal_values, quantiles),
			np.quantile(normal_values, quantiles),
		)

	def test_equal_weights_close_to_unweighted(self, normal_values):
		weighted = weighted_quantile(
			normal_values, 0.5, np.ones_like(normal_values)
		)
		assert weighted == pytest.approx(np.median(normal_values), abs=0.01)

	def test_heavy_weight_pulls_median(self):
		assert weighted_quantile(
			[1.0, 2.0, 3.0], 0.5, [1, 1, 100]
		) == pytest.approx(3.0, abs=0.05)

	def test_zero_weights(self):
		with pytest.raises(ValueError, match="sum to zero"):
			weighted_quantile([1.0, 2.0], 0.5, [0, 0])

	def test_quantile_range(self):
		with pytest.raises(ValueError, match="between 0 and 1"):
			weighted_quantile([1.0], 1.5)


class TestHistogram:
	def test_counts_total(self, normal_values):
		heights, edges = histogram(normal_values, bins=20)
		assert len(edges) == 21
		assert heights.sum() == len(normal_values)

	def test_weights_with_automatic_bins(self, normal_values):
		weights = np.full_like(normal_values, 2.0)
		heights, _ = histogram(normal_values, bins="auto", weights=weights)
		assert heights.sum() == pytest.approx(2 * len(normal_values))

	def test_density_integrates_to_one(self, normal_values):
		heights, edges = histogram(normal_values, bins=30, density=True)
		assert np.sum(heights * np.diff(edges)) == pytest.approx(1.0)

	def test_cumulative(self):
		heights, _ = histogram([1, 2, 3, 4], bins=4, cumulative=True)
		np.testing.assert_allclose(heights, [1, 2, 3, 4])

	def test_cumulative_density_ends_at_one(self, normal_values):
		heights, _ = histogram(
			normal_values, bins=30, density=True, cumulative=True
		)
		assert heights[-1] == pytest.approx(1.0)


class TestKde:
	def test_has_spread(self):
		assert has_spread([1, 2])
		assert not has_spread([1, 1, 1])
		assert not has_spread([1])
		assert not has_spread([1, np.nan])

	def test_integrates_to_one(self, normal_values):
		grid, density = kde(normal_values)
		assert np.trapezoid(density, grid) == pytest.approx(1.0, abs=0.01)

	def test_matches_normal_pdf(self, normal_values):
		grid, density = kde(normal_values, grid_size=101)
		expected = np.exp(-0.5 * ((grid - 2.0) / 3.0) ** 2) / (
			3.0 * np.sqrt(2 * np.pi)
		)
		assert np.max(np.abs(density - expected)) < 0.01

	def test_matches_exact_kde(self):
		values = np.random.default_rng(3).exponential(size=300)
		bandwidth = kde_bandwidth(values)
		grid, density = kde(values, bandwidth=bandwidth, grid_size=50)
		exact = np.mean(
			np.exp(-0.5 * ((grid[:, None] - values[None, :]) / bandwidth) ** 2),
			axis=1,
		) / (bandwidth * np.sqrt(2 * np.pi))
		np.testing.assert_allclose(density, exact, atol=1e-3)

	def test_integer_weights_match_repetition(self):
		values = np.array([0.0, 1.0, 4.0])
		weights = np.array([2, 1, 3])
		repeated = np.repeat(values, weights)
		bandwidth = 0.7
		grid, weighted = kde(
			values, weights=weights, bandwidth=bandwidth, grid_size=40
		)
		_, plain = kde(repeated, bandwidth=bandwidth, grid_size=40)
		np.testing.assert_allclose(weighted, plain, atol=1e-9)

	def test_cut_sets_grid_range(self):
		grid, _ = kde([0.0, 1.0], bandwidth=0.5, cut=0.0)
		assert grid[0] == 0.0 and grid[-1] == 1.0

	def test_large_bandwidth_does_not_break_grid(self):
		grid, density = kde([0.0, 1.0], bandwidth=50.0, grid_size=10, cut=0.0)
		assert grid.shape == density.shape == (10,)

	def test_needs_spread(self):
		with pytest.raises(ValueError, match="two distinct"):
			kde([1.0, 1.0])

	def test_bandwidth_must_be_positive(self):
		with pytest.raises(ValueError, match="bandwidth"):
			kde([0.0, 1.0], bandwidth=0)


class TestBoxStats:
	def test_matches_quartiles(self):
		values = np.arange(1, 101, dtype=float)
		stats = box_stats(values, label="x")
		assert stats["med"] == pytest.approx(np.median(values))
		assert stats["q1"] == pytest.approx(np.quantile(values, 0.25))
		assert stats["whislo"] == 1 and stats["whishi"] == 100
		assert stats["fliers"].size == 0
		assert stats["label"] == "x"

	def test_outliers_become_fliers(self):
		values = np.concatenate([np.arange(20, dtype=float), [1000.0]])
		stats = box_stats(values)
		np.testing.assert_array_equal(stats["fliers"], [1000.0])
		assert stats["whishi"] == 19

	def test_weights_shift_median(self):
		stats = box_stats([1.0, 2.0, 3.0], weights=[1, 1, 100])
		assert stats["med"] == pytest.approx(3.0, abs=0.05)

	def test_draws_with_matplotlib(self):
		from matplotlib import pyplot as plt

		_, ax = plt.subplots()
		artists = ax.bxp([box_stats(np.arange(10.0))])
		assert len(artists["boxes"]) == 1


class TestViolinStats:
	def test_fields(self, normal_values):
		stats = violin_stats(normal_values, grid_size=50)
		assert stats["coords"].shape == stats["vals"].shape == (50,)
		assert stats["min"] == normal_values.min()
		assert stats["max"] == normal_values.max()

	def test_constant_values_give_none(self):
		assert violin_stats([2.0, 2.0, 2.0]) is None

	def test_draws_with_matplotlib(self, normal_values):
		from matplotlib import pyplot as plt

		_, ax = plt.subplots()
		parts = ax.violin([violin_stats(normal_values)])
		assert len(parts["bodies"]) == 1


class TestValueCounts:
	def test_sorted_by_count(self):
		counts = value_counts(["a", "b", "b", "c", "c", "c"])
		assert counts.index.tolist() == ["c", "b", "a"]
		assert counts.tolist() == [3, 2, 1]

	def test_sorted_by_index(self):
		counts = value_counts(["b", "a", "b"], sort="index")
		assert counts.index.tolist() == ["a", "b"]

	def test_categorical_order_is_kept(self):
		series = pd.Series(
			pd.Categorical(["lo", "hi"], categories=["lo", "mid", "hi"])
		)
		counts = value_counts(series, sort=None)
		assert counts.index.tolist() == ["lo", "mid", "hi"]

	def test_categorical_order_is_kept_with_weights(self):
		series = pd.Series(
			pd.Categorical(["hi", "lo"], categories=["lo", "mid", "hi"])
		)
		counts = value_counts(series, weights=[1.0, 2.0], sort=None)
		assert counts.index.tolist() == ["lo", "mid", "hi"]
		assert counts.tolist() == [2.0, 0.0, 1.0]

	def test_missing_values_are_a_category(self):
		counts = value_counts(["a", None, None])
		assert counts.iloc[0] == 2
		assert pd.isna(counts.index[0])

	def test_dropna(self):
		counts = value_counts(["a", None], dropna=True)
		assert counts.index.tolist() == ["a"]

	def test_weights_sum(self):
		counts = value_counts(["a", "b", "a"], weights=[1.0, 5.0, 2.0])
		assert counts.to_dict() == {"b": 5.0, "a": 3.0}

	def test_weights_keep_missing(self):
		counts = value_counts(["a", None], weights=[1.0, 4.0])
		assert counts.iloc[0] == 4.0
		assert pd.isna(counts.index[0])

	def test_normalize(self):
		counts = value_counts(["a", "b", "b", "b"], normalize=True)
		assert counts.to_dict() == {"b": 0.75, "a": 0.25}

	def test_top_n(self):
		assert len(value_counts(list("aabbbc"), top_n=2)) == 2

	def test_top_n_keeps_most_common_whatever_the_order(self):
		counts = value_counts([1, 1, 1, 2, 3, 3], sort="index", top_n=2)
		assert counts.index.tolist() == [1, 3]

	@pytest.mark.parametrize("dtype", ["Int64", "float64", "object"])
	def test_top_n_keeps_missing_category(self, dtype):
		series = pd.Series([1, 2, None, None, 2], dtype=dtype)
		counts = value_counts(series, top_n=5)
		assert len(counts) == 3
		assert counts.index.isna().sum() == 1

	def test_top_n_can_drop_missing_category(self):
		counts = value_counts(pd.Series(["a", "a", "a", None]), top_n=1)
		assert counts.index.tolist() == ["a"]

	def test_auto_sort_orders_numbers_by_value(self):
		counts = value_counts([3, 1, 1, 2], sort="auto")
		assert counts.index.tolist() == [1, 2, 3]

	def test_auto_sort_orders_text_by_count(self):
		counts = value_counts(["x", "y", "y"], sort="auto")
		assert counts.index.tolist() == ["y", "x"]

	def test_auto_sort_keeps_category_order(self):
		series = pd.Series(
			pd.Categorical(["b", "a", "a"], categories=["b", "a"])
		)
		assert value_counts(series, sort="auto").index.tolist() == ["b", "a"]

	def test_auto_sort_puts_missing_last(self):
		counts = value_counts([2.0, np.nan, np.nan, 1.0], sort="auto")
		assert counts.index[:2].tolist() == [1.0, 2.0]
		assert pd.isna(counts.index[-1])

	def test_bad_sort(self):
		with pytest.raises(ValueError, match="sort must be one of"):
			value_counts(["a"], sort="size")


class TestCorrelationMatrix:
	@pytest.fixture
	def numeric_df(self):
		rng = np.random.default_rng(0)
		x = rng.normal(size=500)
		return pd.DataFrame(
			{
				"x": x,
				"y": 2 * x + rng.normal(size=500),
				"z": rng.normal(size=500),
			}
		)

	def test_unweighted_matches_pandas(self, numeric_df):
		pd.testing.assert_frame_equal(
			correlation_matrix(numeric_df), numeric_df.corr()
		)

	def test_equal_weights_match_unweighted(self, numeric_df):
		weights = np.ones(len(numeric_df))
		np.testing.assert_allclose(
			correlation_matrix(numeric_df, weights=weights),
			numeric_df.corr(),
			atol=1e-12,
		)

	def test_weighted_spearman_equal_weights(self, numeric_df):
		weights = np.ones(len(numeric_df))
		np.testing.assert_allclose(
			correlation_matrix(numeric_df, method="spearman", weights=weights),
			numeric_df.corr(method="spearman"),
			atol=1e-12,
		)

	def test_integer_weights_match_repetition(self, numeric_df):
		weights = np.random.default_rng(1).integers(1, 4, size=len(numeric_df))
		repeated = numeric_df.loc[numeric_df.index.repeat(weights)]
		np.testing.assert_allclose(
			correlation_matrix(numeric_df, weights=weights),
			repeated.corr(),
			atol=1e-10,
		)

	def test_missing_values_are_pairwise(self, numeric_df):
		numeric_df.loc[:10, "x"] = np.nan
		result = correlation_matrix(
			numeric_df, weights=np.ones(len(numeric_df))
		)
		np.testing.assert_allclose(result, numeric_df.corr(), atol=1e-12)

	def test_constant_column_gives_nan(self):
		df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [1.0, 1.0, 1.0]})
		result = correlation_matrix(df, weights=[1, 1, 1])
		assert np.isnan(result.loc["a", "b"])


class TestSampleIndices:
	def test_small_data_is_untouched(self):
		np.testing.assert_array_equal(sample_indices(5, 10), np.arange(5))

	def test_sample_is_sorted_unique_and_capped(self):
		indices = sample_indices(1000, 100)
		assert len(indices) == 100
		assert len(np.unique(indices)) == 100
		assert np.all(np.diff(indices) > 0)

	def test_seed_is_reproducible(self):
		np.testing.assert_array_equal(
			sample_indices(1000, 50), sample_indices(1000, 50)
		)
		assert not np.array_equal(
			sample_indices(1000, 50, seed=1), sample_indices(1000, 50)
		)


class TestGroupValues:
	def test_sorted_groups(self):
		groups = group_values([1.0, 2.0, 3.0], ["b", "a", "b"])
		assert [label for label, _, _ in groups] == ["a", "b"]
		np.testing.assert_array_equal(groups[1][1], [1.0, 3.0])
		assert groups[0][2] is None

	def test_categorical_order_and_unused_categories(self):
		by = pd.Categorical(["hi", "lo"], categories=["lo", "mid", "hi"])
		groups = group_values([1.0, 2.0], by)
		assert [label for label, _, _ in groups] == ["lo", "hi"]

	def test_missing_groups_are_dropped(self):
		groups = group_values([1.0, 2.0], ["a", None])
		assert [label for label, _, _ in groups] == ["a"]

	def test_weights_follow_their_rows(self):
		values = pd.Series([1.0, 2.0, 3.0], index=[30, 10, 20])
		groups = group_values(values, ["x", "y", "x"], weights=[0.1, 0.2, 0.3])
		np.testing.assert_array_equal(groups[0][1], [1.0, 3.0])
		np.testing.assert_array_equal(groups[0][2], [0.1, 0.3])

	def test_labels_are_text(self):
		groups = group_values([1.0, 2.0], [True, False])
		assert [label for label, _, _ in groups] == ["False", "True"]


class TestAutocorrelation:
	def test_matches_textbook_formula(self):
		x = np.random.default_rng(0).normal(size=200).cumsum()
		lags, acf = autocorrelation(x, max_lag=5)
		centered = x - x.mean()
		expected = [
			np.sum(centered[: len(x) - k] * centered[k:]) / np.sum(centered**2)
			for k in range(6)
		]
		np.testing.assert_array_equal(lags, np.arange(6))
		np.testing.assert_allclose(acf, expected)

	def test_lag_zero_is_one(self):
		_, acf = autocorrelation([1.0, 3.0, 2.0, 5.0])
		assert acf[0] == pytest.approx(1.0)

	def test_periodic_signal(self):
		x = np.sin(2 * np.pi * np.arange(240) / 24)
		_, acf = autocorrelation(x, max_lag=24)
		assert acf[24] > 0.85
		assert acf[12] < -0.85

	def test_missing_values_are_skipped(self):
		x = np.sin(2 * np.pi * np.arange(240) / 24)
		x[::10] = np.nan
		_, acf = autocorrelation(x, max_lag=24)
		assert np.all(np.isfinite(acf))
		assert acf[24] > 0.75

	def test_max_lag_is_capped(self):
		lags, _ = autocorrelation([1.0, 2.0, 4.0], max_lag=40)
		assert lags.tolist() == [0, 1, 2]

	def test_needs_variation(self):
		with pytest.raises(ValueError, match="vary"):
			autocorrelation([2.0, 2.0, 2.0])

	def test_needs_two_values(self):
		with pytest.raises(ValueError, match="at least two"):
			autocorrelation([1.0, np.nan])

	def test_confidence_band(self):
		assert acf_confidence(100) == pytest.approx(0.196)
		with pytest.raises(ValueError, match="level"):
			acf_confidence(100, level=0.8)


class TestTopCategories:
	def test_existing_other_category_is_not_repeated(self):
		values = pd.Series(["a", "(other)", "(other)"])
		_, order = top_categories(values, top_n=2)
		assert order == ["(other)", "a"]

	def test_rest_become_other(self):
		labels, order = top_categories(
			pd.Series(["a", "a", "b", "c", None]), top_n=1
		)
		assert labels.tolist()[:4] == ["a", "a", OTHER_LABEL, OTHER_LABEL]
		assert pd.isna(labels.iloc[4])
		assert order == ["a", OTHER_LABEL]

	def test_no_other_when_everything_fits(self):
		_, order = top_categories(["b", "a", "b"])
		assert order == ["b", "a"]

	def test_categorical_order_without_unused(self):
		values = pd.Categorical(
			["hi", "lo", "lo"], categories=["lo", "mid", "hi"]
		)
		_, order = top_categories(values)
		assert order == ["lo", "hi"]

	def test_weights_decide_what_is_common(self):
		_, order = top_categories(
			["a", "b", "b"], weights=[10.0, 1.0, 1.0], top_n=1
		)
		assert order == ["a", OTHER_LABEL]

	def test_labels_are_text(self):
		labels, order = top_categories([1, 2, 2])
		assert order == ["2", "1"]
		assert labels.tolist() == ["1", "2", "2"]


class TestShareTable:
	def test_rows_sum_to_one(self):
		table = share_table(
			pd.Series(["x", "y", "x", "x"], name="v"),
			pd.Series(["g1", "g1", "g2", "g2"], name="g"),
		)
		assert table.loc["g1"].tolist() == [0.5, 0.5]
		assert table.loc["g2"].tolist() == [1.0, 0.0]
		assert (table.index.name, table.columns.name) == ("g", "v")

	def test_weights(self):
		table = share_table(["x", "y"], ["g", "g"], weights=[3.0, 1.0])
		assert table.loc["g"].tolist() == [0.75, 0.25]

	def test_categorical_group_order(self):
		by = pd.Categorical(["b", "a"], categories=["b", "a"])
		assert list(share_table(["x", "y"], by).index) == ["b", "a"]

	def test_missing_rows_are_dropped(self):
		table = share_table(["x", None, "y"], ["g", "g", None])
		assert table.loc["g"].tolist() == [1.0]

	def test_nothing_left(self):
		with pytest.raises(ValueError, match="no rows"):
			share_table([None], ["g"])


class TestDistances:
	def test_ks_identical_and_disjoint(self):
		assert ks_distance([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == 0
		assert ks_distance([1.0, 2.0], [5.0, 6.0]) == 1

	def test_ks_half_shift(self):
		assert ks_distance([1.0, 2.0], [2.0, 3.0]) == pytest.approx(0.5)

	def test_ks_weights_match_repetition(self):
		first = np.array([1.0, 2.0, 3.0])
		second = np.array([2.0, 4.0])
		weighted = ks_distance(first, second, [2, 1, 1], [1, 3])
		repeated = ks_distance(
			np.repeat(first, [2, 1, 1]), np.repeat(second, [1, 3])
		)
		assert weighted == pytest.approx(repeated)

	def test_total_variation(self):
		first = pd.Series({"a": 0.5, "b": 0.5})
		second = pd.Series({"b": 0.5, "c": 0.5})
		assert total_variation(first, second) == pytest.approx(0.5)
		assert total_variation(first, first) == 0


class TestCramersV:
	def test_perfect_and_none(self):
		x = ["a", "a", "b", "b"] * 25
		assert cramers_v(x, x) == pytest.approx(1.0)
		y = ["p", "q"] * 50
		assert cramers_v(["a", "a", "b", "b"] * 25, y) == pytest.approx(0.0)

	def test_weights_match_repetition(self):
		x = np.array(["a", "a", "b", "b", "a"])
		y = np.array(["p", "q", "q", "q", "p"])
		w = np.array([1, 2, 1, 3, 2])
		assert cramers_v(x, y, w) == pytest.approx(
			cramers_v(np.repeat(x, w), np.repeat(y, w))
		)

	def test_single_category_is_undefined(self):
		assert np.isnan(cramers_v(["a", "a"], ["p", "q"]))


class TestCorrelationRatio:
	def test_groups_explain_everything(self):
		assert (
			correlation_ratio(["a", "a", "b", "b"], [1.0, 1.0, 5.0, 5.0]) == 1.0
		)

	def test_equal_group_means(self):
		assert (
			correlation_ratio(["a", "a", "b", "b"], [1.0, 3.0, 1.0, 3.0]) == 0.0
		)

	def test_weights_match_repetition(self):
		groups = np.array(["a", "a", "b", "b"])
		values = np.array([1.0, 2.0, 4.0, 3.0])
		w = np.array([1, 3, 2, 1])
		assert correlation_ratio(groups, values, w) == pytest.approx(
			correlation_ratio(np.repeat(groups, w), np.repeat(values, w))
		)

	def test_constant_values_are_undefined(self):
		assert np.isnan(correlation_ratio(["a", "b"], [2.0, 2.0]))
