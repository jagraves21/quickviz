"""Numeric helpers behind the plots. Everything here returns numbers, never
figures.

All functions accept optional ``weights`` (non-negative, same length as the
data). Missing values must be removed beforehand (see ``coerce.drop_missing``).
"""

import numpy as np
import pandas as pd

from .coerce import ensure_array, ensure_series
from .labels import category_label
from .type_checks import is_categorical_dtype
from .validation import (
	require_one_of,
	require_positive_int,
	require_positive_number,
	require_same_length,
)


def _values_and_weights(values, weights):
	values = ensure_array(values, dtype=float)
	if values.ndim != 1:
		raise ValueError(f"values must be 1D, got {values.ndim}D")
	if weights is None:
		return values, None
	weights = ensure_array(weights, dtype=float)
	require_same_length([values, weights], ["values", "weights"])
	if np.any(weights < 0):
		raise ValueError("weights must be non-negative")
	if not np.all(np.isfinite(weights)):
		raise ValueError("weights must be finite")
	return values, weights


def _require_values(values):
	if len(values) == 0:
		raise ValueError("values is empty")
	if not np.all(np.isfinite(values)):
		raise ValueError(
			"values contains NaN or infinite entries; drop them first"
		)


def weighted_mean(values, weights=None):
	values, weights = _values_and_weights(values, weights)
	_require_values(values)
	return float(np.average(values, weights=weights))


def weighted_std(values, weights=None):
	"""Population standard deviation, optionally weighted."""
	values, weights = _values_and_weights(values, weights)
	_require_values(values)
	mean = np.average(values, weights=weights)
	return float(np.sqrt(np.average((values - mean) ** 2, weights=weights)))


def effective_sample_size(weights, n=None):
	"""Kish's effective sample size; equals ``n`` when unweighted."""
	if weights is None:
		return float(n)
	weights = ensure_array(weights, dtype=float)
	total = weights.sum()
	return float(total**2 / np.sum(weights**2))


def weighted_quantile(values, quantiles, weights=None):
	"""Quantiles of ``values``.

	Unweighted, this is ``np.quantile`` (linear interpolation). Weighted, each
	value sits at the midpoint of its share of the total weight and quantiles
	are interpolated between those points.
	"""
	values, weights = _values_and_weights(values, weights)
	_require_values(values)
	quantiles = np.asarray(quantiles, dtype=float)
	if np.any((quantiles < 0) | (quantiles > 1)):
		raise ValueError("quantiles must be between 0 and 1")
	if weights is None:
		return np.quantile(values, quantiles)

	order = np.argsort(values)
	sorted_values = values[order]
	sorted_weights = weights[order]
	total = sorted_weights.sum()
	if total == 0:
		raise ValueError("weights sum to zero")
	positions = (np.cumsum(sorted_weights) - 0.5 * sorted_weights) / total
	return np.interp(quantiles, positions, sorted_values)


def histogram(
	values,
	bins="auto",
	weights=None,
	range=None,
	density=False,
	cumulative=False,
):
	"""Return ``(heights, edges)``.

	Bin edges are chosen from the unweighted values (numpy cannot pick bins
	automatically for weighted data); the counts then use the weights.
	"""
	values, weights = _values_and_weights(values, weights)
	_require_values(values)
	edges = np.histogram_bin_edges(values, bins=bins, range=range)
	heights, edges = np.histogram(
		values, bins=edges, weights=weights, density=density
	)
	if cumulative:
		heights = np.cumsum(heights)
		if density:
			heights = heights * np.diff(edges)
	return heights.astype(float), edges


def has_spread(values):
	"""True with at least two distinct finite values (so a KDE is possible)."""
	values = ensure_array(values, dtype=float)
	values = values[np.isfinite(values)]
	return values.size >= 2 and np.ptp(values) > 0


def kde_bandwidth(values, weights=None):
	"""Scott's rule bandwidth from the (weighted) std and effective size."""
	values, weights = _values_and_weights(values, weights)
	_require_values(values)
	n_eff = effective_sample_size(weights, n=len(values))
	return weighted_std(values, weights) * n_eff ** (-1 / 5)


def kde(values, weights=None, bandwidth=None, grid_size=256, cut=3.0):
	"""Gaussian kernel density estimate. Returns ``(grid, density)``.

	Uses linear binning onto a fine grid followed by convolution, so it stays
	fast for hundreds of thousands of points. The grid extends ``cut``
	bandwidths beyond the data. ``density`` integrates to about 1.
	"""
	values, weights = _values_and_weights(values, weights)
	_require_values(values)
	require_positive_int(grid_size, "grid_size")
	if not has_spread(values):
		raise ValueError("kde needs at least two distinct values")
	if bandwidth is None:
		bandwidth = kde_bandwidth(values, weights)
	require_positive_number(bandwidth, "bandwidth")

	if weights is None:
		weights = np.ones_like(values)
	total = weights.sum()
	if total == 0:
		raise ValueError("weights sum to zero")

	# Work on a grid padded by 4 bandwidths so the kernel tails are never cut
	# off, then report the density on the requested (cut-wide) grid.
	pad = 4 * bandwidth
	fine_low = values.min() - pad
	fine_high = values.max() + pad
	n_fine = max(4 * grid_size, 1024)
	fine_grid = np.linspace(fine_low, fine_high, n_fine)
	step = fine_grid[1] - fine_grid[0]

	# Linear binning: split each point's weight between its two nearest grid
	# points.
	position = (values - fine_low) / step
	left = np.clip(np.floor(position).astype(int), 0, n_fine - 2)
	fraction = position - left
	binned = np.bincount(
		left, weights=weights * (1 - fraction), minlength=n_fine
	)
	binned += np.bincount(
		left + 1, weights=weights * fraction, minlength=n_fine
	)

	half_width = min(int(np.ceil(pad / step)), (n_fine - 1) // 2)
	offsets = np.arange(-half_width, half_width + 1) * step
	kernel = np.exp(-0.5 * (offsets / bandwidth) ** 2) / (
		bandwidth * np.sqrt(2 * np.pi)
	)
	fine_density = np.convolve(binned, kernel, mode="same") / total

	grid = np.linspace(
		values.min() - cut * bandwidth,
		values.max() + cut * bandwidth,
		grid_size,
	)
	return grid, np.interp(grid, fine_grid, fine_density)


def box_stats(values, weights=None, whis=1.5, label=None):
	"""Summary for one box, in the dict format of ``Axes.bxp``.

	Whiskers reach the most extreme data within ``whis`` times the IQR of the
	quartiles; points beyond are fliers.
	"""
	values, weights = _values_and_weights(values, weights)
	_require_values(values)
	require_positive_number(whis, "whis")
	q1, median, q3 = weighted_quantile(values, [0.25, 0.5, 0.75], weights)
	iqr = q3 - q1
	low_fence = q1 - whis * iqr
	high_fence = q3 + whis * iqr
	inside = values[(values >= low_fence) & (values <= high_fence)]
	stats = {
		"med": float(median),
		"q1": float(q1),
		"q3": float(q3),
		"mean": weighted_mean(values, weights),
		"whislo": float(inside.min()) if inside.size else float(q1),
		"whishi": float(inside.max()) if inside.size else float(q3),
		"fliers": values[(values < low_fence) | (values > high_fence)],
	}
	if label is not None:
		stats["label"] = label
	return stats


def violin_stats(values, weights=None, grid_size=100):
	"""Summary for one violin, in the dict format of ``Axes.violin``.

	Returns ``None`` when the values have no spread (a violin cannot be drawn).
	"""
	values, weights = _values_and_weights(values, weights)
	_require_values(values)
	if not has_spread(values):
		return None
	coords, density = kde(values, weights=weights, grid_size=grid_size, cut=0.0)
	return {
		"coords": coords,
		"vals": density,
		"mean": weighted_mean(values, weights),
		"median": float(weighted_quantile(values, 0.5, weights)),
		"min": float(values.min()),
		"max": float(values.max()),
	}


COUNT_SORTS = ("auto", "count", "index", None)


def value_counts(
	values,
	weights=None,
	normalize=False,
	sort="count",
	top_n=None,
	dropna=False,
):
	"""Count (or sum the weights of) each category. Returns a Series.

	``top_n`` keeps the ``top_n`` most common categories, which are then
	ordered by ``sort``. ``sort="count"`` puts the largest first, ``"index"``
	sorts by category and ``None`` keeps order of first appearance
	(categorical dtypes keep their category order). ``"auto"`` keeps the
	category order of categorical dtypes, sorts numbers and booleans by
	value, and sorts anything else (such as text) by count. Missing values
	form their own category, last, unless ``dropna``.
	"""
	require_one_of(sort, COUNT_SORTS, "sort")
	if top_n is not None:
		require_positive_int(top_n, "top_n")
	series = ensure_series(values, arg_name="values")
	if sort == "auto":
		sort = _auto_sort(series.dtype)

	if weights is None:
		counts = series.value_counts(dropna=dropna, sort=False)
	else:
		weights = ensure_series(weights, index=series.index, arg_name="weights")
		keep_category_order = is_categorical_dtype(series.dtype)
		counts = weights.groupby(
			series, dropna=dropna, observed=False, sort=keep_category_order
		).sum()
		counts.name = "count"

	if normalize:
		total = counts.sum()
		counts = counts / total if total else counts.astype(float)

	if top_n is not None:
		most_common = (
			counts.sort_values(ascending=False, kind="stable").head(top_n).index
		)
		keep = counts.index.isin(most_common)
		if most_common.hasnans:  # isin never matches a missing value
			keep |= counts.index.isna()
		counts = counts[keep]

	if sort == "count":
		counts = counts.sort_values(ascending=False, kind="stable")
	elif sort == "index":
		counts = counts.sort_index()
	return counts


def _auto_sort(dtype):
	if is_categorical_dtype(dtype):
		return None
	if pd.api.types.is_numeric_dtype(dtype) or pd.api.types.is_bool_dtype(
		dtype
	):
		return "index"
	return "count"


CORRELATION_METHODS = ("pearson", "spearman")


def correlation_matrix(df, method="pearson", weights=None):
	"""Pairwise correlation of the numeric DataFrame ``df``.

	Unweighted, this is ``df.corr`` (pairwise complete observations). Weighted
	Pearson uses weighted covariances; weighted Spearman applies weighted
	Pearson to the (unweighted) ranks.
	"""
	require_one_of(method, CORRELATION_METHODS, "method")
	if weights is None:
		return df.corr(method=method)

	weights = ensure_series(weights, index=df.index, arg_name="weights")
	data = df.rank() if method == "spearman" else df
	columns = list(df.columns)
	matrix = pd.DataFrame(np.eye(len(columns)), index=columns, columns=columns)

	for i, first in enumerate(columns):
		for second in columns[i + 1 :]:
			mask = data[first].notna() & data[second].notna() & weights.notna()
			x = data[first][mask].to_numpy(dtype=float)
			y = data[second][mask].to_numpy(dtype=float)
			w = weights[mask].to_numpy(dtype=float)
			value = _weighted_pearson(x, y, w)
			matrix.loc[first, second] = value
			matrix.loc[second, first] = value
	return matrix


def _weighted_pearson(x, y, w):
	if len(x) < 2 or w.sum() == 0:
		return np.nan
	x_centered = x - np.average(x, weights=w)
	y_centered = y - np.average(y, weights=w)
	cov = np.average(x_centered * y_centered, weights=w)
	var_x = np.average(x_centered**2, weights=w)
	var_y = np.average(y_centered**2, weights=w)
	if var_x == 0 or var_y == 0:
		return np.nan
	return float(cov / np.sqrt(var_x * var_y))


def sample_indices(n, max_points, seed=0):
	"""Sorted positions of a random sample of up to ``max_points`` of ``n``."""
	require_positive_int(max_points, "max_points")
	if n <= max_points:
		return np.arange(n)
	rng = np.random.default_rng(seed)
	return np.sort(rng.choice(n, size=max_points, replace=False))


def group_values(values, by, weights=None):
	"""Split ``values`` (and ``weights``) by the categories in ``by``.

	Returns a list of ``(label, values, weights)`` with numpy arrays, in
	category order for categorical dtypes and sorted order otherwise. Rows
	where ``by`` is missing are dropped. ``weights`` entries are ``None``
	when unweighted.
	"""
	values = ensure_series(values, arg_name="values")
	by = ensure_series(by, index=values.index, arg_name="by")
	if weights is not None:
		weights = ensure_series(weights, index=values.index, arg_name="weights")

	present = by.notna().to_numpy()
	frame = pd.DataFrame({"values": values.to_numpy()[present]})
	if weights is not None:
		frame["weights"] = weights.to_numpy()[present]
	keys = by[present].reset_index(drop=True)

	groups = []
	for key, group in frame.groupby(keys, observed=True, sort=True):
		group_weights = None if weights is None else group["weights"].to_numpy()
		groups.append(
			(category_label(key), group["values"].to_numpy(), group_weights)
		)
	return groups


def autocorrelation(values, max_lag=40):
	"""Sample autocorrelation at lags ``0..max_lag``. Returns ``(lags, acf)``.

	Values are taken in order and assumed evenly spaced. Missing values are
	allowed: pairs involving one are skipped, and the result is scaled by the
	number of present values, as in the usual (biased) estimator. ``max_lag``
	is capped at one less than the number of values.
	"""
	require_positive_int(max_lag, "max_lag")
	values = ensure_array(values, dtype=float)
	if values.ndim != 1:
		raise ValueError(f"values must be 1D, got {values.ndim}D")
	present = np.isfinite(values)
	n = int(present.sum())
	if n < 2:
		raise ValueError("autocorrelation needs at least two values")
	centered = np.where(present, values - values[present].mean(), 0.0)
	variance = np.sum(centered**2) / n
	if variance == 0:
		raise ValueError("autocorrelation needs values that vary")

	max_lag = min(max_lag, len(values) - 1)
	lags = np.arange(max_lag + 1)
	acf = np.array(
		[
			np.sum(centered[: len(values) - lag] * centered[lag:]) / n
			for lag in lags
		]
	)
	return lags, acf / variance


def acf_confidence(n, level=0.95):
	"""Half-width of the band where white-noise autocorrelations fall."""
	z = {0.9: 1.645, 0.95: 1.96, 0.99: 2.576}.get(level)
	if z is None:
		raise ValueError("level must be 0.9, 0.95 or 0.99")
	return z / np.sqrt(n)


OTHER_LABEL = "(other)"


def top_categories(values, weights=None, top_n=None, other_label=OTHER_LABEL):
	"""``values`` as text labels, with all but the ``top_n`` most common (by
	count or weight) replaced by ``other_label``. Missing stays missing.

	Returns ``(labels, order)``: a Series of labels, and the label order to
	use (categorical dtypes keep their category order, anything else is most
	common first; ``other_label`` comes last).
	"""
	values = ensure_series(values, arg_name="values")
	if top_n is not None:
		require_positive_int(top_n, "top_n")
	counts = value_counts(values, weights=weights, sort="count", dropna=True)
	counts = counts[counts > 0]
	kept = counts.index if top_n is None else counts.index[:top_n]
	if is_categorical_dtype(values.dtype):
		kept = [c for c in values.cat.categories if c in set(kept)]
	text = values.map(category_label, na_action="ignore").astype(object)
	labels = text.where(values.isin(list(kept)) | values.isna(), other_label)
	order = [category_label(value) for value in kept]
	if (labels == other_label).any() and other_label not in order:
		order.append(other_label)
	return labels.rename(values.name), order


def share_table(values, by, weights=None, top_n=None):
	"""Share of each category of ``values`` within each group of ``by``.

	Returns a DataFrame with one row per group (categorical order, else
	sorted) and one column per category of ``values`` (see
	``top_categories``); each row sums to 1. Rows where either input is
	missing are dropped.
	"""
	values = ensure_series(values, arg_name="values")
	by = ensure_series(by, index=values.index, arg_name="by")
	weights = (
		pd.Series(1.0, index=values.index)
		if weights is None
		else ensure_series(weights, index=values.index, arg_name="weights")
	)
	used = by.notna() & weights.notna()
	values, by, weights = values[used], by[used], weights[used]
	labels, order = top_categories(values, weights, top_n)
	frame = pd.DataFrame(
		{"group": by, "category": labels, "weight": weights.astype(float)}
	).dropna(subset=["group", "category", "weight"])
	if frame.empty:
		raise ValueError("no rows where both values and by are present")
	table = (
		frame.groupby(["group", "category"], observed=True, sort=True)["weight"]
		.sum()
		.unstack(fill_value=0.0)
		.reindex(columns=order, fill_value=0.0)
	)
	totals = table.sum(axis=1)
	table = table.div(totals.where(totals > 0), axis=0)
	table.index = [category_label(group) for group in table.index]
	table.index.name = by.name
	table.columns.name = values.name
	return table


def ks_distance(first, second, first_weights=None, second_weights=None):
	"""Largest gap between two (weighted) cumulative distributions: 0 means
	identical, 1 means no overlap (the Kolmogorov-Smirnov statistic)."""
	first, first_weights = _values_and_weights(first, first_weights)
	second, second_weights = _values_and_weights(second, second_weights)
	_require_values(first)
	_require_values(second)
	grid = np.union1d(first, second)
	return float(
		np.max(
			np.abs(
				_weighted_cdf(first, first_weights, grid)
				- _weighted_cdf(second, second_weights, grid)
			)
		)
	)


def _weighted_cdf(values, weights, grid):
	order = np.argsort(values)
	sorted_values = values[order]
	sorted_weights = np.ones_like(values) if weights is None else weights[order]
	cumulative = np.cumsum(sorted_weights)
	total = cumulative[-1]
	if total == 0:
		raise ValueError("weights sum to zero")
	positions = np.searchsorted(sorted_values, grid, side="right")
	return np.where(positions > 0, cumulative[positions - 1] / total, 0.0)


def total_variation(first, second):
	"""Half the summed absolute difference of two share Series (aligned on
	their index): 0 means identical, 1 means no common category."""
	first = ensure_series(first, arg_name="first")
	second = ensure_series(second, arg_name="second")
	first, second = first.align(second, fill_value=0.0)
	return float(0.5 * np.abs(first - second).sum())


def cramers_v(first, second, weights=None):
	"""Strength of association between two categorical variables, 0 to 1."""
	table = _contingency(first, second, weights)
	total = table.to_numpy().sum()
	rows, columns = table.shape
	if total == 0 or min(rows, columns) < 2:
		return np.nan
	expected = np.outer(table.sum(axis=1), table.sum(axis=0)) / total
	chi2 = np.sum((table.to_numpy() - expected) ** 2 / expected)
	return float(np.sqrt(chi2 / total / (min(rows, columns) - 1)))


def _contingency(first, second, weights):
	first = ensure_series(first, arg_name="first")
	second = ensure_series(second, index=first.index, arg_name="second")
	weights = (
		pd.Series(1.0, index=first.index)
		if weights is None
		else ensure_series(weights, index=first.index, arg_name="weights")
	)
	frame = pd.DataFrame(
		{"first": first, "second": second, "weight": weights.astype(float)}
	).dropna()
	return (
		frame.groupby(["first", "second"], observed=True)["weight"]
		.sum()
		.unstack(fill_value=0.0)
	)


def correlation_ratio(categories, values, weights=None):
	"""How much of a numeric variable's spread is explained by a categorical
	one: eta, 0 (group means all equal) to 1 (groups do not overlap)."""
	values = ensure_series(values, arg_name="values")
	categories = ensure_series(
		categories, index=values.index, arg_name="categories"
	)
	weights = (
		pd.Series(1.0, index=values.index)
		if weights is None
		else ensure_series(weights, index=values.index, arg_name="weights")
	)
	frame = pd.DataFrame(
		{
			"group": categories,
			"value": values.astype(float),
			"weight": weights.astype(float),
		}
	).dropna()
	total_weight = frame["weight"].sum()
	if total_weight == 0:
		return np.nan
	mean = np.average(frame["value"], weights=frame["weight"])
	total = np.sum(frame["weight"] * (frame["value"] - mean) ** 2)
	if total == 0:
		return np.nan
	sums = (
		frame.assign(weighted=frame["value"] * frame["weight"])
		.groupby("group", observed=True)[["weighted", "weight"]]
		.sum()
	)
	group_means = sums["weighted"] / sums["weight"]
	between = np.sum(sums["weight"] * (group_means - mean) ** 2)
	return float(np.sqrt(between / total))
