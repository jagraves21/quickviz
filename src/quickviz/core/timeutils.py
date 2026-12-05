"""Helpers for time-indexed data: the time column, resampling, date axes."""

from matplotlib import dates as mdates
import pandas as pd

from .coerce import align_to_index, ensure_series
from .stats import top_categories
from .type_checks import is_string
from .validation import (
	require_columns,
	require_dataframe,
	require_one_of,
	require_positive_int,
)

# Resampling frequencies, shortest first, with their approximate length.
# Weeks use "7D" because pandas labels "W" bins by their end, not their start.
FREQUENCIES = (
	("min", pd.Timedelta(minutes=1)),
	("h", pd.Timedelta(hours=1)),
	("D", pd.Timedelta(days=1)),
	("7D", pd.Timedelta(weeks=1)),
	("MS", pd.Timedelta(days=30.44)),
	("QS", pd.Timedelta(days=91.31)),
	("YS", pd.Timedelta(days=365.25)),
)
FREQUENCY_NAMES = {
	"min": "minute",
	"h": "hour",
	"D": "day",
	"7D": "week",
	"W": "week",
	"MS": "month",
	"QS": "quarter",
	"YS": "year",
}
DEFAULT_MAX_PERIODS = 200
AGGREGATIONS = ("mean", "median", "sum", "min", "max", "count")


def is_datetime(series):
	return pd.api.types.is_datetime64_any_dtype(series.dtype)


def resolve_time(df, time=None, arg_name="time"):
	"""Return the time of each row as a datetime Series aligned to ``df``.

	``time`` is a column name, an array of datetimes (one per row), or
	``None`` to use the DataFrame's ``DatetimeIndex``.
	"""
	require_dataframe(df, "df")
	if time is None:
		if not is_datetime(df.index.to_series()):
			raise TypeError(
				"df has no DatetimeIndex; pass time=<name of a datetime column>"
			)
		values = pd.Series(df.index, index=df.index, name=df.index.name)
	elif is_string(time):
		require_columns(df, [time], arg_name)
		values = df[time]
	else:
		values = align_to_index(time, df.index, arg_name, reference_name="df")

	if not is_datetime(values):
		raise TypeError(
			f"{arg_name} must hold datetimes, got dtype {values.dtype}; "
			"convert it with pd.to_datetime first"
		)
	if values.name is None:
		values = values.rename("time")
	return values


def time_column_name(time):
	"""The column used as time, so DataFrame-level plots can skip it."""
	return time if is_string(time) else None


def auto_frequency(start, end, max_periods=DEFAULT_MAX_PERIODS):
	"""The shortest standard frequency with at most ``max_periods`` periods."""
	require_positive_int(max_periods, "max_periods")
	span = pd.Timestamp(end) - pd.Timestamp(start)
	for alias, length in FREQUENCIES:
		if span / length <= max_periods:
			return alias
	return FREQUENCIES[-1][0]


def frequency_name(freq):
	"""Readable name of a frequency alias: ``"D"`` -> ``"day"``."""
	return FREQUENCY_NAMES.get(freq, freq)


def resolve_frequency(freq, time):
	"""``"auto"`` picks a frequency from the data's time span; others pass."""
	if freq != "auto":
		return freq
	present = time.dropna()
	if present.empty:
		raise ValueError("time has no values")
	return auto_frequency(present.min(), present.max())


def resample(time, values, freq, how="mean", weights=None):
	"""Aggregate ``values`` into regular periods of length ``freq``.

	Returns a Series indexed by the start of each period, with every period
	between the first and last present (empty ones are NaN, or 0 for
	``"count"`` and ``"sum"``). With ``weights``, ``"mean"`` is a weighted
	mean, and ``"sum"`` and ``"count"`` add up the weights.
	"""
	require_one_of(how, AGGREGATIONS, "how")
	values = ensure_series(values, arg_name="values")
	time = ensure_series(time, index=values.index, arg_name="time")
	columns = {"value": values.to_numpy()}
	if weights is not None:
		if how not in ("mean", "sum", "count"):
			raise ValueError(
				f'weights work with how="mean", "sum" or "count", not {how!r}'
			)
		weights = ensure_series(weights, index=values.index, arg_name="weights")
		columns["weight"] = weights.to_numpy(dtype=float)
	frame = pd.DataFrame(columns, index=pd.DatetimeIndex(time.to_numpy()))
	frame = frame[frame.index.notna()]

	if weights is None:
		periods = frame["value"].resample(freq)
		result = periods.count() if how == "count" else periods.agg(how)
		return result.rename(values.name)

	used = frame["value"].notna() & frame["weight"].notna()
	frame["weight"] = frame["weight"].where(used, 0.0)
	frame["weighted"] = (frame["value"] * frame["weight"]).where(used, 0.0)
	sums = frame[["weighted", "weight"]].resample(freq).sum()
	if how == "count":
		result = sums["weight"]
	elif how == "sum":
		result = sums["weighted"]
	else:
		result = sums["weighted"] / sums["weight"].where(sums["weight"] > 0)
	return result.rename(values.name)


def category_shares(time, values, freq, weights=None, top_n=None):
	"""Share of each category of ``values`` in each period of length ``freq``.

	Returns a DataFrame indexed by period start, one column per category
	(see ``stats.top_categories``), each row summing to 1. Periods with no
	rows are all NaN. Rows with a missing time, value or weight are dropped.
	"""
	values = ensure_series(values, arg_name="values")
	time = ensure_series(time, index=values.index, arg_name="time")
	weights = (
		pd.Series(1.0, index=values.index)
		if weights is None
		else ensure_series(weights, index=values.index, arg_name="weights")
	)
	labels, order = top_categories(values, weights, top_n)
	frame = pd.DataFrame(
		{
			"category": labels.to_numpy(),
			"weight": weights.to_numpy(dtype=float),
		},
		index=pd.DatetimeIndex(time.to_numpy()),
	)
	frame = frame[frame.index.notna()].dropna()
	if frame.empty:
		raise ValueError("no rows with a time, a value and a weight")
	weighted = (
		pd.get_dummies(frame["category"], dtype=float)
		.reindex(columns=order, fill_value=0.0)
		.mul(frame["weight"], axis=0)
	)
	sums = weighted.resample(freq).sum()
	totals = sums.sum(axis=1)
	shares = sums.div(totals.where(totals > 0), axis=0)
	shares.columns.name = values.name
	return shares


def set_date_axis(ax, axis="x"):
	"""Readable date ticks: concise labels that adapt to the zoom level."""
	require_one_of(axis, ("x", "y"), "axis")
	target = ax.xaxis if axis == "x" else ax.yaxis
	locator = mdates.AutoDateLocator()
	target.set_major_locator(locator)
	target.set_major_formatter(mdates.ConciseDateFormatter(locator))
