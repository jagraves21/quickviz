"""Autocorrelation of a numeric column in time order."""

import numpy as np

from .. import plots
from ..core.decorators import with_ax
from ..core.dtypes import NUMERIC
from ..core.selection import select_columns
from ..core.timeutils import (
	frequency_name,
	resample,
	resolve_frequency,
	resolve_time,
)
from ..core.validation import require_dataframe


@with_ax(figsize=(5.0, 3.0))
def autocorrelation(
	df,
	column,
	*,
	time=None,
	freq=None,
	how="mean",
	max_lag=40,
	color=None,
	title=None,
	ax,
):
	"""Autocorrelation of ``column``, with a band for what noise would give.

	Autocorrelation assumes evenly spaced values. With ``freq=None`` the rows
	are only sorted by time, so lags count rows; for irregular data pass
	``freq`` (or ``"auto"``) to aggregate into regular periods first, which
	makes lags count periods.

	Args:
		column: Numeric column.
		time: Datetime column name, array of datetimes, or ``None`` for the
			``DatetimeIndex``.
		freq: Optional regular period, such as ``"h"`` or ``"D"``, or
			``"auto"``.
		how: Aggregation per period when ``freq`` is given.
		max_lag: Largest lag shown.
		color: Bar color.
		title: Title; ``None`` uses "<column> autocorrelation".
	"""
	require_dataframe(df, "df")
	(column,), _ = select_columns(
		df, [column], (NUMERIC,), function="autocorrelation"
	)
	times = resolve_time(df, time)
	if freq is None:
		present = times.notna().to_numpy()
		order = np.argsort(times.to_numpy()[present], kind="stable")
		values = df[column][present].iloc[order]
		lag_unit = "rows"
	else:
		freq = resolve_frequency(freq, times)
		values = resample(times, df[column], freq, how)
		lag_unit = f"{frequency_name(freq)}s"
	plots.acf(
		values,
		max_lag=max_lag,
		color=color,
		title=title,
		xlabel=f"Lag ({lag_unit})",
		ax=ax,
	)
