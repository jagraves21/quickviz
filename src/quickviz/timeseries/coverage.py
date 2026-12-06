"""How many rows fall in each period of time, to spot gaps and bursts."""

from matplotlib import dates as mdates
import pandas as pd

from ..core.coerce import resolve_series
from ..core.colors import resolve_colors
from ..core.decorators import with_ax
from ..core.labels import title_case
from ..core.timeutils import (
	frequency_name,
	resample,
	resolve_frequency,
	resolve_time,
	set_date_axis,
)
from ..core.validation import require_dataframe

BAR_FILL = 0.9


@with_ax(figsize=(7.0, 2.5))
def coverage(
	df,
	*,
	time=None,
	freq="auto",
	weights=None,
	color=None,
	title=None,
	ax,
):
	"""Bars of the number of rows in each period of time.

	Periods with no rows show as gaps, and their count is noted in the corner.

	Args:
		time: Datetime column name, array of datetimes, or ``None`` for the
			``DatetimeIndex``.
		freq: Period length, such as ``"h"``, ``"D"`` or ``"MS"``; ``"auto"``
			picks one giving at most 200 periods.
		weights: Column name or array; bars then show the summed weight.
		color: Bar color.
		title: Title; ``None`` leaves it empty.
	"""
	require_dataframe(df, "df")
	times = resolve_time(df, time)
	weight_values = resolve_series(weights, df, "weights")
	freq = resolve_frequency(freq, times)
	rows = pd.Series(1.0, index=df.index, name="rows")
	counts = resample(times, rows, freq, how="count", weights=weight_values)

	starts = counts.index
	ends = starts + pd.tseries.frequencies.to_offset(freq)
	left = mdates.date2num(starts.to_numpy())
	widths = mdates.date2num(ends.to_numpy()) - left
	ax.bar(
		left,
		counts.to_numpy(),
		width=widths * BAR_FILL,
		align="edge",
		color=resolve_colors(color, 1),
	)
	ax.xaxis_date()
	set_date_axis(ax)
	ax.grid(False, axis="x")

	period = frequency_name(freq)
	measure = "Weight" if weights is not None else "Rows"
	ax.set_ylabel(title_case(f"{measure} per {period}"))
	empty = int((counts == 0).sum())
	if empty:
		ax.set_title(
			f"{empty:,} empty {period}{'' if empty == 1 else 's'}",
			loc="right",
			fontsize="x-small",
			color="0.35",
		)
	ax.set_title("" if title is None else title)
