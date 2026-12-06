"""Single-axes plots for values ordered in time: time_line and acf."""

from matplotlib import dates as mdates
from matplotlib.colors import to_rgba
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from ..core.coerce import ensure_series, prepare_series
from ..core.colors import resolve_category_colors, resolve_colors
from ..core.decorators import with_ax
from ..core.labels import pretty_label, title_case
from ..core.stats import OTHER_LABEL, acf_confidence, autocorrelation
from ..core.timeutils import (
	category_shares,
	frequency_name,
	is_datetime,
	resolve_frequency,
	set_date_axis,
)
from ..core.type_checks import is_integer, is_string
from ..core.validation import require_numeric

RAW_ALPHA_WITH_ROLLING = 0.35
GAP_FACTOR = 3


@with_ax(figsize=(6.0, 3.0))
def time_line(
	time,
	values,
	*,
	rolling=None,
	break_gaps=True,
	color=None,
	marker=None,
	title=None,
	xlabel=None,
	ylabel=None,
	ax,
):
	"""Line of ``values`` over ``time``.

	Points are sorted by time. Missing values leave a gap in the line, and so
	(with ``break_gaps``) does any jump in time of more than 3 times the
	typical spacing, so holes in the data stay visible.

	Args:
		time: Datetimes (or numbers), one per value.
		values: Numeric Series or array.
		rolling: Also draw a rolling mean: a number of points (``24``) or,
			for datetimes, a time span (``"7D"``). The raw line is then drawn
			lighter underneath. The mean is not drawn where values are missing,
			nor (for a number of points) until half a window is available.
		break_gaps: Break the line where the time jumps unusually far.
		color: Line color.
		marker: Optional matplotlib marker such as ``"o"``.
		title, xlabel, ylabel: Text; ``None`` uses defaults, ``""`` blanks it.
	"""
	values, time = prepare_series(
		values, time, names=("values", "time"), dropna=False
	)
	require_numeric(values, "values")
	keep = time.notna()
	values, time = values[keep], time[keep]
	if len(values) == 0:
		raise ValueError("no values with a time")

	order = np.argsort(time.to_numpy(), kind="stable")
	time = time.iloc[order]
	values = values.iloc[order]
	line_color = resolve_colors(color, 1)[0]

	x = time.to_numpy()
	y = values.to_numpy(dtype=float)
	smooth = None
	if rolling is not None:
		smooth = _rolling_mean(time, values, rolling)
		smooth[np.isnan(y)] = np.nan
	if break_gaps:
		x, y, smooth = _break_gaps(x, y, smooth)

	raw_alpha = 1.0 if rolling is None else RAW_ALPHA_WITH_ROLLING
	ax.plot(
		x,
		y,
		color=to_rgba(line_color, raw_alpha),
		marker=marker,
		linewidth=1.0,
	)
	if smooth is not None:
		ax.plot(x, smooth, color=line_color, linewidth=1.8)

	if is_datetime(time):
		set_date_axis(ax)
	ax.set_title("" if title is None else title)
	ax.set_xlabel(pretty_label(time.name) if xlabel is None else xlabel)
	ax.set_ylabel(pretty_label(values.name) if ylabel is None else ylabel)


def _break_gaps(x, y, smooth):
	"""Insert a missing point wherever x jumps by over GAP_FACTOR times the
	typical (median) step, so lines are not drawn across the gap."""
	if len(x) < 3:
		return x, y, smooth
	steps = np.diff(x)
	numeric_steps = (
		steps.astype("timedelta64[ns]").astype(np.int64)
		if (np.issubdtype(steps.dtype, np.timedelta64))
		else steps.astype(float)
	)
	positive = numeric_steps[numeric_steps > 0]
	if positive.size == 0:
		return x, y, smooth
	gaps = np.flatnonzero(numeric_steps > GAP_FACTOR * np.median(positive))
	if gaps.size == 0:
		return x, y, smooth
	midpoints = x[gaps] + steps[gaps] / 2
	x = np.insert(x, gaps + 1, midpoints)
	y = np.insert(y, gaps + 1, np.nan)
	if smooth is not None:
		smooth = np.insert(smooth, gaps + 1, np.nan)
	return x, y, smooth


def _rolling_mean(time, values, window):
	if is_integer(window):
		if window <= 0:
			raise ValueError(f"rolling must be positive, got {window}")
		series = values.reset_index(drop=True).astype(float)
		# Wait for half a window so the first points are not single raw values.
		smooth = series.rolling(window, min_periods=max(1, window // 2)).mean()
		return smooth.to_numpy(copy=True)
	if is_string(window):
		if not is_datetime(time):
			raise ValueError("a time-span rolling window needs datetime times")
		series = values.astype(float).set_axis(time.to_numpy())
		return series.rolling(window, min_periods=1).mean().to_numpy(copy=True)
	raise TypeError(
		"rolling must be a number of points or a time span such as '7D', "
		f"got {type(window).__name__}"
	)


@with_ax(figsize=(5.0, 3.0))
def acf(
	values,
	*,
	max_lag=40,
	color=None,
	title=None,
	xlabel=None,
	ylabel=None,
	ax,
):
	"""Autocorrelation of ``values`` (in order, assumed evenly spaced).

	Bars show the correlation of the series with itself shifted by each lag.
	The shaded band is where 95% of lags would fall for random noise, so bars
	outside it suggest real structure (trend, cycles).

	Args:
		values: Numeric Series or array, in time order.
		max_lag: Largest lag shown.
		color: Bar color.
		title, xlabel, ylabel: Text; ``None`` uses defaults, ``""`` blanks it.
	"""
	values = ensure_series(values, arg_name="values")
	require_numeric(values, "values")
	lags, correlations = autocorrelation(values.to_numpy(dtype=float), max_lag)
	bar_color = resolve_colors(color, 1)[0]

	band = acf_confidence(int(values.notna().sum()))
	ax.axhspan(-band, band, color="0.85", zorder=0, linewidth=0)
	ax.axhline(0, color="0.4", linewidth=0.8)
	ax.vlines(lags, 0, correlations, color=bar_color, linewidth=1.5)
	ax.plot(lags, correlations, "o", color=bar_color, markersize=3)
	ax.set_xlim(-0.5, lags[-1] + 0.5)
	ax.set_ylim(min(-1.0, correlations.min() * 1.1), 1.05)
	ax.grid(False, axis="x")

	name = pretty_label(values.name)
	default_title = f"{name} Autocorrelation" if name else "Autocorrelation"
	ax.set_title(default_title if title is None else title)
	ax.set_xlabel("Lag" if xlabel is None else xlabel)
	ax.set_ylabel("Autocorrelation" if ylabel is None else ylabel)


@with_ax(figsize=(7.0, 3.0))
def share_over_time(
	time,
	values,
	*,
	freq="auto",
	weights=None,
	top_n=8,
	color=None,
	legend=True,
	title=None,
	xlabel=None,
	ylabel=None,
	ax,
):
	"""Stacked shares of each category of ``values`` in each period of time.

	Each period's stack adds up to 100%; periods with no rows are left empty,
	so gaps stay visible.

	Args:
		time: Datetimes, one per value.
		values: Categories (any type).
		freq: Period length, such as ``"D"`` or ``"MS"``, or ``"auto"`` for
			at most 200 periods.
		weights: Optional weight per row.
		top_n: Keep the ``top_n`` most common categories; the rest are
			combined into a grey ``"(other)"`` band.
		color: Colors for the categories (``None`` uses the style's cycle).
		legend: Show the categories in a legend to the right.
		title, xlabel, ylabel: Text; ``None`` uses defaults, ``""`` blanks it.
	"""
	values, time, weights = prepare_series(
		values, time, weights, names=("values", "time", "weights"), dropna=False
	)
	freq = resolve_frequency(freq, time)
	shares = category_shares(time, values, freq, weights=weights, top_n=top_n)

	starts = shares.index
	end = starts[-1] + pd.tseries.frequencies.to_offset(freq)
	edges = mdates.date2num(starts.append(pd.DatetimeIndex([end])).to_numpy())
	colors = resolve_category_colors(shares.columns, color, OTHER_LABEL)
	base = np.zeros(len(shares))
	for category, rgba in zip(shares.columns, colors, strict=True):
		share = shares[category].fillna(0.0).to_numpy()
		top = base + share
		ax.stairs(
			top, edges, baseline=base, fill=True, color=rgba, label=category
		)
		base = top

	ax.set_xlim(edges[0], edges[-1])
	ax.set_ylim(0, 1)
	ax.xaxis_date()
	set_date_axis(ax)
	ax.yaxis.set_major_formatter(PercentFormatter(1.0))
	ax.grid(False)
	if legend:
		ax.legend(
			title=pretty_label(values.name) or None,
			loc="upper left",
			bbox_to_anchor=(1.02, 1.0),
			borderaxespad=0,
			fontsize="small",
			title_fontsize="small",
		)
	ax.set_title("" if title is None else title)
	period = f"per {title_case(frequency_name(freq))}"
	default_xlabel = f"{pretty_label(time.name)} ({period})"
	ax.set_xlabel(default_xlabel if xlabel is None else xlabel)
	ax.set_ylabel("Share" if ylabel is None else ylabel)
