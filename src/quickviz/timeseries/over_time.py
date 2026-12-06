"""Numeric columns plotted against time, one panel each."""

from matplotlib import pyplot as plt

from .. import plots
from ..core.coerce import resolve_series
from ..core.colors import resolve_column_colors
from ..core.decorators import with_grid
from ..core.dtypes import NUMERIC
from ..core.labels import pretty_label, title_case
from ..core.outputs import GridOutput
from ..core.selection import excluded_names, select_columns
from ..core.timeutils import (
	frequency_name,
	resample,
	resolve_frequency,
	resolve_time,
)
from ..core.validation import require_dataframe

DEFAULT_PANEL_SIZE = (8.0, 1.8)


@with_grid
def over_time(
	df,
	columns=None,
	*,
	time=None,
	freq=None,
	how="mean",
	weights=None,
	rolling=None,
	column_types=None,
	color=None,
	panel_size=DEFAULT_PANEL_SIZE,
	figsize=None,
):
	"""Every numeric column against time, stacked on one shared time axis.

	Args:
		columns: Columns to plot; ``None`` uses every numeric column.
		time: Datetime column name, array of datetimes, or ``None`` for the
			``DatetimeIndex``.
		freq: Aggregate into regular periods first: a pandas frequency such
			as ``"h"``, ``"D"`` or ``"MS"``, or ``"auto"`` to pick one giving
			at most 200 periods. ``None`` plots every row.
		how: Aggregation per period: ``"mean"``, ``"median"``, ``"sum"``,
			``"min"``, ``"max"`` or ``"count"``.
		weights: Column name or array; makes ``"mean"`` a weighted mean and
			``"sum"``/``"count"`` sum the weights. Needs ``freq``.
		rolling: Also draw a rolling mean: a number of points or a time span
			such as ``"7D"``.
		column_types: ``{column: kind}`` type overrides.
		color: One color spec, or ``{column: spec}``.
		panel_size, figsize: Size of each panel, or of the whole figure.
	"""
	require_dataframe(df, "df")
	times = resolve_time(df, time)
	if weights is not None and freq is None:
		raise ValueError("weights need freq=... so values can be averaged")
	weight_values = resolve_series(weights, df, "weights")
	selected, _ = select_columns(
		df,
		columns,
		(NUMERIC,),
		column_types=column_types,
		exclude=excluded_names(weights, time),
		function="over_time",
	)
	colors = resolve_column_colors(color, selected)
	if freq is not None:
		freq = resolve_frequency(freq, times)

	n = len(selected)
	fig, grid = plt.subplots(
		n,
		1,
		sharex=True,
		squeeze=False,
		figsize=figsize or (panel_size[0], panel_size[1] * n),
		layout="constrained",
	)
	axes = list(grid[:, 0])
	for ax, column in zip(axes, selected, strict=True):
		if freq is None:
			when, values = times, df[column]
		else:
			values = resample(times, df[column], freq, how, weight_values)
			when = values.index.to_series()
		plots.time_line(
			when,
			values,
			rolling=rolling,
			color=colors[column],
			title="",
			xlabel="",
			ylabel="",
			ax=ax,
		)
		ax.set_title(pretty_label(column), loc="left")

	time_label = pretty_label(times.name)
	if freq is not None:
		time_label = (
			f"{time_label} ({title_case(f'{frequency_name(freq)} {how}')})"
		)
	axes[-1].set_xlabel(time_label)
	return GridOutput(result=None, fig=fig, axes=axes)
