"""Categorical columns over time: the share of each category per period."""

from matplotlib import pyplot as plt

from .. import plots
from ..core.coerce import resolve_series
from ..core.decorators import with_grid
from ..core.dtypes import CATEGORICAL
from ..core.labels import pretty_label, title_case
from ..core.outputs import GridOutput
from ..core.selection import excluded_names, select_columns
from ..core.timeutils import frequency_name, resolve_frequency, resolve_time
from ..core.validation import require_dataframe

DEFAULT_PANEL_SIZE = (8.0, 1.8)


@with_grid
def categories_over_time(
	df,
	columns=None,
	*,
	time=None,
	freq="auto",
	weights=None,
	top_n=8,
	column_types=None,
	color=None,
	panel_size=DEFAULT_PANEL_SIZE,
	figsize=None,
):
	"""Every categorical column over time, as stacked shares per period.

	Args:
		columns: Columns to plot; ``None`` uses every categorical column.
		time: Datetime column name, array of datetimes, or ``None`` for the
			``DatetimeIndex``.
		freq: Period length, such as ``"D"`` or ``"MS"``, or ``"auto"`` for
			at most 200 periods.
		weights: Column name or array of row weights.
		top_n: Categories kept per column; the rest are combined into a
			grey ``"(other)"`` band.
		column_types: ``{column: kind}`` type overrides.
		color: Colors for the categories (``None`` uses the style's cycle).
		panel_size, figsize: Size of each panel, or of the whole figure.
	"""
	require_dataframe(df, "df")
	times = resolve_time(df, time)
	weight_values = resolve_series(weights, df, "weights")
	selected, _ = select_columns(
		df,
		columns,
		(CATEGORICAL,),
		column_types=column_types,
		exclude=excluded_names(weights, time),
		function="categories_over_time",
	)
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
		plots.share_over_time(
			times,
			df[column],
			freq=freq,
			weights=weight_values,
			top_n=top_n,
			color=color,
			title="",
			xlabel="",
			ax=ax,
		)
		ax.set_title(pretty_label(column), loc="left")
		ax.set_ylabel("")
	period = f"per {title_case(frequency_name(freq))}"
	axes[-1].set_xlabel(f"{pretty_label(times.name)} ({period})")
	return GridOutput(result=None, fig=fig, axes=axes)
