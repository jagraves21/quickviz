"""One call for a first look at a whole DataFrame."""

import pandas as pd

from .core.decorators import with_grid
from .core.dtypes import CATEGORICAL, NUMERIC, infer_column_types
from .core.notebook import show_table
from .core.outputs import GridOutput
from .core.selection import excluded_names
from .core.timeutils import is_datetime
from .core.validation import require_dataframe
from .tabular.distributions import DEFAULT_TOP_N, distributions
from .tabular.missing import missing
from .tabular.relationships import correlations
from .tabular.summary import readable_summary, summary
from .tabular.target import target as target_plot
from .timeseries.categories_over_time import categories_over_time
from .timeseries.coverage import coverage
from .timeseries.over_time import over_time


@with_grid
def overview(
	df,
	target=None,
	*,
	time=None,
	weights=None,
	column_types=None,
	top_n=DEFAULT_TOP_N,
	print_summary=True,
):
	"""A first look at a DataFrame in one call.

	Shows the ``qv.summary`` table (with Jupyter's ``display`` in a notebook,
	printed as text otherwise), then draws, as separate figures:

	1. ``qv.distributions``: every numeric and categorical column.
	2. ``qv.missing``: only when something is missing.
	3. ``qv.correlations``: only when there are two or more numeric columns.
	4. ``qv.target``: only when ``target`` is given.
	5. ``qv.coverage``, ``qv.over_time`` and ``qv.categories_over_time``
	(aggregated to at most 200 periods): only for time-ordered data, meaning
	``time`` is given or the DataFrame has a ``DatetimeIndex``, and only for
	columns of the matching type.

	Args:
		target: Optional target column, plotted against every feature.
		time: Datetime column name or array of datetimes; ``None`` uses the
			``DatetimeIndex`` when there is one.
		weights: Column name or array of row weights, used by every plot.
		column_types: ``{column: kind}`` type overrides.
		top_n: Most categories shown for a categorical column.
		print_summary: Show the summary table first.

	With ``return_fig=True`` returns ``(None, figs, axes)``: the figures in the
	order above, and each figure's axes in the same order.
	"""
	require_dataframe(df, "df")
	if print_summary:
		show_table(readable_summary(summary(df, column_types=column_types)))

	shared = {"show": False, "return_fig": True}
	drawn = [
		distributions(
			df,
			weights=weights,
			column_types=column_types,
			top_n=top_n,
			**shared,
		)
	]
	if df.isna().to_numpy().any():
		drawn.append(missing(df, **shared))
	if _numeric_column_count(df, weights) >= 2:
		drawn.append(correlations(df, weights=weights, **shared))
	if target is not None:
		drawn.append(
			target_plot(
				df,
				target,
				weights=weights,
				column_types=column_types,
				top_n=top_n,
				**shared,
			)
		)

	if time is not None or is_datetime(df.index.to_series()):
		drawn.append(coverage(df, time=time, weights=weights, **shared))
		if _has_feature(df, NUMERIC, column_types, weights, time):
			drawn.append(
				over_time(
					df,
					time=time,
					freq="auto",
					weights=weights,
					column_types=column_types,
					**shared,
				)
			)
		if _has_feature(df, CATEGORICAL, column_types, weights, time):
			drawn.append(
				categories_over_time(
					df,
					time=time,
					weights=weights,
					column_types=column_types,
					**shared,
				)
			)

	figs = [fig for _, fig, _ in drawn]
	axes = [panel_axes for _, _, panel_axes in drawn]
	return GridOutput(result=None, fig=figs, axes=axes)


def _numeric_column_count(df, weights):
	excluded = set(excluded_names(weights))
	count = 0
	for column in df.columns:
		if column in excluded:
			continue
		dtype = df[column].dtype
		if pd.api.types.is_numeric_dtype(
			dtype
		) and not pd.api.types.is_bool_dtype(dtype):
			count += 1
	return count


def _has_feature(df, wanted, column_types, weights, time):
	excluded = set(excluded_names(weights, time))
	types = infer_column_types(df, column_types=column_types)
	return any(
		kind == wanted and column not in excluded
		for column, kind in types.items()
	)
