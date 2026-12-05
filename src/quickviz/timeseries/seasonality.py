"""How a numeric column varies within a cycle: by hour, weekday, month..."""

import pandas as pd

from .. import plots
from ..core.coerce import resolve_series
from ..core.decorators import with_ax
from ..core.dtypes import NUMERIC
from ..core.labels import pretty_label
from ..core.selection import select_columns
from ..core.timeutils import resolve_time
from ..core.validation import require_dataframe, require_one_of

PERIODS = {
	"hour": ("Hour of day", lambda t: t.dt.hour, [str(h) for h in range(24)]),
	"dayofweek": (
		"Day of week",
		lambda t: t.dt.day_of_week,
		["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
	),
	"month": (
		"Month",
		lambda t: t.dt.month - 1,
		[
			"Jan",
			"Feb",
			"Mar",
			"Apr",
			"May",
			"Jun",
			"Jul",
			"Aug",
			"Sep",
			"Oct",
			"Nov",
			"Dec",
		],
	),
	"quarter": (
		"Quarter",
		lambda t: t.dt.quarter - 1,
		["Q1", "Q2", "Q3", "Q4"],
	),
}
KINDS = ("box", "violin")


def period_labels(times, period):
	"""The cycle position of each time as an ordered categorical Series."""
	require_one_of(period, tuple(PERIODS), "period")
	name, position, labels = PERIODS[period]
	codes = position(times)
	categories = pd.Categorical.from_codes(
		codes.fillna(-1).astype(int), categories=labels
	)
	return pd.Series(categories, index=times.index, name=name)


@with_ax(figsize=(6.0, 3.0))
def seasonality(
	df,
	column,
	*,
	time=None,
	period="month",
	kind="box",
	weights=None,
	color=None,
	title=None,
	ax,
):
	"""One box (or violin) per position in a cycle, to show repeating patterns.

	Args:
		column: Numeric column to plot.
		time: Datetime column name, array of datetimes, or ``None`` for the
			``DatetimeIndex``.
		period: ``"hour"``, ``"dayofweek"``, ``"month"`` or ``"quarter"``.
		kind: ``"box"`` or ``"violin"``.
		weights: Column name or array of row weights.
		color: Color, list of colors (one per position), or colormap.
		title: Title; ``None`` leaves it empty.
	"""
	require_dataframe(df, "df")
	require_one_of(kind, KINDS, "kind")
	(column,), _ = select_columns(
		df, [column], (NUMERIC,), function="seasonality"
	)
	times = resolve_time(df, time)
	positions = period_labels(times, period)
	plot = plots.box if kind == "box" else plots.violin
	plot(
		df[column],
		by=positions,
		weights=resolve_series(weights, df, "weights"),
		color=color,
		title=title,
		ylabel=pretty_label(column),
		ax=ax,
	)
