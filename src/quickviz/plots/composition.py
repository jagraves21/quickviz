"""Single-axes plots of how a whole is made up: stacked_bar and cumulative."""

from matplotlib.ticker import PercentFormatter
import numpy as np

from ..core.coerce import ensure_series, prepare_series
from ..core.colors import resolve_category_colors, resolve_colors
from ..core.decorators import with_ax
from ..core.labels import (
	ORIENTATIONS,
	category_labels,
	pretty_label,
	resolve_axis_labels,
	set_category_ticks,
)
from ..core.stats import OTHER_LABEL, share_table
from ..core.validation import require_numeric, require_one_of

MAX_TICK_LABELS = 40
SORTS = ("descending", "ascending", None)


def legend_outside(ax, title=None):
	"""A legend to the right of the axes, outside the plotting area."""
	ax.legend(
		title=title,
		loc="upper left",
		bbox_to_anchor=(1.02, 1.0),
		borderaxespad=0,
		fontsize="small",
		title_fontsize="small",
	)


@with_ax(figsize=(5.5, 3.0))
def stacked_bar(
	values,
	by,
	*,
	weights=None,
	top_n=10,
	color=None,
	orientation="vertical",
	legend=True,
	label_rotation=None,
	title=None,
	xlabel=None,
	ylabel=None,
	ax,
):
	"""One bar per group of ``by``, split into the shares of each category of
	``values``. Each bar adds up to 100%.

	Args:
		values: Categories (any type), one per row.
		by: Group of each row, such as a cluster; one bar per group, in
			category order for categorical dtypes and sorted otherwise.
		weights: Optional weight per row.
		top_n: Keep the ``top_n`` most common categories of ``values``; the
			rest are combined into a grey ``"(other)"`` segment.
		color: Colors for the categories: ``None`` (the style's cycle), a
			list of colors, a colormap, or a ``{category: color}`` dict that
			fixes each category's color (``"(other)"`` stays grey unless
			given).
		orientation: ``"vertical"`` or ``"horizontal"`` bars.
		legend: Show the categories in a legend to the right.
		label_rotation: Group label angle; ``None`` rotates when crowded.
		title, xlabel, ylabel: Text; ``None`` uses defaults, ``""`` blanks it.
	"""
	require_one_of(orientation, ORIENTATIONS, "orientation")
	values, by, weights = prepare_series(
		values, by, weights, names=("values", "by", "weights"), dropna=False
	)
	table = share_table(values, by, weights=weights, top_n=top_n)
	colors = resolve_category_colors(table.columns, color, OTHER_LABEL)
	positions = np.arange(len(table))
	base = np.zeros(len(table))
	for category, rgba in zip(table.columns, colors, strict=True):
		shares = table[category].fillna(0.0).to_numpy()
		if orientation == "vertical":
			ax.bar(
				positions,
				shares,
				bottom=base,
				color=rgba,
				width=0.8,
				label=category,
			)
		else:
			ax.barh(
				positions,
				shares,
				left=base,
				color=rgba,
				height=0.8,
				label=category,
			)
		base += shares

	group_axis, share_axis = (
		("x", "y") if orientation == "vertical" else ("y", "x")
	)
	set_category_ticks(
		ax,
		positions,
		list(table.index),
		axis=group_axis,
		rotation=label_rotation,
	)
	getattr(ax, f"{share_axis}axis").set_major_formatter(PercentFormatter(1.0))
	getattr(ax, f"set_{share_axis}lim")(0, 1)
	ax.grid(False, axis=group_axis)
	if orientation == "horizontal":
		ax.invert_yaxis()
	if legend:
		legend_outside(ax, title=pretty_label(values.name) or None)

	xlabel, ylabel = resolve_axis_labels(
		xlabel, ylabel, pretty_label(by.name), "Share", orientation
	)
	ax.set_title("" if title is None else title)
	ax.set_xlabel(xlabel)
	ax.set_ylabel(ylabel)


@with_ax(figsize=(5.5, 3.0))
def cumulative(
	values,
	*,
	accumulate=True,
	sort="descending",
	normalize=True,
	threshold=None,
	highlight=None,
	color=None,
	highlight_color="C3",
	label_rotation=None,
	title=None,
	xlabel=None,
	ylabel=None,
	ax,
):
	"""Running total of ``values``, such as feature importances or explained
	variance, to see how many items it takes to reach a share of the whole.

	Args:
		values: Numeric Series (its index labels the x axis) or array.
		accumulate: Add the values up. ``False`` plots them as given, for a
			series that is already cumulative.
		sort: ``"descending"`` (largest first), ``"ascending"`` or ``None``
			(keep order). Only used when ``accumulate``.
		normalize: Divide by the total, so the line ends at 100%.
		threshold: Optional level, such as ``0.9``: draws a line there and
			marks the first item that reaches it.
		highlight: Labels (index values) whose points are drawn in
			``highlight_color``.
		color: Line and point color.
		highlight_color: Color of highlighted points.
		label_rotation: Label angle; ``None`` rotates when crowded. With
			more than 40 items the axis shows item counts instead of labels.
		title, xlabel, ylabel: Text; ``None`` uses defaults, ``""`` blanks it.
	"""
	require_one_of(sort, SORTS, "sort")
	values = ensure_series(values, arg_name="values").dropna()
	require_numeric(values, "values")
	if len(values) == 0:
		raise ValueError("values is empty")
	if accumulate:
		if sort is not None:
			values = values.sort_values(
				ascending=sort == "ascending", kind="stable"
			)
		curve = values.cumsum()
	else:
		curve = values
	if normalize:
		total = curve.iloc[-1] if accumulate else curve.abs().max()
		if total == 0:
			raise ValueError("values sum to zero; cannot normalize")
		curve = curve / total

	positions = np.arange(1, len(curve) + 1)  # count items from 1
	line_color = resolve_colors(color, 1)[0]
	marked = set() if highlight is None else set(highlight)
	is_marked = np.array([label in marked for label in curve.index])
	ax.plot(positions, curve.to_numpy(dtype=float), color=line_color, zorder=1)
	ax.scatter(
		positions[~is_marked],
		curve.to_numpy(dtype=float)[~is_marked],
		color=line_color,
		s=18,
		zorder=2,
	)
	if is_marked.any():
		ax.scatter(
			positions[is_marked],
			curve.to_numpy(dtype=float)[is_marked],
			color=resolve_colors(highlight_color, 1)[0],
			s=30,
			zorder=3,
		)

	if threshold is not None:
		reached = np.flatnonzero(curve.to_numpy(dtype=float) >= threshold)
		ax.axhline(threshold, color="0.5", linestyle="--", linewidth=1)
		if reached.size:
			first = int(positions[reached[0]])
			ax.axvline(first, color="0.5", linestyle=":", linewidth=1)
			level = f"{threshold:.0%}" if normalize else f"{threshold:g}"
			ax.text(
				first,
				threshold,
				f" {first} of {len(curve)} reach {level}",
				ha="left",
				va="bottom",
				fontsize="x-small",
				color="0.3",
			)

	if len(curve) <= MAX_TICK_LABELS:
		set_category_ticks(
			ax,
			positions,
			category_labels(curve.index),
			axis="x",
			rotation=label_rotation,
		)
	ax.grid(False, axis="x")
	if normalize:
		ax.yaxis.set_major_formatter(PercentFormatter(1.0))

	if ylabel is None:
		ylabel = "Cumulative Share" if normalize else "Cumulative Total"
		if not accumulate:
			ylabel = pretty_label(values.name) or "Value"
	ax.set_title("" if title is None else title)
	default_xlabel = "" if len(curve) <= MAX_TICK_LABELS else "Items"
	ax.set_xlabel(default_xlabel if xlabel is None else xlabel)
	ax.set_ylabel(ylabel)
