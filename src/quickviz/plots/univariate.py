"""Single-axes plots of one variable: hist, bar, pareto, box and violin.

Each function takes a Series (its name labels the axes) or any 1D array-like,
plus the arguments added by ``@with_ax``: ``ax``, ``figsize``, ``style``,
``show``, ``close`` and ``return_fig``.

``orientation`` names the direction of the bars, boxes or violins, as in
matplotlib: ``"vertical"`` (the default) or ``"horizontal"``.
"""

from matplotlib.colors import to_rgba
import numpy as np

from ..core.coerce import prepare_series
from ..core.colors import resolve_bar_colors, resolve_colors
from ..core.decorators import with_ax
from ..core.labels import (
	ORIENTATIONS,
	category_labels,
	pretty_label,
	resolve_axis_labels,
	set_category_ticks,
)
from ..core.stats import (
	box_stats,
	group_values,
	histogram,
	value_counts,
	violin_stats,
)
from ..core.validation import require_numeric, require_one_of

FILL_ALPHA = 0.3
MAX_OUTLINED_BARS = 50
SUMMARY_COLOR = "black"


def _set_text(ax, title, xlabel, ylabel):
	ax.set_title("" if title is None else title)
	ax.set_xlabel(xlabel)
	ax.set_ylabel(ylabel)


def _measure_label(weighted, normalize=False, density=False, cumulative=False):
	if density:
		label = "Density"
	elif normalize:
		label = "Proportion"
	elif weighted:
		label = "Weighted count"
	else:
		label = "Count"
	return f"Cumulative {label.lower()}" if cumulative else label


def _draw_bars(
	ax, positions, heights, widths, colors, edgecolor, orientation, align
):
	# With many thin bars, outlines would cover most of the fill.
	linewidth = 0.5 if len(heights) <= MAX_OUTLINED_BARS else 0.0
	if orientation == "vertical":
		ax.bar(
			positions,
			heights,
			width=widths,
			align=align,
			color=colors,
			edgecolor=edgecolor,
			linewidth=linewidth,
		)
	else:
		ax.barh(
			positions,
			heights,
			height=widths,
			align=align,
			color=colors,
			edgecolor=edgecolor,
			linewidth=linewidth,
		)


@with_ax(figsize=(4.0, 3.0))
def hist(
	values,
	*,
	weights=None,
	bins="auto",
	range=None,
	density=False,
	cumulative=False,
	color=None,
	color_by="count",
	edgecolor="white",
	orientation="vertical",
	title=None,
	xlabel=None,
	ylabel=None,
	ax,
):
	"""Histogram of numeric ``values``.

	Args:
		values: Numeric Series or array. Missing values are ignored.
		weights: Optional non-negative weight per value.
		bins: Number of bins, a numpy rule such as ``"auto"`` or ``"fd"``, or
			explicit bin edges.
		range: ``(low, high)`` limits for the bins; default is the data range.
		density: Scale so the bars' area is 1.
		cumulative: Show the running total.
		color: Color, list of colors, or colormap.
		color_by: With a colormap, ``"count"`` colors each bar by its height
			and ``"position"`` spreads the colormap from the first bar to
			the last.
		edgecolor: Bar outline color (outlines are left out above 50 bins).
		orientation: ``"vertical"`` or ``"horizontal"`` bars.
		title, xlabel, ylabel: Text; ``None`` uses defaults, ``""`` blanks it.
	"""
	require_one_of(orientation, ORIENTATIONS, "orientation")
	values, weights = prepare_series(
		values, weights, names=("values", "weights")
	)
	require_numeric(values, "values")

	heights, edges = histogram(
		values,
		bins=bins,
		weights=weights,
		range=range,
		density=density,
		cumulative=cumulative,
	)
	colors = resolve_bar_colors(color, heights, color_by)
	_draw_bars(
		ax,
		edges[:-1],
		heights,
		np.diff(edges),
		colors,
		edgecolor,
		orientation,
		align="edge",
	)

	measure = _measure_label(
		weights is not None, density=density, cumulative=cumulative
	)
	xlabel, ylabel = resolve_axis_labels(
		xlabel, ylabel, pretty_label(values.name), measure, orientation
	)
	_set_text(ax, title, xlabel, ylabel)


def _category_counts(values, weights, normalize, sort, top_n, dropna):
	"""Counts per category plus the grand total before ``top_n`` is applied."""
	values, weights = prepare_series(
		values, weights, names=("values", "weights"), dropna=False
	)
	if weights is not None:
		keep = weights.notna()
		values, weights = values[keep], weights[keep]
	if len(values) == 0:
		raise ValueError("values is empty")

	total = value_counts(
		values, weights=weights, normalize=normalize, dropna=dropna
	).sum()
	counts = value_counts(
		values,
		weights=weights,
		normalize=normalize,
		sort=sort,
		top_n=top_n,
		dropna=dropna,
	)
	return values.name, counts, total


def _draw_category_bars(
	ax, counts, color, color_by, orientation, label_rotation
):
	positions = np.arange(len(counts))
	heights = counts.to_numpy(dtype=float)
	colors = resolve_bar_colors(color, heights, color_by)
	_draw_bars(
		ax, positions, heights, 0.8, colors, "none", orientation, align="center"
	)
	labels = category_labels(counts.index)
	if orientation == "vertical":
		set_category_ticks(
			ax, positions, labels, axis="x", rotation=label_rotation
		)
		ax.grid(False, axis="x")
	else:
		set_category_ticks(
			ax, positions, labels, axis="y", rotation=label_rotation
		)
		ax.grid(False, axis="y")
		ax.invert_yaxis()
	return positions


@with_ax(figsize=(4.0, 3.0))
def bar(
	values,
	*,
	weights=None,
	normalize=False,
	sort="auto",
	top_n=None,
	dropna=False,
	color=None,
	color_by="count",
	orientation="vertical",
	label_rotation=None,
	title=None,
	xlabel=None,
	ylabel=None,
	ax,
):
	"""Bar chart of how often each category occurs.

	Args:
		values: Series or array of categories (any type).
		weights: Optional weight per value; bars show the summed weight.
		normalize: Show proportions instead of counts.
		sort: ``"auto"`` (categorical dtypes keep their category order,
			numbers and booleans are sorted by value, text by count),
			``"count"`` (largest first), ``"index"`` (by category) or ``None``
			(order of appearance).
		top_n: Show only the ``top_n`` most common categories.
		dropna: Leave out missing values instead of showing a
			``"(missing)"`` bar.
		color: Color, list of colors, or colormap.
		color_by: With a colormap, ``"count"`` colors each bar by its height
			and ``"position"`` spreads the colormap from the first bar to
			the last.
		orientation: ``"vertical"`` or ``"horizontal"`` bars. Horizontal bars
			list the first category at the top.
		label_rotation: Category label angle; ``None`` rotates when crowded.
		title, xlabel, ylabel: Text; ``None`` uses defaults, ``""`` blanks it.
	"""
	require_one_of(orientation, ORIENTATIONS, "orientation")
	name, counts, _ = _category_counts(
		values, weights, normalize, sort, top_n, dropna
	)
	_draw_category_bars(
		ax, counts, color, color_by, orientation, label_rotation
	)

	measure = _measure_label(weights is not None, normalize=normalize)
	xlabel, ylabel = resolve_axis_labels(
		xlabel, ylabel, pretty_label(name), measure, orientation
	)
	_set_text(ax, title, xlabel, ylabel)


@with_ax(figsize=(4.5, 3.0))
def pareto(
	values,
	*,
	weights=None,
	top_n=None,
	dropna=False,
	color=None,
	color_by="count",
	line_color="black",
	orientation="vertical",
	label_rotation=None,
	title=None,
	xlabel=None,
	ylabel=None,
	ax,
):
	"""Pareto chart: category counts, largest first, with a cumulative-% line.

	The cumulative percentage is of the grand total, so with ``top_n`` it may
	stop short of 100%. Arguments match ``bar``; ``line_color`` colors the
	cumulative line, which uses a secondary axis.
	"""
	require_one_of(orientation, ORIENTATIONS, "orientation")
	name, counts, total = _category_counts(
		values,
		weights,
		normalize=False,
		sort="count",
		top_n=top_n,
		dropna=dropna,
	)
	positions = _draw_category_bars(
		ax, counts, color, color_by, orientation, label_rotation
	)

	cumulative = 100 * counts.cumsum().to_numpy(dtype=float) / total
	if orientation == "vertical":
		twin = ax.twinx()
		twin.plot(
			positions, cumulative, color=line_color, marker="o", markersize=3
		)
		twin.set_ylim(0, 105)
		twin.set_ylabel("Cumulative %")
		twin.spines["right"].set_visible(True)
	else:
		twin = ax.twiny()
		twin.plot(
			cumulative, positions, color=line_color, marker="o", markersize=3
		)
		twin.set_xlim(0, 105)
		twin.set_xlabel("Cumulative %")
		twin.spines["top"].set_visible(True)
	twin.grid(False)

	measure = _measure_label(weights is not None)
	xlabel, ylabel = resolve_axis_labels(
		xlabel, ylabel, pretty_label(name), measure, orientation
	)
	_set_text(ax, title, xlabel, ylabel)


def _distribution_groups(values, by, weights):
	"""Shared input handling for box and violin plots."""
	values, by, weights = prepare_series(
		values, by, weights, names=("values", "by", "weights")
	)
	require_numeric(values, "values")
	if len(values) == 0:
		if by is None:
			raise ValueError("values is empty")
		raise ValueError("no rows where both values and by are present")
	if by is None:
		groups = [(None, values.to_numpy(dtype=float), _to_array(weights))]
		return values.name, None, groups
	return values.name, by.name, group_values(values, by, weights)


def _to_array(series):
	return None if series is None else series.to_numpy(dtype=float)


def _finish_distribution(
	ax,
	value_name,
	group_name,
	groups,
	orientation,
	label_rotation,
	title,
	xlabel,
	ylabel,
):
	positions = np.arange(1, len(groups) + 1)
	category_axis = "x" if orientation == "vertical" else "y"
	ungrouped = groups[0][0] is None
	if ungrouped:
		ax.tick_params(
			axis=category_axis, which="both", bottom=False, left=False
		)
		getattr(ax, f"set_{category_axis}ticks")([])
	else:
		labels = [label for label, _, _ in groups]
		set_category_ticks(
			ax, positions, labels, axis=category_axis, rotation=label_rotation
		)
		if orientation == "horizontal":
			ax.invert_yaxis()  # first category on top, as in bar()
	ax.grid(False, axis=category_axis)

	xlabel, ylabel = resolve_axis_labels(
		xlabel,
		ylabel,
		pretty_label(group_name),
		pretty_label(value_name),
		orientation,
	)
	_set_text(ax, title, xlabel, ylabel)


@with_ax(figsize=(4.0, 3.0))
def box(
	values,
	*,
	by=None,
	weights=None,
	whis=1.5,
	show_mean=False,
	show_fliers=True,
	color=None,
	orientation="vertical",
	label_rotation=None,
	title=None,
	xlabel=None,
	ylabel=None,
	ax,
):
	"""Box plot of numeric ``values``, optionally one box per ``by`` category.

	Args:
		values: Numeric Series or array. Missing values are ignored.
		by: Optional categories (same length as ``values``); one box each.
			Rows where ``by`` is missing are dropped.
		weights: Optional weight per value; quartiles are weighted.
		whis: Whisker reach as a multiple of the interquartile range.
		show_mean: Mark the (weighted) mean.
		show_fliers: Draw points beyond the whiskers.
		color: Color, list of colors (one per box), or colormap.
		orientation: ``"vertical"`` or ``"horizontal"`` boxes.
		label_rotation: Category label angle; ``None`` rotates when crowded.
		title, xlabel, ylabel: Text; ``None`` uses defaults, ``""`` blanks it.
	"""
	require_one_of(orientation, ORIENTATIONS, "orientation")
	value_name, group_name, groups = _distribution_groups(values, by, weights)

	stats = [box_stats(v, w, whis=whis) for _, v, w in groups]
	colors = resolve_colors(color, len(groups))
	parts = ax.bxp(
		stats,
		positions=np.arange(1, len(groups) + 1),
		orientation=orientation,
		widths=0.6,
		patch_artist=True,
		showmeans=show_mean,
		showfliers=show_fliers,
		manage_ticks=False,
	)
	for patch, rgba in zip(parts["boxes"], colors, strict=True):
		patch.set_facecolor(to_rgba(rgba, FILL_ALPHA))
		patch.set_edgecolor(rgba)
		patch.set_linewidth(1.5)
	for key in ("whiskers", "caps", "medians"):
		for line in parts[key]:
			line.set_color(SUMMARY_COLOR)
			line.set_linewidth(1)
	# fliers is empty when show_fliers=False, so the lengths can differ.
	for flier, rgba in zip(parts["fliers"], colors, strict=False):
		flier.set(
			marker="o",
			markersize=2.5,
			markerfacecolor=rgba,
			markeredgecolor="none",
			alpha=0.6,
		)
	for mean in parts["means"]:
		mean.set(
			marker="D",
			markersize=4,
			markerfacecolor="white",
			markeredgecolor=SUMMARY_COLOR,
		)

	_finish_distribution(
		ax,
		value_name,
		group_name,
		groups,
		orientation,
		label_rotation,
		title,
		xlabel,
		ylabel,
	)


@with_ax(figsize=(4.0, 3.0))
def violin(
	values,
	*,
	by=None,
	weights=None,
	show_median=True,
	show_mean=False,
	show_extrema=True,
	color=None,
	orientation="vertical",
	label_rotation=None,
	title=None,
	xlabel=None,
	ylabel=None,
	ax,
):
	"""Violin plot of numeric ``values``, optionally one per category of ``by``.

	The shape is a (weighted) kernel density estimate, clipped to the data
	range. A group whose values are all equal is drawn as a short line.
	Arguments match ``box``; ``show_median``, ``show_mean`` and
	``show_extrema`` choose the summary lines.
	"""
	require_one_of(orientation, ORIENTATIONS, "orientation")
	value_name, group_name, groups = _distribution_groups(values, by, weights)

	positions = np.arange(1, len(groups) + 1)
	colors = resolve_colors(color, len(groups))
	drawable = []
	for position, (_, group, group_weights), rgba in zip(
		positions, groups, colors, strict=True
	):
		stats = violin_stats(group, group_weights)
		if stats is None:
			_draw_flat_group(ax, position, group[0], rgba, orientation)
		else:
			drawable.append((position, stats, rgba))

	if drawable:
		parts = ax.violin(
			[stats for _, stats, _ in drawable],
			positions=[position for position, _, _ in drawable],
			orientation=orientation,
			widths=0.8,
			showmeans=show_mean,
			showextrema=show_extrema,
			showmedians=show_median,
		)
		for body, (_, _, rgba) in zip(parts["bodies"], drawable, strict=True):
			body.set_facecolor(to_rgba(rgba, FILL_ALPHA))
			body.set_edgecolor(rgba)
			body.set_alpha(None)
			body.set_linewidth(1.5)
		for key in ("cbars", "cmins", "cmaxes", "cmeans", "cmedians"):
			if key in parts:
				parts[key].set_color(SUMMARY_COLOR)
				parts[key].set_linewidth(1)

	_finish_distribution(
		ax,
		value_name,
		group_name,
		groups,
		orientation,
		label_rotation,
		title,
		xlabel,
		ylabel,
	)


def _draw_flat_group(ax, position, value, color, orientation):
	span = [position - 0.4, position + 0.4]
	if orientation == "vertical":
		ax.plot(span, [value, value], color=color, linewidth=2)
	else:
		ax.plot([value, value], span, color=color, linewidth=2)
