"""One panel per column: the distribution of each column of a DataFrame.

These functions take a DataFrame and draw a grid of ``qv.plots`` panels. With
``grid=False`` each column gets its own figure instead.

Shared arguments:

- ``columns``: columns to plot. ``None`` plots every column of a suitable
  type; naming a column of the wrong type raises an error.
- ``weights``: a column name or an array with one weight per row. A weights
  column is never plotted itself.
- ``column_types``: ``{column: kind}`` overrides for type inference, e.g.
  ``{"zip_code": "categorical"}``.
- ``color``: one color spec for every panel, or ``{column: spec}``.
- ``grid``, ``ncols``, ``panel_size``, ``figsize``: layout. ``figsize`` is the
  whole grid, or each figure when ``grid=False``.

Plus ``style``, ``show``, ``close`` and ``return_fig`` from ``@with_grid``.
``return_fig=True`` returns ``(None, fig, axes)``; with ``grid=False``,
``fig`` is a list of figures.
"""

from matplotlib import pyplot as plt

from .. import plots
from ..core.coerce import resolve_series
from ..core.colors import resolve_column_colors
from ..core.decorators import with_grid
from ..core.dtypes import CATEGORICAL, NUMERIC
from ..core.labels import ORIENTATIONS, pretty_label
from ..core.layout import (
	blank_inner_ylabels,
	grid_shape,
	link_axis_limits,
	panels,
)
from ..core.outputs import GridOutput
from ..core.selection import excluded_names, select_columns
from ..core.validation import require_dataframe, require_one_of

DEFAULT_TOP_N = 20


def _draw_columns(
	df,
	columns,
	kinds,
	draw,
	*,
	column_types,
	color,
	exclude,
	grid,
	ncols,
	panel_size,
	figsize,
	function,
):
	"""Select columns, lay out panels, and call ``draw`` for each column."""
	require_dataframe(df, "df")
	selected, types = select_columns(
		df,
		columns,
		kinds,
		column_types=column_types,
		exclude=exclude,
		function=function,
	)
	colors = resolve_column_colors(color, selected)
	fig, axes = panels(
		len(selected),
		separate=not grid,
		ncols=ncols,
		panel_size=panel_size,
		figsize=figsize,
	)
	for ax, column in zip(axes, selected, strict=True):
		draw(ax, column, types[column], colors[column])
	if grid:
		blank_inner_ylabels(axes, grid_shape(len(selected), ncols)[1])
	return GridOutput(result=None, fig=fig, axes=axes)


@with_grid
def hist(
	df,
	columns=None,
	*,
	weights=None,
	column_types=None,
	bins="auto",
	density=False,
	color=None,
	color_by="count",
	grid=True,
	ncols=None,
	panel_size=None,
	figsize=None,
):
	"""Histogram of every numeric column (shared arguments: module docs)."""
	weight_values = resolve_series(weights, df, "weights")

	def draw(ax, column, kind, column_color):
		plots.hist(
			df[column],
			weights=weight_values,
			bins=bins,
			density=density,
			color=column_color,
			color_by=color_by,
			title=pretty_label(column),
			xlabel="",
			ax=ax,
		)

	return _draw_columns(
		df,
		columns,
		(NUMERIC,),
		draw,
		column_types=column_types,
		color=color,
		exclude=excluded_names(weights),
		grid=grid,
		ncols=ncols,
		panel_size=panel_size,
		figsize=figsize,
		function="hist",
	)


@with_grid
def bar(
	df,
	columns=None,
	*,
	weights=None,
	column_types=None,
	normalize=False,
	sort="auto",
	top_n=DEFAULT_TOP_N,
	dropna=False,
	color=None,
	color_by="count",
	label_rotation=None,
	grid=True,
	ncols=None,
	panel_size=None,
	figsize=None,
):
	"""Category counts of every categorical column (see ``qv.plots.bar``)."""
	weight_values = resolve_series(weights, df, "weights")

	def draw(ax, column, kind, column_color):
		plots.bar(
			df[column],
			weights=weight_values,
			normalize=normalize,
			sort=sort,
			top_n=top_n,
			dropna=dropna,
			color=column_color,
			color_by=color_by,
			label_rotation=label_rotation,
			title=pretty_label(column),
			xlabel="",
			ax=ax,
		)

	return _draw_columns(
		df,
		columns,
		(CATEGORICAL,),
		draw,
		column_types=column_types,
		color=color,
		exclude=excluded_names(weights),
		grid=grid,
		ncols=ncols,
		panel_size=panel_size,
		figsize=figsize,
		function="bar",
	)


@with_grid
def pareto(
	df,
	columns=None,
	*,
	weights=None,
	column_types=None,
	top_n=DEFAULT_TOP_N,
	dropna=False,
	color=None,
	color_by="count",
	label_rotation=None,
	grid=True,
	ncols=None,
	panel_size=None,
	figsize=None,
):
	"""Pareto chart of every categorical column (see ``qv.plots.pareto``)."""
	weight_values = resolve_series(weights, df, "weights")

	def draw(ax, column, kind, column_color):
		plots.pareto(
			df[column],
			weights=weight_values,
			top_n=top_n,
			dropna=dropna,
			color=column_color,
			color_by=color_by,
			label_rotation=label_rotation,
			title=pretty_label(column),
			xlabel="",
			ax=ax,
		)

	return _draw_columns(
		df,
		columns,
		(CATEGORICAL,),
		draw,
		column_types=column_types,
		color=color,
		exclude=excluded_names(weights),
		grid=grid,
		ncols=ncols,
		panel_size=panel_size,
		figsize=figsize,
		function="pareto",
	)


def _distribution_grid(
	plot,
	df,
	columns,
	by,
	weights,
	column_types,
	color,
	orientation,
	grid,
	ncols,
	panel_size,
	figsize,
	function,
	**plot_options,
):
	by_values = resolve_series(by, df, "by")
	weight_values = resolve_series(weights, df, "weights")

	def draw(ax, column, kind, column_color):
		plot(
			df[column],
			by=by_values,
			weights=weight_values,
			color=column_color,
			orientation=orientation,
			title=pretty_label(column),
			**_value_axis_blank(orientation),
			ax=ax,
			**plot_options,
		)

	return _draw_columns(
		df,
		columns,
		(NUMERIC,),
		draw,
		column_types=column_types,
		color=color,
		exclude=excluded_names(weights, by),
		grid=grid,
		ncols=ncols,
		panel_size=panel_size,
		figsize=figsize,
		function=function,
	)


def _value_axis_blank(orientation):
	"""The value axis label would repeat the panel title, so blank it."""
	return {"ylabel": ""} if orientation == "vertical" else {"xlabel": ""}


@with_grid
def box(
	df,
	columns=None,
	*,
	by=None,
	weights=None,
	column_types=None,
	whis=1.5,
	show_mean=False,
	show_fliers=True,
	color=None,
	orientation="vertical",
	grid=True,
	ncols=None,
	panel_size=None,
	figsize=None,
):
	"""Box plot of every numeric column, optionally split by ``by``.

	``by`` is a column name or an array of categories, one per row.
	"""
	return _distribution_grid(
		plots.box,
		df,
		columns,
		by,
		weights,
		column_types,
		color,
		orientation,
		grid,
		ncols,
		panel_size,
		figsize,
		"box",
		whis=whis,
		show_mean=show_mean,
		show_fliers=show_fliers,
	)


@with_grid
def violin(
	df,
	columns=None,
	*,
	by=None,
	weights=None,
	column_types=None,
	show_median=True,
	show_mean=False,
	show_extrema=True,
	color=None,
	orientation="vertical",
	grid=True,
	ncols=None,
	panel_size=None,
	figsize=None,
):
	"""Violin plot of every numeric column, optionally split by ``by``."""
	return _distribution_grid(
		plots.violin,
		df,
		columns,
		by,
		weights,
		column_types,
		color,
		orientation,
		grid,
		ncols,
		panel_size,
		figsize,
		"violin",
		show_median=show_median,
		show_mean=show_mean,
		show_extrema=show_extrema,
	)


@with_grid
def distributions(
	df,
	columns=None,
	*,
	weights=None,
	column_types=None,
	bins="auto",
	top_n=DEFAULT_TOP_N,
	color=None,
	color_by="count",
	grid=True,
	ncols=None,
	panel_size=None,
	figsize=None,
):
	"""A first look at every column: histograms for numeric columns, bar charts
	(top ``top_n`` categories) for categorical ones. Datetime, id-like and other
	columns are skipped. ``color_by`` works as in ``qv.plots.hist``.
	"""
	weight_values = resolve_series(weights, df, "weights")

	def draw(ax, column, kind, column_color):
		if kind == NUMERIC:
			plots.hist(
				df[column],
				weights=weight_values,
				bins=bins,
				color=column_color,
				color_by=color_by,
				title=pretty_label(column),
				xlabel="",
				ax=ax,
			)
		else:
			plots.bar(
				df[column],
				weights=weight_values,
				top_n=top_n,
				color=column_color,
				color_by=color_by,
				title=pretty_label(column),
				xlabel="",
				ax=ax,
			)

	return _draw_columns(
		df,
		columns,
		(NUMERIC, CATEGORICAL),
		draw,
		column_types=column_types,
		color=color,
		exclude=excluded_names(weights),
		grid=grid,
		ncols=ncols,
		panel_size=panel_size,
		figsize=figsize,
		function="distributions",
	)


DISTRIBUTION_LAYOUTS = ("corner", "stacked")


@with_grid
def distribution(
	df,
	column,
	*,
	layout="corner",
	orientation="vertical",
	weights=None,
	column_types=None,
	bins="auto",
	top_n=DEFAULT_TOP_N,
	color=None,
	color_by="count",
	figsize=None,
):
	"""A detailed look at one column.

	Numeric columns get a histogram, a box plot and a violin plot, all on the
	same value axis:

	- ``layout="corner"`` (default): the violin under the histogram and the box
	to its right. The box runs across, so its value axis is linked to the
	histogram's: zooming either one moves the other.
	- ``layout="stacked"``: the box and violin under the histogram (or beside
	it, when horizontal), all sharing one value axis.

	``orientation="horizontal"`` turns the histogram's bars sideways and
	mirrors the layout. Categorical columns get a Pareto chart of the top
	``top_n`` categories (``layout`` does not apply).

	With a colormap as ``color``, ``color_by`` picks how the histogram or
	Pareto bars are colored, as in ``qv.plots.hist``; the box and violin use
	the colormap's middle color.
	"""
	require_dataframe(df, "df")
	require_one_of(layout, DISTRIBUTION_LAYOUTS, "layout")
	require_one_of(orientation, ORIENTATIONS, "orientation")
	weight_values = resolve_series(weights, df, "weights")
	(column,), types = select_columns(
		df,
		[column],
		(NUMERIC, CATEGORICAL),
		column_types=column_types,
		function="distribution",
	)
	label = pretty_label(column)

	if types[column] == CATEGORICAL:
		fig, axes = panels(1, figsize=figsize or (5.0, 3.5))
		plots.pareto(
			df[column],
			weights=weight_values,
			top_n=top_n,
			color=color,
			color_by=color_by,
			orientation=orientation,
			title=label,
			xlabel="" if orientation == "vertical" else None,
			ylabel="" if orientation == "horizontal" else None,
			ax=axes[0],
		)
		return GridOutput(result=None, fig=fig, axes=axes)

	fig = plt.figure(figsize=figsize or (5.5, 4.5), layout="constrained")
	fig.get_layout_engine().set(wspace=0.01, hspace=0.01)
	hist_ax, box_ax, violin_ax, box_orientation, violin_orientation = (
		_distribution_axes(fig, layout, orientation)
	)
	plots.hist(
		df[column],
		weights=weight_values,
		bins=bins,
		color=color,
		color_by=color_by,
		orientation=orientation,
		title=label,
		ax=hist_ax,
	)
	plots.box(
		df[column],
		weights=weight_values,
		color=color,
		orientation=box_orientation,
		ax=box_ax,
	)
	plots.violin(
		df[column],
		weights=weight_values,
		color=color,
		orientation=violin_orientation,
		ax=violin_ax,
	)
	if layout == "corner":
		_link_corner_box(hist_ax, box_ax, orientation)
	_label_distribution_axes(
		layout, orientation, hist_ax, box_ax, violin_ax, label
	)
	return GridOutput(result=None, fig=fig, axes=[hist_ax, box_ax, violin_ax])


def _distribution_axes(fig, layout, orientation):
	"""Create the three axes; return them and the box/violin orientations."""
	vertical = orientation == "vertical"
	if layout == "stacked":
		if vertical:
			spec = fig.add_gridspec(3, 1, height_ratios=(4, 1, 1))
			hist_ax = fig.add_subplot(spec[0])
			box_ax = fig.add_subplot(spec[1], sharex=hist_ax)
			violin_ax = fig.add_subplot(spec[2], sharex=hist_ax)
			return hist_ax, box_ax, violin_ax, "horizontal", "horizontal"
		spec = fig.add_gridspec(1, 3, width_ratios=(4, 1, 1))
		hist_ax = fig.add_subplot(spec[0])
		box_ax = fig.add_subplot(spec[1], sharey=hist_ax)
		violin_ax = fig.add_subplot(spec[2], sharey=hist_ax)
		return hist_ax, box_ax, violin_ax, "vertical", "vertical"

	spec = fig.add_gridspec(2, 2, width_ratios=(4, 1), height_ratios=(4, 1))
	hist_ax = fig.add_subplot(spec[0, 0])
	if vertical:
		violin_ax = fig.add_subplot(spec[1, 0], sharex=hist_ax)
		box_ax = fig.add_subplot(spec[0, 1])
		return hist_ax, box_ax, violin_ax, "vertical", "horizontal"
	violin_ax = fig.add_subplot(spec[0, 1], sharey=hist_ax)
	box_ax = fig.add_subplot(spec[1, 0])
	return hist_ax, box_ax, violin_ax, "horizontal", "vertical"


def _link_corner_box(hist_ax, box_ax, orientation):
	"""The corner box's values run across the histogram's; keep them in step."""
	if orientation == "vertical":
		link_axis_limits(hist_ax, "x", box_ax, "y")
	else:
		link_axis_limits(hist_ax, "y", box_ax, "x")


def _label_distribution_axes(
	layout, orientation, hist_ax, box_ax, violin_ax, label
):
	"""Show each value axis once, on the outside edge, with the column name."""
	for ax in (box_ax, violin_ax):
		ax.set_xlabel("")
		ax.set_ylabel("")
	vertical = orientation == "vertical"
	if vertical:
		hist_ax.set_xlabel("")
		hist_ax.tick_params(axis="x", labelbottom=False)
		if layout == "stacked":
			box_ax.tick_params(axis="x", labelbottom=False)
		else:
			box_ax.yaxis.tick_right()
			box_ax.yaxis.set_label_position("right")
			box_ax.spines["left"].set_visible(False)
		violin_ax.set_xlabel(label)
	else:
		hist_ax.set_ylabel("")
		hist_ax.tick_params(axis="y", labelleft=False)
		if layout == "stacked":
			box_ax.tick_params(axis="y", labelleft=False)
			violin_ax.yaxis.tick_right()
			violin_ax.yaxis.set_label_position("right")
			violin_ax.set_ylabel(label)
		else:
			violin_ax.yaxis.tick_right()
			violin_ax.yaxis.set_label_position("right")
			violin_ax.set_ylabel(label)
			box_ax.set_xlabel(label)
