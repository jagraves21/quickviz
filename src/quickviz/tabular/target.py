"""Every feature of a DataFrame plotted against a target column."""

import numpy as np
import pandas as pd

from .. import plots
from ..core.coerce import resolve_series
from ..core.colors import resolve_category_colors, resolve_column_colors
from ..core.decorators import with_grid
from ..core.dtypes import CATEGORICAL, NUMERIC, infer_column_types
from ..core.labels import ORIENTATIONS, pretty_label
from ..core.layout import (
	add_figure_note,
	blank_inner_ylabels,
	grid_shape,
	panels,
)
from ..core.legends import patch_handles
from ..core.outputs import GridOutput
from ..core.selection import excluded_names, select_columns
from ..core.stats import (
	OTHER_LABEL,
	sample_indices,
	top_categories,
	value_counts,
)
from ..core.type_checks import is_dict
from ..core.validation import (
	require_columns,
	require_dataframe,
	require_one_of,
	require_positive_int,
)
from .markers import add_figure_keys, point_encoding, scatter_options

DEFAULT_TOP_N = 20
DEFAULT_TARGET_POINTS = 5_000
TARGET_MARKER_SIZE = 8.0


def _top_categories(series, weights, top_n):
	"""``series`` with all but its ``top_n`` largest categories set missing."""
	counts = value_counts(series, weights=weights, top_n=top_n, dropna=True)
	keep = series.isin(counts.index)
	return series.where(keep), series.dropna().nunique() > top_n


def _target_classes(series, weights, top_n):
	"""The target as a categorical of text labels, its ``top_n`` most common
	classes first and any others combined into ``"(other)"``, plus a fixed
	``{class: color}`` palette, so every panel stacks and colors the classes
	the same way.
	"""
	labels, order = top_categories(series, weights, top_n)
	classes = pd.Series(
		pd.Categorical(labels, categories=order),
		index=series.index,
		name=series.name,
	)
	colors = resolve_category_colors(order, other_label=OTHER_LABEL)
	return classes, dict(zip(order, colors, strict=True))


def _target_axis_labels(target, orientation):
	"""Label the value axis with the target; the category axis stays blank
	(the panel title names the feature)."""
	label = pretty_label(target)
	if orientation == "vertical":
		return {"xlabel": "", "ylabel": label}
	return {"xlabel": label, "ylabel": ""}


@with_grid
def target(
	df,
	target,
	columns=None,
	*,
	weights=None,
	color_values=None,
	size_values=None,
	column_types=None,
	top_n=DEFAULT_TOP_N,
	max_points=DEFAULT_TARGET_POINTS,
	seed=0,
	color=None,
	color_by="count",
	orientation="vertical",
	grid=True,
	ncols=None,
	panel_size=None,
	figsize=None,
):
	"""The target's distribution, then every feature against the target.

	The first panel shows the target itself. Each feature panel depends on
	the two column types:

	- numeric feature, numeric target: scatter plot.
	- categorical feature, numeric target: box plot of the target per category.
	- numeric feature, categorical target: box plot of the feature per class.
	- categorical feature, categorical target: one bar per feature category,
	stacked to 100% by the share of each target class, with one legend
	for the classes.

	``orientation`` turns the box plots and stacked bars on their side;
	scatter panels are unchanged.

	Args:
		target: Name of the target column (numeric or categorical).
		columns: Features; ``None`` uses every numeric and categorical column
			except the target and weights.
		weights: Column name or array of row weights. Scatter markers are
			sized by weight unless ``size_values`` is given.
		color_values: Column name or array: color the scatter panels' points
			by it, as in ``qv.plots.scatter``, with one colorbar or legend.
			Needs a numeric target (the only case with scatter panels).
		size_values: Column name or array: size the scatter panels' points
			by it, with one size legend. Needs a numeric target.
		column_types: ``{column: kind}`` type overrides (target included).
		top_n: Categorical features and targets show their ``top_n`` most
			common categories (noted in the panel title when cut).
		max_points: Scatter panels draw the same random sample of at most this
			many rows (noted on the figure); ``None`` draws every row.
		seed: Random seed for that sample.
		color: One color spec, or ``{column: spec}``. With ``color_values``,
			a single spec is the colormap or category colors of the points.
		color_by: How a colormap colors the target panel's bars, as in
			``qv.plots.hist``.
		orientation: ``"vertical"`` or ``"horizontal"`` box plots and
			stacked bars.
		grid, ncols, panel_size, figsize: Layout, as for ``qv.hist``.
	"""
	require_dataframe(df, "df")
	require_columns(df, [target], "target")
	require_positive_int(top_n, "top_n")
	require_one_of(orientation, ORIENTATIONS, "orientation")
	weight_values = resolve_series(weights, df, "weights")

	target_kind = infer_column_types(
		df, columns=[target], column_types=column_types
	)[target]
	if target_kind not in (NUMERIC, CATEGORICAL):
		raise ValueError(
			"target must be numeric or categorical, "
			f"but {target!r} looks {target_kind}"
		)
	if target_kind != NUMERIC and (
		color_values is not None or size_values is not None
	):
		raise ValueError(
			"color_values and size_values apply to scatter panels, "
			"which need a numeric target"
		)
	if columns is not None and target in columns:
		raise ValueError(f"columns must not include the target {target!r}")
	features, types = select_columns(
		df,
		columns,
		(NUMERIC, CATEGORICAL),
		column_types=column_types,
		exclude=excluded_names(weights, target, color_values, size_values),
		function="target",
	)
	colors = resolve_column_colors(color, [target, *features])

	rows = np.arange(len(df))
	if max_points is not None:
		rows = sample_indices(len(df), max_points, seed=seed)
	sample = df.iloc[rows]
	encoding = point_encoding(
		df,
		color_values,
		size_values,
		weights,
		None if is_dict(color) else color,
	)

	target_values = df[target]
	target_truncated = False
	if target_kind == CATEGORICAL:
		target_values, target_truncated = _top_categories(
			target_values, weight_values, top_n
		)
		target_classes, class_colors = _target_classes(
			df[target], weight_values, top_n
		)

	fig, axes = panels(
		1 + len(features),
		separate=not grid,
		ncols=ncols,
		panel_size=panel_size,
		figsize=figsize,
	)
	target_title = f"{pretty_label(target)} (Target)"
	if target_kind == NUMERIC:
		plots.hist(
			df[target],
			weights=weight_values,
			color=colors[target],
			color_by=color_by,
			title=target_title,
			xlabel="",
			ax=axes[0],
		)
	else:
		plots.bar(
			df[target],
			weights=weight_values,
			top_n=top_n,
			color=colors[target],
			color_by=color_by,
			title=target_title,
			xlabel="",
			ax=axes[0],
		)

	scatter_axes = []
	stacked_axes = []
	for ax, feature in zip(axes[1:], features, strict=True):
		title = pretty_label(feature)
		feature_color = colors[feature]
		if types[feature] == NUMERIC and target_kind == NUMERIC:
			scatter_axes.append(ax)
			options = scatter_options(encoding, rows)
			if encoding.colors_by is None:
				options["color"] = feature_color
			if not grid:  # separate figures each get their own keys
				options.update(colorbar=True, legend=True)
			plots.scatter(
				sample[feature],
				sample[target],
				marker_size=TARGET_MARKER_SIZE,
				max_points=None,
				title=title,
				xlabel="",
				ylabel=pretty_label(target),
				ax=ax,
				**options,
			)
		elif types[feature] == NUMERIC:
			plots.box(
				df[feature],
				by=target_values,
				weights=weight_values,
				color=feature_color,
				orientation=orientation,
				title=title,
				xlabel="",
				ylabel="",
				ax=ax,
			)
		else:
			feature_values, truncated = _top_categories(
				df[feature], weight_values, top_n
			)
			if truncated:
				title = f"{title} (Top {top_n})"
			if target_kind == NUMERIC:
				plots.box(
					df[target],
					by=feature_values,
					weights=weight_values,
					color=feature_color,
					orientation=orientation,
					title=title,
					**_target_axis_labels(target, orientation),
					ax=ax,
				)
			else:
				stacked_axes.append(ax)
				plots.stacked_bar(
					target_classes,
					by=feature_values,
					weights=weight_values,
					top_n=None,
					color=class_colors,
					orientation=orientation,
					legend=not grid,  # a grid gets one legend, below
					title=title,
					xlabel="",
					ylabel="",
					ax=ax,
				)

	notes = []
	if target_truncated:
		notes.append(f"target shows its top {top_n} classes")
	if scatter_axes and len(rows) < len(df):
		notes.append(f"scatter panels show {len(rows):,} of {len(df):,} rows")
	if grid and scatter_axes and encoding.used:
		add_figure_keys(fig, axes, encoding, TARGET_MARKER_SIZE)
	if grid and stacked_axes:
		fig.legend(
			handles=patch_handles(class_colors, class_colors.values()),
			title=pretty_label(target),
			loc="outside right upper",
			fontsize="small",
			title_fontsize="small",
		)
	if grid:
		blank_inner_ylabels(axes, grid_shape(len(axes), ncols)[1])
		if notes:
			add_figure_note(fig, "; ".join(notes))
	elif notes:
		add_figure_note(fig[0], "; ".join(notes))
	return GridOutput(result=None, fig=fig, axes=axes)
