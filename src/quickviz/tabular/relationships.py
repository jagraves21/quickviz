"""How the columns of a DataFrame relate: pair grids and correlations."""

import numpy as np
import pandas as pd

from .. import plots
from ..core.coerce import resolve_columns, resolve_series
from ..core.decorators import with_ax, with_grid
from ..core.dtypes import CATEGORICAL, NUMERIC
from ..core.labels import pretty_label
from ..core.layout import add_figure_note, label_pair_grid, pair_grid
from ..core.outputs import GridOutput
from ..core.selection import excluded_names, select_columns
from ..core.stats import (
	CORRELATION_METHODS,
	correlation_matrix,
	correlation_ratio,
	cramers_v,
	sample_indices,
)
from ..core.validation import (
	require_dataframe,
	require_one_of,
	require_positive_int,
)
from .markers import add_figure_keys, point_encoding, scatter_options

PAIR_KINDS = ("scatter", "hexbin")
DEFAULT_MAX_COLUMNS = 8
DEFAULT_PAIR_POINTS = 5_000
PAIR_MARKER_SIZE = 4.0


@with_grid
def pairs(
	df,
	columns=None,
	*,
	kind="scatter",
	weights=None,
	color_values=None,
	size_values=None,
	column_types=None,
	bins="auto",
	gridsize=20,
	color=None,
	max_columns=DEFAULT_MAX_COLUMNS,
	max_points=DEFAULT_PAIR_POINTS,
	seed=0,
	panel_size=(2.2, 2.0),
	figsize=None,
):
	"""Pair grid of numeric columns: histograms on the diagonal, ``kind`` plots
	(``"scatter"`` or ``"hexbin"``) off it.

	Args:
		columns: Columns to plot; ``None`` uses the numeric columns, at most
			``max_columns`` of them (noted on the figure when cut).
		kind: ``"scatter"`` or ``"hexbin"`` for the off-diagonal panels.
		weights: Column name or array; histogram heights and hexbin cells
			are weighted, and scatter markers are sized by weight unless
			``size_values`` is given.
		color_values: Column name or array: color every scatter point by it,
			as in ``qv.plots.scatter``, with one colorbar or legend for the
			figure.
		size_values: Column name or array: size every scatter point by it,
			with one size legend for the figure.
		column_types: ``{column: kind}`` type overrides.
		bins: Histogram bins for the diagonal.
		gridsize: Hexagons across, for ``kind="hexbin"``.
		color: Color of the points and histograms; with ``color_values``,
			the colormap or category colors of the points.
		max_columns: Most columns used when ``columns`` is ``None``.
		max_points: Scatter panels draw the same random sample of at most this
			many rows (noted on the figure); ``None`` draws every row.
		seed: Random seed for that sample.
		panel_size, figsize: Size of each panel, or of the whole figure.
	"""
	require_dataframe(df, "df")
	require_one_of(kind, PAIR_KINDS, "kind")
	require_positive_int(max_columns, "max_columns")
	weight_values = resolve_series(weights, df, "weights")
	encoding = point_encoding(df, color_values, size_values, weights, color)
	if kind == "hexbin" and (
		color_values is not None or size_values is not None
	):
		raise ValueError('color_values and size_values need kind="scatter"')
	selected, _ = select_columns(
		df,
		columns,
		(NUMERIC,),
		column_types=column_types,
		exclude=excluded_names(weights, color_values, size_values),
		function="pairs",
	)
	notes = []
	if columns is None and len(selected) > max_columns:
		notes.append(f"first {max_columns} of {len(selected)} numeric columns")
		selected = selected[:max_columns]

	rows = np.arange(len(df))
	if kind == "scatter" and max_points is not None:
		rows = sample_indices(len(df), max_points, seed=seed)
		if len(rows) < len(df):
			notes.append(
				f"scatter panels show {len(rows):,} of {len(df):,} rows"
			)
	sample = df.iloc[rows]
	hist_color = None if encoding.colors_by is not None else color

	n = len(selected)
	fig, axes, diagonal = pair_grid(n, panel_size=panel_size, figsize=figsize)
	blank = {"title": "", "xlabel": "", "ylabel": ""}
	for row, y_column in enumerate(selected):
		for col, x_column in enumerate(selected):
			ax = axes[row, col]
			if row == col:
				plots.hist(
					df[x_column],
					weights=weight_values,
					bins=bins,
					color=hist_color,
					ax=diagonal[row],
					**blank,
				)
			elif kind == "scatter":
				plots.scatter(
					sample[x_column],
					sample[y_column],
					marker_size=PAIR_MARKER_SIZE,
					max_points=None,
					ax=ax,
					**scatter_options(encoding, rows),
					**blank,
				)
			else:
				plots.hexbin(
					df[x_column],
					df[y_column],
					weights=weight_values,
					gridsize=gridsize,
					colorbar=False,
					ax=ax,
					**blank,
				)
	label_pair_grid(axes, [pretty_label(column) for column in selected])
	if kind == "scatter" and encoding.used:
		add_figure_keys(fig, axes, encoding, PAIR_MARKER_SIZE)
	if notes:
		add_figure_note(fig, "; ".join(notes))
	return GridOutput(result=None, fig=fig, axes=axes)


@with_ax(figsize=(5.5, 4.5))
def correlations(
	df,
	columns=None,
	*,
	method="pearson",
	weights=None,
	color="RdBu_r",
	annotate=None,
	fmt=".2f",
	title=None,
	ax,
):
	"""Heatmap of pairwise correlations between numeric columns.

	Every column with a numeric dtype is used (including integer codes that
	type inference would call categorical); booleans are not.

	Args:
		columns: Columns to correlate; ``None`` uses every numeric column.
		method: ``"pearson"`` or ``"spearman"``.
		weights: Column name or array; gives weighted correlations.
		color: Colormap; the scale is fixed at -1 to 1.
		annotate: Write values in cells; ``None`` does so for up to 12 columns.
		fmt: Format of the annotations.
		title: Title; ``None`` leaves it empty.
	"""
	require_dataframe(df, "df")
	require_one_of(method, CORRELATION_METHODS, "method")
	weight_values = resolve_series(weights, df, "weights")
	excluded = set(excluded_names(weights))

	candidates = resolve_columns(df, columns)
	numeric = [column for column in candidates if _is_plain_numeric(df[column])]
	if columns is not None and len(numeric) != len(candidates):
		wrong = [column for column in candidates if column not in numeric]
		raise ValueError(f"correlations needs numeric columns, but got {wrong}")
	if columns is None:
		numeric = [column for column in numeric if column not in excluded]
	if len(numeric) < 2:
		raise ValueError("correlations needs at least two numeric columns")

	matrix = correlation_matrix(
		df[numeric], method=method, weights=weight_values
	)
	labels = [pretty_label(column) for column in numeric]
	matrix = matrix.set_axis(labels, axis=0).set_axis(labels, axis=1)
	plots.heatmap(
		matrix,
		color=color,
		vmin=-1,
		vmax=1,
		annotate=annotate,
		fmt=fmt,
		colorbar_label=f"{method.capitalize()} Correlation",
		title=title,
		ax=ax,
	)


def _is_plain_numeric(series):
	dtype = series.dtype
	return pd.api.types.is_numeric_dtype(
		dtype
	) and not pd.api.types.is_bool_dtype(dtype)


@with_ax(figsize=(6.0, 5.0))
def associations(
	df,
	columns=None,
	*,
	weights=None,
	column_types=None,
	color="Blues",
	annotate=None,
	fmt=".2f",
	title=None,
	ax,
):
	"""Heatmap of how strongly each pair of columns is related, numeric and
	categorical alike, on one 0-to-1 scale.

	The measure depends on the pair of column types:

	- numeric and numeric: absolute Pearson correlation, ``|r|``;
	- categorical and categorical: Cramér's V;
	- categorical and numeric: the correlation ratio, eta (how much of the
	numeric column's spread the categories explain).

	All are 0 for no relationship and 1 for a perfect one. Unlike
	``correlations``, the direction of a relationship is not shown.

	Args:
		columns: Columns to use; ``None`` uses every numeric and categorical
			column except the weights.
		weights: Column name or array of row weights.
		column_types: ``{column: kind}`` type overrides.
		color: Colormap; the scale is fixed at 0 to 1.
		annotate: Write values in cells; ``None`` does so for up to 12 columns.
		fmt: Format of the annotations.
		title: Title; ``None`` leaves it empty.
	"""
	require_dataframe(df, "df")
	weight_values = resolve_series(weights, df, "weights")
	selected, types = select_columns(
		df,
		columns,
		(NUMERIC, CATEGORICAL),
		column_types=column_types,
		exclude=excluded_names(weights),
		function="associations",
	)
	if len(selected) < 2:
		raise ValueError("associations needs at least two columns")

	numeric = [column for column in selected if types[column] == NUMERIC]
	pearson = (
		correlation_matrix(df[numeric], weights=weight_values).abs()
		if len(numeric) >= 2
		else None
	)
	matrix = pd.DataFrame(
		np.eye(len(selected)), index=selected, columns=selected
	)
	for i, first in enumerate(selected):
		for second in selected[i + 1 :]:
			kinds = (types[first], types[second])
			if kinds == (NUMERIC, NUMERIC):
				value = pearson.loc[first, second]
			elif kinds == (CATEGORICAL, CATEGORICAL):
				value = cramers_v(df[first], df[second], weight_values)
			elif types[first] == CATEGORICAL:
				value = correlation_ratio(df[first], df[second], weight_values)
			else:
				value = correlation_ratio(df[second], df[first], weight_values)
			matrix.loc[first, second] = value
			matrix.loc[second, first] = value

	labels = [pretty_label(column) for column in selected]
	matrix = matrix.set_axis(labels, axis=0).set_axis(labels, axis=1)
	plots.heatmap(
		matrix,
		color=color,
		vmin=0,
		vmax=1,
		annotate=annotate,
		fmt=fmt,
		colorbar_label="Association (|r|, Cramér's V or Eta)",
		title=title,
		ax=ax,
	)
