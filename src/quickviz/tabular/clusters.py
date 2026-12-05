"""Profile each column by cluster (or any grouping), with an overall group."""

import pandas as pd

from .. import plots
from ..core.coerce import resolve_series
from ..core.colors import resolve_group_colors
from ..core.decorators import with_grid
from ..core.dtypes import CATEGORICAL, NUMERIC
from ..core.labels import category_labels, pretty_label
from ..core.layout import blank_inner_ylabels, grid_shape, panels
from ..core.outputs import GridOutput
from ..core.selection import excluded_names, select_columns
from ..core.type_checks import is_categorical_dtype
from ..core.validation import require_dataframe, require_one_of

OVERALL_LABEL = "Overall"
OVERALL_COLOR = "0.6"
KINDS = ("violin", "box")


def _group_order(groups):
	present = groups.dropna()
	if is_categorical_dtype(groups.dtype):
		used = set(present.unique())
		keys = [c for c in groups.cat.categories if c in used]
	else:
		keys = sorted(present.unique())
	return category_labels(keys)


def with_overall(values, groups, weights=None, include_overall=True):
	"""Long-form copy of ``values`` with an ``"Overall"`` group in front.

	Returns ``(values, groups, weights)`` where ``groups`` is an ordered
	categorical: ``"Overall"`` (every row) first, then each group.
	"""
	labels = groups.map(
		lambda key: category_labels([key])[0], na_action="ignore"
	)
	order = _group_order(groups)
	parts_values = [values]
	parts_groups = [labels]
	parts_weights = [weights]
	if include_overall:
		parts_values.insert(0, values)
		parts_groups.insert(0, pd.Series(OVERALL_LABEL, index=values.index))
		parts_weights.insert(0, weights)
		order = [OVERALL_LABEL, *order]
	long_values = pd.concat(parts_values, ignore_index=True).rename(values.name)
	long_groups = pd.Series(
		pd.Categorical(
			pd.concat(parts_groups, ignore_index=True), categories=order
		),
		name=groups.name,
	)
	long_weights = (
		None if weights is None else pd.concat(parts_weights, ignore_index=True)
	)
	return long_values, long_groups, long_weights


@with_grid
def clusters(
	df,
	by,
	columns=None,
	*,
	weights=None,
	column_types=None,
	kind="violin",
	include_overall=True,
	top_n=10,
	color=None,
	grid=True,
	ncols=None,
	panel_size=None,
	figsize=None,
):
	"""How each column differs between clusters (or any groups).

	Numeric columns get one violin (or box) per cluster; categorical columns
	get one stacked bar of category shares per cluster. An ``"Overall"``
	group of all rows comes first, in grey, for reference.

	Args:
		by: Cluster of each row: a column name or an array (such as the
			labels returned by a clustering model).
		columns: Columns to profile; ``None`` uses every numeric and
			categorical column except ``by`` and ``weights``.
		weights: Column name or array of row weights.
		column_types: ``{column: kind}`` type overrides.
		kind: ``"violin"`` or ``"box"`` for numeric columns.
		include_overall: Add the ``"Overall"`` group.
		top_n: Categories kept per categorical column; the rest are combined
			into ``"(other)"``.
		color: Colors for the clusters in numeric panels (``None`` uses the
			style's cycle).
		grid, ncols, panel_size, figsize: Layout, as for ``qv.hist``.
	"""
	require_dataframe(df, "df")
	require_one_of(kind, KINDS, "kind")
	groups = resolve_series(by, df, "by")
	if groups is None:
		raise TypeError("by must be a column name or an array of clusters")
	weight_values = resolve_series(weights, df, "weights")
	selected, types = select_columns(
		df,
		columns,
		(NUMERIC, CATEGORICAL),
		column_types=column_types,
		exclude=excluded_names(by, weights),
		function="clusters",
	)

	n_groups = len(_group_order(groups))
	group_colors = list(resolve_group_colors(color, n_groups))
	if include_overall:
		group_colors = [OVERALL_COLOR, *group_colors]
	distribution_plot = plots.violin if kind == "violin" else plots.box

	fig, axes = panels(
		len(selected),
		separate=not grid,
		ncols=ncols,
		panel_size=panel_size,
		figsize=figsize,
	)
	for ax, column in zip(axes, selected, strict=True):
		values, long_groups, long_weights = with_overall(
			df[column], groups, weight_values, include_overall
		)
		if types[column] == NUMERIC:
			distribution_plot(
				values,
				by=long_groups,
				weights=long_weights,
				color=group_colors,
				title=pretty_label(column),
				xlabel="",
				ylabel="",
				ax=ax,
			)
		else:
			plots.stacked_bar(
				values,
				by=long_groups,
				weights=long_weights,
				top_n=top_n,
				title=pretty_label(column),
				xlabel="",
				ax=ax,
			)
	if grid:
		blank_inner_ylabels(axes, grid_shape(len(selected), ncols)[1])
	return GridOutput(result=None, fig=fig, axes=axes)
