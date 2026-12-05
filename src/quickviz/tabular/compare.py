"""Compare the distribution of every column across several DataFrames."""

from .. import plots
from ..core.coerce import ensure_list
from ..core.decorators import with_grid
from ..core.dtypes import CATEGORICAL, NUMERIC
from ..core.labels import pretty_label
from ..core.layout import blank_inner_ylabels, grid_shape, panels
from ..core.outputs import GridOutput
from ..core.selection import excluded_names, select_columns
from ..core.stats import ks_distance, total_variation, value_counts
from ..core.type_checks import is_dict, is_string
from ..core.validation import require_columns, require_dataframe

DEFAULT_TOP_N = 20


def _require_datasets(datasets):
	if not is_dict(datasets) or len(datasets) < 2:
		raise TypeError(
			"datasets must be a dict of at least two {name: DataFrame}, "
			'e.g. {"train": train_df, "test": test_df}'
		)
	for name, df in datasets.items():
		require_dataframe(df, f"datasets[{name!r}]")
	return datasets


def _shared_columns(datasets):
	frames = list(datasets.values())
	return [
		c for c in frames[0].columns if all(c in df.columns for df in frames)
	]


def distance(first, second, kind, first_weights=None, second_weights=None):
	"""How different two samples of one column are, from 0 (same) to 1.

	Numeric columns use the Kolmogorov-Smirnov distance (largest gap between
	the cumulative distributions); categorical columns use the total
	variation distance (half the summed difference in category shares,
	missing values counted as a category).
	"""
	if kind == NUMERIC:
		keep_first = first.notna()
		keep_second = second.notna()
		return ks_distance(
			first[keep_first],
			second[keep_second],
			None if first_weights is None else first_weights[keep_first],
			None if second_weights is None else second_weights[keep_second],
		)
	return total_variation(
		value_counts(
			first, weights=first_weights, normalize=True, dropna=False
		),
		value_counts(
			second, weights=second_weights, normalize=True, dropna=False
		),
	)


@with_grid
def compare(
	datasets,
	columns=None,
	*,
	weights=None,
	column_types=None,
	bins="auto",
	top_n=DEFAULT_TOP_N,
	show_distance=True,
	color=None,
	grid=True,
	ncols=None,
	panel_size=None,
	figsize=None,
):
	"""Compare each column across datasets, such as train and test.

	Numeric columns get overlaid histograms on shared bins, scaled to the
	same area; categorical columns get side-by-side bars of category shares.
	So datasets of different sizes compare fairly.

	Args:
		datasets: ``{name: DataFrame}`` with at least two entries. The first
			is the reference: column types are inferred from it.
		columns: Columns to compare; ``None`` uses every numeric and
			categorical column that all datasets have.
		weights: Name of a weights column present in every dataset.
		column_types: ``{column: kind}`` type overrides.
		bins: Histogram bins for numeric columns.
		top_n: Most categories shown for a categorical column.
		show_distance: Put the largest distance from the reference dataset
			in each panel title, as ``d = 0.12``: 0 means the same
			distribution and 1 means no overlap (see ``distance``).
		color: Colors for the datasets (``None`` uses the style's cycle).
		grid, ncols, panel_size, figsize: Layout, as for ``qv.hist``.
	"""
	_require_datasets(datasets)
	names = list(datasets)
	reference = datasets[names[0]]
	shared = _shared_columns(datasets)
	if weights is not None:
		if not is_string(weights):
			raise TypeError(
				"weights must be the name of a column in every dataset"
			)
		for name in names:
			require_columns(datasets[name], [weights], f"weights in {name!r}")
	if columns is not None:
		for name in names:
			require_columns(
				datasets[name], ensure_list(columns), f"columns in {name!r}"
			)
	selected, types = select_columns(
		reference[shared] if columns is None else reference,
		columns,
		(NUMERIC, CATEGORICAL),
		column_types=column_types,
		exclude=excluded_names(weights),
		function="compare",
	)

	fig, axes = panels(
		len(selected),
		separate=not grid,
		ncols=ncols,
		panel_size=panel_size,
		figsize=figsize,
	)
	for number, (ax, column) in enumerate(zip(axes, selected, strict=True)):
		samples = {name: datasets[name][column] for name in names}
		sample_weights = (
			None
			if weights is None
			else {n: datasets[n][weights] for n in names}
		)
		title = pretty_label(column)
		if show_distance:
			largest = max(
				distance(
					samples[names[0]],
					samples[name],
					types[column],
					None
					if sample_weights is None
					else sample_weights[names[0]],
					None if sample_weights is None else sample_weights[name],
				)
				for name in names[1:]
			)
			title = f"{title}  (d = {largest:.2f})"
		show_legend = number == 0 or not grid
		if types[column] == NUMERIC:
			plots.overlay_hist(
				samples,
				weights=sample_weights,
				bins=bins,
				color=color,
				legend=show_legend,
				title=title,
				xlabel="",
				ax=ax,
			)
		else:
			plots.grouped_bar(
				samples,
				weights=sample_weights,
				top_n=top_n,
				color=color,
				legend=show_legend,
				title=title,
				xlabel="",
				ax=ax,
			)
	if grid:
		blank_inner_ylabels(axes, grid_shape(len(selected), ncols)[1])
	return GridOutput(result=None, fig=fig, axes=axes)
