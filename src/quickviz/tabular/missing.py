"""Where a DataFrame has missing values."""

from matplotlib.colors import ListedColormap, to_rgba
from matplotlib.ticker import PercentFormatter
import numpy as np

from ..core.coerce import resolve_columns
from ..core.colors import resolve_colors
from ..core.decorators import with_ax
from ..core.labels import category_labels, set_category_ticks
from ..core.validation import require_dataframe, require_positive_int

PRESENT_COLOR = "#e6e6e6"
MIN_BAR_SLOTS = 4


@with_ax(figsize=(5.0, 3.0))
def missing(
	df,
	columns=None,
	*,
	only_missing=False,
	color=None,
	title=None,
	ax,
):
	"""Horizontal bars of the share of missing values in each column.

	Args:
		columns: Columns to check; ``None`` checks every column.
		only_missing: Leave out columns with no missing values. When that
			leaves nothing, the plot says so.
		color: Bar color.
		title: Title; ``None`` leaves it empty.
	"""
	require_dataframe(df, "df")
	columns = resolve_columns(df, columns)
	share = (
		df[columns].isna().mean().sort_values(ascending=False, kind="stable")
	)
	if only_missing:
		share = share[share > 0]

	ax.set_title("" if title is None else title)
	if share.empty:
		ax.text(
			0.5,
			0.5,
			"No missing values",
			ha="center",
			va="center",
			transform=ax.transAxes,
		)
		ax.set_xticks([])
		ax.set_yticks([])
		return

	positions = np.arange(len(share))
	ax.barh(
		positions, share.to_numpy(), color=resolve_colors(color, 1), height=0.7
	)
	set_category_ticks(ax, positions, category_labels(share.index), axis="y")
	# Keep bars a steady thickness by leaving room for at least four, with
	# the spare room split above and below so the bars sit centered. First on
	# top.
	pad = max(MIN_BAR_SLOTS - len(share), 0) / 2
	ax.set_ylim(len(share) - 0.5 + pad, -0.5 - pad)
	ax.set_xlim(0, 1)
	ax.xaxis.set_major_formatter(PercentFormatter(1.0))
	ax.bar_label(
		ax.containers[0],
		labels=[f"{value:.1%}" for value in share],
		padding=2,
		fontsize="x-small",
	)
	ax.grid(False, axis="y")
	ax.set_xlabel("Missing")


@with_ax(figsize=(6.0, 4.0))
def missing_matrix(
	df,
	columns=None,
	*,
	max_rows=300,
	color="C3",
	title=None,
	ax,
):
	"""Grid of rows by columns with missing cells marked, to show patterns.

	Args:
		columns: Columns to show; ``None`` shows every column.
		max_rows: Show an evenly spaced selection of at most this many rows,
			in their original order, so each row stays visible; ``None``
			shows every row.
		color: Color of missing cells.
		title: Title; ``None`` leaves it empty.
	"""
	require_dataframe(df, "df")
	columns = resolve_columns(df, columns)
	if len(df) == 0 or not columns:
		raise ValueError("missing_matrix needs at least one row and one column")

	rows = np.arange(len(df))
	if max_rows is not None:
		require_positive_int(max_rows, "max_rows")
		if len(df) > max_rows:
			rows = np.unique(
				np.linspace(0, len(df) - 1, max_rows).round().astype(int)
			)
	is_missing = df[columns].iloc[rows].isna().to_numpy()

	cmap = ListedColormap([to_rgba(PRESENT_COLOR), to_rgba(color)])
	ax.imshow(
		is_missing,
		aspect="auto",
		cmap=cmap,
		vmin=0,
		vmax=1,
		interpolation="nearest",
		interpolation_stage="rgba",  # resample colors, not the 0/1 data
	)
	ax.grid(False)
	set_category_ticks(
		ax, np.arange(len(columns)), category_labels(columns), axis="x"
	)
	ax.tick_params(axis="x", length=0)
	ax.set_yticks([])
	shown = (
		f"{len(rows):,} of {len(df):,} Rows"
		if len(rows) < len(df)
		else f"{len(df):,} Rows"
	)
	ax.set_ylabel(shown)
	ax.set_title("" if title is None else title)
