"""Heatmap of a 2D table, such as a correlation matrix."""

from matplotlib.colors import Normalize
import numpy as np

from ..core.coerce import ensure_array
from ..core.colors import DEFAULT_COLORMAP, resolve_colormap
from ..core.decorators import with_ax
from ..core.labels import category_labels, set_category_ticks
from ..core.type_checks import is_dataframe

MAX_AUTO_ANNOTATE = 12


def format_cell(value, fmt):
	"""Format a cell value, dropping the sign of values that round to zero."""
	text = format(value, fmt)
	if text.startswith("-") and not any(digit in text for digit in "123456789"):
		return text[1:]
	return text


def _text_color(rgba):
	"""Black on light cells, white on dark ones."""
	red, green, blue = rgba[:3]
	luminance = 0.299 * red + 0.587 * green + 0.114 * blue
	return "black" if luminance > 0.5 else "white"


@with_ax(figsize=(5.0, 4.0))
def heatmap(
	matrix,
	*,
	color=DEFAULT_COLORMAP,
	vmin=None,
	vmax=None,
	annotate=None,
	fmt=".2f",
	colorbar=True,
	colorbar_label=None,
	label_rotation=None,
	title=None,
	xlabel=None,
	ylabel=None,
	ax,
):
	"""Draw a 2D table as colored cells.

	Args:
		matrix: DataFrame (its index and columns label the rows and columns)
			or 2D array. Missing values are left blank.
		color: Colormap name or ``Colormap``. For correlations a diverging map
			such as ``"RdBu_r"`` with ``vmin=-1, vmax=1`` reads well.
		vmin, vmax: Color scale limits; default is the data range.
		annotate: Write each value in its cell. ``None`` annotates when
			neither side is longer than 12.
		fmt: Format spec for annotations, e.g. ``".2f"`` or ``".0%"``.
		colorbar: Draw a color bar.
		colorbar_label: Text beside the color bar.
		label_rotation: Column label angle; ``None`` rotates when crowded.
		title, xlabel, ylabel: Text; ``None`` leaves them empty.
	"""
	if is_dataframe(matrix):
		data = matrix.to_numpy(dtype=float)
		row_labels = category_labels(matrix.index)
		column_labels = category_labels(matrix.columns)
	else:
		data = ensure_array(matrix, dtype=float)
		if data.ndim != 2:
			raise ValueError(f"matrix must be 2D, got {data.ndim}D")
		row_labels = [str(i) for i in range(data.shape[0])]
		column_labels = [str(i) for i in range(data.shape[1])]
	if data.size == 0:
		raise ValueError("matrix is empty")

	cmap = resolve_colormap(color)
	if cmap is None:
		raise ValueError(f"color must be a colormap for heatmap, got {color!r}")

	finite = data[np.isfinite(data)]
	if vmin is None:
		vmin = finite.min() if finite.size else 0.0
	if vmax is None:
		vmax = finite.max() if finite.size else 1.0
	norm = Normalize(vmin=vmin, vmax=vmax)

	n_rows, n_columns = data.shape
	image = ax.imshow(
		np.ma.masked_invalid(data),
		cmap=cmap,
		norm=norm,
		aspect="equal" if n_rows == n_columns else "auto",
		interpolation="nearest",
	)
	ax.grid(False)
	for spine in ax.spines.values():
		spine.set_visible(False)
	set_category_ticks(
		ax,
		np.arange(n_columns),
		column_labels,
		axis="x",
		rotation=label_rotation,
	)
	set_category_ticks(ax, np.arange(n_rows), row_labels, axis="y")
	ax.tick_params(length=0)

	if annotate is None:
		annotate = max(n_rows, n_columns) <= MAX_AUTO_ANNOTATE
	if annotate:
		for row in range(n_rows):
			for column in range(n_columns):
				value = data[row, column]
				if not np.isfinite(value):
					continue
				ax.text(
					column,
					row,
					format_cell(value, fmt),
					ha="center",
					va="center",
					fontsize="x-small",
					color=_text_color(cmap(norm(value))),
				)

	if colorbar:
		ax.figure.colorbar(image, ax=ax, label=colorbar_label or "")
	ax.set_title("" if title is None else title)
	ax.set_xlabel("" if xlabel is None else xlabel)
	ax.set_ylabel("" if ylabel is None else ylabel)
