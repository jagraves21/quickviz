"""Figure and axes layouts shared by the multi-panel plots."""

import math

from matplotlib import pyplot as plt

from ..style import use_style
from .type_checks import is_tuple
from .validation import require_one_of, require_positive_int

DEFAULT_PANEL_SIZE = (3.2, 2.4)
DEFAULT_MAX_COLUMNS = 4


def _require_size(size, name):
	if not is_tuple(size) or len(size) != 2:
		raise TypeError(f"{name} must be a (width, height) tuple, got {size!r}")
	return size


def grid_shape(n, ncols=None):
	"""Return ``(nrows, ncols)`` for ``n`` panels (default up to 4 per row)."""
	require_positive_int(n, "n")
	if ncols is None:
		ncols = min(n, DEFAULT_MAX_COLUMNS)
	require_positive_int(ncols, "ncols")
	ncols = min(ncols, n)
	return math.ceil(n / ncols), ncols


def grid(n, ncols=None, panel_size=None, figsize=None, style=None):
	"""Create a figure with ``n`` panels. Returns ``(fig, axes)``.

	``axes`` is a flat array of exactly ``n`` axes; unused cells of the last
	row are removed. ``figsize`` defaults to ``panel_size`` times the grid
	shape.
	Use this to build your own grid of ``qv.plots`` functions::

		fig, axes = qv.grid(len(cols))
		for ax, col in zip(axes, cols):
			qv.plots.hist(df[col], ax=ax)
	"""
	nrows, ncols = grid_shape(n, ncols)
	panel_size = _require_size(panel_size or DEFAULT_PANEL_SIZE, "panel_size")
	if figsize is None:
		figsize = (ncols * panel_size[0], nrows * panel_size[1])
	_require_size(figsize, "figsize")

	with use_style(style):
		fig, axes = plt.subplots(
			nrows, ncols, figsize=figsize, squeeze=False, layout="constrained"
		)
	flat = axes.ravel()
	for ax in flat[n:]:
		ax.remove()
	return fig, flat[:n]


def pair_grid(n, panel_size=None, figsize=None, style=None):
	"""Create an ``n x n`` grid for pairwise plots. Returns ``(fig, axes)``.

	Every column shares its x-axis. Off-diagonal panels in a row share their
	y-axis; diagonal panels keep their own y-axis (for per-variable plots
	such as histograms).
	"""
	require_positive_int(n, "n")
	panel_size = _require_size(panel_size or DEFAULT_PANEL_SIZE, "panel_size")
	if figsize is None:
		figsize = (n * panel_size[0], n * panel_size[1])
	_require_size(figsize, "figsize")

	with use_style(style):
		fig, axes = plt.subplots(
			n,
			n,
			figsize=figsize,
			squeeze=False,
			sharex="col",
			layout="constrained",
		)
	for row in range(n):
		off_diagonal = [axes[row, col] for col in range(n) if col != row]
		for ax in off_diagonal[1:]:
			ax.sharey(off_diagonal[0])
	return fig, axes


def label_pair_grid(axes, labels):
	"""Label the outer edges of a pair grid and hide the inner tick labels.

	x labels go along the bottom row. Each row's y label and tick labels go in
	the left column, except where that cell is the diagonal (row 0), in which
	case they go in the right column. Diagonal panels hide their y ticks.
	"""
	nrows, ncols = axes.shape
	if nrows != ncols or len(labels) != nrows:
		raise ValueError(
			"label_pair_grid needs an n x n axes array and n labels"
		)
	n = nrows

	for row in range(n):
		# Row 0's left cell is the diagonal, so label its y axis on the right.
		y_col = n - 1 if row == 0 else 0
		for col in range(n):
			ax = axes[row, col]
			is_bottom = row == n - 1
			ax.tick_params(axis="x", labelbottom=is_bottom)
			ax.set_xlabel(labels[col] if is_bottom else "")

			if row == col:
				ax.tick_params(axis="y", left=False, labelleft=False)
				ax.set_ylabel("")
			elif col != y_col:
				ax.tick_params(axis="y", labelleft=False)
				ax.set_ylabel("")
			elif y_col == 0:
				ax.set_ylabel(labels[row])
			else:
				ax.yaxis.tick_right()
				ax.yaxis.set_label_position("right")
				ax.set_ylabel(labels[row])


def panels(n, separate=False, ncols=None, panel_size=None, figsize=None):
	"""Axes for ``n`` panels: one grid figure, or one figure per panel.

	Returns ``(fig_or_figs, axes)``: with ``separate=False`` a single figure
	and a flat array of ``n`` axes (see ``grid``); with ``separate=True`` a
	list of ``n`` figures and a list of their axes. ``figsize`` is the size of
	the whole grid, or of each separate figure.
	"""
	if not separate:
		fig, axes = grid(n, ncols=ncols, panel_size=panel_size, figsize=figsize)
		return fig, list(axes)

	require_positive_int(n, "n")
	size = figsize or panel_size or DEFAULT_PANEL_SIZE
	figs, axes = [], []
	for _ in range(n):
		fig, panel = grid(1, figsize=size)
		figs.append(fig)
		axes.append(panel[0])
	return figs, axes


def blank_inner_ylabels(axes, ncols):
	"""Keep y labels only on the first panel of each grid row."""
	for position, ax in enumerate(axes):
		if position % ncols != 0:
			ax.set_ylabel("")


def add_figure_note(fig, text):
	"""Write a small grey note under the bottom-right of the figure.

	It is placed as the figure's ``supxlabel`` so constrained layout makes room
	for it instead of letting it overlap the axes labels.
	"""
	fig.supxlabel(text, x=0.995, ha="right", fontsize="x-small", color="0.35")


def link_axis_limits(first, first_axis, second, second_axis):
	"""Keep two axes' limits equal, even across x and y.

	``first``'s ``first_axis`` (``"x"`` or ``"y"``) limits are copied to
	``second``'s ``second_axis`` now, and from then on a change to either
	(zooming, panning, ``set_xlim``) is copied to the other. Use this when the
	same values run along x in one panel and along y in another, which
	``sharex``/``sharey`` cannot express.
	"""
	require_one_of(first_axis, ("x", "y"), "first_axis")
	require_one_of(second_axis, ("x", "y"), "second_axis")
	get_first = getattr(first, f"get_{first_axis}lim")
	set_first = getattr(first, f"set_{first_axis}lim")
	get_second = getattr(second, f"get_{second_axis}lim")
	set_second = getattr(second, f"set_{second_axis}lim")

	set_second(get_first())
	copying = [False]

	def copier(getter, setter):
		def copy(_ax):
			if copying[0]:
				return
			copying[0] = True
			try:
				setter(getter())
			finally:
				copying[0] = False

		return copy

	first.callbacks.connect(
		f"{first_axis}lim_changed", copier(get_first, set_second)
	)
	second.callbacks.connect(
		f"{second_axis}lim_changed", copier(get_second, set_first)
	)
