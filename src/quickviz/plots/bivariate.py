"""Single-axes plots of two variables: scatter, hexbin and line.

``x`` and ``y`` are Series (their names label the axes) or 1D array-likes of
the same length. Rows where either is missing are ignored.
"""

import numpy as np

from ..core.coerce import prepare_series
from ..core.colors import DEFAULT_COLORMAP, resolve_colormap, resolve_colors
from ..core.decorators import with_ax
from ..core.labels import pretty_label
from ..core.stats import sample_indices
from ..core.validation import require_numeric, require_positive_int

DEFAULT_MAX_POINTS = 20_000


def _set_text(ax, title, xlabel, ylabel, x, y):
	ax.set_title("" if title is None else title)
	ax.set_xlabel(pretty_label(x.name) if xlabel is None else xlabel)
	ax.set_ylabel(pretty_label(y.name) if ylabel is None else ylabel)


def _prepare_xy(x, y, weights=None):
	x, y, weights = prepare_series(x, y, weights, names=("x", "y", "weights"))
	if len(x) == 0:
		raise ValueError("x and y have no rows where both are present")
	return x, y, weights


def _auto_marker_size(n_shown):
	if n_shown <= 1_000:
		return 16.0
	if n_shown <= 10_000:
		return 6.0
	return 3.0


def _auto_alpha(n_shown):
	if n_shown <= 1_000:
		return 0.8
	if n_shown <= 10_000:
		return 0.5
	return 0.25


@with_ax(figsize=(4.0, 3.5))
def scatter(
	x,
	y,
	*,
	weights=None,
	color=None,
	color_by_value=False,
	marker_size=None,
	alpha=None,
	max_points=DEFAULT_MAX_POINTS,
	seed=0,
	title=None,
	xlabel=None,
	ylabel=None,
	ax,
):
	"""Scatter plot of ``y`` against ``x``.

	Args:
		x, y: Series or arrays of the same length.
		weights: Optional weight per point, shown as marker area (relative to
			the mean weight).
		color: Color, or a colormap when ``color_by_value``.
		color_by_value: Color each point by its ``y`` value through ``color``
			(default colormap ``"viridis"``).
		marker_size: Marker area in points^2; ``None`` picks one from the
			number of points.
		alpha: Marker opacity; ``None`` picks one from the number of points.
		max_points: Draw a random sample of at most this many points (noted in
			the corner of the plot); ``None`` draws every point.
		seed: Random seed for the sample, so reruns look the same.
		title, xlabel, ylabel: Text; ``None`` uses defaults, ``""`` blanks it.
	"""
	x, y, weights = _prepare_xy(x, y, weights)
	n_total = len(x)
	if max_points is None:
		rows = np.arange(n_total)
	else:
		require_positive_int(max_points, "max_points")
		rows = sample_indices(n_total, max_points, seed=seed)
	n_shown = len(rows)

	x_shown = x.iloc[rows]
	y_shown = y.iloc[rows]
	size = _auto_marker_size(n_shown) if marker_size is None else marker_size
	if weights is not None:
		shown_weights = weights.iloc[rows].to_numpy(dtype=float)
		mean_weight = shown_weights.mean()
		size = size * (shown_weights / mean_weight if mean_weight > 0 else 0.0)

	if color_by_value:
		colors = resolve_colors(
			color, n_shown, values=y_shown.to_numpy(dtype=float)
		)
	else:
		colors = resolve_colors(color, 1)

	ax.scatter(
		x_shown,
		y_shown,
		s=size,
		c=colors,
		alpha=_auto_alpha(n_shown) if alpha is None else alpha,
		linewidths=0,
	)

	if n_shown < n_total:
		ax.text(
			0.99,
			0.01,
			f"{n_shown:,} of {n_total:,} points",
			transform=ax.transAxes,
			ha="right",
			va="bottom",
			fontsize="x-small",
			color="0.35",
		)
	_set_text(ax, title, xlabel, ylabel, x, y)


@with_ax(figsize=(4.5, 3.5))
def hexbin(
	x,
	y,
	*,
	weights=None,
	gridsize=30,
	color=DEFAULT_COLORMAP,
	log=False,
	colorbar=True,
	title=None,
	xlabel=None,
	ylabel=None,
	ax,
):
	"""Hexagonal 2D histogram of numeric ``x`` and ``y``; good for many points.

	Args:
		x, y: Numeric Series or arrays of the same length.
		weights: Optional weight per point; cells show the summed weight.
		gridsize: Number of hexagons across the x direction.
		color: Colormap name or ``Colormap``.
		log: Use a logarithmic color scale.
		colorbar: Draw a color bar.
		title, xlabel, ylabel: Text; ``None`` uses defaults, ``""`` blanks it.
	"""
	x, y, weights = _prepare_xy(x, y, weights)
	require_numeric(x, "x")
	require_numeric(y, "y")
	require_positive_int(gridsize, "gridsize")
	cmap = resolve_colormap(color)
	if cmap is None:
		raise ValueError(f"color must be a colormap for hexbin, got {color!r}")

	if weights is None:
		cells = ax.hexbin(
			x,
			y,
			gridsize=gridsize,
			cmap=cmap,
			mincnt=1,
			bins="log" if log else None,
		)
	else:
		cells = ax.hexbin(
			x,
			y,
			C=weights,
			reduce_C_function=np.sum,
			gridsize=gridsize,
			cmap=cmap,
			mincnt=1,
			bins="log" if log else None,
		)
	ax.grid(False)
	if colorbar:
		label = "Weighted count" if weights is not None else "Count"
		ax.figure.colorbar(cells, ax=ax, label=label)
	_set_text(ax, title, xlabel, ylabel, x, y)


@with_ax(figsize=(4.5, 3.0))
def line(
	x,
	y,
	*,
	sort_x=True,
	color=None,
	marker=None,
	title=None,
	xlabel=None,
	ylabel=None,
	ax,
):
	"""Line plot of ``y`` against ``x``.

	Args:
		x, y: Series or arrays of the same length.
		sort_x: Sort the points by ``x`` first so the line does not zigzag.
		color: Line color.
		marker: Optional matplotlib marker such as ``"o"``.
		title, xlabel, ylabel: Text; ``None`` uses defaults, ``""`` blanks it.
	"""
	x, y, _ = _prepare_xy(x, y)
	if sort_x:
		order = np.argsort(x.to_numpy(), kind="stable")
		x, y = x.iloc[order], y.iloc[order]
	ax.plot(x, y, color=resolve_colors(color, 1)[0], marker=marker)
	_set_text(ax, title, xlabel, ylabel, x, y)
