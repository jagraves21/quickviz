"""Single-axes plots of two variables: scatter, hexbin and line.

``x`` and ``y`` are Series (their names label the axes) or 1D array-likes of
the same length. Rows where either is missing are ignored.
"""

from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
import numpy as np

from ..core.coerce import prepare_series
from ..core.colors import (
	DEFAULT_COLORMAP,
	resolve_colormap,
	resolve_colors,
)
from ..core.decorators import with_ax
from ..core.dtypes import CATEGORICAL, NUMERIC, infer_column_type
from ..core.labels import pretty_label
from ..core.legends import category_handles, category_palette, size_handles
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


SIZE_RANGE = 4.0  # the largest size value gets this many times the base area


def color_kind(values):
	"""``"numeric"`` or ``"categorical"``: how ``color_values`` are shown."""
	kind = infer_column_type(values)
	if kind not in (NUMERIC, CATEGORICAL):
		raise TypeError(
			"color_values must be numbers or categories, "
			f"but {values.name or 'they'!s} look {kind}"
		)
	return kind


def size_scale(sizes, size_max, base_area):
	"""``(largest, scale)``: the value given the biggest marker, and the
	factor turning a value into a marker area in points^2."""
	require_numeric(sizes, "size_values")
	if (sizes < 0).any():
		raise ValueError("size_values must be non-negative")
	largest = float(sizes.max() if size_max is None else size_max)
	scale = SIZE_RANGE * base_area / largest if largest > 0 else 0.0
	return largest, scale


@with_ax(figsize=(4.0, 3.5))
def scatter(
	x,
	y,
	*,
	weights=None,
	size_values=None,
	color_values=None,
	color=None,
	marker_size=None,
	alpha=None,
	vmin=None,
	vmax=None,
	size_max=None,
	colorbar=True,
	legend=True,
	max_points=DEFAULT_MAX_POINTS,
	seed=0,
	title=None,
	xlabel=None,
	ylabel=None,
	ax,
):
	"""Scatter plot of ``y`` against ``x``, optionally sized and colored by
	other variables.

	Args:
		x, y: Series or arrays of the same length.
		weights: Optional weight per point, shown as marker area. Shorthand
			for ``size_values=weights``; give one or the other.
		size_values: Optional non-negative number per point, shown as marker
			area: proportional to the value, so 0 is invisible and the
			largest value gets the biggest marker. A legend shows a few
			reference sizes.
		color_values: Optional value per point, shown as color. Numbers use
			the colormap ``color`` (default ``"viridis"``) and get a
			colorbar; categories get one color each (``color`` may be a list
			or colormap) and a legend.
		color: Marker color when there are no ``color_values``; a colormap
			is only allowed with ``color_values``.
		marker_size: Marker area in points^2 (for sized markers, the area
			of a value of ``size_max / 4``); ``None`` picks one from the
			number of points.
		alpha: Marker opacity; ``None`` picks one from the number of points.
		vmin, vmax: Color scale limits for numeric ``color_values``;
			default is their range.
		size_max: The size value given the biggest marker; default is the
			largest of ``size_values``. Set it to share a scale between plots.
		colorbar, legend: Draw the colorbar, and the size and category
			legends.
		max_points: Draw a random sample of at most this many points (noted in
			the corner of the plot); ``None`` draws every point.
		seed: Random seed for the sample, so reruns look the same.
		title, xlabel, ylabel: Text; ``None`` uses defaults, ``""`` blanks it.
	"""
	if weights is not None and size_values is not None:
		raise ValueError(
			"weights and size_values both set marker size; give only one"
		)
	size_name = "weights" if weights is not None else "size_values"
	x, y, sizes, colors_by = prepare_series(
		x,
		y,
		size_values if weights is None else weights,
		color_values,
		names=("x", "y", size_name, "color_values"),
	)
	if len(x) == 0:
		raise ValueError("x and y have no rows where both are present")

	n_total = len(x)
	if max_points is None:
		rows = np.arange(n_total)
	else:
		require_positive_int(max_points, "max_points")
		rows = sample_indices(n_total, max_points, seed=seed)
	n_shown = len(rows)
	base_area = (
		_auto_marker_size(n_shown) if marker_size is None else marker_size
	)
	options = {
		"alpha": _auto_alpha(n_shown) if alpha is None else alpha,
		"linewidths": 0,
		"s": base_area,
	}
	legends = []

	if sizes is not None:
		largest, scale = size_scale(sizes, size_max, base_area)
		options["s"] = sizes.iloc[rows].to_numpy(dtype=float) * scale

	kind = None
	if colors_by is None:
		if resolve_colormap(color) is not None:
			raise ValueError(
				"a colormap colors points by color_values=...; "
				"use one color here, or qv.plots.hexbin to show density"
			)
		options["c"] = resolve_colors(color, 1)
	else:
		kind = color_kind(colors_by)
		shown = colors_by.iloc[rows]
		if kind == NUMERIC:
			cmap = resolve_colormap(
				DEFAULT_COLORMAP if color is None else color
			)
			if cmap is None:
				raise ValueError(
					f"numeric color_values need a colormap, got color={color!r}"
				)
			numbers = colors_by.to_numpy(dtype=float)
			options["c"] = shown.to_numpy(dtype=float)
			options["cmap"] = cmap
			options["norm"] = Normalize(
				vmin=numbers.min() if vmin is None else vmin,
				vmax=numbers.max() if vmax is None else vmax,
			)
		else:
			categories, palette = category_palette(colors_by, color)
			options["c"] = np.array([palette[value] for value in shown])
			handles = category_handles(categories, palette)
			labels = [handle.get_label() for handle in handles]
			legends.append((handles, labels, colors_by.name))

	points = ax.scatter(x.iloc[rows], y.iloc[rows], **options)

	if kind == NUMERIC and colorbar:
		# A separate mappable keeps the colorbar opaque when points are not.
		color_scale = ScalarMappable(norm=points.norm, cmap=points.cmap)
		ax.figure.colorbar(
			color_scale, ax=ax, label=pretty_label(colors_by.name)
		)
	if sizes is not None:
		handles, labels = size_handles(largest, scale, alpha=options["alpha"])
		if handles:
			legends.append((handles, labels, sizes.name or "Size"))
	if legend:
		_draw_legends(ax, legends)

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


def _draw_legends(ax, legends):
	"""Draw each ``(handles, labels, title)`` legend inside the axes."""
	locations = ("upper left", "lower right")
	drawn = []
	for number, (handles, labels, title) in enumerate(legends):
		drawn.append(
			ax.legend(
				handles,
				labels,
				title=pretty_label(title) or None,
				loc=locations[number % len(locations)],
				fontsize="x-small",
				title_fontsize="x-small",
				framealpha=0.8,
			)
		)
	for previous in drawn[:-1]:
		ax.add_artist(previous)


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
