"""Marker colors and sizes shared by every scatter panel of one figure.

``pairs`` and ``target`` draw many scatter panels. For their colors and sizes
to mean the same thing everywhere, the color scale, the category palette and
the size scale are fixed once for the whole figure, and the figure gets one
colorbar or legend instead of one per panel.
"""

from typing import NamedTuple

from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd

from ..core.coerce import resolve_series
from ..core.colors import DEFAULT_COLORMAP, resolve_colormap
from ..core.dtypes import NUMERIC
from ..core.labels import pretty_label
from ..core.legends import category_handles, category_palette, size_handles
from ..plots.bivariate import color_kind, size_scale

LEGEND_ALPHA = 0.6


class PointEncoding(NamedTuple):
	"""How markers are colored and sized, fixed for a whole figure."""

	colors_by: object
	kind: object
	vmin: object
	vmax: object
	sizes: object
	size_max: object
	color: object

	@property
	def used(self):
		return self.colors_by is not None or self.sizes is not None


def point_encoding(
	df, color_values=None, size_values=None, weights=None, color=None
):
	"""Resolve ``color_values`` and ``size_values`` (column names or arrays)
	for every scatter panel of a figure. ``weights`` sizes the markers when
	``size_values`` is not given."""
	colors_by = resolve_series(color_values, df, "color_values")
	sizes = resolve_series(size_values, df, "size_values")
	if sizes is None:
		sizes = resolve_series(weights, df, "weights")

	kind = vmin = vmax = None
	if colors_by is not None:
		kind = color_kind(colors_by)
		if kind == NUMERIC:
			numbers = colors_by.to_numpy(dtype=float)
			vmin, vmax = np.nanmin(numbers), np.nanmax(numbers)
		else:
			categories, _ = category_palette(colors_by, color)
			colors_by = colors_by.astype(pd.CategoricalDtype(categories))
	size_max = (
		None if sizes is None else float(np.nanmax(sizes.to_numpy(dtype=float)))
	)
	return PointEncoding(colors_by, kind, vmin, vmax, sizes, size_max, color)


def scatter_options(encoding, rows):
	"""Keyword arguments for ``qv.plots.scatter`` on the given row positions."""
	return {
		"size_values": None
		if encoding.sizes is None
		else encoding.sizes.iloc[rows],
		"color_values": None
		if encoding.colors_by is None
		else encoding.colors_by.iloc[rows],
		"color": encoding.color,
		"vmin": encoding.vmin,
		"vmax": encoding.vmax,
		"size_max": encoding.size_max,
		"colorbar": False,
		"legend": False,
	}


def add_figure_keys(fig, axes, encoding, base_area):
	"""One colorbar or category legend, and one size legend, for the figure."""
	keys = []
	if encoding.kind == NUMERIC:
		cmap = resolve_colormap(
			DEFAULT_COLORMAP if encoding.color is None else encoding.color
		)
		mappable = ScalarMappable(
			norm=Normalize(vmin=encoding.vmin, vmax=encoding.vmax), cmap=cmap
		)
		fig.colorbar(
			mappable,
			ax=list(np.ravel(axes)),
			label=pretty_label(encoding.colors_by.name),
			shrink=0.6,
			aspect=30,
		)
	elif encoding.kind is not None:
		categories, palette = category_palette(
			encoding.colors_by, encoding.color
		)
		handles = category_handles(categories, palette)
		keys.append(
			(handles, [h.get_label() for h in handles], encoding.colors_by.name)
		)
	if encoding.sizes is not None:
		largest, scale = size_scale(
			encoding.sizes, encoding.size_max, base_area
		)
		handles, labels = size_handles(largest, scale, alpha=LEGEND_ALPHA)
		if handles:
			keys.append((handles, labels, encoding.sizes.name or "Size"))

	locations = ("outside right upper", "outside right lower")
	for (handles, labels, title), location in zip(
		keys, locations, strict=False
	):
		fig.legend(
			handles,
			labels,
			title=pretty_label(title) or None,
			loc=location,
			fontsize="small",
			title_fontsize="small",
		)
