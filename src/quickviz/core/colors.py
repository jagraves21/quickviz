"""Turn the many ways of saying "color" into an explicit array of RGBA colors.

``color`` arguments in QuickViz accept:

- ``None``: the style's first cycle color (``"C0"``).
- a single color: ``"red"``, ``"C2"``, ``"#1f77b4"``, ``(0.1, 0.2, 0.5)``.
- a list of colors: cycled to the number needed.
- a colormap name or ``Colormap``: ``"viridis"``. Spread evenly across items,
  or mapped through ``values`` when coloring by value.

A string that is both a color and a colormap name (``"gray"``) is a color.
"""

from itertools import cycle, islice

from matplotlib import colormaps
from matplotlib.colors import Normalize, to_rgba, to_rgba_array
import numpy as np

from .coerce import ensure_array
from .type_checks import (
	is_color,
	is_colormap,
	is_dict,
	is_list_like,
	is_string,
)
from .validation import require_one_of

DEFAULT_COLOR = "C0"
DEFAULT_COLORMAP = "viridis"


def resolve_colormap(color):
	"""Return a ``Colormap`` if ``color`` names or is one, else ``None``."""
	if is_colormap(color):
		return color
	if is_string(color) and not is_color(color) and color in colormaps:
		return colormaps[color]
	return None


def resolve_colors(color, count, values=None, vmin=None, vmax=None):
	"""Return an ``(count, 4)`` RGBA array.

	``values`` (length ``count``) map each item through a colormap; they require
	``color`` to be a colormap. ``vmin`` / ``vmax`` default to the range of
	``values``.
	"""
	if count < 0:
		raise ValueError(f"count must be non-negative, got {count}")
	if count == 0:
		return np.empty((0, 4))

	cmap = resolve_colormap(color)

	if values is not None:
		if color is None:
			cmap = colormaps[DEFAULT_COLORMAP]
		if cmap is None:
			raise ValueError(
				"Coloring by value needs a colormap (e.g. 'viridis'), "
				f"got color={color!r}"
			)
		values = ensure_array(values, dtype=float)
		if len(values) != count:
			raise ValueError(
				f"values has length {len(values)}, expected {count}"
			)
		vmin = np.nanmin(values) if vmin is None else vmin
		vmax = np.nanmax(values) if vmax is None else vmax
		return cmap(Normalize(vmin=vmin, vmax=vmax)(values))

	if cmap is not None:
		positions = (
			np.array([0.5]) if count == 1 else np.linspace(0.0, 1.0, count)
		)
		return cmap(positions)

	if color is None:
		color = DEFAULT_COLOR

	if is_color(color):
		return np.tile(to_rgba(color), (count, 1))

	if is_list_like(color):
		colors = list(color)
		if not colors:
			raise ValueError("color list is empty")
		return to_rgba_array(list(islice(cycle(colors), count)))

	raise ValueError(f"Not a color, color list or colormap: {color!r}")


def resolve_column_colors(color, columns):
	"""Return ``{column: color_spec}`` for a grid of per-column plots.

	``color`` may be one color spec used for every column, or a dict mapping
	some or all columns to their own color spec (others use the default).
	"""
	columns = list(columns)
	if not is_dict(color):
		return dict.fromkeys(columns, color)

	unknown = [key for key in color if key not in columns]
	if unknown:
		raise KeyError(
			f"color has entries for columns not being plotted: {unknown}"
		)
	return {column: color.get(column) for column in columns}


OTHER_COLOR = "0.75"


def cycle_colors(count):
	"""The style's color cycle (``"C0"``, ``"C1"``, ...), repeated as needed."""
	return resolve_colors([f"C{i}" for i in range(10)], count)


def resolve_group_colors(color, count):
	"""Colors for ``count`` groups (datasets, clusters, categories).

	``None`` gives distinct colors from the style's cycle; anything else is
	resolved like any ``color`` argument, so a colormap spreads across groups.
	"""
	if color is None:
		return cycle_colors(count)
	return resolve_colors(color, count)


def resolve_category_colors(labels, color=None, other_label="(other)"):
	"""Like ``resolve_group_colors``, but ``other_label`` is grey unless
	given. ``color`` may also be a ``{label: color}`` dict, which keeps each
	label's color fixed whichever labels are present.
	"""
	labels = list(labels)
	if is_dict(color):
		missing = [
			label
			for label in labels
			if label not in color and label != other_label
		]
		if missing:
			raise ValueError(f"color has no entry for {missing}")
		return [to_rgba(color.get(label, OTHER_COLOR)) for label in labels]
	named = [label for label in labels if label != other_label]
	colors = iter(resolve_group_colors(color, len(named)))
	return [
		to_rgba(OTHER_COLOR) if label == other_label else next(colors)
		for label in labels
	]


BAR_COLOR_BY = ("count", "position")


def resolve_bar_colors(color, heights, color_by="count"):
	"""Colors for bars of the given ``heights``.

	With a colormap, ``color_by="count"`` colors each bar by its height
	(count, density or share) and ``"position"`` spreads the colormap from
	the first bar to the last. Any other ``color`` is used as given.
	"""
	require_one_of(color_by, BAR_COLOR_BY, "color_by")
	heights = ensure_array(heights, dtype=float)
	if color_by == "count" and resolve_colormap(color) is not None:
		return resolve_colors(color, len(heights), values=heights)
	return resolve_colors(color, len(heights))
