"""Legend entries for what marker colors and sizes stand for."""

from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
import numpy as np

from .colors import resolve_group_colors
from .labels import category_label
from .type_checks import is_categorical_dtype

SIZE_LEGEND_COLOR = "0.5"


def category_palette(values, color=None):
	"""``(categories, {category: rgba})`` for coloring points by category.

	Categorical dtypes keep all their categories in order, so several plots
	of parts of the same data share one palette; otherwise the present
	values are sorted. ``color`` is ``None`` (the style's cycle), a list of
	colors or a colormap.
	"""
	if is_categorical_dtype(values.dtype):
		categories = list(values.cat.categories)
	else:
		categories = sorted(values.dropna().unique())
	colors = resolve_group_colors(color, len(categories))
	return categories, dict(zip(categories, colors, strict=True))


def category_handles(categories, palette):
	"""One round marker per category, labelled with the category."""
	return [
		Line2D(
			[],
			[],
			marker="o",
			linestyle="",
			markersize=5,
			color=palette[category],
			label=category_label(category),
		)
		for category in categories
	]


def patch_handles(labels, colors):
	"""One filled square per label, for keys to bars and areas."""
	return [
		Patch(facecolor=color, label=category_label(label))
		for label, color in zip(labels, colors, strict=True)
	]


def size_handles(size_max, scale, alpha=0.6, count=4):
	"""Markers for a few round reference values between 0 and ``size_max``.

	``scale`` converts a value to a marker area in points^2. Returns
	``(handles, labels)``.
	"""
	if size_max <= 0:
		return [], []
	ticks = MaxNLocator(nbins=count, steps=[1, 2, 2.5, 5, 10]).tick_values(
		0, size_max
	)
	values = [value for value in ticks if 0 < value <= size_max]
	handles = [
		Line2D(
			[],
			[],
			marker="o",
			linestyle="",
			markersize=np.sqrt(value * scale),
			color=SIZE_LEGEND_COLOR,
			alpha=alpha,
		)
		for value in values
	]
	return handles, [f"{value:.3g}" for value in values]
