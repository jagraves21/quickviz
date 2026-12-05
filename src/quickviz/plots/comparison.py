"""Single-axes plots comparing several samples: overlay_hist and grouped_bar.

``samples`` is a dict of ``{name: values}``; the names label the legend.
``weights``, when given, is a dict with the same names.
"""

import numpy as np
import pandas as pd

from ..core.coerce import prepare_series
from ..core.colors import resolve_group_colors
from ..core.decorators import with_ax
from ..core.labels import category_labels, pretty_label, set_category_ticks
from ..core.stats import value_counts
from ..core.type_checks import is_dict
from ..core.validation import require_numeric

FILL_ALPHA = 0.15


def _prepare_samples(samples, weights, dropna):
	if not is_dict(samples) or not samples:
		raise TypeError("samples must be a non-empty dict of {name: values}")
	if weights is not None:
		if not is_dict(weights) or set(weights) != set(samples):
			raise ValueError(
				"weights must be a dict with the same names as samples"
			)
	prepared = {}
	for name, values in samples.items():
		sample_weights = None if weights is None else weights[name]
		values, sample_weights = prepare_series(
			values,
			sample_weights,
			names=(f"samples[{name!r}]", f"weights[{name!r}]"),
			dropna=dropna,
		)
		if sample_weights is not None and not dropna:
			keep = sample_weights.notna()
			values, sample_weights = values[keep], sample_weights[keep]
		if len(values) == 0:
			raise ValueError(f"samples[{name!r}] is empty")
		prepared[name] = (values, sample_weights)
	return prepared


def _common_name(prepared):
	names = {values.name for values, _ in prepared.values()}
	return pretty_label(names.pop()) if len(names) == 1 else ""


@with_ax(figsize=(5.0, 3.0))
def overlay_hist(
	samples,
	*,
	weights=None,
	bins="auto",
	density=True,
	color=None,
	legend=True,
	title=None,
	xlabel=None,
	ylabel=None,
	ax,
):
	"""Histograms of several numeric samples on shared bins, drawn as outlines.

	Args:
		samples: ``{name: values}`` of numeric Series or arrays.
		weights: Optional ``{name: weights}`` with the same names.
		bins: Number of bins, a numpy rule such as ``"auto"``, or edges. The
			bins are chosen from all samples together.
		density: Scale each histogram to area 1, so samples of different
			sizes can be compared. ``False`` shows counts.
		color: Colors for the samples: ``None`` uses the style's cycle, or a
			list of colors or a colormap.
		legend: Show a legend of the sample names.
		title, xlabel, ylabel: Text; ``None`` uses defaults, ``""`` blanks it.
	"""
	prepared = _prepare_samples(samples, weights, dropna=True)
	for name, (values, _) in prepared.items():
		require_numeric(values, f"samples[{name!r}]")
	pooled = np.concatenate(
		[values.to_numpy(dtype=float) for values, _ in prepared.values()]
	)
	edges = np.histogram_bin_edges(pooled, bins=bins)

	colors = resolve_group_colors(color, len(prepared))
	for (name, (values, sample_weights)), rgba in zip(
		prepared.items(), colors, strict=True
	):
		heights, _ = np.histogram(
			values.to_numpy(dtype=float),
			bins=edges,
			weights=None
			if sample_weights is None
			else sample_weights.to_numpy(dtype=float),
			density=density,
		)
		ax.stairs(heights, edges, fill=True, color=rgba, alpha=FILL_ALPHA)
		ax.stairs(heights, edges, color=rgba, linewidth=1.5, label=str(name))

	if legend:
		ax.legend()
	ax.set_title("" if title is None else title)
	ax.set_xlabel(_common_name(prepared) if xlabel is None else xlabel)
	measure = "Density" if density else "Count"
	ax.set_ylabel(measure if ylabel is None else ylabel)


@with_ax(figsize=(5.0, 3.0))
def grouped_bar(
	samples,
	*,
	weights=None,
	normalize=True,
	sort="auto",
	top_n=20,
	dropna=False,
	color=None,
	legend=True,
	label_rotation=None,
	title=None,
	xlabel=None,
	ylabel=None,
	ax,
):
	"""Side-by-side bars of how often each category occurs in each sample.

	Args:
		samples: ``{name: values}`` of categorical Series or arrays.
		weights: Optional ``{name: weights}`` with the same names.
		normalize: Show each sample's shares (so samples of different sizes
			can be compared); ``False`` shows counts.
		sort: Category order, as for ``qv.plots.bar``, based on all samples
			together.
		top_n: Show only the ``top_n`` most common categories overall.
		dropna: Leave out missing values instead of a ``"(missing)"`` group.
		color: Colors for the samples (``None`` uses the style's cycle).
		legend: Show a legend of the sample names.
		label_rotation: Category label angle; ``None`` rotates when crowded.
		title, xlabel, ylabel: Text; ``None`` uses defaults, ``""`` blanks it.
	"""
	prepared = _prepare_samples(samples, weights, dropna=False)
	pooled_values = pd.concat(
		[values for values, _ in prepared.values()], ignore_index=True
	)
	categories = value_counts(
		pooled_values, sort=sort, top_n=top_n, dropna=dropna
	).index

	colors = resolve_group_colors(color, len(prepared))
	width = 0.8 / len(prepared)
	positions = np.arange(len(categories))
	for number, ((name, (values, sample_weights)), rgba) in enumerate(
		zip(prepared.items(), colors, strict=True)
	):
		counts = value_counts(
			values,
			weights=sample_weights,
			normalize=normalize,
			sort=None,
			dropna=dropna,
		)
		heights = counts.reindex(categories, fill_value=0.0).to_numpy(
			dtype=float
		)
		offset = (number - (len(prepared) - 1) / 2) * width
		ax.bar(
			positions + offset,
			heights,
			width=width,
			color=rgba,
			label=str(name),
		)

	set_category_ticks(
		ax,
		positions,
		category_labels(categories),
		axis="x",
		rotation=label_rotation,
	)
	ax.grid(False, axis="x")
	if legend:
		ax.legend()
	ax.set_title("" if title is None else title)
	ax.set_xlabel(_common_name(prepared) if xlabel is None else xlabel)
	measure = "Share" if normalize else "Count"
	ax.set_ylabel(measure if ylabel is None else ylabel)
