"""Readable axis labels and titles derived from column names."""

import re

import pandas as pd

from .validation import require_one_of

ORIENTATIONS = ("vertical", "horizontal")


def pretty_label(label):
	"""Make a column name readable: ``"sale_price"`` -> ``"Sale price"``.

	Underscores become spaces and the first letter is capitalized when the
	first word is all lower case, so names like ``"pH"`` or ``"GDP"`` are kept.
	"""
	if label is None:
		return ""
	text = re.sub(r"\s+", " ", str(label).replace("_", " ")).strip()
	if not text:
		return ""
	first_word = text.split(" ", 1)[0]
	if first_word.islower():
		text = text[0].upper() + text[1:]
	return text


MINOR_WORDS = frozenset(
	{
		"a",
		"an",
		"and",
		"as",
		"at",
		"by",
		"for",
		"in",
		"of",
		"on",
		"or",
		"per",
		"the",
		"to",
		"vs",
	}
)


def title_case(text):
	"""Title Case for label text: ``"rows per day"`` -> ``"Rows per Day"``.

	Each word gets a capital first letter, except short words such as "of"
	and "per" after the first. Only all-lower-case words change, so
	``"GDP"`` and ``"pH"`` keep their capitals.
	"""
	words = text.split(" ")
	return " ".join(
		word
		if not word.islower() or (position and word in MINOR_WORDS)
		else word[0].upper() + word[1:]
		for position, word in enumerate(words)
	)


def resolve_axis_labels(
	xlabel,
	ylabel,
	value_label,
	measure_label,
	orientation="vertical",
):
	"""Fill in default axis labels for a plot of values against a measure.

	For a vertical plot the values run along x and the measure (count,
	density...) along y; a horizontal plot swaps them. Explicit ``xlabel`` /
	``ylabel`` always win; pass ``""`` to blank a label.
	"""
	require_one_of(orientation, ORIENTATIONS, "orientation")
	if orientation == "vertical":
		default_x, default_y = value_label, measure_label
	else:
		default_x, default_y = measure_label, value_label
	return (
		default_x if xlabel is None else xlabel,
		default_y if ylabel is None else ylabel,
	)


def resolve_title(title, default):
	"""Use ``title`` when given (``""`` blanks it), else ``default``."""
	return default if title is None else title


MISSING_LABEL = "(missing)"


def category_label(value):
	"""Text for one category on an axis; missing values read ``"(missing)"``."""
	if value is None or (
		not pd.api.types.is_list_like(value) and pd.isna(value)
	):
		return MISSING_LABEL
	return str(value)


def category_labels(values):
	return [category_label(value) for value in values]


def auto_label_rotation(labels):
	"""45 degrees when horizontal tick labels would likely overlap, else 0."""
	if not labels:
		return 0
	longest = max(len(label) for label in labels)
	return 45 if len(labels) * longest > 30 or longest > 12 else 0


def set_category_ticks(ax, positions, labels, axis="x", rotation=None):
	"""Put text ``labels`` at ``positions`` on the ``"x"`` or ``"y"`` axis.

	x tick labels are rotated automatically when crowded (``rotation=None``).
	"""
	require_one_of(axis, ("x", "y"), "axis")
	labels = list(labels)
	if axis == "x":
		if rotation is None:
			rotation = auto_label_rotation(labels)
		ax.set_xticks(positions, labels)
		if rotation:
			ax.tick_params(axis="x", labelrotation=rotation)
			for text in ax.get_xticklabels():
				text.set_horizontalalignment("right")
				text.set_rotation_mode("anchor")
	else:
		ax.set_yticks(positions, labels)
		if rotation:
			ax.tick_params(axis="y", labelrotation=rotation)
