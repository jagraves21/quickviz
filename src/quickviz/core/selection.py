"""Choosing which DataFrame columns a plot should draw."""

from .coerce import resolve_columns
from .dtypes import COLUMN_TYPES, infer_column_types
from .type_checks import is_string
from .validation import require_one_of


def select_columns(
	df,
	columns,
	kinds,
	column_types=None,
	exclude=(),
	function="this plot",
):
	"""Return ``(selected, types)`` for a DataFrame-level plot.

	- ``columns=None``: every column whose kind is in ``kinds``, except those
	in ``exclude`` (such as the weights or target column).
	- explicit ``columns``: all of them, but any whose kind is not in
	``kinds`` raises a ``ValueError`` naming it, rather than being skipped.

	``types`` is the ``{column: kind}`` dict for the selected columns.
	"""
	for kind in kinds:
		require_one_of(kind, COLUMN_TYPES, "kind")
	explicit = columns is not None
	candidates = resolve_columns(df, columns)
	types = infer_column_types(
		df, columns=candidates, column_types=column_types
	)

	if explicit:
		wrong = {
			column: kind for column, kind in types.items() if kind not in kinds
		}
		if wrong:
			raise ValueError(
				f"{function} plots {_kinds_text(kinds)} columns, "
				f"but got {wrong}. "
				"Pass column_types={...} if a column's type was guessed wrong."
			)
		selected = candidates
	else:
		excluded = set(exclude)
		selected = [
			column
			for column, kind in types.items()
			if kind in kinds and column not in excluded
		]

	if not selected:
		raise ValueError(
			f"No {_kinds_text(kinds)} columns to plot in {function}"
		)
	return selected, {column: types[column] for column in selected}


def excluded_names(*items):
	"""The column names (strings) among ``items``, to exclude from plots."""
	return tuple(item for item in items if is_string(item))


def _kinds_text(kinds):
	return " or ".join(kinds)
