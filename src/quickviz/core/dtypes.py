"""Column type inference.

Every column gets one of these kinds, which decides how it is plotted:

- ``"numeric"``: continuous numbers (histograms, box/violin, scatter).
- ``"categorical"``: labels, booleans, and integers with few distinct values
  (bars).
- ``"datetime"``: timestamps.
- ``"id"``: text where nearly every value is unique (skipped by default).
- ``"other"``: anything else (skipped by default).
"""

import pandas as pd

from .coerce import resolve_columns
from .type_checks import is_categorical_dtype, is_dict
from .validation import require_columns, require_one_of, require_positive_int

NUMERIC = "numeric"
CATEGORICAL = "categorical"
DATETIME = "datetime"
ID = "id"
OTHER = "other"

COLUMN_TYPES = (NUMERIC, CATEGORICAL, DATETIME, ID, OTHER)

DEFAULT_MAX_CATEGORIES = 20
DEFAULT_ID_RATIO = 0.9


def infer_column_type(
	series,
	max_categories=DEFAULT_MAX_CATEGORIES,
	id_ratio=DEFAULT_ID_RATIO,
):
	"""Infer the kind of a single Series.

	Integer columns with at most ``max_categories`` distinct values are treated
	as categorical. Text columns with more than ``max_categories`` distinct
	values, where the share of distinct values exceeds ``id_ratio``, are "id".
	"""
	require_positive_int(max_categories, "max_categories")
	dtype = series.dtype
	types = pd.api.types

	if types.is_bool_dtype(dtype) or is_categorical_dtype(dtype):
		return CATEGORICAL

	if types.is_datetime64_any_dtype(dtype):
		return DATETIME

	if types.is_numeric_dtype(dtype):
		if types.is_integer_dtype(dtype) and series.nunique() <= max_categories:
			return CATEGORICAL
		return NUMERIC

	if types.is_object_dtype(dtype) or types.is_string_dtype(dtype):
		n_unique = series.nunique()
		n_present = series.notna().sum()
		if (
			n_unique > max_categories
			and n_present
			and n_unique / n_present > id_ratio
		):
			return ID
		return CATEGORICAL

	return OTHER


def infer_column_types(
	df,
	columns=None,
	column_types=None,
	max_categories=DEFAULT_MAX_CATEGORIES,
	id_ratio=DEFAULT_ID_RATIO,
):
	"""Return ``{column: kind}`` for ``columns`` (default: all columns).

	``column_types`` is an optional ``{column: kind}`` dict of overrides that
	take priority over inference.
	"""
	columns = resolve_columns(df, columns)
	overrides = resolve_column_type_overrides(df, column_types)

	result = {}
	for column in columns:
		if column in overrides:
			result[column] = overrides[column]
		else:
			result[column] = infer_column_type(
				df[column], max_categories=max_categories, id_ratio=id_ratio
			)
	return result


def resolve_column_type_overrides(df, column_types):
	"""Validate a ``{column: kind}`` overrides dict; return it as a dict."""
	if column_types is None:
		return {}
	if not is_dict(column_types):
		raise TypeError(
			"column_types must be a dict of {column: kind}, "
			f"got {type(column_types).__name__}"
		)
	require_columns(df, list(column_types), "column_types")
	for column, kind in column_types.items():
		require_one_of(kind, COLUMN_TYPES, f"column_types[{column!r}]")
	return dict(column_types)


def columns_of_type(types, *kinds):
	"""Columns in a ``{column: kind}`` dict whose kind is one of ``kinds``."""
	for kind in kinds:
		require_one_of(kind, COLUMN_TYPES, "kind")
	return [column for column, kind in types.items() if kind in kinds]
