"""``require_*`` helpers: check an argument and raise a clear error naming it.

Each function returns its input unchanged so it can be used inline:

	df = require_dataframe(df, "df")
"""

import pandas as pd

from .type_checks import (
	is_dataframe,
	is_integer,
	is_list_like,
	is_number,
	is_series,
	is_string,
)


def _type_name(x):
	return type(x).__name__


def require_string(x, name="value"):
	if not is_string(x):
		raise TypeError(f"{name} must be a string, got {_type_name(x)}")
	return x


def require_series(x, name="value"):
	if not is_series(x):
		raise TypeError(f"{name} must be a pandas Series, got {_type_name(x)}")
	return x


def require_dataframe(x, name="value"):
	if not is_dataframe(x):
		raise TypeError(
			f"{name} must be a pandas DataFrame, got {_type_name(x)}"
		)
	return x


def require_list_like(x, name="value"):
	if not is_list_like(x):
		raise TypeError(
			f"{name} must be list-like (list, tuple, array, Series), "
			f"got {_type_name(x)}"
		)
	return x


def require_positive_int(x, name="value"):
	if not is_integer(x):
		raise TypeError(f"{name} must be an integer, got {_type_name(x)}")
	if x <= 0:
		raise ValueError(f"{name} must be positive, got {x}")
	return x


def require_positive_number(x, name="value"):
	if not is_number(x):
		raise TypeError(f"{name} must be a number, got {_type_name(x)}")
	if x <= 0:
		raise ValueError(f"{name} must be positive, got {x}")
	return x


def require_one_of(x, options, name="value"):
	if x not in options:
		choices = ", ".join(repr(option) for option in options)
		raise ValueError(f"{name} must be one of {choices}; got {x!r}")
	return x


def require_columns(df, columns, name="columns"):
	"""Check that every entry of ``columns`` is a column of ``df``."""
	missing = [column for column in columns if column not in df.columns]
	if missing:
		raise KeyError(f"{name} not found in DataFrame: {missing}")
	return columns


def require_same_length(arrays, names):
	"""Check that all ``arrays`` are one length; ``names`` label the error."""
	lengths = [len(array) for array in arrays]
	if len(set(lengths)) > 1:
		details = ", ".join(
			f"{name}={length}"
			for name, length in zip(names, lengths, strict=True)
		)
		raise ValueError(f"Lengths do not match: {details}")
	return arrays


def require_numeric(series, name="values"):
	"""Check that a Series holds numbers (booleans do not count)."""
	dtype = series.dtype
	if pd.api.types.is_bool_dtype(dtype) or not pd.api.types.is_numeric_dtype(
		dtype
	):
		raise TypeError(f"{name} must be numeric, got dtype {dtype}")
	return series
