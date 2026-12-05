"""``ensure_*`` / ``resolve_*`` helpers: loose input in, one type out."""

import numpy as np
import pandas as pd

from .type_checks import (
	is_dataframe,
	is_extension_array,
	is_index,
	is_list_like,
	is_numpy_array,
	is_series,
	is_string,
)
from .validation import (
	require_columns,
	require_dataframe,
	require_list_like,
	require_same_length,
)


def ensure_list(x):
	"""Return ``x`` as a list.

	``None`` gives ``[]``, a string or other scalar gives ``[x]``, and any other
	list-like gives ``list(x)``.
	"""
	if x is None:
		return []
	if is_list_like(x):
		return list(x)
	return [x]


def ensure_array(x, dtype=None):
	"""Return ``x`` as a numpy array (pandas objects via ``to_numpy``)."""
	if x is None:
		return np.empty(0, dtype=dtype)
	if is_series(x) or is_dataframe(x):
		return x.to_numpy(dtype=dtype)
	if is_numpy_array(x):
		return x if dtype is None else x.astype(dtype, copy=False)
	if is_list_like(x):
		return np.asarray(list(x), dtype=dtype)
	return np.asarray([x], dtype=dtype)


def ensure_series(x, name=None, index=None, arg_name="value"):
	"""Return ``x`` as a 1D pandas Series.

	A Series keeps its own name and index unless ``name`` / ``index`` are given.
	A one-column DataFrame is unwrapped. Arrays and lists become a new Series.
	"""
	if is_dataframe(x):
		if x.shape[1] != 1:
			raise ValueError(
				f"{arg_name} is a DataFrame with {x.shape[1]} columns; "
				"expected a single column"
			)
		x = x.iloc[:, 0]

	if is_series(x):
		series = x
	elif is_index(x) or is_extension_array(x):
		series = pd.Series(x)  # keeps pandas dtypes such as categorical order
	else:
		require_list_like(x, arg_name)
		values = ensure_array(x)
		if values.ndim != 1:
			raise ValueError(f"{arg_name} must be 1D, got {values.ndim}D")
		series = pd.Series(values)

	if index is not None:
		require_same_length([series, index], [arg_name, "index"])
		series = series.set_axis(index)
	if name is not None:
		series = series.rename(name)
	return series


def resolve_series(x, df, arg_name="value"):
	"""Turn a column name or array-like into a Series aligned to ``df.index``.

	- ``None`` returns ``None``.
	- A string is looked up as a column of ``df``.
	- A Series must carry the same index labels as ``df`` (order may differ);
	it is reordered to match ``df``.
	- Anything else list-like must have ``len(df)`` entries and is given
	``df.index``.
	"""
	if x is None:
		return None

	require_dataframe(df, "df")

	if is_string(x):
		require_columns(df, [x], arg_name)
		return df[x]

	return align_to_index(x, df.index, arg_name, reference_name="df")


def align_to_index(x, index, arg_name="value", reference_name="values"):
	"""Return ``x`` as a Series whose index is ``index``.

	- ``None`` returns ``None``.
	- A Series must carry the same labels as ``index`` (order may differ);
	it is reordered to match.
	- Anything else list-like must have ``len(index)`` entries and is given
	``index``.
	"""
	if x is None:
		return None

	if is_series(x):
		if x.index.equals(index):
			return x
		if len(x) == len(index) and x.index.sort_values().equals(
			index.sort_values()
		):
			return x.reindex(index)
		raise ValueError(
			f"{arg_name} is a Series whose index does not match the index of "
			f"{reference_name}"
		)

	series = ensure_series(x, arg_name=arg_name)
	require_same_length([series, index], [arg_name, reference_name])
	return series.set_axis(index)


def prepare_series(values, *others, names, dropna=True):
	"""Line up the inputs of a plot as Series sharing one index.

	``values`` becomes a Series (keeping its name for labels). Each of
	``others`` (``None`` allowed) is aligned to it with ``align_to_index``.
	``names`` labels every input in error messages. With ``dropna``, rows
	where any input is missing are removed. Returns a tuple.
	"""
	if len(names) != 1 + len(others):
		raise ValueError("names must label values and every other input")
	first = ensure_series(values, arg_name=names[0])
	aligned = [
		align_to_index(other, first.index, name, reference_name=names[0])
		for other, name in zip(others, names[1:], strict=True)
	]
	if dropna:
		return drop_missing(first, *aligned)
	return (first, *aligned)


def resolve_columns(df, columns, arg_name="columns"):
	"""The columns to use: all of ``df`` when ``columns`` is None."""
	require_dataframe(df, "df")
	if columns is None:
		return list(df.columns)
	columns = ensure_list(columns)
	require_columns(df, columns, arg_name)
	return columns


def drop_missing(*series):
	"""Drop rows where any of the given Series is missing.

	All Series must share the same index. ``None`` entries are passed through
	unchanged so optional inputs (such as weights) can be handled uniformly.
	"""
	present = [s for s in series if s is not None]
	if not present:
		return series

	index = present[0].index
	for s in present[1:]:
		if not s.index.equals(index):
			raise ValueError(
				"All Series passed to drop_missing must share an index"
			)

	mask = np.ones(len(index), dtype=bool)
	for s in present:
		mask &= s.notna().to_numpy()

	if mask.all():
		return series
	return tuple(None if s is None else s[mask] for s in series)
