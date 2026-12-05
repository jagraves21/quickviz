"""Readable type predicates.

This is the only module in QuickViz that calls ``isinstance``. Everything else
asks questions like ``is_series(x)`` so the intent reads clearly at the call
site.
"""

from collections.abc import Iterable, Mapping
from pathlib import PurePath

from matplotlib.colors import Colormap, is_color_like
import numpy as np
import pandas as pd

from .outputs import GridOutput


def is_string(x):
	return isinstance(x, str)


def is_bool(x):
	return isinstance(x, (bool, np.bool_))


def is_integer(x):
	return isinstance(x, (int, np.integer)) and not is_bool(x)


def is_number(x):
	return isinstance(x, (int, float, np.integer, np.floating)) and not is_bool(
		x
	)


def is_dict(x):
	return isinstance(x, Mapping)


def is_list(x):
	return isinstance(x, list)


def is_tuple(x):
	return isinstance(x, tuple)


def is_iterable(x):
	return isinstance(x, Iterable)


def is_list_like(x):
	"""True for non-string iterables: lists, tuples, arrays, Series, etc."""
	return (
		is_iterable(x)
		and not is_string(x)
		and not is_dict(x)
		and not isinstance(x, bytes)
	)


def is_path(x):
	return isinstance(x, PurePath)


def is_numpy_array(x):
	return isinstance(x, np.ndarray)


def is_series(x):
	return isinstance(x, pd.Series)


def is_dataframe(x):
	return isinstance(x, pd.DataFrame)


def is_index(x):
	return isinstance(x, pd.Index)


def is_extension_array(x):
	"""pandas arrays, such as ``pd.Categorical`` or an ``"Int64"`` array."""
	return isinstance(x, pd.api.extensions.ExtensionArray)


def is_categorical_dtype(dtype):
	return isinstance(dtype, pd.CategoricalDtype)


def is_colormap(x):
	return isinstance(x, Colormap)


def is_color(x):
	"""True for one matplotlib color: "red", "C0", "#ff0000", (1, 0, 0)."""
	return is_color_like(x)


def is_grid_output(x):
	return isinstance(x, GridOutput)
