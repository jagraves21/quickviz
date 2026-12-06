"""A one-row-per-column table describing a DataFrame."""

import pandas as pd

from ..core.coerce import resolve_columns
from ..core.dtypes import (
	CATEGORICAL,
	DATETIME,
	ID,
	NUMERIC,
	infer_column_types,
)
from ..core.validation import require_dataframe

SUMMARY_COLUMNS = (
	"type",
	"dtype",
	"missing",
	"missing_share",
	"unique",
	"mean",
	"std",
	"min",
	"max",
	"top",
	"top_share",
)


def summary(df, columns=None, *, column_types=None):
	"""Describe each column: its inferred type, gaps, and typical values.

	Returns a DataFrame with one row per column and these columns:

	- ``type``: the kind QuickViz infers (``"numeric"``, ``"categorical"``,
	``"datetime"``, ``"id"`` or ``"other"``), after ``column_types``.
	- ``dtype``: the pandas dtype.
	- ``missing``, ``missing_share``: count and share of missing values.
	- ``unique``: number of distinct non-missing values.
	- ``mean``, ``std``, ``min``, ``max``: for numeric columns (``min`` and
	``max`` also for datetime columns).
	- ``top``, ``top_share``: the most common value and its share of the
	non-missing values, for categorical and id columns.
	"""
	require_dataframe(df, "df")
	columns = resolve_columns(df, columns)
	types = infer_column_types(df, columns=columns, column_types=column_types)

	rows = {}
	for column in columns:
		series = df[column]
		present = series.dropna()
		kind = types[column]
		row = dict.fromkeys(SUMMARY_COLUMNS)
		row.update(
			type=kind,
			dtype=str(series.dtype),
			missing=int(series.isna().sum()),
			missing_share=float(series.isna().mean()) if len(series) else 0.0,
			unique=int(present.nunique()),
		)
		if kind == NUMERIC and len(present):
			values = present.astype(float)
			row.update(
				mean=values.mean(),
				std=values.std(),
				min=values.min(),
				max=values.max(),
			)
		elif kind in (CATEGORICAL, ID) and len(present):
			counts = present.value_counts()
			row.update(
				top=counts.index[0], top_share=counts.iloc[0] / len(present)
			)
		elif kind == DATETIME and len(present):
			row.update(min=present.min(), max=present.max())
		rows[column] = row

	table = pd.DataFrame.from_dict(
		rows, orient="index", columns=SUMMARY_COLUMNS
	)
	table.index.name = "column"
	return table


def format_summary(table):
	"""Text version of a ``summary`` table, for printing."""
	return readable_summary(table).to_string()


def readable_summary(table):
	"""A ``summary`` table with its values formatted as short strings."""
	shown = table.copy()
	shown["missing_share"] = shown["missing_share"].map(_percent)
	shown["top_share"] = shown["top_share"].map(_percent)
	for name in ("mean", "std", "min", "max"):
		shown[name] = shown[name].map(_number)
	shown["top"] = shown["top"].map(_text)
	shown = shown.rename(
		columns={"missing_share": "missing %", "top_share": "top %"}
	)
	return shown.fillna("")


def _percent(value):
	return "" if pd.isna(value) else f"{value:.1%}"


def _number(value):
	if value is None or (not hasattr(value, "year") and pd.isna(value)):
		return ""
	if hasattr(value, "year"):
		return str(value)
	return f"{value:.4g}"


def _text(value, width=18):
	if value is None or (not hasattr(value, "year") and pd.isna(value)):
		return ""
	text = str(value)
	return text if len(text) <= width else text[: width - 1] + "…"
