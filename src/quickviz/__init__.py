"""QuickViz: quick, matplotlib-only plots for exploring tabular ML data."""

from importlib.metadata import PackageNotFoundError, version

from . import plots
from .core.layout import grid
from .overview import overview
from .style import get_style, list_styles, reset_style, set_style, style
from .tabular import (
	associations,
	bar,
	box,
	clusters,
	compare,
	correlations,
	distribution,
	distributions,
	hist,
	missing,
	missing_matrix,
	pairs,
	pareto,
	summary,
	target,
	violin,
)
from .timeseries import (
	autocorrelation,
	categories_over_time,
	coverage,
	over_time,
	seasonality,
)

try:
	__version__ = version("quickviz")
except (
	PackageNotFoundError
):  # running from a source checkout without installing
	__version__ = "0.0.0"

__all__ = [
	"__version__",
	"associations",
	"autocorrelation",
	"bar",
	"box",
	"categories_over_time",
	"clusters",
	"compare",
	"correlations",
	"coverage",
	"distribution",
	"distributions",
	"get_style",
	"grid",
	"hist",
	"list_styles",
	"missing",
	"missing_matrix",
	"over_time",
	"overview",
	"pairs",
	"pareto",
	"plots",
	"reset_style",
	"seasonality",
	"set_style",
	"style",
	"summary",
	"target",
	"violin",
]
