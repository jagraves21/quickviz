"""Style presets and how they are applied.

A style is a set of matplotlib rcParams. It can be given as:

- a preset name: ``"quick"`` (the default), ``"publication"`` or
  ``"presentation"``;
- a path to a ``.mplstyle`` file;
- a dict of rcParams.

Precedence, highest first: a plot's own ``style=`` argument, then an enclosing
``with qv.style(...)`` block, then ``qv.set_style(...)``, then ``"quick"``.

QuickViz never changes matplotlib's global rcParams: every style is applied
with ``matplotlib.rc_context`` for the duration of a plot call or ``with``
block only.
"""

from contextlib import contextmanager
from pathlib import Path

from cycler import cycler
import matplotlib as mpl

from .core.type_checks import is_dict, is_path, is_string

# Okabe & Ito (2008) color-blind safe palette.
OKABE_ITO = (
	"#0072B2",
	"#E69F00",
	"#009E73",
	"#D55E00",
	"#CC79A7",
	"#56B4E9",
	"#F0E442",
	"#000000",
)

_TIDY_AXES = {
	"axes.spines.top": False,
	"axes.spines.right": False,
	"axes.titleweight": "regular",
	"legend.frameon": False,
}

PRESETS = {
	"quick": {
		**_TIDY_AXES,
		"figure.dpi": 100,
		"font.size": 9,
		"axes.titlesize": 10,
		"axes.labelsize": 9,
		"xtick.labelsize": 8,
		"ytick.labelsize": 8,
		"legend.fontsize": 8,
		"axes.grid": True,
		"grid.alpha": 0.3,
		"grid.linewidth": 0.6,
		"axes.axisbelow": True,
	},
	"publication": {
		**_TIDY_AXES,
		"figure.dpi": 150,
		"savefig.dpi": 300,
		"savefig.bbox": "tight",
		"font.family": "serif",
		"font.size": 10,
		"axes.titlesize": 11,
		"axes.labelsize": 10,
		"xtick.labelsize": 9,
		"ytick.labelsize": 9,
		"legend.fontsize": 9,
		"axes.grid": False,
		"axes.linewidth": 0.8,
		"lines.linewidth": 1.2,
		"xtick.direction": "out",
		"ytick.direction": "out",
		"axes.prop_cycle": cycler(color=list(OKABE_ITO)),
		"pdf.fonttype": 42,
		"ps.fonttype": 42,
	},
	"presentation": {
		**_TIDY_AXES,
		"figure.dpi": 100,
		"font.size": 14,
		"axes.titlesize": 16,
		"axes.labelsize": 14,
		"xtick.labelsize": 12,
		"ytick.labelsize": 12,
		"legend.fontsize": 12,
		"axes.grid": True,
		"grid.alpha": 0.3,
		"axes.linewidth": 1.2,
		"lines.linewidth": 2.0,
		"axes.prop_cycle": cycler(color=list(OKABE_ITO)),
	},
}

DEFAULT_STYLE = "quick"

_default = {"style": DEFAULT_STYLE, "overrides": None}
_active_blocks = []


def list_styles():
	"""Names of the built-in presets."""
	return tuple(PRESETS)


def resolve_style(style, overrides=None):
	"""The rcParams dict for a preset name, ``.mplstyle`` path or dict."""
	if style is None:
		params = {}
	elif is_dict(style):
		params = dict(style)
	elif is_string(style) and style in PRESETS:
		params = dict(PRESETS[style])
	elif is_string(style) or is_path(style):
		path = Path(style)
		if not path.is_file():
			presets = ", ".join(repr(name) for name in PRESETS)
			raise ValueError(
				f"Unknown style {str(style)!r}: not a preset ({presets}) "
				"or an existing .mplstyle file"
			)
		params = dict(mpl.rc_params_from_file(path, use_default_template=False))
	else:
		raise TypeError(
			"style must be a preset name, a .mplstyle path or a dict of "
			"rcParams, "
			f"got {type(style).__name__}"
		)

	if overrides is not None:
		if not is_dict(overrides):
			raise TypeError(
				"overrides must be a dict of rcParams, "
				f"got {type(overrides).__name__}"
			)
		params.update(overrides)

	# Validate now so a typo fails here, not halfway through drawing.
	invalid = [key for key in params if key not in mpl.rcParams]
	if invalid:
		raise KeyError(f"Not matplotlib rcParams: {invalid}")
	return params


def set_style(style=DEFAULT_STYLE, overrides=None):
	"""Set the style QuickViz uses when no other style is given."""
	resolve_style(style, overrides)
	_default["style"] = style
	_default["overrides"] = None if overrides is None else dict(overrides)


def get_style():
	"""The rcParams QuickViz applies by default (as set by ``set_style``)."""
	return resolve_style(_default["style"], _default["overrides"])


def reset_style():
	"""Go back to the built-in ``"quick"`` default."""
	set_style(DEFAULT_STYLE)


@contextmanager
def style(style=DEFAULT_STYLE, overrides=None):
	"""Use a style for every QuickViz (and matplotlib) plot in a ``with`` block.

	Example::

		with qv.style("publication", {"font.size": 9}):
			fig = qv.correlations(df, show=False, return_fig=True)[1]
			fig.savefig("corr.pdf")
	"""
	params = resolve_style(style, overrides)
	_active_blocks.append(params)
	try:
		with mpl.rc_context(params):
			yield
	finally:
		_active_blocks.pop()


@contextmanager
def use_style(style=None):
	"""Apply the style for one plot call, following the precedence rules.

	``style=None`` means: inherit the style of whatever encloses this call (a
	``with qv.style(...)`` block, or a QuickViz function that is drawing its
	panels), otherwise use the ``set_style`` default. The applied style is
	recorded so that plots drawn inside this call inherit it too.
	"""
	if style is not None:
		params = resolve_style(style)
		if not _active_blocks:
			params = {**get_style(), **params}
	elif _active_blocks:
		params = {}
	else:
		params = get_style()
	_active_blocks.append(params)
	try:
		with mpl.rc_context(params):
			yield
	finally:
		_active_blocks.pop()
