"""Decorators that give every plot the same figure handling.

``@with_ax(figsize=...)`` is for plots drawn on one axes. ``@with_grid`` is for
plots that build their own multi-panel figure. Both add these keyword
arguments, which show up in ``help()`` and IDE signatures:

- ``style``: preset name, ``.mplstyle`` path or rcParams dict for this call.
- ``show``: call ``plt.show()`` when done (default True). Ignored when an
  ``ax`` is passed in, since the caller owns that figure.
- ``close``: close the figure after showing (frees memory in loops).
- ``return_fig``: return ``(result, fig, ax_or_axes)`` instead of ``result``.

``@with_ax`` also adds ``ax`` (draw on an existing axes) and ``figsize``.

A ``@with_grid`` function may put several figures in ``GridOutput.fig`` (a
list), for example one figure per column; ``show``/``close`` then apply to each.

Note: in Jupyter, a figure that has been shown cannot be shown again after
editing. To edit or save a figure, use ``show=False, return_fig=True``.
"""

from functools import wraps
import inspect

from matplotlib import pyplot as plt

from ..style import use_style
from .outputs import GridOutput
from .type_checks import is_grid_output, is_list, is_tuple

__all__ = ["GridOutput", "with_ax", "with_grid"]

_SHARED_PARAMETERS = (
	("style", None),
	("show", True),
	("close", False),
	("return_fig", False),
)


def _keyword(name, default):
	return inspect.Parameter(
		name, inspect.Parameter.KEYWORD_ONLY, default=default
	)


def _extend_signature(func, added, removed=()):
	"""``func``'s signature minus ``removed``, plus keyword-only ``added``."""
	signature = inspect.signature(func)
	parameters = [
		p for p in signature.parameters.values() if p.name not in removed
	]
	clashes = [
		name
		for name, _ in added
		if name in signature.parameters and name not in removed
	]
	if clashes:
		raise TypeError(
			f"{func.__qualname__} must not define {clashes}; "
			"the decorator adds them"
		)

	new = [_keyword(name, default) for name, default in added]
	if parameters and parameters[-1].kind == inspect.Parameter.VAR_KEYWORD:
		parameters = parameters[:-1] + new + parameters[-1:]
	else:
		parameters = parameters + new
	return signature.replace(parameters=parameters)


def _finish(fig, created, show, close):
	if created and show:
		plt.show()
	if created and close:
		for figure in fig if is_list(fig) else [fig]:
			plt.close(figure)


def with_ax(figsize=(4.0, 3.0)):
	"""Decorate a function that draws on a keyword argument ``ax``.

	``figsize`` is this plot's default size when QuickViz creates the figure.
	"""
	if not is_tuple(figsize) or len(figsize) != 2:
		raise TypeError(
			f"figsize must be a (width, height) tuple, got {figsize!r}"
		)
	default_figsize = figsize

	def decorator(func):
		if "ax" not in inspect.signature(func).parameters:
			raise TypeError(f"{func.__qualname__} must accept an 'ax' argument")

		@wraps(func)
		def wrapper(
			*args,
			ax=None,
			figsize=None,
			style=None,
			show=True,
			close=False,
			return_fig=False,
			**kwargs,
		):
			created = ax is None
			if not created and figsize is not None:
				raise ValueError("figsize cannot be used together with ax")

			with use_style(style):
				if created:
					fig, ax = plt.subplots(
						figsize=figsize or default_figsize, layout="constrained"
					)
				else:
					fig = ax.figure
				result = func(*args, ax=ax, **kwargs)
				_finish(fig, created, show, close=False)

			_finish(fig, created, show=False, close=close)
			if return_fig:
				return result, fig, ax
			return result

		wrapper.__signature__ = _extend_signature(
			func,
			added=(("ax", None), ("figsize", None), *_SHARED_PARAMETERS),
			removed=("ax",),
		)
		return wrapper

	return decorator


def with_grid(func):
	"""Decorate a function that builds its own figure; it returns GridOutput."""

	@wraps(func)
	def wrapper(
		*args, style=None, show=True, close=False, return_fig=False, **kwargs
	):
		with use_style(style):
			output = func(*args, **kwargs)
			if not is_grid_output(output):
				raise TypeError(
					f"{func.__qualname__} must return "
					"GridOutput(result, fig, axes)"
				)
			_finish(output.fig, created=True, show=show, close=False)

		_finish(output.fig, created=True, show=False, close=close)
		if return_fig:
			return tuple(output)
		return output.result

	wrapper.__signature__ = _extend_signature(func, added=_SHARED_PARAMETERS)
	return wrapper
