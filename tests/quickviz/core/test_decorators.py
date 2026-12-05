import inspect

from matplotlib import pyplot as plt
import pytest

from quickviz.core.decorators import GridOutput, with_ax, with_grid
from quickviz.core.layout import grid


@with_ax(figsize=(3.0, 2.0))
def draw_line(values, *, ax, color="C0"):
	"""Plot values."""
	ax.plot(values, color=color)
	return len(values)


@with_grid
def draw_panels(n, *, figsize=None):
	fig, axes = grid(n, figsize=figsize)
	for ax in axes:
		ax.plot([0, 1])
	return GridOutput(result=n, fig=fig, axes=axes)


@pytest.fixture
def show_calls(monkeypatch):
	calls = []
	monkeypatch.setattr(plt, "show", lambda: calls.append(True))
	return calls


class TestWithAxSignature:
	def test_signature_lists_added_arguments(self):
		parameters = inspect.signature(draw_line).parameters
		assert list(parameters) == [
			"values",
			"color",
			"ax",
			"figsize",
			"style",
			"show",
			"close",
			"return_fig",
		]
		assert parameters["ax"].default is None
		assert parameters["show"].default is True

	def test_keeps_name_and_docstring(self):
		assert draw_line.__name__ == "draw_line"
		assert draw_line.__doc__ == "Plot values."

	def test_function_without_ax_is_rejected(self):
		with pytest.raises(TypeError, match="must accept an 'ax'"):

			@with_ax()
			def no_ax(values):
				pass

	def test_function_defining_added_argument_is_rejected(self):
		with pytest.raises(TypeError, match=r"must not define \['show'\]"):

			@with_ax()
			def clash(values, *, ax, show=True):
				pass

	def test_bad_default_figsize(self):
		with pytest.raises(TypeError, match="figsize"):
			with_ax(figsize=3)

	def test_unknown_keyword_raises(self):
		with pytest.raises(TypeError, match="colr"):
			draw_line([1, 2], colr="red", show=False)


class TestWithAxFigureHandling:
	def test_creates_figure_with_default_size(self, show_calls):
		result, fig, ax = draw_line([1, 2, 3], return_fig=True)
		assert result == 3
		assert tuple(fig.get_size_inches()) == (3.0, 2.0)
		assert ax.figure is fig
		assert show_calls == [True]

	def test_figsize_override(self, show_calls):
		_, fig, _ = draw_line([1], figsize=(5.0, 4.0), return_fig=True)
		assert tuple(fig.get_size_inches()) == (5.0, 4.0)

	def test_returns_only_result_by_default(self, show_calls):
		assert draw_line([1, 2]) == 2

	def test_show_false(self, show_calls):
		draw_line([1], show=False)
		assert show_calls == []

	def test_close(self, show_calls):
		_, fig, _ = draw_line([1], close=True, return_fig=True)
		assert not plt.fignum_exists(fig.number)

	def test_figure_stays_open_without_close(self, show_calls):
		_, fig, _ = draw_line([1], return_fig=True)
		assert plt.fignum_exists(fig.number)

	def test_existing_ax_is_used_and_not_shown_or_closed(self, show_calls):
		fig, ax = plt.subplots()
		result, returned_fig, returned_ax = draw_line(
			[1, 2], ax=ax, close=True, return_fig=True
		)
		assert returned_ax is ax and returned_fig is fig
		assert len(ax.lines) == 1
		assert show_calls == []
		assert plt.fignum_exists(fig.number)

	def test_figsize_with_ax_is_rejected(self):
		_, ax = plt.subplots()
		with pytest.raises(
			ValueError, match="figsize cannot be used together with ax"
		):
			draw_line([1], ax=ax, figsize=(2.0, 2.0))


class TestWithAxStyle:
	def test_default_style_is_applied(self, show_calls):
		_, _, ax = draw_line([1], return_fig=True)
		assert not ax.spines["top"].get_visible()

	def test_per_call_style(self, show_calls):
		_, _, ax = draw_line(
			[1], style={"lines.linewidth": 7.0}, return_fig=True
		)
		assert ax.lines[0].get_linewidth() == 7.0

	def test_style_does_not_leak(self, show_calls):
		before = plt.rcParams["lines.linewidth"]
		draw_line([1], style={"lines.linewidth": 7.0})
		assert plt.rcParams["lines.linewidth"] == before


class TestWithGrid:
	def test_signature(self):
		parameters = list(inspect.signature(draw_panels).parameters)
		assert parameters == [
			"n",
			"figsize",
			"style",
			"show",
			"close",
			"return_fig",
		]

	def test_returns_result_and_shows(self, show_calls):
		assert draw_panels(3) == 3
		assert show_calls == [True]

	def test_return_fig(self, show_calls):
		result, fig, axes = draw_panels(2, show=False, return_fig=True)
		assert result == 2
		assert len(axes) == 2 and axes[0].figure is fig
		assert show_calls == []

	def test_function_arguments_pass_through(self, show_calls):
		_, fig, _ = draw_panels(1, figsize=(2.0, 2.0), return_fig=True)
		assert tuple(fig.get_size_inches()) == (2.0, 2.0)

	def test_close(self, show_calls):
		_, fig, _ = draw_panels(1, close=True, return_fig=True)
		assert not plt.fignum_exists(fig.number)

	def test_style_reaches_figure(self, show_calls):
		_, _, axes = draw_panels(
			1, style={"lines.linewidth": 6.0}, return_fig=True
		)
		assert axes[0].lines[0].get_linewidth() == 6.0

	def test_wrong_return_type(self):
		@with_grid
		def bad():
			fig, ax = plt.subplots()
			return None, fig, ax

		with pytest.raises(TypeError, match="must return GridOutput"):
			bad()


@with_grid
def draw_separate(n):
	figs = [plt.figure() for _ in range(n)]
	return GridOutput(
		result=None, fig=figs, axes=[fig.add_subplot() for fig in figs]
	)


class TestWithGridSeveralFigures:
	def test_close_closes_every_figure(self, show_calls):
		_, figs, _ = draw_separate(3, close=True, return_fig=True)
		assert not any(plt.fignum_exists(fig.number) for fig in figs)

	def test_show_called_once(self, show_calls):
		draw_separate(2)
		assert show_calls == [True]
