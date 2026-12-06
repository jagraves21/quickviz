import pytest

from quickviz.core.layout import (
	add_figure_note,
	blank_inner_ylabels,
	grid,
	grid_shape,
	label_pair_grid,
	link_axis_limits,
	pair_grid,
	panels,
)
from quickviz.core.type_checks import is_list


class TestGridShape:
	@pytest.mark.parametrize(
		("n", "ncols", "expected"),
		[
			(1, None, (1, 1)),
			(4, None, (1, 4)),
			(5, None, (2, 4)),
			(5, 2, (3, 2)),
			(2, 6, (1, 2)),
		],
	)
	def test_shapes(self, n, ncols, expected):
		assert grid_shape(n, ncols) == expected

	def test_rejects_zero(self):
		with pytest.raises(ValueError, match="n must be positive"):
			grid_shape(0)


class TestGrid:
	def test_returns_exactly_n_axes(self):
		fig, axes = grid(5)
		assert axes.shape == (5,)
		assert len(fig.axes) == 5

	def test_default_figsize_from_panels(self):
		fig, _ = grid(6, ncols=3, panel_size=(2.0, 1.0))
		assert tuple(fig.get_size_inches()) == (6.0, 2.0)

	def test_explicit_figsize(self):
		fig, _ = grid(2, figsize=(5.0, 3.0))
		assert tuple(fig.get_size_inches()) == (5.0, 3.0)

	def test_bad_figsize(self):
		with pytest.raises(TypeError, match="figsize"):
			grid(2, figsize=5)

	def test_style_applies_to_figure(self):
		fig, _ = grid(1, style={"figure.facecolor": "red"})
		assert fig.get_facecolor() == (1.0, 0.0, 0.0, 1.0)


class TestPairGrid:
	def test_shape(self):
		fig, axes, diagonal = pair_grid(3)
		assert axes.shape == (3, 3)
		assert len(diagonal) == 3
		assert len(fig.axes) == 12

	def test_columns_share_x(self):
		_, axes, _ = pair_grid(3)
		axes[0, 1].set_xlim(10, 20)
		assert axes[2, 1].get_xlim() == (10, 20)

	def test_rows_share_y_including_diagonal(self):
		_, axes, _ = pair_grid(3)
		axes[1, 0].set_ylim(5, 6)
		assert axes[1, 1].get_ylim() == (5, 6)
		assert axes[1, 2].get_ylim() == (5, 6)

	def test_diagonal_twins_have_own_hidden_y(self):
		_, axes, diagonal = pair_grid(3)
		axes[1, 0].set_ylim(5, 6)
		diagonal[1].set_ylim(0, 100)
		assert axes[1, 1].get_ylim() == (5, 6)
		assert diagonal[1].get_ylim() == (0, 100)
		tick = diagonal[1].yaxis.get_major_ticks()[0]
		assert not tick.label2.get_visible()
		assert not tick.tick2line.get_visible()

	def test_diagonal_twins_share_x_with_column(self):
		_, axes, diagonal = pair_grid(3)
		axes[2, 1].set_xlim(10, 20)
		assert diagonal[1].get_xlim() == (10, 20)


class TestLabelPairGrid:
	def test_outer_labels(self):
		_, axes, _ = pair_grid(3)
		label_pair_grid(axes, ["a", "b", "c"])
		assert [ax.get_xlabel() for ax in axes[-1]] == ["a", "b", "c"]
		assert [ax.get_xlabel() for ax in axes[0]] == ["", "", ""]
		assert axes[1, 0].get_ylabel() == "b"
		assert axes[2, 0].get_ylabel() == "c"
		assert axes[1, 1].get_ylabel() == ""

	def test_first_row_labeled_on_left(self):
		_, axes, _ = pair_grid(3)
		label_pair_grid(axes, ["a", "b", "c"])
		assert axes[0, 0].get_ylabel() == "a"
		assert axes[0, 0].yaxis.get_label_position() == "left"
		assert axes[0, 2].get_ylabel() == ""

	def test_single_variable(self):
		_, axes, _ = pair_grid(1)
		label_pair_grid(axes, ["a"])
		assert axes[0, 0].get_xlabel() == "a"

	def test_label_count_must_match(self):
		_, axes, _ = pair_grid(2)
		with pytest.raises(ValueError, match="n labels"):
			label_pair_grid(axes, ["a"])


class TestPanels:
	def test_grid_figure(self):
		fig, axes = panels(5, ncols=2)
		assert not is_list(fig)
		assert len(axes) == 5
		assert all(ax.figure is fig for ax in axes)

	def test_separate_figures(self):
		figs, axes = panels(3, separate=True)
		assert len(figs) == 3 and len(axes) == 3
		assert len({id(fig) for fig in figs}) == 3
		assert all(ax.figure is fig for ax, fig in zip(axes, figs, strict=True))

	def test_separate_figsize(self):
		figs, _ = panels(2, separate=True, figsize=(2.0, 1.5))
		assert tuple(figs[1].get_size_inches()) == (2.0, 1.5)


class TestBlankInnerYlabels:
	def test_only_first_column_keeps_label(self):
		_, axes = grid(5, ncols=2)
		for ax in axes:
			ax.set_ylabel("Count")
		blank_inner_ylabels(axes, 2)
		assert [ax.get_ylabel() for ax in axes] == [
			"Count",
			"",
			"Count",
			"",
			"Count",
		]


class TestAddFigureNote:
	def test_note_is_written(self):
		fig, _ = grid(1)
		add_figure_note(fig, "sampled")
		assert fig.get_supxlabel() == "sampled"


class TestLinkAxisLimits:
	def test_copies_now_and_on_change_both_ways(self):
		_, axes = grid(2)
		first, second = axes
		first.set_xlim(0, 5)
		link_axis_limits(first, "x", second, "y")
		assert second.get_ylim() == (0, 5)
		first.set_xlim(1, 2)
		assert second.get_ylim() == (1, 2)
		second.set_ylim(3, 4)
		assert first.get_xlim() == (3, 4)

	def test_same_axis_name(self):
		_, axes = grid(2)
		link_axis_limits(axes[0], "y", axes[1], "y")
		axes[1].set_ylim(7, 8)
		assert axes[0].get_ylim() == (7, 8)

	def test_bad_axis_name(self):
		_, axes = grid(2)
		with pytest.raises(ValueError, match="second_axis"):
			link_axis_limits(axes[0], "x", axes[1], "z")
