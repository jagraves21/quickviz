import numpy as np
import pandas as pd
import pytest

from quickviz.core.type_checks import is_list
from quickviz.tabular.target import target


def draw(*args, **kwargs):
	result, fig, axes = target(*args, show=False, return_fig=True, **kwargs)
	assert result is None
	return fig, axes


def titles(axes):
	return [ax.get_title() for ax in axes]


def is_scatter(ax):
	return (
		bool(ax.collections)
		and len(ax.collections[0].get_offsets()) > 0
		and not ax.patches
	)


def is_box(ax):
	return len(ax.patches) > 0 and not ax.images


def is_heatmap(ax):
	return len(ax.images) == 1


class TestNumericTarget:
	def test_target_panel_then_features(self, mixed_df):
		_, axes = draw(mixed_df, "num")
		assert titles(axes) == [
			"Num (target)",
			"Small int",
			"Big int",
			"Cat",
			"Flag",
		]
		assert len(axes[0].patches) > 0

	def test_panel_type_follows_feature_type(self, mixed_df):
		_, axes = draw(mixed_df, "num", ["big_int", "cat"], ncols=1)
		assert is_scatter(axes[1])
		assert is_box(axes[2])
		assert axes[1].get_ylabel() == axes[2].get_ylabel() == "Num"

	def test_scatter_uses_sample_and_notes_it(self, mixed_df):
		fig, axes = draw(mixed_df, "big_int", ["num"], max_points=40)
		assert len(axes[1].collections[0].get_offsets()) <= 40
		assert "40 of 200 rows" in fig.get_supxlabel()

	def test_no_note_without_scatter(self, mixed_df):
		fig, _ = draw(mixed_df, "num", ["cat"], max_points=40)
		assert fig.get_supxlabel() == ""


class TestCategoricalTarget:
	def test_panel_types(self, mixed_df):
		_, axes = draw(mixed_df, "cat", ["num", "flag"])
		assert titles(axes) == ["Cat (target)", "Num", "Flag"]
		assert is_box(axes[1])
		assert is_heatmap(axes[2])

	def test_heatmap_rows_are_shares(self, mixed_df):
		_, axes = draw(mixed_df, "cat", ["flag"])
		shares = axes[1].images[0].get_array()
		np.testing.assert_allclose(shares.sum(axis=1), 1.0)

	def test_weighted_shares(self):
		df = pd.DataFrame({"f": ["a", "a"], "t": ["x", "y"], "w": [3.0, 1.0]})
		_, axes = draw(df, "t", ["f"], weights="w")
		np.testing.assert_allclose(
			axes[1].images[0].get_array(), [[0.75, 0.25]]
		)

	def test_box_classes_on_x(self, mixed_df):
		_, axes = draw(mixed_df, "cat", ["num"])
		assert [t.get_text() for t in axes[1].get_xticklabels()] == [
			"a",
			"b",
			"c",
		]


class TestTopCategories:
	@pytest.fixture
	def many_categories(self):
		rng = np.random.default_rng(0)
		return pd.DataFrame(
			{
				"feature": rng.choice([f"c{i}" for i in range(30)], size=500),
				"y": rng.normal(size=500),
				"label": rng.choice([f"k{i}" for i in range(10)], size=500),
			}
		)

	def test_feature_is_cut_and_titled(self, many_categories):
		_, axes = draw(many_categories, "y", ["feature"], top_n=5)
		assert axes[1].get_title() == "Feature (top 5)"
		assert len(axes[1].get_xticklabels()) == 5

	def test_target_classes_are_cut_and_noted(self, many_categories):
		fig, axes = draw(many_categories, "label", ["y"], top_n=3)
		assert len(axes[0].patches) == 3
		assert len(axes[1].get_xticklabels()) == 3
		assert "top 3 classes" in fig.get_supxlabel()


class TestTargetArguments:
	def test_weights_and_target_are_not_features(self, mixed_df):
		_, axes = draw(mixed_df.assign(w=1.0), "num", weights="w")
		assert "W" not in titles(axes)
		assert titles(axes).count("Num (target)") == 1

	def test_columns_must_not_include_target(self, mixed_df):
		with pytest.raises(ValueError, match="must not include the target"):
			target(mixed_df, "num", ["num", "cat"], show=False)

	def test_unknown_target(self, mixed_df):
		with pytest.raises(KeyError, match="nope"):
			target(mixed_df, "nope", show=False)

	def test_unsupported_target(self, mixed_df):
		with pytest.raises(ValueError, match="looks datetime"):
			target(mixed_df, "when", show=False)

	def test_target_type_override(self, mixed_df):
		_, axes = draw(
			mixed_df,
			"small_int",
			["num"],
			column_types={"small_int": "numeric"},
		)
		assert is_scatter(axes[1])

	def test_separate_figures(self, mixed_df):
		figs, axes = draw(mixed_df, "num", ["cat"], grid=False)
		assert is_list(figs) and len(figs) == 2

	def test_color_per_column(self, mixed_df):
		from matplotlib.colors import to_rgba

		_, axes = draw(mixed_df, "num", ["cat"], color={"num": "red"})
		assert axes[0].patches[0].get_facecolor() == to_rgba("red")


class TestTargetColorAndSize:
	def test_scatter_panels_share_one_colorbar(self, mixed_df):
		df = mixed_df.assign(score=np.arange(len(mixed_df), dtype=float))
		fig, axes = draw(df, "num", ["big_int", "cat"], color_values="score")
		assert fig.axes[-1].get_ylabel() == "Score"
		assert axes[1].collections[0].get_clim() == (0.0, 199.0)

	def test_weights_size_the_points(self, mixed_df):
		df = mixed_df.assign(w=np.linspace(1, 2, len(mixed_df)))
		fig, axes = draw(df, "num", ["big_int"], weights="w")
		assert len(set(axes[1].collections[0].get_sizes())) > 1
		assert [legend.get_title().get_text() for legend in fig.legends] == [
			"W"
		]

	def test_color_column_is_not_a_feature(self, mixed_df):
		df = mixed_df.assign(score=1.0)
		_, axes = draw(df, "num", color_values="score")
		assert "Score" not in [ax.get_title() for ax in axes]

	def test_needs_a_numeric_target(self, mixed_df):
		with pytest.raises(ValueError, match="need a numeric target"):
			target(mixed_df, "cat", color_values="num", show=False)

	def test_separate_figures_get_their_own_colorbar(self, mixed_df):
		df = mixed_df.assign(score=np.arange(len(mixed_df), dtype=float))
		figs, _ = draw(df, "num", ["big_int"], color_values="score", grid=False)
		assert len(figs[1].axes) == 2

	def test_color_by_for_target_bars(self, mixed_df):
		_, axes = draw(mixed_df, "cat", ["num"], color="viridis")
		colors = [p.get_facecolor() for p in axes[0].patches]
		assert len(set(colors)) > 1
