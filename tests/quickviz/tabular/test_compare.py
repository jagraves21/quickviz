import numpy as np
import pandas as pd
import pytest

from quickviz.tabular.compare import compare, distance


@pytest.fixture
def datasets():
	rng = np.random.default_rng(0)

	def make(n, shift):
		return pd.DataFrame(
			{
				"x": rng.normal(shift, 1, n),
				"grade": rng.choice(["a", "b"], n),
				"w": np.ones(n),
			}
		)

	return {"train": make(300, 0.0), "test": make(100, 3.0)}


def draw(*args, **kwargs):
	result, fig, axes = compare(*args, show=False, return_fig=True, **kwargs)
	assert result is None
	return fig, axes


class TestCompare:
	def test_panel_per_shared_column_with_distance(self, datasets):
		_, axes = draw(datasets)
		titles = [ax.get_title() for ax in axes]
		assert titles[0].startswith("X  (d = 0.")
		assert titles[1].startswith("Grade  (d = ")
		assert titles[2].startswith("W  (d = 0.00)")

	def test_numeric_panel_overlays_and_categorical_groups(self, datasets):
		_, axes = draw(datasets, ["x", "grade"])
		assert len(axes[0].patches) == 4
		assert len(axes[1].patches) == 4

	def test_legend_only_on_first_panel(self, datasets):
		_, axes = draw(datasets, ["x", "grade"])
		assert axes[0].get_legend() is not None
		assert axes[1].get_legend() is None

	def test_hide_distance(self, datasets):
		_, axes = draw(datasets, ["x"], show_distance=False)
		assert axes[0].get_title() == "X"

	def test_weights_column(self, datasets):
		_, axes = draw(datasets, weights="w")
		assert [ax.get_title().split()[0] for ax in axes] == ["X", "Grade"]

	def test_only_shared_columns(self, datasets):
		datasets["test"] = datasets["test"].drop(columns="grade")
		_, axes = draw(datasets)
		assert [ax.get_title().split()[0] for ax in axes] == ["X", "W"]

	def test_explicit_column_missing_from_a_dataset(self, datasets):
		datasets["test"] = datasets["test"].drop(columns="grade")
		with pytest.raises(KeyError, match="grade"):
			compare(datasets, ["grade"], show=False)

	def test_weights_must_be_a_column_name(self, datasets):
		with pytest.raises(TypeError, match="name of a column"):
			compare(datasets, weights=np.ones(300), show=False)

	def test_needs_two_datasets(self, datasets):
		with pytest.raises(TypeError, match="at least two"):
			compare({"train": datasets["train"]}, show=False)

	def test_three_datasets_show_largest_distance(self, datasets):
		datasets["same"] = datasets["train"]
		_, axes = draw(datasets, ["x"])
		assert (
			axes[0].get_title()
			== draw(
				{"train": datasets["train"], "test": datasets["test"]}, ["x"]
			)[1][0].get_title()
		)


class TestDistance:
	def test_numeric(self):
		assert (
			distance(pd.Series([1.0, 2.0]), pd.Series([5.0, 6.0]), "numeric")
			== 1
		)

	def test_numeric_ignores_missing(self):
		first = pd.Series([1.0, np.nan])
		assert distance(first, pd.Series([1.0]), "numeric") == 0

	def test_categorical_counts_missing(self):
		first = pd.Series(["a", "a"])
		second = pd.Series(["a", None])
		assert distance(first, second, "categorical") == pytest.approx(0.5)
