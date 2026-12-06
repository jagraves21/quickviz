import numpy as np
import pandas as pd
import pytest

from quickviz.overview import overview


def draw(*args, **kwargs):
	result, figs, axes = overview(*args, show=False, return_fig=True, **kwargs)
	assert result is None
	assert len(figs) == len(axes)
	return figs, axes


class TestOverviewFigures:
	def test_all_figures_when_everything_applies(self, mixed_df):
		figs, axes = draw(mixed_df, target="big_int", print_summary=False)
		assert len(figs) == 4
		assert axes[0][0].get_title() == "Num"
		assert axes[1].get_xlabel() == "Missing"
		assert len(axes[2].images) == 1
		assert axes[3][0].get_title() == "Big int (Target)"

	def test_missing_figure_only_when_something_is_missing(self, mixed_df):
		figs, axes = draw(mixed_df.dropna(), print_summary=False)
		assert len(figs) == 2
		assert len(axes[1].images) == 1

	def test_correlations_need_two_numeric_columns(self):
		df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": ["x", "y", "x"]})
		figs, _ = draw(df, print_summary=False)
		assert len(figs) == 1

	def test_weights_column_is_not_counted_for_correlations(self):
		df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "w": [1.0, 1.0, 2.0]})
		figs, _ = draw(df, weights="w", print_summary=False)
		assert len(figs) == 1

	def test_weights_as_array(self, mixed_df):
		_, axes = draw(
			mixed_df, weights=np.ones(len(mixed_df)), print_summary=False
		)
		assert axes[0][0].get_ylabel() == "Weighted Count"

	def test_style_reaches_every_figure(self, mixed_df):
		_, axes = draw(
			mixed_df,
			target="num",
			print_summary=False,
			style={"axes.titlesize": 19},
		)
		assert axes[0][0].title.get_fontsize() == 19
		assert axes[3][1].title.get_fontsize() == 19


class TestOverviewSummary:
	def test_prints_summary(self, mixed_df, no_ipython, capsys):
		draw(mixed_df)
		printed = capsys.readouterr().out
		assert "missing %" in printed
		assert "user_id" in printed

	def test_can_skip_summary(self, mixed_df, capsys):
		draw(mixed_df, print_summary=False)
		assert capsys.readouterr().out == ""

	def test_displays_summary_table_in_jupyter(self, mixed_df, jupyter, capsys):
		draw(mixed_df)
		assert capsys.readouterr().out == ""
		[(table, max_rows, max_columns)] = jupyter
		assert "user_id" in table.index
		assert "missing %" in table.columns
		assert (max_rows, max_columns) == (None, None)

	def test_skipped_summary_is_not_displayed(self, mixed_df, jupyter):
		draw(mixed_df, print_summary=False)
		assert jupyter == []


class TestOverviewArguments:
	def test_column_types_are_used(self, mixed_df):
		_, axes = draw(
			mixed_df,
			column_types={"user_id": "categorical"},
			print_summary=False,
		)
		assert "User id" in [ax.get_title() for ax in axes[0]]

	def test_needs_a_dataframe(self):
		with pytest.raises(TypeError, match="df must be a pandas DataFrame"):
			overview([1, 2], show=False)

	def test_close(self, mixed_df):
		from matplotlib import pyplot as plt

		_, figs, _ = overview(
			mixed_df,
			print_summary=False,
			show=False,
			close=True,
			return_fig=True,
		)
		assert not any(plt.fignum_exists(fig.number) for fig in figs)


class TestOverviewTime:
	def test_datetime_index_adds_time_figures(self, hourly_df):
		figs, axes = draw(hourly_df, print_summary=False)
		assert len(figs) == 6
		assert axes[3].get_ylabel().startswith("Rows per")
		assert [ax.get_title(loc="left") for ax in axes[4]] == [
			"Temperature",
			"Load",
		]
		assert [ax.get_title(loc="left") for ax in axes[5]] == ["Status"]

	def test_no_categories_figure_without_categorical_columns(self, hourly_df):
		figs, _ = draw(hourly_df.drop(columns="status"), print_summary=False)
		assert len(figs) == 5

	def test_time_column(self, hourly_df):
		figs, _ = draw(
			hourly_df.reset_index(), time="timestamp", print_summary=False
		)
		assert len(figs) == 6

	def test_no_time_figures_without_time(self, hourly_df):
		figs, _ = draw(hourly_df.reset_index(), print_summary=False)
		assert len(figs) == 3
