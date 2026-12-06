import pytest

from quickviz.timeseries.categories_over_time import categories_over_time


def draw(*args, **kwargs):
	result, fig, axes = categories_over_time(
		*args, show=False, return_fig=True, **kwargs
	)
	assert result is None
	return fig, axes


class TestCategoriesOverTime:
	def test_one_panel_per_categorical_column(self, hourly_df):
		_, axes = draw(hourly_df, freq="D")
		assert [ax.get_title(loc="left") for ax in axes] == ["Status"]
		assert axes[-1].get_xlabel() == "Timestamp (per Day)"

	def test_empty_period_left_blank(self, hourly_df):
		_, axes = draw(hourly_df, freq="D")
		top_band = axes[0].patches[-1].get_data().values
		assert top_band[5] == 0
		assert top_band[0] == pytest.approx(1.0)

	def test_time_column_and_weights(self, hourly_df):
		df = hourly_df.reset_index().assign(w=1.0)
		_, axes = draw(df, time="timestamp", weights="w", freq="D")
		assert len(axes) == 1

	def test_numeric_column_by_name(self, hourly_df):
		with pytest.raises(ValueError, match="'load': 'numeric'"):
			categories_over_time(hourly_df, ["load"], show=False)
