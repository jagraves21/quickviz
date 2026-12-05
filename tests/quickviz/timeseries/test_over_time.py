import numpy as np
import pandas as pd
import pytest

from quickviz.timeseries.over_time import over_time


def draw(*args, **kwargs):
	result, fig, axes = over_time(*args, show=False, return_fig=True, **kwargs)
	assert result is None
	return fig, axes


class TestOverTime:
	def test_one_panel_per_numeric_column(self, hourly_df):
		_, axes = draw(hourly_df)
		assert [ax.get_title(loc="left") for ax in axes] == [
			"Temperature",
			"Load",
		]
		assert axes[-1].get_xlabel() == "Timestamp"

	def test_panels_share_time_axis(self, hourly_df):
		_, axes = draw(hourly_df)
		axes[0].set_xlim(19725, 19730)
		assert axes[1].get_xlim() == (19725, 19730)

	def test_outage_breaks_the_line(self, hourly_df):
		_, axes = draw(hourly_df, ["load"])
		assert np.isnan(axes[0].lines[0].get_ydata()).sum() == 1

	def test_resampled(self, hourly_df):
		_, axes = draw(hourly_df, ["load"], freq="D")
		assert len(axes[0].lines[0].get_ydata()) == 14
		assert axes[0].get_xlabel() == "Timestamp (day mean)"

	def test_auto_frequency(self, hourly_df):
		_, axes = draw(hourly_df, ["load"], freq="auto", how="max")
		assert axes[0].get_xlabel() == "Timestamp (day max)"

	def test_time_column(self, hourly_df):
		df = hourly_df.reset_index()
		_, axes = draw(df, time="timestamp")
		assert len(axes) == 2

	def test_weights_need_frequency(self, hourly_df):
		with pytest.raises(ValueError, match="weights need freq"):
			over_time(hourly_df, weights=np.ones(len(hourly_df)), show=False)

	def test_weights_column_is_not_plotted(self, hourly_df):
		df = hourly_df.assign(w=1.0)
		_, axes = draw(df, freq="D", weights="w")
		assert len(axes) == 2

	def test_rolling(self, hourly_df):
		_, axes = draw(hourly_df, ["load"], rolling=24)
		assert len(axes[0].lines) == 2

	def test_color_per_column(self, hourly_df):
		from matplotlib.colors import to_rgba

		_, axes = draw(hourly_df, color={"load": "red"})
		assert axes[1].lines[0].get_color() == to_rgba("red")

	def test_needs_time(self):
		with pytest.raises(TypeError, match="DatetimeIndex"):
			over_time(pd.DataFrame({"a": [1.0, 2.0]}), show=False)

	def test_categorical_column_by_name(self, hourly_df):
		with pytest.raises(ValueError, match="'status': 'categorical'"):
			over_time(hourly_df, ["status"], show=False)
