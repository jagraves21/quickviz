import numpy as np
import pytest

from quickviz.timeseries.coverage import coverage


def draw(*args, **kwargs):
	_, _, ax = coverage(*args, show=False, return_fig=True, **kwargs)
	return ax


class TestCoverage:
	def test_rows_per_day_with_empty_day_noted(self, hourly_df):
		ax = draw(hourly_df, freq="D")
		heights = [p.get_height() for p in ax.patches]
		assert len(heights) == 14
		assert heights[5] == 0
		assert sum(heights) == len(hourly_df)
		assert ax.get_ylabel() == "Rows per day"
		assert ax.get_title(loc="right") == "1 empty day"

	def test_no_note_without_gaps(self, hourly_df):
		ax = draw(hourly_df.loc[:"2024-01-05"], freq="D")
		assert ax.get_title(loc="right") == ""

	def test_auto_frequency_fits_200_periods(self, hourly_df):
		assert draw(hourly_df).get_ylabel() == "Rows per day"
		ax = draw(hourly_df.loc[:"2024-01-07"])
		assert ax.get_ylabel() == "Rows per hour"
		assert ax.get_title(loc="right") == "24 empty hours"

	def test_bars_span_their_period(self, hourly_df):
		ax = draw(hourly_df, freq="D")
		assert ax.patches[0].get_width() == pytest.approx(0.9)

	def test_weights(self, hourly_df):
		ax = draw(hourly_df, freq="D", weights=np.full(len(hourly_df), 0.5))
		assert ax.patches[0].get_height() == 12
		assert ax.get_ylabel() == "Weight per day"

	def test_time_column(self, hourly_df):
		ax = draw(hourly_df.reset_index(), time="timestamp", freq="D")
		assert len(ax.patches) == 14
