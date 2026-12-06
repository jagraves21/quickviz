import numpy as np
import pytest

from quickviz.timeseries.autocorrelation import autocorrelation


def draw(*args, **kwargs):
	_, _, ax = autocorrelation(*args, show=False, return_fig=True, **kwargs)
	return ax


def acf_values(ax):
	return np.array(
		[segment[1][1] for segment in ax.collections[0].get_segments()]
	)


class TestAutocorrelation:
	def test_daily_cycle_in_hourly_data(self, hourly_df):
		ax = draw(hourly_df, "temperature", freq="h", max_lag=30)
		values = acf_values(ax)
		assert values[24] > 0.8
		assert values[12] < -0.8
		assert ax.get_xlabel() == "Lag (hours)"

	def test_rows_in_time_order(self, hourly_df):
		shuffled = hourly_df.sample(frac=1, random_state=0)
		ax = draw(shuffled, "temperature", max_lag=5)
		np.testing.assert_allclose(
			acf_values(ax),
			acf_values(draw(hourly_df, "temperature", max_lag=5)),
		)
		assert ax.get_xlabel() == "Lag (rows)"

	def test_default_title(self, hourly_df):
		assert draw(hourly_df, "load").get_title() == "Load Autocorrelation"

	def test_needs_numeric_column(self, hourly_df):
		with pytest.raises(ValueError, match="'status': 'categorical'"):
			autocorrelation(hourly_df, "status", show=False)
