import numpy as np
import pandas as pd
import pytest

from quickviz.plots.temporal import acf, time_line


def draw(plot, *args, **kwargs):
	_, _, ax = plot(*args, show=False, return_fig=True, **kwargs)
	return ax


@pytest.fixture
def series():
	time = pd.Series(
		pd.date_range("2024-01-01", periods=10, freq="h"), name="when"
	)
	values = pd.Series(np.arange(10.0), name="reading")
	return time, values


class TestTimeLine:
	def test_points_sorted_by_time(self, series):
		time, values = series
		shuffled = np.random.default_rng(0).permutation(10)
		ax = draw(time_line, time.iloc[shuffled], values.iloc[shuffled])
		np.testing.assert_array_equal(ax.lines[0].get_ydata(), np.arange(10.0))

	def test_labels_and_date_axis(self, series):
		ax = draw(time_line, *series)
		assert (ax.get_xlabel(), ax.get_ylabel()) == ("When", "Reading")
		assert (
			type(ax.xaxis.get_major_formatter()).__name__
			== "ConciseDateFormatter"
		)

	def test_missing_values_leave_gaps(self, series):
		time, values = series
		values = values.copy()
		values[4] = np.nan
		ax = draw(time_line, time, values)
		assert np.isnan(ax.lines[0].get_ydata()[4])

	def test_time_jumps_break_the_line(self, series):
		time, values = series
		time = time.copy()
		time[5:] += pd.Timedelta(days=1)
		ax = draw(time_line, time, values)
		y = ax.lines[0].get_ydata()
		assert len(y) == 11
		assert np.isnan(y[5])

	def test_breaking_can_be_turned_off(self, series):
		time, values = series
		time = time.copy()
		time[5:] += pd.Timedelta(days=1)
		ax = draw(time_line, time, values, break_gaps=False)
		assert len(ax.lines[0].get_ydata()) == 10

	def test_rolling_points(self, series):
		ax = draw(time_line, *series, rolling=3)
		assert len(ax.lines) == 2
		np.testing.assert_allclose(
			ax.lines[1].get_ydata()[2:], np.arange(1.0, 9.0)
		)
		assert ax.lines[0].get_color()[3] < 1

	def test_rolling_waits_for_half_a_window(self, series):
		ax = draw(time_line, *series, rolling=6)
		smooth = ax.lines[1].get_ydata()
		assert np.isnan(smooth[:2]).all()
		assert smooth[2] == pytest.approx(1.0)

	def test_rolling_time_span(self, series):
		ax = draw(time_line, *series, rolling="2h")
		np.testing.assert_allclose(
			ax.lines[1].get_ydata()[1:], np.arange(0.5, 9.0)
		)

	def test_rolling_not_drawn_where_values_missing(self, series):
		time, values = series
		values = values.copy()
		values[4] = np.nan
		ax = draw(time_line, time, values, rolling=3)
		assert np.isnan(ax.lines[1].get_ydata()[4])

	def test_rolling_time_span_needs_datetimes(self):
		with pytest.raises(ValueError, match="needs datetime"):
			time_line([1, 2, 3], [1.0, 2.0, 3.0], rolling="2D", show=False)

	def test_bad_rolling(self, series):
		with pytest.raises(TypeError, match="rolling must be"):
			time_line(*series, rolling=2.5, show=False)

	def test_numeric_time(self):
		ax = draw(time_line, [3, 1, 2], [30.0, 10.0, 20.0])
		np.testing.assert_array_equal(ax.lines[0].get_xdata(), [1, 2, 3])

	def test_rows_without_time_are_dropped(self, series):
		time, values = series
		time = time.copy()
		time[0] = pd.NaT
		ax = draw(time_line, time, values)
		assert len(ax.lines[0].get_ydata()) == 9


class TestAcf:
	def test_bars_band_and_labels(self):
		values = pd.Series(np.sin(np.arange(100) / 3), name="signal")
		ax = draw(acf, values, max_lag=10)
		assert len(ax.collections[0].get_segments()) == 11
		assert len(ax.patches) == 1
		assert ax.get_title() == "Signal autocorrelation"
		assert (ax.get_xlabel(), ax.get_ylabel()) == ("Lag", "Autocorrelation")

	def test_needs_numbers(self):
		with pytest.raises(TypeError, match="numeric"):
			acf(["a", "b"], show=False)


class TestShareOverTime:
	@pytest.fixture
	def status(self):
		time = pd.Series(
			pd.to_datetime(
				["2024-01-01 01:00", "2024-01-01 02:00", "2024-01-03 05:00"]
			),
			name="when",
		)
		return time, pd.Series(["ok", "warn", "ok"], name="status")

	def test_stacked_bands_per_category(self, status):
		from quickviz.plots.temporal import share_over_time

		_, _, ax = share_over_time(
			*status, freq="D", show=False, return_fig=True
		)
		ok_band, warn_band = ax.patches
		np.testing.assert_allclose(ok_band.get_data().values, [0.5, 0.0, 1.0])
		np.testing.assert_allclose(warn_band.get_data().values, [1.0, 0.0, 1.0])
		assert [t.get_text() for t in ax.get_legend().get_texts()] == [
			"ok",
			"warn",
		]
		assert ax.get_xlabel() == "When (per day)"
		assert ax.get_ylim() == (0, 1)
