import pandas as pd
import pytest

from quickviz.timeseries.seasonality import period_labels, seasonality


def draw(*args, **kwargs):
	_, _, ax = seasonality(*args, show=False, return_fig=True, **kwargs)
	return ax


def tick_texts(ax):
	return [t.get_text() for t in ax.get_xticklabels()]


class TestPeriodLabels:
	def test_weekdays_in_order(self):
		times = pd.Series(pd.to_datetime(["2024-01-07", "2024-01-01"]))
		labels = period_labels(times, "dayofweek")
		assert labels.tolist() == ["Sun", "Mon"]
		assert list(labels.cat.categories)[:2] == ["Mon", "Tue"]
		assert labels.name == "Day of week"

	def test_missing_time(self):
		times = pd.Series(pd.to_datetime(["2024-03-01", None]))
		assert period_labels(times, "month").isna().tolist() == [False, True]

	def test_bad_period(self):
		with pytest.raises(ValueError, match="period must be one of"):
			period_labels(pd.Series(pd.to_datetime(["2024-01-01"])), "week")


class TestSeasonality:
	def test_one_box_per_hour(self, hourly_df):
		ax = draw(hourly_df, "temperature", period="hour")
		assert tick_texts(ax) == [str(h) for h in range(24)]
		assert ax.get_xlabel() == "Hour of day"
		assert ax.get_ylabel() == "Temperature"

	def test_only_present_positions(self, hourly_df):
		ax = draw(hourly_df, "load", period="month")
		assert tick_texts(ax) == ["Jan"]

	def test_violin(self, hourly_df):
		ax = draw(hourly_df, "load", period="dayofweek", kind="violin")
		assert tick_texts(ax) == [
			"Mon",
			"Tue",
			"Wed",
			"Thu",
			"Fri",
			"Sat",
			"Sun",
		]
		assert not ax.patches

	def test_needs_numeric_column(self, hourly_df):
		with pytest.raises(ValueError, match="'status': 'categorical'"):
			seasonality(hourly_df, "status", show=False)

	def test_bad_kind(self, hourly_df):
		with pytest.raises(ValueError, match="kind must be one of"):
			seasonality(hourly_df, "load", kind="bar", show=False)
