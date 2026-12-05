from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
import pytest

from quickviz.core.timeutils import (
	auto_frequency,
	category_shares,
	frequency_name,
	is_datetime,
	resample,
	resolve_frequency,
	resolve_time,
	set_date_axis,
	time_column_name,
)


@pytest.fixture
def frame():
	time = pd.date_range("2024-01-01", periods=48, freq="h")
	return pd.DataFrame({"when": time, "value": np.arange(48.0)})


class TestResolveTime:
	def test_column_name(self, frame):
		result = resolve_time(frame, "when")
		assert result.name == "when"
		assert result.index.equals(frame.index)

	def test_datetime_index(self, frame):
		indexed = frame.set_index("when")
		result = resolve_time(indexed)
		assert result.name == "when"
		assert result.index.equals(indexed.index)

	def test_unnamed_index_is_called_time(self, frame):
		indexed = frame.set_index("when").rename_axis(None)
		assert resolve_time(indexed).name == "time"

	def test_array(self, frame):
		result = resolve_time(frame, frame["when"].to_numpy())
		assert is_datetime(result)

	def test_no_datetime_index(self, frame):
		with pytest.raises(TypeError, match="no DatetimeIndex; pass time="):
			resolve_time(frame)

	def test_not_datetimes(self, frame):
		with pytest.raises(TypeError, match="pd.to_datetime"):
			resolve_time(frame, "value")

	def test_unknown_column(self, frame):
		with pytest.raises(KeyError, match="nope"):
			resolve_time(frame, "nope")

	def test_time_column_name(self):
		assert time_column_name("when") == "when"
		assert time_column_name(None) is None
		assert time_column_name(np.arange(3)) is None


class TestFrequencies:
	@pytest.mark.parametrize(
		("start", "end", "expected"),
		[
			("2024-01-01 00:00", "2024-01-01 02:00", "min"),
			("2024-01-01", "2024-01-05", "h"),
			("2024-01-01", "2024-06-01", "D"),
			("2024-01-01", "2026-01-01", "7D"),
			("2020-01-01", "2030-01-01", "MS"),
			("1900-01-01", "2030-01-01", "YS"),
		],
	)
	def test_auto_frequency(self, start, end, expected):
		assert auto_frequency(start, end) == expected

	def test_names(self):
		assert frequency_name("D") == "day"
		assert frequency_name("7D") == "week"
		assert frequency_name("15min") == "15min"

	def test_resolve(self, frame):
		assert resolve_frequency("auto", frame["when"]) == "h"
		assert resolve_frequency("D", frame["when"]) == "D"

	def test_resolve_needs_values(self):
		with pytest.raises(ValueError, match="no values"):
			resolve_frequency("auto", pd.Series(pd.to_datetime([None, None])))


class TestResample:
	def test_mean_per_day(self, frame):
		result = resample(frame["when"], frame["value"], "D")
		assert result.tolist() == [11.5, 35.5]
		assert result.name == "value"

	@pytest.mark.parametrize(
		("how", "expected"),
		[("sum", [276.0, 852.0]), ("count", [24, 24]), ("max", [23.0, 47.0])],
	)
	def test_aggregations(self, frame, how, expected):
		assert (
			resample(frame["when"], frame["value"], "D", how).tolist()
			== expected
		)

	def test_empty_periods_are_kept(self, frame):
		gappy = frame.drop(index=range(24, 48)).copy()
		gappy.loc[len(frame)] = [pd.Timestamp("2024-01-03 05:00"), 1.0]
		result = resample(gappy["when"], gappy["value"], "D")
		assert len(result) == 3
		assert np.isnan(result.iloc[1])

	def test_weighted_mean(self):
		time = pd.Series(
			pd.to_datetime(["2024-01-01 01:00", "2024-01-01 02:00"])
		)
		result = resample(time, [0.0, 10.0], "D", weights=[1.0, 3.0])
		assert result.tolist() == [7.5]

	def test_weighted_count_sums_weights_of_present_values(self):
		time = pd.Series(
			pd.to_datetime(["2024-01-01", "2024-01-01", "2024-01-01"])
		)
		result = resample(
			time, [1.0, np.nan, 2.0], "D", "count", weights=[2.0, 5.0, 3.0]
		)
		assert result.tolist() == [5.0]

	def test_weights_with_unsupported_aggregation(self, frame):
		with pytest.raises(ValueError, match="weights work with"):
			resample(
				frame["when"], frame["value"], "D", "max", weights=np.ones(48)
			)

	def test_rows_without_time_are_dropped(self):
		time = pd.Series(pd.to_datetime(["2024-01-01", None]))
		assert resample(time, [1.0, 100.0], "D").tolist() == [1.0]

	def test_bad_aggregation(self, frame):
		with pytest.raises(ValueError, match="how must be one of"):
			resample(frame["when"], frame["value"], "D", "mode")


class TestSetDateAxis:
	def test_concise_formatter(self):
		_, ax = plt.subplots()
		set_date_axis(ax)
		assert (
			type(ax.xaxis.get_major_formatter()).__name__
			== "ConciseDateFormatter"
		)

	def test_bad_axis(self):
		_, ax = plt.subplots()
		with pytest.raises(ValueError, match="axis"):
			set_date_axis(ax, "z")


class TestCategoryShares:
	def test_shares_per_period_with_empty_period(self):
		time = pd.Series(
			pd.to_datetime(["2024-01-01", "2024-01-01", "2024-01-03"])
		)
		shares = category_shares(
			time, pd.Series(["x", "y", "x"], name="s"), "D"
		)
		assert shares.loc["2024-01-01"].tolist() == [0.5, 0.5]
		assert shares.loc["2024-01-02"].isna().all()
		assert shares.loc["2024-01-03"].tolist() == [1.0, 0.0]
		assert shares.columns.name == "s"

	def test_weights_and_top_n(self):
		time = pd.Series(pd.to_datetime(["2024-01-01"] * 3))
		shares = category_shares(
			time, ["x", "y", "z"], "D", weights=[2.0, 1.0, 1.0], top_n=1
		)
		assert list(shares.columns) == ["x", "(other)"]
		assert shares.iloc[0].tolist() == [0.5, 0.5]

	def test_nothing_usable(self):
		time = pd.Series(pd.to_datetime([None]))
		with pytest.raises(ValueError, match="no rows"):
			category_shares(time, ["x"], "D")
