import matplotlib

matplotlib.use("Agg")

import sys  # noqa: E402
import types  # noqa: E402

from matplotlib import pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

import quickviz as qv  # noqa: E402

N_ROWS = 200


@pytest.fixture(autouse=True)
def clean_plot_state():
	"""Close every figure and restore the default style after each test."""
	yield
	plt.close("all")
	qv.reset_style()


def fake_ipython(monkeypatch, kernel):
	"""Install a stand-in IPython whose ``display`` records what it shows,
	with the pandas row and column limits in force at the time.
	"""
	shown = []

	def display(obj):
		shown.append(
			(
				obj,
				pd.get_option("display.max_rows"),
				pd.get_option("display.max_columns"),
			)
		)

	shell = types.SimpleNamespace(kernel=object() if kernel else None)
	ipython = types.ModuleType("IPython")
	ipython.get_ipython = lambda: shell
	ipython_display = types.ModuleType("IPython.display")
	ipython_display.display = display
	ipython.display = ipython_display
	monkeypatch.setitem(sys.modules, "IPython", ipython)
	monkeypatch.setitem(sys.modules, "IPython.display", ipython_display)
	return shown


@pytest.fixture
def jupyter(monkeypatch):
	"""Pretend to run in a Jupyter kernel; yields the list of displayed
	objects as ``(obj, max_rows, max_columns)``.
	"""
	return fake_ipython(monkeypatch, kernel=True)


@pytest.fixture
def terminal_ipython(monkeypatch):
	"""Pretend to run in a terminal IPython session (no kernel)."""
	return fake_ipython(monkeypatch, kernel=False)


@pytest.fixture
def no_ipython(monkeypatch):
	"""Make sure IPython is not loaded."""
	monkeypatch.delitem(sys.modules, "IPython", raising=False)
	monkeypatch.delitem(sys.modules, "IPython.display", raising=False)


@pytest.fixture
def mixed_df():
	"""A column of each kind QuickViz tells apart; some have missing values."""
	rng = np.random.default_rng(0)
	num = rng.normal(size=N_ROWS)
	num[:5] = np.nan
	cat = rng.choice(["a", "b", "c"], size=N_ROWS).astype(object)
	cat[5:8] = None
	return pd.DataFrame(
		{
			"num": num,
			"small_int": rng.integers(0, 5, size=N_ROWS),
			"big_int": rng.integers(0, 1000, size=N_ROWS),
			"cat": cat,
			"flag": rng.random(N_ROWS) > 0.5,
			"when": pd.date_range("2024-01-01", periods=N_ROWS, freq="D"),
			"user_id": [f"u{i}" for i in range(N_ROWS)],
		}
	)


@pytest.fixture
def shuffled_df(mixed_df):
	"""``mixed_df`` with a non-default, unordered index."""
	rng = np.random.default_rng(1)
	return mixed_df.set_axis(rng.permutation(np.arange(1000, 1000 + N_ROWS)))


@pytest.fixture
def hourly_df():
	"""Two weeks of hourly readings on a DatetimeIndex, with a 1-day outage
	(no rows) and a few missing values."""
	rng = np.random.default_rng(2)
	time = pd.date_range(
		"2024-01-01", periods=24 * 14, freq="h", name="timestamp"
	)
	hours = time.hour.to_numpy()
	df = pd.DataFrame(
		{
			"temperature": 10
			+ 5 * np.sin(2 * np.pi * hours / 24)
			+ rng.normal(0, 0.5, len(time)),
			"load": rng.normal(100, 10, len(time)),
			"status": rng.choice(["ok", "warn"], len(time)),
		},
		index=time,
	)
	df = df[(df.index < "2024-01-06") | (df.index >= "2024-01-07")]
	df.iloc[3:6, 0] = np.nan
	return df
