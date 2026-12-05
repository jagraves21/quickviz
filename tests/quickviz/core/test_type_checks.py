from pathlib import Path

from matplotlib import colormaps
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
import pytest

from quickviz.core.outputs import GridOutput
from quickviz.core.type_checks import (
	is_bool,
	is_categorical_dtype,
	is_color,
	is_colormap,
	is_dataframe,
	is_dict,
	is_extension_array,
	is_grid_output,
	is_index,
	is_integer,
	is_list,
	is_list_like,
	is_number,
	is_numpy_array,
	is_path,
	is_series,
	is_string,
	is_tuple,
)


class TestScalarChecks:
	@pytest.mark.parametrize("value", [True, False, np.bool_(True)])
	def test_bools_are_bools_not_integers(self, value):
		assert is_bool(value)
		assert not is_integer(value)
		assert not is_number(value)

	@pytest.mark.parametrize("value", [3, np.int64(3)])
	def test_integers(self, value):
		assert is_integer(value)
		assert is_number(value)

	@pytest.mark.parametrize("value", [3.5, np.float32(3.5)])
	def test_floats_are_numbers_not_integers(self, value):
		assert is_number(value)
		assert not is_integer(value)

	def test_string(self):
		assert is_string("x")
		assert not is_string(b"x")


class TestContainerChecks:
	@pytest.mark.parametrize(
		"value",
		[
			[1],
			(1,),
			np.array([1]),
			pd.Series([1]),
			pd.Index([1]),
			range(3),
			{1},
		],
	)
	def test_list_like(self, value):
		assert is_list_like(value)

	@pytest.mark.parametrize("value", ["abc", b"abc", {"a": 1}, 3, None])
	def test_not_list_like(self, value):
		assert not is_list_like(value)

	def test_specific_containers(self):
		assert is_list([1]) and not is_list((1,))
		assert is_tuple((1,)) and not is_tuple([1])
		assert is_dict({"a": 1})
		assert is_numpy_array(np.zeros(2))
		assert is_series(pd.Series([1]))
		assert is_dataframe(pd.DataFrame({"a": [1]}))
		assert is_index(pd.Index([1]))
		assert is_path(Path("x")) and not is_path("x")


class TestPlottingChecks:
	def test_extension_array(self):
		assert is_extension_array(pd.Categorical(["a"]))
		assert not is_extension_array(np.array(["a"]))

	def test_categorical_dtype(self):
		assert is_categorical_dtype(pd.Series(["a"], dtype="category").dtype)
		assert not is_categorical_dtype(pd.Series(["a"]).dtype)

	@pytest.mark.parametrize("value", ["red", "C1", "#00ff00", (0.1, 0.2, 0.3)])
	def test_colors(self, value):
		assert is_color(value)

	@pytest.mark.parametrize("value", ["viridis", ["red", "blue"], 5])
	def test_not_colors(self, value):
		assert not is_color(value)

	def test_colormap(self):
		assert is_colormap(colormaps["viridis"])
		assert not is_colormap("viridis")

	def test_grid_output(self):
		assert is_grid_output(GridOutput(None, Figure(), []))
		assert not is_grid_output((None, Figure(), []))
