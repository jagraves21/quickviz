from quickviz.core.outputs import GridOutput


class TestGridOutput:
	def test_fields_and_unpacking(self):
		output = GridOutput(result=1, fig="fig", axes="axes")
		result, fig, axes = output
		assert (result, fig, axes) == (1, "fig", "axes")
		assert output.fig == "fig"
