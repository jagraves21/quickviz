import pandas as pd

from quickviz.core.notebook import in_notebook, show_table


class TestInNotebook:
	def test_false_without_ipython(self, no_ipython):
		assert not in_notebook()

	def test_false_in_terminal_ipython(self, terminal_ipython):
		assert not in_notebook()

	def test_true_in_jupyter_kernel(self, jupyter):
		assert in_notebook()


class TestShowTable:
	def test_prints_without_ipython(self, no_ipython, capsys):
		show_table(pd.DataFrame({"a": [1, 2]}))
		assert capsys.readouterr().out == "   a\n0  1\n1  2\n"

	def test_prints_given_text(self, no_ipython, capsys):
		show_table(pd.DataFrame({"a": [1]}), text="hello")
		assert capsys.readouterr().out == "hello\n"

	def test_prints_in_terminal_ipython(self, terminal_ipython, capsys):
		show_table(pd.DataFrame({"a": [1]}))
		assert terminal_ipython == []
		assert "a" in capsys.readouterr().out

	def test_displays_in_jupyter_without_limits(self, jupyter, capsys):
		table = pd.DataFrame({"a": [1]})
		show_table(table)
		assert capsys.readouterr().out == ""
		[(shown, max_rows, max_columns)] = jupyter
		assert shown is table
		assert max_rows is None
		assert max_columns is None

	def test_limits_are_restored_after_display(self, jupyter):
		before = pd.get_option("display.max_rows")
		show_table(pd.DataFrame({"a": [1]}))
		assert pd.get_option("display.max_rows") == before
