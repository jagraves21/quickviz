"""Show tables nicely in Jupyter, and as plain text everywhere else.

IPython is optional: nothing here imports it unless it is already loaded,
which it always is inside a Jupyter kernel.
"""

import sys

import pandas as pd


def in_notebook():
	"""Whether the code is running in a Jupyter kernel (Jupyter, VS Code,
	Colab, ...). A terminal IPython session does not count.
	"""
	ipython = sys.modules.get("IPython")
	if ipython is None:
		return False
	shell = ipython.get_ipython()
	return getattr(shell, "kernel", None) is not None


def show_table(table, text=None):
	"""Show a DataFrame in full: with Jupyter's ``display`` in a notebook,
	otherwise printed as ``text`` (default ``table.to_string()``).
	"""
	if in_notebook():
		from IPython.display import display

		with pd.option_context(
			"display.max_rows", None, "display.max_columns", None
		):
			display(table)
		return
	print(table.to_string() if text is None else text)
