"""Small result types shared between modules."""

from typing import NamedTuple


class GridOutput(NamedTuple):
	"""What a ``@with_grid`` plotting function must return."""

	result: object
	fig: object
	axes: object
