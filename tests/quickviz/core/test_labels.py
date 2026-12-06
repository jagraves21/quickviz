from matplotlib import pyplot as plt
import numpy as np
import pytest

from quickviz.core.labels import (
	MISSING_LABEL,
	auto_label_rotation,
	category_label,
	category_labels,
	pretty_label,
	resolve_axis_labels,
	resolve_title,
	set_category_ticks,
	title_case,
)


class TestPrettyLabel:
	@pytest.mark.parametrize(
		("label", "expected"),
		[
			("sale_price", "Sale price"),
			("x2", "X2"),
			("pH", "pH"),
			("GDP_per_capita", "GDP per capita"),
			("  spaced__out  ", "Spaced out"),
			(3, "3"),
			(None, ""),
			("", ""),
		],
	)
	def test_examples(self, label, expected):
		assert pretty_label(label) == expected


class TestTitleCase:
	@pytest.mark.parametrize(
		("text", "expected"),
		[
			("cumulative share", "Cumulative Share"),
			("rows per day", "Rows per Day"),
			("day of week", "Day of Week"),
			("per day", "Per Day"),
			("GDP per pH unit", "GDP per pH Unit"),
			("200 of 300 rows", "200 of 300 Rows"),
		],
	)
	def test_cases(self, text, expected):
		assert title_case(text) == expected


class TestResolveAxisLabels:
	def test_vertical_defaults(self):
		assert resolve_axis_labels(None, None, "Age", "Count") == (
			"Age",
			"Count",
		)

	def test_horizontal_swaps(self):
		assert resolve_axis_labels(
			None, None, "Age", "Count", "horizontal"
		) == (
			"Count",
			"Age",
		)

	def test_explicit_labels_win_and_empty_blanks(self):
		assert resolve_axis_labels("Years", "", "Age", "Count") == ("Years", "")

	def test_bad_orientation(self):
		with pytest.raises(ValueError, match="orientation"):
			resolve_axis_labels(None, None, "a", "b", "sideways")


class TestResolveTitle:
	def test_default_and_override(self):
		assert resolve_title(None, "Default") == "Default"
		assert resolve_title("Mine", "Default") == "Mine"
		assert resolve_title("", "Default") == ""


class TestCategoryLabels:
	@pytest.mark.parametrize(
		("value", "expected"),
		[
			("a", "a"),
			(3, "3"),
			(True, "True"),
			(None, MISSING_LABEL),
			(np.nan, MISSING_LABEL),
		],
	)
	def test_single(self, value, expected):
		assert category_label(value) == expected

	def test_many(self):
		assert category_labels(["a", None]) == ["a", MISSING_LABEL]


class TestAutoLabelRotation:
	def test_short_labels_stay_flat(self):
		assert auto_label_rotation(["a", "b", "c"]) == 0

	def test_many_labels_rotate(self):
		assert auto_label_rotation([str(i) for i in range(16)]) == 45

	def test_one_long_label_rotates(self):
		assert auto_label_rotation(["a_very_long_category"]) == 45

	def test_empty(self):
		assert auto_label_rotation([]) == 0


class TestSetCategoryTicks:
	def test_x_labels(self):
		_, ax = plt.subplots()
		set_category_ticks(ax, [0, 1], ["a", "b"])
		assert [t.get_text() for t in ax.get_xticklabels()] == ["a", "b"]
		assert ax.get_xticklabels()[0].get_rotation() == 0

	def test_x_labels_rotate_when_asked(self):
		_, ax = plt.subplots()
		set_category_ticks(ax, [0], ["a"], rotation=30)
		label = ax.get_xticklabels()[0]
		assert label.get_rotation() == 30
		assert label.get_horizontalalignment() == "right"

	def test_y_labels(self):
		_, ax = plt.subplots()
		set_category_ticks(ax, [0, 1], ["a", "b"], axis="y")
		assert [t.get_text() for t in ax.get_yticklabels()] == ["a", "b"]

	def test_bad_axis(self):
		_, ax = plt.subplots()
		with pytest.raises(ValueError, match="axis"):
			set_category_ticks(ax, [0], ["a"], axis="z")
