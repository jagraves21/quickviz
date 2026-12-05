import pytest

from quickviz.core.dtypes import CATEGORICAL, NUMERIC
from quickviz.core.selection import excluded_names, select_columns


class TestSelectColumnsAutomatic:
	def test_picks_matching_kinds_in_order(self, mixed_df):
		selected, types = select_columns(mixed_df, None, (NUMERIC,))
		assert selected == ["num", "big_int"]
		assert types == {"num": NUMERIC, "big_int": NUMERIC}

	def test_several_kinds(self, mixed_df):
		selected, _ = select_columns(mixed_df, None, (NUMERIC, CATEGORICAL))
		assert selected == ["num", "small_int", "big_int", "cat", "flag"]

	def test_exclude(self, mixed_df):
		selected, _ = select_columns(
			mixed_df, None, (NUMERIC,), exclude=("big_int",)
		)
		assert selected == ["num"]

	def test_overrides_change_selection(self, mixed_df):
		selected, _ = select_columns(
			mixed_df, None, (NUMERIC,), column_types={"small_int": NUMERIC}
		)
		assert "small_int" in selected

	def test_nothing_to_plot(self, mixed_df):
		with pytest.raises(
			ValueError, match="No numeric columns to plot in hist"
		):
			select_columns(mixed_df[["cat"]], None, (NUMERIC,), function="hist")


class TestSelectColumnsExplicit:
	def test_keeps_given_order(self, mixed_df):
		selected, _ = select_columns(mixed_df, ["big_int", "num"], (NUMERIC,))
		assert selected == ["big_int", "num"]

	def test_wrong_kind_is_an_error_not_skipped(self, mixed_df):
		with pytest.raises(
			ValueError,
			match=r"hist plots numeric columns, but got \{'cat': 'categorical'",
		):
			select_columns(
				mixed_df, ["num", "cat"], (NUMERIC,), function="hist"
			)

	def test_exclude_does_not_apply(self, mixed_df):
		selected, _ = select_columns(
			mixed_df, ["num"], (NUMERIC,), exclude=("num",)
		)
		assert selected == ["num"]

	def test_unknown_column(self, mixed_df):
		with pytest.raises(KeyError, match="nope"):
			select_columns(mixed_df, ["nope"], (NUMERIC,))

	def test_unknown_kind(self, mixed_df):
		with pytest.raises(ValueError, match="kind must be one of"):
			select_columns(mixed_df, None, ("continuous",))


class TestExcludedNames:
	def test_only_strings_are_names(self):
		assert excluded_names("w", None, [1.0, 2.0], "target") == (
			"w",
			"target",
		)
