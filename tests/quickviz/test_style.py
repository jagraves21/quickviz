import matplotlib as mpl
import pytest

import quickviz as qv
from quickviz.style import PRESETS, get_style, resolve_style, use_style


class TestPresets:
	def test_list_styles(self):
		assert qv.list_styles() == ("quick", "publication", "presentation")

	@pytest.mark.parametrize("name", list(PRESETS))
	def test_presets_are_valid_rcparams(self, name):
		with mpl.rc_context(resolve_style(name)):
			pass


class TestResolveStyle:
	def test_none_is_empty(self):
		assert resolve_style(None) == {}

	def test_preset_is_a_copy(self):
		params = resolve_style("quick")
		params["font.size"] = 99
		assert PRESETS["quick"]["font.size"] != 99

	def test_dict(self):
		assert resolve_style({"font.size": 12}) == {"font.size": 12}

	def test_overrides_win(self):
		assert resolve_style("quick", {"font.size": 20})["font.size"] == 20

	def test_mplstyle_file(self, tmp_path):
		path = tmp_path / "mine.mplstyle"
		path.write_text("font.size: 13\naxes.grid: True\n")
		params = resolve_style(path)
		assert params["font.size"] == 13
		assert resolve_style(str(path))["axes.grid"] is True

	def test_unknown_name(self):
		with pytest.raises(ValueError, match="Unknown style 'fancy'"):
			resolve_style("fancy")

	def test_typo_in_rcparam(self):
		with pytest.raises(KeyError, match="font.sise"):
			resolve_style({"font.sise": 10})

	def test_bad_type(self):
		with pytest.raises(TypeError, match="style must be"):
			resolve_style(3)

	def test_bad_overrides_type(self):
		with pytest.raises(TypeError, match="overrides must be a dict"):
			resolve_style("quick", ["font.size"])


class TestSetStyle:
	def test_default_is_quick(self):
		assert get_style() == resolve_style("quick")

	def test_set_and_reset(self):
		qv.set_style("publication", {"font.size": 8})
		assert get_style()["font.family"] == "serif"
		assert get_style()["font.size"] == 8
		qv.reset_style()
		assert get_style() == resolve_style("quick")

	def test_invalid_style_is_not_stored(self):
		with pytest.raises(ValueError):
			qv.set_style("fancy")
		assert get_style() == resolve_style("quick")

	def test_does_not_touch_global_rcparams(self):
		before = mpl.rcParams["font.size"]
		qv.set_style({"font.size": 42})
		assert mpl.rcParams["font.size"] == before


class TestStyleBlock:
	def test_applies_inside_and_restores_after(self):
		before = mpl.rcParams["font.size"]
		with qv.style("presentation"):
			assert mpl.rcParams["font.size"] == 14
		assert mpl.rcParams["font.size"] == before

	def test_restores_after_error(self):
		before = mpl.rcParams["font.size"]
		with pytest.raises(RuntimeError):
			with qv.style({"font.size": 30}):
				raise RuntimeError
		assert mpl.rcParams["font.size"] == before


class TestPrecedence:
	"""Per-call style > with-block > set_style > "quick"."""

	def test_builtin_default(self):
		with use_style():
			assert mpl.rcParams["font.size"] == PRESETS["quick"]["font.size"]

	def test_set_style_beats_builtin(self):
		qv.set_style({"font.size": 11})
		with use_style():
			assert mpl.rcParams["font.size"] == 11

	def test_block_beats_set_style(self):
		qv.set_style({"font.size": 11})
		with qv.style({"font.size": 12}):
			with use_style():
				assert mpl.rcParams["font.size"] == 12

	def test_per_call_beats_block(self):
		with qv.style({"font.size": 12}):
			with use_style({"font.size": 13}):
				assert mpl.rcParams["font.size"] == 13

	def test_per_call_layers_over_default(self):
		qv.set_style({"font.size": 11, "axes.grid": True})
		with use_style({"font.size": 13}):
			assert mpl.rcParams["font.size"] == 13
			assert mpl.rcParams["axes.grid"] is True


class TestNestedCalls:
	"""A QuickViz function that draws its panels with other QuickViz plots."""

	def test_per_call_style_reaches_inner_plots(self):
		with use_style({"axes.titlesize": 20}):
			with use_style():
				assert mpl.rcParams["axes.titlesize"] == 20

	def test_inner_explicit_style_still_wins(self):
		with use_style({"axes.titlesize": 20}):
			with use_style({"axes.titlesize": 7}):
				assert mpl.rcParams["axes.titlesize"] == 7

	def test_nothing_leaks_after_nested_calls(self):
		before = mpl.rcParams["axes.titlesize"]
		with use_style({"axes.titlesize": 20}):
			with use_style():
				pass
		with use_style():
			assert (
				mpl.rcParams["axes.titlesize"]
				== PRESETS["quick"]["axes.titlesize"]
			)
		assert mpl.rcParams["axes.titlesize"] == before
