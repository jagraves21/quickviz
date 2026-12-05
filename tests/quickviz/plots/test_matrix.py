import numpy as np
import pandas as pd
import pytest

from quickviz.plots.matrix import format_cell, heatmap


def draw(*args, **kwargs):
	"""Draw a heatmap without showing it and return its axes."""
	_, _, ax = heatmap(*args, show=False, return_fig=True, **kwargs)
	return ax


@pytest.fixture
def corr():
	return pd.DataFrame(
		[[1.0, 0.5, -0.2], [0.5, 1.0, np.nan], [-0.2, np.nan, 1.0]],
		index=["a", "b", "c"],
		columns=["a", "b", "c"],
	)


class TestHeatmapData:
	def test_image_matches_matrix(self, corr):
		ax = draw(corr)
		image = ax.images[0].get_array()
		assert image.shape == (3, 3)
		assert image.mask[1, 2]

	def test_dataframe_labels(self, corr):
		ax = draw(corr)
		assert [t.get_text() for t in ax.get_xticklabels()] == ["a", "b", "c"]
		assert [t.get_text() for t in ax.get_yticklabels()] == ["a", "b", "c"]

	def test_array_input(self):
		ax = draw(np.arange(6.0).reshape(2, 3))
		assert [t.get_text() for t in ax.get_xticklabels()] == ["0", "1", "2"]

	def test_must_be_2d(self):
		with pytest.raises(ValueError, match="must be 2D"):
			heatmap(np.arange(3.0), show=False)

	def test_empty(self):
		with pytest.raises(ValueError, match="empty"):
			heatmap(pd.DataFrame(), show=False)


class TestHeatmapAnnotations:
	def test_values_written_except_missing(self, corr):
		ax = draw(corr)
		texts = [t.get_text() for t in ax.texts]
		assert len(texts) == 7
		assert "-0.20" in texts

	def test_format(self, corr):
		ax = draw(corr, fmt=".0%")
		assert "50%" in [t.get_text() for t in ax.texts]

	def test_large_matrix_is_not_annotated_by_default(self):
		ax = draw(np.zeros((13, 13)))
		assert not ax.texts

	def test_annotate_can_be_forced(self):
		ax = draw(np.zeros((13, 13)), annotate=True)
		assert len(ax.texts) == 169

	def test_text_contrasts_with_cell(self):
		ax = draw(np.array([[0.0, 1.0]]), color="gray_r")
		colors = [t.get_color() for t in ax.texts]
		assert colors == ["black", "white"]


class TestHeatmapColor:
	def test_limits(self, corr):
		ax = draw(corr, color="RdBu_r", vmin=-1, vmax=1)
		assert ax.images[0].get_clim() == (-1, 1)

	def test_default_limits_from_data(self, corr):
		ax = draw(corr)
		assert ax.images[0].get_clim() == (-0.2, 1.0)

	def test_colorbar_label(self, corr):
		ax = draw(corr, colorbar_label="Pearson r")
		assert ax.figure.axes[1].get_ylabel() == "Pearson r"

	def test_no_colorbar(self, corr):
		ax = draw(corr, colorbar=False)
		assert len(ax.figure.axes) == 1

	def test_needs_a_colormap(self, corr):
		with pytest.raises(ValueError, match="must be a colormap"):
			heatmap(corr, color="red", show=False)


class TestFormatCell:
	@pytest.mark.parametrize(
		("value", "fmt", "expected"),
		[
			(-0.001, ".2f", "0.00"),
			(-0.0, ".2f", "0.00"),
			(-0.004, ".0%", "0%"),
			(-0.006, ".2f", "-0.01"),
			(-1e-9, ".1e", "-1.0e-09"),
			(0.25, ".2f", "0.25"),
		],
	)
	def test_examples(self, value, fmt, expected):
		assert format_cell(value, fmt) == expected

	def test_no_negative_zero_in_heatmap(self):
		_, _, ax = heatmap(
			np.array([[-0.001, 0.5]]), show=False, return_fig=True
		)
		assert [t.get_text() for t in ax.texts] == ["0.00", "0.50"]
