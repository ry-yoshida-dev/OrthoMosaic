import math

import numpy as np
import pytest

from ortho_mosaic.raster import Raster, RasterGrid


def test_bands_are_the_last_axis() -> None:
    grid = RasterGrid(0.0, 0.0, 1.0, 3, 2)
    is_valid = np.ones((2, 3), np.bool_)
    assert Raster(grid, np.zeros((2, 3)), is_valid).band_count == 1
    assert Raster(grid, np.zeros((2, 3, 4)), is_valid).band_count == 4


@pytest.mark.parametrize("shape", [(3, 2), (6,), (2, 3, 1, 1)])
def test_values_have_the_shape_of_the_grid(shape: tuple[int, ...]) -> None:
    grid = RasterGrid(0.0, 0.0, 1.0, 3, 2)
    with pytest.raises(ValueError, match="Invalid values"):
        _ = Raster(grid, np.zeros(shape), np.ones((2, 3), np.bool_))
    with pytest.raises(ValueError, match="Invalid mask"):
        _ = Raster(grid, np.zeros((2, 3)), np.ones(shape, np.bool_))


def test_grids_are_finite_and_boxes_ordered() -> None:
    for origin in ((math.nan, 0.0), (0.0, math.inf)):
        with pytest.raises(ValueError, match="Invalid origin"):
            _ = RasterGrid(*origin, 1.0, 1, 1)
    for size in ((-1, 0), (0, -1)):
        with pytest.raises(ValueError, match="Invalid dimensions"):
            _ = RasterGrid(0.0, 0.0, 1.0, *size)
    low, high = np.array([0.0, 0.0]), np.array([1.0, -1.0])
    with pytest.raises(ValueError, match="below lower corner"):
        _ = RasterGrid.covering(low, high, 1.0)
    with pytest.raises(ValueError, match="must be finite"):
        _ = RasterGrid.covering(low, np.array([1.0, math.nan]), 1.0)
    inside = low + 0.5
    point = RasterGrid.covering(inside, inside, 1.0)
    assert point.shape == (1, 1)
    assert point.coarsened(1) == point
    with pytest.raises(ValueError, match="Invalid factor"):
        _ = point.coarsened(0)
