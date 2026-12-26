import numpy as np
import pytest
from array_type import Float64Array

from ortho_mosaic import Device
from ortho_mosaic.dsm import (
    CellStatistic,
    HoleFilling,
    HoleSelection,
    LaplaceHoleFiller,
    MeshGridder,
    NearestHoleFiller,
    PointGridder,
)
from ortho_mosaic.raster import Raster, RasterGrid

GRID = RasterGrid(origin_x=1000.0, origin_y=2000.0, cell_size=1.0, width=40, height=30)


def plane(points: Float64Array) -> Float64Array:
    """Return the heights of a tilted plane at map points, (N,)."""
    return 50.0 + 0.1 * (points[..., 0] - 1000.0) - 0.2 * (points[..., 1] - 2000.0)


@pytest.mark.parametrize(
    ("statistic", "expected"),
    [
        (CellStatistic.MEDIAN, 2.0),
        (CellStatistic.MAXIMUM, 10.0),
        (CellStatistic.MEAN, 13.0 / 3.0),
        (CellStatistic.MINIMUM, 1.0),
    ],
)
def test_point_statistics(statistic: CellStatistic, expected: float) -> None:
    points = np.array(
        [
            [1000.2, 1999.5, 10.0],
            [1000.7, 1999.1, 1.0],
            [1000.5, 1999.9, 2.0],
            [1001.5, 1999.5, 7.0],
            [990.0, 1999.5, 3.0],
        ]
    )
    raster = PointGridder(statistic).grid(points, GRID)
    assert raster.values[0, 0] == pytest.approx(expected)
    assert raster.values[0, 1] == pytest.approx(7.0)
    assert np.count_nonzero(raster.is_valid) == 2
    assert np.count_nonzero(PointGridder(min_count=2).grid(points, GRID).is_valid) == 1


def test_median_of_even_counts_and_empty_clouds() -> None:
    points = np.array([[1000.5, 1999.5, 1.0], [1000.5, 1999.5, 4.0]])
    assert PointGridder().grid(points, GRID).values[0, 0] == pytest.approx(2.5)
    assert not np.any(PointGridder().grid(np.zeros((0, 3)), GRID).is_valid)


def test_mesh_gridder_takes_the_highest_face() -> None:
    lower, upper = GRID.lower, GRID.upper
    corners = np.array(
        [
            [lower[0], lower[1]],
            [upper[0], lower[1]],
            [upper[0], upper[1]],
            [lower[0], upper[1]],
        ]
    )
    ground = np.concatenate([corners, plane(corners)[:, None]], axis=1)
    # A flat roof at 80 over cells 5..14 x 10..19 (map x 1005..1015, y 1980..1990).
    roof = np.array(
        [
            [1005.0, 1980.0, 80.0],
            [1015.0, 1980.0, 80.0],
            [1015.0, 1990.0, 80.0],
            [1005.0, 1990.0, 80.0],
        ]
    )
    vertices = np.concatenate([ground, roof])
    faces = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]])
    raster = MeshGridder(device=Device.CPU).grid(vertices, faces, GRID)
    assert np.all(raster.is_valid)
    centers = GRID.cell_centers()
    expected = plane(centers)
    expected[10:20, 5:15] = 80.0
    np.testing.assert_allclose(raster.values, expected, atol=1e-4)
    small = MeshGridder(device=Device.CPU, chunk_size=7).grid(vertices, faces, GRID)
    np.testing.assert_array_equal(small.values, raster.values)


def test_laplace_fills_planes_exactly() -> None:
    values = plane(GRID.cell_centers())
    is_valid = np.ones(GRID.shape, np.bool_)
    is_valid[5:12, 8:20] = False
    is_valid[0, 30:35] = False
    filled = LaplaceHoleFiller().fill(
        Raster(GRID, np.where(is_valid, values, 0.0), is_valid)
    )
    np.testing.assert_allclose(filled.values[5:12, 8:20], values[5:12, 8:20], atol=1e-9)
    # The hole on the border is outside the survey and stays empty.
    assert not np.any(filled.is_valid[0, 30:35])
    assert np.all(filled.is_valid[5:12, 8:20])
    everything = LaplaceHoleFiller(HoleSelection(is_border_filled=True)).fill(
        Raster(GRID, np.where(is_valid, values, 0.0), is_valid)
    )
    assert np.all(everything.is_valid)
    limited = LaplaceHoleFiller(HoleSelection(max_area=10)).fill(
        Raster(GRID, values, is_valid)
    )
    assert not np.any(limited.is_valid[5:12, 8:20])


def test_nearest_filling() -> None:
    values = np.zeros(GRID.shape)
    values[:, 20:] = 5.0
    is_valid = np.ones(GRID.shape, np.bool_)
    is_valid[10:15, 18:22] = False
    filled = NearestHoleFiller().fill(Raster(GRID, values, is_valid))
    np.testing.assert_array_equal(filled.values[12, 18:22], [0.0, 0.0, 5.0, 5.0])
    assert isinstance(HoleFilling.NEAREST.build(), NearestHoleFiller)
    with pytest.raises(ValueError, match="one band"):
        _ = HoleFilling.LAPLACE.build().fill(
            Raster(GRID, np.zeros((*GRID.shape, 2)), is_valid)
        )


def test_grid_covering_and_conversions() -> None:
    grid = RasterGrid.covering(np.array([10.2, -3.7]), np.array([12.0, -1.1]), 0.5)
    assert (grid.origin_x, grid.origin_y, grid.width, grid.height) == (10.0, -1.0, 5, 6)
    cells = grid.to_cells(np.array([[10.25, -1.25]]))
    np.testing.assert_allclose(cells, [[0.5, 0.5]])
    np.testing.assert_allclose(grid.to_map(cells), [[10.25, -1.25]])
    np.testing.assert_allclose(grid.cell_centers().reshape(-1, 2)[:1], [[10.25, -1.25]])
    coarse = grid.coarsened(2)
    assert (coarse.width, coarse.height, coarse.cell_size) == (3, 3, 1.0)
    with pytest.raises(ValueError, match="cell size"):
        _ = RasterGrid(0.0, 0.0, 0.0, 1, 1)
