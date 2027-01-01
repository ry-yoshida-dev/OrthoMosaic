import numpy as np
import pytest
import torch
from array_type import Float64Array

from ortho_mosaic import Device
from ortho_mosaic.dsm import (
    CellStatistic,
    HoleFilling,
    HoleSelector,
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
    everything = LaplaceHoleFiller(HoleSelector(is_border_filled=True)).fill(
        Raster(GRID, np.where(is_valid, values, 0.0), is_valid)
    )
    assert np.all(everything.is_valid)
    limited = LaplaceHoleFiller(HoleSelector(max_area=10)).fill(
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


def test_laplace_matches_a_dense_solution_beyond_the_direct_limit() -> None:
    rng = np.random.default_rng(6)
    grid = RasterGrid(0.0, 0.0, 1.0, 90, 70)
    values = 1500.0 + rng.normal(0.0, 5.0, grid.shape)
    is_valid = np.zeros(grid.shape, np.bool_)
    is_valid[rng.integers(0, 70, 60), rng.integers(0, 90, 60)] = True
    filled = LaplaceHoleFiller(HoleSelector(is_border_filled=True)).fill(
        Raster(grid, values, is_valid)
    )
    assert np.count_nonzero(~is_valid) > 4096
    heights = np.asarray(filled.values)
    np.testing.assert_array_equal(heights[is_valid], values[is_valid])
    # Every filled cell is the mean of its neighbors inside the grid.
    padded = np.pad(heights, 1, constant_values=np.nan)
    neighbors = np.stack(
        [padded[:-2, 1:-1], padded[2:, 1:-1], padded[1:-1, :-2], padded[1:-1, 2:]]
    )
    means = np.nanmean(neighbors, axis=0)
    np.testing.assert_allclose(heights[~is_valid], means[~is_valid], atol=1e-9)


@pytest.mark.parametrize("cell_size", [0.01, 0.05, 0.1, 0.3])
def test_grid_covers_the_corners_of_its_box(cell_size: float) -> None:
    # Coordinates written with two decimals, whose cells round either way.
    rng = np.random.default_rng(7)
    corners = np.round(rng.integers(-(10**6), 10**6, (500, 2)) * cell_size, 2)
    sizes = np.round(rng.integers(0, 50, (500, 2)) * cell_size, 2)
    boxes = np.asarray(
        np.round(np.stack([corners, corners + sizes], axis=1), 2), dtype=np.float64
    )
    for index in range(len(boxes)):
        box = boxes[index : index + 1].reshape(2, 2)
        grid = RasterGrid.covering(box[0, :], box[1, :], cell_size)
        cells = np.floor(grid.to_cells(box))
        assert np.all(cells >= 0)
        assert np.all(cells < [grid.width, grid.height])
    with pytest.raises(ValueError, match="cell size"):
        _ = RasterGrid.covering(np.zeros(2), np.ones(2), 0.0)


def test_mesh_chunks_cut_large_faces(monkeypatch: pytest.MonkeyPatch) -> None:
    sizes: list[int] = []
    nonzero = torch.nonzero

    def recorded(is_inside: torch.Tensor) -> torch.Tensor:
        sizes.append(len(is_inside))
        return nonzero(is_inside)

    monkeypatch.setattr(torch, "nonzero", recorded)
    vertices = np.array(
        [[1000.0, 2000.0, 1.0], [1080.0, 2000.0, 2.0], [1000.0, 1940.0, 3.0]]
    )
    faces = np.array([[0, 1, 2]])
    raster = MeshGridder(Device.CPU, chunk_size=100).grid(vertices, faces, GRID)
    assert np.all(raster.is_valid)
    assert sizes == [100] * 12


def test_gridders_refuse_malformed_points_and_meshes() -> None:
    for points in (np.zeros((3, 2)), np.full((1, 3), np.nan)):
        with pytest.raises(ValueError, match="Invalid points"):
            _ = PointGridder().grid(points, GRID)
        with pytest.raises(ValueError, match="Invalid vertices"):
            _ = MeshGridder(Device.CPU).grid(points, np.zeros((0, 3), np.int64), GRID)
    vertices = np.zeros((3, 3))
    for faces in (np.array([[0, 1]]), np.array([[0, 1, 3]]), np.array([[0, 1, -1]])):
        with pytest.raises(ValueError, match="Invalid faces"):
            _ = MeshGridder(Device.CPU).grid(vertices, faces, GRID)
    empty = MeshGridder(Device.CPU).grid(vertices, np.zeros((0, 3), np.int64), GRID)
    assert empty.values.shape == GRID.shape
    assert not np.any(empty.is_valid)


def test_only_holes_up_to_the_largest_area_are_filled() -> None:
    is_valid = np.ones(GRID.shape, np.bool_)
    is_valid[5, 5:8] = False
    is_valid[10:12, 10:12] = False
    # Cells that touch only at a corner are two holes.
    is_valid[20, 20] = is_valid[21, 21] = False
    values = np.ones(GRID.shape)
    for filler in (
        NearestHoleFiller(HoleSelector(max_area=3)),
        LaplaceHoleFiller(HoleSelector(max_area=3)),
    ):
        filled = filler.fill(Raster(GRID, values, is_valid))
        assert np.all(filled.is_valid[5, 5:8])
        assert not np.any(filled.is_valid[10:12, 10:12])
    single = HoleSelector(max_area=1).holes(is_valid)
    assert np.count_nonzero(single) == 2


def test_surfaces_without_holes_to_fill_are_copied() -> None:
    values = np.arange(GRID.cell_count, dtype=np.float64).reshape(GRID.shape)
    surface = Raster(GRID, values, np.ones(GRID.shape, np.bool_))
    filled = NearestHoleFiller().fill(surface)
    np.testing.assert_array_equal(filled.values, values)
    assert filled.values is not surface.values
    with pytest.raises(ValueError, match="one band"):
        _ = NearestHoleFiller().fill(
            Raster(GRID, np.zeros((*GRID.shape, 3)), surface.is_valid)
        )
    nothing = np.zeros(GRID.shape, np.bool_)
    empty = NearestHoleFiller(HoleSelector(is_border_filled=True)).fill(
        Raster(GRID, values, nothing)
    )
    assert not np.any(empty.is_valid)
