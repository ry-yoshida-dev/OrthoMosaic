import numpy as np
import pytest
from scipy import ndimage

from ortho_mosaic import Device
from ortho_mosaic.dtm import (
    CsfGroundFilter,
    GrayMorphology,
    GroundFilter,
    GroundFiltering,
    PmfGroundFilter,
    SmrfGroundFilter,
    TerrainModeler,
)
from ortho_mosaic.raster import Raster, RasterGrid

from .terrain import SCENE_GRID, ground_height, scene_surface

FILTERS: list[GroundFilter] = [
    SmrfGroundFilter(),
    PmfGroundFilter(),
    CsfGroundFilter(device=Device.CPU),
]


@pytest.mark.parametrize("ground_filter", FILTERS, ids=["smrf", "pmf", "csf"])
def test_filters_separate_objects_from_ground(ground_filter: GroundFilter) -> None:
    surface, is_object = scene_surface()
    is_ground = ground_filter.classify(surface)
    object_recall = np.count_nonzero(~is_ground & is_object) / np.count_nonzero(
        is_object
    )
    ground_recall = np.count_nonzero(is_ground & ~is_object) / np.count_nonzero(
        ~is_object
    )
    assert object_recall > 0.97
    assert ground_recall > 0.97


@pytest.mark.parametrize("ground_filter", FILTERS, ids=["smrf", "pmf", "csf"])
def test_terrain_under_buildings(ground_filter: GroundFilter) -> None:
    surface, is_object = scene_surface()
    terrain = TerrainModeler(ground_filter).model(surface)
    assert np.all(terrain.is_valid)
    truth = ground_height(SCENE_GRID.cell_centers())
    error = np.abs(terrain.values - truth)
    assert np.max(error[~is_object]) < 0.6
    assert np.percentile(error[is_object], 95) < 1.0


def test_terrain_keeps_the_survey_footprint() -> None:
    surface, _ = scene_surface()
    is_valid = np.ones(SCENE_GRID.shape, np.bool_)
    is_valid[:, :20] = False
    is_valid[70:75, 60:65] = False
    terrain = TerrainModeler(GroundFiltering.PMF.build()).model(
        Raster(SCENE_GRID, surface.values, is_valid)
    )
    assert not np.any(terrain.is_valid[:, :20])
    assert np.all(terrain.is_valid[:, 20:])


def test_cloth_post_processing_keeps_hills_as_ground() -> None:
    # Hills 4 m high every 44 m: the stiff cloth spans them, as the reference
    # implementation's does, until the slope post-processing snaps it down.
    rows = np.arange(SCENE_GRID.height, dtype=np.float64)[:, None]
    hills = np.repeat(2.0 * np.sin(rows / 7.0), SCENE_GRID.width, axis=1)
    surface = Raster(SCENE_GRID, hills, np.ones(SCENE_GRID.shape, np.bool_))
    smoothed = CsfGroundFilter(device=Device.CPU).classify(surface)
    raw = CsfGroundFilter(device=Device.CPU, is_slope_smoothed=False).classify(surface)
    assert np.all(smoothed)
    assert np.mean(raw) < 0.5


def test_square_opening_matches_scipy() -> None:
    values = np.random.default_rng(3).random((37, 52))
    for half_width in (1, 3, 30):
        footprint = np.ones((2 * half_width + 1,) * 2, np.bool_)
        eroded = ndimage.grey_erosion(
            values, footprint=footprint, mode="constant", cval=np.inf
        )
        expected = ndimage.grey_dilation(
            eroded, footprint=footprint, mode="constant", cval=-np.inf
        )
        np.testing.assert_array_equal(
            GrayMorphology().open_square(values, half_width), expected
        )
    for radius in (1, 4, 25):
        offsets = np.arange(-radius, radius + 1)
        footprint = offsets[:, None] ** 2 + offsets[None, :] ** 2 <= radius * radius
        expected = ndimage.grey_erosion(
            values, footprint=footprint, mode="constant", cval=np.inf
        )
        np.testing.assert_array_equal(
            GrayMorphology().erode_disk(values, radius), expected
        )


def test_validation() -> None:
    with pytest.raises(ValueError, match="slope"):
        _ = SmrfGroundFilter(slope=-1.0)
    with pytest.raises(ValueError, match="base"):
        _ = PmfGroundFilter(base=1.0)
    with pytest.raises(ValueError, match="rigidness"):
        _ = CsfGroundFilter(rigidness=0)
    assert isinstance(GroundFiltering.CSF.build(), CsfGroundFilter)


@pytest.mark.parametrize("ground_filter", FILTERS, ids=["smrf", "pmf", "csf"])
@pytest.mark.parametrize("shape", [(0, 0), (0, 5), (1, 1), (1, 7), (7, 1), (2, 3)])
def test_filters_take_empty_and_narrow_rasters(
    ground_filter: GroundFilter, shape: tuple[int, int]
) -> None:
    grid = RasterGrid(0.0, 0.0, 1.0, shape[1], shape[0])
    surface = Raster(grid, np.full(shape, 5.0), np.ones(shape, np.bool_))
    assert np.all(ground_filter.classify(surface))
    np.testing.assert_allclose(TerrainModeler(ground_filter).model(surface).values, 5.0)


@pytest.mark.parametrize("window", [9.0, 15.0, 18.0])
def test_progressive_filter_reaches_its_window(window: float) -> None:
    # A building just narrower than the largest square, 2 window + 1 cells.
    grid = RasterGrid(0.0, 0.0, 1.0, 100, 90)
    heights = np.zeros(grid.shape)
    side = int(2 * window)
    heights[25 : 25 + side, 30 : 30 + side] = 6.0
    surface = Raster(grid, heights, np.ones(grid.shape, np.bool_))
    is_ground = PmfGroundFilter(window=window).classify(surface)
    np.testing.assert_array_equal(is_ground, np.equal(heights, 0.0))


@pytest.mark.parametrize(
    "limited",
    [
        CsfGroundFilter(device=Device.CPU, min_region_size=SCENE_GRID.cell_count * 2),
        CsfGroundFilter(device=Device.CPU, height_threshold=0.0),
        CsfGroundFilter(device=Device.CPU, smooth_threshold=0.0),
    ],
    ids=["region", "height", "smoothness"],
)
def test_cloth_post_processing_stays_within_its_limits(
    limited: CsfGroundFilter,
) -> None:
    rows = np.arange(SCENE_GRID.height, dtype=np.float64)[:, None]
    hills = np.repeat(2.0 * np.sin(rows / 7.0), SCENE_GRID.width, axis=1)
    surface = Raster(SCENE_GRID, hills, np.ones(SCENE_GRID.shape, np.bool_))
    raw = CsfGroundFilter(device=Device.CPU, is_slope_smoothed=False).classify(surface)
    np.testing.assert_array_equal(limited.classify(surface), raw)


@pytest.mark.parametrize("ground_filter", FILTERS, ids=["smrf", "pmf", "csf"])
def test_cells_without_heights_are_never_ground(ground_filter: GroundFilter) -> None:
    grid = RasterGrid(0.0, 30.0, 1.0, 30, 30)
    is_valid = np.ones(grid.shape, np.bool_)
    is_valid[10:13, 4:9] = False
    flat = Raster(grid, np.full(grid.shape, 12.0), is_valid)
    np.testing.assert_array_equal(ground_filter.classify(flat), is_valid)
