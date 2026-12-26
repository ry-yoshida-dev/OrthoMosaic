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
from ortho_mosaic.raster import Raster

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
