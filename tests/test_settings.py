import math
from collections.abc import Callable

import pytest

from ortho_mosaic.dsm import HoleSelector, MeshGridder, PointGridder
from ortho_mosaic.dtm import CsfGroundFilter, PmfGroundFilter, SmrfGroundFilter
from ortho_mosaic.geotiff import GeoTiffWriter
from ortho_mosaic.ortho import FeatherBlender, MultibandBlender

ALLOWED: list[Callable[[], object]] = [
    lambda: HoleSelector(max_area=1),
    lambda: MeshGridder(chunk_size=1),
    lambda: PointGridder(min_count=1),
    lambda: CsfGroundFilter(rigidness=1, damping=0.0, classification_threshold=0.0),
    lambda: CsfGroundFilter(max_iterations=1, min_region_size=0),
    lambda: CsfGroundFilter(smooth_threshold=0.0, height_threshold=0.0),
    lambda: PmfGroundFilter(slope=0.0, initial_distance=0.0, max_distance=0.0),
    lambda: PmfGroundFilter(window=0.1, base=1.1),
    lambda: SmrfGroundFilter(slope=0.0, elevation_threshold=0.0, scaling_factor=0.0),
    lambda: SmrfGroundFilter(window=0.1),
    lambda: GeoTiffWriter(tile_size=16, compression_level=0, worker_count=1),
    lambda: GeoTiffWriter(compression_level=9),
    lambda: MultibandBlender(0),
]

REFUSED: list[Callable[[], object]] = [
    lambda: HoleSelector(max_area=0),
    lambda: MeshGridder(chunk_size=0),
    lambda: PointGridder(min_count=0),
    lambda: CsfGroundFilter(cloth_resolution=0.0),
    lambda: CsfGroundFilter(time_step=0.0),
    lambda: CsfGroundFilter(gravity=0.0),
    lambda: CsfGroundFilter(damping=1.0),
    lambda: CsfGroundFilter(damping=-0.1),
    lambda: CsfGroundFilter(classification_threshold=-0.1),
    lambda: CsfGroundFilter(max_iterations=0),
    lambda: CsfGroundFilter(smooth_threshold=-0.1),
    lambda: CsfGroundFilter(height_threshold=-0.1),
    lambda: CsfGroundFilter(min_region_size=-1),
    lambda: PmfGroundFilter(slope=-0.1),
    lambda: PmfGroundFilter(window=0.0),
    lambda: PmfGroundFilter(initial_distance=-0.1),
    lambda: PmfGroundFilter(initial_distance=3.0, max_distance=2.0),
    lambda: SmrfGroundFilter(window=0.0),
    lambda: SmrfGroundFilter(elevation_threshold=-0.1),
    lambda: SmrfGroundFilter(scaling_factor=-0.1),
    lambda: GeoTiffWriter(tile_size=0),
    lambda: GeoTiffWriter(compression_level=-1),
    lambda: GeoTiffWriter(compression_level=10),
    lambda: GeoTiffWriter(worker_count=0),
    lambda: FeatherBlender(0.0),
    lambda: FeatherBlender(math.inf),
    lambda: MultibandBlender(-1),
]


@pytest.mark.parametrize("build", ALLOWED)
def test_settings_at_the_ends_of_their_ranges_are_allowed(
    build: Callable[[], object],
) -> None:
    _ = build()


@pytest.mark.parametrize("build", REFUSED)
def test_settings_beyond_their_ranges_are_refused(
    build: Callable[[], object],
) -> None:
    with pytest.raises(ValueError, match="Invalid"):
        _ = build()
