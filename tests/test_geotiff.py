from pathlib import Path

import numpy as np
import pytest
import tifffile

from ortho_mosaic.geotiff import (
    Compression,
    CrsKind,
    GeoTiffWriter,
    GridCrs,
    NoDataEncoding,
    OverviewResampling,
    Predictor,
    TiffVariant,
)
from ortho_mosaic.raster import Raster, RasterGrid

GRID = RasterGrid(
    origin_x=-6000.0, origin_y=-35000.0, cell_size=0.5, width=700, height=530
)


def read(path: Path) -> tuple[list[np.ndarray], int, tuple[int, ...]]:
    """Return every level, the photometric interpretation and the extra samples."""
    with tifffile.TiffFile(path) as tiff:
        levels = [page.asarray() for page in tiff.pages]
        first = tiff.pages.first
        return (
            levels,
            int(first.photometric),
            tuple(int(kind) for kind in first.extrasamples),
        )


@pytest.mark.parametrize(
    "dtype", [np.uint8, np.uint16, np.int16, np.int32, np.float32, np.float64]
)
@pytest.mark.parametrize("compression", list(Compression))
def test_round_trip(
    tmp_path: Path, dtype: type[np.generic], compression: Compression
) -> None:
    rng = np.random.default_rng(0)
    values: np.ndarray = np.asarray(rng.random((530, 700, 3)) * 200, dtype=dtype)
    path = tmp_path / "image.tif"
    raster = Raster(GRID, values, np.ones(GRID.shape, np.bool_))
    GeoTiffWriter(tile_size=256, compression=compression).write(
        path, raster, encoding=NoDataEncoding.NONE
    )
    levels, _, _ = read(path)
    np.testing.assert_array_equal(levels[0], values)
    assert [level.shape[:2] for level in levels] == [(530, 700), (265, 350), (133, 175)]


def test_georeference_and_nodata(tmp_path: Path) -> None:
    values = np.arange(GRID.cell_count, dtype=np.float32).reshape(GRID.shape)
    is_valid = np.ones(GRID.shape, np.bool_)
    is_valid[:10] = False
    path = tmp_path / "dem.tif"
    GeoTiffWriter().write(
        path, Raster(GRID, values, is_valid), GridCrs(6677, vertical_epsg=6695)
    )
    with tifffile.TiffFile(path) as tiff:
        page = tiff.pages.first
        image = page.asarray()
        tags = page.tags
        scale = tags["ModelPixelScaleTag"].value
        tie_point = tags["ModelTiepointTag"].value
        nodata = tags["GDAL_NODATA"].value
        keys = tiff.geotiff_metadata
        assert page.predictor == 3
    assert np.all(np.isnan(image[:10]))
    np.testing.assert_array_equal(image[10:], values[10:])
    assert scale == (0.5, 0.5, 0.0)
    assert tie_point == (0.0, 0.0, 0.0, -6000.0, -35000.0, 0.0)
    assert nodata == "nan"
    assert keys is not None
    projected = keys["ProjectedCSTypeGeoKey"]
    vertical = keys["VerticalCSTypeGeoKey"]
    raster_type = keys["GTRasterTypeGeoKey"]
    assert projected == 6677
    assert vertical == 6695
    assert raster_type == 1


def test_alpha_band_and_overviews(tmp_path: Path) -> None:
    values = np.full((*GRID.shape, 3), 100, np.uint8)
    values[:, 350:] = 200
    is_valid = np.ones(GRID.shape, np.bool_)
    is_valid[:, :1] = False
    path = tmp_path / "ortho.tif"
    GeoTiffWriter(tile_size=128).write(
        path, Raster(GRID, values, is_valid), encoding=NoDataEncoding.ALPHA
    )
    levels, photometric, extra = read(path)
    assert levels[0].shape == (530, 700, 4)
    np.testing.assert_array_equal(levels[0][:, :1, 3], 0)
    np.testing.assert_array_equal(levels[0][:, 1:, 3], 255)
    assert [level.shape[:2] for level in levels] == [
        (530, 700),
        (265, 350),
        (133, 175),
        (67, 88),
    ]
    # Invalid cells do not darken the overview average.
    np.testing.assert_array_equal(levels[1][:, 0, :3], 100)
    assert photometric == 2
    assert extra == (2,)


def test_nearest_overviews_keep_values(tmp_path: Path) -> None:
    values = np.random.default_rng(1).integers(0, 5, GRID.shape).astype(np.uint8)
    path = tmp_path / "classes.tif"
    writer = GeoTiffWriter(
        tile_size=256, overview_resampling=OverviewResampling.NEAREST
    )
    writer.write(
        path,
        Raster(GRID, values, np.ones(GRID.shape, np.bool_)),
        encoding=NoDataEncoding.NONE,
    )
    levels, _, _ = read(path)
    np.testing.assert_array_equal(levels[1], values[::2, ::2])


def test_big_tiff_and_directories_first(tmp_path: Path) -> None:
    values = np.random.default_rng(2).random(GRID.shape).astype(np.float32)
    path = tmp_path / "big.tif"
    GeoTiffWriter(tile_size=256, variant=TiffVariant.BIG).write(
        path, Raster(GRID, values, np.ones(GRID.shape, np.bool_))
    )
    with tifffile.TiffFile(path) as tiff:
        assert tiff.is_bigtiff
        np.testing.assert_array_equal(tiff.pages[0].asarray(), values)
        pages = list(tiff.pages)
        first_tile = min(min(page.dataoffsets) for page in pages)
        assert all(page.offset < first_tile for page in pages)
        # The coarsest overview's tiles come first, the full resolution last.
        assert max(pages[1].dataoffsets) < min(pages[0].dataoffsets)


def test_validation(tmp_path: Path) -> None:
    raster = Raster(GRID, np.zeros(GRID.shape, np.uint8), np.ones(GRID.shape, np.bool_))
    with pytest.raises(ValueError, match="nodata"):
        GeoTiffWriter().write(tmp_path / "a.tif", raster)
    with pytest.raises(ValueError, match="does not fit"):
        GeoTiffWriter().write(tmp_path / "a.tif", raster, nodata=300.0)
    with pytest.raises(ValueError, match="integers only"):
        GeoTiffWriter(predictor=Predictor.HORIZONTAL).write(
            tmp_path / "a.tif",
            Raster(
                GRID, np.zeros(GRID.shape, np.float32), np.ones(GRID.shape, np.bool_)
            ),
        )
    with pytest.raises(ValueError, match="alpha"):
        GeoTiffWriter().write(
            tmp_path / "a.tif",
            Raster(
                GRID, np.zeros(GRID.shape, np.float32), np.ones(GRID.shape, np.bool_)
            ),
            encoding=NoDataEncoding.ALPHA,
        )
    with pytest.raises(ValueError, match="needs compression"):
        GeoTiffWriter(
            compression=Compression.NONE, predictor=Predictor.HORIZONTAL
        ).write(tmp_path / "a.tif", raster, encoding=NoDataEncoding.NONE)
    with pytest.raises(ValueError, match="multiple of 16"):
        _ = GeoTiffWriter(tile_size=100)
    with pytest.raises(ValueError, match="EPSG"):
        _ = GridCrs(70000)


@pytest.mark.parametrize(
    ("dtype", "nodata", "text"),
    [(np.uint8, 255.0, "255"), (np.int16, -9999.0, "-9999"), (np.int32, -1.0, "-1")],
)
def test_integer_nodata_has_no_decimal_point(
    tmp_path: Path, dtype: type[np.generic], nodata: float, text: str
) -> None:
    is_valid = np.ones(GRID.shape, np.bool_)
    is_valid[0] = False
    path = tmp_path / "classes.tif"
    values: np.ndarray = np.ones(GRID.shape, dtype=dtype)
    GeoTiffWriter().write(path, Raster(GRID, values, is_valid), nodata=nodata)
    with tifffile.TiffFile(path) as tiff:
        page = tiff.pages.first
        assert page.tags["GDAL_NODATA"].value == text
        assert page.nodata == nodata


def test_nodata_beyond_the_float_range_is_refused(tmp_path: Path) -> None:
    values = np.zeros(GRID.shape, np.float32)
    raster = Raster(GRID, values, np.ones(GRID.shape, np.bool_))
    with pytest.raises(ValueError, match="does not fit"):
        GeoTiffWriter().write(tmp_path / "a.tif", raster, nodata=1e300)
    # The lowest 32-bit float as it is usually printed, rounded away from zero.
    GeoTiffWriter().write(tmp_path / "a.tif", raster, nodata=-3.4028235e38)
    empty = RasterGrid(0.0, 0.0, 1.0, 0, 4)
    with pytest.raises(ValueError, match="at least one cell"):
        GeoTiffWriter().write(
            tmp_path / "b.tif",
            Raster(empty, np.zeros((4, 0)), np.zeros((4, 0), np.bool_)),
        )


def write_levels(path: Path, values: np.ndarray, is_valid: np.ndarray) -> np.ndarray:
    """Write a 32 x 32 raster in tiles of 16 and return its overview."""
    grid = RasterGrid(0.0, 0.0, 1.0, 32, 32)
    GeoTiffWriter(tile_size=16).write(
        path, Raster(grid, values, is_valid), nodata=-100.0
    )
    levels, _, _ = read(path)
    assert [level.shape for level in levels] == [(32, 32), (16, 16)]
    return levels[1]


def test_integer_overviews_round_half_away_from_zero(tmp_path: Path) -> None:
    values = np.zeros((32, 32), np.int16)
    is_valid = np.ones((32, 32), np.bool_)
    values[0:2, 0:2] = [[-1, -2], [-1, -2]]
    values[0:2, 2:4] = [[1, 2], [1, 2]]
    values[2:4, 0:2] = [[-1, -1], [-1, -2]]
    values[2:4, 2:4] = [[9, 4], [50, 5]]
    is_valid[2:4, 2] = False
    overview = write_levels(tmp_path / "a.tif", values, is_valid)
    np.testing.assert_array_equal(overview[:2, :2], [[-2, 2], [-1, 5]])


def test_nearest_overviews_take_the_first_valid_cell(tmp_path: Path) -> None:
    values = np.arange(32 * 32, dtype=np.uint32).reshape(32, 32)
    is_valid = np.ones((32, 32), np.bool_)
    is_valid[0, :2] = False
    is_valid[0:2, 2:4] = False
    path = tmp_path / "a.tif"
    GeoTiffWriter(tile_size=16, overview_resampling=OverviewResampling.NEAREST).write(
        path,
        Raster(RasterGrid(0.0, 0.0, 1.0, 32, 32), values, is_valid),
        nodata=9999.0,
    )
    levels, _, _ = read(path)
    assert levels[0].dtype == np.uint32
    np.testing.assert_array_equal(levels[1][0, :3], [32, 9999, 4])


def test_overviews_can_be_left_out_and_small_files_stay_classic(
    tmp_path: Path,
) -> None:
    path = tmp_path / "a.tif"
    raster = Raster(
        GRID, np.ones(GRID.shape, np.float32), np.ones(GRID.shape, np.bool_)
    )
    GeoTiffWriter(tile_size=16, is_overviewed=False, worker_count=1).write(path, raster)
    with tifffile.TiffFile(path) as tiff:
        assert len(tiff.pages) == 1
        assert not tiff.is_bigtiff


def test_types_and_predictors_that_do_not_fit_are_refused(tmp_path: Path) -> None:
    is_valid = np.ones(GRID.shape, np.bool_)
    path = tmp_path / "a.tif"
    with pytest.raises(ValueError, match="Invalid data type"):
        GeoTiffWriter().write(
            path, Raster(GRID, np.zeros(GRID.shape, np.int64), is_valid)
        )
    classes = Raster(GRID, np.full(GRID.shape, 7, np.uint8), is_valid)
    with pytest.raises(ValueError, match="floats only"):
        GeoTiffWriter(predictor=Predictor.FLOATING_POINT).write(
            path, classes, encoding=NoDataEncoding.NONE
        )
    GeoTiffWriter(predictor=Predictor.NONE).write(
        path, classes, encoding=NoDataEncoding.NONE
    )
    with tifffile.TiffFile(path) as tiff:
        assert tiff.pages.first.predictor == 1


@pytest.mark.parametrize(
    ("kind", "model", "code_key"),
    [(CrsKind.PROJECTED, 1, 3072), (CrsKind.GEOGRAPHIC, 2, 2048)],
)
def test_geographic_and_projected_systems_use_their_own_keys(
    tmp_path: Path, kind: CrsKind, model: int, code_key: int
) -> None:
    path = tmp_path / "grid.tif"
    raster = Raster(
        GRID, np.zeros(GRID.shape, np.float32), np.ones(GRID.shape, np.bool_)
    )
    GeoTiffWriter().write(path, raster, GridCrs(4326, kind))
    with tifffile.TiffFile(path) as tiff:
        directory = tuple(tiff.pages.first.tags[34735].value)
    # GTModelTypeGeoKey is 1024; every key has a location, a count, and a value.
    expected = (1, 1, 0, 3, 1024, 0, 1, model, 1025, 0, 1, 1, code_key, 0, 1, 4326)
    assert directory == expected
