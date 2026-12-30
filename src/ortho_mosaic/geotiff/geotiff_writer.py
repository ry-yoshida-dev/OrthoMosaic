from __future__ import annotations

import math
import os
import struct
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import numpy as np
from array_type import BoolArray

from ..raster.raster import Raster
from ..raster.raster_grid import RasterGrid
from .compression import Compression
from .crs_kind import CrsKind
from .grid_crs import GridCrs
from .nodata_encoding import NoDataEncoding
from .overview_resampling import OverviewResampling
from .predictor import Predictor
from .tiff_directory import TiffDirectory
from .tiff_entry import TiffEntry
from .tiff_variant import TiffVariant

_CLASSIC_LIMIT = 2**32 - 1
"""Largest offset of a classic TIFF."""

_SUPPORTED = (
    np.dtype(np.uint8),
    np.dtype(np.uint16),
    np.dtype(np.int16),
    np.dtype(np.uint32),
    np.dtype(np.int32),
    np.dtype(np.float32),
    np.dtype(np.float64),
)

_ALPHA_TYPES = (np.dtype(np.uint8), np.dtype(np.uint16))
"""Data types whose alpha band GDAL takes as the mask."""

_QUARTERS = ((0, 0), (0, 1), (1, 0), (1, 1))
"""Row and column offsets of the cells of a 2 x 2 block, in row-major order."""


@dataclass(frozen=True)
class GeoTiffWriter:
    """
    Writer of rasters as tiled, compressed Cloud Optimized GeoTIFF.

    Bands are interleaved per pixel in square tiles. Overviews halve the resolution
    until the image fits one tile. Following the Cloud Optimized GeoTIFF layout,
    every directory precedes the tile data and the tiles of the coarsest overview
    come first, so a reader fetches a view of any scale with a few range requests.
    The grid goes into the GeoTIFF tie point and pixel scale, pixel is area, with
    the CRS as EPSG codes. Tiles are compressed on several threads, a batch at a
    time, so memory stays bounded by the image and the batch.

    Parameters
    ----------
    tile_size : int, default 512
        Side of a tile in pixels, a multiple of 16.
    compression : Compression, default Compression.DEFLATE
        Tile compression.
    compression_level : int, default 6
        Compression level, 0 to 9.
    predictor : Predictor, default Predictor.AUTO
        Prediction before compression.
    overview_resampling : OverviewResampling, default OverviewResampling.AVERAGE
        How overviews are computed.
    is_overviewed : bool, default True
        Whether to write overviews.
    variant : TiffVariant, default TiffVariant.AUTO
        Classic TIFF or BigTIFF.
    worker_count : int or None, default None
        Compression threads; None uses the CPU count.

    Raises
    ------
    ValueError
        If a setting is out of range.
    """

    tile_size: int = 512
    compression: Compression = Compression.DEFLATE
    compression_level: int = 6
    predictor: Predictor = Predictor.AUTO
    overview_resampling: OverviewResampling = OverviewResampling.AVERAGE
    is_overviewed: bool = True
    variant: TiffVariant = TiffVariant.AUTO
    worker_count: int | None = None

    def __post_init__(self) -> None:
        """Validate the settings."""
        if self.tile_size < 16 or self.tile_size % 16 != 0:
            raise ValueError("Invalid tile size: a positive multiple of 16.")
        if not 0 <= self.compression_level <= 9:
            raise ValueError("Invalid compression level: 0 to 9.")
        if self.worker_count is not None and self.worker_count < 1:
            raise ValueError("Invalid worker count: at least one.")

    def write(
        self,
        path: str | Path,
        raster: Raster,
        crs: GridCrs | None = None,
        encoding: NoDataEncoding = NoDataEncoding.VALUE,
        nodata: float | None = None,
    ) -> None:
        """
        Write a raster.

        Parameters
        ----------
        path : str or Path
            Output file.
        raster : Raster
            The raster; its values must be 8, 16 or 32-bit integers or 32 or
            64-bit floats.
        crs : GridCrs or None, default None
            CRS of the grid; None writes the grid without a CRS.
        encoding : NoDataEncoding, default NoDataEncoding.VALUE
            How invalid cells are marked.
        nodata : float or None, default None
            The reserved value of NoDataEncoding.VALUE; None means NaN, which only
            float rasters can hold.

        Raises
        ------
        ValueError
            If the raster is empty, the data type is not supported, the nodata
            value does not fit the data type, an alpha band is asked of a type
            other than 8 or 16-bit unsigned, the predictor does not suit the type,
            or a classic TIFF would pass 4 GiB.
        """
        values = np.asarray(raster.values)
        dtype = values.dtype
        if dtype not in _SUPPORTED:
            raise ValueError(f"Invalid data type: {dtype} is not supported.")
        if values.size == 0:
            raise ValueError("Invalid raster: a TIFF image holds at least one cell.")
        if encoding == NoDataEncoding.ALPHA and dtype not in _ALPHA_TYPES:
            raise ValueError(
                f"Invalid encoding: GDAL ignores the alpha of {dtype}; use VALUE."
            )
        bands = values.reshape(*raster.grid.shape, -1).astype(
            dtype.newbyteorder("<"), copy=False
        )
        fill = self._fill_value(dtype, encoding, nodata)
        predictor = self._predictor(dtype)
        levels = self._levels(bands, raster.is_valid)
        sample_count = int(np.size(bands, 2)) + (encoding == NoDataEncoding.ALPHA)
        is_big = self._is_big(levels, sample_count, dtype)
        is_alpha = encoding == NoDataEncoding.ALPHA
        counts = [
            self._tile_count(len(level[0]), int(np.size(level[0], 1)))
            for level in levels
        ]

        def directory(
            level: int, offsets: list[int], byte_counts: list[int]
        ) -> TiffDirectory:
            """Return the directory of a level."""
            data, _ = levels[level]
            return self._directory(
                level,
                int(np.size(data, 1)),
                len(data),
                int(np.size(data, 2)),
                dtype,
                is_alpha,
                predictor,
                offsets,
                byte_counts,
                is_big,
                raster.grid if level == 0 else None,
                crs,
                fill if encoding == NoDataEncoding.VALUE else None,
            )

        placeholders = [
            directory(level, [0] * count, [0] * count)
            for level, count in enumerate(counts)
        ]
        header_size = 16 if is_big else 8
        positions: list[int] = []
        position = header_size
        for placeholder in placeholders:
            positions.append(position)
            position += placeholder.size(is_big)
        offsets: list[list[int]] = [[] for _ in levels]
        byte_counts: list[list[int]] = [[] for _ in levels]
        with Path(path).open("wb") as file:
            _ = file.write(b"\0" * position)
            for level in reversed(range(len(levels))):
                data, mask = levels[level]
                for tile in self._compressed_tiles(
                    data, mask, is_alpha, fill, predictor
                ):
                    offsets[level].append(file.tell())
                    byte_counts[level].append(len(tile))
                    _ = file.write(tile)
            if not is_big and file.tell() > _CLASSIC_LIMIT:
                raise ValueError("Invalid variant: the file passes 4 GiB; use BigTIFF.")
            _ = file.seek(0)
            self._write_header(file, is_big, header_size)
            for level in range(len(levels)):
                next_position = positions[level + 1] if level + 1 < len(levels) else 0
                encoded = directory(level, offsets[level], byte_counts[level]).encode(
                    positions[level], is_big, next_position
                )
                _ = file.seek(positions[level])
                _ = file.write(encoded)

    @staticmethod
    def _write_header(file: BinaryIO, is_big: bool, first: int) -> None:
        """Write the little-endian header pointing at the first directory."""
        if is_big:
            _ = file.write(b"II" + struct.pack("<HHHQ", 43, 8, 0, first))
        else:
            _ = file.write(b"II" + struct.pack("<HI", 42, first))

    @staticmethod
    def _fill_value(
        dtype: np.dtype, encoding: NoDataEncoding, nodata: float | None
    ) -> float | None:
        """Return the value written into invalid cells, if any."""
        if encoding != NoDataEncoding.VALUE:
            return None
        is_float = np.issubdtype(dtype, np.floating)
        if nodata is None:
            if not is_float:
                raise ValueError("Invalid nodata: integer rasters need a nodata value.")
            return math.nan
        if is_float:
            with np.errstate(over="ignore"):
                stored = np.full(1, nodata, dtype=np.float64).astype(dtype)
            is_held = bool(np.all(np.isfinite(stored))) or not math.isfinite(nodata)
        else:
            limits = np.iinfo(dtype)
            is_held = float(nodata).is_integer() and limits.min <= nodata <= limits.max
        if not is_held:
            raise ValueError(f"Invalid nodata: {nodata} does not fit {dtype}.")
        return float(nodata)

    def _predictor(self, dtype: np.dtype) -> Predictor:
        """Return the predictor to apply to a data type."""
        is_float = np.issubdtype(dtype, np.floating)
        is_compressed = self.compression != Compression.NONE
        match self.predictor:
            case Predictor.AUTO if not is_compressed:
                return Predictor.NONE
            case Predictor.HORIZONTAL | Predictor.FLOATING_POINT if not is_compressed:
                raise ValueError("Invalid predictor: it needs compression.")
            case Predictor.AUTO:
                return Predictor.FLOATING_POINT if is_float else Predictor.HORIZONTAL
            case Predictor.HORIZONTAL if is_float:
                raise ValueError("Invalid predictor: horizontal suits integers only.")
            case Predictor.FLOATING_POINT if not is_float:
                raise ValueError("Invalid predictor: floating point suits floats only.")
            case _:
                return self.predictor

    def _levels(
        self, bands: np.ndarray, mask: BoolArray
    ) -> list[tuple[np.ndarray, BoolArray]]:
        """Return the full image and its overviews, each with its valid cells."""
        levels = [(bands, mask)]
        while (
            self.is_overviewed
            and max(len(levels[-1][0]), int(np.size(levels[-1][0], 1))) > self.tile_size
        ):
            data, valid = levels[-1]
            levels.append(self._halved(data, valid))
        return levels

    def _halved(
        self, data: np.ndarray, valid: BoolArray
    ) -> tuple[np.ndarray, BoolArray]:
        """
        Return the level of half resolution, ceiling dimensions.

        The four cells of every block are the four strided quarters of the level,
        accumulated in place, so the work arrays are a quarter of the level.
        """
        height, width = len(data), int(np.size(data, 1))
        half_height, half_width = -(-height // 2), -(-width // 2)
        bands = int(np.size(data, 2))
        counts = np.zeros((half_height, half_width), dtype=np.int64)
        is_float = np.issubdtype(data.dtype, np.floating)
        match self.overview_resampling:
            case OverviewResampling.AVERAGE:
                # Floats sum in 64 bits; integer sums are exact, and twice the sum
                # of four 16-bit values plus four still fits 32 bits.
                accumulator = (
                    np.float64
                    if is_float
                    else np.int32
                    if data.dtype.itemsize <= 2
                    else np.int64
                )
                sums = np.zeros((half_height, half_width, bands), dtype=accumulator)
                for row, column in _QUARTERS:
                    quarter = data[row::2, column::2]
                    is_counted = valid[row::2, column::2]
                    rows, columns = len(quarter), int(np.size(quarter, 1))
                    # Invalid cells may hold NaN, which a zero weight would not cancel.
                    sums[:rows, :columns] += np.where(is_counted[..., None], quarter, 0)
                    counts[:rows, :columns] += is_counted
                divisor = np.maximum(counts, 1)[..., None]
                if is_float:
                    sums /= divisor
                else:
                    # Round half away from zero, exactly and in place, in integers.
                    is_negative = sums < 0
                    _ = np.abs(sums, out=sums)
                    sums *= 2
                    sums += divisor
                    sums //= 2 * divisor
                    _ = np.negative(sums, out=sums, where=is_negative)
                result = sums.astype(data.dtype)
            case OverviewResampling.NEAREST:
                result = np.zeros((half_height, half_width, bands), dtype=data.dtype)
                for row, column in _QUARTERS:
                    quarter = data[row::2, column::2]
                    is_counted = valid[row::2, column::2]
                    rows, columns = len(quarter), int(np.size(quarter, 1))
                    # The first valid cell of the block, in row-major order.
                    is_taken = np.logical_and(
                        is_counted, np.equal(counts[:rows, :columns], 0)
                    )
                    result[:rows, :columns][is_taken] = quarter[is_taken]
                    counts[:rows, :columns] += is_counted
        return result, counts > 0

    def _is_big(
        self, levels: list[tuple[np.ndarray, BoolArray]], samples: int, dtype: np.dtype
    ) -> bool:
        """Return whether to write BigTIFF."""
        match self.variant:
            case TiffVariant.BIG:
                return True
            case TiffVariant.CLASSIC:
                return False
            case TiffVariant.AUTO:
                tile_bytes = self.tile_size**2 * samples * dtype.itemsize
                tiles = sum(
                    self._tile_count(len(data), int(np.size(data, 1)))
                    for data, _ in levels
                )
                # Compression can grow incompressible data slightly; keep a margin.
                return 1.01 * tiles * tile_bytes + (1 << 20) > _CLASSIC_LIMIT

    def _tile_count(self, height: int, width: int) -> int:
        """Return the number of tiles of an image."""
        return -(-height // self.tile_size) * -(-width // self.tile_size)

    def _compressed_tiles(
        self,
        data: np.ndarray,
        valid: BoolArray,
        is_alpha: bool,
        fill: float | None,
        predictor: Predictor,
    ) -> Iterator[bytes]:
        """Yield the compressed tiles of a level in row-major order."""
        size = self.tile_size
        height, width = len(data), int(np.size(data, 1))
        corners = [
            (row, column)
            for row in range(0, height, size)
            for column in range(0, width, size)
        ]
        workers = self.worker_count or os.cpu_count() or 1
        batch = 4 * workers

        def encode(corner: tuple[int, int]) -> bytes:
            """Return the compressed bytes of the tile at a corner."""
            row, column = corner
            block = data[row : row + size, column : column + size]
            is_valid = valid[row : row + size, column : column + size]
            if fill is not None:
                block = np.where(is_valid[..., None], block, fill).astype(data.dtype)
            if is_alpha:
                alpha = is_valid
                maximum = (
                    np.iinfo(data.dtype).max
                    if np.issubdtype(data.dtype, np.integer)
                    else 1.0
                )
                block = np.concatenate(
                    [block, (alpha * maximum).astype(data.dtype)[..., None]], axis=2
                )
            tile = np.zeros((size, size, int(np.size(block, 2))), dtype=block.dtype)
            tile[: len(block), : int(np.size(block, 1))] = block
            return self.compression.compress(
                self._predicted(tile, predictor), self.compression_level
            )

        with ThreadPoolExecutor(max_workers=workers) as executor:
            for start in range(0, len(corners), batch):
                yield from executor.map(encode, corners[start : start + batch])

    @staticmethod
    def _predicted(tile: np.ndarray, predictor: Predictor) -> bytes:
        """Return the tile bytes after prediction."""
        match predictor:
            case Predictor.HORIZONTAL:
                differences = tile.copy()
                differences[:, 1:] -= tile[:, :-1]
                return differences.tobytes()
            case Predictor.FLOATING_POINT:
                rows = len(tile)
                samples = int(np.size(tile, 2))
                width = int(np.size(tile, 1))
                itemsize = tile.dtype.itemsize
                # Big-endian bytes of each row, grouped by significance.
                planes = (
                    tile.astype(tile.dtype.newbyteorder(">"))
                    .view(np.uint8)
                    .reshape(rows, width * samples, itemsize)
                    .transpose(0, 2, 1)
                    .reshape(rows, -1)
                )
                differences = planes.copy()
                differences[:, samples:] -= planes[:, :-samples]
                return differences.tobytes()
            case _:
                return tile.tobytes()

    def _directory(
        self,
        level: int,
        width: int,
        height: int,
        band_count: int,
        dtype: np.dtype,
        is_alpha: bool,
        predictor: Predictor,
        offsets: list[int],
        byte_counts: list[int],
        is_big: bool,
        grid: RasterGrid | None,
        crs: GridCrs | None,
        fill: float | None,
    ) -> TiffDirectory:
        """Return the directory of a level; the full level carries the georeference."""
        samples = band_count + is_alpha
        is_rgb = band_count == 3 and np.issubdtype(dtype, np.unsignedinteger)
        sample_format = (
            3
            if np.issubdtype(dtype, np.floating)
            else 2
            if np.issubdtype(dtype, np.signedinteger)
            else 1
        )
        extra = samples - (3 if is_rgb else 1)
        extra_kinds = [0] * extra
        if is_alpha:
            extra_kinds[-1] = 2
        predictor_code = {Predictor.HORIZONTAL: 2, Predictor.FLOATING_POINT: 3}.get(
            predictor, 1
        )
        location = TiffEntry.long8s if is_big else TiffEntry.longs
        entries = [
            TiffEntry.longs(254, [1 if level > 0 else 0]),
            TiffEntry.longs(256, [width]),
            TiffEntry.longs(257, [height]),
            TiffEntry.shorts(258, [dtype.itemsize * 8] * samples),
            TiffEntry.shorts(259, [self.compression.code]),
            TiffEntry.shorts(262, [2 if is_rgb else 1]),
            TiffEntry.shorts(277, [samples]),
            TiffEntry.shorts(284, [1]),
            TiffEntry.shorts(317, [predictor_code]),
            TiffEntry.shorts(322, [self.tile_size]),
            TiffEntry.shorts(323, [self.tile_size]),
            location(324, offsets),
            location(325, byte_counts),
            TiffEntry.shorts(339, [sample_format] * samples),
        ]
        if extra > 0:
            entries.append(TiffEntry.shorts(338, extra_kinds))
        if fill is not None:
            # Integers without a decimal point: some readers parse the tag as one.
            is_float = np.issubdtype(dtype, np.floating)
            entries.append(
                TiffEntry.ascii(42113, repr(fill) if is_float else str(int(fill)))
            )
        if grid is not None:
            entries += self._georeference(grid, crs)
        return TiffDirectory(tuple(entries))

    @staticmethod
    def _georeference(grid: RasterGrid, crs: GridCrs | None) -> list[TiffEntry]:
        """Return the GeoTIFF fields of a grid."""
        entries = [
            TiffEntry.doubles(33550, [grid.cell_size, grid.cell_size, 0.0]),
            TiffEntry.doubles(
                33922, [0.0, 0.0, 0.0, grid.origin_x, grid.origin_y, 0.0]
            ),
        ]
        # GTRasterTypeGeoKey: pixel is area.
        keys: list[tuple[int, int]] = [(1025, 1)]
        if crs is not None:
            is_projected = crs.kind == CrsKind.PROJECTED
            keys.append((1024, 1 if is_projected else 2))
            keys.append((3072 if is_projected else 2048, crs.epsg))
            if crs.vertical_epsg is not None:
                keys.append((4096, crs.vertical_epsg))
        keys.sort()
        directory = [1, 1, 0, len(keys)]
        for key, value in keys:
            directory += [key, 0, 1, value]
        entries.append(TiffEntry.shorts(34735, directory))
        return entries
