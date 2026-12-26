from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import Float64Array, Int64Array

from ..raster.raster import Raster
from ..raster.raster_grid import RasterGrid
from .cell_statistic import CellStatistic


@dataclass(frozen=True)
class PointGridder:
    """
    Elevation raster of a point cloud: a statistic of the heights in every cell.

    Every statistic is exact. The mean, minimum and maximum accumulate in one
    pass, O(N); the median sorts the points by height, then stably by cell, so
    the heights of every cell form one sorted run, with one sort of a combined
    integer key. Cells with fewer points than
    the minimum count stay invalid; points outside the grid are ignored.

    Parameters
    ----------
    statistic : CellStatistic, default CellStatistic.MEDIAN
        Height of a cell from its points.
    min_count : int, default 1
        Fewest points that make a cell valid.

    Raises
    ------
    ValueError
        If the minimum count is below one.
    """

    statistic: CellStatistic = CellStatistic.MEDIAN
    min_count: int = 1

    def __post_init__(self) -> None:
        """Validate the minimum count."""
        if self.min_count < 1:
            raise ValueError("Invalid minimum count: at least one.")

    def grid(self, points: Float64Array, grid: RasterGrid) -> Raster:
        """
        Return the elevation of every cell.

        Parameters
        ----------
        points : Float64Array
            Map x, y and height of every point, (N, 3).
        grid : RasterGrid
            The grid.

        Returns
        -------
        Raster
            Heights as float64, valid where enough points fall.

        Raises
        ------
        ValueError
            If the points are not (N, 3) or not finite.
        """
        points = np.asarray(points, dtype=np.float64)
        if points.ndim != 2 or np.size(points, 1) != 3:
            raise ValueError("Invalid points: shape (N, 3).")
        if not np.all(np.isfinite(points)):
            raise ValueError("Invalid points: they must be finite.")
        cells = np.floor(grid.to_cells(points[:, :2]))
        is_inside = np.logical_and(
            np.logical_and(cells[:, 0] >= 0, cells[:, 0] < grid.width),
            np.logical_and(cells[:, 1] >= 0, cells[:, 1] < grid.height),
        )
        inside = np.flatnonzero(is_inside)
        index = np.asarray(
            cells[:, 1][inside] * grid.width + cells[:, 0][inside], dtype=np.int64
        )
        heights = np.asarray(points[:, 2][inside], dtype=np.float64)
        counts = np.bincount(index, minlength=grid.cell_count)
        values: Float64Array
        match self.statistic:
            case CellStatistic.MINIMUM:
                values = np.full(grid.cell_count, np.inf)
                np.minimum.at(values, index, heights)
            case CellStatistic.MAXIMUM:
                values = np.full(grid.cell_count, -np.inf)
                np.maximum.at(values, index, heights)
            case CellStatistic.MEAN:
                sums = np.bincount(index, weights=heights, minlength=grid.cell_count)
                values = sums / np.maximum(counts, 1)
            case CellStatistic.MEDIAN:
                values = self._medians(index, heights, counts)
        is_valid = counts >= self.min_count
        values = np.where(is_valid, values, 0.0)
        return Raster(grid, values.reshape(grid.shape), is_valid.reshape(grid.shape))

    @staticmethod
    def _medians(
        index: Int64Array, heights: Float64Array, counts: Int64Array
    ) -> Float64Array:
        """Return the median height of every cell, zero where none falls."""
        count = len(heights)
        if len(counts) * max(count, 1) < _KEY_LIMIT:
            # One sort of the cell times N plus the height rank orders cells, then
            # heights within each cell.
            ranks = np.empty(count, dtype=np.int64)
            ranks[np.argsort(heights)] = np.arange(count, dtype=np.int64)
            sorted_heights = heights[np.argsort(index * count + ranks)]
        else:
            sorted_heights = heights[np.lexsort((heights, index))]
        cells = np.flatnonzero(counts)
        cell_counts = counts[cells]
        starts = np.cumsum(cell_counts) - cell_counts
        low = sorted_heights[starts + (cell_counts - 1) // 2]
        high = sorted_heights[starts + cell_counts // 2]
        values = np.zeros(len(counts), dtype=np.float64)
        values[cells] = 0.5 * (low + high)
        return values


_KEY_LIMIT = 1 << 63
"""Bound of the combined cell and rank keys, which are 64-bit integers."""
