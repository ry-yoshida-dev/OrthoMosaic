from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import Float64Array

from ..raster.raster import Raster
from ..raster.raster_grid import RasterGrid
from .cell_statistic import CellStatistic


@dataclass(frozen=True)
class PointGridder:
    """
    Elevation raster of a point cloud: a statistic of the heights in every cell.

    Points are grouped by the cell they fall in with one sort, so every statistic
    is exact and costs O(N log N). Cells with fewer points than the minimum count
    stay invalid; points outside the grid are ignored.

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
        # Sorted by cell, then height: each cell's heights are one sorted run.
        order = np.lexsort((heights, index))
        index, heights = index[order], heights[order]
        is_start = np.ones(len(index), dtype=np.bool_)
        is_start[1:] = np.not_equal(index[1:], index[:-1])
        starts = np.flatnonzero(is_start)
        counts = np.diff(np.append(starts, len(index)))
        cell_heights: Float64Array
        match self.statistic:
            case CellStatistic.MINIMUM:
                cell_heights = heights[starts]
            case CellStatistic.MAXIMUM:
                cell_heights = heights[starts + counts - 1]
            case CellStatistic.MEAN:
                cell_heights = (
                    np.add.reduceat(heights, starts) / counts
                    if len(starts)
                    else heights
                )
            case CellStatistic.MEDIAN:
                low = heights[starts + (counts - 1) // 2]
                high = heights[starts + counts // 2]
                cell_heights = 0.5 * (low + high)
        values = np.zeros(grid.cell_count, dtype=np.float64)
        is_valid = np.zeros(grid.cell_count, dtype=np.bool_)
        is_kept = counts >= self.min_count
        values[index[starts[is_kept]]] = cell_heights[is_kept]
        is_valid[index[starts[is_kept]]] = True
        return Raster(grid, values.reshape(grid.shape), is_valid.reshape(grid.shape))
