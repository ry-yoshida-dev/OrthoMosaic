from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from array_type import Float64Array


@dataclass(frozen=True)
class RasterGrid:
    """
    North-up grid of square cells in a map frame.

    Map coordinates are x east and y north. Rows run south from the top edge and
    columns east from the left edge; the center of cell (row, column) lies at
    (origin_x + (column + 0.5) * cell_size, origin_y - (row + 0.5) * cell_size).

    Parameters
    ----------
    origin_x : float
        Map x of the left edge.
    origin_y : float
        Map y of the top edge.
    cell_size : float
        Side of a cell in map units.
    width : int
        Number of columns.
    height : int
        Number of rows.

    Raises
    ------
    ValueError
        If the cell size is not positive and finite, the origin is not finite, or a
        dimension is negative.
    """

    origin_x: float
    origin_y: float
    cell_size: float
    width: int
    height: int

    def __post_init__(self) -> None:
        """Validate the grid."""
        if not (math.isfinite(self.cell_size) and self.cell_size > 0.0):
            raise ValueError("Invalid cell size: it must be positive and finite.")
        if not (math.isfinite(self.origin_x) and math.isfinite(self.origin_y)):
            raise ValueError("Invalid origin: it must be finite.")
        if self.width < 0 or self.height < 0:
            raise ValueError("Invalid dimensions: they must be nonnegative.")

    @classmethod
    def covering(
        cls, lower: Float64Array, upper: Float64Array, cell_size: float
    ) -> RasterGrid:
        """
        Return the grid aligned to multiples of the cell size that covers a box.

        Parameters
        ----------
        lower : Float64Array
            Smallest map x and y of the box, (2,).
        upper : Float64Array
            Largest map x and y of the box, (2,).
        cell_size : float
            Side of a cell.

        Returns
        -------
        RasterGrid
            The smallest aligned grid whose cells cover the box; a box edge on a
            multiple of the cell size still gets a cell beyond it. Every point of
            the box falls in a cell by :meth:`to_cells`, rounding included.

        Raises
        ------
        ValueError
            If the box is empty or not finite, or the cell size is not positive
            and finite.
        """
        if not (math.isfinite(cell_size) and cell_size > 0.0):
            raise ValueError("Invalid cell size: it must be positive and finite.")
        if not (np.all(np.isfinite(lower)) and np.all(np.isfinite(upper))):
            raise ValueError("Invalid box: it must be finite.")
        if np.any(upper < lower):
            raise ValueError("Invalid box: upper corner below lower corner.")
        left = math.floor(lower.item(0) / cell_size)
        right = math.floor(upper.item(0) / cell_size) + 1
        bottom = math.floor(lower.item(1) / cell_size)
        top = math.floor(upper.item(1) / cell_size) + 1
        # The rounding of the edges can put a corner of the box just outside.
        left -= lower.item(0) < left * cell_size
        top += upper.item(1) > top * cell_size
        right += (upper.item(0) - left * cell_size) / cell_size >= right - left
        bottom -= (top * cell_size - lower.item(1)) / cell_size >= top - bottom
        return cls(
            origin_x=left * cell_size,
            origin_y=top * cell_size,
            cell_size=cell_size,
            width=right - left,
            height=top - bottom,
        )

    @property
    def shape(self) -> tuple[int, int]:
        """
        Return the number of rows and columns.

        Returns
        -------
        tuple[int, int]
            (height, width).
        """
        return self.height, self.width

    @property
    def cell_count(self) -> int:
        """
        Return the number of cells.

        Returns
        -------
        int
            height * width.
        """
        return self.height * self.width

    @property
    def lower(self) -> Float64Array:
        """
        Return the map x and y of the lower left corner.

        Returns
        -------
        Float64Array
            (2,).
        """
        return np.array(
            [self.origin_x, self.origin_y - self.height * self.cell_size],
            dtype=np.float64,
        )

    @property
    def upper(self) -> Float64Array:
        """
        Return the map x and y of the upper right corner.

        Returns
        -------
        Float64Array
            (2,).
        """
        return np.array(
            [self.origin_x + self.width * self.cell_size, self.origin_y],
            dtype=np.float64,
        )

    def column_centers(self) -> Float64Array:
        """
        Return the map x of every column's centers.

        Returns
        -------
        Float64Array
            (W,).
        """
        return (
            self.origin_x
            + (np.arange(self.width, dtype=np.float64) + 0.5) * self.cell_size
        )

    def row_centers(self) -> Float64Array:
        """
        Return the map y of every row's centers.

        Returns
        -------
        Float64Array
            (H,), decreasing.
        """
        return (
            self.origin_y
            - (np.arange(self.height, dtype=np.float64) + 0.5) * self.cell_size
        )

    def cell_centers(self, rows: slice | None = None) -> Float64Array:
        """
        Return the map x and y of the cell centers of rows.

        Parameters
        ----------
        rows : slice or None, default None
            Rows to return; None returns all.

        Returns
        -------
        Float64Array
            Centers, (R, W, 2).
        """
        row_y = self.row_centers()[slice(None) if rows is None else rows]
        column_x = self.column_centers()
        return np.stack(
            np.broadcast_arrays(column_x[None, :], row_y[:, None]), axis=2
        ).astype(np.float64)

    def to_cells(self, points: Float64Array) -> Float64Array:
        """
        Return the continuous cell coordinates of map points.

        Parameters
        ----------
        points : Float64Array
            Map x and y, (N, 2).

        Returns
        -------
        Float64Array
            Column and row, (N, 2), in cell units from the top left corner: the
            center of cell (row, column) is at (column + 0.5, row + 0.5).
        """
        return np.stack(
            [
                (points[:, 0] - self.origin_x) / self.cell_size,
                (self.origin_y - points[:, 1]) / self.cell_size,
            ],
            axis=1,
        )

    def to_map(self, cells: Float64Array) -> Float64Array:
        """
        Return the map points of continuous cell coordinates.

        Parameters
        ----------
        cells : Float64Array
            Column and row, (N, 2), as :meth:`to_cells` returns them.

        Returns
        -------
        Float64Array
            Map x and y, (N, 2).
        """
        return np.stack(
            [
                self.origin_x + cells[:, 0] * self.cell_size,
                self.origin_y - cells[:, 1] * self.cell_size,
            ],
            axis=1,
        )

    def coarsened(self, factor: int) -> RasterGrid:
        """
        Return the grid of cells factor times larger with the same origin.

        Parameters
        ----------
        factor : int
            Cells per side of a coarse cell, at least one.

        Returns
        -------
        RasterGrid
            The coarse grid, which covers this one.

        Raises
        ------
        ValueError
            If the factor is below one.
        """
        if factor < 1:
            raise ValueError("Invalid factor: at least one.")
        return RasterGrid(
            origin_x=self.origin_x,
            origin_y=self.origin_y,
            cell_size=self.cell_size * factor,
            width=-(-self.width // factor),
            height=-(-self.height // factor),
        )
