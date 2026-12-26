from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, Float64Array, Int64Array

from ..device import Device
from ..raster.raster import Raster
from .height_field import HeightField
from .surface_interpolation import SurfaceInterpolation


@dataclass(frozen=True, eq=False)
class OrthoSurface:
    """
    The surface under an orthomosaic: heights, slopes, and lines of sight.

    Parameters
    ----------
    surface : Raster
        Surface heights, single band.
    heights : Float64Array
        The heights as 64-bit floats, (H, W).
    gradient : Float64Array
        Height gradient along map x and y of every cell, (H * W, 2), by central
        differences, with invalid cells at the lowest height.
    field : HeightField
        Lines of sight over the surface.
    """

    surface: Raster
    heights: Float64Array
    gradient: Float64Array
    field: HeightField

    @classmethod
    def of(
        cls,
        surface: Raster,
        interpolation: SurfaceInterpolation,
        clearance: float,
        device: Device,
        chunk_size: int,
    ) -> OrthoSurface:
        """
        Return the surface of a raster.

        Parameters
        ----------
        surface : Raster
            Surface heights, single band.
        interpolation : SurfaceInterpolation
            The surface the heights stand for.
        clearance : float
            Height in cells by which the surface must rise above a line of sight
            to block it.
        device : Device
            Device of the lines of sight.
        chunk_size : int
            Lines of sight traced at once.

        Returns
        -------
        OrthoSurface
            The surface.

        Raises
        ------
        ValueError
            If the raster has several bands or no valid cell.
        """
        heights = np.asarray(surface.values, dtype=np.float64)
        if heights.ndim != 2:
            raise ValueError("Invalid surface: a single band.")
        height_field = HeightField(
            surface, interpolation, clearance, device, chunk_size
        )
        filled = np.where(surface.is_valid, heights, np.min(heights[surface.is_valid]))
        cell = surface.grid.cell_size
        along_rows = np.zeros_like(filled)
        along_columns = np.zeros_like(filled)
        if min(filled.shape) >= 2:
            # Odd reflection extrapolates linearly: one-sided differences at borders.
            padded = np.pad(filled, 1, mode="reflect", reflect_type="odd")
            along_rows = 0.5 * (padded[2:, 1:-1] - padded[:-2, 1:-1])
            along_columns = 0.5 * (padded[1:-1, 2:] - padded[1:-1, :-2])
        # Rows run south, so the northward slope is minus the slope down the rows.
        gradient = np.stack([along_columns / cell, -along_rows / cell], axis=2)
        return cls(surface, heights, gradient.reshape(-1, 2), height_field)

    @property
    def height(self) -> int:
        """Return the number of rows."""
        return self.surface.grid.height

    @property
    def width(self) -> int:
        """Return the number of columns."""
        return self.surface.grid.width

    @property
    def cell_size(self) -> float:
        """Return the side of a cell."""
        return self.surface.grid.cell_size

    @property
    def is_valid(self) -> BoolArray:
        """Return whether every cell has a height, (H, W)."""
        return self.surface.is_valid

    def node_axes(self, stride: int) -> tuple[Int64Array, Int64Array]:
        """Return the rows and columns of the label grid nodes."""
        rows = np.arange(0, self.height, stride, dtype=np.int64) + stride // 2
        columns = np.arange(0, self.width, stride, dtype=np.int64) + stride // 2
        return np.minimum(rows, self.height - 1), np.minimum(columns, self.width - 1)

    def points(self, cells: Int64Array) -> Float64Array:
        """Return the surface points at the centers of flat cell indices, (P, 3)."""
        grid = self.surface.grid
        rows, columns = np.divmod(cells, self.width)
        return np.stack(
            [
                grid.origin_x + (columns + 0.5) * grid.cell_size,
                grid.origin_y - (rows + 0.5) * grid.cell_size,
                self.heights.reshape(-1)[cells],
            ],
            axis=1,
        )

    def slopes(self, cells: Int64Array) -> Float64Array:
        """Return the height gradient along map x and y at flat cell indices, (P, 2)."""
        return self.gradient[cells]
