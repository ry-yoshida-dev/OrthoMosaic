from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, Float64Array, Int64Array

from ..device import Device
from ..raster.raster import Raster
from .surface_interpolation import SurfaceInterpolation
from .surface_visibility_tester import SurfaceVisibilityTester


@dataclass(frozen=True, eq=False)
class OrthoSurface:
    """
    The surface under an orthomosaic: heights, slopes, and lines of sight.

    Parameters
    ----------
    surface : Raster
        Surface heights, single band.
    heights : Float64Array
        The heights as 64-bit floats, (H, W), invalid cells at the lowest height.
    visibility_tester : SurfaceVisibilityTester
        Lines of sight over the surface.
    """

    surface: Raster
    heights: Float64Array
    visibility_tester: SurfaceVisibilityTester

    @classmethod
    def from_raster(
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
        visibility_tester = SurfaceVisibilityTester(
            surface, interpolation, clearance, device, chunk_size
        )
        filled = np.where(surface.is_valid, heights, np.min(heights[surface.is_valid]))
        return cls(surface, filled, visibility_tester)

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
        """
        Return the height gradient along map x and y at flat cell indices, (P, 2).

        Along each axis, the smaller of the slopes to the two neighbors, zero where
        they have opposite signs, so the foot and the top of a wall keep the slope of
        the surface they belong to instead of the wall's. Neighbors beyond the grid
        or without a height do not count.
        """
        flat = self.heights.reshape(-1)
        is_valid = self.is_valid.reshape(-1)
        rows, columns = np.divmod(cells, self.width)
        result = np.zeros((len(cells), 2), dtype=np.float64)
        for axis, (index, count, stride) in enumerate(
            ((columns, self.width, 1), (rows, self.height, self.width))
        ):
            before = np.where(index > 0, cells - stride, cells)
            after = np.where(index < count - 1, cells + stride, cells)
            before = np.where(is_valid[before], before, cells)
            after = np.where(is_valid[after], after, cells)
            backward = flat[cells] - flat[before]
            forward = flat[after] - flat[cells]
            # A missing neighbor leaves the slope to the other one.
            backward = np.where(np.equal(before, cells), forward, backward)
            forward = np.where(np.equal(after, cells), backward, forward)
            smaller = np.where(np.abs(backward) < np.abs(forward), backward, forward)
            result[:, axis] = np.where(backward * forward > 0.0, smaller, 0.0)
        result /= self.cell_size
        # Rows run south, so the northward slope is minus the slope down the rows.
        result[:, 1] *= -1.0
        return result

    def cell_range(
        self, lower: Float64Array, upper: Float64Array
    ) -> tuple[slice[int, int, None], slice[int, int, None]]:
        """
        Return the rows and columns of the cells whose centers may lie in a box.

        Parameters
        ----------
        lower : Float64Array
            Smallest map x and y of the box, (2,).
        upper : Float64Array
            Largest map x and y of the box, (2,).

        Returns
        -------
        tuple[slice, slice]
            Row and column slices, one cell wider than the box on every side.
        """
        corners = self.surface.grid.to_cells(np.stack([lower, upper]))
        first = np.floor(np.min(corners, axis=0)).astype(np.int64) - 1
        last = np.ceil(np.max(corners, axis=0)).astype(np.int64) + 1
        return (
            slice(max(first.item(1), 0), min(last.item(1), self.height)),
            slice(max(first.item(0), 0), min(last.item(0), self.width)),
        )
