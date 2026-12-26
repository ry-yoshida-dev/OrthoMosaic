from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from array_type import Float64Array


@dataclass(frozen=True)
class GrayMorphology:
    """
    Exact grayscale erosion, dilation and opening by disks and squares.

    A line minimum of any width costs O(N) by the van Herk / Gil-Werman algorithm:
    block prefix and suffix minima. A square is two line passes; a disk of radius r
    is the minimum, over its 2r + 1 rows, of the line minima of the row's half
    width shifted to that row, so it costs O(r N) instead of O(r^2 N). Cells beyond
    the raster are ignored, as if they held +infinity for erosion and -infinity for
    dilation.
    """

    def erode_disk(self, values: Float64Array, radius: int) -> Float64Array:
        """
        Return the minimum over the disk of a radius around every cell.

        Parameters
        ----------
        values : Float64Array
            Raster values, (H, W).
        radius : int
            Disk radius in cells; the disk holds the cells whose centers lie within
            it.

        Returns
        -------
        Float64Array
            Eroded values, (H, W).
        """
        if radius <= 0:
            return values.copy()
        half_widths = [
            math.isqrt(radius * radius - dy * dy) for dy in range(radius + 1)
        ]
        lines = {
            width: self._line_minimum(values, width, axis=1)
            for width in set(half_widths)
        }
        result = lines[half_widths[0]].copy()
        height = len(values)
        for dy in range(1, radius + 1):
            line = lines[half_widths[dy]]
            if dy >= height:
                break
            _ = np.minimum(result[:-dy], line[dy:], out=result[:-dy])
            _ = np.minimum(result[dy:], line[:-dy], out=result[dy:])
        return result

    def dilate_disk(self, values: Float64Array, radius: int) -> Float64Array:
        """
        Return the maximum over the disk of a radius around every cell.

        Parameters
        ----------
        values : Float64Array
            Raster values, (H, W).
        radius : int
            Disk radius in cells.

        Returns
        -------
        Float64Array
            Dilated values, (H, W).
        """
        return -self.erode_disk(-values, radius)

    def open_disk(self, values: Float64Array, radius: int) -> Float64Array:
        """
        Return the opening by a disk: erosion, then dilation.

        Parameters
        ----------
        values : Float64Array
            Raster values, (H, W).
        radius : int
            Disk radius in cells.

        Returns
        -------
        Float64Array
            Opened values, (H, W): no higher than the input, with every bump
            narrower than the disk removed.
        """
        return self.dilate_disk(self.erode_disk(values, radius), radius)

    def open_square(self, values: Float64Array, half_width: int) -> Float64Array:
        """
        Return the opening by a square of side 2 half_width + 1.

        Parameters
        ----------
        values : Float64Array
            Raster values, (H, W).
        half_width : int
            Cells on each side of the center.

        Returns
        -------
        Float64Array
            Opened values, (H, W).
        """
        eroded = self._line_minimum(
            self._line_minimum(values, half_width, 0), half_width, 1
        )
        negated = -eroded
        return -self._line_minimum(
            self._line_minimum(negated, half_width, 0), half_width, 1
        )

    @staticmethod
    def _line_minimum(values: Float64Array, half_width: int, axis: int) -> Float64Array:
        """Return the minimum over 2 half_width + 1 cells along an axis."""
        if half_width <= 0:
            return values.copy()
        moved = np.moveaxis(values, axis, -1)
        length = int(np.size(moved, -1))
        window = 2 * half_width + 1
        blocks = -(-(length + 2 * half_width) // window)
        rows = len(moved)
        padded = np.full((rows, blocks * window), np.inf)
        padded[:, half_width : half_width + length] = moved
        shaped = padded.reshape(rows, blocks, window)
        prefix = np.minimum.accumulate(shaped, axis=-1).reshape(padded.shape)
        suffix = np.flip(
            np.minimum.accumulate(np.flip(shaped, axis=-1), axis=-1), axis=-1
        ).reshape(padded.shape)
        # The window starting at i spans the suffix of its block and a prefix of the next.
        result = np.minimum(
            suffix[..., :length], prefix[..., window - 1 : window - 1 + length]
        )
        return np.moveaxis(result, -1, axis)
