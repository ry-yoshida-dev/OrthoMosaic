from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np
from array_type import Float64Array


@dataclass(frozen=True)
class GrayMorphology:
    """
    Exact grayscale erosion, dilation and opening by disks and squares.

    The minima over runs of 1, 2, 4, ... cells follow from one another by one
    elementwise minimum each, and the minimum over a line of any width is that of two
    overlapping runs, so it costs O(N log w). A square is two line passes; a disk of
    radius r is the minimum, over its 2r + 1 rows, of the line minima of the row's half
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
        height = len(values)
        if height == 0:
            return values.copy()
        result = np.full(values.shape, np.inf)
        # From the narrowest row of the disk to its middle.
        shifts = range(min(radius, height - 1), -1, -1)
        lines = self._line_minima(
            values, [math.isqrt(radius * radius - dy * dy) for dy in shifts]
        )
        for dy, line in zip(shifts, lines, strict=True):
            upper, lower = result[: height - dy], result[dy:]
            _ = np.minimum(upper, line[dy:], out=upper)
            _ = np.minimum(lower, line[: height - dy], out=lower)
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

    def _line_minimum(
        self, values: Float64Array, half_width: int, axis: int
    ) -> Float64Array:
        """Return the minimum over 2 half_width + 1 cells along an axis."""
        moved = np.moveaxis(values, axis, -1)
        return np.moveaxis(next(self._line_minima(moved, [half_width])), -1, axis)

    @staticmethod
    def _line_minima(
        values: Float64Array, half_widths: Sequence[int]
    ) -> Iterator[Float64Array]:
        """Yield the minimum over 2 w + 1 cells along the rows for ascending w."""
        length = int(np.size(values, 1))
        # A window wider than the row holds all of it.
        reach = min(half_widths[-1], length)
        # Entry i of the runs is the minimum of span padded cells from i on.
        runs = np.full((len(values), length + 2 * reach), np.inf)
        runs[:, reach : reach + length] = values
        span = 1
        line = values
        previous = 0
        for half_width in half_widths:
            width = min(half_width, reach)
            if width > previous:
                while 2 * span <= 2 * width + 1:
                    runs = np.minimum(runs[:, :-span], runs[:, span:])
                    span *= 2
                first = reach - width
                last = reach + width + 1 - span
                line = np.minimum(
                    runs[:, first : first + length], runs[:, last : last + length]
                )
                previous = width
            yield line
