from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, Float32Array


@dataclass(frozen=True, eq=False)
class ViewLayer:
    """
    The colors one view shows on a window of the orthomosaic grid.

    Parameters
    ----------
    view : int
        Index of the view, its label in the label map.
    top : int
        First row of the window in the grid.
    left : int
        First column of the window in the grid.
    colors : Float32Array
        RGB colors in [0, 1], (h, w, 3); unspecified where the view sees nothing.
    is_seen : BoolArray
        Whether the view sees each cell of the window, (h, w).

    Raises
    ------
    ValueError
        If the shapes disagree or the window starts before the grid.
    """

    view: int
    top: int
    left: int
    colors: Float32Array
    is_seen: BoolArray

    def __post_init__(self) -> None:
        """Validate the window."""
        colors = np.asarray(self.colors, dtype=np.float32)
        is_seen = np.asarray(self.is_seen, dtype=np.bool_)
        if colors.ndim != 3 or np.size(colors, 2) != 3:
            raise ValueError("Invalid colors: shape (h, w, 3).")
        if is_seen.shape != colors.shape[:2]:
            raise ValueError("Invalid mask: the shape (h, w) of the colors.")
        if self.top < 0 or self.left < 0:
            raise ValueError("Invalid window: it starts inside the grid.")
        object.__setattr__(self, "colors", colors)
        object.__setattr__(self, "is_seen", is_seen)

    @property
    def window(self) -> tuple[slice, slice]:
        """
        Return the rows and columns of the window in the grid.

        Returns
        -------
        tuple[slice, slice]
            Row and column slices.
        """
        height, width = len(self.is_seen), int(np.size(self.is_seen, 1))
        return slice(self.top, self.top + height), slice(self.left, self.left + width)
