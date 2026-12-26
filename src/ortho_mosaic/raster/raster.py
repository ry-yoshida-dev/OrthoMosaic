from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, NumericArray

from .raster_grid import RasterGrid


@dataclass(frozen=True, eq=False)
class Raster:
    """
    Values on the cells of a grid, with the cells that hold one.

    Parameters
    ----------
    grid : RasterGrid
        The grid.
    values : NumericArray
        Value of every cell, (H, W) or (H, W, C) for C bands.
    is_valid : BoolArray
        Whether each cell holds a value, (H, W). Values of invalid cells are
        unspecified.

    Raises
    ------
    ValueError
        If the shapes disagree with the grid.
    """

    grid: RasterGrid
    values: NumericArray
    is_valid: BoolArray

    def __post_init__(self) -> None:
        """Validate the shapes and store the mask."""
        values = np.asarray(self.values)
        if values.ndim not in (2, 3) or values.shape[:2] != self.grid.shape:
            raise ValueError("Invalid values: shape (H, W) or (H, W, C) of the grid.")
        is_valid = np.asarray(self.is_valid, dtype=np.bool_)
        if is_valid.shape != self.grid.shape:
            raise ValueError("Invalid mask: shape (H, W) of the grid.")
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "is_valid", is_valid)

    @property
    def band_count(self) -> int:
        """
        Return the number of bands.

        Returns
        -------
        int
            C, or 1 for a single band of shape (H, W).
        """
        values = np.asarray(self.values)
        return 1 if values.ndim == 2 else int(np.size(values, 2))
