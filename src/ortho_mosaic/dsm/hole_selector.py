from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import BoolArray
from scipy import ndimage


@dataclass(frozen=True)
class HoleSelector:
    """
    Select the holes of a raster to fill.

    A hole is a 4-connected region of invalid cells. Holes that touch the grid
    border usually lie outside the surveyed area rather than inside it, and holes
    beyond a size are better left empty than invented; holes with no valid
    neighbor have nothing to fill from.

    Parameters
    ----------
    is_border_filled : bool, default False
        Whether holes touching the grid border are filled.
    max_area : int or None, default None
        Largest hole, in cells, that is filled; None fills every size.

    Raises
    ------
    ValueError
        If the largest area is below one.
    """

    is_border_filled: bool = False
    max_area: int | None = None

    def __post_init__(self) -> None:
        """Validate the largest area."""
        if self.max_area is not None and self.max_area < 1:
            raise ValueError("Invalid largest area: at least one cell.")

    def holes(self, is_valid: BoolArray) -> BoolArray:
        """
        Return the cells to fill.

        Parameters
        ----------
        is_valid : BoolArray
            Whether each cell holds a value, (H, W).

        Returns
        -------
        BoolArray
            Cells of the selected holes, (H, W).
        """
        if not np.any(is_valid):
            return np.zeros(is_valid.shape, dtype=np.bool_)
        labels, count = ndimage.label(~is_valid)
        regions = np.asarray(labels, dtype=np.int64)
        is_kept = np.ones(count + 1, dtype=np.bool_)
        if not self.is_border_filled:
            border = np.concatenate(
                [regions[0], regions[-1], regions[:, 0], regions[:, -1]]
            )
            is_kept[border] = False
        if self.max_area is not None:
            areas = np.bincount(regions.ravel(), minlength=count + 1)
            is_kept[areas > self.max_area] = False
        is_kept[0] = False
        return is_kept[regions]
