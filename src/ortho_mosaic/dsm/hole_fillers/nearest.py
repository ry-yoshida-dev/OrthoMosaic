from __future__ import annotations

from dataclasses import dataclass, field
from typing import override

import numpy as np
from scipy import ndimage

from ...raster.raster import Raster
from ..hole_filler import HoleFiller
from ..hole_selection import HoleSelection


@dataclass(frozen=True)
class NearestHoleFiller(HoleFiller):
    """
    Filling of holes with the height of the nearest valid cell.

    The nearest cell comes from a Euclidean distance transform: the filling is
    terraced, but never interpolated across a step.

    Parameters
    ----------
    selection : HoleSelection, default HoleSelection()
        Which holes to fill.
    """

    selection: HoleSelection = field(default_factory=HoleSelection)

    @override
    def fill(self, raster: Raster) -> Raster:
        """
        Return the raster with its selected holes filled by the nearest values.

        See :meth:`HoleFiller.fill`.
        """
        if np.ndim(raster.values) != 2:
            raise ValueError("Invalid raster: one band of shape (H, W).")
        is_valid = raster.is_valid
        is_hole = self.selection.holes(is_valid)
        values = np.asarray(raster.values, dtype=np.float64).copy()
        if not np.any(is_hole):
            return Raster(raster.grid, values, is_valid.copy())
        _, nearest = ndimage.distance_transform_edt(~is_valid, return_indices=True)
        indices = np.asarray(nearest, dtype=np.int64)
        values[is_hole] = values[indices[0][is_hole], indices[1][is_hole]]
        return Raster(raster.grid, values, np.logical_or(is_valid, is_hole))
