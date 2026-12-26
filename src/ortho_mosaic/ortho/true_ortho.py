from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import Float64Array, Int64Array

from ..raster.raster import Raster


@dataclass(frozen=True, eq=False)
class TrueOrtho:
    """
    A true orthomosaic with the view chosen for every cell.

    Parameters
    ----------
    image : Raster
        RGB colors in [0, 1] as 32-bit floats, (H, W, 3), valid where a view sees
        the surface.
    labels : Int64Array
        View of every cell, (H, W); -1 where none is.
    gains : Float64Array
        Exposure gain of every view and channel, (V, 3).
    """

    image: Raster
    labels: Int64Array
    gains: Float64Array

    def to_uint8(self) -> Raster:
        """
        Return the image as 8-bit colors.

        Returns
        -------
        Raster
            Colors rounded to [0, 255], (H, W, 3), with the same validity.
        """
        values = np.rint(np.clip(np.asarray(self.image.values), 0.0, 1.0) * 255.0)
        return Raster(self.image.grid, values.astype(np.uint8), self.image.is_valid)
