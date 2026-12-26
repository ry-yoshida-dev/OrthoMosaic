from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from array_type import BoolArray, Float64Array

from ..dsm.hole_fillers.laplace import LaplaceHoleFiller
from ..dsm.hole_selection import HoleSelection
from ..raster.raster import Raster


class GroundFilter(ABC):
    """Classification of the cells of a surface raster into ground and objects."""

    @abstractmethod
    def classify(self, surface: Raster) -> BoolArray:
        """
        Return which cells are bare ground.

        Parameters
        ----------
        surface : Raster
            Single-band surface heights, such as the lowest point of every cell.

        Returns
        -------
        BoolArray
            Ground cells, (H, W), all valid in the surface.

        Raises
        ------
        ValueError
            If the raster has more than one band.
        """

    @staticmethod
    def filled_heights(surface: Raster) -> Float64Array:
        """
        Return the surface heights with every hole filled harmonically.

        Parameters
        ----------
        surface : Raster
            Single-band surface heights.

        Returns
        -------
        Float64Array
            Heights everywhere, (H, W); all zero if no cell is valid.

        Raises
        ------
        ValueError
            If the raster has more than one band.
        """
        filled = LaplaceHoleFiller(HoleSelection(is_border_filled=True)).fill(surface)
        return np.where(
            filled.is_valid, np.asarray(filled.values, dtype=np.float64), 0.0
        )
