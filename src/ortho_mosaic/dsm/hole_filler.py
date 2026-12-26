from __future__ import annotations

from abc import ABC, abstractmethod

from ..raster.raster import Raster


class HoleFiller(ABC):
    """Filling of the invalid cells of an elevation raster from the valid ones."""

    @abstractmethod
    def fill(self, raster: Raster) -> Raster:
        """
        Return the raster with its holes filled.

        Parameters
        ----------
        raster : Raster
            Single-band elevation raster.

        Returns
        -------
        Raster
            The raster, its filled cells valid; valid cells keep their values.

        Raises
        ------
        ValueError
            If the raster has more than one band.
        """
