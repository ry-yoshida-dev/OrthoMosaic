from __future__ import annotations

from enum import StrEnum

from .hole_filler import HoleFiller
from .hole_fillers.laplace import LaplaceHoleFiller
from .hole_fillers.nearest import NearestHoleFiller


class HoleFilling(StrEnum):
    """
    How holes of an elevation raster are filled.

    Attributes
    ----------
    LAPLACE : str
        Harmonic interpolation, :class:`LaplaceHoleFiller`.
    NEAREST : str
        Nearest valid height, :class:`NearestHoleFiller`.
    """

    LAPLACE = "laplace"
    NEAREST = "nearest"

    def build(self) -> HoleFiller:
        """
        Return the filler with its default settings.

        Returns
        -------
        HoleFiller
            The filler.
        """
        match self:
            case HoleFilling.LAPLACE:
                return LaplaceHoleFiller()
            case HoleFilling.NEAREST:
                return NearestHoleFiller()
