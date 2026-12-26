from __future__ import annotations

from enum import StrEnum

from .blender import Blender
from .blenders.feather import FeatherBlender
from .blenders.multiband import MultibandBlender
from .blenders.no_blending import NoBlending


class Blending(StrEnum):
    """
    How the views meet at the seams of the orthomosaic.

    Attributes
    ----------
    MULTIBAND : str
        Laplacian pyramid blending: sharp detail, smooth brightness.
    FEATHER : str
        A Gaussian cross-fade: simple, can blur detail near seams.
    NONE : str
        Sharp seams.
    """

    MULTIBAND = "multiband"
    FEATHER = "feather"
    NONE = "none"

    def build(self) -> Blender:
        """
        Return the blender with its default settings.

        Returns
        -------
        Blender
            The blender.
        """
        match self:
            case Blending.MULTIBAND:
                return MultibandBlender()
            case Blending.FEATHER:
                return FeatherBlender()
            case Blending.NONE:
                return NoBlending()
