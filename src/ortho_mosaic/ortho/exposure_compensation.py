from __future__ import annotations

from enum import StrEnum

from .exposure_compensator import ExposureCompensator
from .exposure_compensators.gain import GainCompensator
from .exposure_compensators.identity import IdentityExposureCompensator


class ExposureCompensation(StrEnum):
    """
    How the brightness of the views is evened out.

    Attributes
    ----------
    GAIN : str
        A gain per view and channel, of least squared mismatch in the overlaps.
    NONE : str
        The colors as photographed.
    """

    GAIN = "gain"
    NONE = "none"

    def build(self) -> ExposureCompensator:
        """
        Return the compensator with its default settings.

        Returns
        -------
        ExposureCompensator
            The compensator.
        """
        match self:
            case ExposureCompensation.GAIN:
                return GainCompensator()
            case ExposureCompensation.NONE:
                return IdentityExposureCompensator()
