from __future__ import annotations

from enum import StrEnum

from .ground_filter import GroundFilter
from .ground_filters.csf import CsfGroundFilter
from .ground_filters.pmf import PmfGroundFilter
from .ground_filters.smrf import SmrfGroundFilter


class GroundFiltering(StrEnum):
    """
    How bare ground is told from objects.

    Attributes
    ----------
    SMRF : str
        Simple morphological filter, :class:`SmrfGroundFilter`.
    CSF : str
        Cloth simulation filter, :class:`CsfGroundFilter`.
    PMF : str
        Progressive morphological filter, :class:`PmfGroundFilter`.
    """

    SMRF = "smrf"
    CSF = "csf"
    PMF = "pmf"

    def build(self) -> GroundFilter:
        """
        Return the filter with its default settings.

        Returns
        -------
        GroundFilter
            The filter.
        """
        match self:
            case GroundFiltering.SMRF:
                return SmrfGroundFilter()
            case GroundFiltering.CSF:
                return CsfGroundFilter()
            case GroundFiltering.PMF:
                return PmfGroundFilter()
