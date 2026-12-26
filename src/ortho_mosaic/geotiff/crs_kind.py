from __future__ import annotations

from enum import StrEnum


class CrsKind(StrEnum):
    """
    Kind of the horizontal coordinate reference system of a grid.

    Attributes
    ----------
    PROJECTED : str
        Projected CRS: map x and y in linear units (ProjectedCSTypeGeoKey).
    GEOGRAPHIC : str
        Geographic CRS: x longitude and y latitude in degrees (GeographicTypeGeoKey).
    """

    PROJECTED = "projected"
    GEOGRAPHIC = "geographic"
