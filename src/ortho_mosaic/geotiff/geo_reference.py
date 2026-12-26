from __future__ import annotations

from dataclasses import dataclass

from .crs_kind import CrsKind


@dataclass(frozen=True)
class GeoReference:
    """
    Coordinate reference systems of a grid, by EPSG code.

    A CRS of GeoCoordinate gives its code as ``crs.epsg``.

    Parameters
    ----------
    epsg : int
        EPSG code of the horizontal CRS of the grid's map coordinates.
    kind : CrsKind, default CrsKind.PROJECTED
        Whether that CRS is projected or geographic.
    vertical_epsg : int or None, default None
        EPSG code of the vertical CRS of elevation values, such as 6695 for JGD2011
        heights; None leaves it undeclared.

    Raises
    ------
    ValueError
        If a code is outside 1 to 65534.
    """

    epsg: int
    kind: CrsKind = CrsKind.PROJECTED
    vertical_epsg: int | None = None

    def __post_init__(self) -> None:
        """Validate the codes, which GeoTIFF stores as 16-bit keys."""
        for code in (self.epsg, self.vertical_epsg):
            if code is not None and not 1 <= code <= 65534:
                raise ValueError("Invalid EPSG code: GeoTIFF keys hold 1 to 65534.")
