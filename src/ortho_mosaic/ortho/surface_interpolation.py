from __future__ import annotations

from enum import StrEnum


class SurfaceInterpolation(StrEnum):
    """
    The surface a raster of heights stands for, between and around its samples.

    Attributes
    ----------
    NEAREST : str
        Every cell is a flat-topped column over its square, the value a cell
        statistic of points stands for: steps rise at cell borders, so obstacles
        hide everything behind their full footprint.
    BILINEAR : str
        Bilinear patches between the cell centers, the values of a mesh sampled at
        them: continuous, but steps become ramps one cell wide, and lines of sight
        may graze past the upper half of a wall.
    """

    NEAREST = "nearest"
    BILINEAR = "bilinear"
