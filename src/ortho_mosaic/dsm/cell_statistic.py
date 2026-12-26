from __future__ import annotations

from enum import StrEnum


class CellStatistic(StrEnum):
    """
    The height a cell takes from the points that fall in it.

    Attributes
    ----------
    MEDIAN : str
        Median height: robust to the stray points of dense matching.
    MAXIMUM : str
        Highest point: the top of every structure, and of every outlier.
    MEAN : str
        Mean height.
    MINIMUM : str
        Lowest point: a first guess of the ground.
    """

    MEDIAN = "median"
    MAXIMUM = "maximum"
    MEAN = "mean"
    MINIMUM = "minimum"
