from __future__ import annotations

from enum import StrEnum


class OverviewResampling(StrEnum):
    """
    How each overview halves the resolution of the level below.

    Attributes
    ----------
    AVERAGE : str
        Mean of the valid cells of every 2 x 2 block.
    NEAREST : str
        The top left valid cell of every 2 x 2 block; keeps classes and exact values.
    """

    AVERAGE = "average"
    NEAREST = "nearest"
