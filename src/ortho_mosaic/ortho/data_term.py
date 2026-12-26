from __future__ import annotations

from enum import StrEnum


class DataTerm(StrEnum):
    """
    How well a view shows a cell of the surface, the score view selection maximizes.

    Attributes
    ----------
    GROUND_RESOLUTION : str
        The area in pixels of the cell's patch of the surface tangent plane as the
        camera projects it: large for close views facing the surface, with any
        camera model.
    VERTICAL_ANGLE : str
        The cosine between the line of sight and the vertical: near-nadir views,
        the least leaning of facades, whatever the distance.
    NORMAL_ANGLE : str
        The cosine between the line of sight and the surface normal: views facing
        each slope, whatever the distance.
    """

    GROUND_RESOLUTION = "ground_resolution"
    VERTICAL_ANGLE = "vertical_angle"
    NORMAL_ANGLE = "normal_angle"
