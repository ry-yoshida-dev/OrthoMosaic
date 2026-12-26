from __future__ import annotations

from enum import StrEnum


class NoDataEncoding(StrEnum):
    """
    How the cells without a value are marked in the file.

    Attributes
    ----------
    VALUE : str
        A reserved value in every band, declared by the GDAL_NODATA tag; suits
        elevation models.
    ALPHA : str
        An extra alpha band, the largest value where cells hold a value and zero
        elsewhere; suits images.
    NONE : str
        Not marked: invalid cells keep whatever value they hold.
    """

    VALUE = "value"
    ALPHA = "alpha"
    NONE = "none"
