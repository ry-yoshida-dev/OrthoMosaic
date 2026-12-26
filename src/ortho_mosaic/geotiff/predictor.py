from __future__ import annotations

from enum import StrEnum


class Predictor(StrEnum):
    """
    Prediction of every sample from its left neighbor before compression.

    Readers undo a prediction only for compressed tiles, so prediction needs
    compression.

    Attributes
    ----------
    AUTO : str
        Horizontal differencing for integers, floating-point prediction for floats,
        none without compression.
    HORIZONTAL : str
        Differences of integer samples along the row, TIFF code 2.
    FLOATING_POINT : str
        Bytes of floats split by significance, then differenced along the row,
        TIFF code 3 (Adobe Photoshop TIFF Technical Note 3).
    NONE : str
        No prediction, TIFF code 1.
    """

    AUTO = "auto"
    HORIZONTAL = "horizontal"
    FLOATING_POINT = "floating_point"
    NONE = "none"
