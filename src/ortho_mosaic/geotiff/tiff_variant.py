from __future__ import annotations

from enum import StrEnum


class TiffVariant(StrEnum):
    """
    Offset width of the file.

    Attributes
    ----------
    AUTO : str
        BigTIFF when the uncompressed image could pass 4 GiB, classic TIFF otherwise.
    CLASSIC : str
        Classic TIFF, 32-bit offsets, up to 4 GiB.
    BIG : str
        BigTIFF, 64-bit offsets.
    """

    AUTO = "auto"
    CLASSIC = "classic"
    BIG = "big"
