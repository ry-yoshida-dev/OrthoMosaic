from __future__ import annotations

import lzma
import zlib
from enum import StrEnum


class Compression(StrEnum):
    """
    Lossless compression of the tiles.

    Attributes
    ----------
    DEFLATE : str
        Deflate (zlib), TIFF code 8: read by every GeoTIFF reader.
    LZMA : str
        LZMA, TIFF code 34925: smaller and slower, read by GDAL.
    NONE : str
        No compression, TIFF code 1.
    """

    DEFLATE = "deflate"
    LZMA = "lzma"
    NONE = "none"

    @property
    def code(self) -> int:
        """
        Return the TIFF compression code.

        Returns
        -------
        int
            Value of the Compression tag.
        """
        match self:
            case Compression.DEFLATE:
                return 8
            case Compression.LZMA:
                return 34925
            case Compression.NONE:
                return 1

    def compress(self, data: bytes, level: int) -> bytes:
        """
        Compress the bytes of a tile.

        Parameters
        ----------
        data : bytes
            Raw tile bytes.
        level : int
            Compression level, 0 to 9; ignored without compression.

        Returns
        -------
        bytes
            Compressed bytes.
        """
        match self:
            case Compression.DEFLATE:
                return zlib.compress(data, level)
            case Compression.LZMA:
                return lzma.compress(
                    data, format=lzma.FORMAT_XZ, check=lzma.CHECK_NONE, preset=level
                )
            case Compression.NONE:
                return data
