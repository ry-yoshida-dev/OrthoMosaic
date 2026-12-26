from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

_ASCII, _SHORT, _LONG, _DOUBLE, _LONG8 = 2, 3, 4, 12, 16


@dataclass(frozen=True)
class TiffEntry:
    """
    One field of an image file directory, its values encoded little-endian.

    Parameters
    ----------
    tag : int
        Tag number.
    field_type : int
        TIFF field type code.
    count : int
        Number of values.
    data : bytes
        Encoded values.
    """

    tag: int
    field_type: int
    count: int
    data: bytes

    @classmethod
    def shorts(cls, tag: int, values: Sequence[int]) -> TiffEntry:
        """
        Return a field of unsigned 16-bit integers.

        Parameters
        ----------
        tag : int
            Tag number.
        values : Sequence[int]
            The values.

        Returns
        -------
        TiffEntry
            The field.
        """
        return cls(tag, _SHORT, len(values), np.asarray(values, "<u2").tobytes())

    @classmethod
    def longs(cls, tag: int, values: Sequence[int] | np.ndarray) -> TiffEntry:
        """
        Return a field of unsigned 32-bit integers.

        Parameters
        ----------
        tag : int
            Tag number.
        values : Sequence[int] or np.ndarray
            The values.

        Returns
        -------
        TiffEntry
            The field.
        """
        return cls(tag, _LONG, len(values), np.asarray(values, "<u4").tobytes())

    @classmethod
    def long8s(cls, tag: int, values: Sequence[int] | np.ndarray) -> TiffEntry:
        """
        Return a field of unsigned 64-bit integers (BigTIFF).

        Parameters
        ----------
        tag : int
            Tag number.
        values : Sequence[int] or np.ndarray
            The values.

        Returns
        -------
        TiffEntry
            The field.
        """
        return cls(tag, _LONG8, len(values), np.asarray(values, "<u8").tobytes())

    @classmethod
    def doubles(cls, tag: int, values: Sequence[float]) -> TiffEntry:
        """
        Return a field of 64-bit floats.

        Parameters
        ----------
        tag : int
            Tag number.
        values : Sequence[float]
            The values.

        Returns
        -------
        TiffEntry
            The field.
        """
        return cls(tag, _DOUBLE, len(values), np.asarray(values, "<f8").tobytes())

    @classmethod
    def ascii(cls, tag: int, text: str) -> TiffEntry:
        """
        Return a NUL-terminated ASCII field.

        Parameters
        ----------
        tag : int
            Tag number.
        text : str
            The text, ASCII only.

        Returns
        -------
        TiffEntry
            The field.
        """
        data = text.encode("ascii") + b"\0"
        return cls(tag, _ASCII, len(data), data)
