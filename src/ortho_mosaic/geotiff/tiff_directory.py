from __future__ import annotations

import struct
from dataclasses import dataclass

from .tiff_entry import TiffEntry


@dataclass(frozen=True)
class TiffDirectory:
    """
    An image file directory: its fields, sorted by tag, and their external values.

    Values too long for an entry follow the directory directly, each on an even
    offset. The encoded size depends only on the fields' types and counts, so a
    directory with placeholder values sizes the real one.

    Parameters
    ----------
    entries : tuple[TiffEntry, ...]
        The fields, in any order.
    """

    entries: tuple[TiffEntry, ...]

    def size(self, is_big: bool) -> int:
        """
        Return the encoded size in bytes, external values included, even.

        Parameters
        ----------
        is_big : bool
            Whether the file is BigTIFF.

        Returns
        -------
        int
            Size in bytes.
        """
        return len(self.encode(0, is_big, 0))

    def encode(self, position: int, is_big: bool, next_position: int) -> bytes:
        """
        Return the directory bytes as they go at a file position.

        Parameters
        ----------
        position : int
            File offset of the directory, even.
        is_big : bool
            Whether the file is BigTIFF.
        next_position : int
            Offset of the next directory, 0 for the last.

        Returns
        -------
        bytes
            The directory and its external values.
        """
        entries = sorted(self.entries, key=lambda entry: entry.tag)
        inline = 8 if is_big else 4
        entry_size = 20 if is_big else 12
        head = 8 if is_big else 2
        tail = 8 if is_big else 4
        external_start = position + head + entry_size * len(entries) + tail
        records: list[bytes] = []
        external: list[bytes] = []
        external_offset = external_start
        for entry in entries:
            if len(entry.data) <= inline:
                value = entry.data.ljust(inline, b"\0")
            else:
                value = struct.pack("<Q" if is_big else "<I", external_offset)
                padded = entry.data + b"\0" * (len(entry.data) % 2)
                external.append(padded)
                external_offset += len(padded)
            count = struct.pack("<Q" if is_big else "<I", entry.count)
            records.append(
                struct.pack("<HH", entry.tag, entry.field_type) + count + value
            )
        count_field = struct.pack("<Q" if is_big else "<H", len(entries))
        next_field = struct.pack("<Q" if is_big else "<I", next_position)
        encoded = count_field + b"".join(records) + next_field + b"".join(external)
        return encoded + b"\0" * (len(encoded) % 2)
