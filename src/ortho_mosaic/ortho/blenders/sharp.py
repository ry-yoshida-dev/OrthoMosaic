from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import override

from array_type import Float32Array, Int64Array

from ..blender import Blender
from ..view_layer import ViewLayer


@dataclass(frozen=True)
class SharpBlender(Blender):
    """Every cell takes the color of its own view; seams stay sharp."""

    @property
    @override
    def margin(self) -> int:
        """Return zero: no cell beyond a view's own is read."""
        return 0

    @property
    @override
    def alignment(self) -> int:
        """Return one: windows start anywhere."""
        return 1

    @override
    def blend(
        self, labels: Int64Array, sharp: Float32Array, layers: Iterable[ViewLayer]
    ) -> Float32Array:
        """
        Return the sharp composite, without reading the layers.

        See :meth:`Blender.blend`.
        """
        return sharp.copy()
