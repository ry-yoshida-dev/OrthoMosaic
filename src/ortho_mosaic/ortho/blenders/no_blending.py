from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import Float32Array, Int64Array

from ..blender import Blender
from ..view_layer import ViewLayer


@dataclass(frozen=True)
class NoBlending(Blender):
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
    def blend(self, labels: Int64Array, layers: Sequence[ViewLayer]) -> Float32Array:
        """
        Return the color of every cell's view.

        See :meth:`Blender.blend`.
        """
        result = np.zeros((len(labels), np.size(labels, 1), 3), dtype=np.float32)
        for layer in layers:
            window = layer.window
            is_own = np.equal(labels[window], layer.view)
            result[window][is_own] = layer.colors[is_own]
        return result
