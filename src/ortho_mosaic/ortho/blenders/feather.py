from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import Float32Array, Int64Array
from scipy.ndimage import gaussian_filter

from ..blender import Blender
from ..view_layer import ViewLayer


@dataclass(frozen=True)
class FeatherBlender(Blender):
    """
    Weighted average of the views across their seams.

    Every view weighs its own region blurred by a Gaussian, wherever it sees the
    cell, so colors cross-fade over about the width on both sides of every seam.
    The weight of a view never vanishes on its own cells, the Gaussian's center.

    Parameters
    ----------
    width : float, default 4.0
        Standard deviation of the Gaussian, in cells.

    Raises
    ------
    ValueError
        If the width is not positive and finite.
    """

    width: float = 4.0

    def __post_init__(self) -> None:
        """Validate the width."""
        if not (math.isfinite(self.width) and self.width > 0.0):
            raise ValueError("Invalid width: positive and finite.")

    @property
    @override
    def margin(self) -> int:
        """Return the reach of the Gaussian, three widths."""
        return math.ceil(3.0 * self.width)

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
        Return the weighted average of the views.

        See :meth:`Blender.blend`.
        """
        height, width = len(labels), int(np.size(labels, 1))
        total = np.zeros((height, width, 3), dtype=np.float32)
        weights = np.zeros((height, width), dtype=np.float32)
        for layer in layers:
            window = layer.window
            is_own = layer.is_own.astype(np.float32)
            weight = gaussian_filter(is_own, self.width, mode="constant", truncate=3.0)
            weight = np.where(layer.is_seen, weight, 0.0)
            total[window] += weight[:, :, None] * layer.colors
            weights[window] += weight
        blended = total / np.maximum(weights, 1e-12)[:, :, None]
        composite = np.where(weights[:, :, None] > 0.0, blended, sharp)
        return np.asarray(np.clip(composite, 0.0, 1.0), dtype=np.float32)
