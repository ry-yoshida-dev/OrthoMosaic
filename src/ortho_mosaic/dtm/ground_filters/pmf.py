from __future__ import annotations

import math
from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import BoolArray

from ...raster.raster import Raster
from ..gray_morphology import GrayMorphology
from ..ground_filter import GroundFilter


@dataclass(frozen=True)
class PmfGroundFilter(GroundFilter):
    """
    Progressive morphological filter (Zhang et al., 2003).

    The surface is opened by squares whose sides grow exponentially, 2 b^k + 1
    cells, the last one the window itself; a cell whose opening drops by more than
    the threshold of the step, slope * (w_k - w_{k-1}) * cell + initial distance
    capped at the maximum distance, belongs to an object.

    Parameters
    ----------
    slope : float, default 0.15
        Steepest terrain, rise over run.
    window : float, default 18.0
        Largest half side of the squares in map units: the half width of the
        largest object.
    initial_distance : float, default 0.15
        Height threshold of the first window.
    max_distance : float, default 2.5
        Largest height threshold.
    base : float, default 2.0
        Growth of the window half width per step.

    Raises
    ------
    ValueError
        If a value is out of range.
    """

    slope: float = 0.15
    window: float = 18.0
    initial_distance: float = 0.15
    max_distance: float = 2.5
    base: float = 2.0

    def __post_init__(self) -> None:
        """Validate the settings."""
        if not self.slope >= 0.0:
            raise ValueError("Invalid slope: it must be nonnegative.")
        if not self.window > 0.0:
            raise ValueError("Invalid window: it must be positive.")
        if not 0.0 <= self.initial_distance <= self.max_distance:
            raise ValueError("Invalid distances: 0 <= initial <= maximum.")
        if not self.base > 1.0:
            raise ValueError("Invalid base: it must exceed 1.")

    @override
    def classify(self, surface: Raster) -> BoolArray:
        """
        Return the ground cells.

        See :meth:`GroundFilter.classify`.
        """
        heights = self.filled_heights(surface)
        cell = surface.grid.cell_size
        morphology = GrayMorphology()
        is_object = np.zeros(surface.grid.shape, dtype=np.bool_)
        last = heights
        largest = max(1, math.ceil(self.window / cell))
        half_width = 0
        previous_size = 1
        step = 0
        while half_width < largest:
            half_width = min(round(self.base**step), largest)
            size = 2 * half_width + 1
            step += 1
            if size == previous_size:
                continue
            threshold = (
                self.initial_distance
                if previous_size == 1
                else min(
                    self.max_distance,
                    self.slope * (size - previous_size) * cell + self.initial_distance,
                )
            )
            opened = morphology.open_square(last, half_width)
            is_object |= last - opened > threshold
            last = opened
            previous_size = size
        return np.logical_and(surface.is_valid, ~is_object)
