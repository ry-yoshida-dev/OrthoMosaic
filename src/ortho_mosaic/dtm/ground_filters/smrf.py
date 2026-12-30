from __future__ import annotations

import math
from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import BoolArray

from ...dsm.hole_fillers.laplace import LaplaceHoleFiller
from ...dsm.hole_selector import HoleSelector
from ...raster.raster import Raster
from ..gray_morphology import GrayMorphology
from ..ground_filter import GroundFilter


@dataclass(frozen=True)
class SmrfGroundFilter(GroundFilter):
    """
    Simple morphological filter (Pingel, Clarke and McBride, 2013).

    The surface is opened by disks of growing radius; a cell whose opening drops by
    more than the slope times the radius belongs to an object. The ground cells
    give a provisional terrain by harmonic interpolation, and a cell is ground when
    it lies within the elevation threshold, plus the scaling factor times the local
    terrain slope, of that terrain.

    As in the paper, the opening is repeated for every whole radius in cells up to
    the window, and an exact disk opening of radius r costs O(r N), so the filter
    costs O(R^2 N) for a window of R cells: a coarser grid for this filter, or a
    smaller window, pays off on fine surfaces.

    Parameters
    ----------
    slope : float, default 0.15
        Steepest terrain, rise over run.
    window : float, default 18.0
        Largest disk radius in map units: the half width of the largest object.
    elevation_threshold : float, default 0.5
        Height above or below the provisional terrain that is still ground.
    scaling_factor : float, default 1.25
        Extra threshold, in height units, per unit of terrain slope.

    Raises
    ------
    ValueError
        If a value is out of range.
    """

    slope: float = 0.15
    window: float = 18.0
    elevation_threshold: float = 0.5
    scaling_factor: float = 1.25

    def __post_init__(self) -> None:
        """Validate the settings."""
        if not self.slope >= 0.0:
            raise ValueError("Invalid slope: it must be nonnegative.")
        if not self.window > 0.0:
            raise ValueError("Invalid window: it must be positive.")
        if not (self.elevation_threshold >= 0.0 and self.scaling_factor >= 0.0):
            raise ValueError("Invalid threshold: it must be nonnegative.")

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
        for radius in range(1, max(1, math.ceil(self.window / cell)) + 1):
            opened = morphology.open_disk(last, radius)
            is_object |= last - opened > self.slope * radius * cell
            last = opened
        ground = np.logical_and(surface.is_valid, ~is_object)
        terrain = LaplaceHoleFiller(HoleSelector(is_border_filled=True)).fill(
            Raster(surface.grid, heights, ground)
        )
        provisional = np.asarray(terrain.values, dtype=np.float64)
        squared_slopes = np.zeros(surface.grid.shape, dtype=np.float64)
        for axis, count in enumerate(surface.grid.shape):
            # A single row or column has no slope across it.
            if count > 1:
                squared_slopes += np.gradient(provisional, cell, axis=axis) ** 2
        slopes = np.sqrt(squared_slopes)
        distance = np.abs(np.asarray(surface.values, dtype=np.float64) - provisional)
        is_near = np.less_equal(
            distance, self.elevation_threshold + self.scaling_factor * slopes
        )
        return np.logical_and(surface.is_valid, is_near)
