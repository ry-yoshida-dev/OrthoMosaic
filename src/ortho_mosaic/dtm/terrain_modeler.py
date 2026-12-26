from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..dsm.hole_filler import HoleFiller
from ..dsm.hole_fillers.laplace import LaplaceHoleFiller
from ..dsm.hole_selection import HoleSelection
from ..raster.raster import Raster
from .ground_filter import GroundFilter
from .ground_filters.smrf import SmrfGroundFilter


@dataclass(frozen=True)
class TerrainModeler:
    """
    Digital terrain model of a surface: its ground cells, with the objects filled.

    The ground filter keeps the bare ground of the surface; the filler interpolates
    the terrain under every object, up to the grid border. The model covers what the
    surface covers, with the interior holes that the selection fills.

    Parameters
    ----------
    ground_filter : GroundFilter, default SmrfGroundFilter()
        Ground classification.
    hole_filler : HoleFiller, default LaplaceHoleFiller(HoleSelection(is_border_filled=True))
        Interpolation of the terrain under objects.
    coverage : HoleSelection, default HoleSelection()
        Holes of the surface that the model still covers.
    """

    ground_filter: GroundFilter = field(default_factory=SmrfGroundFilter)
    hole_filler: HoleFiller = field(
        default_factory=lambda: LaplaceHoleFiller(HoleSelection(is_border_filled=True))
    )
    coverage: HoleSelection = field(default_factory=HoleSelection)

    def model(self, surface: Raster) -> Raster:
        """
        Return the terrain model.

        Parameters
        ----------
        surface : Raster
            Single-band surface heights.

        Returns
        -------
        Raster
            Terrain heights, valid over the surface and its covered holes.

        Raises
        ------
        ValueError
            If the raster has more than one band.
        """
        is_ground = self.ground_filter.classify(surface)
        terrain = self.hole_filler.fill(Raster(surface.grid, surface.values, is_ground))
        is_covered = np.logical_or(
            surface.is_valid, self.coverage.holes(surface.is_valid)
        )
        return Raster(
            surface.grid, terrain.values, np.logical_and(terrain.is_valid, is_covered)
        )
