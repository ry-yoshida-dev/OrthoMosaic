from __future__ import annotations

from dataclasses import dataclass, field
from typing import override

import numpy as np
from scipy.sparse import coo_array
from scipy.sparse.linalg import splu

from ...raster.raster import Raster
from ..hole_filler import HoleFiller
from ..hole_selection import HoleSelection


@dataclass(frozen=True)
class LaplaceHoleFiller(HoleFiller):
    """
    Harmonic interpolation of holes: the smoothest membrane over their borders.

    The filled heights solve the discrete Laplace equation, every filled cell the
    mean of its four neighbors, with the valid cells around the hole fixed and no
    flux across the grid border. The surface is smooth, has no spurious extrema,
    and meets the hole's border continuously. The sparse symmetric system is solved
    directly.

    Parameters
    ----------
    selection : HoleSelection, default HoleSelection()
        Which holes to fill.
    """

    selection: HoleSelection = field(default_factory=HoleSelection)

    @override
    def fill(self, raster: Raster) -> Raster:
        """
        Return the raster with its selected holes filled harmonically.

        See :meth:`HoleFiller.fill`.
        """
        if np.ndim(raster.values) != 2:
            raise ValueError("Invalid raster: one band of shape (H, W).")
        is_valid = raster.is_valid
        is_hole = self.selection.holes(is_valid)
        height, width = raster.grid.shape
        values = np.asarray(raster.values, dtype=np.float64).copy()
        unknowns = np.flatnonzero(is_hole)
        if len(unknowns) == 0:
            return Raster(raster.grid, values, is_valid.copy())
        number = np.full(height * width, -1, dtype=np.int64)
        number[unknowns] = np.arange(len(unknowns))
        rows, columns = np.divmod(unknowns, width)
        flat_values = values.ravel()
        flat_valid = is_valid.ravel()
        degree = np.zeros(len(unknowns))
        known = np.zeros(len(unknowns))
        couple_rows: list[np.ndarray] = []
        couple_columns: list[np.ndarray] = []
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            row, column = rows + dy, columns + dx
            is_inside = (row >= 0) & (row < height) & (column >= 0) & (column < width)
            neighbor = np.where(is_inside, row * width + column, 0)
            degree += is_inside
            is_fixed = is_inside & flat_valid[neighbor]
            known += np.where(is_fixed, flat_values[neighbor], 0.0)
            is_free = is_inside & (number[neighbor] >= 0)
            couple_rows.append(np.flatnonzero(is_free))
            couple_columns.append(number[neighbor[is_free]])
        coupled_rows = np.concatenate(couple_rows)
        coupled_columns = np.concatenate(couple_columns)
        count = len(unknowns)
        system = coo_array(
            (
                np.concatenate([degree, -np.ones(len(coupled_rows))]),
                (
                    np.concatenate([np.arange(count), coupled_rows]),
                    np.concatenate([np.arange(count), coupled_columns]),
                ),
            ),
            shape=(count, count),
        ).tocsc()
        factor = splu(
            system,
            permc_spec="MMD_AT_PLUS_A",
            diag_pivot_thresh=0.0,
            options={"SymmetricMode": True},
        )
        flat_values[unknowns] = np.asarray(factor.solve(known), dtype=np.float64)
        return Raster(raster.grid, values, np.logical_or(is_valid, is_hole))
