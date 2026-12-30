from __future__ import annotations

from dataclasses import dataclass, field
from typing import override

import numpy as np
from scipy.sparse import csr_array

from ...raster.raster import Raster
from ..hole_filler import HoleFiller
from ..hole_selector import HoleSelector
from ..multigrid import MultigridSolver


@dataclass(frozen=True)
class LaplaceHoleFiller(HoleFiller):
    """
    Harmonic interpolation of holes: the smoothest membrane over their borders.

    The filled heights solve the discrete Laplace equation, every filled cell the
    mean of its four neighbors, with the valid cells around the hole fixed and no
    flux across the grid border. The surface is smooth, has no spurious extrema,
    and meets the hole's border continuously. The time and the memory are linear in
    the filled cells.

    Parameters
    ----------
    selection : HoleSelector, default HoleSelector()
        Which holes to fill.
    """

    selection: HoleSelector = field(default_factory=HoleSelector)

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
        # Heights relative to their mean leave the solver only the relief to resolve.
        base = float(np.mean(flat_values[flat_valid]))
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
            known += np.where(is_fixed, flat_values[neighbor] - base, 0.0)
            is_free = is_inside & (number[neighbor] >= 0)
            couple_rows.append(np.flatnonzero(is_free))
            couple_columns.append(number[neighbor[is_free]])
        coupled_rows = np.concatenate(couple_rows)
        coupled_columns = np.concatenate(couple_columns)
        count = len(unknowns)
        system = csr_array(
            (
                np.concatenate([degree, -np.ones(len(coupled_rows))]),
                (
                    np.concatenate([np.arange(count), coupled_rows]),
                    np.concatenate([np.arange(count), coupled_columns]),
                ),
            ),
            shape=(count, count),
        )
        flat_values[unknowns] = MultigridSolver(system, is_hole).solve(known) + base
        return Raster(raster.grid, values, np.logical_or(is_valid, is_hole))
