from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from array_type import BoolArray, Float64Array
from scipy.ndimage import label
from scipy.sparse import csr_array
from scipy.sparse.linalg import SuperLU, splu

from .level import MultigridLevel


@dataclass(frozen=True, eq=False)
class MultigridSolver:
    """
    Solver of a Laplace system on the marked cells of a grid.

    Conjugate gradients, preconditioned by one symmetric V-cycle over grids of
    halving resolution, with the coarsest system factorized. The number of
    iterations, about ten, hardly depends on the size, so time and memory are
    linear in the unknowns, where a factorization of the whole system takes about
    N^1.5 time and N log N memory. Where every connected region of unknowns is
    small, that factorization is linear too, and faster, and solves the system alone.

    Parameters
    ----------
    system : csr_array
        Symmetric positive definite matrix over the unknowns, (N, N).
    is_unknown : BoolArray
        Whether each cell of the grid is an unknown, (H, W), N of them, numbered in
        row-major order.
    """

    system: csr_array
    is_unknown: BoolArray
    _levels: list[MultigridLevel] = field(init=False, repr=False)
    _coarsest: SuperLU = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Build the coarser systems and factorize the coarsest."""
        levels: list[MultigridLevel] = []
        system, is_unknown = self.system, self.is_unknown
        regions, _ = label(is_unknown)
        areas = np.bincount(np.asarray(regions, dtype=np.int64).reshape(-1))
        is_direct = not np.any(areas[1:] > _DIRECT_LIMIT)
        while not is_direct and np.count_nonzero(is_unknown) > _DIRECT_LIMIT:
            level, is_unknown = MultigridLevel.from_system(system, is_unknown)
            system = level.coarsened()
            levels.append(level)
        coarsest = splu(
            system.tocsc(),
            permc_spec="MMD_AT_PLUS_A",
            diag_pivot_thresh=0.0,
            options={"SymmetricMode": True},
        )
        object.__setattr__(self, "_levels", levels)
        object.__setattr__(self, "_coarsest", coarsest)

    def solve(self, right: Float64Array) -> Float64Array:
        """
        Return the solution for a right-hand side.

        Parameters
        ----------
        right : Float64Array
            Right-hand side, (N,).

        Returns
        -------
        Float64Array
            Solution, (N,), with a residual at the level of rounding.

        Raises
        ------
        RuntimeError
            If the iterations do not converge.
        """
        if len(self._levels) == 0:
            return self._cycle(right, 0)
        solution = np.zeros_like(right)
        residual = right.copy()
        limit = _TOLERANCE * float(np.linalg.norm(right))
        direction = np.zeros_like(right)
        previous = 1.0
        for _ in range(_MAX_ITERATIONS):
            if float(np.linalg.norm(residual)) <= limit:
                return solution
            correction = self._cycle(residual, 0)
            product = float(residual @ correction)
            direction = correction + product / previous * direction
            image = self.system @ direction
            step = product / float(direction @ image)
            solution += step * direction
            residual -= step * image
            previous = product
        raise RuntimeError("The multigrid iterations did not converge.")

    def _cycle(self, right: Float64Array, depth: int) -> Float64Array:
        """Return the approximate solution of one V-cycle from a level down."""
        if depth == len(self._levels):
            return np.asarray(self._coarsest.solve(right), dtype=np.float64)
        level = self._levels[depth]
        values = level.smoothed(level.steps * right, right)
        coarse = level.restriction @ (right - level.system @ values)
        values = values + level.prolongation @ self._cycle(coarse, depth + 1)
        return level.smoothed(level.smoothed(values, right), right)


_DIRECT_LIMIT = 4096
"""Most unknowns of a region, or of the coarsest system, to factorize."""

_TOLERANCE = 1e-13
"""Norm of the residual, relative to the right-hand side, that ends the iterations."""

_MAX_ITERATIONS = 200
"""Bound of the iterations, far above the ten or so that systems of holes take."""
