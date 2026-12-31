from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, Float64Array
from scipy.sparse import csr_array


@dataclass(frozen=True, eq=False)
class MultigridLevel:
    """
    The system of one resolution and its transfer to the next coarser one.

    Unknowns are the marked cells of a grid in row-major order. A coarse cell joins
    2 x 2 cells and is an unknown if any of them is; corrections interpolate
    bilinearly between the coarse centers, zero beyond the unknowns, where the
    values are known, and mirrored at the grid border, which no flux crosses.

    Parameters
    ----------
    system : csr_array
        Symmetric positive definite matrix, (N, N).
    steps : Float64Array
        Jacobi step of every unknown, (N,).
    prolongation : csr_array
        Interpolation from the coarse unknowns, (N, M).
    restriction : csr_array
        Its transpose, (M, N).
    """

    system: csr_array
    steps: Float64Array
    prolongation: csr_array
    restriction: csr_array

    @classmethod
    def from_system(
        cls, system: csr_array, is_unknown: BoolArray
    ) -> tuple[MultigridLevel, BoolArray]:
        """
        Return the level of a system and the unknowns of the coarser grid.

        Parameters
        ----------
        system : csr_array
            Symmetric positive definite matrix over the unknowns, (N, N).
        is_unknown : BoolArray
            Whether each cell of the grid is an unknown, (H, W).

        Returns
        -------
        tuple[MultigridLevel, BoolArray]
            The level, and whether each coarse cell is an unknown, with shape
            (ceil(H / 2), ceil(W / 2)).
        """
        height, width = len(is_unknown), int(np.size(is_unknown, 1))
        coarse_height, coarse_width = -(-height // 2), -(-width // 2)
        rows, columns = np.nonzero(is_unknown)
        near_rows, near_columns = rows // 2, columns // 2
        is_coarse = np.zeros((coarse_height, coarse_width), dtype=np.bool_)
        is_coarse[near_rows, near_columns] = True
        number = np.cumsum(is_coarse.reshape(-1)) - 1
        far_rows = near_rows + np.where(np.equal(rows % 2, 1), 1, -1)
        far_columns = near_columns + np.where(np.equal(columns % 2, 1), 1, -1)
        far_rows = np.where(
            (far_rows < 0) | (far_rows >= coarse_height), near_rows, far_rows
        )
        far_columns = np.where(
            (far_columns < 0) | (far_columns >= coarse_width), near_columns, far_columns
        )
        fine: list[np.ndarray] = []
        coarse: list[np.ndarray] = []
        weights: list[np.ndarray] = []
        for row, row_weight in ((near_rows, 0.75), (far_rows, 0.25)):
            for column, column_weight in ((near_columns, 0.75), (far_columns, 0.25)):
                kept = np.flatnonzero(is_coarse[row, column])
                fine.append(kept)
                coarse.append(number[row[kept] * coarse_width + column[kept]])
                weights.append(np.full(len(kept), row_weight * column_weight))
        prolongation = csr_array(
            (
                np.concatenate(weights),
                (np.concatenate(fine), np.concatenate(coarse)),
            ),
            shape=(len(rows), int(np.count_nonzero(is_coarse))),
        )
        # Steps below twice the inverse row sums keep the smoother convergent.
        sums = np.asarray(abs(system).sum(axis=1), dtype=np.float64).reshape(-1)
        level = cls(
            system, _DAMPING / sums, prolongation, csr_array(prolongation.transpose())
        )
        return level, is_coarse

    def coarsened(self) -> csr_array:
        """
        Return the Galerkin system of the coarser grid.

        Returns
        -------
        csr_array
            Symmetric positive definite matrix, (M, M).
        """
        return csr_array(self.restriction @ (self.system @ self.prolongation))

    def smoothed(self, values: Float64Array, right: Float64Array) -> Float64Array:
        """
        Return the values after one damped Jacobi sweep.

        Parameters
        ----------
        values : Float64Array
            Current solution, (N,).
        right : Float64Array
            Right-hand side, (N,).

        Returns
        -------
        Float64Array
            Smoothed solution, (N,).
        """
        residual = right - self.system @ values
        return np.asarray(values + self.steps * residual, dtype=np.float64)


_DAMPING = 1.6
"""Jacobi steps in inverse row sums: 0.8 over the diagonal of the Laplacian."""
