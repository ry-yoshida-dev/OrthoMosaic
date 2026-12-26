from __future__ import annotations

from dataclasses import dataclass
from typing import override

import numpy as np
import scipy.sparse as sparse
from array_type import Float64Array

from ..exposure_compensator import ExposureCompensator
from ..ortho_candidates import OrthoCandidates


@dataclass(frozen=True)
class GainCompensator(ExposureCompensator):
    """
    Gains of least squared mismatch in the overlaps (Brown and Lowe, 2007).

    For every pair of views i and j and every channel, I_ij is the mean color of
    view i over the nodes both see and N_ij their number. The gains minimize

        1/2 sum_i sum_j N_ij ((g_i I_ij - g_j I_ji)^2 / sigma_n^2
                              + (1 - g_i)^2 / sigma_g^2)
        + sum_i (1 - g_i)^2 / (2 sigma_g^2),

    the energy of the paper with a prior of one node per view, which fixes the
    gains of views without overlap. The overlap sums are two sparse products of
    the node-by-view matrices, and each channel is one dense V x V solve.

    Parameters
    ----------
    noise_deviation : float, default 10 / 255
        Standard deviation sigma_n of the color differences, in [0, 1] units.
    gain_deviation : float, default 0.1
        Standard deviation sigma_g of the gains around one.

    Raises
    ------
    ValueError
        If a deviation is not positive and finite.
    """

    noise_deviation: float = 10.0 / 255.0
    gain_deviation: float = 0.1

    def __post_init__(self) -> None:
        """Validate the deviations."""
        deviations = np.array([self.noise_deviation, self.gain_deviation])
        if not np.all(np.logical_and(np.isfinite(deviations), deviations > 0.0)):
            raise ValueError("Invalid deviations: positive and finite.")

    @override
    def gains(self, candidates: OrthoCandidates) -> Float64Array:
        """
        Return the gains of least mismatch.

        See :meth:`ExposureCompensator.gains`.
        """
        shape = (candidates.node_count, candidates.view_count)
        seen = sparse.csr_array(
            (
                np.ones(len(candidates.nodes), dtype=np.float64),
                (candidates.nodes, candidates.views),
            ),
            shape=shape,
        )
        counts = np.asarray((seen.T @ seen).toarray(), dtype=np.float64)
        np.fill_diagonal(counts, 0.0)
        noise = 1.0 / self.noise_deviation**2
        prior = 1.0 / self.gain_deviation**2
        result = np.ones((candidates.view_count, 3), dtype=np.float64)
        for channel in range(3):
            colors = sparse.csr_array(
                (
                    candidates.colors[:, channel].astype(np.float64),
                    (candidates.nodes, candidates.views),
                ),
                shape=shape,
            )
            sums = np.asarray((colors.T @ seen).toarray(), dtype=np.float64)
            # means[i, j]: mean of view i where both i and j see.
            means = np.where(counts > 0.0, sums / np.maximum(counts, 1.0), 0.0)
            system = -noise * counts * means * means.T
            diagonal = noise * np.sum(counts * means * means, axis=1)
            # Half the prior: every pair's prior counts once in the gradient.
            weight = 0.5 * prior * (1.0 + np.sum(counts, axis=1))
            system[np.diag_indices_from(system)] = diagonal + weight
            right = weight
            result[:, channel] = np.linalg.solve(system, right)
        return result
