from __future__ import annotations

from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import Float64Array

from ..exposure_compensator import ExposureCompensator
from ..ortho_candidates import OrthoCandidates


@dataclass(frozen=True)
class IdentityExposureCompensator(ExposureCompensator):
    """Every view keeps its colors."""

    @override
    def gains(self, candidates: OrthoCandidates) -> Float64Array:
        """
        Return unit gains.

        See :meth:`ExposureCompensator.gains`.
        """
        return np.ones((candidates.view_count, 3), dtype=np.float64)
