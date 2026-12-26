from __future__ import annotations

from abc import ABC, abstractmethod

from array_type import Float64Array

from .ortho_candidates import OrthoCandidates


class ExposureCompensator(ABC):
    """Gains that even out the brightness of the views."""

    @abstractmethod
    def gains(self, candidates: OrthoCandidates) -> Float64Array:
        """
        Return the gain of every view and channel.

        Parameters
        ----------
        candidates : OrthoCandidates
            Views that see every node of the label grid, with their colors.

        Returns
        -------
        Float64Array
            Gains that multiply the colors of every view, (V, 3).
        """
