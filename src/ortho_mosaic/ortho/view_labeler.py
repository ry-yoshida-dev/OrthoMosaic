from __future__ import annotations

from abc import ABC, abstractmethod

from array_type import Int64Array

from .ortho_candidates import OrthoCandidates


class ViewLabeler(ABC):
    """Choice of a view at every node of a label grid."""

    @abstractmethod
    def label(self, candidates: OrthoCandidates, shape: tuple[int, int]) -> Int64Array:
        """
        Return the view of every node.

        Parameters
        ----------
        candidates : OrthoCandidates
            Views that see every node, with scores and colors.
        shape : tuple[int, int]
            Rows and columns of the label grid; node r * columns + c is at row r
            and column c.

        Returns
        -------
        Int64Array
            View of every node, (N,); -1 for nodes no view sees.
        """
