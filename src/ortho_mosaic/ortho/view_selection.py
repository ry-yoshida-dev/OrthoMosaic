from __future__ import annotations

from enum import StrEnum

from .view_labeler import ViewLabeler
from .view_labelers.alpha_expansion import AlphaExpansionLabeler
from .view_labelers.best_view import BestViewLabeler


class ViewSelection(StrEnum):
    """
    How every part of the orthomosaic chooses its view.

    Attributes
    ----------
    ALPHA_EXPANSION : str
        Least energy of data and seam costs by alpha-expansion: few seams, placed
        where the views agree.
    BEST_VIEW : str
        The best view of every node alone: fastest, with many seams.
    """

    ALPHA_EXPANSION = "alpha_expansion"
    BEST_VIEW = "best_view"

    def build(self) -> ViewLabeler:
        """
        Return the labeler with its default settings.

        Returns
        -------
        ViewLabeler
            The labeler.
        """
        match self:
            case ViewSelection.ALPHA_EXPANSION:
                return AlphaExpansionLabeler()
            case ViewSelection.BEST_VIEW:
                return BestViewLabeler()
