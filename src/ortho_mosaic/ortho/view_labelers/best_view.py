from __future__ import annotations

from dataclasses import dataclass
from typing import override

from array_type import Int64Array

from ..ortho_candidates import OrthoCandidates
from ..view_labeler import ViewLabeler


@dataclass(frozen=True)
class BestViewLabeler(ViewLabeler):
    """Every node takes its view of highest score, regardless of its neighbors."""

    @override
    def label(self, candidates: OrthoCandidates, shape: tuple[int, int]) -> Int64Array:
        """
        Return the best view of every node.

        See :meth:`ViewLabeler.label`.
        """
        return candidates.best_views()
