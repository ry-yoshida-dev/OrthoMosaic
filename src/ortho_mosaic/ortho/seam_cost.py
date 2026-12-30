from __future__ import annotations

from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import BoolArray, FloatArray, IndexArray, Int64Array
from graph_analysis.algorithms import PairwiseCost

from .ortho_candidates import OrthoCandidates


@dataclass(frozen=True, eq=False)
class SeamCost(PairwiseCost):
    """
    Cost of a seam between two views across an edge of the label grid.

    Two neighbors labeled with views a and b cost the smoothness plus the color
    weight times the mean color difference of the two views at the two nodes
    (Agarwala et al., 2004): a seam is cheap where the views agree. The difference
    at a node is the mean absolute difference of the channels, taken where both
    views see the node; with neither node seen by both, it is one. Equal labels and
    nodes without a label cost nothing.

    Parameters
    ----------
    candidates : OrthoCandidates
        Views and colors at every node.
    first_nodes : Int64Array
        First node of every edge, (E,).
    second_nodes : Int64Array
        Second node of every edge, (E,).
    smoothness : float
        Cost of any seam.
    color_weight : float
        Weight of the color difference.
    """

    candidates: OrthoCandidates
    first_nodes: Int64Array
    second_nodes: Int64Array
    smoothness: float
    color_weight: float

    @override
    def costs(
        self, edges: IndexArray, first_labels: IndexArray, second_labels: IndexArray
    ) -> FloatArray:
        """
        Return the seam costs of label pairs on edges.

        See :meth:`PairwiseCost.costs`.
        """
        first = self.first_nodes[edges]
        second = self.second_nodes[edges]
        total = np.zeros(len(edges), dtype=np.float64)
        count = np.zeros(len(edges), dtype=np.float64)
        for nodes in (first, second):
            difference, is_seen = self._difference(nodes, first_labels, second_labels)
            total += np.where(is_seen, difference, 0.0)
            count += is_seen
        differences = np.where(count > 0.0, total / np.maximum(count, 1.0), 1.0)
        is_seam = np.logical_and(
            np.not_equal(first_labels, second_labels),
            np.logical_and(first_labels >= 0, second_labels >= 0),
        )
        return np.where(is_seam, self.smoothness + self.color_weight * differences, 0.0)

    def _difference(
        self, nodes: Int64Array, first_labels: IndexArray, second_labels: IndexArray
    ) -> tuple[FloatArray, BoolArray]:
        """Return the color difference of two views at nodes and whether both see."""
        colors = self.candidates.colors
        if len(colors) == 0:
            return np.zeros(len(nodes)), np.zeros(len(nodes), dtype=np.bool_)
        first, is_first = self.candidates.find(nodes, first_labels.astype(np.int64))
        second, is_second = self.candidates.find(nodes, second_labels.astype(np.int64))
        difference = np.mean(np.abs(colors[first] - colors[second]), axis=1)
        return difference.astype(np.float64), np.logical_and(is_first, is_second)
