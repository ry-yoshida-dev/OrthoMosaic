from __future__ import annotations

from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import Int64Array
from graph_analysis import EdgeDirection, WeightMatrix
from graph_analysis.algorithms import AlphaExpansion, LabelCosts, MaximumFlowMethod

from ..ortho_candidates import OrthoCandidates
from ..seam_cost import SeamCost
from ..view_labeler import ViewLabeler


@dataclass(frozen=True)
class AlphaExpansionLabeler(ViewLabeler):
    """
    Views of least energy on the label grid, by alpha-expansion.

    The energy sums at every node the data weight times one minus the view's score
    over the node's best, and on every edge between four-connected nodes the seam
    cost (Agarwala et al., 2004), so seams run where the views agree, through
    ground rather than across buildings. Alpha-expansion starts from the best
    views and keeps only moves that lower the energy.

    Parameters
    ----------
    data_weight : float, default 1.0
        Weight of the data term.
    smoothness : float, default 0.05
        Cost of any seam on an edge.
    color_weight : float, default 1.0
        Weight of the mean color difference of the two views across an edge.
    max_cycles : int, default 4
        Largest number of cycles over the views.
    cycle_tolerance : float, default 1e-3
        Relative energy decrease of a cycle below which the moves stop.
    method : MaximumFlowMethod, default MaximumFlowMethod.DINIC
        Maximum flow algorithm of the moves.

    Raises
    ------
    ValueError
        If a weight is negative or not finite.
    """

    data_weight: float = 1.0
    smoothness: float = 0.05
    color_weight: float = 1.0
    max_cycles: int = 4
    cycle_tolerance: float = 1e-3
    method: MaximumFlowMethod = MaximumFlowMethod.DINIC

    def __post_init__(self) -> None:
        """Validate the weights."""
        weights = np.array([self.data_weight, self.smoothness, self.color_weight])
        if not np.all(np.logical_and(np.isfinite(weights), weights >= 0.0)):
            raise ValueError("Invalid weights: nonnegative and finite.")

    @override
    def label(self, candidates: OrthoCandidates, shape: tuple[int, int]) -> Int64Array:
        """
        Return the views of least energy.

        See :meth:`ViewLabeler.label`.
        """
        rows, columns = shape
        nodes = np.arange(rows * columns, dtype=np.int64).reshape(rows, columns)
        first = np.concatenate([nodes[:, :-1].ravel(), nodes[:-1, :].ravel()])
        second = np.concatenate([nodes[:, 1:].ravel(), nodes[1:, :].ravel()])
        graph = WeightMatrix.from_edges(
            rows * columns,
            first,
            second,
            np.ones(len(first), dtype=np.float64),
            EdgeDirection.UNDIRECTED,
        )
        # The solver lists the edges of the graph in its own order.
        edges = graph.edges()
        costs = LabelCosts(
            candidates.nodes,
            candidates.views,
            self.data_weight * candidates.relative_costs(),
            candidates.node_count,
            candidates.view_count,
        )
        seams = SeamCost(
            candidates,
            np.asarray(edges.sources, dtype=np.int64),
            np.asarray(edges.targets, dtype=np.int64),
            self.smoothness,
            self.color_weight,
        )
        expansion = AlphaExpansion(self.max_cycles, self.cycle_tolerance, self.method)
        labeling = expansion.solve(graph, costs, candidates.best_views(), seams)
        return np.asarray(labeling.labels, dtype=np.int64)
