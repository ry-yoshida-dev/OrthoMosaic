from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
from array_type import BoolArray, Float32Array, Float64Array, Int64Array


@dataclass(frozen=True, eq=False)
class OrthoCandidates:
    """
    The views that see each node of a label grid, with their scores and colors.

    Entries are sorted by view, then node, so the entries of one view are a slice
    and an entry is found by binary search.

    Parameters
    ----------
    nodes : Int64Array
        Node of every entry, (K,).
    views : Int64Array
        View of every entry, (K,).
    scores : Float64Array
        Positive data-term score of every entry, (K,).
    colors : Float32Array
        RGB color in [0, 1] the view shows at the node, (K, 3).
    node_count : int
        Number of nodes N.
    view_count : int
        Number of views V.

    Raises
    ------
    ValueError
        If the arrays disagree in length, an index is out of range, a score is not
        positive and finite, or a node has the same view twice.
    """

    nodes: Int64Array
    views: Int64Array
    scores: Float64Array
    colors: Float32Array
    node_count: int
    view_count: int
    _keys: Int64Array = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Validate and sort the entries."""
        nodes = np.asarray(self.nodes, dtype=np.int64).reshape(-1)
        views = np.asarray(self.views, dtype=np.int64).reshape(-1)
        scores = np.asarray(self.scores, dtype=np.float64).reshape(-1)
        colors = np.asarray(self.colors, dtype=np.float32).reshape(-1, 3)
        if not len(nodes) == len(views) == len(scores) == len(colors):
            raise ValueError("Invalid candidates: arrays of one length.")
        if np.any(nodes < 0) or np.any(nodes >= self.node_count):
            raise ValueError("Invalid candidates: nodes in [0, node_count).")
        if np.any(views < 0) or np.any(views >= self.view_count):
            raise ValueError("Invalid candidates: views in [0, view_count).")
        if not np.all(np.logical_and(np.isfinite(scores), scores > 0.0)):
            raise ValueError("Invalid candidates: positive finite scores.")
        keys = views * self.node_count + nodes
        steps = np.diff(keys)
        if not np.all(steps > 0):
            # Entries already in order, as most producers give them, skip the sort.
            order = np.argsort(keys, kind="stable")
            nodes, views, scores, colors = (
                nodes[order],
                views[order],
                scores[order],
                colors[order],
            )
            keys = keys[order]
            steps = np.diff(keys)
        if np.any(np.equal(steps, 0)):
            raise ValueError("Invalid candidates: a node sees each view once.")
        keys.setflags(write=False)
        for name, array in (
            ("nodes", nodes),
            ("views", views),
            ("scores", scores),
            ("colors", colors),
        ):
            array.setflags(write=False)
            object.__setattr__(self, name, array)
        object.__setattr__(self, "_keys", keys)

    def find(
        self, nodes: Int64Array, views: Int64Array
    ) -> tuple[Int64Array, BoolArray]:
        """
        Return the entries of node and view pairs.

        Parameters
        ----------
        nodes : Int64Array
            Nodes, (P,).
        views : Int64Array
            Views, (P,); -1 for none.

        Returns
        -------
        tuple[Int64Array, BoolArray]
            Entry of every pair, (P,), meaningful where the pair has one, and
            whether it has one, (P,).
        """
        keys = self._keys
        queries = views * self.node_count + nodes
        entries = np.minimum(np.searchsorted(keys, queries), max(len(keys) - 1, 0))
        if len(keys) == 0:
            return entries, np.zeros(len(queries), dtype=np.bool_)
        is_found = np.logical_and(np.equal(keys[entries], queries), views >= 0)
        return entries, is_found

    def with_colors(self, colors: Float32Array) -> OrthoCandidates:
        """
        Return the candidates with other colors, in the same order.

        Parameters
        ----------
        colors : Float32Array
            RGB color of every entry, (K, 3), in the order of the entries.

        Returns
        -------
        OrthoCandidates
            The same entries with the new colors.
        """
        return replace(self, colors=colors)

    def relative_costs(self) -> Float64Array:
        """
        Return the cost of every entry: one minus its score over the node's best.

        Returns
        -------
        Float64Array
            Costs in [0, 1), zero for the best view of every node, (K,).
        """
        best = np.zeros(self.node_count, dtype=np.float64)
        _ = np.maximum.at(best, self.nodes, self.scores)
        return 1.0 - self.scores / best[self.nodes]

    def best_views(self) -> Int64Array:
        """
        Return the view of highest score at every node.

        Returns
        -------
        Int64Array
            Views, (N,); -1 for nodes no view sees.
        """
        order = np.lexsort((-self.scores, self.nodes))
        nodes = self.nodes[order]
        is_first = np.ones(len(nodes), dtype=np.bool_)
        is_first[1:] = np.not_equal(nodes[1:], nodes[:-1])
        result = np.full(self.node_count, -1, dtype=np.int64)
        result[nodes[is_first]] = self.views[order][is_first]
        return result
