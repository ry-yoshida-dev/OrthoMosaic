from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from array_type import BoolArray, Float32Array, Float64Array, Int64Array
from camera_parameter import CameraModel
from rotation import SingleRotation
from scipy.ndimage import maximum_filter

from ..device import Device
from ..raster.raster import Raster
from .blender import Blender
from .blending import Blending
from .data_term import DataTerm
from .exposure_compensation import ExposureCompensation
from .exposure_compensator import ExposureCompensator
from .image_sampler import ImageSampler
from .ortho_candidates import OrthoCandidates
from .ortho_surface import OrthoSurface
from .ortho_view import OrthoView
from .surface_interpolation import SurfaceInterpolation
from .true_ortho import TrueOrtho
from .view_labeler import ViewLabeler
from .view_layer import ViewLayer
from .view_scorer import ViewScorer
from .view_selection import ViewSelection


@dataclass(frozen=True)
class TrueOrthoGenerator:
    """
    True orthomosaic of photographs over a surface model.

    Every cell shows the surface at its center as one photograph sees it, and only
    a photograph with a clear line of sight to it: buildings stand upright on their
    footprints, and the ground they hide in one view comes from another.

    1. Every node of a label grid, one cell in every label stride along rows and
       columns, finds the views that see it over the surface (:class:`HeightField`),
       their scores by the data term, and their colors.
    2. Exposure gains even out the views where they overlap.
    3. The labeler chooses a view at every node, by default with seams placed
       where the views agree.
    4. Every cell takes the view of its node if that view sees it; otherwise, at
       occlusion borders finer than the label grid, the best view that does.
    5. Every view's colors over its cells and the blender's margin, with its gain,
       are blended into the image.

    Parameters
    ----------
    data_term : DataTerm, default DataTerm.GROUND_RESOLUTION
        How well a view shows a cell.
    labeler : ViewLabeler, default ViewSelection.ALPHA_EXPANSION.build()
        Choice of the view of every node.
    compensator : ExposureCompensator, default ExposureCompensation.GAIN.build()
        Exposure gains of the views.
    blender : Blender, default Blending.MULTIBAND.build()
        Composition across the seams.
    label_stride : int, default 4
        Cells between nodes of the label grid along rows and columns.
    interpolation : SurfaceInterpolation, default SurfaceInterpolation.NEAREST
        The surface the heights stand for in the lines of sight.
    clearance : float, default 0.01
        Height in cells by which the surface must rise above a line of sight to
        block it.
    device : Device, default Device.AUTO
        Device of the line-of-sight computations.
    chunk_size : int, default 1 << 20
        Lines of sight traced at once; it bounds the memory.

    Raises
    ------
    ValueError
        If the label stride or the chunk size is below one.
    """

    data_term: DataTerm = DataTerm.GROUND_RESOLUTION
    labeler: ViewLabeler = field(default_factory=ViewSelection.ALPHA_EXPANSION.build)
    compensator: ExposureCompensator = field(
        default_factory=ExposureCompensation.GAIN.build
    )
    blender: Blender = field(default_factory=Blending.MULTIBAND.build)
    label_stride: int = 4
    interpolation: SurfaceInterpolation = SurfaceInterpolation.NEAREST
    clearance: float = 0.01
    device: Device = Device.AUTO
    chunk_size: int = 1 << 20

    def __post_init__(self) -> None:
        """Validate the label stride and the chunk size."""
        if self.label_stride < 1:
            raise ValueError("Invalid label stride: at least one.")
        if self.chunk_size < 1:
            raise ValueError("Invalid chunk size: at least one.")

    def generate[M: CameraModel, S: SingleRotation](
        self, surface: Raster, views: Sequence[OrthoView[M, S]]
    ) -> TrueOrtho:
        """
        Return the true orthomosaic.

        Parameters
        ----------
        surface : Raster
            Surface heights in the views' world frame, single band, such as a
            digital surface model; the orthomosaic shares its grid and is invalid
            where it is.
        views : Sequence[OrthoView[M, S]]
            The photographs.

        Returns
        -------
        TrueOrtho
            The image, the view of every cell, and the gains.

        Raises
        ------
        ValueError
            If the surface has several bands or no valid cell.
        """
        scene = OrthoSurface.of(
            surface, self.interpolation, self.clearance, self.device, self.chunk_size
        )
        candidates = self._candidates(scene, views)
        gains = self.compensator.gains(candidates)
        candidates = OrthoCandidates(
            candidates.nodes,
            candidates.views,
            candidates.scores,
            candidates.colors * gains[candidates.views].astype(np.float32),
            candidates.node_count,
            candidates.view_count,
        )
        node_rows, node_columns = scene.node_axes(self.label_stride)
        node_labels = self.labeler.label(
            candidates, (len(node_rows), len(node_columns))
        )
        labels = self._cell_labels(scene, views, node_labels, len(node_columns))
        layers = [
            self._layer(scene, views[view], view, labels, gains[view, :])
            for view in self._present(labels)
        ]
        colors = self.blender.blend(labels, layers)
        is_valid = labels >= 0
        colors[~is_valid] = 0.0
        return TrueOrtho(
            image=Raster(surface.grid, colors, is_valid), labels=labels, gains=gains
        )

    def _candidates[M: CameraModel, S: SingleRotation](
        self, scene: OrthoSurface, views: Sequence[OrthoView[M, S]]
    ) -> OrthoCandidates:
        """Return the views that see every node, with their scores and colors."""
        node_rows, node_columns = scene.node_axes(self.label_stride)
        rows = np.repeat(node_rows, len(node_columns))
        columns = np.tile(node_columns, len(node_rows))
        cells = rows * scene.width + columns
        nodes = np.flatnonzero(scene.is_valid.reshape(-1)[cells])
        cells = cells[nodes]
        found_nodes: list[Int64Array] = []
        found_views: list[Int64Array] = []
        found_scores: list[Float64Array] = []
        found_colors: list[Float32Array] = []
        scorer = ViewScorer(self.data_term)
        for index, view in enumerate(views):
            points = scene.points(cells)
            pixels, is_seen = view.observe(points)
            scores = scorer.scores(
                view, points, scene.slopes(cells), pixels, scene.cell_size
            )
            keep = np.flatnonzero(np.logical_and(is_seen, scores > 0.0))
            visible = scene.field.is_visible(points[keep], view.camera_center)
            keep = keep[visible]
            found_nodes.append(nodes[keep])
            found_views.append(np.full(len(keep), index, dtype=np.int64))
            found_scores.append(scores[keep])
            found_colors.append(ImageSampler(view.image).sample(pixels[keep]))
        return OrthoCandidates(
            np.concatenate([np.zeros(0, dtype=np.int64), *found_nodes]),
            np.concatenate([np.zeros(0, dtype=np.int64), *found_views]),
            np.concatenate([np.zeros(0, dtype=np.float64), *found_scores]),
            np.concatenate([np.zeros((0, 3), dtype=np.float32), *found_colors]),
            len(node_rows) * len(node_columns),
            len(views),
        )

    def _cell_labels[M: CameraModel, S: SingleRotation](
        self,
        scene: OrthoSurface,
        views: Sequence[OrthoView[M, S]],
        node_labels: Int64Array,
        node_column_count: int,
    ) -> Int64Array:
        """Return the view of every cell: its node's if it sees it, else the best."""
        stride = self.label_stride
        rows = np.arange(scene.height, dtype=np.int64) // stride
        columns = np.arange(scene.width, dtype=np.int64) // stride
        nodes = rows[:, None] * node_column_count + columns[None, :]
        labels = np.where(scene.is_valid, node_labels[nodes], -1).reshape(-1)
        for view in self._present(labels):
            cells = np.flatnonzero(np.equal(labels, view))
            is_seen = self._sees(scene, views[view], cells)
            labels[cells[~is_seen]] = -1
        pending = np.flatnonzero(np.logical_and(labels < 0, scene.is_valid.reshape(-1)))
        if len(pending) > 0:
            labels[pending] = self._best_visible(scene, views, pending)
        return labels.reshape(scene.height, scene.width)

    def _best_visible[M: CameraModel, S: SingleRotation](
        self, scene: OrthoSurface, views: Sequence[OrthoView[M, S]], cells: Int64Array
    ) -> Int64Array:
        """Return the view of highest score that sees each cell, -1 for none."""
        scorer = ViewScorer(self.data_term)
        points = scene.points(cells)
        slopes = scene.slopes(cells)
        entries: list[Int64Array] = []
        entry_views: list[Int64Array] = []
        entry_scores: list[Float64Array] = []
        for index, view in enumerate(views):
            pixels, is_seen = view.observe(points)
            scores = scorer.scores(view, points, slopes, pixels, scene.cell_size)
            keep = np.flatnonzero(np.logical_and(is_seen, scores > 0.0))
            entries.append(keep)
            entry_views.append(np.full(len(keep), index, dtype=np.int64))
            entry_scores.append(scores[keep])
        owners = np.concatenate([np.zeros(0, dtype=np.int64), *entries])
        owner_views = np.concatenate([np.zeros(0, dtype=np.int64), *entry_views])
        owner_scores = np.concatenate([np.zeros(0, dtype=np.float64), *entry_scores])
        # Candidates of every cell by decreasing score; round k tries the k-th.
        order = np.lexsort((-owner_scores, owners))
        owners, owner_views = owners[order], owner_views[order]
        is_first = np.ones(len(owners), dtype=np.bool_)
        is_first[1:] = np.not_equal(owners[1:], owners[:-1])
        positions = np.arange(len(owners), dtype=np.int64)
        ranks = positions - np.maximum.accumulate(np.where(is_first, positions, 0))
        result = np.full(len(cells), -1, dtype=np.int64)
        for rank in range(int(np.max(ranks, initial=-1)) + 1):
            tried = np.flatnonzero(
                np.logical_and(np.equal(ranks, rank), result[owners] < 0)
            )
            if len(tried) == 0:
                break
            for chosen in self._present(owner_views[tried]):
                group = tried[np.equal(owner_views[tried], chosen)]
                visible = scene.field.is_visible(
                    points[owners[group]], views[chosen].camera_center
                )
                result[owners[group[visible]]] = chosen
        return result

    def _layer[M: CameraModel, S: SingleRotation](
        self,
        scene: OrthoSurface,
        view: OrthoView[M, S],
        index: int,
        labels: Int64Array,
        gains: Float64Array,
    ) -> ViewLayer:
        """Return a view's colors over its cells and the blender's margin."""
        margin, alignment = self.blender.margin, self.blender.alignment
        # Rows of nonzero come sorted; columns do not.
        own_rows, own_columns = np.nonzero(np.equal(labels, index))
        first_column = own_columns.item(np.argmin(own_columns))
        last_column = own_columns.item(np.argmax(own_columns))
        top = max(own_rows.item(0) - margin, 0) // alignment * alignment
        left = max(first_column - margin, 0) // alignment * alignment
        bottom = min(own_rows.item(-1) + margin + 1, scene.height)
        right = min(last_column + margin + 1, scene.width)
        window = (slice(top, bottom), slice(left, right))
        is_own = np.equal(labels[window], index)
        region = (
            maximum_filter(is_own, size=2 * margin + 1, mode="constant")
            if margin > 0
            else is_own
        )
        region = np.logical_and(region, scene.is_valid[window])
        rows, columns = np.nonzero(region)
        cells = (rows + top) * scene.width + columns + left
        is_seen = np.equal(labels.reshape(-1)[cells], index)
        others = np.flatnonzero(~is_seen)
        is_seen[others] = self._sees(scene, view, cells[others])
        pixels, _ = view.observe(scene.points(cells[is_seen]))
        shape = (bottom - top, right - left)
        colors = np.zeros((*shape, 3), dtype=np.float32)
        seen = np.zeros(shape, dtype=np.bool_)
        colors[rows[is_seen], columns[is_seen]] = ImageSampler(view.image).sample(
            pixels
        ) * gains.astype(np.float32)
        seen[rows[is_seen], columns[is_seen]] = True
        return ViewLayer(index, top, left, colors, seen)

    @staticmethod
    def _present(labels: Int64Array) -> list[int]:
        """Return the distinct views among labels, without -1, in increasing order."""
        present = np.unique(labels[labels >= 0])
        return [int(present.item(index)) for index in range(len(present))]

    @staticmethod
    def _sees[M: CameraModel, S: SingleRotation](
        scene: OrthoSurface, view: OrthoView[M, S], cells: Int64Array
    ) -> BoolArray:
        """Return whether a view sees cells: inside its image, with a clear sight."""
        points = scene.points(cells)
        _, is_seen = view.observe(points)
        inside = np.flatnonzero(is_seen)
        is_seen[inside] = scene.field.is_visible(points[inside], view.camera_center)
        return is_seen
