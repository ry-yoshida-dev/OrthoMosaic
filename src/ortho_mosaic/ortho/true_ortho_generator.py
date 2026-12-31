from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field

import numpy as np
from array_type import BoolArray, Float32Array, Float64Array, Int64Array
from camera_parameter import CameraModel
from rotation import SingleRotation
from scipy.ndimage import find_objects, label, maximum_filter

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
       columns, finds the views that see it over the surface (:class:`SurfaceVisibilityTester`),
       their scores by the data term, and their colors.
    2. Exposure gains even out the views where they overlap.
    3. The labeler chooses a view at every node, by default with seams placed
       where the views agree.
    4. Every cell takes the view of its node if that view sees it; otherwise, at
       occlusion borders finer than the label grid, the best view that does.
    5. The sharp composite takes every cell's color from its view, with its gain;
       layers of every view over groups of its cells and the blender's margin,
       made one at a time, are blended into the image.

    Every view works only on the cells of its footprint, the map box its image
    covers between the lowest and highest surface heights, and every stage traces
    its lines of sight in large batches.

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
        scene = OrthoSurface.from_raster(
            surface, self.interpolation, self.clearance, self.device, self.chunk_size
        )
        boxes = self._footprints(scene, views)
        candidates = self._candidates(scene, views, boxes)
        gains = self.compensator.gains(candidates)
        candidates = candidates.with_colors(
            candidates.colors * gains[candidates.views].astype(np.float32)
        )
        node_rows, node_columns = scene.node_axes(self.label_stride)
        node_labels = self.labeler.label(
            candidates, (len(node_rows), len(node_columns))
        )
        labels = self._cell_labels(scene, views, boxes, node_labels, len(node_columns))
        flat = labels.reshape(-1)
        order, starts = self._grouped(flat, len(views))
        sharp = np.zeros((scene.height * scene.width, 3), dtype=np.float32)
        for index, view in enumerate(views):
            cells = order[starts.item(index + 1) : starts.item(index + 2)]
            pixels, _ = view.observe(scene.points(cells))
            colors = ImageSampler(view.image).sample(pixels)
            sharp[cells] = colors * gains[index, :].astype(np.float32)
        sharp_image = sharp.reshape(scene.height, scene.width, 3)
        layers = self._layers(scene, views, order, starts, gains, sharp_image)
        colors = self.blender.blend(labels, sharp_image, layers)
        is_valid = labels >= 0
        colors[~is_valid] = 0.0
        return TrueOrtho(
            image=Raster(surface.grid, colors, is_valid), labels=labels, gains=gains
        )

    @staticmethod
    def _footprints[M: CameraModel, S: SingleRotation](
        scene: OrthoSurface, views: Sequence[OrthoView[M, S]]
    ) -> list[tuple[slice[int, int, None], slice[int, int, None]]]:
        """Return the rows and columns every view may see, all of them if unbounded."""
        heights = scene.heights
        lowest = float(np.min(heights))
        highest = float(np.max(heights))
        everything = (slice(0, scene.height), slice(0, scene.width))
        boxes: list[tuple[slice[int, int, None], slice[int, int, None]]] = []
        for view in views:
            box = view.footprint(lowest, highest)
            boxes.append(everything if box is None else scene.cell_range(*box))
        return boxes

    def _candidates[M: CameraModel, S: SingleRotation](
        self,
        scene: OrthoSurface,
        views: Sequence[OrthoView[M, S]],
        boxes: list[tuple[slice[int, int, None], slice[int, int, None]]],
    ) -> OrthoCandidates:
        """Return the views that see every node, with their scores and colors."""
        node_rows, node_columns = scene.node_axes(self.label_stride)
        is_valid = scene.is_valid.reshape(-1)
        found_nodes: list[Int64Array] = []
        found_views: list[Int64Array] = []
        found_scores: list[Float64Array] = []
        found_colors: list[Float32Array] = []
        scorer = ViewScorer(self.data_term)
        for index, (view, (rows, columns)) in enumerate(zip(views, boxes, strict=True)):
            # The nodes inside the footprint form a block of the label grid.
            row_ends = np.searchsorted(node_rows, [rows.start, rows.stop])
            column_ends = np.searchsorted(node_columns, [columns.start, columns.stop])
            block_rows = np.arange(row_ends.item(0), row_ends.item(1), dtype=np.int64)
            block_columns = np.arange(
                column_ends.item(0), column_ends.item(1), dtype=np.int64
            )
            nodes = (block_rows[:, None] * len(node_columns) + block_columns).reshape(
                -1
            )
            cells = (
                node_rows[block_rows][:, None] * scene.width
                + node_columns[block_columns]
            ).reshape(-1)
            is_kept = is_valid[cells]
            nodes, cells = nodes[is_kept], cells[is_kept]
            points = scene.points(cells)
            pixels, is_seen = view.observe(points)
            scores = scorer.scores(
                view, points, scene.slopes(cells), pixels, scene.cell_size
            )
            keep = np.flatnonzero(np.logical_and(is_seen, scores > 0.0))
            visible = scene.visibility_tester.is_visible(
                points[keep], view.camera_center
            )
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
        boxes: list[tuple[slice[int, int, None], slice[int, int, None]]],
        node_labels: Int64Array,
        node_column_count: int,
    ) -> Int64Array:
        """Return the view of every cell: its node's if it sees it, else the best."""
        stride = self.label_stride
        rows = np.arange(scene.height, dtype=np.int64) // stride
        columns = np.arange(scene.width, dtype=np.int64) // stride
        nodes = rows[:, None] * node_column_count + columns[None, :]
        labels = np.where(scene.is_valid, node_labels[nodes], -1).reshape(-1)
        order, starts = self._grouped(labels, len(views))
        for index, view in enumerate(views):
            cells = order[starts.item(index + 1) : starts.item(index + 2)]
            if len(cells) > 0:
                labels[cells[~self._sees(scene, view, cells)]] = -1
        pending = np.flatnonzero(np.logical_and(labels < 0, scene.is_valid.reshape(-1)))
        if len(pending) > 0:
            labels[pending] = self._best_visible(scene, views, boxes, pending)
        return labels.reshape(scene.height, scene.width)

    def _best_visible[M: CameraModel, S: SingleRotation](
        self,
        scene: OrthoSurface,
        views: Sequence[OrthoView[M, S]],
        boxes: list[tuple[slice[int, int, None], slice[int, int, None]]],
        cells: Int64Array,
    ) -> Int64Array:
        """Return the view of highest score that sees each cell, -1 for none."""
        scorer = ViewScorer(self.data_term)
        points = scene.points(cells)
        cell_rows = cells // scene.width
        cell_columns = cells % scene.width
        entries: list[Int64Array] = []
        entry_views: list[Int64Array] = []
        entry_scores: list[Float64Array] = []
        for index, (view, (rows, columns)) in enumerate(zip(views, boxes, strict=True)):
            inside = np.flatnonzero(
                np.logical_and(
                    np.logical_and(cell_rows >= rows.start, cell_rows < rows.stop),
                    np.logical_and(
                        cell_columns >= columns.start, cell_columns < columns.stop
                    ),
                )
            )
            pixels, is_seen = view.observe(points[inside])
            scores = scorer.scores(
                view,
                points[inside],
                scene.slopes(cells[inside]),
                pixels,
                scene.cell_size,
            )
            keep = np.flatnonzero(np.logical_and(is_seen, scores > 0.0))
            entries.append(inside[keep])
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
        centers = np.stack([view.camera_center for view in views]) if views else None
        result = np.full(len(cells), -1, dtype=np.int64)
        for rank in range(int(np.max(ranks, initial=-1)) + 1):
            tried = np.flatnonzero(
                np.logical_and(np.equal(ranks, rank), result[owners] < 0)
            )
            if len(tried) == 0 or centers is None:
                break
            # One batch for every view of this round.
            visible = scene.visibility_tester.is_visible(
                points[owners[tried]], centers[owner_views[tried]]
            )
            result[owners[tried[visible]]] = owner_views[tried[visible]]
        return result

    def _layers[M: CameraModel, S: SingleRotation](
        self,
        scene: OrthoSurface,
        views: Sequence[OrthoView[M, S]],
        order: Int64Array,
        starts: Int64Array,
        gains: Float64Array,
        sharp: Float32Array,
    ) -> Iterator[ViewLayer]:
        """
        Yield the layers of every view, one group of its cells at a time.

        A view's cells dilated by the blender's margin split into connected
        regions, each a layer with its own window; the view's lines of sight over
        all its regions are traced in one batch.
        """
        margin, alignment = self.blender.margin, self.blender.alignment
        for index, view in enumerate(views):
            cells = order[starts.item(index + 1) : starts.item(index + 2)]
            if len(cells) == 0:
                continue
            own_rows = cells // scene.width
            own_columns = cells % scene.width
            first_column = own_columns.item(np.argmin(own_columns))
            last_column = own_columns.item(np.argmax(own_columns))
            top = max(own_rows.item(np.argmin(own_rows)) - margin, 0)
            top = top // alignment * alignment
            left = max(first_column - margin, 0) // alignment * alignment
            bottom = min(own_rows.item(np.argmax(own_rows)) + margin + 1, scene.height)
            right = min(last_column + margin + 1, scene.width)
            window = (slice(top, bottom), slice(left, right))
            shape = (bottom - top, right - left)
            is_own = np.zeros(shape, dtype=np.bool_)
            is_own[own_rows - top, own_columns - left] = True
            region = (
                maximum_filter(is_own, size=2 * margin + 1, mode="constant")
                if margin > 0
                else is_own
            )
            # Windows keep the whole margin, invalid cells too: blenders read it all.
            others = np.logical_and(region & scene.is_valid[window], ~is_own)
            other_rows, other_columns = np.nonzero(others)
            other_cells = (other_rows + top) * scene.width + other_columns + left
            is_seen = is_own.copy()
            colors = np.where(is_own[:, :, None], sharp[window], np.float32(0.0))
            sees = self._sees(scene, view, other_cells)
            seen_rows, seen_columns = other_rows[sees], other_columns[sees]
            is_seen[seen_rows, seen_columns] = True
            pixels, _ = view.observe(scene.points(other_cells[sees]))
            colors[seen_rows, seen_columns] = ImageSampler(view.image).sample(
                pixels
            ) * gains[index, :].astype(np.float32)
            regions, _ = label(region)
            regions = np.asarray(regions, dtype=np.int64)
            for number, found in enumerate(find_objects(regions), start=1):
                if found is None:
                    continue
                row_slice, column_slice = found
                first_row = int(row_slice.start) // alignment * alignment
                first_col = int(column_slice.start) // alignment * alignment
                part = (
                    slice(first_row, int(row_slice.stop)),
                    slice(first_col, int(column_slice.stop)),
                )
                is_member = np.equal(regions[part], number)
                yield ViewLayer(
                    index,
                    top + first_row,
                    left + first_col,
                    colors[part],
                    np.logical_and(is_seen[part], is_member),
                    np.logical_and(is_own[part], is_member),
                )

    @staticmethod
    def _grouped(labels: Int64Array, view_count: int) -> tuple[Int64Array, Int64Array]:
        """
        Return flat cells grouped by view, and where every group starts.

        Group 0 holds the cells without a view, group v + 1 those of view v; the
        cells of view v are order[starts[v + 1] : starts[v + 2]].
        """
        order = np.argsort(labels, kind="stable").astype(np.int64)
        counts = np.bincount(labels + 1, minlength=view_count + 1)
        starts = np.concatenate([np.zeros(1, dtype=np.int64), np.cumsum(counts)])
        return order, starts

    @staticmethod
    def _sees[M: CameraModel, S: SingleRotation](
        scene: OrthoSurface, view: OrthoView[M, S], cells: Int64Array
    ) -> BoolArray:
        """Return whether a view sees cells: inside its image, with a clear sight."""
        points = scene.points(cells)
        _, is_seen = view.observe(points)
        inside = np.flatnonzero(is_seen)
        is_seen[inside] = scene.visibility_tester.is_visible(
            points[inside], view.camera_center
        )
        return is_seen
