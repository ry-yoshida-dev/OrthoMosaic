from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import Float64Array
from camera_parameter import CameraModel
from rotation import SingleRotation

from .data_term import DataTerm
from .ortho_view import OrthoView


@dataclass(frozen=True)
class ViewScorer:
    """
    Score of a view at surface points by a data term.

    Parameters
    ----------
    data_term : DataTerm, default DataTerm.GROUND_RESOLUTION
        What the score measures.
    """

    data_term: DataTerm = DataTerm.GROUND_RESOLUTION

    def scores[M: CameraModel, S: SingleRotation](
        self,
        view: OrthoView[M, S],
        points: Float64Array,
        slopes: Float64Array,
        pixels: Float64Array,
        cell_size: float,
    ) -> Float64Array:
        """
        Return the score of a view at surface points.

        Parameters
        ----------
        view : OrthoView[M, S]
            The view.
        points : Float64Array
            Surface points in the map frame, (P, 3).
        slopes : Float64Array
            Height gradient along map x and y at the points, (P, 2).
        pixels : Float64Array
            Projections of the points, (P, 2), as :meth:`OrthoView.observe` gives.
        cell_size : float
            Side of a cell in map units.

        Returns
        -------
        Float64Array
            Scores, (P,); zero or less for a surface seen from behind.
        """
        match self.data_term:
            case DataTerm.GROUND_RESOLUTION:
                # The patch spanned by one cell along x and y on the tangent plane.
                along_x = points.copy()
                along_x[:, 0] += cell_size
                along_x[:, 2] += cell_size * slopes[:, 0]
                along_y = points.copy()
                along_y[:, 1] += cell_size
                along_y[:, 2] += cell_size * slopes[:, 1]
                pixels_x, _ = view.to_corner_pixels(along_x)
                pixels_y, _ = view.to_corner_pixels(along_y)
                first = pixels_x - pixels
                second = pixels_y - pixels
                # Image rows run down, so a front-facing patch turns clockwise.
                area = first[:, 1] * second[:, 0] - first[:, 0] * second[:, 1]
                return np.asarray(np.nan_to_num(area, nan=0.0), dtype=np.float64)
            case DataTerm.VERTICAL_ANGLE:
                sight = self._sight(view, points)
                front = np.sum(sight * self._normals(slopes), axis=1)
                return np.where(front > 0.0, sight[:, 2], 0.0)
            case DataTerm.NORMAL_ANGLE:
                sight = self._sight(view, points)
                return np.asarray(
                    np.sum(sight * self._normals(slopes), axis=1), dtype=np.float64
                )

    @staticmethod
    def _sight[M: CameraModel, S: SingleRotation](
        view: OrthoView[M, S], points: Float64Array
    ) -> Float64Array:
        """Return unit directions from points to the camera, (P, 3)."""
        sight = view.camera_center[None, :] - points
        lengths = np.sqrt(np.sum(sight * sight, axis=1, keepdims=True))
        return sight / np.maximum(lengths, 1e-300)

    @staticmethod
    def _normals(slopes: Float64Array) -> Float64Array:
        """Return unit upward normals of the surface, (P, 3)."""
        normals = np.concatenate([-slopes, np.ones((len(slopes), 1))], axis=1)
        lengths = np.sqrt(np.sum(normals * normals, axis=1, keepdims=True))
        return np.asarray(normals / lengths, dtype=np.float64)
