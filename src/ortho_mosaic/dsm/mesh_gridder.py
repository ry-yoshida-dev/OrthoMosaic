from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from array_type import Float64Array, Int64Array

from ..device import Device
from ..raster.raster import Raster
from ..raster.raster_grid import RasterGrid


@dataclass(frozen=True)
class MeshGridder:
    """
    Elevation raster of a triangle mesh: its highest surface above every cell center.

    Every face is scan converted in plan view: a cell center inside its projection
    on the map plane takes the height of the face there, interpolated exactly, and
    every cell keeps the highest. Faces seen edge-on from above, such as vertical
    walls, cover no center; the faces at their top edges give the height. Cells
    under no face stay invalid. Coordinates are taken relative to the grid and the
    lowest vertex, so 32-bit floats keep sub-millimeter precision.

    Parameters
    ----------
    device : Device, default Device.AUTO
        Device to compute on.
    chunk_size : int, default 1 << 24
        Cell centers tested at once; it bounds the memory.

    Raises
    ------
    ValueError
        If the chunk size is below one.
    """

    device: Device = Device.AUTO
    chunk_size: int = 1 << 24

    def __post_init__(self) -> None:
        """Validate the chunk size."""
        if self.chunk_size < 1:
            raise ValueError("Invalid chunk size: at least one.")

    def grid(
        self, vertices: Float64Array, faces: Int64Array, grid: RasterGrid
    ) -> Raster:
        """
        Return the highest surface height at every cell center.

        Parameters
        ----------
        vertices : Float64Array
            Map x, y and height of every vertex, (V, 3).
        faces : Int64Array
            Vertex indices of every triangle, (F, 3).
        grid : RasterGrid
            The grid.

        Returns
        -------
        Raster
            Heights as float64, valid under the mesh.

        Raises
        ------
        ValueError
            If the arrays have the wrong shape or a face refers to no vertex.
        """
        vertices = np.asarray(vertices, dtype=np.float64)
        faces = np.asarray(faces, dtype=np.int64)
        if (
            vertices.ndim != 2
            or np.size(vertices, 1) != 3
            or not np.all(np.isfinite(vertices))
        ):
            raise ValueError("Invalid vertices: finite, shape (V, 3).")
        if faces.ndim != 2 or np.size(faces, 1) != 3:
            raise ValueError("Invalid faces: shape (F, 3).")
        if np.any(faces < 0) or np.any(faces >= len(vertices)):
            raise ValueError("Invalid faces: they must index existing vertices.")
        values = np.zeros(grid.cell_count, dtype=np.float64)
        is_valid = np.zeros(grid.cell_count, dtype=np.bool_)
        if len(faces) == 0 or grid.cell_count == 0:
            return Raster(
                grid, values.reshape(grid.shape), is_valid.reshape(grid.shape)
            )
        device = self.device.resolve()
        base = float(np.min(vertices[:, 2]))
        local = np.concatenate(
            [grid.to_cells(vertices[:, :2]), vertices[:, 2:] - base], axis=1
        )
        corners = torch.as_tensor(local[faces], dtype=torch.float32, device=device)
        lower = torch.ceil(torch.amin(corners[:, :, :2], dim=1) - 0.5).to(torch.int64)
        upper = torch.floor(torch.amax(corners[:, :, :2], dim=1) - 0.5).to(torch.int64)
        lower = torch.clamp(lower, min=0)
        upper = torch.minimum(
            upper, torch.tensor([grid.width - 1, grid.height - 1], device=device)
        )
        spans = torch.clamp(upper - lower + 1, min=0)
        counts = spans[:, 0] * spans[:, 1]
        ends = np.asarray(torch.cumsum(counts, dim=0).cpu().numpy(), dtype=np.int64)
        heights = torch.full(
            (grid.cell_count,), -torch.inf, dtype=torch.float32, device=device
        )
        begins = torch.cumsum(counts, dim=0) - counts
        total = ends.item(-1)
        for first in range(0, total, self.chunk_size):
            last = min(first + self.chunk_size, total)
            # Faces with a center in the chunk; the outer ones may be cut by it.
            chunk = slice(
                int(np.searchsorted(ends, first, "right")),
                int(np.searchsorted(ends, last, "left")) + 1,
            )
            index, height = self._fragments(
                grid.width,
                corners[chunk],
                lower[chunk],
                spans[chunk],
                begins[chunk],
                torch.arange(first, last, device=device),
            )
            _ = heights.scatter_reduce_(0, index, height, reduce="amax")
        top = np.asarray(heights.cpu().numpy(), dtype=np.float64)
        is_valid = np.isfinite(top)
        values[is_valid] = top[is_valid] + base
        return Raster(grid, values.reshape(grid.shape), is_valid.reshape(grid.shape))

    @staticmethod
    def _fragments(
        width: int,
        corners: torch.Tensor,
        lower: torch.Tensor,
        spans: torch.Tensor,
        begins: torch.Tensor,
        centers: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Return the cell index and face height of the centers inside their faces.

        Centers are numbered over the boxes of all faces in turn, the box of every
        face beginning at its number in begins.
        """
        owner = torch.searchsorted(begins, centers, right=True) - 1
        local = centers - begins[owner]
        columns = spans[owner, 0]
        x = lower[owner, 0] + local % columns
        y = lower[owner, 1] + torch.div(local, columns, rounding_mode="floor")
        a = corners[owner, 0]
        to_b = corners[owner, 1] - a
        to_c = corners[owner, 2] - a
        to_p = torch.stack([x, y], dim=1).to(corners.dtype) + 0.5 - a[:, :2]
        area = to_b[:, 0] * to_c[:, 1] - to_b[:, 1] * to_c[:, 0]
        weight_b = (to_p[:, 0] * to_c[:, 1] - to_p[:, 1] * to_c[:, 0]) / area
        weight_c = (to_b[:, 0] * to_p[:, 1] - to_b[:, 1] * to_p[:, 0]) / area
        weight_a = 1.0 - weight_b - weight_c
        is_inside = (
            (area != 0.0) & (weight_a >= 0.0) & (weight_b >= 0.0) & (weight_c >= 0.0)
        )
        inside = torch.nonzero(is_inside).reshape(-1)
        height = (
            a[inside, 2]
            + weight_b[inside] * to_b[inside, 2]
            + weight_c[inside] * to_c[inside, 2]
        )
        return y[inside] * width + x[inside], height
