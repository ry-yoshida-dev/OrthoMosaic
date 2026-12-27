from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as functional
from array_type import BoolArray, Float64Array

from ..device import Device
from ..raster.raster import Raster
from .surface_interpolation import SurfaceInterpolation


@dataclass(frozen=True, eq=False)
class SurfaceVisibilityTester:
    """
    Test lines of sight over a surface model, by ray marching through a max-mipmap.

    A point on the surface sees an eye if the segment between them never passes
    below the surface by more than the clearance. Each ray walks the patches of the
    surface along its plan-view path through a pyramid of block maxima: a block
    whose maximum lies below the ray over the block is crossed in one step and the
    next step tries the coarser level; otherwise the ray descends a level. In a
    single patch the test is exact: a flat column blocks the ray if the ray dips
    below its top, and on a bilinear patch, between four cell centers, the height
    above the ray is a quadratic along the path whose maximum on the crossed span
    is found in closed form, so slopes facing away from the eye hide their own
    points. The walk stops once the ray is above the highest surface, leaves the
    grid, or reaches the eye. Invalid cells take the lowest valid height, so holes
    never occlude. Heights are measured in cells, relative to the lowest height;
    64-bit floats are used except on MPS, which has only 32-bit ones.

    Parameters
    ----------
    surface : Raster
        Surface heights, single band.
    interpolation : SurfaceInterpolation, default SurfaceInterpolation.NEAREST
        The surface the heights stand for.
    clearance : float, default 0.01
        Height in cells by which the surface must rise above a ray to block it; it
        absorbs rounding at the ray's own start.
    device : Device, default Device.AUTO
        Device to compute on.
    chunk_size : int, default 1 << 20
        Rays marched at once; it bounds the memory.

    Raises
    ------
    ValueError
        If the surface has several bands, no valid cell, or non-finite valid
        heights, the clearance is negative or not finite, or the chunk size is
        below one.
    """

    surface: Raster
    interpolation: SurfaceInterpolation = SurfaceInterpolation.NEAREST
    clearance: float = 0.01
    device: Device = Device.AUTO
    chunk_size: int = 1 << 20
    _heights: torch.Tensor = field(init=False, repr=False)
    _maxima: torch.Tensor = field(init=False, repr=False)
    _offsets: list[int] = field(init=False, repr=False)
    _level_widths: list[int] = field(init=False, repr=False)
    _base: float = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Validate the surface and build the pyramid of block maxima."""
        values = np.asarray(self.surface.values, dtype=np.float64)
        is_valid = self.surface.is_valid
        if values.ndim != 2:
            raise ValueError("Invalid surface: a single band.")
        if not np.any(is_valid) or not np.all(np.isfinite(values[is_valid])):
            raise ValueError("Invalid surface: finite heights in some cells.")
        if not (np.isfinite(self.clearance) and self.clearance >= 0.0):
            raise ValueError("Invalid clearance: nonnegative and finite.")
        if self.chunk_size < 1:
            raise ValueError("Invalid chunk size: at least one.")
        device = self.device.resolve()
        dtype = torch.float32 if device.type == Device.MPS else torch.float64
        base = float(np.min(values[is_valid]))
        cell = self.surface.grid.cell_size
        local = np.where(is_valid, (values - base) / cell, 0.0)
        heights = torch.tensor(local, dtype=dtype, device=device)
        offsets = [0]
        widths: list[int] = []
        levels: list[torch.Tensor] = []
        # Patches: the cells themselves, or the squares between four cell centers.
        is_bilinear = self.interpolation == SurfaceInterpolation.BILINEAR
        if min(heights.shape) > (1 if is_bilinear else 0):
            level = heights[None, None]
            if is_bilinear:
                level = functional.max_pool2d(level, 2, stride=1)
            while True:
                levels.append(level.reshape(-1))
                widths.append(int(level.shape[3]))
                offsets.append(offsets[-1] + int(level.numel()))
                if level.shape[2] == 1 and level.shape[3] == 1:
                    break
                level = functional.max_pool2d(level, 2, stride=2, ceil_mode=True)
        maxima = (
            torch.cat(levels) if levels else torch.zeros(0, dtype=dtype, device=device)
        )
        object.__setattr__(self, "_heights", heights)
        object.__setattr__(self, "_maxima", maxima)
        object.__setattr__(self, "_offsets", offsets)
        object.__setattr__(self, "_level_widths", widths)
        object.__setattr__(self, "_base", base)

    def is_visible(self, points: Float64Array, eyes: Float64Array) -> BoolArray:
        """
        Return whether points see their eyes over the surface.

        Parameters
        ----------
        points : Float64Array
            Map x, y and height of points on the surface, (P, 3), usually cell
            centers at the surface height; points just beyond the patches, such
            as border cell centers after rounding, are moved onto them.
        eyes : Float64Array
            Map x, y and height of one eye for all points, (3,), such as a camera
            center, or of the eye of every point, (P, 3).

        Returns
        -------
        BoolArray
            Whether no part of the surface blocks the segment to the eye, (P,).

        Raises
        ------
        ValueError
            If the points are not (P, 3), the eyes neither (3,) nor (P, 3), or a
            coordinate is not finite.
        """
        points = np.asarray(points, dtype=np.float64)
        eyes = np.asarray(eyes, dtype=np.float64)
        if points.ndim != 2 or np.size(points, 1) != 3:
            raise ValueError("Invalid points: shape (P, 3).")
        if eyes.shape not in ((3,), (len(points), 3)):
            raise ValueError("Invalid eyes: shape (3,) or (P, 3).")
        if not (np.all(np.isfinite(points)) and np.all(np.isfinite(eyes))):
            raise ValueError("Invalid points: finite coordinates.")
        result = np.ones(len(points), dtype=np.bool_)
        if len(points) == 0 or len(self._level_widths) == 0:
            return result
        eyes = np.broadcast_to(eyes, points.shape)
        grid = self.surface.grid
        cell = grid.cell_size
        # Patch coordinates: bilinear patches start at the first cell center.
        is_bilinear = self.interpolation == SurfaceInterpolation.BILINEAR
        shift = 0.5 if is_bilinear else 0.0
        limits = np.array(
            [grid.width - int(is_bilinear), grid.height - int(is_bilinear)],
            dtype=np.float64,
        )
        starts = np.concatenate(
            [
                np.clip(grid.to_cells(points[:, :2]) - shift, 0.0, limits),
                (points[:, 2:] - self._base) / cell,
            ],
            axis=1,
        )
        targets = np.concatenate(
            [grid.to_cells(eyes[:, :2]) - shift, (eyes[:, 2:] - self._base) / cell],
            axis=1,
        )
        for start in range(0, len(points), self.chunk_size):
            stop = min(start + self.chunk_size, len(points))
            result[start:stop] = self._march(starts[start:stop], targets[start:stop])
        return result

    def _march(self, starts: Float64Array, targets: Float64Array) -> BoolArray:
        """
        Return whether rays from patch coordinates reach their targets, (P,).

        Finished rays stay in the batch, frozen, and the batch is compacted every
        few iterations, so the device is synchronized rarely.
        """
        heights, maxima = self._heights, self._maxima
        device, dtype = heights.device, heights.dtype
        is_bilinear = self.interpolation == SurfaceInterpolation.BILINEAR
        # Number of patch rows and columns.
        rows = int(heights.shape[0]) - int(is_bilinear)
        columns = int(heights.shape[1]) - int(is_bilinear)
        origins = torch.tensor(starts, dtype=dtype, device=device)
        eyes = torch.tensor(targets, dtype=dtype, device=device)
        offsets = eyes[:, :2] - origins[:, :2]
        lengths = torch.sqrt(torch.sum(offsets * offsets, dim=1))
        is_vertical = lengths <= 1e-9
        safe = torch.where(is_vertical, torch.ones_like(lengths), lengths)
        directions = offsets / safe[:, None]
        slopes = (eyes[:, 2] - origins[:, 2]) / safe
        top = len(self._level_widths) - 1
        level_offsets = torch.tensor(self._offsets[:-1], device=device)
        level_widths = torch.tensor(self._level_widths, device=device)
        # A step shorter than rounding could not move the ray forward.
        least_step = 4.0 * torch.finfo(dtype).eps * float(max(rows, columns))
        is_occluded = torch.zeros(len(origins), dtype=torch.bool, device=device)
        active = torch.nonzero(~is_vertical).reshape(-1)
        distances = torch.zeros(len(active), dtype=dtype, device=device)
        levels = torch.zeros(len(active), dtype=torch.int64, device=device)
        is_done = torch.zeros(len(active), dtype=torch.bool, device=device)
        is_hit = torch.zeros(len(active), dtype=torch.bool, device=device)
        iteration = 0
        while len(active) > 0:
            origin = origins[active]
            direction = directions[active]
            slope = slopes[active]
            end = lengths[active]
            u = origin[:, 0] + distances * direction[:, 0]
            v = origin[:, 1] + distances * direction[:, 1]
            sizes = torch.pow(2.0, levels.to(dtype))
            column = self._block(u / sizes, direction[:, 0])
            row = self._block(v / sizes, direction[:, 1])
            finest_column = self._block(u, direction[:, 0])
            finest_row = self._block(v, direction[:, 1])
            is_outside = (
                (finest_column < 0)
                | (finest_column >= columns)
                | (finest_row < 0)
                | (finest_row >= rows)
            )
            exits = distances + torch.minimum(
                self._exit(u, direction[:, 0], column, sizes),
                self._exit(v, direction[:, 1], row, sizes),
            )
            exits = torch.minimum(torch.maximum(exits, distances + least_step), end)
            entry_height = origin[:, 2] + slope * distances
            exit_height = origin[:, 2] + slope * exits
            lowest = torch.minimum(entry_height, exit_height)
            block = level_offsets[levels] + row.clamp(min=0) * level_widths[levels]
            block = block + column.clamp(min=0)
            block = block.clamp(max=len(maxima) - 1)
            # Clear of the block if no part of the ray is below its top minus the
            # clearance.
            is_skipped = lowest >= maxima[block] - self.clearance
            is_finest = (~is_skipped) & (levels == 0) & ~is_outside & ~is_done
            if is_bilinear:
                crosses = self._crosses(
                    heights,
                    finest_column.clamp(0, columns - 1),
                    finest_row.clamp(0, rows - 1),
                    u,
                    v,
                    direction,
                    slope,
                    entry_height,
                    exits - distances,
                )
                hits = is_finest & crosses
            else:
                # A flat column below the ray's lowest point blocks it outright.
                hits = is_finest
            is_advanced = (is_skipped | is_finest) & ~hits & ~is_done
            finished = is_outside | hits | (is_advanced & (exits >= end))
            is_hit = is_hit | (hits & ~is_done)
            is_done = is_done | finished
            distances = torch.where(is_advanced, exits, distances)
            levels = torch.where(
                is_done,
                levels,
                torch.where(
                    is_advanced,
                    torch.clamp(levels + 1, max=top),
                    torch.clamp(levels - 1, min=0),
                ),
            )
            iteration += 1
            if iteration % _COMPACTION_PERIOD == 0:
                is_occluded[active[is_hit]] = True
                keep = ~is_done
                active, distances, levels = active[keep], distances[keep], levels[keep]
                is_done, is_hit = is_done[keep], is_hit[keep]
        return np.asarray(~is_occluded.cpu().numpy(), dtype=np.bool_)

    @staticmethod
    def _block(position: torch.Tensor, direction: torch.Tensor) -> torch.Tensor:
        """Return the block a ray enters at a position, the one ahead on a border."""
        return torch.where(
            direction >= 0.0, torch.floor(position), torch.ceil(position) - 1.0
        ).to(torch.int64)

    @staticmethod
    def _exit(
        position: torch.Tensor,
        direction: torch.Tensor,
        block: torch.Tensor,
        sizes: torch.Tensor,
    ) -> torch.Tensor:
        """Return the distance along a ray to the far border of its block on an axis."""
        border = torch.where(direction >= 0.0, block + 1, block).to(position.dtype)
        is_moving = direction != 0.0
        safe = torch.where(is_moving, direction, torch.ones_like(direction))
        return torch.where(
            is_moving,
            (border * sizes - position) / safe,
            torch.full_like(position, torch.inf),
        )

    def _crosses(
        self,
        heights: torch.Tensor,
        column: torch.Tensor,
        row: torch.Tensor,
        u: torch.Tensor,
        v: torch.Tensor,
        direction: torch.Tensor,
        slope: torch.Tensor,
        entry_height: torch.Tensor,
        span: torch.Tensor,
    ) -> torch.Tensor:
        """Return whether the bilinear patch of a dual cell rises above a ray span."""
        corner = heights[row, column]
        right = heights[row, column + 1]
        below = heights[row + 1, column]
        diagonal = heights[row + 1, column + 1]
        along_u = right - corner
        along_v = below - corner
        twist = corner - right - below + diagonal
        a = u - column.to(u.dtype)
        b = v - row.to(v.dtype)
        du, dv = direction[:, 0], direction[:, 1]
        # Height above the ray at distance t into the span: q2 t^2 + q1 t + q0.
        q0 = corner + along_u * a + along_v * b + twist * a * b - entry_height
        q1 = along_u * du + along_v * dv + twist * (a * dv + b * du) - slope
        q2 = twist * du * dv
        at_end = q0 + span * (q1 + span * q2)
        is_peaked = q2 < 0.0
        safe = torch.where(is_peaked, q2, -torch.ones_like(q2))
        vertex = torch.clamp(-q1 / (2.0 * safe), min=0.0)
        vertex = torch.minimum(vertex, span)
        at_vertex = torch.where(
            is_peaked, q0 + vertex * (q1 + vertex * q2), torch.full_like(q0, -torch.inf)
        )
        highest = torch.maximum(torch.maximum(q0, at_end), at_vertex)
        return highest > self.clearance


_COMPACTION_PERIOD = 8
"""Iterations between compactions of the rays still marching."""
