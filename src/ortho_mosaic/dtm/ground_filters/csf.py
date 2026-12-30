from __future__ import annotations

import math
from dataclasses import dataclass
from typing import override

import numpy as np
import scipy.sparse as sparse
import torch
from array_type import BoolArray, Float64Array, Int64Array
from scipy.ndimage import label
from scipy.sparse.csgraph import connected_components

from ...device import Device
from ...raster.raster import Raster
from ..ground_filter import GroundFilter


@dataclass(frozen=True)
class CsfGroundFilter(GroundFilter):
    """
    Cloth simulation filter (Zhang et al., 2016).

    The surface is turned upside down and a cloth of particles on a grid of the
    cloth resolution falls onto it under gravity. A particle that reaches the
    inverted surface, the lowest point of its cloth cell turned highest, sticks
    there; springs between neighboring particles pull the others, so the cloth
    drapes over the inverted ground but spans the pits that objects leave; a
    coarser cloth spans wider objects. Cells closer to the settled cloth,
    interpolated bilinearly, than the classification threshold are ground.

    As in the reference implementation, every particle has springs to its eight
    neighbors at distance one and the eight at distance two along rows, columns
    and diagonals, and every spring pulls twice per time step, once from each end.
    The cloth extends two particles beyond the surface, which repeats its border,
    and starts 0.05 above its highest point. After the simulation, the slope
    post-processing snaps to the surface the particles of large movable regions
    that connect, through neighbors of similar surface height, to a fixed
    particle, so slopes and hills the stiff cloth spans stay ground.

    The defaults are those of the reference implementation, except that its code
    multiplies the gravity by the squared time step twice; a gravity of 0.0845, 0.2
    times 0.65^2, reproduces its fall per step at the default time step.

    Parameters
    ----------
    cloth_resolution : float, default 1.0
        Spacing of the cloth particles in map units, rounded to a whole number of
        cells.
    rigidness : int, default 3
        Stiffness of the cloth, as spring relaxations per time step: 1 for steep
        terrain, 3 for flat.
    time_step : float, default 0.65
        Time step of the simulation.
    gravity : float, default 0.2
        Gravitational acceleration, in height units per squared time unit.
    damping : float, default 0.01
        Fraction of the velocity lost per step.
    classification_threshold : float, default 0.5
        Largest distance from the cloth of a ground cell.
    max_iterations : int, default 500
        Largest number of time steps.
    displacement_tolerance : float, default 0.005
        Largest particle step, in height units, at which the cloth has settled.
    is_slope_smoothed : bool, default True
        Whether to run the slope post-processing.
    smooth_threshold : float, default 0.3
        Largest surface height difference between neighbors along which the slope
        post-processing spreads.
    height_threshold : float, default math.inf
        Largest height of a particle above the surface that the slope
        post-processing snaps; the reference passes 9999, no limit.
    min_region_size : int, default 50
        Movable regions of more particles than this are post-processed.
    device : Device, default Device.AUTO
        Device to simulate on.

    Raises
    ------
    ValueError
        If a value is out of range.
    """

    cloth_resolution: float = 1.0
    rigidness: int = 3
    time_step: float = 0.65
    gravity: float = 0.2
    damping: float = 0.01
    classification_threshold: float = 0.5
    max_iterations: int = 500
    displacement_tolerance: float = 0.005
    is_slope_smoothed: bool = True
    smooth_threshold: float = 0.3
    height_threshold: float = math.inf
    min_region_size: int = 50
    device: Device = Device.AUTO

    def __post_init__(self) -> None:
        """Validate the settings."""
        if not self.cloth_resolution > 0.0:
            raise ValueError("Invalid cloth resolution: it must be positive.")
        if self.rigidness < 1:
            raise ValueError("Invalid rigidness: at least one pass.")
        if not (self.time_step > 0.0 and self.gravity > 0.0):
            raise ValueError(
                "Invalid dynamics: time step and gravity must be positive."
            )
        if not 0.0 <= self.damping < 1.0:
            raise ValueError("Invalid damping: it must be in [0, 1).")
        if not self.classification_threshold >= 0.0:
            raise ValueError("Invalid threshold: it must be nonnegative.")
        if self.max_iterations < 1:
            raise ValueError("Invalid iterations: at least one.")
        if not (self.smooth_threshold >= 0.0 and self.height_threshold >= 0.0):
            raise ValueError("Invalid slope thresholds: they must be nonnegative.")
        if self.min_region_size < 0:
            raise ValueError("Invalid region size: it must be nonnegative.")

    @override
    def classify(self, surface: Raster) -> BoolArray:
        """
        Return the ground cells.

        See :meth:`GroundFilter.classify`.
        """
        heights = self.filled_heights(surface)
        if heights.size == 0:
            return surface.is_valid.copy()
        device = self.device.resolve()
        height, width = surface.grid.shape
        factor = max(1, round(self.cloth_resolution / surface.grid.cell_size))
        # The inverted surface, relative to its lowest point for 32-bit precision.
        base = float(np.max(heights))
        inverted_cells = torch.as_tensor(
            base - heights, dtype=torch.float32, device=device
        )
        padded = torch.nn.functional.pad(
            inverted_cells[None, None],
            (0, -width % factor, 0, -height % factor),
            mode="replicate",
        )
        pooled = torch.nn.functional.max_pool2d(padded, factor)
        # Two particles of buffer on every side repeat the border.
        inverted = torch.nn.functional.pad(
            pooled, (_BUFFER, _BUFFER, _BUFFER, _BUFFER), mode="replicate"
        )[0, 0]
        rows, columns = int(inverted.shape[0]), int(inverted.shape[1])
        springs = self._springs(rows, columns, device)
        start = float(torch.max(inverted).item())
        cloth = torch.full_like(inverted, start + 0.05)
        previous = cloth.clone()
        is_movable = torch.ones_like(inverted, dtype=torch.bool)
        fall = self.gravity * self.time_step**2
        for _ in range(self.max_iterations):
            moved = cloth + (cloth - previous) * (1.0 - self.damping) - fall
            moved = torch.where(is_movable, moved, cloth)
            previous = cloth
            cloth = moved
            cloth = self._relaxed(cloth, is_movable, springs)
            is_landed = cloth <= inverted
            cloth = torch.where(is_landed, inverted, cloth)
            is_movable = is_movable & ~is_landed
            step = torch.where(is_movable, torch.abs(cloth - previous), 0.0)
            if float(torch.max(step).item()) < self.displacement_tolerance and not bool(
                torch.all(is_movable).item()
            ):
                break
        if self.is_slope_smoothed:
            cloth = torch.as_tensor(
                self._smoothed_slopes(
                    np.asarray(cloth.cpu().numpy(), dtype=np.float64),
                    np.asarray(inverted.cpu().numpy(), dtype=np.float64),
                    np.asarray(is_movable.cpu().numpy(), dtype=np.bool_),
                ),
                dtype=torch.float32,
                device=device,
            )
        # The cloth at every cell center, between the centers of its particles.
        offset = _BUFFER * factor
        cells = torch.nn.functional.interpolate(
            cloth[None, None], scale_factor=factor, mode="bilinear", align_corners=False
        )[0, 0, offset : offset + height, offset : offset + width]
        distance = np.asarray(
            torch.abs(cells - inverted_cells).cpu().numpy(), dtype=np.float64
        )
        return np.logical_and(
            surface.is_valid, distance <= self.classification_threshold
        )

    @staticmethod
    def _springs(
        rows: int, columns: int, device: torch.device
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """
        Return the springs of the cloth in sets that share no particle.

        Every offset splits by the parity of its particles' coordinate, divided by
        the offset's length, along an axis where the offset is longest: the first
        ends of one set then never are second ends of the same set.
        """
        row, column = np.divmod(np.arange(rows * columns, dtype=np.int64), columns)
        sets: list[tuple[torch.Tensor, torch.Tensor]] = []
        for row_step, column_step in _OFFSETS:
            length = max(abs(row_step), abs(column_step))
            along = row if abs(row_step) == length else column
            is_inside = np.logical_and(
                np.logical_and(row + row_step >= 0, row + row_step < rows),
                np.logical_and(
                    column + column_step >= 0, column + column_step < columns
                ),
            )
            for parity in (0, 1):
                first = np.flatnonzero(
                    np.logical_and(is_inside, np.equal((along // length) % 2, parity))
                )
                if len(first) == 0:
                    continue
                second = first + row_step * columns + column_step
                sets.append(
                    (
                        torch.as_tensor(first, device=device),
                        torch.as_tensor(second, device=device),
                    )
                )
        return sets

    def _smoothed_slopes(
        self, cloth: Float64Array, inverted: Float64Array, is_movable: BoolArray
    ) -> Float64Array:
        """
        Return the cloth after the slope post-processing of the reference.

        Candidates are movable particles of four-connected regions larger than the
        minimum size, within the height threshold of the surface. A candidate
        next to a fixed particle of similar surface height seeds; every candidate
        connected to a seed through neighbors of similar surface height snaps to
        the surface, the reach of the reference's breadth-first search.
        """
        rows, columns = len(cloth), int(np.size(cloth, 1))
        regions, _ = label(is_movable)
        regions = np.asarray(regions, dtype=np.int64)
        sizes = np.bincount(regions.reshape(-1))
        sizes[0] = 0
        is_candidate = np.logical_and(
            sizes[regions] > self.min_region_size,
            np.abs(cloth - inverted) < self.height_threshold,
        ).reshape(-1)
        flat = inverted.reshape(-1)
        fixed = ~is_movable.reshape(-1)
        index = np.arange(rows * columns, dtype=np.int64).reshape(rows, columns)
        pairs = (
            (index[:, :-1].reshape(-1), index[:, 1:].reshape(-1)),
            (index[:-1, :].reshape(-1), index[1:, :].reshape(-1)),
        )
        is_seed = np.zeros(rows * columns, dtype=np.bool_)
        firsts: list[Int64Array] = []
        seconds: list[Int64Array] = []
        for first, second in pairs:
            is_similar = np.abs(flat[first] - flat[second]) < self.smooth_threshold
            for a, b in ((first, second), (second, first)):
                seeds = a[
                    np.logical_and(
                        is_similar, np.logical_and(is_candidate[a], fixed[b])
                    )
                ]
                is_seed[seeds] = True
            is_linked = np.logical_and(
                is_similar, np.logical_and(is_candidate[first], is_candidate[second])
            )
            firsts.append(first[is_linked])
            seconds.append(second[is_linked])
        links = sparse.coo_array(
            (
                np.ones(sum(len(f) for f in firsts), dtype=np.int8),
                (np.concatenate(firsts), np.concatenate(seconds)),
            ),
            shape=(rows * columns, rows * columns),
        )
        _, components = connected_components(links, directed=False)
        is_reached = np.zeros(int(np.max(components, initial=0)) + 1, dtype=np.bool_)
        is_reached[components[is_seed]] = True
        is_snapped = np.logical_and(is_candidate, is_reached[components])
        result = cloth.reshape(-1).copy()
        result[is_snapped] = flat[is_snapped]
        return result.reshape(rows, columns)

    def _relaxed(
        self,
        cloth: torch.Tensor,
        is_movable: torch.Tensor,
        springs: list[tuple[torch.Tensor, torch.Tensor]],
    ) -> torch.Tensor:
        """
        Return the cloth after every spring pulls twice, once from each end.

        As in the reference implementation, a spring between two movable particles
        moves each by 0.5 (1 - 0.4^r) of their height difference and a spring to a
        fixed particle moves the movable one by 1 - 0.7^r, r the rigidness: the
        effect of r relaxations. The sets of springs share no particle, so applying
        a set at once equals applying its springs one by one.
        """
        single = 1.0 - 0.7**self.rigidness
        double = 0.5 * (1.0 - 0.4**self.rigidness)
        flat = cloth.reshape(-1).clone()
        movable = is_movable.reshape(-1)
        for _ in range(2):
            for first, second in springs:
                low, high = flat[first], flat[second]
                low_movable, high_movable = movable[first], movable[second]
                difference = high - low
                both = low_movable & high_movable
                low_step = torch.where(
                    both, double, torch.where(low_movable, single, 0.0)
                )
                high_step = torch.where(
                    both, double, torch.where(high_movable, single, 0.0)
                )
                flat[first] = low + low_step * difference
                flat[second] = high - high_step * difference
        return flat.reshape(cloth.shape)


_BUFFER = 2
"""Particles of cloth beyond the surface on every side, as in the reference."""

_OFFSETS = ((0, 1), (1, 0), (1, 1), (1, -1), (0, 2), (2, 0), (2, 2), (2, -2))
"""Row and column offsets of the springs: distance one and two, with diagonals."""
