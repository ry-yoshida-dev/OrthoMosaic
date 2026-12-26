from __future__ import annotations

from dataclasses import dataclass
from typing import override

import numpy as np
import torch
from array_type import BoolArray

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

    Parameters
    ----------
    cloth_resolution : float, default 2.0
        Spacing of the cloth particles in map units, rounded to a whole number of
        cells.
    rigidness : int, default 2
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
    device : Device, default Device.AUTO
        Device to simulate on.

    Raises
    ------
    ValueError
        If a value is out of range.
    """

    cloth_resolution: float = 2.0
    rigidness: int = 2
    time_step: float = 0.65
    gravity: float = 0.2
    damping: float = 0.01
    classification_threshold: float = 0.5
    max_iterations: int = 500
    displacement_tolerance: float = 0.005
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

    @override
    def classify(self, surface: Raster) -> BoolArray:
        """
        Return the ground cells.

        See :meth:`GroundFilter.classify`.
        """
        heights = self.filled_heights(surface)
        device = self.device.resolve()
        height, width = surface.grid.shape
        factor = max(1, round(self.cloth_resolution / surface.grid.cell_size))
        # The inverted surface, relative to its lowest point for 32-bit precision.
        base = float(np.max(heights)) if heights.size > 0 else 0.0
        inverted_cells = torch.as_tensor(
            base - heights, dtype=torch.float32, device=device
        )
        padded = torch.nn.functional.pad(
            inverted_cells[None, None],
            (0, -width % factor, 0, -height % factor),
            mode="replicate",
        )
        inverted = torch.nn.functional.max_pool2d(padded, factor)[0, 0]
        start = float(torch.max(inverted).item()) if inverted.numel() > 0 else 0.0
        cloth = torch.full_like(inverted, start + 1.0)
        previous = cloth.clone()
        is_movable = torch.ones_like(inverted, dtype=torch.bool)
        fall = self.gravity * self.time_step**2
        for _ in range(self.max_iterations):
            moved = cloth + (cloth - previous) * (1.0 - self.damping) - fall
            moved = torch.where(is_movable, moved, cloth)
            previous = cloth
            cloth = moved
            cloth = self._relaxed(cloth, is_movable)
            is_landed = cloth <= inverted
            cloth = torch.where(is_landed, inverted, cloth)
            is_movable = is_movable & ~is_landed
            step = torch.where(is_movable, torch.abs(cloth - previous), 0.0)
            if float(torch.max(step).item()) < self.displacement_tolerance and not bool(
                torch.all(is_movable).item()
            ):
                break
        # The cloth at every cell center, between the centers of its particles.
        cells = torch.nn.functional.interpolate(
            cloth[None, None], scale_factor=factor, mode="bilinear", align_corners=False
        )[0, 0, :height, :width]
        distance = np.asarray(
            torch.abs(cells - inverted_cells).cpu().numpy(), dtype=np.float64
        )
        return np.logical_and(
            surface.is_valid, distance <= self.classification_threshold
        )

    def _relaxed(self, cloth: torch.Tensor, is_movable: torch.Tensor) -> torch.Tensor:
        """
        Return the cloth after its springs pull once on every particle.

        As in the reference implementation, a spring between two movable particles
        moves each by 0.5 (1 - 0.4^r) of their height difference and a spring to a
        fixed particle moves the movable one by 1 - 0.7^r, r the rigidness: the
        effect of r relaxations. The springs split into four sets that share no
        particle, horizontal and vertical at even and odd offsets, so applying a set
        at once equals applying its springs one by one.
        """
        single = 1.0 - 0.7**self.rigidness
        double = 0.5 * (1.0 - 0.4**self.rigidness)
        for dim in (0, 1):
            length = cloth.shape[dim]
            for parity in (0, 1):
                first = torch.arange(parity, length - 1, 2, device=cloth.device)
                if len(first) == 0:
                    continue
                second = first + 1
                low = cloth.index_select(dim, first)
                high = cloth.index_select(dim, second)
                low_movable = is_movable.index_select(dim, first)
                high_movable = is_movable.index_select(dim, second)
                difference = high - low
                both = low_movable & high_movable
                low_step = torch.where(
                    both, double, torch.where(low_movable, single, 0.0)
                )
                high_step = torch.where(
                    both, double, torch.where(high_movable, single, 0.0)
                )
                cloth = cloth.index_copy(dim, first, low + low_step * difference)
                cloth = cloth.index_copy(dim, second, high - high_step * difference)
        return cloth
