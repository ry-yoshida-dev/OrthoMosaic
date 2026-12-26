from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import BoolArray, Float32Array, Int64Array
from scipy.ndimage import convolve1d

from ..blender import Blender
from ..view_layer import ViewLayer

# The binomial kernel of the Burt-Adelson pyramids.
_KERNEL = np.array([1.0, 4.0, 6.0, 4.0, 1.0], dtype=np.float32) / 16.0


@dataclass(frozen=True)
class MultibandBlender(Blender):
    """
    Multiband blending of the views across their seams (Burt and Adelson, 1983).

    Every view's colors split into a Laplacian pyramid, and its own region into a
    Gaussian pyramid of weights; every level of the composite is the weighted mean
    of the views' levels. Fine detail switches sharply at the seams while broad
    brightness differences fade over a width that doubles with every level. Cells a
    view does not see take the sharp composite of the label map before its pyramid
    is built, so hidden colors never enter the result and views that agree blend
    without loss; cells without a view are filled by push-pull interpolation.

    Parameters
    ----------
    level_count : int, default 5
        Number of band-pass levels; the coarsest band spans about 2^level_count
        cells.

    Raises
    ------
    ValueError
        If the level count is negative.
    """

    level_count: int = 5

    def __post_init__(self) -> None:
        """Validate the level count."""
        if self.level_count < 0:
            raise ValueError("Invalid level count: nonnegative.")

    @property
    @override
    def margin(self) -> int:
        """Return the reach of the coarsest Gaussian level."""
        return 1 << (self.level_count + 1)

    @property
    @override
    def alignment(self) -> int:
        """Return the cell span of the coarsest level, so all pyramids share cells."""
        return 1 << self.level_count

    @override
    def blend(self, labels: Int64Array, layers: Sequence[ViewLayer]) -> Float32Array:
        """
        Return the multiband composite.

        See :meth:`Blender.blend`.
        """
        height, width = len(labels), int(np.size(labels, 1))
        totals: list[Float32Array] = []
        weights: list[Float32Array] = []
        for level in range(self.level_count + 1):
            shape = (-(-height >> level), -(-width >> level))
            totals.append(np.zeros((*shape, 3), dtype=np.float32))
            weights.append(np.zeros(shape, dtype=np.float32))
        sharp = np.zeros((height, width, 3), dtype=np.float32)
        for layer in layers:
            window = layer.window
            is_own = np.equal(labels[window], layer.view)
            sharp[window][is_own] = layer.colors[is_own]
        sharp = self._filled(sharp, labels >= 0)
        for layer in layers:
            window = layer.window
            own = np.equal(labels[window], layer.view).astype(np.float32)
            colors = np.where(layer.is_seen[:, :, None], layer.colors, sharp[window])
            for level, (band, weight) in enumerate(
                zip(self._laplacian(colors), self._gaussian(own), strict=True)
            ):
                top, left = layer.top >> level, layer.left >> level
                rows = slice(top, top + len(weight))
                columns = slice(left, left + int(np.size(weight, 1)))
                totals[level][rows, columns] += weight[:, :, None] * band
                weights[level][rows, columns] += weight
        result = np.zeros_like(totals[-1])
        for level in range(self.level_count, -1, -1):
            mean = totals[level] / np.maximum(weights[level], 1e-12)[:, :, None]
            blended = np.asarray(
                np.where(weights[level][:, :, None] > 0.0, mean, 0.0), dtype=np.float32
            )
            result = (
                blended
                if level == self.level_count
                else blended + self._expanded(result, weights[level].shape)
            )
        return np.asarray(np.clip(result, 0.0, 1.0), dtype=np.float32)

    @staticmethod
    def _blurred(values: Float32Array, scale: float = 1.0) -> Float32Array:
        """
        Return values blurred by the binomial kernel along rows and columns.

        Whole-sample mirroring keeps the even and odd taps of the kernel summing to
        one half at the borders too, so expanding a constant level is exact.
        """
        kernel = _KERNEL * np.float32(scale)
        rows = convolve1d(values, kernel, axis=0, mode="mirror")
        return np.asarray(convolve1d(rows, kernel, axis=1, mode="mirror"))

    def _reduced(self, values: Float32Array) -> Float32Array:
        """Return the next coarser Gaussian level."""
        return self._blurred(values)[::2, ::2]

    def _expanded(self, values: Float32Array, shape: tuple[int, ...]) -> Float32Array:
        """Return a level upsampled to a finer shape."""
        spread = np.zeros((shape[0], shape[1], *values.shape[2:]), dtype=np.float32)
        spread[::2, ::2] = values
        return self._blurred(spread, 2.0)

    def _gaussian(self, values: Float32Array) -> list[Float32Array]:
        """Return the Gaussian pyramid, finest first."""
        levels = [values]
        for _ in range(self.level_count):
            levels.append(self._reduced(levels[-1]))
        return levels

    def _laplacian(self, values: Float32Array) -> list[Float32Array]:
        """Return the Laplacian pyramid, finest first, ending with the coarsest Gaussian."""
        gaussian = self._gaussian(values)
        bands = [
            finer - self._expanded(coarser, finer.shape)
            for finer, coarser in zip(gaussian[:-1], gaussian[1:], strict=True)
        ]
        bands.append(gaussian[-1])
        return bands

    @staticmethod
    def _filled(colors: Float32Array, is_seen: BoolArray) -> Float32Array:
        """Return colors with unseen cells filled by push-pull interpolation."""
        if np.all(is_seen) or not np.any(is_seen):
            return colors
        weight = is_seen.astype(np.float32)
        pyramid: list[tuple[Float32Array, Float32Array]] = [
            (colors * weight[:, :, None], weight)
        ]
        while np.any(np.equal(pyramid[-1][1], 0.0)) and pyramid[-1][1].size > 1:
            total, count = pyramid[-1]
            rows, columns = len(count), int(np.size(count, 1))
            padded_rows, padded_columns = rows + rows % 2, columns + columns % 2
            total = np.pad(
                total, ((0, padded_rows - rows), (0, padded_columns - columns), (0, 0))
            )
            count = np.pad(
                count, ((0, padded_rows - rows), (0, padded_columns - columns))
            )
            pyramid.append(
                (
                    total.reshape(padded_rows // 2, 2, padded_columns // 2, 2, 3).sum(
                        axis=(1, 3)
                    ),
                    count.reshape(padded_rows // 2, 2, padded_columns // 2, 2).sum(
                        axis=(1, 3)
                    ),
                )
            )
        total, count = pyramid[-1]
        filled = total / np.maximum(count, 1e-12)[:, :, None]
        for total, count in reversed(pyramid[:-1]):
            coarse = np.repeat(np.repeat(filled, 2, axis=0), 2, axis=1)
            coarse = coarse[: len(count), : np.size(count, 1)]
            mean = total / np.maximum(count, 1e-12)[:, :, None]
            filled = np.where(count[:, :, None] > 0.0, mean, coarse)
        return np.asarray(filled, dtype=np.float32)
