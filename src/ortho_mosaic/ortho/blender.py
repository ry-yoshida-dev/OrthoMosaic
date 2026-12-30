from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable

from array_type import Float32Array, Int64Array

from .view_layer import ViewLayer


class Blender(ABC):
    """Composition of the views of a label map into one image, across its seams."""

    @property
    @abstractmethod
    def margin(self) -> int:
        """
        Return how far beyond its own cells a view's colors are read, in cells.

        Returns
        -------
        int
            The margin around every view's region that its layer must cover.
        """

    @property
    @abstractmethod
    def alignment(self) -> int:
        """
        Return the multiple of which every layer's window starts.

        Returns
        -------
        int
            The alignment of the top row and the left column of the windows.
        """

    @abstractmethod
    def blend(
        self, labels: Int64Array, sharp: Float32Array, layers: Iterable[ViewLayer]
    ) -> Float32Array:
        """
        Return the composite image.

        Parameters
        ----------
        labels : Int64Array
            View of every cell, (H, W); -1 for none.
        sharp : Float32Array
            RGB color of every cell from its own view, (H, W, 3), above 1 where a
            gain takes it there; zero where no view is labeled.
        layers : Iterable[ViewLayer]
            Layers whose own cells partition the labeled cells, each covering the
            margin around its own cells within the grid, aligned; they may be
            produced one at a time, and a blender that needs none may leave them
            unread.

        Returns
        -------
        Float32Array
            RGB colors in [0, 1], (H, W, 3); zero where no view is labeled.
        """
