from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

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
    def blend(self, labels: Int64Array, layers: Sequence[ViewLayer]) -> Float32Array:
        """
        Return the composite image.

        Parameters
        ----------
        labels : Int64Array
            View of every cell, (H, W); -1 for none.
        layers : Sequence[ViewLayer]
            One layer for every view in the labels, covering its cells and the
            margin around them within the grid, aligned. The layer of a view sees
            every cell of that view.

        Returns
        -------
        Float32Array
            RGB colors in [0, 1], (H, W, 3); zero where no view is labeled.
        """
