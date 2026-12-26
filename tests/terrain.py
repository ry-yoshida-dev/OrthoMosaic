import numpy as np
from array_type import BoolArray, Float64Array

from ortho_mosaic.raster import Raster, RasterGrid

SCENE_GRID = RasterGrid(
    origin_x=500.0, origin_y=900.0, cell_size=1.0, width=200, height=150
)
BUILDINGS = (
    (30.0, 40.0, 20.0, 15.0, 12.0),
    (100.0, 60.0, 30.0, 24.0, 8.0),
    (150.0, 110.0, 14.0, 26.0, 15.0),
)
"""Left, top, width and depth in cells from the grid origin, and height, of every building."""
TREES = ((70.0, 110.0), (80.0, 30.0), (170.0, 40.0))
"""Column and row of every tree."""


def ground_height(points: Float64Array) -> Float64Array:
    """Return the terrain height at map points, (...,)."""
    x = points[..., 0] - 500.0
    y = points[..., 1] - 900.0
    return 20.0 + 2.0 * np.sin(x / 40.0) + 1.5 * np.cos(y / 30.0) + 0.03 * x


def scene_surface() -> tuple[Raster, BoolArray]:
    """Return the true surface of the scene and its object cells."""
    centers = SCENE_GRID.cell_centers()
    ground = ground_height(centers)
    surface = ground.copy()
    is_object = np.zeros(SCENE_GRID.shape, np.bool_)
    rows = np.arange(SCENE_GRID.height, dtype=np.float64)[:, None] + 0.5
    columns = np.arange(SCENE_GRID.width, dtype=np.float64)[None, :] + 0.5
    for left, top, width, depth, height in BUILDINGS:
        is_inside = np.logical_and(
            np.logical_and(columns >= left, columns < left + width),
            np.logical_and(rows >= top, rows < top + depth),
        )
        base = np.max(ground[is_inside])
        surface[is_inside] = base + height
        is_object = np.logical_or(is_object, is_inside)
    for column, row in TREES:
        distance = np.sqrt((columns - column) ** 2 + (rows - row) ** 2)
        crown = np.where(distance < 4.0, ground + 9.0 - 2.0 * distance, -np.inf)
        surface = np.maximum(surface, crown)
        is_object = np.logical_or(is_object, crown > ground + 0.5)
    return Raster(SCENE_GRID, surface, np.ones(SCENE_GRID.shape, np.bool_)), is_object
