import numpy as np
from array_type import BoolArray, Float64Array
from camera_parameter import (
    PinholeCameraModel,
    PixelOrigin,
    SingleCameraParameter,
    SingleExtrinsic,
    SingleIntrinsic,
)
from cartesian_axis import CoordinateHandedness
from handedness_rotation import SingleHandedRotation
from rotation import RotationMatrix

from ortho_mosaic.ortho import OrthoView
from ortho_mosaic.raster import Raster, RasterGrid

type PinholeView = OrthoView[PinholeCameraModel, RotationMatrix]

AERIAL_GRID = RasterGrid(
    origin_x=1000.0, origin_y=2000.0, cell_size=0.25, width=200, height=160
)
BOXES = (
    (1010.0, 1975.0, 1022.0, 1985.0, 9.0),
    (1028.0, 1980.0, 1036.0, 1994.0, 14.0),
    (1033.0, 1965.0, 1044.0, 1972.0, 6.0),
)
"""West, south, east and north edges and height of every box on flat ground."""


def look_at(
    center: Float64Array, target: Float64Array, width: int, height: int, focal: float
) -> SingleCameraParameter[PinholeCameraModel, RotationMatrix]:
    """Return a pinhole camera at a center looking at a target, z up."""
    forward = target - center
    forward = forward / np.linalg.norm(forward)
    up = (
        np.array([0.0, 0.0, 1.0])
        if abs(forward.item(2)) < 0.99
        else np.array([0.0, 1.0, 0.0])
    )
    right = np.cross(forward, up)
    right = right / np.linalg.norm(right)
    rotation = np.stack([right, np.cross(forward, right), forward])
    intrinsic = SingleIntrinsic(
        camera_model=PinholeCameraModel.create(
            fx=focal, fy=focal, cx=(width - 1) / 2, cy=(height - 1) / 2
        ),
        image_size=np.array([width, height]),
        pixel_origin=PixelOrigin.CENTER,
    )
    return SingleCameraParameter(
        intrinsic=intrinsic,
        extrinsic=SingleExtrinsic(
            rotation=SingleHandedRotation(
                rotation=RotationMatrix(value=rotation),
                coordinate_handedness=CoordinateHandedness.RIGHT,
            ),
            translation=-rotation @ center,
        ),
    )


def scene_color(points: Float64Array, normals: Float64Array) -> Float64Array:
    """Return the RGB color in [0.1, 0.9] of surface points with their normals."""
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    ground = np.stack(
        [
            0.5 + 0.3 * np.sin(1.3 * x) * np.cos(0.9 * y),
            0.5 + 0.3 * np.sin(0.7 * x + 1.1 * y),
            0.5 + 0.3 * np.cos(0.5 * y),
        ],
        axis=1,
    )
    roof = np.stack(
        [0.8 + 0.1 * np.sin(2.0 * x), 0.2 + 0.1 * np.cos(2.0 * y), 0.2 + 0.0 * z],
        axis=1,
    )
    wall = np.stack(
        [
            0.15 + 0.05 * np.sin(3.0 * z),
            0.15 + 0.0 * z,
            0.8 + 0.1 * np.cos(2.0 * (x + y)),
        ],
        axis=1,
    )
    is_up = normals[:, 2] > 0.5
    is_roof = np.logical_and(is_up, z > 0.5)
    colors = np.where(is_roof[:, None], roof, ground)
    return np.where(is_up[:, None], colors, wall)


def trace(
    origins: Float64Array, directions: Float64Array
) -> tuple[Float64Array, Float64Array]:
    """Return the first hits of rays on the scene and the normals there, (P, 3) each."""
    count = len(directions)
    nearest = np.where(
        directions[:, 2] < 0.0, -origins[:, 2] / directions[:, 2], np.inf
    )
    normals = np.tile([0.0, 0.0, 1.0], (count, 1))
    for west, south, east, north, top in BOXES:
        lower = np.array([west, south, 0.0])
        upper = np.array([east, north, top])
        with np.errstate(divide="ignore", invalid="ignore"):
            first = (lower - origins) / directions
            second = (upper - origins) / directions
        near = np.minimum(first, second)
        far = np.maximum(first, second)
        entry = np.max(near, axis=1)
        exit_ = np.min(far, axis=1)
        is_hit = np.logical_and(entry <= exit_, entry > 0.0)
        is_closer = np.logical_and(is_hit, entry < nearest)
        axis = np.argmax(near, axis=1)
        face = np.zeros((count, 3))
        face[np.arange(count), axis] = -np.sign(directions[np.arange(count), axis])
        nearest = np.where(is_closer, entry, nearest)
        normals = np.where(is_closer[:, None], face, normals)
    return origins + nearest[:, None] * directions, normals


def photograph(
    center: Float64Array, target: Float64Array, gain: float = 1.0
) -> PinholeView:
    """Render the scene from a camera at a center looking at a target."""
    width, height = 360, 280
    camera = look_at(center, target, width, height, 300.0)
    x, y = np.meshgrid(
        np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64)
    )
    rays = camera.unproject(np.stack([x.ravel(), y.ravel()], axis=1))
    directions = np.asarray(rays.directions, dtype=np.float64).reshape(-1, 3)
    origins = np.tile(center, (len(directions), 1))
    points, normals = trace(origins, directions)
    colors = np.clip(gain * scene_color(points, normals), 0.0, 1.0)
    image = np.rint(colors.reshape(height, width, 3) * 255.0).astype(np.uint8)
    return OrthoView(image=image, camera=camera)


def aerial_block(gains: list[float] | None = None) -> list[PinholeView]:
    """Render a block of nadir and oblique photographs over the scene."""
    middle = np.array([1025.0, 1980.0, 0.0])
    # Odd offsets keep lines of sight off the exact corners of the boxes.
    centers: list[Float64Array] = [
        np.array([1012.37, 1991.71, 45.13]),
        np.array([1038.29, 1992.43, 44.71]),
        np.array([1011.83, 1968.31, 45.37]),
        np.array([1037.61, 1967.77, 44.93]),
        np.array([1025.17, 1980.23, 50.11]),
        np.array([995.41, 1979.67, 40.29]),
        np.array([1054.73, 1980.39, 39.83]),
    ]
    gains = gains or [1.0] * len(centers)
    views: list[PinholeView] = []
    for center, gain in zip(centers, gains, strict=True):
        target = middle if abs(center.item(0) - 1025.0) > 20.0 else center * [1, 1, 0]
        views.append(photograph(center, target, gain))
    return views


def aerial_surface() -> tuple[Raster, BoolArray]:
    """Return the surface heights of the scene and the cells beside a box wall."""
    centers = AERIAL_GRID.cell_centers()
    heights = np.zeros(AERIAL_GRID.shape)
    is_box = np.zeros(AERIAL_GRID.shape, np.bool_)
    for west, south, east, north, top in BOXES:
        is_inside = np.logical_and(
            np.logical_and(centers[..., 0] >= west, centers[..., 0] <= east),
            np.logical_and(centers[..., 1] >= south, centers[..., 1] <= north),
        )
        heights = np.where(is_inside, top, heights)
        is_box = np.logical_or(is_box, is_inside)
    edge = np.zeros_like(is_box)
    edge[1:, :] |= is_box[1:, :] != is_box[:-1, :]
    edge[:-1, :] |= is_box[1:, :] != is_box[:-1, :]
    edge[:, 1:] |= is_box[:, 1:] != is_box[:, :-1]
    edge[:, :-1] |= is_box[:, 1:] != is_box[:, :-1]
    return Raster(AERIAL_GRID, heights, np.ones(AERIAL_GRID.shape, np.bool_)), edge


def true_colors() -> Float64Array:
    """Return the color of the top surface at every cell center, (H, W, 3)."""
    surface, _ = aerial_surface()
    centers = AERIAL_GRID.cell_centers().reshape(-1, 2)
    points = np.concatenate(
        [centers, np.asarray(surface.values, dtype=np.float64).reshape(-1, 1)], axis=1
    )
    normals = np.tile([0.0, 0.0, 1.0], (len(points), 1))
    return scene_color(points, normals).reshape(*AERIAL_GRID.shape, 3)
