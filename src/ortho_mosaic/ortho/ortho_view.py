from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, Float64Array, NumericArray
from camera_parameter import CameraModel, SingleCameraParameter
from rotation import SingleRotation


@dataclass(frozen=True, eq=False)
class OrthoView[M: CameraModel, S: SingleRotation]:
    """
    One photograph with its calibrated camera, a source of the orthomosaic.

    The camera's world frame is the map frame of the surface model: x east, y north,
    and height up, in the same units.

    Parameters
    ----------
    image : NumericArray
        Gray image with shape (H, W) or color image with shape (H, W, 3), as
        unsigned 8-bit values or floats in [0, 1]. It is stored read-only.
    camera : SingleCameraParameter[M, S]
        Intrinsics of any camera model, whose image size is (W, H), and the
        world-to-camera pose.

    Raises
    ------
    ValueError
        If the image is not (H, W) or (H, W, 3), its size differs from the
        camera's, it is neither unsigned 8-bit nor floating point, or its floats
        are not finite within [0, 1].
    """

    image: NumericArray
    camera: SingleCameraParameter[M, S]

    def __post_init__(self) -> None:
        """Validate the image against the camera and store it read-only."""
        image = np.array(self.image, copy=True)
        if image.ndim not in (2, 3) or (image.ndim == 3 and image.shape[2] != 3):
            raise ValueError("Invalid image: it must have shape (H, W) or (H, W, 3).")
        intrinsic = self.camera.intrinsic
        if image.shape[:2] != (int(intrinsic.height), int(intrinsic.width)):
            raise ValueError("Invalid image: its size must be the camera's.")
        if np.issubdtype(image.dtype, np.floating):
            if not np.all(np.isfinite(image) & (image >= 0.0) & (image <= 1.0)):
                raise ValueError("Invalid image: floats must be finite within [0, 1].")
        elif image.dtype != np.uint8:
            raise ValueError("Invalid image: it must be unsigned 8-bit or floats.")
        image.setflags(write=False)
        object.__setattr__(self, "image", image)

    @property
    def height(self) -> int:
        """Return the image height H."""
        return len(self.image)

    @property
    def width(self) -> int:
        """Return the image width W."""
        return int(np.size(self.image, 1))

    @property
    def camera_center(self) -> Float64Array:
        """Return the camera center in the world, (3,)."""
        return np.asarray(self.camera.extrinsic.camera_center, dtype=np.float64)

    def to_corner_pixels(self, points: Float64Array) -> tuple[Float64Array, BoolArray]:
        """
        Project world points to pixel coordinates with the origin at the corner.

        Parameters
        ----------
        points : Float64Array
            World points, (P, 3).

        Returns
        -------
        tuple[Float64Array, BoolArray]
            Pixel coordinates (x, y), (P, 2), in which pixel (i, j) covers
            [i, i + 1) x [j, j + 1), and whether each projection is valid, (P,).
        """
        projected = self.camera.project(points)
        offset = self.camera.intrinsic.pixel_origin.corner_offset
        pixels = np.asarray(projected.pixels, dtype=np.float64) - offset
        return pixels, np.asarray(projected.is_valid, dtype=np.bool_)

    def observe(self, points: Float64Array) -> tuple[Float64Array, BoolArray]:
        """
        Project world points and tell which fall inside the image.

        Parameters
        ----------
        points : Float64Array
            World points, (P, 3).

        Returns
        -------
        tuple[Float64Array, BoolArray]
            Pixel coordinates with the origin at the corner, (P, 2), and whether
            each projection is valid and inside [0, W] x [0, H], (P,).
        """
        pixels, is_valid = self.to_corner_pixels(points)
        is_inside = np.logical_and(
            np.logical_and(pixels[:, 0] >= 0.0, pixels[:, 0] <= self.width),
            np.logical_and(pixels[:, 1] >= 0.0, pixels[:, 1] <= self.height),
        )
        return pixels, np.logical_and(is_valid, is_inside)
