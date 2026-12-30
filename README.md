# OrthoMosaic

## Overview

OrthoMosaic makes the map products of a photogrammetric reconstruction: digital surface models (DSM), digital terrain models (DTM) and true orthomosaics, written as Cloud Optimized GeoTIFF. Rasters are north-up grids of square cells in a map frame, x east and y north, such as a projected CRS after [Georeferencing](https://github.com/ry-yoshida-dev/Georeferencing).

A DSM comes from the dense points of [MultiViewStereo](https://github.com/ry-yoshida-dev/MultiViewStereo), each cell taking a statistic of the heights that fall in it, grouped by one sort so the median is exact, or from a mesh of [SurfaceReconstruction](https://github.com/ry-yoshida-dev/SurfaceReconstruction), each cell taking the highest face above its center, scan converted on PyTorch. Holes inside the survey are filled by harmonic interpolation, the smoothest membrane over their borders, solved by multigrid in time linear in their cells; holes on the grid border stay empty.

A DTM keeps the bare ground of a surface and interpolates the terrain under the objects. Three ground filters are available: the simple morphological filter (SMRF; Pingel et al., 2013), openings by growing disks and a slope-scaled threshold to a provisional terrain; the cloth simulation filter (CSF; Zhang et al., 2016), a cloth dropped onto the inverted surface, simulated on PyTorch with the spring updates of the reference implementation; and the progressive morphological filter (PMF; Zhang et al., 2003). Grayscale morphology is exact and costs O(r N) for a disk of radius r: a disk is the minimum over its rows of line minima, each a few elementwise minima of runs that double in length.

A true orthomosaic shows every cell as a photograph sees the surface at its center, and only a photograph with a clear line of sight to it, so buildings stand on their footprints and the ground they hide in one view comes from another. Lines of sight are traced exactly over the DSM, taken as flat cell columns or bilinear patches, by ray marching through a max-mipmap of block maxima: a block below the ray is crossed in one step, and within a single patch the test is closed-form. Views are chosen on a coarse label grid by alpha-expansion with seam costs from the color difference of the views (Agarwala et al., 2004), solved with [GraphAnalysis](https://github.com/ry-yoshida-dev/GraphAnalysis); every cell keeps its node's view if that view sees it, else the best view that does. Exposure gains of least squared mismatch in the overlaps (Brown and Lowe, 2007) even out the views, and multiband blending (Burt and Adelson, 1983) hides the seams, with the cells a view cannot see taken from the sharp composite so that hidden colors never leak.

GeoTIFF is written with the standard library and NumPy, without GDAL: square tiles, Deflate or LZMA with horizontal or floating-point prediction, compressed on several threads; overviews down to one tile; classic TIFF or BigTIFF; the grid as tie point and pixel scale, the CRS as EPSG GeoKeys; directories ahead of the tile data and the coarsest overview first, the Cloud Optimized GeoTIFF layout.

| Choice | Options (default first) |
|---|---|
| `CellStatistic` | `MEDIAN`, `MAXIMUM`, `MEAN`, `MINIMUM` |
| `HoleFilling` | `LAPLACE`, `NEAREST` |
| `GroundFiltering` | `SMRF`, `CSF`, `PMF` |
| `DataTerm` | `GROUND_RESOLUTION`, `VERTICAL_ANGLE`, `NORMAL_ANGLE` |
| `SurfaceInterpolation` | `NEAREST`, `BILINEAR` |
| `ViewSelection` | `ALPHA_EXPANSION`, `BEST_VIEW` |
| `ExposureCompensation` | `GAIN`, `NONE` |
| `Blending` | `MULTIBAND`, `FEATHER`, `NONE` |
| `Compression` | `DEFLATE`, `LZMA`, `NONE` |
| `Predictor` | `AUTO`, `HORIZONTAL`, `FLOATING_POINT`, `NONE` |
| `NoDataEncoding` | `VALUE`, `ALPHA`, `NONE` |
| `OverviewResampling` | `AVERAGE`, `NEAREST` |
| `TiffVariant` | `AUTO`, `CLASSIC`, `BIG` |
| `CrsKind` | `PROJECTED`, `GEOGRAPHIC` |
| `Device` | `AUTO`, `CPU`, `CUDA`, `MPS` |

## Installation

```bash
pip install git+https://github.com/ry-yoshida-dev/OrthoMosaic.git
```

PyTorch comes from PyPI, which on Linux is the CUDA build. This repository's own uv environment takes the CPU build on Linux for its tests.

## Usage

Grid dense points into a DSM, fill its holes, and write it in JGD2011 plane rectangular zone IX with JGD2011 heights:

```python
import numpy as np

from ortho_mosaic.dsm import HoleFilling, PointGridder
from ortho_mosaic.geotiff import GeoTiffWriter, GridCrs
from ortho_mosaic.raster import RasterGrid

points = np.random.default_rng(0).uniform(
    [0.0, 0.0, 10.0], [100.0, 80.0, 12.0], (100_000, 3)
)
grid = RasterGrid.covering(
    np.min(points[:, :2], axis=0), np.max(points[:, :2], axis=0), 0.5
)
surface = HoleFilling.LAPLACE.build().fill(PointGridder().grid(points, grid))
GeoTiffWriter().write("dsm.tif", surface, GridCrs(6677, vertical_epsg=6695))
```

Classify the ground and model the terrain:

```python
from ortho_mosaic.dsm import CellStatistic
from ortho_mosaic.dtm import GroundFiltering, TerrainModeler

lowest = PointGridder(CellStatistic.MINIMUM).grid(points, grid)
terrain = TerrainModeler(GroundFiltering.SMRF.build()).model(lowest)
GeoTiffWriter().write("dtm.tif", terrain, GridCrs(6677, vertical_epsg=6695))
```

Make a true orthomosaic of photographs over the DSM, here one nadir photograph, and write it with an alpha band:

```python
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

from ortho_mosaic.geotiff import NoDataEncoding
from ortho_mosaic.ortho import OrthoView, TrueOrthoGenerator

# Looking straight down from 120 m above the survey: image x east, image y south.
rotation = np.diag([1.0, -1.0, -1.0])
center = np.array([50.0, 40.0, 130.0])
camera = SingleCameraParameter(
    intrinsic=SingleIntrinsic(
        camera_model=PinholeCameraModel.create(
            fx=1000.0, fy=1000.0, cx=599.5, cy=399.5
        ),
        image_size=np.array([1200, 800]),
        pixel_origin=PixelOrigin.CENTER,
    ),
    extrinsic=SingleExtrinsic(
        rotation=SingleHandedRotation(
            rotation=RotationMatrix(value=rotation),
            coordinate_handedness=CoordinateHandedness.RIGHT,
        ),
        translation=-rotation @ center,
    ),
)
image = np.random.default_rng(1).integers(0, 256, (800, 1200, 3), dtype=np.uint8)
ortho = TrueOrthoGenerator().generate(surface, [OrthoView(image, camera)])
GeoTiffWriter().write(
    "ortho.tif", ortho.to_uint8(), GridCrs(6677), NoDataEncoding.ALPHA
)
```
