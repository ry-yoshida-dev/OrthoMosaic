# OrthoMosaic

## Overview

OrthoMosaic makes the map products of a photogrammetric reconstruction: digital surface models (DSM), written as Cloud Optimized GeoTIFF. Rasters are north-up grids of square cells in a map frame, x east and y north, such as a projected CRS after [Georeferencing](https://github.com/ry-yoshida-dev/Georeferencing).

A DSM comes from the dense points of [MultiViewStereo](https://github.com/ry-yoshida-dev/MultiViewStereo), each cell taking a statistic of the heights that fall in it, grouped by one sort so the median is exact, or from a mesh of [SurfaceReconstruction](https://github.com/ry-yoshida-dev/SurfaceReconstruction), each cell taking the highest face above its center, scan converted on PyTorch. Holes inside the survey are filled by harmonic interpolation, the smoothest membrane over their borders, solved directly; holes on the grid border stay empty.

GeoTIFF is written with the standard library and NumPy, without GDAL: square tiles, Deflate or LZMA with horizontal or floating-point prediction, compressed on several threads; overviews down to one tile; classic TIFF or BigTIFF; the grid as tie point and pixel scale, the CRS as EPSG GeoKeys; directories ahead of the tile data and the coarsest overview first, the Cloud Optimized GeoTIFF layout.

| Choice | Options (default first) |
|---|---|
| `CellStatistic` | `MEDIAN`, `MAXIMUM`, `MEAN`, `MINIMUM` |
| `HoleFilling` | `LAPLACE`, `NEAREST` |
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
from ortho_mosaic.geotiff import GeoReference, GeoTiffWriter
from ortho_mosaic.raster import RasterGrid

points = np.random.default_rng(0).uniform(
    [0.0, 0.0, 10.0], [100.0, 80.0, 12.0], (100_000, 3)
)
grid = RasterGrid.covering(
    np.min(points[:, :2], axis=0), np.max(points[:, :2], axis=0), 0.5
)
surface = HoleFilling.LAPLACE.build().fill(PointGridder().grid(points, grid))
GeoTiffWriter().write("dsm.tif", surface, GeoReference(6677, vertical_epsg=6695))
```
