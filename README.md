# OrthoMosaic

## Overview

OrthoMosaic makes the map products of a photogrammetric reconstruction, written as Cloud Optimized GeoTIFF. Rasters are north-up grids of square cells in a map frame, x east and y north, such as a projected CRS after [Georeferencing](https://github.com/ry-yoshida-dev/Georeferencing).

GeoTIFF is written with the standard library and NumPy, without GDAL: square tiles, Deflate or LZMA with horizontal or floating-point prediction, compressed on several threads; overviews down to one tile; classic TIFF or BigTIFF; the grid as tie point and pixel scale, the CRS as EPSG GeoKeys; directories ahead of the tile data and the coarsest overview first, the Cloud Optimized GeoTIFF layout.

| Choice | Options (default first) |
|---|---|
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

Write a raster in JGD2011 plane rectangular zone IX with JGD2011 heights:

```python
import numpy as np

from ortho_mosaic.geotiff import GeoReference, GeoTiffWriter
from ortho_mosaic.raster import Raster, RasterGrid

grid = RasterGrid(
    origin_x=-6000.0, origin_y=-35000.0, cell_size=0.5, width=200, height=160
)
heights = np.random.default_rng(0).uniform(10.0, 12.0, grid.shape)
GeoTiffWriter().write(
    "dsm.tif",
    Raster(grid, heights, np.ones(grid.shape, np.bool_)),
    GeoReference(6677, vertical_epsg=6695),
)
```
