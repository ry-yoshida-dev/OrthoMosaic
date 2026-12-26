# ortho_mosaic

## Overview

Map products of photogrammetric reconstructions: surface models on raster grids, written as Cloud Optimized GeoTIFF.

## Components

| Component | Description |
|---|---|
| [raster/](raster/README.md) | Raster grids and the values on them |
| [dsm/](dsm/README.md) | Digital surface models from points or meshes, and hole filling |
| [geotiff/](geotiff/README.md) | Cloud Optimized GeoTIFF writing |
| [device.py](device.py) | `Device`: the PyTorch device to compute on |
