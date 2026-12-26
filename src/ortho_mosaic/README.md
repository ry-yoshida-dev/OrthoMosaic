# ortho_mosaic

## Overview

Map products of photogrammetric reconstructions: surface and terrain models and true orthomosaics on raster grids, written as Cloud Optimized GeoTIFF.

## Components

| Component | Description |
|---|---|
| [raster/](raster/README.md) | Raster grids and the values on them |
| [dsm/](dsm/README.md) | Digital surface models from points or meshes, and hole filling |
| [dtm/](dtm/README.md) | Ground filtering and digital terrain models |
| [ortho/](ortho/README.md) | True orthomosaics from photographs over a surface model |
| [geotiff/](geotiff/README.md) | Cloud Optimized GeoTIFF writing |
| [device.py](device.py) | `Device`: the PyTorch device to compute on |
