# tests

## Overview

Pytest suite for the `ortho_mosaic` package, on synthetic terrain with buildings and trees whose ground is known, and on photographs ray traced from a scene of boxes whose colors are known; GeoTIFF output is decoded by tifffile and imagecodecs, an independent implementation. Everything runs on the CPU.

## Components

| Component | Description |
|---|---|
| [terrain.py](terrain.py) | A rolling terrain with buildings and trees, its true surface and object cells |
| [aerial.py](aerial.py) | Boxes on textured ground, ray traced into nadir and oblique photographs, with the true surface and colors |
| [test_device.py](test_device.py) | Choice of the best device and the errors of missing ones |
| [test_settings.py](test_settings.py) | Both ends of every range of the settings |
| [test_raster.py](test_raster.py) | Shapes of rasters, and grids and boxes that are refused |
| [test_geotiff.py](test_geotiff.py) | Round trips of every data type and compression, georeference, nodata, alpha, overviews and their rounding, refused types, BigTIFF and the COG layout |
| [test_dsm.py](test_dsm.py) | Point statistics, mesh gridding, hole filling and its limits, and grid conversions |
| [test_dtm.py](test_dtm.py) | Ground filters and terrain models against the known ground, and exact morphology, and limits of the cloth post-processing |
| [test_ortho.py](test_ortho.py) | Lines of sight against dense sampling, true orthomosaics against the scene, labeling, gains, blending, and refused inputs |
