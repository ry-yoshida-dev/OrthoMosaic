# tests

## Overview

Pytest suite for the `ortho_mosaic` package; GeoTIFF output is decoded by tifffile and imagecodecs, an independent implementation. Everything runs on the CPU.

## Components

| Component | Description |
|---|---|
| [test_geotiff.py](test_geotiff.py) | Round trips of every data type and compression, georeference, nodata, alpha, overviews, BigTIFF and the COG layout |
