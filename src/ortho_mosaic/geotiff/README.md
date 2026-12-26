# geotiff

## Overview

Cloud Optimized GeoTIFF writing with the standard library and NumPy: square tiles, Deflate or LZMA with horizontal or floating-point prediction, overviews, classic TIFF or BigTIFF, the grid as tie point and pixel scale, and the CRS as EPSG GeoKeys.

## Components

| Component | Description |
|---|---|
| [geotiff_writer.py](geotiff_writer.py) | `GeoTiffWriter`: writes a raster with its overviews, directories ahead of the tiles |
| [geo_reference.py](geo_reference.py) | `GeoReference`: EPSG codes of the horizontal and vertical CRS |
| [crs_kind.py](crs_kind.py) | `CrsKind`: projected or geographic |
| [compression.py](compression.py) | `Compression`: Deflate, LZMA, or none |
| [predictor.py](predictor.py) | `Predictor`: automatic, horizontal, floating point, or none |
| [nodata_encoding.py](nodata_encoding.py) | `NoDataEncoding`: a nodata value, an alpha band, or no mark |
| [overview_resampling.py](overview_resampling.py) | `OverviewResampling`: valid average or nearest |
| [tiff_variant.py](tiff_variant.py) | `TiffVariant`: automatic, classic TIFF, or BigTIFF |
| [tiff_directory.py](tiff_directory.py) | `TiffDirectory`: an encoded image file directory with its external values |
| [tiff_entry.py](tiff_entry.py) | `TiffEntry`: one field of a directory |
