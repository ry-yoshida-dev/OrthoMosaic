# dtm

## Overview

Digital terrain models: classification of bare ground and interpolation of the terrain under objects.

## Components

| Component | Description |
|---|---|
| [terrain_modeler.py](terrain_modeler.py) | `TerrainModeler`: ground filter, then the terrain filled under objects |
| [ground_filter.py](ground_filter.py) | `GroundFilter`: abstract ground classification of a surface raster |
| [ground_filters/](ground_filters/README.md) | Implementations of `GroundFilter` |
| [ground_filtering.py](ground_filtering.py) | `GroundFiltering`: the filter method, which builds its default filter |
| [gray_morphology.py](gray_morphology.py) | `GrayMorphology`: exact erosion, dilation and opening by disks and squares in O(r N) |
