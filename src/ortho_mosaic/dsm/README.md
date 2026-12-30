# dsm

## Overview

Digital surface models: elevation rasters of point clouds or meshes, and the filling of their holes.

## Components

| Component | Description |
|---|---|
| [point_gridder.py](point_gridder.py) | `PointGridder`: a statistic of the point heights in every cell |
| [cell_statistic.py](cell_statistic.py) | `CellStatistic`: median, maximum, mean, or minimum |
| [mesh_gridder.py](mesh_gridder.py) | `MeshGridder`: the highest face above every cell center, on PyTorch |
| [hole_filler.py](hole_filler.py) | `HoleFiller`: abstract filling of invalid cells |
| [hole_fillers/](hole_fillers/README.md) | Implementations of `HoleFiller` |
| [hole_filling.py](hole_filling.py) | `HoleFilling`: the filling method, which builds its default filler |
| [multigrid/](multigrid/README.md) | The linear solver of `LaplaceHoleFiller` |
| [hole_selector.py](hole_selector.py) | `HoleSelector`: which holes to fill, by border contact and size |
