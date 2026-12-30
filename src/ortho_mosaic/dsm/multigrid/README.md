# multigrid

## Overview

Solution of the discrete Laplace equation on the holes of a raster in time and memory linear in their cells.

## Components

| Component | Description |
|---|---|
| [solver.py](solver.py) | `MultigridSolver`: conjugate gradients preconditioned by a multigrid cycle |
| [level.py](level.py) | `MultigridLevel`: the system of one resolution and its transfer to the next coarser one |
