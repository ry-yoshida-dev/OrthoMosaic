# ground_filters

## Overview

Implementations of `GroundFilter`.

## Components

| Component | Description |
|---|---|
| [smrf.py](smrf.py) | `SmrfGroundFilter`: openings by growing disks, then a slope-scaled threshold to a provisional terrain |
| [csf.py](csf.py) | `CsfGroundFilter`: a cloth dropped on the inverted surface, on PyTorch |
| [pmf.py](pmf.py) | `PmfGroundFilter`: openings by exponentially growing squares |
